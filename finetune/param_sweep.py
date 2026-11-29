"""Grid inference engine for the dual-model usage-parameter sweep.

For every (lookback, T, top_p) point this script runs ONE inference pass at
pred_len = max horizon with `paths` stochastic rollouts stored per window
(batch-replicated + sample_count=1, semantically identical to
auto_regressive_inference's internal path averaging but keeps every path).
Because decoding is autoregressive, horizons {5,10,20} are prefixes of the
length-20 rollout and sample_count {1,3,5,8} are means over the first k stored
paths - both derived OFFLINE in sweep_metrics.py. So one inference run here
covers 3 x 4 x 4 = 48 derived configurations.

Only the `close` channel (index 3) is stored, per window:
    preds_close  (N, paths, H)   normalized predictions, per path
    y_true_close (N, H)          normalized actual future closes
    last_close   (N,)            normalized context-end close (the signal base)
    close_mean / close_std (N,)  per-window close stats for de-normalization
    ts (N,) int64 ns, sym (N,)   window timestamp (= context last day) & symbol

Eval windows: context-end timestamp >= eval_start (default 2025-02-01, same as
the existing test split) and a full max_lookback context + pred_len future.

Usage (inside the container, from /workspace/finetune):
    python param_sweep.py --universe index --model base --device cuda:0
    python param_sweep.py --universe index --model as-base --device cuda:0
    # exact (T, top_p) pairs (adaptive stage-2, e.g. only lb=400):
    python param_sweep.py --universe index --model base --lookbacks 400 --pairs 0.6:0.9,1.0:0.8
    # smoke: tiny slice
    python param_sweep.py --universe index --model base --max-windows 60 --lookbacks 90 --temps 0.6 --top-ps 0.9
"""

import argparse
import json
import os
import pickle
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import sys
sys.path.append("../")
from config import Config
from model.kronos import Kronos, KronosTokenizer, auto_regressive_inference

DATA_PATH = {"index": "/workspace/data/sweep_test_data_index.pkl",
             "stock": "/workspace/data/sweep_test_data_stock.pkl"}
OUT_ROOT = "/workspace/outputs/param_sweep"
MODELS = {
    "base": ("/workspace/models/Kronos-Tokenizer-base", "/workspace/models/Kronos-base"),
    "as-base": ("/workspace/models/Kronos-Tokenizer-AS-v1", "/workspace/models/Kronos-AS-v1"),
}
UNIVERSE_DEFAULTS = {  # paths, pred_len, lookbacks
    "index": (5, 20, [64, 90, 180, 400]),
    "stock": (3, 10, [64, 90, 256]),
}


class SweepDataset(Dataset):
    """Sliding windows at max_lookback; shorter lookbacks slice + renormalize
    the tail of the SAME window so all lookbacks share identical evaluation
    timestamps (fair comparison)."""

    def __init__(self, data: dict, config: Config, max_lookback: int, pred_len: int, eval_start: str,
                 max_windows: int = 0):
        self.data = data
        self.config = config
        self.max_lookback = max_lookback
        self.pred_len = pred_len
        self.lookback = max_lookback  # settable per config run
        self.feature_list = config.feature_list
        self.time_feature_list = config.time_feature_list

        eval_ts = pd.Timestamp(eval_start)
        window = max_lookback + pred_len
        self.frames = {}
        self.indices = []
        print(f"Building sweep windows (max_lookback={max_lookback}, pred_len={pred_len}, ts>={eval_start})...")
        for symbol, df in data.items():
            df = df.reset_index()
            df["minute"] = df["datetime"].dt.minute
            df["hour"] = df["datetime"].dt.hour
            df["weekday"] = df["datetime"].dt.weekday
            df["day"] = df["datetime"].dt.day
            df["month"] = df["datetime"].dt.month
            self.frames[symbol] = df
            n = len(df) - window + 1
            for i in range(n):
                ts = df.iloc[i + max_lookback - 1]["datetime"]
                if ts >= eval_ts:
                    self.indices.append((symbol, i, ts))
        if max_windows and max_windows < len(self.indices):
            # even stride subsample, keeps date coverage spread over the window
            step = len(self.indices) / max_windows
            self.indices = [self.indices[int(j * step)] for j in range(max_windows)]
        print(f"  -> {len(self.indices)} evaluation windows over {len(self.frames)} symbols")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx: int):
        symbol, start_idx, _ = self.indices[idx]
        df = self.frames[symbol]
        ctx = df.iloc[start_idx + self.max_lookback - self.lookback: start_idx + self.max_lookback]
        fut = df.iloc[start_idx + self.max_lookback: start_idx + self.max_lookback + self.pred_len]

        x = ctx[self.feature_list].values.astype(np.float32)
        x_stamp = ctx[self.time_feature_list].values.astype(np.float32)
        y_stamp = fut[self.time_feature_list].values.astype(np.float32)
        y_true = fut["close"].values.astype(np.float32)

        # instance-level normalization over the lookback slice (training-consistent)
        mean, std = x.mean(axis=0), x.std(axis=0)
        x = np.clip((x - mean) / (std + 1e-5), -self.config.clip, self.config.clip)
        y_true_n = (y_true - mean[3]) / (std[3] + 1e-5)
        last_n = float(x[-1, 3])
        return (torch.from_numpy(x), torch.from_numpy(x_stamp), torch.from_numpy(y_stamp),
                torch.from_numpy(y_true_n), torch.tensor(last_n),
                torch.tensor(float(mean[3])), torch.tensor(float(std[3])), symbol,
                self.indices[idx][2].value)  # ns epoch


def collate(batch):
    x, xs, ys, yt, last, mean, std, syms, ts = zip(*batch)
    return (torch.stack(x), torch.stack(xs), torch.stack(ys), torch.stack(yt),
            torch.stack(last), torch.stack(mean), torch.stack(std), list(syms), torch.tensor(ts))


def replicate(t: torch.Tensor, paths: int) -> torch.Tensor:
    """Same replication order as auto_regressive_inference's internal
    sample_count repeat: [w0p0..w0p{P-1}, w1p0, ...]."""
    return t.unsqueeze(1).repeat(1, paths, 1, 1).reshape(-1, t.size(1), t.size(2))


def run_config(args, tokenizer, model, device, dataset: SweepDataset, lb, T, top_p, out_dir):
    tag = f"pred_lb{lb}_T{T}_p{top_p}"
    out_file = os.path.join(out_dir, f"{tag}.npz")
    if os.path.exists(out_file) and not args.force:
        print(f"[skip] {out_file} exists")
        return None

    paths, pred_len = args.paths, args.pred_len
    dataset.lookback = lb
    # attention scores are B x heads x L x L -> cap the forward batch on long
    # contexts (GPU is shared with the desktop + kronos-api under WDDM, so
    # headroom matters more than the last bit of throughput)
    seq_len = lb + pred_len
    if seq_len > 320:
        batch_seqs = min(args.batch_seqs, 500)
    elif seq_len > 160:
        batch_seqs = min(args.batch_seqs, 640)
    else:
        batch_seqs = args.batch_seqs
    loader = DataLoader(dataset, batch_size=max(1, batch_seqs // paths), shuffle=False,
                        num_workers=4, collate_fn=collate)

    torch.manual_seed(args.seed)
    use_bf16 = device.type == "cuda"
    buf = defaultdict(list)
    t0 = time.time()
    n_seqs = 0
    with torch.no_grad():
        for x, xs, ys, yt, last, mean, std, syms, ts in tqdm(loader, desc=tag, mininterval=10):
            x_rep, xs_rep, ys_rep = replicate(x, paths), replicate(xs, paths), replicate(ys, paths)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                preds = auto_regressive_inference(
                    tokenizer, model, x_rep.to(device), xs_rep.to(device), ys_rep.to(device),
                    max_context=args.max_context, pred_len=pred_len, clip=args.clip,
                    T=T, top_k=0, top_p=top_p, sample_count=1)
            # preds: (B*paths, ctx+pred_len, F) normalized; take predicted close
            close = preds[:, -pred_len:, 3].astype(np.float32).reshape(len(x), paths, pred_len)
            buf["preds"].append(close)
            buf["y_true"].append(yt.numpy())
            buf["last"].append(last.numpy())
            buf["mean"].append(mean.numpy())
            buf["std"].append(std.numpy())
            buf["sym"].extend(syms)
            buf["ts"].append(ts.numpy())
            n_seqs += len(x) * paths

    wall = time.time() - t0
    arrays = {k: (np.concatenate(v) if k in ("preds", "y_true", "last", "mean", "std", "ts") else np.array(v, dtype="U16"))
              for k, v in buf.items()}
    meta = {"universe": args.universe, "model": args.model, "lookback": lb, "T": T, "top_p": top_p,
            "paths": paths, "pred_len": pred_len, "seed": args.seed,
            "n_windows": int(arrays["last"].shape[0]), "wall_s": round(wall, 1),
            "seqs_per_s": round(n_seqs / wall, 1)}
    np.savez_compressed(out_file, **arrays, meta=json.dumps(meta))
    with open(os.path.join(out_dir, "manifest.jsonl"), "a") as f:
        f.write(json.dumps(meta) + "\n")
    print(f"[done] {tag}: {meta['n_windows']} windows, {wall:.0f}s, {meta['seqs_per_s']} seqs/s")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # release allocator segments between configs
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--universe", choices=["index", "stock"], required=True)
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--paths", type=int, default=None, help="stochastic paths stored per window")
    parser.add_argument("--pred-len", type=int, default=None, help="max horizon of the single rollout")
    parser.add_argument("--lookbacks", type=str, default=None, help="comma list, e.g. 64,90,180,400")
    parser.add_argument("--temps", type=str, default="0.3,0.6,1.0,1.3")
    parser.add_argument("--top-ps", type=str, default="0.8,0.9,0.99")
    parser.add_argument("--pairs", type=str, default=None,
                        help="explicit 'T:top_p' comma list; overrides temps/top-ps cartesian product")
    parser.add_argument("--eval-start", default="2025-02-01")
    parser.add_argument("--batch-seqs", type=int, default=1000, help="forward batch in sequences (windows x paths)")
    parser.add_argument("--max-windows", type=int, default=0, help="subsample windows (smoke only)")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--force", action="store_true", help="recompute even if npz exists")
    args = parser.parse_args()

    d_paths, d_pred, d_lbs = UNIVERSE_DEFAULTS[args.universe]
    args.paths = args.paths or d_paths
    args.pred_len = args.pred_len or d_pred
    lookbacks = [int(v) for v in args.lookbacks.split(",")] if args.lookbacks else d_lbs
    if args.pairs:
        combos = [(float(t), float(p)) for t, p in (c.split(":") for c in args.pairs.split(","))]
    else:
        temps = [float(v) for v in args.temps.split(",")]
        top_ps = [float(v) for v in args.top_ps.split(",")]
        combos = [(t, p) for t in temps for p in top_ps]

    cfg = Config()
    args.max_context, args.clip = cfg.max_context, cfg.clip
    device = torch.device(args.device)

    with open(DATA_PATH[args.universe], "rb") as f:
        data = pickle.load(f)
    dataset = SweepDataset(data, cfg, max_lookback=max(lookbacks), pred_len=args.pred_len,
                           eval_start=args.eval_start, max_windows=args.max_windows)
    del data

    tok_path, model_path = MODELS[args.model]
    print(f"loading {args.model}: tok={tok_path} model={model_path} on {device}")
    tokenizer = KronosTokenizer.from_pretrained(tok_path).to(device).eval()
    model = Kronos.from_pretrained(model_path).to(device).eval()

    out_dir = os.path.join(OUT_ROOT, args.universe, args.model)
    os.makedirs(out_dir, exist_ok=True)
    print(f"grid: {len(lookbacks)} lookbacks x {len(combos)} (T, top_p) = {len(lookbacks) * len(combos)} configs "
          f"[paths={args.paths}, pred_len={args.pred_len}]")

    for lb in lookbacks:
        for T, p in combos:
            try:
                run_config(args, tokenizer, model, device, dataset, lb, T, p, out_dir)
            except torch.cuda.OutOfMemoryError:
                # log and move on - the config can be rerun later (resume skips
                # only existing npz, and --force recomputes)
                print(f"[OOM] lb={lb} T={T} p={p}: skipping")
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
