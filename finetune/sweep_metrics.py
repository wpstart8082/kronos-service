"""Offline metrics for the dual-model parameter sweep.

Reads every pred_*.npz produced by param_sweep.py and derives the full
configuration matrix - horizon (prefix slice of the stored rollout) x
sample_count (mean over first k paths) x signal type (last/mean/max/min of the
mean path, qlib_test-compatible semantics) - then computes per derived config:

  - dir_acc  : directional accuracy vs the actual h-day close change
  - mae      : mean |predicted h-day return - actual| (de-normalized, raw %)
  - ic_mean / ic_ir : cross-sectional Spearman rank IC between signal and
               actual h-day return, averaged per date (ICIR = mean/std)

Signals stay in the normalized-diff space exactly like qlib_test.py; IC and
accuracy targets use de-normalized actual/predicted returns.

Usage (inside the container, from /workspace/finetune):
    python sweep_metrics.py --universe index
    python sweep_metrics.py --universe stock
"""

import argparse
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT_ROOT = "/workspace/outputs/param_sweep"
SIGNALS = ("last", "mean", "max", "min")
# historical single-config runs (same test window) for the anchor sanity check
ANCHORS = {
    "index": {
        "base": "/workspace/outputs/backtest_results/index_baseline_zeroshot/predictions.pkl",
        "as-base": "/workspace/outputs/backtest_results/index_baseline_asv1/predictions.pkl",
    },
    "stock": {},
}
MIN_CROSS_SECTION = {"index": 8, "stock": 30}


def signal_scores(preds_sc_mean, last_n, signal, h):
    """qlib_test.py semantics on the mean of the first sc paths."""
    if signal == "last":
        return preds_sc_mean[:, h - 1] - last_n
    if signal == "mean":
        return preds_sc_mean[:, :h].mean(axis=1) - last_n
    if signal == "max":
        return preds_sc_mean[:, :h].max(axis=1) - last_n
    return preds_sc_mean[:, :h].min(axis=1) - last_n


def evaluate_npz(path, horizons, sample_counts, min_cs):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    preds, y_true = z["preds"], z["y_true"]           # (N,P,H) / (N,H) normalized
    last_n, mean_c, std_c = z["last"], z["mean"], z["std"]
    ts = pd.to_datetime(z["ts"])
    sym = z["sym"]

    last_raw = last_n * std_c + mean_c
    horizons = [h for h in horizons if h <= meta["pred_len"]]
    sample_counts = [s for s in sample_counts if s <= meta["paths"]]

    # per-date groups (shared across derived configs)
    date_codes = pd.factorize(ts)[0]

    rows = []
    for sc in sample_counts:
        pm = preds[:, :sc, :].mean(axis=1)            # (N,H) mean-of-paths, normalized
        for h in horizons:
            pred_close_raw = pm[:, h - 1] * std_c + mean_c
            pred_ret = pred_close_raw / last_raw - 1
            y_ret = (y_true[:, h - 1] * std_c + mean_c) / last_raw - 1
            dir_actual = np.sign(y_ret)
            for signal in SIGNALS:
                score = signal_scores(pm, last_n, signal, h)
                # per-date cross-sectional Spearman IC
                ics = []
                for d in np.unique(date_codes):
                    m = date_codes == d
                    if m.sum() < min_cs:
                        continue
                    ic = spearmanr(score[m], y_ret[m]).statistic
                    if not np.isnan(ic):
                        ics.append(ic)
                ics = np.asarray(ics)
                rows.append({
                    "model": meta["model"], "lookback": meta["lookback"],
                    "T": meta["T"], "top_p": meta["top_p"], "paths": meta["paths"],
                    "horizon": h, "sample_count": sc, "signal": signal,
                    "dir_acc": float(np.mean(np.sign(score) == dir_actual)),
                    "mae": float(np.mean(np.abs(pred_ret - y_ret))),
                    "ic_mean": float(ics.mean()), "ic_ir": float(ics.mean() / (ics.std() + 1e-12)),
                    "n_dates": int(len(ics)), "n_windows": int(len(last_n)),
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--universe", choices=["index", "stock"], required=True)
    parser.add_argument("--models", default="base,as-base")
    parser.add_argument("--horizons", default=None, help="default: full prefix set of stored pred_len")
    parser.add_argument("--sample-counts", default=None, help="default: 1,3,5,8 clipped to stored paths")
    parser.add_argument("--top", type=int, default=20, help="leaderboard rows to print per model")
    args = parser.parse_args()

    horizons = [int(v) for v in args.horizons.split(",")] if args.horizons else None
    sample_counts = [int(v) for v in args.sample_counts.split(",")] if args.sample_counts else [1, 3, 5, 8]
    min_cs = MIN_CROSS_SECTION[args.universe]

    all_rows = []
    for model in args.models.split(","):
        files = sorted(glob.glob(os.path.join(OUT_ROOT, args.universe, model, "pred_*.npz")))
        print(f"{args.universe}/{model}: {len(files)} npz files")
        for f in files:
            if horizons is None:
                meta = json.loads(str(np.load(f)["meta"]))
                hs = sorted({h for h in (5, 10, 20) if h <= meta["pred_len"]})
            rows = evaluate_npz(f, horizons or hs, sample_counts, min_cs)
            all_rows.extend(rows)
            print(f"  {os.path.basename(f)} -> {len(rows)} derived configs")

    df = pd.DataFrame(all_rows)
    out_csv = os.path.join(OUT_ROOT, f"metrics_{args.universe}.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nsaved {out_csv} ({len(df)} rows)")

    print(f"\n===== leaderboard (rank by ICIR, horizon=10) =====")
    for model in args.models.split(","):
        sub = df[(df.model == model) & (df.horizon == 10)].sort_values("ic_ir", ascending=False)
        cols = ["lookback", "T", "top_p", "sample_count", "signal", "dir_acc", "ic_mean", "ic_ir"]
        print(f"\n--- {model} top{args.top} ---")
        print(sub[cols].head(args.top).to_string(index=False,
              formatters={"dir_acc": "{:.3f}".format, "ic_mean": "{:.4f}".format, "ic_ir": "{:.3f}".format}))

    for model in args.models.split(","):
        pkl = ANCHORS[args.universe].get(model)
        npz_path = os.path.join(OUT_ROOT, args.universe, model, "pred_lb90_T0.6_p0.9.npz")
        if pkl and os.path.exists(pkl) and os.path.exists(npz_path):
            z = np.load(npz_path)
            ts = pd.to_datetime(z["ts"])
            sc = min(3, z["preds"].shape[1])
            pm = z["preds"][:, :sc, :].mean(axis=1)
            with open(pkl, "rb") as f:
                base_preds = pickle.load(f)
            for sig_name in ("mean", "max"):
                if sig_name == "mean":
                    score = pm[:, :10].mean(axis=1) - z["last"]
                else:
                    score = pm[:, :10].max(axis=1) - z["last"]
                ours = pd.DataFrame({"datetime": ts, "instrument": z["sym"], "score": score})
                ours = ours.pivot_table(index="datetime", columns="instrument", values="score")
                base = base_preds.get(sig_name)
                if base is None:
                    continue
                common = ours.index.intersection(base.index)
                cols = ours.columns.intersection(base.columns)
                if len(cols) == 0:
                    continue
                a = ours.loc[common, cols]
                b = base.loc[common, cols].reindex(columns=cols)
                mask = (a.notna() & b.notna()).to_numpy()
                rho = spearmanr(a.to_numpy()[mask], b.to_numpy()[mask]).statistic
                print(f"[anchor] {model} signal={sig_name}: spearman vs historical baseline = {rho:.3f} "
                      f"({int(mask.sum())} cells, sc={sc})")


if __name__ == "__main__":
    main()
