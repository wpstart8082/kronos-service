"""Prepare extended-window test pickles for the dual-model parameter sweep.

The regular test_data.pkl pickles start at the evaluation window (2025-02-01),
which caps the lookback at the trained 90. This script reloads data from the
qlib bin dumps with a leading buffer (~430 trading days before 2025-02-01) so
the sweep can evaluate lookback up to 400 (index) / 256 (stock) on the SAME
evaluation timestamps as the existing baselines.

Two universes:
- index: all 14 instruments from cn_data_indices, 2023-04-01 -> 2026-11-18.
- stock: stratified sample of N symbols (default 300) drawn from the stock-run
  test pickle (board-proportional, liquidity-quartile stratified, seed fixed),
  then re-loaded from cn_data_as with the same extended range.

Output: /workspace/data/sweep_test_data_{universe}.pkl  (dict symbol -> DataFrame
with columns = Config.feature_list, datetime index), plus a sidecar JSON with
sampling metadata for the stock universe.

Usage (inside the container, from /workspace/finetune):
    python sweep_data_prep.py --universe index
    python sweep_data_prep.py --universe stock --n-symbols 300
"""

import argparse
import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import qlib
from qlib.config import REG_CN
from qlib.data.dataset.loader import QlibDataLoader

from config import Config

INDEX_QLIB_PATH = "/workspace/data/qlib_data/cn_data_indices"
STOCK_QLIB_PATH = "/workspace/data/qlib_data/cn_data_as"
STOCK_TEST_PKL = "/workspace/data/processed_datasets_as/test_data.pkl"
OUT_DIR = "/workspace/data"

# ~430 trading days before 2025-02-01 => lookback 400 windows are available
# from the first evaluation timestamp on.
LOAD_BEGIN = "2023-04-01"
EVAL_START = "2025-02-01"

STOCK_PREFIXES = ("sh60", "sh68", "sz00", "sz30")


def stratified_stock_sample(n_symbols: int, seed: int) -> list[str]:
    """Board-proportional, liquidity-quartile stratified sample of stocks.

    The stock-run test pickle is only used as the sampling frame (it already
    passed the coverage filters of the original preprocess); the extended
    windows themselves are re-loaded from the qlib dump afterwards.
    """
    rng = np.random.default_rng(seed)
    with open(STOCK_TEST_PKL, "rb") as f:
        test_data = pickle.load(f)

    rows = []
    for sym, df in test_data.items():
        if not sym.startswith(STOCK_PREFIXES):
            continue  # drop benchmark index / any non-stock entries
        if len(df) < 380:  # <87% of the 435-day test slice -> illiquid/suspended
            continue
        rows.append((sym, float(np.median(df["amt"].values))))
    frame = pd.DataFrame(rows, columns=["symbol", "median_amt"])

    # proportional allocation across boards
    board = frame["symbol"].str[:4]
    alloc = (board.value_counts() / len(frame) * n_symbols).round().astype(int)
    picked = []
    for b, k in alloc.items():
        sub = frame[board == b].sort_values("median_amt").reset_index(drop=True)
        if len(sub) <= k:
            picked.extend(sub["symbol"].tolist())
            continue
        # sample evenly across the four liquidity quartiles
        quartile_ids = (sub.index * 4 // len(sub)).values
        per_q = int(np.ceil(k / 4))
        idx = []
        for q in range(4):
            q_idx = np.where(quartile_ids == q)[0]
            idx.extend(rng.choice(q_idx, size=min(per_q, len(q_idx)), replace=False))
        picked.extend(sub.loc[idx[:k], "symbol"].tolist())

    picked = sorted(set(picked))
    meta = {
        "n_requested": n_symbols, "n_picked": len(picked), "seed": seed,
        "board_counts": defaultdict(int, {b: int((pd.Series(picked).str[:4] == b).sum()) for b in alloc.index}),
    }
    return picked, meta


def load_extended(qlib_path: str, instruments, end_time: str) -> dict:
    """Load features per symbol with feature engineering identical to
    qlib_data_preprocess.QlibDataPreprocessor.load_qlib_data."""
    cfg = Config()
    qlib.init(provider_uri=qlib_path, region=REG_CN)
    fields = ["$" + f for f in ["open", "close", "high", "low", "volume", "vwap"]]
    inst_arg = instruments if isinstance(instruments, (list, tuple)) else "all"
    data_df = QlibDataLoader(config=fields).load(inst_arg, LOAD_BEGIN, end_time)
    data_df = data_df.stack().unstack(level=1)

    out = {}
    symbol_list = list(data_df.columns)
    for symbol in symbol_list:
        symbol_df = data_df[symbol]
        symbol_df = symbol_df.reset_index().rename(columns={"level_1": "field"})
        symbol_df = pd.pivot(symbol_df, index="datetime", columns="field", values=symbol)
        symbol_df = symbol_df.rename(columns={f"${f}": f for f in ["open", "close", "high", "low", "volume", "vwap"]})
        symbol_df["vol"] = symbol_df["volume"]
        symbol_df["amt"] = (symbol_df["open"] + symbol_df["high"] + symbol_df["low"] + symbol_df["close"]) / 4 * symbol_df["vol"]
        symbol_df = symbol_df[cfg.feature_list].dropna()
        # enough history for max_lookback + pred_len + margin before EVAL_START
        if len(symbol_df[symbol_df.index < EVAL_START]) < 400:
            continue
        out[symbol] = symbol_df
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--universe", choices=["index", "stock"], required=True)
    parser.add_argument("--n-symbols", type=int, default=300, help="stock sample size")
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    if args.universe == "index":
        data = load_extended(INDEX_QLIB_PATH, "all", "2026-11-18")
        meta = {"universe": "index", "n_symbols": len(data), "load_begin": LOAD_BEGIN}
        out_path = os.path.join(OUT_DIR, "sweep_test_data_index.pkl")
    else:
        picked, meta = stratified_stock_sample(args.n_symbols, args.seed)
        print(f"sampled {len(picked)} stocks: {dict(meta['board_counts'])}")
        data = load_extended(STOCK_QLIB_PATH, picked, "2026-11-17")
        meta = {"universe": "stock", "load_begin": LOAD_BEGIN, **meta, "n_loaded": len(data),
                "symbols": sorted(data.keys())}
        out_path = os.path.join(OUT_DIR, "sweep_test_data_stock.pkl")

    lens = [len(df) for df in data.values()]
    print(f"kept {len(data)} symbols, rows/symbol min={min(lens)} median={int(np.median(lens))} max={max(lens)}")
    with open(out_path, "wb") as f:
        pickle.dump(data, f)
    with open(out_path.replace(".pkl", ".json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
