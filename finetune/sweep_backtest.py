"""Portfolio backtest for the sweep finalists (qlib TopkDropout, cost-aware).

Selects the top configs per model from metrics_{universe}.csv (ranked by ICIR
at the chosen horizon, deduped per (lookback, T, top_p)), always adds the
historical anchor (lb=90, T=0.6, top_p=0.9, sc=3) x {mean, max} for continuity
with the previous single-config runs, then for each selection rebuilds the
signal DataFrame from the stored npz paths and runs the SAME qlib backtest as
qlib_test.py on three windows (full + two halves, robustness check).

Usage (inside the container, from /workspace/finetune):
    python sweep_backtest.py --universe index --horizon 10 --top 5
    python sweep_backtest.py --universe stock --horizon 10 --top 5
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import qlib
from qlib.config import REG_CN
from qlib.backtest import backtest, executor
from qlib.contrib.evaluate import risk_analysis
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.utils.time import Freq

OUT_ROOT = "/workspace/outputs/param_sweep"
UNIVERSE_CFG = {
    "index": {
        "provider": "/workspace/data/qlib_data/cn_data_indices",
        "topk": 5, "drop": 1, "hold_thresh": 5,
    },
    "stock": {
        "provider": "/workspace/data/qlib_data/cn_data_as",
        "topk": 50, "drop": 5, "hold_thresh": 5,
    },
}
WINDOWS = {
    "full": ("2025-07-01", "2026-11-11"),
    "h1_2025H2_2026Q1": ("2025-07-01", "2026-03-31"),
    "h2_2026Q2_onward": ("2026-04-01", "2026-11-11"),
}
BENCHMARK = "SH000300"


def signal_from_npz(npz_path, sc, signal, h):
    """Signal scores in the normalized-diff space, identical to sweep_metrics."""
    z = np.load(npz_path)
    ts = pd.to_datetime(z["ts"])
    pm = z["preds"][:, :sc, :].mean(axis=1)
    last_n = z["last"]
    if signal == "last":
        score = pm[:, h - 1] - last_n
    elif signal == "mean":
        score = pm[:, :h].mean(axis=1) - last_n
    elif signal == "max":
        score = pm[:, :h].max(axis=1) - last_n
    else:
        score = pm[:, :h].min(axis=1) - last_n
    df = pd.DataFrame({"datetime": ts, "instrument": z["sym"], "score": score})
    pivot = df.pivot_table(index="datetime", columns="instrument", values="score").sort_index()
    series = pivot.stack()
    series.index.names = ["datetime", "instrument"]
    return series.swaplevel().sort_index()


def run_qlib_backtest(signal_series, uc, start, end):
    strategy = TopkDropoutStrategy(
        topk=uc["topk"], n_drop=uc["drop"], hold_thresh=uc["hold_thresh"], signal=signal_series)
    executor_config = {"time_per_step": "day", "generate_portfolio_metrics": True, "delay_execution": True}
    backtest_config = {
        "start_time": start, "end_time": end, "account": 100_000_000, "benchmark": BENCHMARK,
        "exchange_kwargs": {"freq": "day", "limit_threshold": 0.095, "deal_price": "open",
                            "open_cost": 0.001, "close_cost": 0.0015, "min_cost": 5},
        "executor": executor.SimulatorExecutor(**executor_config),
    }
    portfolio_metric_dict, _ = backtest(strategy=strategy, **backtest_config)
    analysis_freq = "{0}{1}".format(*Freq.parse("day"))
    report, _ = portfolio_metric_dict.get(analysis_freq)

    metrics = {}
    for name, ret in (
        ("ex_wo_cost", report["return"] - report["bench"]),
        ("ex_w_cost", report["return"] - report["bench"] - report["cost"]),
    ):
        ra = risk_analysis(ret, freq=analysis_freq)
        metrics[f"{name}_ann"] = float(ra.loc["annualized_return", "risk"])
        metrics[f"{name}_ir"] = float(ra.loc["information_ratio", "risk"])
        metrics[f"{name}_maxdd"] = float(ra.loc["max_drawdown", "risk"])
    curve = pd.DataFrame({
        "cum_ex_w_cost": (report["return"] - report["bench"] - report["cost"]).cumsum(),
        "cum_bench": report["bench"].cumsum(),
    })
    return metrics, curve


def select_finalists(metrics_csv, horizon, top_n):
    df = pd.read_csv(metrics_csv)
    sub = df[df.horizon == horizon].sort_values("ic_ir", ascending=False)
    selected = []
    for model in sub.model.unique():
        m = sub[sub.model == model]
        # one row per (lb, T, p): best (sc, signal) - drop_duplicates keeps the
        # whole row (groupby.first() would mix columns across rows on NaNs)
        best = m.drop_duplicates(subset=["lookback", "T", "top_p"], keep="first")
        for _, r in best.head(top_n).iterrows():
            selected.append(r)
        # anchor rows for continuity with the historical single-config runs
        # NB: bracket access for the "T" column - `.T` on a pandas object is
        # the transpose attribute, not the temperature!
        for sig in ("mean", "max"):
            a = m[(m["lookback"] == 90) & np.isclose(m["T"], 0.6) & np.isclose(m["top_p"], 0.9)
                  & (m["sample_count"] == 3) & (m["signal"] == sig)]
            if len(a):
                r0 = a.iloc[0]
                if not any(s["model"] == r0["model"] and s["lookback"] == 90
                           and np.isclose(s["T"], 0.6) and np.isclose(s["top_p"], 0.9)
                           and s["signal"] == sig for s in selected):
                    selected.append(r0)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--universe", choices=["index", "stock"], required=True)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--top", type=int, default=5, help="configs per model")
    parser.add_argument("--metrics", default=None)
    args = parser.parse_args()

    uc = UNIVERSE_CFG[args.universe]
    metrics_csv = args.metrics or os.path.join(OUT_ROOT, f"metrics_{args.universe}.csv")
    out_dir = os.path.join(OUT_ROOT, f"finalists_{args.universe}")
    os.makedirs(out_dir, exist_ok=True)
    qlib.init(provider_uri=uc["provider"], region=REG_CN)

    selected = select_finalists(metrics_csv, args.horizon, args.top)
    print(f"{len(selected)} finalists:")
    rows, curves = [], {}
    for r in selected:
        T = r["T"]
        tag = (f"{r['model']}_lb{int(r['lookback'])}_T{T}_p{r['top_p']}_sc{int(r['sample_count'])}"
               f"_{r['signal']}_h{args.horizon}")
        npz = os.path.join(OUT_ROOT, args.universe, r["model"],
                           f"pred_lb{int(r['lookback'])}_T{T}_p{r['top_p']}.npz")
        if not os.path.exists(npz):
            print(f"  [skip] {tag}: npz missing")
            continue
        sig_series = signal_from_npz(npz, int(r["sample_count"]), r["signal"], args.horizon)
        for wname, (s, e) in WINDOWS.items():
            try:
                m, curve = run_qlib_backtest(sig_series, uc, s, e)
            except Exception as exc:  # noqa: BLE001 - keep the sweep alive on one bad config
                print(f"  [fail] {tag} {wname}: {exc}")
                continue
            rows.append({"tag": tag, "model": r["model"], "lookback": int(r["lookback"]), "T": T,
                         "top_p": r["top_p"], "sample_count": int(r["sample_count"]), "signal": r["signal"],
                         "horizon": args.horizon, "window": wname,
                         "ic_ir": r["ic_ir"], "dir_acc": r["dir_acc"], **m})
            if wname == "full":
                curves[tag] = curve
            print(f"  {tag} [{wname}] ann_ex_w_cost={m['ex_w_cost_ann']:+.2%} "
                  f"IR={m['ex_w_cost_ir']:.2f} maxDD={m['ex_w_cost_maxdd']:.2%}")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "backtest_results.csv"), index=False)
    if curves:
        ax = None
        for tag, curve in curves.items():
            ax = curve["cum_ex_w_cost"].plot(ax=ax, label=tag, figsize=(13, 7), grid=True)
        if ax is not None:
            ax.legend(fontsize=8)
            ax.set_title(f"{args.universe} finalists: cumulative EXCESS return WITH cost (full window)")
            fig = ax.get_figure()
            fig.savefig(os.path.join(out_dir, "finalists_curves.png"), dpi=150,
                        bbox_inches="tight")
    print(f"saved {os.path.join(out_dir, 'backtest_results.csv')}")


if __name__ == "__main__":
    main()
