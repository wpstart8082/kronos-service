"""Rolling close-price accuracy backtest for one MongoDB index.

Compares the original Kronos checkpoints with the A-share fine-tuned checkpoints
using identical windows and inference settings. Every origin uses only its
trailing context; horizons are measured in trading rows, not calendar days.

Run inside kronos-finetune from /workspace:
    python finetune/backtest_index_accuracy.py --code 399001 --model base
    python finetune/backtest_index_accuracy.py --code 399001 --model as-base
    python finetune/backtest_index_accuracy.py --code 399001 --model all
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FEATURES = ["open", "high", "low", "close", "vol", "amt"]
TIME_FEATURES = ["minute", "hour", "weekday", "day", "month"]
MODELS = {
    "base": {
        "tokenizer": "/workspace/models/Kronos-Tokenizer-base",
        "model": "/workspace/models/Kronos-base",
    },
    "as-base": {
        "tokenizer": "/workspace/models/Kronos-Tokenizer-AS-v1",
        "model": "/workspace/models/Kronos-AS-v1",
    },
}


def load_mongo_index(code, mongo_uri=None, mongo_db=None):
    from pymongo import MongoClient
    from data_prep.export_indices_to_qlib import DEFAULT_DB, DEFAULT_URI

    uri = mongo_uri or os.environ.get("MONGO_URI", DEFAULT_URI)
    db_name = mongo_db or os.environ.get("MONGO_DB", DEFAULT_DB)
    client = MongoClient(uri, serverSelectionTimeoutMS=10000)
    try:
        docs = list(
            client[db_name]["index_daily_quotes"]
            .find({"code": code}, {"_id": 0})
            .sort("trade_date", 1)
        )
    finally:
        client.close()
    if not docs:
        raise ValueError(f"No MongoDB daily rows found for index {code}")

    df = pd.DataFrame(docs)
    df["datetime"] = pd.to_datetime(df["trade_date"].astype(str).str[:10])
    df = df.drop_duplicates("datetime", keep="last").sort_values("datetime").set_index("datetime")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("open", "high", "low"):
        df[col] = df[col].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)
    df["vol"] = df["volume"]
    df["amt"] = (df["open"] + df["high"] + df["low"] + df["close"]) / 4 * df["vol"]
    df = df[FEATURES].replace([np.inf, -np.inf], np.nan).dropna()
    if df.empty or not df.index.is_monotonic_increasing:
        raise ValueError(f"Invalid cleaned series for index {code}")
    return df


def time_features(index):
    return np.column_stack(
        [
            index.minute,
            index.hour,
            index.weekday,
            index.day,
            index.month,
        ]
    ).astype(np.float32)


def build_windows(df, lookback=90, max_horizon=5, eval_start="2025-07-01", clip=5.0):
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    if max_horizon < 1:
        raise ValueError("max_horizon must be positive")

    eval_start = pd.Timestamp(eval_start)
    window = lookback + max_horizon
    x_values, x_stamps, y_stamps = [], [], []
    origins, target_dates, last_closes, actual_closes, means, stds = [], [], [], [], [], []

    for start in range(len(df) - window + 1):
        context = df.iloc[start:start + lookback]
        future = df.iloc[start + lookback:start + window]
        if context.index[-1] < eval_start:
            continue

        raw = context[FEATURES].to_numpy(dtype=np.float32)
        mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        normalized = np.clip((raw - mean) / (std + 1e-5), -clip, clip)
        x_values.append(normalized)
        x_stamps.append(time_features(context.index))
        y_stamps.append(time_features(future.index))
        origins.append(context.index[-1])
        target_dates.append(future.index.to_numpy())
        last_closes.append(float(context["close"].iloc[-1]))
        actual_closes.append(future["close"].to_numpy(dtype=np.float32))
        means.append(mean)
        stds.append(std)

    if not x_values:
        raise ValueError("No complete evaluation windows; check eval_start and data coverage")
    return {
        "x": np.stack(x_values),
        "x_stamp": np.stack(x_stamps),
        "y_stamp": np.stack(y_stamps),
        "origin": pd.DatetimeIndex(origins),
        "target_date": np.stack(target_dates),
        "last_close": np.asarray(last_closes),
        "actual_close": np.stack(actual_closes),
        "mean": np.stack(means),
        "std": np.stack(stds),
    }


def run_inference(model_name, windows, args):
    import torch
    from model.kronos import Kronos, KronosTokenizer, auto_regressive_inference

    device = torch.device(args.device)
    paths = MODELS[model_name]
    print(f"[{model_name}] tokenizer={paths['tokenizer']} model={paths['model']} device={device}")
    tokenizer = KronosTokenizer.from_pretrained(paths["tokenizer"]).to(device).eval()
    model = Kronos.from_pretrained(paths["model"]).to(device).eval()

    torch.manual_seed(args.seed)
    predicted_close = []
    use_bf16 = device.type == "cuda"
    started = time.time()
    with torch.no_grad():
        for begin in range(0, len(windows["x"]), args.batch_size):
            end = min(begin + args.batch_size, len(windows["x"]))
            x = torch.from_numpy(windows["x"][begin:end]).to(device)
            x_stamp = torch.from_numpy(windows["x_stamp"][begin:end]).to(device)
            y_stamp = torch.from_numpy(windows["y_stamp"][begin:end]).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                prediction = auto_regressive_inference(
                    tokenizer,
                    model,
                    x,
                    x_stamp,
                    y_stamp,
                    max_context=args.max_context,
                    pred_len=args.max_horizon,
                    clip=args.clip,
                    T=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    sample_count=args.sample_count,
                )
            close = prediction[:, -args.max_horizon:, 3]
            close = close * (windows["std"][begin:end, 3] + 1e-5)[:, None]
            close = close + windows["mean"][begin:end, 3, None]
            predicted_close.append(close)
            print(f"[{model_name}] {end}/{len(windows['x'])} windows", flush=True)

    predicted_close = np.concatenate(predicted_close)
    records = []
    for i in range(len(windows["x"])):
        for offset in range(args.max_horizon):
            last_close = windows["last_close"][i]
            actual_close = float(windows["actual_close"][i, offset])
            pred_close = float(predicted_close[i, offset])
            records.append(
                {
                    "model": model_name,
                    "origin_date": windows["origin"][i],
                    "target_date": windows["target_date"][i, offset],
                    "horizon": offset + 1,
                    "last_close": last_close,
                    "predicted_close": pred_close,
                    "actual_close": actual_close,
                    "predicted_return": pred_close / last_close - 1,
                    "actual_return": actual_close / last_close - 1,
                }
            )
    elapsed = time.time() - started
    print(f"[{model_name}] inference completed in {elapsed:.1f}s")
    del tokenizer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(records)


def evaluate_predictions(predictions, horizons=(1, 3, 5)):
    rows = []
    for (model, horizon), group in predictions.groupby(["model", "horizon"], sort=True):
        if horizon not in horizons:
            continue
        error = group["predicted_close"] - group["actual_close"]
        return_error = group["predicted_return"] - group["actual_return"]
        direction_correct = (
            np.sign(group["predicted_return"]) == np.sign(group["actual_return"])
        )
        rows.append(
            {
                "model": model,
                "horizon": int(horizon),
                "n_windows": int(len(group)),
                "first_origin": group["origin_date"].min(),
                "last_origin": group["origin_date"].max(),
                "direction_accuracy": float(direction_correct.mean()),
                "price_mae": float(error.abs().mean()),
                "price_rmse": float(np.sqrt(np.mean(np.square(error)))),
                "price_mape_pct": float((error.abs() / group["actual_close"]).mean() * 100),
                "return_mae_pp": float(return_error.abs().mean() * 100),
                "return_rmse_pp": float(np.sqrt(np.mean(np.square(return_error))) * 100),
                "return_bias_pp": float(return_error.mean() * 100),
            }
        )
    return pd.DataFrame(rows).sort_values(["horizon", "model"]).reset_index(drop=True)


def compare_models(summary, baseline="base", candidate="as-base"):
    metric_cols = [
        "direction_accuracy",
        "price_mae",
        "price_rmse",
        "price_mape_pct",
        "return_mae_pp",
        "return_rmse_pp",
        "return_bias_pp",
    ]
    base = summary[summary["model"] == baseline].set_index("horizon")
    tuned = summary[summary["model"] == candidate].set_index("horizon")
    common = base.index.intersection(tuned.index)
    comparison = pd.DataFrame({"horizon": common})
    comparison["n_windows"] = base.loc[common, "n_windows"].to_numpy()
    for metric in metric_cols:
        comparison[f"{baseline}_{metric}"] = base.loc[common, metric].to_numpy()
        comparison[f"{candidate}_{metric}"] = tuned.loc[common, metric].to_numpy()
        comparison[f"delta_{metric}"] = (
            tuned.loc[common, metric].to_numpy() - base.loc[common, metric].to_numpy()
        )
    comparison["delta_direction_accuracy_pp"] = comparison["delta_direction_accuracy"] * 100
    return comparison


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", default="399001")
    parser.add_argument("--model", choices=["base", "as-base", "all"], default="all")
    parser.add_argument("--eval-start", default="2025-07-01")
    parser.add_argument("--lookback", type=int, default=90)
    parser.add_argument("--max-horizon", type=int, default=5)
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--sample-count", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mongo-uri", default=None)
    parser.add_argument("--mongo-db", default=None)
    parser.add_argument(
        "--output-dir",
        default="/workspace/outputs/backtest_results/sz399001_accuracy_base_vs_as",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_mongo_index(args.code, args.mongo_uri, args.mongo_db)
    windows = build_windows(
        df,
        lookback=args.lookback,
        max_horizon=args.max_horizon,
        eval_start=args.eval_start,
        clip=args.clip,
    )
    print(
        f"data={len(df)} rows {df.index.min().date()}..{df.index.max().date()}; "
        f"evaluation={len(windows['x'])} origins "
        f"{windows['origin'].min().date()}..{windows['origin'].max().date()}"
    )

    model_names = list(MODELS) if args.model == "all" else [args.model]
    all_predictions = []
    for model_name in model_names:
        predictions = run_inference(model_name, windows, args)
        predictions.to_csv(output_dir / f"predictions_{model_name}.csv", index=False)
        all_predictions.append(predictions)

    predictions = pd.concat(all_predictions, ignore_index=True)
    summary = evaluate_predictions(predictions)
    summary.to_csv(output_dir / "accuracy_summary.csv", index=False)
    if set(model_names) == set(MODELS):
        compare_models(summary).to_csv(output_dir / "model_comparison.csv", index=False)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code": args.code,
        "database": args.mongo_db or os.environ.get("MONGO_DB", "tradingagentscn"),
        "collection": "index_daily_quotes",
        "data_rows": len(df),
        "data_start": str(df.index.min().date()),
        "data_end": str(df.index.max().date()),
        "evaluation_origins": len(windows["x"]),
        "first_origin": str(windows["origin"].min().date()),
        "last_origin": str(windows["origin"].max().date()),
        "models": MODELS,
        "settings": {
            key: getattr(args, key)
            for key in (
                "eval_start",
                "lookback",
                "max_horizon",
                "max_context",
                "temperature",
                "top_p",
                "top_k",
                "sample_count",
                "batch_size",
                "clip",
                "seed",
                "device",
            )
        },
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    display = summary.copy()
    display["direction_accuracy"] = display["direction_accuracy"] * 100
    print(display.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"saved results to {output_dir}")


if __name__ == "__main__":
    main()
