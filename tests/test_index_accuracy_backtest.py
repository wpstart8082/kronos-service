import numpy as np
import pandas as pd

from finetune.backtest_index_accuracy import (
    FEATURES,
    build_windows,
    compare_models,
    evaluate_predictions,
)


def sample_history(rows=20):
    index = pd.bdate_range("2025-01-01", periods=rows)
    close = np.arange(100.0, 100.0 + rows)
    return pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "vol": np.full(rows, 1000.0),
            "amt": np.full(rows, 100000.0),
        },
        index=index,
    )[FEATURES]


def test_windows_use_only_trailing_context_and_real_future_dates():
    history = sample_history()
    windows = build_windows(history, lookback=5, max_horizon=3, eval_start="2025-01-10")

    assert len(windows["x"]) == 10
    assert windows["origin"][0] == pd.Timestamp("2025-01-10")
    assert windows["target_date"][0, 0] == np.datetime64("2025-01-13")
    assert windows["last_close"][0] == 107.0
    np.testing.assert_array_equal(windows["actual_close"][0], [108.0, 109.0, 110.0])
    np.testing.assert_allclose(windows["x"][0, :, 3].mean(), 0.0, atol=1e-6)

    future_changed = history.copy()
    future_changed.iloc[8:, future_changed.columns.get_loc("close")] += 1000
    rebuilt = build_windows(future_changed, lookback=5, max_horizon=3, eval_start="2025-01-10")
    np.testing.assert_allclose(windows["x"][0], rebuilt["x"][0])


def test_metrics_and_model_comparison():
    predictions = pd.DataFrame(
        [
            {
                "model": "base",
                "origin_date": pd.Timestamp("2025-07-01"),
                "target_date": pd.Timestamp("2025-07-02"),
                "horizon": 1,
                "last_close": 100.0,
                "predicted_close": 101.0,
                "actual_close": 102.0,
                "predicted_return": 0.01,
                "actual_return": 0.02,
            },
            {
                "model": "base",
                "origin_date": pd.Timestamp("2025-07-02"),
                "target_date": pd.Timestamp("2025-07-03"),
                "horizon": 1,
                "last_close": 100.0,
                "predicted_close": 99.0,
                "actual_close": 102.0,
                "predicted_return": -0.01,
                "actual_return": 0.02,
            },
        ]
    )
    tuned = predictions.copy()
    tuned["model"] = "as-base"
    tuned["predicted_close"] = [102.0, 101.0]
    tuned["predicted_return"] = [0.02, 0.01]

    summary = evaluate_predictions(pd.concat([predictions, tuned]))
    base = summary[summary["model"] == "base"].iloc[0]
    assert base["n_windows"] == 2
    assert base["direction_accuracy"] == 0.5
    assert base["price_mae"] == 2.0
    assert base["return_mae_pp"] == 2.0

    comparison = compare_models(summary).iloc[0]
    assert comparison["delta_direction_accuracy_pp"] == 50.0
    assert comparison["delta_price_mae"] == -1.5
