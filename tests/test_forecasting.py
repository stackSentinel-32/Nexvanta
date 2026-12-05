"""Focused unit tests for Stage 02 M5 demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecasting import (
    FEATURE_COLS,
    build_features,
    compute_metrics,
    extract_category_levels,
    forecast_recursive,
    predict_moving_average,
    predict_seasonal_naive,
    split_chronological,
)


def _make_series_df(
    n_days: int = 70,
    series_ids: tuple[tuple[str, str], ...] = (("ITEM_A", "CA_1"), ("ITEM_B", "TX_1")),
) -> pd.DataFrame:
    dates = pd.date_range("2016-01-01", periods=n_days, freq="D")
    rows = []
    for item_id, store_id in series_ids:
        state_id = store_id.split("_")[0]
        base = 10 if item_id == "ITEM_A" else 100
        for idx, d in enumerate(dates):
            rows.append(
                {
                    "item_id": item_id,
                    "dept_id": "FOODS_1",
                    "cat_id": "FOODS",
                    "store_id": store_id,
                    "state_id": state_id,
                    "day_id": f"d_{idx + 1}",
                    "date": d,
                    "units_sold": base + (idx % 7),
                    "sell_price": 2.50 if item_id == "ITEM_A" else 5.00,
                    "wm_yr_wk": 11601 + (idx // 7),
                    "weekday": d.day_name(),
                    "wday": ((d.day_of_week + 2) % 7) + 1,
                    "month": d.month,
                    "year": d.year,
                    "event_name_1": None,
                    "event_type_1": None,
                    "event_name_2": None,
                    "event_type_2": None,
                    "snap_CA": 0,
                    "snap_TX": 0,
                    "snap_WI": 0,
                }
            )
    return pd.DataFrame(rows)


def test_lag_and_rolling_feature_correctness_and_group_isolation() -> None:
    df = _make_series_df(n_days=35)
    feat = build_features(df)

    a = feat[(feat["item_id"] == "ITEM_A") & (feat["store_id"] == "CA_1")].reset_index(drop=True)
    b = feat[(feat["item_id"] == "ITEM_B") & (feat["store_id"] == "TX_1")].reset_index(drop=True)

    # First row of each series has no lag_1 or rolling_mean_7 (group isolation)
    assert pd.isna(a.loc[0, "lag_1"])
    assert pd.isna(b.loc[0, "lag_1"])
    assert pd.isna(b.loc[0, "rolling_mean_7"])

    # Day 1's lag_1 equals day 0's units_sold (10 for ITEM_A, 100 for ITEM_B)
    assert a.loc[1, "lag_1"] == 10
    assert b.loc[1, "lag_1"] == 100

    # Shifted rolling_mean_7 at index 7 uses indices 0..6 (10..16 -> mean 13.0), excluding index 7
    assert a.loc[7, "rolling_mean_7"] == pytest.approx(13.0)
    assert a.loc[7, "rolling_std_7"] == pytest.approx(np.std([10, 11, 12, 13, 14, 15, 16], ddof=1))
    assert b.loc[7, "rolling_mean_7"] == pytest.approx(103.0)


def test_chronological_splits_have_no_overlap() -> None:
    df = _make_series_df(n_days=90)
    train_df, val_df, test_df = split_chronological(df, val_days=14, test_days=14)

    assert train_df["date"].max() < val_df["date"].min()
    assert val_df["date"].max() < test_df["date"].min()
    assert val_df["date"].nunique() == 14
    assert test_df["date"].nunique() == 14


class _DummyBooster:
    """Mock LightGBM booster that returns negative and positive values from lag_1."""

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        assert list(x.columns) == FEATURE_COLS
        # Return negative for ITEM_A to test non-negative clipping, positive for ITEM_B
        return np.where(x["item_id"].astype(str) == "ITEM_A", -5.0, x["lag_1"].fillna(0.0) + 1.0)


def test_recursive_multistep_leakage_prevention_and_non_negative_clipping() -> None:
    df = _make_series_df(n_days=70)
    feat = build_features(df)
    levels = extract_category_levels(feat)

    cutoff = df["date"].max() - pd.Timedelta(days=6)
    history = df[df["date"] < cutoff].copy()
    future_clean = df[df["date"] >= cutoff].copy()

    # Corrupt future units_sold to verify forecast_recursive never reads actual future targets
    future_corrupted = future_clean.copy()
    future_corrupted["units_sold"] = 999999

    booster = _DummyBooster()
    pred_a = forecast_recursive(booster, history, future_clean, levels)
    pred_b = forecast_recursive(booster, history, future_corrupted, levels)

    pd.testing.assert_frame_equal(pred_a, pred_b)
    assert len(pred_a) == 14  # 2 series * 7 days
    assert (pred_a["predicted_units_sold"] >= 0.0).all()

    # For ITEM_B, recursive step adds +1 each day starting from last history lag_1 (day 62 -> 106)
    b_preds = pred_a[pred_a["item_id"] == "ITEM_B"].sort_values("date")["predicted_units_sold"].tolist()
    assert b_preds == [107.0, 108.0, 109.0, 110.0, 111.0, 112.0, 113.0]


def test_baselines_and_metrics_calculation() -> None:
    df = _make_series_df(n_days=42, series_ids=(("ITEM_A", "CA_1"),))
    cutoff = df["date"].max() - pd.Timedelta(days=6)
    history = df[df["date"] < cutoff].copy()
    future = df[df["date"] >= cutoff].copy()

    sn = predict_seasonal_naive(history, future, season_length=7)
    ma = predict_moving_average(history, future, window=28)
    assert len(sn) == 7
    assert len(ma) == 7
    assert (sn["predicted_units_sold"] >= 0.0).all()
    assert (ma["predicted_units_sold"] >= 0.0).all()

    # Exact metric check with negative prediction clipped to 0
    m = compute_metrics(y_true=[2.0, 4.0], y_pred=[-1.0, 6.0])
    # Clipped preds: [0.0, 6.0]; errors: [-2.0, +2.0]
    assert m["mae"] == pytest.approx(2.0)
    assert m["rmse"] == pytest.approx(2.0)
    assert m["wape"] == pytest.approx(4.0 / 6.0)
    assert m["bias"] == pytest.approx(0.0)
