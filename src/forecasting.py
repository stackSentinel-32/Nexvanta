"""StockRescue AI — Stage 02: Leakage-Safe M5 Demand Forecasting.

Uses DuckDB/Pandas for deterministic subset loading and per-series feature
engineering, seasonal-naive and moving-average baselines, and LightGBM
regression with recursive 7-day multi-step forecasting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_M5_PATH = PROJECT_ROOT / "dataset" / "processed" / "m5_sales.parquet"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "models" / "forecasting"

GROUP_COLS = ["item_id", "store_id"]
LAG_DAYS = (1, 7, 14, 28)
ROLLING_WINDOWS = (7, 14, 28)
CATEGORICAL_COLS = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "event_name_1",
    "event_type_1",
]
NUMERIC_FEATURE_COLS = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_28",
    "sell_price",
    "price_change_7d",
    "wday",
    "month",
    "year",
    "day_of_month",
    "is_weekend",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_FEATURE_COLS


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def load_m5_subset(
    parquet_path: Path = DEFAULT_M5_PATH,
    n_series: int | None = 100,
) -> pd.DataFrame:
    """Load a deterministic subset of M5 SKU-store series from processed Parquet."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Processed M5 Parquet not found: {parquet_path}")

    con = duckdb.connect(database=":memory:")
    try:
        p_sql = _sql_path(parquet_path)
        if n_series is not None:
            query = f"""
                WITH selected_series AS (
                    SELECT DISTINCT item_id, store_id
                    FROM read_parquet('{p_sql}')
                    ORDER BY item_id, store_id
                    LIMIT {int(n_series)}
                )
                SELECT m.*
                FROM read_parquet('{p_sql}') m
                INNER JOIN selected_series s
                    ON m.item_id = s.item_id AND m.store_id = s.store_id
                ORDER BY m.item_id, m.store_id, m.date
            """
        else:
            query = f"""
                SELECT *
                FROM read_parquet('{p_sql}')
                ORDER BY item_id, store_id, date
            """
        df = con.execute(query).df()
    finally:
        con.close()

    df["date"] = pd.to_datetime(df["date"])
    return df


def build_features(
    df: pd.DataFrame,
    category_levels: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Compute per-SKU-store lag, shifted rolling, calendar, and price features without leakage."""
    out = df.sort_values(GROUP_COLS + ["date"]).copy()
    out["date"] = pd.to_datetime(out["date"])
    grouped_sales = out.groupby(GROUP_COLS, sort=False)["units_sold"]

    for lag in LAG_DAYS:
        out[f"lag_{lag}"] = grouped_sales.shift(lag)

    shifted_sales = grouped_sales.shift(1)
    for window in ROLLING_WINDOWS:
        out[f"rolling_mean_{window}"] = (
            shifted_sales.groupby([out["item_id"], out["store_id"]], sort=False)
            .rolling(window, min_periods=1)
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )

    for window in (7, 28):
        out[f"rolling_std_{window}"] = (
            shifted_sales.groupby([out["item_id"], out["store_id"]], sort=False)
            .rolling(window, min_periods=2)
            .std()
            .reset_index(level=[0, 1], drop=True)
        )

    # Price features (sell_price is a posted weekly price)
    prev_price = out.groupby(GROUP_COLS, sort=False)["sell_price"].shift(7)
    out["price_change_7d"] = out["sell_price"] - prev_price

    # Calendar features
    out["day_of_month"] = out["date"].dt.day.astype("int16")
    out["is_weekend"] = out["wday"].isin([1, 2]).astype("int8")

    # Categorical encoding
    for col in CATEGORICAL_COLS:
        series = out[col].fillna("MISSING").astype(str)
        if category_levels and col in category_levels:
            out[col] = pd.Categorical(series, categories=category_levels[col])
        else:
            out[col] = series.astype("category")

    return out


def extract_category_levels(df: pd.DataFrame) -> dict[str, list[str]]:
    """Extract deterministic category lists for consistent train/inference encoding."""
    return {
        col: df[col].cat.categories.tolist()
        for col in CATEGORICAL_COLS
        if hasattr(df[col], "cat")
    }


def split_chronological(
    df: pd.DataFrame,
    val_days: int = 28,
    test_days: int = 28,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time-series observations chronologically into train, validation, and test."""
    dates = pd.to_datetime(df["date"])
    max_date = dates.max()
    test_start = max_date - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)

    train_df = df.loc[dates < val_start].copy()
    val_df = df.loc[(dates >= val_start) & (dates < test_start)].copy()
    test_df = df.loc[dates >= test_start].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Chronological split produced empty partition(s): "
            f"train={len(train_df)}, val={len(val_df)}, test={len(test_df)}."
        )
    return train_df, val_df, test_df


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute MAE, RMSE, WAPE, and forecast bias with non-negative clipping."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.maximum(np.asarray(y_pred, dtype=np.float64), 0.0)
    err = yp - yt
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = float(np.sum(np.abs(yt)))
    wape = float(np.sum(abs_err) / denom) if denom > 0 else 0.0
    bias = float(np.mean(err))
    return {"mae": mae, "rmse": rmse, "wape": wape, "bias": bias}


def predict_seasonal_naive(
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    season_length: int = 7,
) -> pd.DataFrame:
    """Forecast each future day using the observation from `season_length` days earlier."""
    hist = history_df[GROUP_COLS + ["date", "units_sold"]].sort_values(GROUP_COLS + ["date"]).copy()
    fut = future_df[GROUP_COLS + ["date"]].sort_values(GROUP_COLS + ["date"]).copy()
    fut["date"] = pd.to_datetime(fut["date"])
    hist["date"] = pd.to_datetime(hist["date"])

    # Combine history with NaN placeholders for future so recursive 7-day lookup works for horizon > 7
    fut_placeholder = fut.copy()
    fut_placeholder["units_sold"] = np.nan
    buf = pd.concat([hist, fut_placeholder], ignore_index=True).sort_values(GROUP_COLS + ["date"])

    forecast_dates = sorted(fut["date"].unique())
    preds = []
    for d in forecast_dates:
        ref_date = d - pd.Timedelta(days=season_length)
        ref = buf.loc[buf["date"] == ref_date, GROUP_COLS + ["units_sold"]].rename(
            columns={"units_sold": "predicted_units_sold"}
        )
        cur = buf.loc[buf["date"] == d, GROUP_COLS + ["date"]].merge(ref, on=GROUP_COLS, how="left")
        cur["predicted_units_sold"] = np.maximum(cur["predicted_units_sold"].fillna(0.0), 0.0)
        buf.loc[buf["date"] == d, "units_sold"] = cur["predicted_units_sold"].values
        preds.append(cur)

    return pd.concat(preds, ignore_index=True)


def predict_moving_average(
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    window: int = 28,
) -> pd.DataFrame:
    """Forecast recursively using the trailing `window`-day mean per SKU-store series."""
    hist = history_df[GROUP_COLS + ["date", "units_sold"]].sort_values(GROUP_COLS + ["date"]).copy()
    fut = future_df[GROUP_COLS + ["date"]].sort_values(GROUP_COLS + ["date"]).copy()
    fut["date"] = pd.to_datetime(fut["date"])
    hist["date"] = pd.to_datetime(hist["date"])

    fut_placeholder = fut.copy()
    fut_placeholder["units_sold"] = np.nan
    buf = pd.concat([hist, fut_placeholder], ignore_index=True).sort_values(GROUP_COLS + ["date"])

    forecast_dates = sorted(fut["date"].unique())
    preds = []
    for d in forecast_dates:
        win_start = d - pd.Timedelta(days=window)
        recent = buf.loc[(buf["date"] >= win_start) & (buf["date"] < d)]
        means = (
            recent.groupby(GROUP_COLS, sort=False)["units_sold"]
            .mean()
            .reset_index()
            .rename(columns={"units_sold": "predicted_units_sold"})
        )
        cur = buf.loc[buf["date"] == d, GROUP_COLS + ["date"]].merge(means, on=GROUP_COLS, how="left")
        cur["predicted_units_sold"] = np.maximum(cur["predicted_units_sold"].fillna(0.0), 0.0)
        buf.loc[buf["date"] == d, "units_sold"] = cur["predicted_units_sold"].values
        preds.append(cur)

    return pd.concat(preds, ignore_index=True)


def train_lightgbm_model(
    train_feat: pd.DataFrame,
    val_feat: pd.DataFrame,
    random_state: int = 42,
) -> lgb.Booster:
    """Train a LightGBM regressor with reasonable defaults and early stopping."""
    # Drop initial warmup rows where lag_28 is unavailable in training
    tr = train_feat.dropna(subset=["lag_28"]).copy()
    va = val_feat.dropna(subset=["lag_28"]).copy()

    dtrain = lgb.Dataset(
        tr[FEATURE_COLS],
        label=tr["units_sold"].astype(np.float32),
        categorical_feature=CATEGORICAL_COLS,
        free_raw_data=False,
    )
    dval = lgb.Dataset(
        va[FEATURE_COLS],
        label=va["units_sold"].astype(np.float32),
        categorical_feature=CATEGORICAL_COLS,
        reference=dtrain,
        free_raw_data=False,
    )

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": random_state,
        "n_jobs": 2,
    }
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=500,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    return booster


def forecast_recursive(
    booster: lgb.Booster,
    history_df: pd.DataFrame,
    future_df: pd.DataFrame,
    category_levels: dict[str, list[str]],
) -> pd.DataFrame:
    """Generate leakage-safe multi-step forecasts by feeding each step's prediction forward.

    `future_df` must not expose future `units_sold` to feature construction; any
    `units_sold` column on `future_df` is ignored and overwritten with NaN before stepping.
    """
    hist = history_df.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    fut = future_df.copy()
    fut["date"] = pd.to_datetime(fut["date"])
    fut["units_sold"] = np.nan  # Structurally prevent future target leakage

    # Keep only recent 60 days of history for fast rolling/lag recomputation
    min_hist_date = fut["date"].min() - pd.Timedelta(days=60)
    hist_tail = hist.loc[hist["date"] >= min_hist_date].copy()
    buffer = pd.concat([hist_tail, fut], ignore_index=True).sort_values(GROUP_COLS + ["date"])

    forecast_dates = sorted(fut["date"].unique())
    step_preds = []
    for d in forecast_dates:
        # Build features only up to day d so future rows cannot influence anything
        sub_buf = buffer.loc[buffer["date"] <= d].copy()
        feat_buf = build_features(sub_buf, category_levels=category_levels)
        day_rows = feat_buf.loc[feat_buf["date"] == d].copy()

        raw_pred = booster.predict(day_rows[FEATURE_COLS])
        clipped_pred = np.maximum(raw_pred, 0.0)

        day_out = day_rows[GROUP_COLS + ["date"]].copy()
        day_out["predicted_units_sold"] = clipped_pred
        step_preds.append(day_out)

        # Write predictions back into buffer for subsequent forecast steps
        buffer.loc[buffer["date"] == d, "units_sold"] = (
            buffer.loc[buffer["date"] == d, GROUP_COLS]
            .merge(day_out[GROUP_COLS + ["predicted_units_sold"]], on=GROUP_COLS, how="left")[
                "predicted_units_sold"
            ]
            .values
        )

    return pd.concat(step_preds, ignore_index=True)


def _evaluate_horizon(
    actual_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> dict[str, float]:
    merged = actual_df[GROUP_COLS + ["date", "units_sold"]].merge(
        pred_df[GROUP_COLS + ["date", "predicted_units_sold"]],
        on=GROUP_COLS + ["date"],
        how="inner",
    )
    if len(merged) != len(actual_df):
        raise ValueError(f"Forecast alignment mismatch: {len(merged)} != {len(actual_df)}")
    return compute_metrics(merged["units_sold"], merged["predicted_units_sold"])


def run_training_pipeline(
    m5_path: Path = DEFAULT_M5_PATH,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    n_series: int | None = 100,
    val_days: int = 28,
    test_days: int = 28,
    horizon: int = 7,
) -> dict[str, Any]:
    """Run end-to-end chronological training, validation model selection, and test evaluation."""
    raw_df = load_m5_subset(parquet_path=m5_path, n_series=n_series)
    feat_df = build_features(raw_df)
    category_levels = extract_category_levels(feat_df)

    train_feat, val_feat, test_feat = split_chronological(
        feat_df, val_days=val_days, test_days=test_days
    )
    train_raw, val_raw, test_raw = split_chronological(
        raw_df, val_days=val_days, test_days=test_days
    )

    booster = train_lightgbm_model(train_feat, val_feat)

    # Identical 7-day forecast horizon on validation for model selection
    val_start = val_raw["date"].min()
    val_end = val_start + pd.Timedelta(days=horizon - 1)
    val_horizon_actual = val_raw.loc[val_raw["date"] <= val_end].copy()

    val_preds = {
        "seasonal_naive": predict_seasonal_naive(train_raw, val_horizon_actual),
        "moving_average_28d": predict_moving_average(train_raw, val_horizon_actual, window=28),
        "lightgbm": forecast_recursive(booster, train_raw, val_horizon_actual, category_levels),
    }
    val_metrics = {
        name: _evaluate_horizon(val_horizon_actual, pred_df)
        for name, pred_df in val_preds.items()
    }

    # Select preferred model by lowest validation RMSE
    selected_model = min(val_metrics, key=lambda k: val_metrics[k]["rmse"])

    # Evaluate held-out test 7-day horizon only after model selection
    history_up_to_val = pd.concat([train_raw, val_raw], ignore_index=True)
    test_start = test_raw["date"].min()
    test_end = test_start + pd.Timedelta(days=horizon - 1)
    test_horizon_actual = test_raw.loc[test_raw["date"] <= test_end].copy()

    test_preds = {
        "seasonal_naive": predict_seasonal_naive(history_up_to_val, test_horizon_actual),
        "moving_average_28d": predict_moving_average(history_up_to_val, test_horizon_actual, window=28),
        "lightgbm": forecast_recursive(booster, history_up_to_val, test_horizon_actual, category_levels),
    }
    test_metrics = {
        name: _evaluate_horizon(test_horizon_actual, pred_df)
        for name, pred_df in test_preds.items()
    }

    # Save artifacts
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "lgbm_m5.txt"
    booster.save_model(str(model_path))

    metadata = {
        "n_series": raw_df[GROUP_COLS].drop_duplicates().shape[0],
        "feature_cols": FEATURE_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "category_levels": category_levels,
        "horizon_days": horizon,
        "val_days": val_days,
        "test_days": test_days,
        "train_date_range": [str(train_raw["date"].min().date()), str(train_raw["date"].max().date())],
        "val_date_range": [str(val_raw["date"].min().date()), str(val_raw["date"].max().date())],
        "test_date_range": [str(test_raw["date"].min().date()), str(test_raw["date"].max().date())],
        "best_iteration": int(booster.best_iteration),
    }
    (artifact_dir / "feature_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    results = {
        "selected_model": selected_model,
        "horizon_days": horizon,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "artifacts": {
            "model": str(model_path),
            "metadata": str(artifact_dir / "feature_metadata.json"),
            "metrics": str(artifact_dir / "metrics.json"),
            "sample_forecasts": str(artifact_dir / "sample_forecasts.parquet"),
        },
    }
    (artifact_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    sample_out = test_horizon_actual[GROUP_COLS + ["date", "units_sold"]].merge(
        test_preds[selected_model], on=GROUP_COLS + ["date"], how="inner"
    )
    sample_out.to_parquet(artifact_dir / "sample_forecasts.parquet", index=False)

    return results


def run_inference(
    m5_path: Path = DEFAULT_M5_PATH,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    n_series: int | None = 100,
    horizon: int = 7,
) -> pd.DataFrame:
    """Load saved LightGBM model and produce a `horizon`-day forecast from the latest window."""
    model_path = artifact_dir / "lgbm_m5.txt"
    meta_path = artifact_dir / "feature_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Model artifacts missing in {artifact_dir}. Run training first.")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(model_path))
    raw_df = load_m5_subset(parquet_path=m5_path, n_series=n_series)

    cutoff = raw_df["date"].max() - pd.Timedelta(days=horizon - 1)
    history_df = raw_df.loc[raw_df["date"] < cutoff].copy()
    future_df = raw_df.loc[raw_df["date"] >= cutoff].copy()
    return forecast_recursive(
        booster=booster,
        history_df=history_df,
        future_df=future_df,
        category_levels=metadata["category_levels"],
    )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StockRescue AI — Stage 02 M5 Demand Forecasting")
    sub = parser.add_subparsers(dest="command", required=True)

    tr = sub.add_parser("train", help="Train baselines and LightGBM, select model, and evaluate test.")
    tr.add_argument("--m5-path", type=Path, default=DEFAULT_M5_PATH)
    tr.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    tr.add_argument("--n-series", type=int, default=100)
    tr.add_argument("--horizon", type=int, default=7)

    pr = sub.add_parser("predict", help="Run recursive multi-step inference with saved model.")
    pr.add_argument("--m5-path", type=Path, default=DEFAULT_M5_PATH)
    pr.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    pr.add_argument("--n-series", type=int, default=100)
    pr.add_argument("--horizon", type=int, default=7)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        res = run_training_pipeline(
            m5_path=args.m5_path,
            artifact_dir=args.artifact_dir,
            n_series=args.n_series,
            horizon=args.horizon,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "predict":
        preds = run_inference(
            m5_path=args.m5_path,
            artifact_dir=args.artifact_dir,
            n_series=args.n_series,
            horizon=args.horizon,
        )
        print(preds.head(10).to_string(index=False))
        print(f"Total forecast rows: {len(preds)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
