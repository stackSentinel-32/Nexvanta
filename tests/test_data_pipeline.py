"""Fixture-based unit and integration tests for StockRescue AI Stage 00 & Stage 01."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data_pipeline import (
    LFS_POINTER_PREFIX,
    RAW_FILE_SPECS,
    process_esci,
    process_instacart,
    process_m5,
    verify_raw_datasets,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
    pq.write_table(table, path)


@pytest.fixture()
def synthetic_raw_tree(tmp_path: Path) -> Path:
    """Create a minimal valid 13-file raw dataset directory tree in tmp_path."""
    raw = tmp_path / "raw"

    # --- M5 ---
    _write_csv(
        raw / "m5" / "calendar.csv",
        [
            {
                "date": "2011-01-29", "wm_yr_wk": 11101, "weekday": "Saturday",
                "wday": 1, "month": 1, "year": 2011, "d": "d_1",
                "event_name_1": None, "event_type_1": None,
                "event_name_2": None, "event_type_2": None,
                "snap_CA": 0, "snap_TX": 0, "snap_WI": 0,
            },
            {
                "date": "2011-01-30", "wm_yr_wk": 11101, "weekday": "Sunday",
                "wday": 2, "month": 1, "year": 2011, "d": "d_2",
                "event_name_1": "SuperBowl", "event_type_1": "Sporting",
                "event_name_2": None, "event_type_2": None,
                "snap_CA": 1, "snap_TX": 0, "snap_WI": 1,
            },
        ],
    )
    sales_rows = [
        {
            "id": "FOODS_1_001_CA_1_evaluation", "item_id": "FOODS_1_001",
            "dept_id": "FOODS_1", "cat_id": "FOODS", "store_id": "CA_1",
            "state_id": "CA", "d_1": 0, "d_2": 3,
        },
        {
            "id": "FOODS_1_002_CA_1_evaluation", "item_id": "FOODS_1_002",
            "dept_id": "FOODS_1", "cat_id": "FOODS", "store_id": "CA_1",
            "state_id": "CA", "d_1": 5, "d_2": 0,
        },
    ]
    _write_csv(raw / "m5" / "sales_train_evaluation.csv", sales_rows)
    _write_csv(raw / "m5" / "sales_train_validation.csv", sales_rows)
    # Deliberately omit price for FOODS_1_002 to verify NULL price preservation
    _write_csv(
        raw / "m5" / "sell_prices.csv",
        [{"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": 11101, "sell_price": 2.50}],
    )

    # --- Instacart ---
    _write_csv(raw / "instacart" / "aisles.csv", [{"aisle_id": 24, "aisle": "fresh fruits"}])
    _write_csv(raw / "instacart" / "departments.csv", [{"department_id": 4, "department": "produce"}])
    _write_csv(
        raw / "instacart" / "products.csv",
        [
            {"product_id": 101, "product_name": "Banana", "aisle_id": 24, "department_id": 4},
            {"product_id": 102, "product_name": "Apple", "aisle_id": 24, "department_id": 4},
        ],
    )
    _write_csv(
        raw / "instacart" / "orders.csv",
        [
            {"order_id": 1, "user_id": 10, "eval_set": "prior", "order_number": 1, "order_dow": 2, "order_hour_of_day": "08", "days_since_prior_order": None},
            {"order_id": 2, "user_id": 10, "eval_set": "train", "order_number": 2, "order_dow": 3, "order_hour_of_day": "14", "days_since_prior_order": 7.0},
            {"order_id": 3, "user_id": 20, "eval_set": "prior", "order_number": 1, "order_dow": 1, "order_hour_of_day": "09", "days_since_prior_order": None},
        ],
    )
    _write_csv(
        raw / "instacart" / "order_products__prior.csv",
        [
            {"order_id": 1, "product_id": 101, "add_to_cart_order": 1, "reordered": 0},
            {"order_id": 3, "product_id": 102, "add_to_cart_order": 1, "reordered": 0},
        ],
    )
    _write_csv(
        raw / "instacart" / "order_products__train.csv",
        [{"order_id": 2, "product_id": 101, "add_to_cart_order": 1, "reordered": 1}],
    )

    # --- ESCI ---
    _write_parquet(
        raw / "esci" / "shopping_queries_dataset_examples.parquet",
        [
            {
                "example_id": 1, "query": "organic milk", "query_id": 10,
                "product_id": "B001", "product_locale": "us", "esci_label": "E",
                "small_version": 1, "large_version": 1, "split": "train",
            },
            {
                "example_id": 2, "query": "organic milk", "query_id": 10,
                "product_id": "B002", "product_locale": "us", "esci_label": "S",
                "small_version": 1, "large_version": 1, "split": "test",
            },
            {
                "example_id": 3, "query": "leche", "query_id": 11,
                "product_id": "B003", "product_locale": "es", "esci_label": "E",
                "small_version": 1, "large_version": 1, "split": "train",
            },
        ],
    )
    _write_parquet(
        raw / "esci" / "shopping_queries_dataset_products.parquet",
        [
            {
                "product_id": "B001", "product_title": "Whole Milk",
                "product_description": None, "product_bullet_point": None,
                "product_brand": "Acme", "product_color": None, "product_locale": "us",
            },
            {
                "product_id": "B002", "product_title": "Almond Milk",
                "product_description": "Plant based", "product_bullet_point": "Unsweetened",
                "product_brand": None, "product_color": "White", "product_locale": "us",
            },
            {
                "product_id": "B003", "product_title": "Leche Entera",
                "product_description": None, "product_bullet_point": None,
                "product_brand": None, "product_color": None, "product_locale": "es",
            },
        ],
    )
    _write_csv(
        raw / "esci" / "shopping_queries_dataset_sources.csv",
        [{"query_id": 10, "source": "other"}],
    )
    return raw


def test_verify_raw_datasets_passes_valid_tree(synthetic_raw_tree: Path) -> None:
    report = verify_raw_datasets(raw_dir=synthetic_raw_tree)
    assert report["all_passed"] is True
    assert report["passed_files"] == len(RAW_FILE_SPECS)


def test_verify_detects_missing_file_and_missing_column(synthetic_raw_tree: Path) -> None:
    (synthetic_raw_tree / "instacart" / "aisles.csv").unlink()
    _write_csv(synthetic_raw_tree / "instacart" / "departments.csv", [{"department_id": 1}])

    report = verify_raw_datasets(raw_dir=synthetic_raw_tree)
    assert report["all_passed"] is False
    assert report["failed_files"] == 2


def test_verify_detects_lfs_pointer_and_invalid_parquet(synthetic_raw_tree: Path) -> None:
    ex_path = synthetic_raw_tree / "esci" / "shopping_queries_dataset_examples.parquet"
    ex_path.write_bytes(LFS_POINTER_PREFIX + b"\noid sha256:abc\nsize 123\n")

    prod_path = synthetic_raw_tree / "esci" / "shopping_queries_dataset_products.parquet"
    prod_path.write_bytes(b"NOT_A_PARQUET_FILE")

    report = verify_raw_datasets(raw_dir=synthetic_raw_tree)
    assert report["all_passed"] is False
    assert any("Git LFS pointer" in err for err in report["errors"])
    assert any("shopping_queries_dataset_products.parquet" in err for err in report["errors"])


def test_process_m5_unpivot_joins_zero_sales_and_null_prices(
    synthetic_raw_tree: Path, tmp_path: Path
) -> None:
    processed = tmp_path / "processed"
    stats = process_m5(raw_dir=synthetic_raw_tree, processed_dir=processed, sample=False)
    assert stats["rows"] == 4  # 2 series * 2 days
    assert stats["duplicate_keys"] == 0
    assert stats["zero_sales_rows"] == 2
    assert stats["missing_prices_null"] == 2

    df = pd.read_parquet(processed / "m5_sales.parquet")
    assert set(df["units_sold"]) == {0, 3, 5}
    assert df.loc[df["item_id"] == "FOODS_1_002", "sell_price"].isna().all()


def test_process_m5_prevents_duplicate_join_multiplication(
    synthetic_raw_tree: Path, tmp_path: Path
) -> None:
    # Inject duplicate calendar key
    cal_p = synthetic_raw_tree / "m5" / "calendar.csv"
    df_cal = pd.read_csv(cal_p)
    pd.concat([df_cal, df_cal.iloc[[0]]], ignore_index=True).to_csv(cal_p, index=False)

    with pytest.raises(ValueError, match="duplicate day keys"):
        process_m5(raw_dir=synthetic_raw_tree, processed_dir=tmp_path / "processed")


def test_process_instacart_joins_splits_and_fk_validation(
    synthetic_raw_tree: Path, tmp_path: Path
) -> None:
    processed = tmp_path / "processed"
    stats = process_instacart(raw_dir=synthetic_raw_tree, processed_dir=processed, sample=False)
    assert stats["rows"] == 3
    assert stats["duplicate_keys"] == 0

    df = pd.read_parquet(processed / "instacart_baskets.parquet")
    assert set(df["eval_set"]) == {"prior", "train"}
    assert set(df["source_split"]) == {"prior", "train"}
    assert df.loc[df["order_number"] == 1, "days_since_prior_order"].isna().all()

    # Inject unmatched foreign key
    _write_csv(
        synthetic_raw_tree / "instacart" / "order_products__train.csv",
        [{"order_id": 9999, "product_id": 101, "add_to_cart_order": 1, "reordered": 0}],
    )
    with pytest.raises(ValueError, match="unmatched foreign keys"):
        process_instacart(
            raw_dir=synthetic_raw_tree,
            processed_dir=processed,
            sample=False,
            overwrite=True,
        )


def test_process_esci_locale_join_labels_and_missing_text(
    synthetic_raw_tree: Path, tmp_path: Path
) -> None:
    processed = tmp_path / "processed"
    stats = process_esci(raw_dir=synthetic_raw_tree, processed_dir=processed, locale="us")
    assert stats["rows"] == 2
    assert stats["empty_product_text"] == 0

    df = pd.read_parquet(processed / "esci_relevance.parquet")
    assert set(df["product_locale"]) == {"us"}
    assert set(df["split"]) == {"train", "test"}
    assert df["product_text"].notna().all()

    # Invalid label detection
    _write_parquet(
        synthetic_raw_tree / "esci" / "shopping_queries_dataset_examples.parquet",
        [
            {
                "example_id": 1, "query": "milk", "query_id": 10,
                "product_id": "B001", "product_locale": "us", "esci_label": "Z",
                "small_version": 1, "large_version": 1, "split": "train",
            }
        ],
    )
    with pytest.raises(ValueError, match="invalid esci_label"):
        process_esci(
            raw_dir=synthetic_raw_tree,
            processed_dir=processed,
            locale="us",
            overwrite=True,
        )


def test_overwrite_protection_deterministic_sampling_and_raw_preservation(
    synthetic_raw_tree: Path, tmp_path: Path
) -> None:
    processed = tmp_path / "processed"
    raw_before = (synthetic_raw_tree / "m5" / "calendar.csv").read_bytes()

    s1 = process_m5(
        raw_dir=synthetic_raw_tree,
        processed_dir=processed,
        sample=True,
        sample_series=1,
    )
    with pytest.raises(FileExistsError, match="--overwrite"):
        process_m5(
            raw_dir=synthetic_raw_tree,
            processed_dir=processed,
            sample=True,
            sample_series=1,
            overwrite=False,
        )

    s2 = process_m5(
        raw_dir=synthetic_raw_tree,
        processed_dir=processed,
        sample=True,
        sample_series=1,
        overwrite=True,
    )
    assert s1["rows"] == s2["rows"] == 2
    df1 = pd.read_parquet(processed / "samples" / "m5_sales_sample.parquet")
    assert len(df1["item_id"].unique()) == 1
    assert (synthetic_raw_tree / "m5" / "calendar.csv").read_bytes() == raw_before
