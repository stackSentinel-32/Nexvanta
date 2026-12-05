"""StockRescue AI — Stage 00 & Stage 01 Data Verification and Preprocessing Pipeline.

Provides memory-bounded, disk-backed DuckDB and PyArrow utilities to:
1. Verify raw M5, Instacart, and Amazon ESCI files without loading them into RAM.
2. Inspect schemas, row counts, candidate keys, missing values, and foreign keys.
3. Transform each dataset independently into compressed Parquet files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
VALID_ESCI_LABELS = ("E", "S", "C", "I")


@dataclass(frozen=True)
class RawFileSpec:
    """Expected location and minimum required columns for a raw dataset file."""

    dataset: str
    relative_path: str
    file_format: str
    required_columns: tuple[str, ...]


RAW_FILE_SPECS: tuple[RawFileSpec, ...] = (
    RawFileSpec("m5", "m5/calendar.csv", "csv", ("date", "wm_yr_wk", "weekday", "wday", "month", "year", "d", "snap_CA", "snap_TX", "snap_WI")),
    RawFileSpec("m5", "m5/sales_train_evaluation.csv", "csv", ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d_1")),
    RawFileSpec("m5", "m5/sales_train_validation.csv", "csv", ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d_1")),
    RawFileSpec("m5", "m5/sell_prices.csv", "csv", ("store_id", "item_id", "wm_yr_wk", "sell_price")),
    RawFileSpec("instacart", "instacart/aisles.csv", "csv", ("aisle_id", "aisle")),
    RawFileSpec("instacart", "instacart/departments.csv", "csv", ("department_id", "department")),
    RawFileSpec("instacart", "instacart/orders.csv", "csv", ("order_id", "user_id", "eval_set", "order_number", "order_dow", "order_hour_of_day", "days_since_prior_order")),
    RawFileSpec("instacart", "instacart/order_products__prior.csv", "csv", ("order_id", "product_id", "add_to_cart_order", "reordered")),
    RawFileSpec("instacart", "instacart/order_products__train.csv", "csv", ("order_id", "product_id", "add_to_cart_order", "reordered")),
    RawFileSpec("instacart", "instacart/products.csv", "csv", ("product_id", "product_name", "aisle_id", "department_id")),
    RawFileSpec("esci", "esci/shopping_queries_dataset_examples.parquet", "parquet", ("example_id", "query", "query_id", "product_id", "product_locale", "esci_label", "small_version", "large_version", "split")),
    RawFileSpec("esci", "esci/shopping_queries_dataset_products.parquet", "parquet", ("product_id", "product_title", "product_description", "product_bullet_point", "product_brand", "product_color", "product_locale")),
    RawFileSpec("esci", "esci/shopping_queries_dataset_sources.csv", "csv", ("query_id", "source")),
)


def is_git_lfs_pointer(file_path: Path) -> bool:
    """Return True if a file begins with a Git LFS pointer header."""
    with file_path.open("rb") as handle:
        header = handle.read(len(LFS_POINTER_PREFIX) + 16)
    return header.startswith(LFS_POINTER_PREFIX)


def _sql_path(path: Path) -> str:
    """Format a filesystem path safely for DuckDB SQL string literals."""
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def check_disk_space(target_dir: Path, required_gb: float) -> None:
    """Verify sufficient free disk space exists before running large ETL jobs."""
    target_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(target_dir).free
    free_gb = free_bytes / (1024**3)
    if free_gb < required_gb:
        raise RuntimeError(
            f"Insufficient disk space in {target_dir}: {free_gb:.2f} GB free, "
            f"but {required_gb:.2f} GB required."
        )


def create_duckdb_connection(
    memory_limit: str = "4GB",
    temp_directory: Path | None = None,
    threads: int = 2,
) -> duckdb.DuckDBPyConnection:
    """Create a memory-bounded, disk-spilling DuckDB connection."""
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute(f"SET threads = {int(threads)}")
    con.execute("SET preserve_insertion_order = false")
    if temp_directory is not None:
        temp_directory.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory = '{_sql_path(temp_directory)}'")
    return con


def verify_raw_datasets(
    raw_dir: Path = DEFAULT_RAW_DIR,
    specs: tuple[RawFileSpec, ...] = RAW_FILE_SPECS,
) -> dict[str, Any]:
    """Verify existence, non-LFS content, headers/metadata, and sample readability of raw files.

    Does not load full CSV or Parquet files into RAM.
    """
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    for spec in specs:
        file_path = raw_dir / spec.relative_path
        entry: dict[str, Any] = {
            "dataset": spec.dataset,
            "file": spec.relative_path,
            "format": spec.file_format,
            "exists": file_path.exists(),
            "size_bytes": 0,
            "is_lfs_pointer": False,
            "column_count": 0,
            "missing_columns": [],
            "metadata_rows": None,
            "sample_readable": False,
            "status": "FAIL",
        }

        if not file_path.exists():
            errors.append(f"Missing file: {file_path}")
            results.append(entry)
            continue

        size_bytes = file_path.stat().st_size
        entry["size_bytes"] = size_bytes
        if size_bytes == 0:
            errors.append(f"Empty file: {file_path}")
            results.append(entry)
            continue

        if is_git_lfs_pointer(file_path):
            entry["is_lfs_pointer"] = True
            errors.append(f"Invalid Git LFS pointer file (not actual data): {file_path}")
            results.append(entry)
            continue

        try:
            if spec.file_format == "csv":
                with file_path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.reader(handle)
                    header = next(reader, None)
                    first_row = next(reader, None)
                if not header:
                    raise ValueError("CSV header is empty.")
                if first_row is None:
                    raise ValueError("CSV contains header only and zero data rows.")
                if len(first_row) != len(header):
                    raise ValueError(
                        f"Sample row column count ({len(first_row)}) != header ({len(header)})."
                    )
                columns = header
                entry["sample_readable"] = True
            elif spec.file_format == "parquet":
                pf = pq.ParquetFile(file_path)
                meta = pf.metadata
                columns = pf.schema_arrow.names
                entry["metadata_rows"] = meta.num_rows
                if meta.num_rows <= 0:
                    raise ValueError("Parquet file has 0 rows.")
                # Read only row group 0 metadata/first batch slice to verify readability
                batch = next(pf.iter_batches(batch_size=5), None)
                if batch is None or batch.num_rows == 0:
                    raise ValueError("Unable to read sample rows from Parquet.")
                entry["sample_readable"] = True
            else:
                raise ValueError(f"Unsupported file format: {spec.file_format}")

            entry["column_count"] = len(columns)
            missing = [col for col in spec.required_columns if col not in columns]
            entry["missing_columns"] = missing
            if missing:
                errors.append(f"Missing required columns in {spec.relative_path}: {missing}")
            else:
                entry["status"] = "PASS"
        except Exception as exc:
            errors.append(f"Verification failed for {spec.relative_path}: {exc}")

        results.append(entry)

    return {
        "raw_dir": str(raw_dir),
        "total_files": len(specs),
        "passed_files": sum(1 for r in results if r["status"] == "PASS"),
        "failed_files": sum(1 for r in results if r["status"] != "PASS"),
        "all_passed": len(errors) == 0,
        "errors": errors,
        "files": results,
    }


def inspect_raw_datasets(
    raw_dir: Path = DEFAULT_RAW_DIR,
    memory_limit: str = "4GB",
) -> dict[str, Any]:
    """Inspect schemas, row counts, keys, missing values, and FK integrity using DuckDB."""
    verification = verify_raw_datasets(raw_dir=raw_dir)
    if not verification["all_passed"]:
        raise RuntimeError(f"Raw dataset verification failed: {verification['errors']}")

    con = create_duckdb_connection(memory_limit=memory_limit)
    try:
        m5_dir = raw_dir / "m5"
        ic_dir = raw_dir / "instacart"
        esci_dir = raw_dir / "esci"

        m5_cal = _sql_path(m5_dir / "calendar.csv")
        m5_eval = _sql_path(m5_dir / "sales_train_evaluation.csv")
        m5_val = _sql_path(m5_dir / "sales_train_validation.csv")
        m5_prices = _sql_path(m5_dir / "sell_prices.csv")

        m5_info = {
            "calendar_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{m5_cal}')").fetchone()[0],
            "eval_series_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{m5_eval}')").fetchone()[0],
            "val_series_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{m5_val}')").fetchone()[0],
            "sell_prices_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{m5_prices}')").fetchone()[0],
            "eval_duplicate_item_store": con.execute(
                f"SELECT COUNT(*) - COUNT(DISTINCT (item_id, store_id)) FROM read_csv_auto('{m5_eval}')"
            ).fetchone()[0],
            "sell_prices_invalid_or_null": con.execute(
                f"SELECT COUNT(*) FILTER (WHERE sell_price IS NULL OR sell_price <= 0) FROM read_csv_auto('{m5_prices}')"
            ).fetchone()[0],
            "sell_prices_duplicate_keys": con.execute(
                f"SELECT COUNT(*) - COUNT(DISTINCT (store_id, item_id, wm_yr_wk)) FROM read_csv_auto('{m5_prices}')"
            ).fetchone()[0],
        }

        ic_orders = _sql_path(ic_dir / "orders.csv")
        ic_prior = _sql_path(ic_dir / "order_products__prior.csv")
        ic_train = _sql_path(ic_dir / "order_products__train.csv")
        ic_products = _sql_path(ic_dir / "products.csv")
        ic_aisles = _sql_path(ic_dir / "aisles.csv")
        ic_depts = _sql_path(ic_dir / "departments.csv")

        ic_info = {
            "orders_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{ic_orders}')").fetchone()[0],
            "prior_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{ic_prior}')").fetchone()[0],
            "train_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{ic_train}')").fetchone()[0],
            "products_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{ic_products}')").fetchone()[0],
            "aisles_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{ic_aisles}')").fetchone()[0],
            "departments_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{ic_depts}')").fetchone()[0],
            "orders_duplicate_order_id": con.execute(
                f"SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM read_csv_auto('{ic_orders}')"
            ).fetchone()[0],
            "orders_null_days_since_prior": con.execute(
                f"SELECT COUNT(*) FILTER (WHERE days_since_prior_order IS NULL) FROM read_csv_auto('{ic_orders}')"
            ).fetchone()[0],
            "prior_unmatched_order_id": con.execute(
                f"SELECT COUNT(*) FROM read_csv_auto('{ic_prior}') op LEFT JOIN read_csv_auto('{ic_orders}') o USING (order_id) WHERE o.order_id IS NULL"
            ).fetchone()[0],
            "prior_unmatched_product_id": con.execute(
                f"SELECT COUNT(*) FROM read_csv_auto('{ic_prior}') op LEFT JOIN read_csv_auto('{ic_products}') p USING (product_id) WHERE p.product_id IS NULL"
            ).fetchone()[0],
        }

        esci_ex = _sql_path(esci_dir / "shopping_queries_dataset_examples.parquet")
        esci_pr = _sql_path(esci_dir / "shopping_queries_dataset_products.parquet")
        esci_src = _sql_path(esci_dir / "shopping_queries_dataset_sources.csv")

        esci_info = {
            "examples_rows": con.execute(f"SELECT COUNT(*) FROM read_parquet('{esci_ex}')").fetchone()[0],
            "products_rows": con.execute(f"SELECT COUNT(*) FROM read_parquet('{esci_pr}')").fetchone()[0],
            "sources_rows": con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{esci_src}')").fetchone()[0],
            "examples_duplicate_example_id": con.execute(
                f"SELECT COUNT(*) - COUNT(DISTINCT example_id) FROM read_parquet('{esci_ex}')"
            ).fetchone()[0],
            "products_duplicate_key": con.execute(
                f"SELECT COUNT(*) - COUNT(DISTINCT (product_id, product_locale)) FROM read_parquet('{esci_pr}')"
            ).fetchone()[0],
            "unmatched_examples": con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{esci_ex}') e LEFT JOIN read_parquet('{esci_pr}') p ON e.product_id = p.product_id AND e.product_locale = p.product_locale WHERE p.product_id IS NULL"
            ).fetchone()[0],
            "invalid_esci_labels": con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{esci_ex}') WHERE esci_label NOT IN ('E', 'S', 'C', 'I') OR esci_label IS NULL"
            ).fetchone()[0],
        }

        return {"m5": m5_info, "instacart": ic_info, "esci": esci_info}
    finally:
        con.close()


def resolve_output_path(processed_dir: Path, filename: str, sample: bool) -> Path:
    """Return separate output paths for sample vs full processed Parquet files."""
    if sample:
        stem = Path(filename).stem
        return processed_dir / "samples" / f"{stem}_sample.parquet"
    return processed_dir / filename


def _prepare_output_paths(target_path: Path, overwrite: bool) -> Path:
    """Guard against accidental overwrite and return a temporary staging path."""
    if target_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {target_path}. Pass --overwrite to replace it."
        )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    return target_path.with_suffix(".tmp.parquet")


def validate_processed_output(
    parquet_path: Path,
    required_columns: tuple[str, ...],
    min_rows: int = 1,
) -> dict[str, Any]:
    """Validate Parquet readability, schema, and row count using PyArrow metadata."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Processed Parquet file not found: {parquet_path}")
    pf = pq.ParquetFile(parquet_path)
    num_rows = pf.metadata.num_rows
    columns = pf.schema_arrow.names
    missing = [c for c in required_columns if c not in columns]
    if missing:
        raise ValueError(f"Processed file {parquet_path} missing columns: {missing}")
    if num_rows < min_rows:
        raise ValueError(f"Processed file {parquet_path} has {num_rows} rows (< {min_rows}).")
    batch = next(pf.iter_batches(batch_size=5), None)
    if batch is None or batch.num_rows == 0:
        raise ValueError(f"Processed file {parquet_path} failed sample batch read.")
    return {
        "path": str(parquet_path),
        "rows": num_rows,
        "columns": len(columns),
        "size_bytes": parquet_path.stat().st_size,
    }


def _publish_temp_parquet(
    tmp_path: Path,
    target_path: Path,
    required_columns: tuple[str, ...],
) -> dict[str, Any]:
    """Validate temporary Parquet file and atomically publish it to target_path."""
    try:
        stats = validate_processed_output(tmp_path, required_columns=required_columns)
        os.replace(tmp_path, target_path)
        stats["path"] = str(target_path)
        stats["size_bytes"] = target_path.stat().st_size
        return stats
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def process_m5(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    sample: bool = False,
    sample_series: int = 100,
    overwrite: bool = False,
    memory_limit: str = "4GB",
) -> dict[str, Any]:
    """Transform Walmart M5 wide daily sales into long-format daily observations.

    Uses sales_train_evaluation.csv as the canonical historical source (never appending
    sales_train_validation.csv), unpivots d_1..d_N, and left-joins calendar and sell_prices.
    """
    t0 = time.perf_counter()
    target_path = resolve_output_path(processed_dir, "m5_sales.parquet", sample=sample)
    tmp_path = _prepare_output_paths(target_path, overwrite=overwrite)
    check_disk_space(target_path.parent, required_gb=0.2 if sample else 3.0)

    m5_dir = raw_dir / "m5"
    eval_path = m5_dir / "sales_train_evaluation.csv"
    val_path = m5_dir / "sales_train_validation.csv"
    cal_path = m5_dir / "calendar.csv"
    prices_path = m5_dir / "sell_prices.csv"

    for p in (eval_path, val_path, cal_path, prices_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing M5 raw file: {p}")

    tmp_work_dir = processed_dir / ".duckdb_tmp" / f"m5_{'sample' if sample else 'full'}_{os.getpid()}"
    tmp_work_dir.mkdir(parents=True, exist_ok=True)
    con = create_duckdb_connection(
        memory_limit=memory_limit,
        temp_directory=tmp_work_dir,
    )
    try:
        series_limit_sql = f"ORDER BY id LIMIT {int(sample_series)}" if sample else ""
        src_parquet = tmp_work_dir / "m5_src.parquet"
        con.execute(
            f"""
            COPY (
                SELECT * FROM read_csv_auto('{_sql_path(eval_path)}')
                {series_limit_sql}
            ) TO '{_sql_path(src_parquet)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        raw_series_count = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{_sql_path(src_parquet)}')"
        ).fetchone()[0]

        # Count d_* columns from schema
        cols_info = con.execute(
            f"DESCRIBE SELECT * FROM read_parquet('{_sql_path(src_parquet)}')"
        ).fetchall()
        day_cols = [row[0] for row in cols_info if row[0].startswith("d_") and row[0][2:].isdigit()]
        if not day_cols:
            raise ValueError("No daily sales columns (d_1, d_2, ...) found in M5 evaluation file.")
        expected_long_rows = raw_series_count * len(day_cols)

        # Unpivot in batches of 200 day columns to keep DuckDB memory usage bounded
        batch_size = 200
        batch_dir = tmp_work_dir / "unpivot_batches"
        batch_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(0, len(day_cols), batch_size):
            chunk_cols = day_cols[idx : idx + batch_size]
            col_list_sql = ", ".join(f'"{c}"' for c in chunk_cols)
            batch_file = batch_dir / f"batch_{idx // batch_size:03d}.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT
                        item_id,
                        dept_id,
                        cat_id,
                        store_id,
                        state_id,
                        day_id,
                        CAST(units_sold AS INTEGER) AS units_sold
                    FROM (
                        UNPIVOT (
                            SELECT item_id, dept_id, cat_id, store_id, state_id, {col_list_sql}
                            FROM read_parquet('{_sql_path(src_parquet)}')
                        )
                        ON {col_list_sql}
                        INTO
                            NAME day_id
                            VALUE units_sold
                    )
                ) TO '{_sql_path(batch_file)}' (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )

        # Deduplicate safety check on calendar and prices before joining
        cal_dups = con.execute(
            f"SELECT COUNT(*) - COUNT(DISTINCT d) FROM read_csv_auto('{_sql_path(cal_path)}')"
        ).fetchone()[0]
        if cal_dups != 0:
            raise ValueError(f"M5 calendar.csv contains {cal_dups} duplicate day keys.")

        price_dups = con.execute(
            f"SELECT COUNT(*) - COUNT(DISTINCT (store_id, item_id, wm_yr_wk)) FROM read_csv_auto('{_sql_path(prices_path)}')"
        ).fetchone()[0]
        if price_dups != 0:
            raise ValueError(f"M5 sell_prices.csv contains {price_dups} duplicate (store_id, item_id, wm_yr_wk) keys.")

        batches_glob = _sql_path(batch_dir / "*.parquet")
        con.execute(
            f"""
            COPY (
                SELECT
                    u.item_id,
                    u.dept_id,
                    u.cat_id,
                    u.store_id,
                    u.state_id,
                    u.day_id,
                    CAST(c.date AS DATE) AS date,
                    u.units_sold,
                    CAST(p.sell_price AS DOUBLE) AS sell_price,
                    CAST(c.wm_yr_wk AS INTEGER) AS wm_yr_wk,
                    c.weekday,
                    CAST(c.wday AS SMALLINT) AS wday,
                    CAST(c.month AS SMALLINT) AS month,
                    CAST(c.year AS SMALLINT) AS year,
                    c.event_name_1,
                    c.event_type_1,
                    c.event_name_2,
                    c.event_type_2,
                    CAST(c.snap_CA AS TINYINT) AS snap_CA,
                    CAST(c.snap_TX AS TINYINT) AS snap_TX,
                    CAST(c.snap_WI AS TINYINT) AS snap_WI
                FROM read_parquet('{batches_glob}') u
                LEFT JOIN read_csv_auto('{_sql_path(cal_path)}') c
                    ON u.day_id = c.d
                LEFT JOIN read_csv_auto('{_sql_path(prices_path)}') p
                    ON u.store_id = p.store_id
                    AND u.item_id = p.item_id
                    AND c.wm_yr_wk = p.wm_yr_wk
            ) TO '{_sql_path(tmp_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        # Verify output row count matches expected_long_rows and no duplicate keys
        dup_check = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(*) - COUNT(DISTINCT (item_id, store_id, day_id)) AS dup_keys,
                COUNT(*) FILTER (WHERE date IS NULL) AS missing_dates,
                COUNT(*) FILTER (WHERE sell_price IS NULL) AS missing_prices,
                COUNT(*) FILTER (WHERE units_sold = 0) AS zero_sales_rows
            FROM read_parquet('{_sql_path(tmp_path)}')
            """
        ).fetchone()
        total_rows, dup_keys, missing_dates, missing_prices, zero_sales_rows = dup_check
        if total_rows != expected_long_rows:
            raise ValueError(
                f"M5 row count mismatch: expected {expected_long_rows}, got {total_rows}."
            )
        if dup_keys != 0:
            raise ValueError(f"M5 output has {dup_keys} duplicate (item_id, store_id, day_id) keys.")
        if missing_dates != 0:
            raise ValueError(f"M5 output has {missing_dates} unmatched calendar dates.")
    finally:
        con.close()
        shutil.rmtree(tmp_work_dir, ignore_errors=True)

    required_cols = (
        "item_id", "dept_id", "cat_id", "store_id", "state_id", "day_id",
        "date", "units_sold", "sell_price", "wm_yr_wk", "weekday", "wday",
        "month", "year", "event_name_1", "event_type_1", "event_name_2",
        "event_type_2", "snap_CA", "snap_TX", "snap_WI",
    )
    pub_stats = _publish_temp_parquet(tmp_path, target_path, required_columns=required_cols)
    pub_stats.update(
        {
            "dataset": "m5",
            "sample": sample,
            "raw_series_rows": raw_series_count,
            "day_columns": len(day_cols),
            "duplicate_keys": dup_keys,
            "missing_prices_null": missing_prices,
            "zero_sales_rows": zero_sales_rows,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    )
    return pub_stats


def process_instacart(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    sample: bool = False,
    sample_users: int = 2000,
    overwrite: bool = False,
    memory_limit: str = "4GB",
) -> dict[str, Any]:
    """Process Instacart prior and train order-product records with order and product metadata."""
    t0 = time.perf_counter()
    target_path = resolve_output_path(processed_dir, "instacart_baskets.parquet", sample=sample)
    tmp_path = _prepare_output_paths(target_path, overwrite=overwrite)
    check_disk_space(target_path.parent, required_gb=0.2 if sample else 2.5)

    ic_dir = raw_dir / "instacart"
    orders_p = ic_dir / "orders.csv"
    prior_p = ic_dir / "order_products__prior.csv"
    train_p = ic_dir / "order_products__train.csv"
    products_p = ic_dir / "products.csv"
    aisles_p = ic_dir / "aisles.csv"
    depts_p = ic_dir / "departments.csv"

    for p in (orders_p, prior_p, train_p, products_p, aisles_p, depts_p):
        if not p.exists():
            raise FileNotFoundError(f"Missing Instacart raw file: {p}")

    con = create_duckdb_connection(
        memory_limit=memory_limit,
        temp_directory=processed_dir / ".duckdb_tmp",
    )
    try:
        if sample:
            con.execute(
                f"""
                CREATE OR REPLACE TEMP VIEW ic_orders_src AS
                SELECT * FROM read_csv_auto('{_sql_path(orders_p)}')
                WHERE user_id IN (
                    SELECT DISTINCT user_id
                    FROM read_csv_auto('{_sql_path(orders_p)}')
                    ORDER BY user_id
                    LIMIT {int(sample_users)}
                )
                """
            )
        else:
            con.execute(
                f"""
                CREATE OR REPLACE TEMP VIEW ic_orders_src AS
                SELECT * FROM read_csv_auto('{_sql_path(orders_p)}')
                """
            )

        con.execute(
            f"""
            CREATE OR REPLACE TEMP VIEW ic_order_items AS
            SELECT order_id, product_id, add_to_cart_order, reordered, 'prior' AS source_split
            FROM read_csv_auto('{_sql_path(prior_p)}')
            {"WHERE order_id IN (SELECT order_id FROM ic_orders_src)" if sample else ""}
            UNION ALL
            SELECT order_id, product_id, add_to_cart_order, reordered, 'train' AS source_split
            FROM read_csv_auto('{_sql_path(train_p)}')
            {"WHERE order_id IN (SELECT order_id FROM ic_orders_src)" if sample else ""}
            """
        )

        raw_item_count = con.execute("SELECT COUNT(*) FROM ic_order_items").fetchone()[0]

        # Validate foreign keys before writing
        unmatched = con.execute(
            f"""
            SELECT
                COUNT(*) FILTER (WHERE o.order_id IS NULL) AS missing_orders,
                COUNT(*) FILTER (WHERE p.product_id IS NULL) AS missing_products
            FROM ic_order_items oi
            LEFT JOIN ic_orders_src o ON oi.order_id = o.order_id
            LEFT JOIN read_csv_auto('{_sql_path(products_p)}') p ON oi.product_id = p.product_id
            """
        ).fetchone()
        if unmatched[0] != 0 or unmatched[1] != 0:
            raise ValueError(
                f"Instacart unmatched foreign keys: orders={unmatched[0]}, products={unmatched[1]}"
            )

        con.execute(
            f"""
            COPY (
                SELECT
                    CAST(oi.order_id AS BIGINT) AS order_id,
                    CAST(o.user_id AS BIGINT) AS user_id,
                    CAST(oi.product_id AS INTEGER) AS product_id,
                    p.product_name,
                    CAST(p.aisle_id AS SMALLINT) AS aisle_id,
                    a.aisle,
                    CAST(p.department_id AS SMALLINT) AS department_id,
                    d.department,
                    o.eval_set,
                    oi.source_split,
                    CAST(o.order_number AS SMALLINT) AS order_number,
                    CAST(o.order_dow AS TINYINT) AS order_dow,
                    CAST(o.order_hour_of_day AS TINYINT) AS order_hour_of_day,
                    CAST(o.days_since_prior_order AS DOUBLE) AS days_since_prior_order,
                    CAST(oi.add_to_cart_order AS SMALLINT) AS add_to_cart_order,
                    CAST(oi.reordered AS TINYINT) AS reordered
                FROM ic_order_items oi
                INNER JOIN ic_orders_src o ON oi.order_id = o.order_id
                INNER JOIN read_csv_auto('{_sql_path(products_p)}') p ON oi.product_id = p.product_id
                LEFT JOIN read_csv_auto('{_sql_path(aisles_p)}') a ON p.aisle_id = a.aisle_id
                LEFT JOIN read_csv_auto('{_sql_path(depts_p)}') d ON p.department_id = d.department_id
            ) TO '{_sql_path(tmp_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        checks = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(*) - COUNT(DISTINCT (order_id, product_id)) AS dup_keys,
                COUNT(*) FILTER (WHERE days_since_prior_order IS NULL) AS null_days_since_prior
            FROM read_parquet('{_sql_path(tmp_path)}')
            """
        ).fetchone()
        total_rows, dup_keys, null_days_since_prior = checks
        if total_rows != raw_item_count:
            raise ValueError(
                f"Instacart row count mismatch after joins: expected {raw_item_count}, got {total_rows}."
            )
        if dup_keys != 0:
            raise ValueError(f"Instacart output has {dup_keys} duplicate (order_id, product_id) keys.")
    finally:
        con.close()

    required_cols = (
        "order_id", "user_id", "product_id", "product_name", "aisle_id", "aisle",
        "department_id", "department", "eval_set", "source_split", "order_number",
        "order_dow", "order_hour_of_day", "days_since_prior_order",
        "add_to_cart_order", "reordered",
    )
    pub_stats = _publish_temp_parquet(tmp_path, target_path, required_columns=required_cols)
    pub_stats.update(
        {
            "dataset": "instacart",
            "sample": sample,
            "raw_item_rows": raw_item_count,
            "duplicate_keys": dup_keys,
            "unmatched_foreign_keys": 0,
            "null_days_since_prior_order": null_days_since_prior,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    )
    return pub_stats


def process_esci(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    locale: str = "us",
    sample: bool = False,
    sample_queries: int = 5000,
    overwrite: bool = False,
    memory_limit: str = "4GB",
) -> dict[str, Any]:
    """Process Amazon ESCI examples and product metadata for a configured locale."""
    t0 = time.perf_counter()
    target_path = resolve_output_path(processed_dir, "esci_relevance.parquet", sample=sample)
    tmp_path = _prepare_output_paths(target_path, overwrite=overwrite)
    check_disk_space(target_path.parent, required_gb=0.2 if sample else 2.5)

    esci_dir = raw_dir / "esci"
    examples_p = esci_dir / "shopping_queries_dataset_examples.parquet"
    products_p = esci_dir / "shopping_queries_dataset_products.parquet"
    sources_p = esci_dir / "shopping_queries_dataset_sources.csv"

    for p in (examples_p, products_p, sources_p):
        if not p.exists():
            raise FileNotFoundError(f"Missing ESCI raw file: {p}")
        if is_git_lfs_pointer(p):
            raise ValueError(f"ESCI file is a Git LFS pointer, not real data: {p}")

    safe_locale = locale.replace("'", "''")
    con = create_duckdb_connection(
        memory_limit=memory_limit,
        temp_directory=processed_dir / ".duckdb_tmp",
    )
    try:
        if sample:
            con.execute(
                f"""
                CREATE OR REPLACE TEMP VIEW esci_examples_src AS
                SELECT * FROM read_parquet('{_sql_path(examples_p)}')
                WHERE product_locale = '{safe_locale}'
                  AND query_id IN (
                      SELECT DISTINCT query_id
                      FROM read_parquet('{_sql_path(examples_p)}')
                      WHERE product_locale = '{safe_locale}'
                      ORDER BY query_id
                      LIMIT {int(sample_queries)}
                  )
                """
            )
        else:
            con.execute(
                f"""
                CREATE OR REPLACE TEMP VIEW esci_examples_src AS
                SELECT * FROM read_parquet('{_sql_path(examples_p)}')
                WHERE product_locale = '{safe_locale}'
                """
            )

        raw_example_count = con.execute("SELECT COUNT(*) FROM esci_examples_src").fetchone()[0]
        if raw_example_count == 0:
            raise ValueError(f"No ESCI examples found for product_locale='{locale}'.")

        invalid_labels = con.execute(
            "SELECT COUNT(*) FROM esci_examples_src WHERE esci_label NOT IN ('E', 'S', 'C', 'I') OR esci_label IS NULL"
        ).fetchone()[0]
        if invalid_labels != 0:
            raise ValueError(f"ESCI contains {invalid_labels} invalid esci_label values.")

        prod_dups = con.execute(
            f"""
            SELECT COUNT(*) - COUNT(DISTINCT (product_id, product_locale))
            FROM read_parquet('{_sql_path(products_p)}')
            WHERE product_locale = '{safe_locale}'
            """
        ).fetchone()[0]
        if prod_dups != 0:
            raise ValueError(f"ESCI products has {prod_dups} duplicate (product_id, product_locale) keys.")

        con.execute(
            f"""
            COPY (
                SELECT
                    e.example_id,
                    e.query_id,
                    e.query,
                    e.product_id,
                    e.product_locale,
                    p.product_title,
                    p.product_description,
                    p.product_bullet_point,
                    p.product_brand,
                    p.product_color,
                    CONCAT_WS(
                        ' | ',
                        NULLIF(TRIM(p.product_title), ''),
                        NULLIF(TRIM(p.product_brand), ''),
                        NULLIF(TRIM(p.product_color), ''),
                        NULLIF(TRIM(p.product_bullet_point), ''),
                        NULLIF(TRIM(p.product_description), '')
                    ) AS product_text,
                    e.esci_label,
                    e.split,
                    CAST(e.small_version AS TINYINT) AS small_version,
                    CAST(e.large_version AS TINYINT) AS large_version
                FROM esci_examples_src e
                LEFT JOIN read_parquet('{_sql_path(products_p)}') p
                    ON e.product_id = p.product_id
                    AND e.product_locale = p.product_locale
            ) TO '{_sql_path(tmp_path)}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        checks = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_rows,
                COUNT(*) - COUNT(DISTINCT example_id) AS dup_keys,
                COUNT(*) FILTER (WHERE product_title IS NULL) AS null_titles,
                COUNT(*) FILTER (WHERE product_description IS NULL) AS null_descriptions,
                COUNT(*) FILTER (WHERE product_text IS NULL OR product_text = '') AS empty_product_text
            FROM read_parquet('{_sql_path(tmp_path)}')
            """
        ).fetchone()
        total_rows, dup_keys, null_titles, null_descriptions, empty_product_text = checks
        if total_rows != raw_example_count:
            raise ValueError(
                f"ESCI row count mismatch after join: expected {raw_example_count}, got {total_rows}."
            )
        if dup_keys != 0:
            raise ValueError(f"ESCI output has {dup_keys} duplicate example_id keys.")
    finally:
        con.close()

    required_cols = (
        "example_id", "query_id", "query", "product_id", "product_locale",
        "product_title", "product_description", "product_bullet_point",
        "product_brand", "product_color", "product_text", "esci_label",
        "split", "small_version", "large_version",
    )
    pub_stats = _publish_temp_parquet(tmp_path, target_path, required_columns=required_cols)
    pub_stats.update(
        {
            "dataset": "esci",
            "locale": locale,
            "sample": sample,
            "raw_example_rows": raw_example_count,
            "duplicate_keys": dup_keys,
            "null_titles": null_titles,
            "null_descriptions": null_descriptions,
            "empty_product_text": empty_product_text,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    )
    return pub_stats


def build_cli_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="StockRescue AI — Dataset verification, inspection, and preprocessing CLI."
    )
    parser.add_argument("--verify", action="store_true", help="Verify raw dataset files (Stage 00).")
    parser.add_argument("--inspect", action="store_true", help="Inspect raw schemas and data quality.")
    parser.add_argument(
        "--dataset",
        choices=("m5", "instacart", "esci", "all"),
        help="Dataset to preprocess.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--sample", action="store_true", help="Run deterministic small-sample mode.")
    mode_group.add_argument("--full", action="store_true", help="Run full dataset preprocessing.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing outputs.")
    parser.add_argument("--esci-locale", default="us", help="Locale filter for ESCI (default: us).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--memory-limit", default="4GB", help="DuckDB memory limit (default: 4GB).")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if not (args.verify or args.inspect or args.dataset):
        parser.print_help()
        return 1

    if args.verify:
        report = verify_raw_datasets(raw_dir=args.raw_dir)
        print(json.dumps(report, indent=2))
        if not report["all_passed"]:
            return 1

    if args.inspect:
        report = inspect_raw_datasets(raw_dir=args.raw_dir, memory_limit=args.memory_limit)
        print(json.dumps(report, indent=2))

    if args.dataset:
        use_sample = True if args.sample else False
        if not args.sample and not args.full:
            parser.error("Specify either --sample or --full when using --dataset.")

        targets = ("m5", "instacart", "esci") if args.dataset == "all" else (args.dataset,)
        results = []
        for name in targets:
            if name == "m5":
                res = process_m5(
                    raw_dir=args.raw_dir,
                    processed_dir=args.processed_dir,
                    sample=use_sample,
                    overwrite=args.overwrite,
                    memory_limit=args.memory_limit,
                )
            elif name == "instacart":
                res = process_instacart(
                    raw_dir=args.raw_dir,
                    processed_dir=args.processed_dir,
                    sample=use_sample,
                    overwrite=args.overwrite,
                    memory_limit=args.memory_limit,
                )
            elif name == "esci":
                res = process_esci(
                    raw_dir=args.raw_dir,
                    processed_dir=args.processed_dir,
                    locale=args.esci_locale,
                    sample=use_sample,
                    overwrite=args.overwrite,
                    memory_limit=args.memory_limit,
                )
            results.append(res)
        print(json.dumps(results, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
