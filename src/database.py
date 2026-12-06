"""StockRescue AI — Stage 05: SQLite Dark Store Inventory & Order Database.

Provides schema initialization with foreign keys enabled, FIFO batch inventory
tracking, atomic stock reservation/commit/release transactions, replenishment
receiving with storage capacity limits, batch expiry, and conservation checks.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import nullcontext
from pathlib import Path
from typing import Any


def get_connection(db_path: Path | str) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled."""
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    """Create all required tables and indexes for the virtual dark store."""
    with conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS stores (
                store_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                storage_capacity INTEGER NOT NULL CHECK(storage_capacity > 0)
            );

            CREATE TABLE IF NOT EXISTS products (
                sku_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                product_type TEXT NOT NULL,
                brand TEXT NOT NULL,
                quantity REAL NOT NULL CHECK(quantity > 0),
                price REAL NOT NULL CHECK(price > 0),
                cost REAL NOT NULL CHECK(cost >= 0),
                dietary_tags TEXT NOT NULL,
                shelf_life_days INTEGER NOT NULL CHECK(shelf_life_days > 0),
                reorder_point INTEGER NOT NULL CHECK(reorder_point >= 0),
                reorder_qty INTEGER NOT NULL CHECK(reorder_qty > 0),
                text TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS inventory_batches (
                batch_id INTEGER PRIMARY KEY AUTOINCREMENT,
                store_id TEXT NOT NULL REFERENCES stores(store_id),
                sku_id TEXT NOT NULL REFERENCES products(sku_id),
                qty_on_hand INTEGER NOT NULL CHECK(qty_on_hand >= 0),
                qty_reserved INTEGER NOT NULL DEFAULT 0 CHECK(qty_reserved >= 0),
                received_day REAL NOT NULL,
                expiry_day REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                store_id TEXT NOT NULL REFERENCES stores(store_id),
                sim_time REAL NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('completed', 'partial', 'abandoned')),
                requested_total_value REAL NOT NULL,
                fulfilled_total_value REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS order_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL REFERENCES orders(order_id),
                requested_sku_id TEXT NOT NULL REFERENCES products(sku_id),
                fulfilled_sku_id TEXT REFERENCES products(sku_id),
                requested_qty INTEGER NOT NULL CHECK(requested_qty > 0),
                fulfilled_qty INTEGER NOT NULL CHECK(fulfilled_qty >= 0),
                unmet_qty INTEGER NOT NULL CHECK(unmet_qty >= 0),
                is_substituted INTEGER NOT NULL DEFAULT 0 CHECK(is_substituted IN (0, 1)),
                unit_price REAL NOT NULL,
                unit_cost REAL NOT NULL,
                outcome TEXT NOT NULL CHECK(outcome IN ('fulfilled', 'substituted', 'partial', 'unmet', 'abandoned'))
            );

            CREATE TABLE IF NOT EXISTS inventory_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                store_id TEXT NOT NULL REFERENCES stores(store_id),
                sku_id TEXT NOT NULL REFERENCES products(sku_id),
                sim_time REAL NOT NULL,
                event_type TEXT NOT NULL CHECK(event_type IN ('initial', 'reserve', 'commit', 'release', 'replenish', 'expire', 'stockout')),
                qty_delta INTEGER NOT NULL,
                note TEXT
            );

            CREATE TABLE IF NOT EXISTS replenishments (
                replenishment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                store_id TEXT NOT NULL REFERENCES stores(store_id),
                sku_id TEXT NOT NULL REFERENCES products(sku_id),
                ordered_at REAL NOT NULL,
                expected_arrival REAL NOT NULL,
                arrived_at REAL,
                ordered_qty INTEGER NOT NULL CHECK(ordered_qty > 0),
                received_qty INTEGER NOT NULL DEFAULT 0 CHECK(received_qty >= 0),
                status TEXT NOT NULL CHECK(status IN ('ordered', 'received', 'capped'))
            );

            CREATE INDEX IF NOT EXISTS idx_batches_store_sku ON inventory_batches(store_id, sku_id);
            CREATE INDEX IF NOT EXISTS idx_events_store_sku ON inventory_events(store_id, sku_id);
            """
        )


def seed_store_and_catalog(
    conn: sqlite3.Connection,
    store_id: str,
    store_name: str,
    storage_capacity: int,
    catalog: list[dict[str, Any]],
    initial_stock_map: dict[str, int],
    sim_time: float = 0.0,
) -> None:
    """Insert store, catalog SKUs, and initial FIFO inventory batches atomically."""
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO stores (store_id, name, storage_capacity) VALUES (?, ?, ?)",
            (store_id, store_name, int(storage_capacity)),
        )
        for sku in catalog:
            conn.execute(
                """
                INSERT OR IGNORE INTO products (
                    sku_id, name, category, product_type, brand, quantity,
                    price, cost, dietary_tags, shelf_life_days,
                    reorder_point, reorder_qty, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sku["product_id"],
                    sku["name"],
                    sku["category"],
                    sku["product_type"],
                    sku["brand"],
                    float(sku["quantity"]),
                    float(sku["price"]),
                    float(sku["cost"]),
                    json.dumps(sku.get("dietary_tags", [])),
                    int(sku["shelf_life_days"]),
                    int(sku["reorder_point"]),
                    int(sku["reorder_qty"]),
                    sku["text"],
                ),
            )
            init_qty = int(initial_stock_map.get(sku["product_id"], 0))
            if init_qty > 0:
                conn.execute(
                    """
                    INSERT INTO inventory_batches (
                        store_id, sku_id, qty_on_hand, qty_reserved, received_day, expiry_day
                    ) VALUES (?, ?, ?, 0, ?, ?)
                    """,
                    (
                        store_id,
                        sku["product_id"],
                        init_qty,
                        float(sim_time / 24.0),
                        float(sim_time / 24.0) + float(sku["shelf_life_days"]),
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO inventory_events (
                        store_id, sku_id, sim_time, event_type, qty_delta, note
                    ) VALUES (?, ?, ?, 'initial', ?, 'Initial store stock')
                    """,
                    (store_id, sku["product_id"], float(sim_time), init_qty),
                )


def get_available_inventory(conn: sqlite3.Connection, store_id: str) -> dict[str, int]:
    """Return unreserved on-hand units per SKU for a store."""
    rows = conn.execute(
        """
        SELECT sku_id, SUM(qty_on_hand - qty_reserved) AS available
        FROM inventory_batches
        WHERE store_id = ? AND (qty_on_hand - qty_reserved) > 0
        GROUP BY sku_id
        """,
        (store_id,),
    ).fetchall()
    return {row["sku_id"]: int(row["available"]) for row in rows}


def get_on_hand_and_on_order(conn: sqlite3.Connection, store_id: str) -> dict[str, tuple[int, int]]:
    """Return (on_hand, on_order) per SKU for replenishment decisions."""
    on_hand_rows = conn.execute(
        """
        SELECT sku_id, SUM(qty_on_hand) AS on_hand
        FROM inventory_batches
        WHERE store_id = ?
        GROUP BY sku_id
        """,
        (store_id,),
    ).fetchall()
    on_order_rows = conn.execute(
        """
        SELECT sku_id, SUM(ordered_qty) AS on_order
        FROM replenishments
        WHERE store_id = ? AND status = 'ordered'
        GROUP BY sku_id
        """,
        (store_id,),
    ).fetchall()
    oh = {r["sku_id"]: int(r["on_hand"]) for r in on_hand_rows}
    oo = {r["sku_id"]: int(r["on_order"]) for r in on_order_rows}
    all_skus = set(oh) | set(oo)
    return {s: (oh.get(s, 0), oo.get(s, 0)) for s in all_skus}


def reserve_stock(
    conn: sqlite3.Connection,
    store_id: str,
    sku_id: str,
    qty: int,
    sim_time: float,
) -> list[tuple[int, int]]:
    """Atomically reserve `qty` units using FIFO expiry order.

    Raises ValueError if available stock is insufficient (prevents overselling).
    """
    if qty <= 0:
        raise ValueError("Reservation quantity must be positive.")

    batches = conn.execute(
        """
        SELECT batch_id, qty_on_hand, qty_reserved
        FROM inventory_batches
        WHERE store_id = ? AND sku_id = ? AND (qty_on_hand - qty_reserved) > 0
        ORDER BY expiry_day ASC, batch_id ASC
        """,
        (store_id, sku_id),
    ).fetchall()

    total_avail = sum(int(b["qty_on_hand"] - b["qty_reserved"]) for b in batches)
    if total_avail < qty:
        raise ValueError(
            f"Insufficient available stock for {sku_id} in {store_id}: "
            f"requested={qty}, available={total_avail}"
        )

    remaining = qty
    reserved_allocs: list[tuple[int, int]] = []
    for b in batches:
        if remaining <= 0:
            break
        avail = int(b["qty_on_hand"] - b["qty_reserved"])
        take = min(avail, remaining)
        conn.execute(
            "UPDATE inventory_batches SET qty_reserved = qty_reserved + ? WHERE batch_id = ?",
            (take, b["batch_id"]),
        )
        reserved_allocs.append((int(b["batch_id"]), take))
        remaining -= take

    conn.execute(
        """
        INSERT INTO inventory_events (store_id, sku_id, sim_time, event_type, qty_delta, note)
        VALUES (?, ?, ?, 'reserve', ?, 'Basket item reserved')
        """,
        (store_id, sku_id, float(sim_time), -qty),
    )
    return reserved_allocs


def _apply_commit(
    conn: sqlite3.Connection,
    store_id: str,
    allocations: list[tuple[str, list[tuple[int, int]]]],
    sim_time: float,
) -> None:
    """Commit reserved stock allocations (deducting on_hand and reserved)."""
    for sku_id, batch_allocs in allocations:
        total_committed = 0
        for batch_id, qty in batch_allocs:
            cur = conn.execute(
                """
                UPDATE inventory_batches
                SET qty_on_hand = qty_on_hand - ?, qty_reserved = qty_reserved - ?
                WHERE batch_id = ? AND qty_on_hand >= ? AND qty_reserved >= ?
                """,
                (qty, qty, batch_id, qty, qty),
            )
            if cur.rowcount != 1:
                raise RuntimeError(f"Atomic commit failed on batch_id={batch_id} for {sku_id}.")
            total_committed += qty
        if total_committed > 0:
            conn.execute(
                """
                INSERT INTO inventory_events (store_id, sku_id, sim_time, event_type, qty_delta, note)
                VALUES (?, ?, ?, 'commit', ?, 'Order committed')
                """,
                (store_id, sku_id, float(sim_time), -total_committed),
            )


def _apply_release(
    conn: sqlite3.Connection,
    store_id: str,
    allocations: list[tuple[str, list[tuple[int, int]]]],
    sim_time: float,
) -> None:
    """Release reserved stock allocations (restoring available stock without changing on_hand)."""
    for sku_id, batch_allocs in allocations:
        total_released = 0
        for batch_id, qty in batch_allocs:
            cur = conn.execute(
                """
                UPDATE inventory_batches
                SET qty_reserved = qty_reserved - ?
                WHERE batch_id = ? AND qty_reserved >= ?
                """,
                (qty, batch_id, qty),
            )
            if cur.rowcount != 1:
                raise RuntimeError(f"Atomic release failed on batch_id={batch_id} for {sku_id}.")
            total_released += qty
        if total_released > 0:
            conn.execute(
                """
                INSERT INTO inventory_events (store_id, sku_id, sim_time, event_type, qty_delta, note)
                VALUES (?, ?, ?, 'release', ?, 'Reservation released')
                """,
                (store_id, sku_id, float(sim_time), total_released),
            )


def finalize_order_atomically(
    conn: sqlite3.Connection,
    order_record: dict[str, Any],
    order_items: list[dict[str, Any]],
    allocations: list[tuple[str, list[tuple[int, int]]]],
    commit: bool,
) -> None:
    """Persist order, order_items, and atomically commit or release all reservations."""
    with conn:
        if commit:
            _apply_commit(
                conn,
                order_record["store_id"],
                allocations,
                order_record["sim_time"],
            )
        else:
            _apply_release(
                conn,
                order_record["store_id"],
                allocations,
                order_record["sim_time"],
            )

        conn.execute(
            """
            INSERT INTO orders (
                order_id, store_id, sim_time, status, requested_total_value, fulfilled_total_value
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                order_record["order_id"],
                order_record["store_id"],
                float(order_record["sim_time"]),
                order_record["status"],
                float(order_record["requested_total_value"]),
                float(order_record["fulfilled_total_value"]),
            ),
        )
        for item in order_items:
            conn.execute(
                """
                INSERT INTO order_items (
                    order_id, requested_sku_id, fulfilled_sku_id, requested_qty,
                    fulfilled_qty, unmet_qty, is_substituted, unit_price, unit_cost, outcome
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_record["order_id"],
                    item["requested_sku_id"],
                    item["fulfilled_sku_id"],
                    int(item["requested_qty"]),
                    int(item["fulfilled_qty"]),
                    int(item["unmet_qty"]),
                    int(item["is_substituted"]),
                    float(item["unit_price"]),
                    float(item["unit_cost"]),
                    item["outcome"],
                ),
            )


def record_stockout_event(
    conn: sqlite3.Connection,
    store_id: str,
    sku_id: str,
    sim_time: float,
    note: str = "Stockout encountered",
) -> None:
    with conn:
        conn.execute(
            """
            INSERT INTO inventory_events (store_id, sku_id, sim_time, event_type, qty_delta, note)
            VALUES (?, ?, ?, 'stockout', 0, ?)
            """,
            (store_id, sku_id, float(sim_time), note),
        )


def create_replenishment_order(
    conn: sqlite3.Connection,
    store_id: str,
    sku_id: str,
    ordered_at: float,
    expected_arrival: float,
    ordered_qty: int,
) -> int:
    with conn:
        cur = conn.execute(
            """
            INSERT INTO replenishments (
                store_id, sku_id, ordered_at, expected_arrival, ordered_qty, status
            ) VALUES (?, ?, ?, ?, ?, 'ordered')
            """,
            (store_id, sku_id, float(ordered_at), float(expected_arrival), int(ordered_qty)),
        )
        return int(cur.lastrowid)


def receive_replenishment(
    conn: sqlite3.Connection,
    replenishment_id: int,
    arrived_at: float,
    *,
    manage_transaction: bool = True,
) -> int:
    """Receive a replenishment shipment up to remaining store storage capacity."""
    with conn if manage_transaction else nullcontext():
        rep = conn.execute(
            "SELECT * FROM replenishments WHERE replenishment_id = ? AND status = 'ordered'",
            (replenishment_id,),
        ).fetchone()
        if rep is None:
            return 0

        store_id = rep["store_id"]
        sku_id = rep["sku_id"]
        ordered_qty = int(rep["ordered_qty"])

        cap = int(
            conn.execute("SELECT storage_capacity FROM stores WHERE store_id = ?", (store_id,)).fetchone()[
                "storage_capacity"
            ]
        )
        cur_total = int(
            conn.execute(
                "SELECT COALESCE(SUM(qty_on_hand), 0) AS total FROM inventory_batches WHERE store_id = ?",
                (store_id,),
            ).fetchone()["total"]
        )
        headroom = max(0, cap - cur_total)
        received_qty = min(ordered_qty, headroom)
        status = "received" if received_qty == ordered_qty else "capped"

        conn.execute(
            """
            UPDATE replenishments
            SET arrived_at = ?, received_qty = ?, status = ?
            WHERE replenishment_id = ?
            """,
            (float(arrived_at), received_qty, status, replenishment_id),
        )

        if received_qty > 0:
            shelf_life = int(
                conn.execute("SELECT shelf_life_days FROM products WHERE sku_id = ?", (sku_id,)).fetchone()[
                    "shelf_life_days"
                ]
            )
            day = float(arrived_at) / 24.0
            conn.execute(
                """
                INSERT INTO inventory_batches (
                    store_id, sku_id, qty_on_hand, qty_reserved, received_day, expiry_day
                ) VALUES (?, ?, ?, 0, ?, ?)
                """,
                (store_id, sku_id, received_qty, day, day + shelf_life),
            )
            conn.execute(
                """
                INSERT INTO inventory_events (store_id, sku_id, sim_time, event_type, qty_delta, note)
                VALUES (?, ?, ?, 'replenish', ?, ?)
                """,
                (store_id, sku_id, float(arrived_at), received_qty, f"Replenishment {replenishment_id} ({status})"),
            )
        return received_qty


def expire_batches(
    conn: sqlite3.Connection,
    store_id: str,
    sim_time: float,
    *,
    manage_transaction: bool = True,
) -> tuple[int, float]:
    """Expire unreserved stock whose expiry_day <= current day; return (units, cost)."""
    current_day = float(sim_time) / 24.0
    with conn if manage_transaction else nullcontext():
        rows = conn.execute(
            """
            SELECT b.batch_id, b.sku_id, b.qty_on_hand, b.qty_reserved, p.cost
            FROM inventory_batches b
            INNER JOIN products p ON b.sku_id = p.sku_id
            WHERE b.store_id = ? AND b.expiry_day <= ? AND (b.qty_on_hand - b.qty_reserved) > 0
            """,
            (store_id, current_day),
        ).fetchall()

        total_units = 0
        total_cost = 0.0
        for r in rows:
            exp_qty = int(r["qty_on_hand"] - r["qty_reserved"])
            conn.execute(
                "UPDATE inventory_batches SET qty_on_hand = qty_on_hand - ? WHERE batch_id = ?",
                (exp_qty, r["batch_id"]),
            )
            conn.execute(
                """
                INSERT INTO inventory_events (store_id, sku_id, sim_time, event_type, qty_delta, note)
                VALUES (?, ?, ?, 'expire', ?, 'Batch expired')
                """,
                (store_id, r["sku_id"], float(sim_time), -exp_qty),
            )
            total_units += exp_qty
            total_cost += exp_qty * float(r["cost"])
        return total_units, total_cost


def verify_inventory_conservation(
    conn: sqlite3.Connection,
    store_id: str | None = None,
) -> dict[str, Any]:
    """Verify exact stock conservation: initial + replenished - committed - expired == ending_on_hand."""
    where_clause = "WHERE store_id = ?" if store_id else ""
    params = (store_id,) if store_id else ()

    ev = conn.execute(
        f"""
        SELECT
            COALESCE(SUM(CASE WHEN event_type = 'initial' THEN qty_delta ELSE 0 END), 0) AS initial_units,
            COALESCE(SUM(CASE WHEN event_type = 'replenish' THEN qty_delta ELSE 0 END), 0) AS replenished_units,
            COALESCE(SUM(CASE WHEN event_type = 'commit' THEN -qty_delta ELSE 0 END), 0) AS sold_units,
            COALESCE(SUM(CASE WHEN event_type = 'expire' THEN -qty_delta ELSE 0 END), 0) AS expired_units
        FROM inventory_events
        {where_clause}
        """,
        params,
    ).fetchone()

    inv = conn.execute(
        f"""
        SELECT
            COALESCE(SUM(qty_on_hand), 0) AS ending_on_hand,
            COALESCE(SUM(qty_reserved), 0) AS ending_reserved,
            COALESCE(MIN(qty_on_hand), 0) AS min_on_hand
        FROM inventory_batches
        {where_clause}
        """,
        params,
    ).fetchone()

    expected_ending = (
        int(ev["initial_units"])
        + int(ev["replenished_units"])
        - int(ev["sold_units"])
        - int(ev["expired_units"])
    )
    actual_ending = int(inv["ending_on_hand"])
    ending_reserved = int(inv["ending_reserved"])
    min_on_hand = int(inv["min_on_hand"])

    return {
        "conserved": (expected_ending == actual_ending) and (ending_reserved == 0) and (min_on_hand >= 0),
        "initial_units": int(ev["initial_units"]),
        "replenished_units": int(ev["replenished_units"]),
        "sold_units": int(ev["sold_units"]),
        "expired_units": int(ev["expired_units"]),
        "expected_ending_on_hand": expected_ending,
        "actual_ending_on_hand": actual_ending,
        "ending_reserved": ending_reserved,
        "min_on_hand": min_on_hand,
    }
