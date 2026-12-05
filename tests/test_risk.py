"""Focused unit tests for Stage 06 stockout risk prediction."""

from __future__ import annotations

import numpy as np
import pytest

from src.database import (
    create_replenishment_order,
    get_connection,
    init_schema,
    reserve_stock,
    seed_store_and_catalog,
)
from src.risk import (
    compute_classification_and_shortage_metrics,
    extract_inventory_snapshot,
    predict_cascading_risk,
    predict_sku_risk,
)


def _seed_test_db(shelf_life_days: int = 10, init_stock: int = 20):
    conn = get_connection(":memory:")
    init_schema(conn)
    cat = [
        {
            "product_id": "SYN_001", "name": "Test Milk", "category": "dairy",
            "product_type": "milk", "brand": "Farm", "quantity": 1000.0,
            "price": 4.00, "cost": 2.50, "dietary_tags": [],
            "shelf_life_days": shelf_life_days, "reorder_point": 5, "reorder_qty": 20,
            "text": "Test Milk dairy",
        }
    ]
    seed_store_and_catalog(conn, "STORE_01", "Test Store", 500, cat, {"SYN_001": init_stock}, sim_time=0.0)
    return conn


def _insert_order(conn, order_id: str, sim_time: float, sku_id: str, req_qty: int) -> None:
    with conn:
        conn.execute(
            "INSERT INTO orders (order_id, store_id, sim_time, status, requested_total_value, fulfilled_total_value) VALUES (?, 'STORE_01', ?, 'completed', ?, ?)",
            (order_id, sim_time, req_qty * 4.0, req_qty * 4.0),
        )
        conn.execute(
            "INSERT INTO order_items (order_id, requested_sku_id, fulfilled_sku_id, requested_qty, fulfilled_qty, unmet_qty, is_substituted, unit_price, unit_cost, outcome) VALUES (?, ?, ?, ?, ?, 0, 0, 4.0, 2.5, 'fulfilled')",
            (order_id, sku_id, sku_id, req_qty, req_qty),
        )


def test_zero_demand_and_insufficient_inventory() -> None:
    # Zero demand with 20 units in stock -> 0.0 stockout probability
    conn = _seed_test_db(shelf_life_days=10, init_stock=20)
    # Record 1 hour with 0 demand (no orders) -> fallback rate is 0.05/hr, wait:
    # Actually with 0 orders, extract_hourly_requested_demand has 0 for every hour [0..24], so mean is 0.0!
    res = predict_sku_risk(conn, "STORE_01", as_of_hour=24.0, horizon_hours=12, n_scenarios=100, seed=42)
    assert len(res) == 1
    assert res[0]["expected_demand"] == 0.0
    assert res[0]["stockout_probability"] == 0.0
    assert res[0]["expected_unmet_demand"] == 0.0
    conn.close()

    # Insufficient inventory (0 stock) with positive historical demand -> high stockout prob
    conn2 = _seed_test_db(shelf_life_days=10, init_stock=0)
    for h in range(1, 25):
        _insert_order(conn2, f"ORD_{h}", float(h) - 0.5, "SYN_001", 2)
    res2 = predict_sku_risk(conn2, "STORE_01", as_of_hour=24.0, horizon_hours=6, n_scenarios=100, seed=42)
    assert res2[0]["available_inventory"] == 0
    assert res2[0]["stockout_probability"] == pytest.approx(1.0)
    assert 1.0 <= res2[0]["predicted_shortage_hour"] <= 1.5
    assert res2[0]["direct_revenue_at_risk"] > 0.0
    conn2.close()


def test_reservations_delayed_replenishment_and_expiry() -> None:
    conn = _seed_test_db(shelf_life_days=2, init_stock=10)
    # Active reservation of 6 units at hour 10 -> only 4 available!
    with conn:
        reserve_stock(conn, "STORE_01", "SYN_001", 6, sim_time=10.0)
    batches, _, _ = extract_inventory_snapshot(conn, "STORE_01", as_of_hour=10.0)
    assert sum(b["qty"] for b in batches["SYN_001"]) == 4

    # Historical demand of 1 unit/hr
    for h in range(1, 11):
        _insert_order(conn, f"ORD_{h}", float(h) - 0.1, "SYN_001", 1)

    # Without replenishment, over 24h from hour 10 (and batch expires at hour 48):
    res_no_rep = predict_sku_risk(conn, "STORE_01", as_of_hour=10.0, horizon_hours=24, n_scenarios=100, seed=7)

    # Add delayed replenishment arriving at hour 13 (3 hours from as_of_hour=10)
    create_replenishment_order(conn, "STORE_01", "SYN_001", ordered_at=9.0, expected_arrival=13.0, ordered_qty=30)
    res_with_rep = predict_sku_risk(conn, "STORE_01", as_of_hour=10.0, horizon_hours=24, n_scenarios=100, seed=7)
    assert res_with_rep[0]["expected_unmet_demand"] < res_no_rep[0]["expected_unmet_demand"]

    # Expiry test: at hour 45, batch expires at hour 48 (3h ahead). Over 12h horizon, stock expires!
    res_exp = predict_sku_risk(conn, "STORE_01", as_of_hour=45.0, horizon_hours=12, n_scenarios=100, seed=7)
    assert res_exp[0]["stockout_probability"] > 0.5
    conn.close()


def test_reproducibility_and_no_temporal_leakage() -> None:
    conn = _seed_test_db(shelf_life_days=10, init_stock=10)
    for h in range(1, 25):
        _insert_order(conn, f"ORD_{h}", float(h) - 0.2, "SYN_001", 1)

    r1 = predict_sku_risk(conn, "STORE_01", as_of_hour=24.0, horizon_hours=12, n_scenarios=100, seed=99)
    r2 = predict_sku_risk(conn, "STORE_01", as_of_hour=24.0, horizon_hours=12, n_scenarios=100, seed=99)
    assert r1 == r2

    # Inject future orders and future replenishments after as_of_hour=24.0 -> must NOT change prediction!
    _insert_order(conn, "ORD_FUTURE", 30.0, "SYN_001", 500)
    create_replenishment_order(conn, "STORE_01", "SYN_001", ordered_at=25.0, expected_arrival=28.0, ordered_qty=100)
    r3 = predict_sku_risk(conn, "STORE_01", as_of_hour=24.0, horizon_hours=12, n_scenarios=100, seed=99)
    assert r1 == r3
    conn.close()


def test_classification_and_shortage_metrics() -> None:
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])
    act_hr = np.array([4.0, 6.0, np.nan, np.nan])
    pred_hr = np.array([3.0, np.nan, 2.0, np.nan])

    m = compute_classification_and_shortage_metrics(y_true, y_pred, act_hr, pred_hr)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["shortage_mae_hours"] == pytest.approx(1.0)


def _seed_cascade_db(stock_map: dict[str, int], qty_map: dict[str, float] | None = None):
    q = qty_map or {"SYN_001": 1000.0, "SYN_002": 1000.0, "SYN_003": 1000.0, "SYN_004": 1000.0}
    conn = get_connection(":memory:")
    init_schema(conn)
    cat = [
        {"product_id": "SYN_001", "name": "Farm Milk", "category": "dairy", "product_type": "milk", "brand": "Farm", "quantity": q["SYN_001"], "price": 4.0, "cost": 2.5, "dietary_tags": [], "shelf_life_days": 10, "reorder_point": 5, "reorder_qty": 20, "text": "Farm Milk dairy"},
        {"product_id": "SYN_002", "name": "Valley Milk", "category": "dairy", "product_type": "milk", "brand": "Valley", "quantity": q["SYN_002"], "price": 4.1, "cost": 2.6, "dietary_tags": [], "shelf_life_days": 10, "reorder_point": 5, "reorder_qty": 20, "text": "Valley Milk dairy"},
        {"product_id": "SYN_003", "name": "Valley Lite Milk", "category": "dairy", "product_type": "milk", "brand": "Valley", "quantity": q["SYN_003"], "price": 4.3, "cost": 2.8, "dietary_tags": [], "shelf_life_days": 10, "reorder_point": 5, "reorder_qty": 20, "text": "Valley Lite Milk dairy"},
        {"product_id": "SYN_004", "name": "Crust Bread", "category": "bakery", "product_type": "bread", "brand": "Crust", "quantity": q["SYN_004"], "price": 3.0, "cost": 1.8, "dietary_tags": [], "shelf_life_days": 10, "reorder_point": 5, "reorder_qty": 20, "text": "Crust Bread bakery"},
    ]
    seed_store_and_catalog(conn, "STORE_01", "Test Store", 1000, cat, stock_map, sim_time=0.0)
    return conn


def test_single_and_multilevel_cascade_incompatible_and_conservation() -> None:
    # SYN_001 has 0 stock, high demand; SYN_002 has small stock (3) -> depleted & cascades to SYN_003;
    # SYN_004 is bread (incompatible) -> must never receive redirected milk demand.
    conn = _seed_cascade_db({"SYN_001": 0, "SYN_002": 3, "SYN_003": 50, "SYN_004": 50})
    for h in range(1, 25):
        _insert_order(conn, f"O1_{h}", float(h) - 0.1, "SYN_001", 3)
        _insert_order(conn, f"O2_{h}", float(h) - 0.2, "SYN_002", 1)

    res1 = predict_cascading_risk(
        conn, "STORE_01", as_of_hour=24.0, horizon_hours=6, n_scenarios=50, seed=42,
        substitute_acceptance_prob=1.0, max_cascade_depth=3, top_k_substitutes=1,
    )
    res2 = predict_cascading_risk(
        conn, "STORE_01", as_of_hour=24.0, horizon_hours=6, n_scenarios=50, seed=42,
        substitute_acceptance_prob=1.0, max_cascade_depth=3, top_k_substitutes=1,
    )
    assert res1 == res2  # deterministic
    assert res1["demand_conservation_verified"] is True

    by_sku = {r["sku_id"]: r for r in res1["sku_risks"]}
    assert by_sku["SYN_004"]["expected_redirected_demand_in"] == 0.0  # incompatible product excluded
    assert by_sku["SYN_002"]["expected_redirected_demand_in"] > 0.0
    assert by_sku["SYN_003"]["expected_redirected_demand_in"] > 0.0  # multi-level cascade reached SYN_003
    assert any(p["cascade_depth"] >= 2 for p in res1["propagation_paths"])
    conn.close()


def test_multipack_accounting_exhausted_alternatives_and_cycle_prevention() -> None:
    # SYN_001 (1000ml) -> SYN_002 (500ml) requires 2 physical units per 1 requested unit
    conn = _seed_cascade_db(
        {"SYN_001": 0, "SYN_002": 100, "SYN_003": 0, "SYN_004": 0},
        qty_map={"SYN_001": 1000.0, "SYN_002": 500.0, "SYN_003": 1000.0, "SYN_004": 1000.0},
    )
    for h in range(1, 25):
        _insert_order(conn, f"O1_{h}", float(h) - 0.1, "SYN_001", 2)

    res = predict_cascading_risk(
        conn, "STORE_01", as_of_hour=24.0, horizon_hours=4, n_scenarios=30, seed=7,
        substitute_acceptance_prob=1.0, max_cascade_depth=3,
    )
    assert res["demand_conservation_verified"] is True
    by_sku = {r["sku_id"]: r for r in res["sku_risks"]}
    # Physical units redirected into SYN_002 must be 2x requested units redirected
    assert by_sku["SYN_002"]["expected_redirected_physical_in"] == pytest.approx(
        2.0 * by_sku["SYN_002"]["expected_redirected_demand_in"], abs=1e-3
    )

    # Exhausted alternatives (all milk SKUs at 0 stock) -> unmet equals original demand, no cycles
    conn_empty = _seed_cascade_db({"SYN_001": 0, "SYN_002": 0, "SYN_003": 0, "SYN_004": 50})
    for h in range(1, 25):
        _insert_order(conn_empty, f"O1_{h}", float(h) - 0.1, "SYN_001", 2)
    res_empty = predict_cascading_risk(
        conn_empty, "STORE_01", as_of_hour=24.0, horizon_hours=4, n_scenarios=30, seed=7,
        substitute_acceptance_prob=1.0, max_cascade_depth=3,
    )
    assert res_empty["demand_conservation_verified"] is True
    assert res_empty["summary"]["expected_substituted_requested_units"] == 0.0
    assert res_empty["summary"]["cascade_expected_unmet"] == pytest.approx(
        res_empty["summary"]["independent_expected_unmet"]
    )
    conn.close()
    conn_empty.close()
