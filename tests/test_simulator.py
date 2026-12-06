"""Focused unit and integration tests for Stage 05 virtual dark store."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.database import (
    create_replenishment_order,
    expire_batches,
    finalize_order_atomically,
    get_available_inventory,
    get_connection,
    init_schema,
    receive_replenishment,
    reserve_stock,
    seed_store_and_catalog,
    verify_inventory_conservation,
)
from src.recommendation import recommend_substitutes
from src.simulator import (
    SCENARIOS,
    STOCKOUT_ORIGIN_METRIC_KEYS,
    _stockout_origin,
    generate_synthetic_catalog,
    run_simulation,
)


def _mini_catalog() -> tuple[list[dict], dict[str, int]]:
    cat = [
        {
            "product_id": "SYN_001", "name": "Farm Milk", "category": "dairy",
            "product_type": "milk", "brand": "Farm", "quantity": 1000.0,
            "price": 3.00, "cost": 2.00, "dietary_tags": [],
            "shelf_life_days": 5, "reorder_point": 3, "reorder_qty": 10,
            "text": "Farm Milk dairy",
        },
        {
            "product_id": "SYN_002", "name": "Valley Milk", "category": "dairy",
            "product_type": "milk", "brand": "Valley", "quantity": 1000.0,
            "price": 3.20, "cost": 2.10, "dietary_tags": [],
            "shelf_life_days": 5, "reorder_point": 3, "reorder_qty": 10,
            "text": "Valley Milk dairy",
        },
    ]
    return cat, {"SYN_001": 5, "SYN_002": 5}


def test_atomic_reserve_oversell_prevention_and_abandoned_rollback() -> None:
    conn = get_connection(":memory:")
    init_schema(conn)
    cat, stock = _mini_catalog()
    seed_store_and_catalog(conn, "STORE_01", "Test Store", 100, cat, stock, sim_time=0.0)

    # Cannot oversell beyond 5 units
    with pytest.raises(ValueError, match="Insufficient available stock"):
        reserve_stock(conn, "STORE_01", "SYN_001", 6, sim_time=1.0)

    # Reserve 3 units, then abandon order -> must roll back reservation cleanly
    allocs = reserve_stock(conn, "STORE_01", "SYN_001", 3, sim_time=2.0)
    assert get_available_inventory(conn, "STORE_01")["SYN_001"] == 2

    finalize_order_atomically(
        conn=conn,
        order_record={
            "order_id": "ORD_1", "store_id": "STORE_01", "sim_time": 2.0,
            "status": "abandoned", "requested_total_value": 9.0, "fulfilled_total_value": 0.0,
        },
        order_items=[
            {
                "requested_sku_id": "SYN_001", "fulfilled_sku_id": None,
                "requested_qty": 3, "fulfilled_qty": 0, "unmet_qty": 3,
                "is_substituted": 0, "unit_price": 3.0, "unit_cost": 2.0, "outcome": "abandoned",
            }
        ],
        allocations=[("SYN_001", allocs)],
        commit=False,
    )
    assert get_available_inventory(conn, "STORE_01")["SYN_001"] == 5

    # Reserve 2 units and commit
    allocs2 = reserve_stock(conn, "STORE_01", "SYN_001", 2, sim_time=3.0)
    finalize_order_atomically(
        conn=conn,
        order_record={
            "order_id": "ORD_2", "store_id": "STORE_01", "sim_time": 3.0,
            "status": "completed", "requested_total_value": 6.0, "fulfilled_total_value": 6.0,
        },
        order_items=[
            {
                "requested_sku_id": "SYN_001", "fulfilled_sku_id": "SYN_001",
                "requested_qty": 2, "fulfilled_qty": 2, "unmet_qty": 0,
                "is_substituted": 0, "unit_price": 3.0, "unit_cost": 2.0, "outcome": "fulfilled",
            }
        ],
        allocations=[("SYN_001", allocs2)],
        commit=True,
    )
    assert get_available_inventory(conn, "STORE_01")["SYN_001"] == 3
    cons = verify_inventory_conservation(conn, "STORE_01")
    assert cons["conserved"] is True
    assert cons["initial_units"] == 10
    assert cons["sold_units"] == 2
    assert cons["actual_ending_on_hand"] == 8
    conn.close()


def test_delayed_replenishment_storage_cap_and_expiry() -> None:
    conn = get_connection(":memory:")
    init_schema(conn)
    cat, stock = _mini_catalog()
    # Storage capacity = 12, initial stock = 10 -> headroom = 2
    seed_store_and_catalog(conn, "STORE_01", "Test Store", 12, cat, stock, sim_time=0.0)

    rep_id = create_replenishment_order(
        conn, "STORE_01", "SYN_001", ordered_at=1.0, expected_arrival=10.0, ordered_qty=5
    )
    received = receive_replenishment(conn, rep_id, arrived_at=10.0)
    assert received == 2  # Capped by storage capacity 12

    # At day 5 (120 hours), initial batches (shelf_life=5 days) expire
    exp_units, exp_cost = expire_batches(conn, "STORE_01", sim_time=120.0)
    assert exp_units == 10
    assert exp_cost == pytest.approx(5 * 2.00 + 5 * 2.10)

    cons = verify_inventory_conservation(conn, "STORE_01")
    assert cons["conserved"] is True
    assert cons["replenished_units"] == 2
    assert cons["expired_units"] == 10
    assert cons["actual_ending_on_hand"] == 2
    conn.close()


def test_deterministic_simulation_substitutions_and_conservation(tmp_path: Path) -> None:
    cat, _ = generate_synthetic_catalog(n_skus=100, seed=42)
    assert len(cat) == 100
    assert all(item["product_id"].startswith("SYN_") for item in cat)

    r1 = run_simulation(
        n_stores=1,
        days=5,
        n_skus=100,
        seed=7,
        base_orders_per_hour=5.0,
        db_path=tmp_path / "run1.sqlite",
        metrics_path=tmp_path / "m1.json",
    )
    r2 = run_simulation(
        n_stores=1,
        days=5,
        n_skus=100,
        seed=7,
        base_orders_per_hour=5.0,
        db_path=tmp_path / "run2.sqlite",
        metrics_path=tmp_path / "m2.json",
    )

    assert r1["metrics"] == r2["metrics"]
    assert r1["inventory_conservation"] == r2["inventory_conservation"]
    assert r1["inventory_conservation"]["conserved"] is True
    assert r1["inventory_conservation"]["ending_reserved"] == 0
    assert r1["inventory_conservation"]["min_on_hand"] >= 0
    assert r1["metrics"]["physical_units_sold"] == r1["inventory_conservation"]["sold_units"]
    assert r1["metrics"]["requested_units_fulfilled"] + r1["metrics"]["unmet_units"] == r1["metrics"]["requested_units"]
    assert r1["metrics"]["wastage_units"] == r1["inventory_conservation"]["expired_units"]
    assert r1["metrics"]["substitution_offers"] >= 0


def test_simulation_exercises_substitutions_under_high_demand(tmp_path: Path) -> None:
    res = run_simulation(
        n_stores=1,
        days=7,
        n_skus=40,
        seed=11,
        base_orders_per_hour=10.0,
        behavior_config={"substitute_acceptance_prob": 1.0, "abandon_on_unmet_prob": 0.3},
        db_path=tmp_path / "sub_test.sqlite",
        metrics_path=tmp_path / "sub_metrics.json",
    )
    assert res["metrics"]["stockout_events"] > 0
    assert res["metrics"]["substitution_offers"] > 0
    assert res["metrics"]["substituted_physical_units"] > 0
    assert res["metrics"]["requested_units_fulfilled"] + res["metrics"]["unmet_units"] == res["metrics"]["requested_units"]
    assert res["metrics"]["physical_units_sold"] == res["inventory_conservation"]["sold_units"]
    assert res["inventory_conservation"]["conserved"] is True


@pytest.mark.parametrize("size", [60, 100])
def test_scenario_catalog_has_affordable_cross_brand_and_pack_alternatives(size):
    catalog, inventory = generate_synthetic_catalog(size, scenario=SCENARIOS["normal"])
    assert len(inventory) == size
    for sku in catalog:
        candidates = {p["product_id"]: p for p in catalog if p["brand"] != sku["brand"]}
        recs = recommend_substitutes(
            sku, list(candidates.values()), inventory,
            {"max_budget": 1.6 * sku["price"], "required_dietary_tags": sku["dietary_tags"]},
        )
        assert len(recs) >= 2
        assert any(candidates[r["product_id"]]["quantity"] != sku["quantity"] for r in recs)
        for rec in recs:
            assert candidates[rec["product_id"]]["product_type"] == sku["product_type"]
            assert rec["units_needed"] * candidates[rec["product_id"]]["quantity"] >= sku["quantity"]


@pytest.mark.parametrize(("prior", "same_basket", "origin"), [
    (0, 0, "original_or_unresolved"),
    (1, 0, "original_or_unresolved"),
    (2, 0, "prior_substitution"),
    (0, 2, "same_basket"),
    (1, 1, "combined"),
])
def test_stockout_origin_requires_enough_restored_physical_units(prior, same_basket, origin):
    assert _stockout_origin(0, 2, prior, same_basket) == origin


def test_perishable_batches_expire_on_schedule_and_conserve(tmp_path):
    db_path = tmp_path / "perishable.sqlite"
    result = run_simulation(days=2, n_skus=60, base_orders_per_hour=0,
                            scenario=SCENARIOS["perishable-inventory"], db_path=db_path,
                            metrics_path=tmp_path / "metrics.json")
    assert result["metrics"]["wastage_units"] > 0
    assert result["inventory_conservation"]["conserved"]
    conn = get_connection(db_path)
    try:
        expired = conn.execute("""SELECT DISTINCT sim_time, shelf_life_days FROM inventory_events
                                  JOIN products USING(sku_id) WHERE event_type='expire'""").fetchall()
        assert {r["shelf_life_days"] for r in expired} == {1, 2}
        for row in expired:
            assert row["sim_time"] == pytest.approx(24 * row["shelf_life_days"])
    finally:
        conn.close()


def test_combined_stockout_origin_mapping_and_counter():
    expected_keys = {
        "prior_substitution_stockouts",
        "same_basket_only_stockouts",
        "combined_substitution_stockouts",
        "original_or_unresolved_stockouts",
    }
    assert set(STOCKOUT_ORIGIN_METRIC_KEYS.values()) == expected_keys
    for prior, same_basket in ((0, 0), (2, 0), (0, 2), (1, 1)):
        origin = _stockout_origin(0, 2, prior, same_basket)
        assert STOCKOUT_ORIGIN_METRIC_KEYS[origin] in expected_keys


def test_simulation_closes_sqlite_connection_on_exception(monkeypatch):
    import tempfile
    from src import simulator

    def fail_conservation(_conn):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(simulator, "verify_inventory_conservation", fail_conservation)
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "store.sqlite"
        with pytest.raises(RuntimeError, match="simulated failure"):
            run_simulation(
                days=1,
                n_skus=10,
                seed=1,
                db_path=db_path,
                metrics_path=Path(tmp) / "metrics.json",
            )
        # Exiting TemporaryDirectory() must succeed on Windows without PermissionError [WinError 32]
