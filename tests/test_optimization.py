"""Bounded planning, accounting, decision-time data and simulator policy checks."""

from dataclasses import replace

import pytest

from src import optimization as barc
from src.database import get_connection, init_schema, seed_store_and_catalog, create_replenishment_order
from src.simulator import generate_synthetic_catalog, run_simulation


def coupled():
    # A is unavailable now. B's only unit is needed next period unless it can be replaced.
    return barc.Problem({"A": barc.Item(4, 1, 1), "B": barc.Item(3, 1, 0)},
                        [barc.Lot("B", 0, 3, 1), barc.Lot("B", 1, 3, 1, new=True)],
                        {(0, "A"): 1, (1, "B"): 1}, {("A", "B"): 1}, 2, 1, 100,
                        acceptance=1, holding_per_period=0, unmet_cost=0.25)


def test_known_optimum_replenishes_to_release_reserved_substitute():
    p = coupled()
    greedy = barc.optimize(p, "greedy")
    joint = barc.optimize(p)
    assert greedy["objective"] == 1.75 and greedy["replenishments"] == {}
    assert joint["solver_status"] == "OPTIMAL"
    assert joint["replenishments"] == {"B": 1}
    assert joint["objective"] == 5 and joint["expected_net_contribution"] == 4
    assert joint["constraint_violations"] == []
    assert [(a["period"], a["requested"], a["supply"]) for a in joint["allocations"]] == [
        (0, "A", "B"), (1, "B", "B")]
    for restricted in (replace(p, budget_cents=99), replace(p, headroom=0), replace(p, packs={})):
        plan = barc.optimize(restricted)
        assert plan["objective"] == 1.75 and plan["replenishments"] == {}


@pytest.mark.parametrize("policy", ["greedy", "joint"])
@pytest.mark.parametrize("budget,space,limit,expected", [(299, 9, 9, 2), (900, 1, 9, 1), (900, 9, 3, 3)])
def test_budget_capacity_supplier_and_delayed_delivery(policy, budget, space, limit, expected):
    p = replace(coupled(), lots=[barc.Lot("B", 1, 3, limit, new=True)], budget_cents=budget,
                headroom=space, demand={(0, "B"): 2, (1, "B"): 6}, packs={})
    r = barc.optimize(p, policy)
    assert r["replenishments"] == {"B": expected}
    assert r["allocations"] == [dict(period=1, requested="B", supply="B",
                                     requested_units=expected, physical_units=expected)]
    assert r["expected_unmet"] == 8 - expected and r["constraint_violations"] == []


@pytest.mark.parametrize("policy", ["greedy", "joint"])
def test_multipack_across_batches_expiry_rejection_and_finances(policy):
    p = replace(coupled(), acceptance=0.5, periods=1, holding_per_period=0.1,
                lots=[barc.Lot("B", 0, 1, 1), barc.Lot("B", 0, 1, 2), barc.Lot("B", 0, 0, 1)],
                demand={(0, "A"): 3}, packs={("A", "B"): 2})
    r = barc.optimize(p, policy)
    assert r["allocations"] == [dict(period=0, requested="A", supply="B", requested_units=1, physical_units=2)]
    assert r["expected_served"] == 0.5 and r["expected_unmet"] == 2.5
    assert r["wastage_cost"] == 3 and r["holding_cost"] == 0.2
    # Sold margin 2, other units expire, plus service cost and distinct basket utility.
    assert r["expected_net_contribution"] == -1.825 and r["objective"] == -1.325
    assert r["constraint_violations"] == []
    assert barc.optimize(replace(p, acceptance=0), policy)["allocations"] == []


def test_infeasible_existing_overcapacity_and_timeout_fallback():
    infeasible = barc.optimize(replace(coupled(), headroom=-1))
    assert infeasible["solver_status"] == "INFEASIBLE" and infeasible["fallback"]
    assert infeasible["replenishments"] == {} and infeasible["expected_served"] == 1
    assert infeasible["constraint_violations"] == ["store capacity"]
    timeout = barc.optimize(coupled(), time_limit=0)
    assert timeout["solver_status"] == "UNKNOWN" and timeout["fallback"]
    assert timeout["allocations"] == barc.optimize(coupled(), "greedy")["allocations"]
    assert timeout["constraint_violations"] == []


def test_deterministic_plans():
    plans = [barc.optimize(coupled()) for _ in range(2)]
    for plan in plans:
        plan.pop("runtime_seconds")
    assert plans[0] == plans[1]


def test_snapshot_ignores_future_baskets_and_orders_and_counts_storewide_space():
    conn = get_connection(":memory:")
    init_schema(conn)
    catalog, _ = generate_synthetic_catalog(n_skus=3)
    a, b, c = (row["product_id"] for row in catalog)
    seed_store_and_catalog(conn, "S", "Store", 12, catalog, {c: 7})
    ranking = [dict(sku_id=a, cascade_stockout_probability=1, cascade_expected_unmet=2)]
    subs = {a: [dict(product_id=b, units_needed=1)], b: []}
    create_replenishment_order(conn, "S", c, 2, 15, 3)

    def basket(hour, ids):
        conn.execute("INSERT INTO orders VALUES (?, 'S', ?, 'completed', 5, 5)", (str(hour), hour))
        for sku in ids:
            conn.execute("""INSERT INTO order_items(order_id,requested_sku_id,fulfilled_sku_id,
                         requested_qty,fulfilled_qty,unmet_qty,is_substituted,unit_price,unit_cost,outcome)
                         VALUES (?,?,?,1,1,0,0,2,1,'fulfilled')""", (str(hour), sku, sku))

    basket(1, [a, c])
    before = barc.build_problem(conn, "S", 4, ranking, subs)
    contextual = barc.build_problem(conn, "S", 4, ranking, subs, basket_context=True)
    assert contextual.baskets and all(lines == {a: 1, c: 1} for _, lines in contextual.baskets)
    basket(5, [b, c])
    create_replenishment_order(conn, "S", b, 5, 7, 10)
    assert before == barc.build_problem(conn, "S", 4, ranking, subs)
    assert contextual == barc.build_problem(conn, "S", 4, ranking, subs, basket_context=True)
    assert before.headroom == 2
    assert before.items[a].basket_bonus == 0.5 and before.items[b].basket_bonus == 0
    conn.close()


def test_optional_simulator_policy_applies_orders_and_preserves_conservation(tmp_path):
    db = tmp_path / "store.sqlite"
    r = run_simulation(policy="barc", days=1, n_skus=12, seed=3, base_orders_per_hour=4,
                       lead_time_range_hours=(2, 2), db_path=db, metrics_path=tmp_path / "metrics.json")
    m = r["metrics"]
    assert m["barc_reviews"] == 5 and m["barc_fallbacks"] == 0
    assert r["inventory_conservation"]["conserved"]
    assert m["requested_units"] == m["requested_units_fulfilled"] + m["unmet_units"]
    conn = get_connection(db)
    spend = conn.execute("""SELECT SUM(ordered_qty * cost) FROM replenishments JOIN products USING(sku_id)
                            GROUP BY ordered_at""").fetchall()
    assert spend and all(row[0] <= 60.00001 for row in spend)
    conn.close()


def test_simulator_consumes_only_current_review_substitute_quota(tmp_path, monkeypatch):
    from src import simulator

    catalog, stock = generate_synthetic_catalog(5)
    a, b = catalog[0]["product_id"], catalog[1]["product_id"]
    catalog[1] = {**catalog[0], "product_id": b, "dietary_tags": ["vegan"]}
    stock.update({s: 500 for s in stock})
    stock[a] = 0
    monkeypatch.setattr(simulator, "generate_synthetic_catalog", lambda **kwargs: (catalog, stock))
    optimize = barc.optimize
    quotas = {}

    def capture(problem, **kwargs):
        plan = optimize(problem, **kwargs)
        review = 4 * (len(quotas) + 1)
        quotas[review] = sum(row["requested_units"] for row in plan["allocations"]
                             if row["requested"] == a and row["supply"] == b and row["period"] == 0)
        return plan

    monkeypatch.setattr(barc, "optimize", capture)
    db = tmp_path / "quota.sqlite"
    simulator.run_simulation(policy="barc", days=1, n_skus=5, barc_budget=0, db_path=db,
                             behavior_config={"substitute_acceptance_prob": 1, "abandon_on_unmet_prob": 0},
                             metrics_path=tmp_path / "quota.json")
    conn = get_connection(db)
    actual = dict(conn.execute("""
        SELECT 4 * CAST(sim_time / 4 AS INTEGER), SUM(requested_qty)
        FROM orders JOIN order_items USING(order_id)
        WHERE sim_time >= 4 AND requested_sku_id=? AND fulfilled_sku_id=? AND is_substituted=1
        GROUP BY 1
    """, (a, b)))
    conn.close()
    assert actual and all(0 < n <= quotas[t] for t, n in actual.items())

def test_v2_whole_basket_changes_economic_choice():
    items = {s: barc.Item(price, 1, 0.5) for s, price in [("A", 2), ("B", 2), ("C", 5)]}
    p = barc.Problem(items, [barc.Lot(s, 0, 2, 1, new=True) for s in items],
                     {(0, s): 1 for s in items}, {}, 1, 2, 200, holding_per_period=0,
                     baskets=[(0, {"A": 1, "B": 1})])
    v1 = barc.optimize(p)
    v2 = barc.optimize(p, "v2", service=barc.ServicePolicy(completion_value=5, target=0))
    assert "C" in v1["replenishments"]
    assert v2["replenishments"] == {"A": 1, "B": 1}
    assert v2["forecast_completed_baskets"] == 1 and v2["basket_utility"] == 5
    assert v2["objective"] == 6.75 and not v2["constraint_violations"]


@pytest.mark.parametrize("limit", [0, 1])
def test_v2_complete_lines_acceptance_multipack_and_unreachable_target(limit):
    p = replace(coupled(), items={s: barc.Item(3, 1, 0) for s in "ABCD"},
                lots=[barc.Lot("C", 0, 2, 4), barc.Lot("D", 0, 2, 1)], periods=1,
                demand={(0, "A"): 4, (0, "B"): 2}, acceptance=0.5, budget_cents=0,
                packs={("A","C"): 2, ("B","D"): 1}, baskets=[(0, {"A": 2, "B": 1})] * 2,
                cascade_risk={"C": 0.5})
    r = barc.optimize(p, "v2", limit, service=barc.ServicePolicy(target=1, slack_cost=2, cascade_cost=1))
    assert r["fallback"] == (limit == 0)
    assert r["expected_served"] == 1.5 and r["service_slack"] == 4.5
    # Only one complete bundle can be offered. Its two independent line decisions both must accept.
    assert r["forecast_completed_baskets"] == 0.25 and r["cascade_penalty"] == 1
    assert r["constraint_violations"] == []
    assert r["objective"] == pytest.approx(r["expected_net_contribution"] + 0.75 - 9 - 1)
    incomplete = replace(p, lots=p.lots[:1])
    assert barc.optimize(incomplete, "v2")["forecast_completed_baskets"] == 0


def test_service_premium_changes_feasible_service_and_releases_slack():
    p = replace(coupled(), items={"A": barc.Item(1, 2, 0)}, lots=[barc.Lot("A", 0, 2, 1, True)],
                periods=1, demand={(0, "A"): 1}, budget_cents=200, packs={}, unmet_cost=0)
    assert barc.optimize(p, "v2", service=barc.ServicePolicy(target=1, slack_cost=0))["service_slack"] == 1
    assert barc.optimize(p, "v2", service=barc.ServicePolicy(target=1, slack_cost=2))["service_slack"] == 0

def test_v2_cascade_protection_prices_expected_redirected_packs():
    p = replace(coupled(), items={"A": barc.Item(3, 1, 0), "B": barc.Item(4, 1, 0),
                                  "C": barc.Item(3, 1, 0)},
                lots=[barc.Lot(s, 0, 2, 1) for s in ("B", "C")], periods=1,
                demand={(0, "A"): 1}, packs={("A", "B"): 1, ("A", "C"): 1}, cascade_risk={"B": 1})
    def supply(cost):
        plan = barc.optimize(p, "v2", service=barc.ServicePolicy(cascade_cost=cost))
        return plan["allocations"][0]["supply"]
    assert supply(0) == "B"
    assert supply(2) == "C"

def test_high_acceptance_keeps_residual_rejection_risk():
    p = replace(coupled(), demand={(0, "A"): 1}, baskets=[(0, {"A": 1})], acceptance=0.9999)
    plan = barc.optimize(p, "v2", service=barc.ServicePolicy(target=1))
    assert plan["forecast_completed_baskets"] == pytest.approx(0.9999)
    assert plan["service_slack"] == pytest.approx(0.001)
