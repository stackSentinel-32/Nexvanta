"""Bounded BARC planning on the synthetic store's decision-time information."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass, field, replace
from decimal import Decimal
from time import perf_counter

import pandas as pd
from ortools.sat.python import cp_model

from src import risk


@dataclass(frozen=True)
class Item:
    price: float
    cost: float
    basket_bonus: float  # Synthetic service utility per recovered requested unit.


@dataclass(frozen=True)
class Lot:
    sku: str
    start: int  # First usable period, inclusive.
    end: int    # First unusable period, exclusive.
    units: int  # Supplier limit for a new order, known units otherwise.
    new: bool = False


@dataclass(frozen=True)
class ServicePolicy:
    completion_value: float = 3.0
    target: float = 0.85
    slack_cost: float = 2.0
    cascade_cost: float = 0.40

    def __post_init__(self):
        if not 0 <= self.target <= 1 or any(not math.isfinite(x) or x < 0 for x in
                (self.completion_value, self.slack_cost, self.cascade_cost)):
            raise ValueError("Invalid basket value, service target or protection costs")


@dataclass
class Problem:
    items: dict[str, Item]
    lots: list[Lot]
    demand: dict[tuple[int, str], int]
    packs: dict[tuple[str, str], int]  # Stage 04 compatible edges only.
    periods: int
    headroom: int  # Store-wide free space after all committed arrivals.
    budget_cents: int
    acceptance: float = 0.65
    holding_per_period: float = 0.02 / 6
    unmet_cost: float = 0.25  # Incremental service cost, excludes lost margin.
    baskets: list[tuple[int, dict[str, int]]] = field(default_factory=list)
    cascade_risk: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if not 0 <= self.acceptance <= 1 or self.budget_cents < 0 or self.periods < 1:
            raise ValueError("Invalid acceptance, budget or horizon")
        if self.holding_per_period < 0 or self.unmet_cost < 0:
            raise ValueError("Costs must be nonnegative")
        for (a, b), n in self.packs.items():
            if a not in self.items or b not in self.items or a == b or not isinstance(n, int) or n < 1:
                raise ValueError("Substitute edges require two known SKUs and a positive integer pack")
        for (t, sku), n in self.demand.items():
            if sku not in self.items or not 0 <= t < self.periods or not isinstance(n, int) or n < 0:
                raise ValueError("Invalid forecast SKU, period or unit count")
        for lot in self.lots:
            if lot.sku not in self.items or lot.start < 0 or not isinstance(lot.units, int) or lot.units < 0:
                raise ValueError("Invalid inventory lot")
        for t, lines in self.baskets:
            if not lines or any(not isinstance(n, int) or not 0 < n <= self.demand.get((t, s), 0)
                                for s, n in lines.items()):
                raise ValueError("Basket lines must fit forecast demand in their period")
        if any(not 0 <= v <= 1 for v in self.cascade_risk.values()):
            raise ValueError("Invalid cascade risk probability")


@dataclass
class Plan:
    orders: Counter = field(default_factory=Counter)  # lot index -> physical units
    offers: Counter = field(default_factory=Counter)  # (period, request, supply) -> requested units
    draws: Counter = field(default_factory=Counter)   # (period, lot index, substituted) -> physical units
    expected_baskets: float | None = None


def _direct_reserve(p):
    """Baseline direct service achievable without buying or substituting, earliest expiry first."""
    remaining = [0 if lot.new else lot.units for lot in p.lots]
    draws = Counter()
    expiry_order = sorted(range(len(p.lots)), key=lambda i: p.lots[i].end)
    for (t, sku), need in sorted(p.demand.items()):
        for i in expiry_order:
            lot = p.lots[i]
            if lot.sku == sku and lot.start <= t < lot.end and remaining[i]:
                count = min(need, remaining[i])
                draws[t, i, False] += count
                remaining[i] -= count
                need -= count
                if not need:
                    break
    return draws


def _carrying_cost(p, lot, start):
    periods = max(0, min(lot.end, p.periods) - start)
    waste = p.items[lot.sku].cost if lot.end <= p.periods else 0.0
    return periods * p.holding_per_period, waste


def _prob(p, sub):
    return p.acceptance if sub else 1.0


def _service_target(p, service):
    return math.ceil(Decimal(str(service.target)) * 1000 * sum(p.demand.values()))


def _service_weight(p, sub):
    return int(Decimal(str(_prob(p, sub))) * 1000)


def _greedy(p, reserve):
    plan = Plan(draws=reserve.copy())
    left = [0 if lot.new else lot.units for lot in p.lots]
    for (t, i, _), count in reserve.items():
        sku = p.lots[i].sku
        plan.offers[t, sku, sku] += count
        left[i] -= count
    budget, space = p.budget_cents, max(0, p.headroom)
    for (t, req), demand in sorted(p.demand.items()):
        need = demand - plan.offers[t, req, req]
        options = [(req, 1)] + [(b, n) for (a, b), n in p.packs.items() if a == req]
        for sku, pack in options:
            if not need:
                break
            sub = sku != req
            item = p.items[sku]
            if _prob(p, sub) * (pack * (item.price - item.cost) + p.items[req].basket_bonus + p.unmet_cost) <= 0:
                continue
            lots = sorted((i for i, lot in enumerate(p.lots)
                           if lot.sku == sku and lot.start <= t < lot.end),
                          key=lambda i: (p.lots[i].new, p.lots[i].end))
            unit_cost = round(100 * item.cost)
            for _ in range(need):
                # Stage one complete pack before committing any spend or inventory.
                pending = []
                missing = pack
                purchasable = min(space, budget // unit_cost if unit_cost else space)
                for i in lots:
                    lot = p.lots[i]
                    available = left[i]
                    if lot.new:
                        available = min(lot.units - plan.orders[i], purchasable)
                    take = min(available, missing)
                    if take:
                        pending.append((i, take))
                        if lot.new:
                            purchasable -= take
                        missing -= take
                    if not missing:
                        break
                if missing:
                    break
                for i, take in pending:
                    if p.lots[i].new:
                        plan.orders[i] += take
                        budget -= take * unit_cost
                        space -= take
                    else:
                        left[i] -= take
                    plan.draws[t, i, sub] += take
                plan.offers[t, req, sku] += 1
                need -= 1
    return plan


def _basket_terms(model, p, offers, service, reward):
    """Assign full lines to offer channels once. k substituted lines all accept with probability a**k."""
    claims = {}
    modes = []
    for index, (period, lines) in enumerate(p.baskets):
        complete = model.new_bool_var(f"complete_{index}")
        by_count = [model.new_bool_var(f"basket_{index}_subs_{k}") for k in range(len(lines) + 1)]
        model.add(sum(by_count) == complete)
        substitutions = []
        for sku, units in lines.items():
            choices = []
            for key in offers:
                t, req, supply = key
                if (t, req) != (period, sku):
                    continue
                assigned = model.new_bool_var(f"basket_{index}_{req}_{supply}")
                choices.append(assigned)
                claims.setdefault(key, []).append(units * assigned)
                if supply != req:
                    substitutions.append(assigned)
            model.add(sum(choices) == complete)
        model.add(sum(substitutions) == sum(k * flag for k, flag in enumerate(by_count)))
        for k, flag in enumerate(by_count):
            probability = p.acceptance ** k
            modes.append((flag, probability))
            reward.append(flag * round(1_000_000 * service.completion_value * probability))
    for key, assignments in claims.items():
        model.add(sum(assignments) <= offers[key])
    return modes


def _joint(p, reserve, seconds, service=None):
    model = cp_model.CpModel()
    orders, offers, draws = {}, {}, {}
    reward = []
    physical, sources = {}, {}
    minimum = Counter()
    for (t, i, _), n in reserve.items():
        minimum[t, p.lots[i].sku] += n
    for (t, req), n in sorted(p.demand.items()):
        demand_vars = []
        for sku in p.items:
            sub = req != sku
            pack = p.packs.get((req, sku), 0) if sub else 1
            if not pack or not n or (sub and (not p.acceptance or minimum[t, req] == n)):
                continue
            var = model.new_int_var(0 if sub else minimum[t, req], n, f"offer_{t}_{req}_{sku}")
            offers[t, req, sku] = var
            demand_vars.append(var)
            physical.setdefault((t, sku, sub), []).append(pack * var)
            margin = pack * (p.items[sku].price - p.items[sku].cost)
            unit_reward = _prob(p, sub) * (margin + p.items[req].basket_bonus + p.unmet_cost)
            if service and sub:
                unit_reward -= p.acceptance * pack * p.cascade_risk.get(sku, 0) * service.cascade_cost
            reward.append(var * round(1_000_000 * unit_reward))
        model.add(sum(demand_vars) <= n)

    for i, lot in enumerate(p.lots):
        supply = lot.units
        if lot.new:
            supply = model.new_int_var(0, lot.units, f"order_{i}")
            orders[i] = supply
            reward.append(supply * -round(1_000_000 * sum(_carrying_cost(p, lot, lot.start))))
        withdrawals = []
        for t in range(lot.start, min(lot.end, p.periods)):
            for sub in (False, True):
                if (t, lot.sku, sub) not in physical:
                    continue
                var = model.new_int_var(0, lot.units, f"draw_{t}_{i}_{int(sub)}")
                draws[t, i, sub] = var
                withdrawals.append(var)
                sources.setdefault((t, lot.sku, sub), []).append(var)
                # Rejected offers remain held until expiry/horizon. Only sales save carrying costs.
                saved = _prob(p, sub) * sum(_carrying_cost(p, lot, t))
                reward.append(var * round(1_000_000 * saved))
        model.add(sum(withdrawals) <= supply)
        if lot.new:
            model.add(supply == sum(withdrawals))
    for key, use in physical.items():
        model.add(sum(use) == sum(sources.get(key, [])))
    model.add(sum(orders.values()) <= p.headroom)
    model.add(sum(v * round(100 * p.items[p.lots[i].sku].cost) for i, v in orders.items()) <= p.budget_cents)
    modes = []
    if service:
        modes = _basket_terms(model, p, offers, service, reward)
        # Thousandths of a requested unit, with a positive-part shortfall.
        target = _service_target(p, service)
        expected = sum(_service_weight(p, req != sku) * v for (_, req, sku), v in offers.items())
        slack = model.new_int_var(0, target, "service_slack")
        model.add_max_equality(slack, [0, target - expected])
        reward.append(-round(1000 * service.slack_cost) * slack)
    # Lexicographic objective: one micro-unit of utility dominates any order-count tie-break.
    max_order = min(max(0, p.headroom), sum(p.lots[i].units for i in orders))
    model.maximize((max_order + 1) * sum(reward) - sum(orders.values()))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 42
    status = solver.solve(model)
    if status != cp_model.OPTIMAL:
        return None, solver.status_name(status), solver.wall_time

    def values(variables):
        return Counter({k: solver.value(v) for k, v in variables.items() if solver.value(v)})

    completions = sum(prob for flag, prob in modes if solver.value(flag)) if service else None
    return Plan(values(orders), values(offers), values(draws), completions), "OPTIMAL", solver.wall_time


def _report(p, plan, reserve):
    """Replay the integer decisions independently of the solver and price expected outcomes."""
    violations = []
    allocations, replenishments = [], Counter()
    served, draws, physical, offered, direct = Counter(), Counter(), Counter(), Counter(), Counter()
    used = Counter()
    spend = margin = bonus = holding = waste = 0.0
    for (t, req, sku), n in sorted(plan.offers.items()):
        if not n:
            continue
        sub = req != sku
        pack = p.packs.get((req, sku), 0) if sub else 1
        if not pack or n < 0:
            violations.append("incompatible or invalid allocation")
        units = pack * n
        prob = _prob(p, sub)
        offered[t, req] += n
        served[t, req] += prob * n
        physical[t, sku, sub] += units
        if not sub:
            direct[t, req] += n
        margin += prob * units * (p.items[sku].price - p.items[sku].cost)
        bonus += prob * n * p.items[req].basket_bonus
        allocations.append(dict(period=t, requested=req, supply=sku, requested_units=n, physical_units=units))
    for (t, i, sub), n in plan.draws.items():
        lot = p.lots[i]
        if not lot.start <= t < lot.end or n < 0:
            violations.append("unavailable lot at allocation time")
        draws[t, lot.sku, sub] += n
        used[i] += n
        h, w = _carrying_cost(p, lot, t)
        holding -= _prob(p, sub) * n * h
        waste -= _prob(p, sub) * n * w
    for i, lot in enumerate(p.lots):
        n = plan.orders[i] if lot.new else lot.units
        if used[i] > n or not 0 <= n <= lot.units:
            violations.append("inventory or supplier limit")
        if lot.new:
            spend += n * round(100 * p.items[lot.sku].cost)
            if n:
                replenishments[lot.sku] += n
        h, w = _carrying_cost(p, lot, lot.start)
        holding += n * h
        waste += n * w
    if physical != draws or any(n > p.demand.get(key, 0) for key, n in offered.items()):
        violations.append("pack or demand balance")
    for (t, i, _), n in reserve.items():
        direct[t, p.lots[i].sku] -= n
    if any(n < 0 for n in direct.values()):
        violations.append("future direct-demand reserve")
    if spend > p.budget_cents:
        violations.append("procurement budget")
    if sum(plan.orders.values()) > p.headroom:
        violations.append("store capacity")
    unmet = sum(p.demand.values()) - sum(served.values())
    service_cost = unmet * p.unmet_cost
    net = margin - holding - waste - service_cost
    return dict(allocations=allocations, replenishments=dict(replenishments), constraint_violations=violations,
                procurement_spend=spend / 100, expected_served=round(sum(served.values()), 4),
                expected_unmet=round(unmet, 4), expected_margin=round(margin, 4),
                holding_cost=round(holding, 4), wastage_cost=round(waste, 4), unmet_cost=round(service_cost, 4),
                expected_net_contribution=round(net, 4), basket_utility=round(bonus, 4),
                objective=round(net + bonus, 4))


def _fallback_baskets(p, plan):
    remaining = plan.offers.copy()
    expected = 0.0
    for t, lines in p.baskets:
        claims = {}
        for req, n in lines.items():
            options = [key for key in remaining if key[:2] == (t, req) and remaining[key] >= n]
            if not options:
                break
            key = min(options, key=lambda key: (req != key[2], key[2]))
            claims[key] = n
        else:
            remaining.subtract(claims)
            expected += p.acceptance ** sum(req != sku for _, req, sku in claims)
    return expected


def optimize(problem: Problem, policy="joint", time_limit=2.0, *, service=None, measure_solver=False):
    if policy not in ("greedy", "joint", "v2") or time_limit < 0 or not math.isfinite(time_limit):
        raise ValueError("Invalid policy or time limit")
    if policy == "v2":
        if time_limit > 3:
            raise ValueError("V2 solver limit is at most three seconds")
        service = service or ServicePolicy()
        # Whole-basket utility replaces V1's per-unit basket bonus.
        problem = replace(problem, items={s: replace(item, basket_bonus=0) for s, item in problem.items.items()})
    elif service is not None:
        raise ValueError("Service policy settings apply to V2")
    start = perf_counter()
    reserve = _direct_reserve(problem)
    plan, status = None, "GREEDY"
    solver_seconds = 0.0
    if policy != "greedy":
        plan, status, solver_seconds = _joint(problem, reserve, time_limit, service)
    fallback = policy != "greedy" and plan is None
    if plan is None:
        plan = _greedy(problem, reserve)
    result = _report(problem, plan, reserve)
    if measure_solver or service:
        result["solver_seconds"] = solver_seconds
        completions = plan.expected_baskets if plan.expected_baskets is not None else _fallback_baskets(problem, plan)
        result.update(forecast_completed_baskets=completions, representative_baskets=len(problem.baskets))
    if service:
        credited = sum(_service_weight(problem, req != sku) * n for (_, req, sku), n in plan.offers.items())
        slack = max(0, _service_target(problem, service) - credited) / 1000
        pressure = sum(a["physical_units"] * problem.acceptance * problem.cascade_risk.get(a["supply"], 0)
                       for a in result["allocations"] if a["supply"] != a["requested"])
        bonus = service.completion_value * completions
        result.update(basket_utility=bonus, service_slack=round(slack, 3), cascade_penalty=pressure * service.cascade_cost,
                      objective=round(result["expected_net_contribution"] + bonus - slack * service.slack_cost
                                      - pressure * service.cascade_cost, 4))
    explanations = [f"Protected {sum(reserve.values())} forecast direct units across the horizon.",
                    f"Reserved complete physical packs for offers at synthetic acceptance {problem.acceptance:g}."]
    for a in result["allocations"]:
        if a["requested"] != a["supply"]:
            explanations.append(f"Period {a['period']}: offer {a['physical_units']} units of {a['supply']} "
                                f"against {a['requested_units']} units of {a['requested']} forecast demand.")
    for sku, n in result["replenishments"].items():
        arrival = next(lot.start for lot in problem.lots if lot.new and lot.sku == sku)
        explanations.append(f"Ordered {n} {sku} units available from period {arrival} for forecast allocations.")
    if fallback:
        explanations.append(f"Solver returned {status}. Applied chronological greedy allocation within remaining limits.")
    return dict(**result, solver_status=status, fallback=fallback, explanations=explanations,
                runtime_seconds=round(perf_counter() - start, 6))


REVIEW_HOURS = 4


def _historical_baskets(conn, store, now, selected, demand, periods):
    """Pick up to four complete 2–5 line patterns from the latest 128 observed requests."""
    rows = conn.execute("""
        WITH recent AS (SELECT order_id, sim_time FROM orders WHERE store_id=? AND sim_time<=?
                        ORDER BY sim_time DESC, order_id DESC LIMIT 128)
        SELECT order_id, requested_sku_id, SUM(requested_qty) FROM recent JOIN order_items USING(order_id)
        GROUP BY order_id, requested_sku_id ORDER BY sim_time DESC, order_id DESC, requested_sku_id
    """, (store, now))
    history = {}
    for order, sku, qty in rows:
        history.setdefault(order, {})[sku] = qty
    anchors = set(selected)
    counts = Counter(tuple(lines.items()) for lines in history.values()
                     if 2 <= len(lines) <= 5 and anchors.intersection(lines))
    patterns = []
    for signature, _ in counts.most_common():
        lines = dict(signature)
        fits = any(all(demand[t, s] >= n for s, n in lines.items()) for t in range(periods))
        if fits and len(selected.union(lines)) <= 14:
            selected.update(lines)
            patterns.append(lines)
            if len(patterns) == 4:
                break
    return patterns


def build_problem(conn, store, now, risks, substitutes, *, budget=60.0, lead_hours=12.0,
                  acceptance=0.65, holding_daily=0.02, horizon=24, affected=2, basket_context=False):
    """Build a store snapshot. All time-dependent queries use the same decision cutoff."""
    if horizon < REVIEW_HOURS or horizon % REVIEW_HOURS or affected < 1 or lead_hours < 0:
        raise ValueError("Use whole review periods, a positive subset size and a nonnegative lead")
    ranking = sorted(risks, key=lambda r: (-r["cascade_stockout_probability"],
                                           -r["cascade_expected_unmet"], r["sku_id"]))
    selected = {r["sku_id"] for r in ranking[:affected]}
    for sku in sorted(selected):
        selected.update(rec["product_id"] for rec in substitutes.get(sku, ())[:2])
    if not selected:
        raise ValueError("No affected SKUs for this store")
    batches, scheduled, meta = risk.extract_inventory_snapshot(conn, store, now)
    forecasts = risk.forecast_hourly_demand(risk.extract_hourly_requested_demand(conn, store, now), now, horizon)
    periods = horizon // REVIEW_HOURS
    forecasts_by_period = {}
    for s in (forecasts if basket_context else selected):
        # Round cumulative demand once to avoid inflating slow-moving SKUs.
        cumulative = 0.0
        previous = 0
        for t in range(periods):
            cumulative += sum(forecasts[s][t * REVIEW_HOURS:(t + 1) * REVIEW_HOURS])
            target = math.ceil(round(1.10 * cumulative, 8))
            forecasts_by_period[t, s] = target - previous
            previous = target
    patterns = _historical_baskets(conn, store, now, selected, forecasts_by_period, periods) if basket_context else []
    # Historical incidence in distinct multi-line requested baskets, including abandoned baskets.
    rows = conn.execute("""
        WITH lines AS (
            SELECT DISTINCT o.order_id, oi.requested_sku_id sku
            FROM orders o JOIN order_items oi USING (order_id)
            WHERE o.store_id = ? AND o.sim_time <= ?
        )
        SELECT sku, COUNT(*) AS baskets FROM lines
        WHERE order_id IN (SELECT order_id FROM lines GROUP BY order_id HAVING COUNT(*) > 1)
        GROUP BY sku
    """, (store, now))
    counts = {r["sku"]: r["baskets"] for r in rows}
    peak = max(counts.values(), default=1)
    items = {s: Item(meta[s]["price"], meta[s]["cost"], 0.5 * counts.get(s, 0) / peak)
             for s in sorted(selected)}
    demand = {key: qty for key, qty in forecasts_by_period.items() if key[1] in selected}
    lots = []
    for s in items:
        for b in batches[s]:
            end = math.floor((b["expiry_hour"] - now) / REVIEW_HOURS)
            if b["expiry_hour"] > now:
                lots.append(Lot(s, 0, end, int(b["qty"])))
    capacity = conn.execute("SELECT storage_capacity FROM stores WHERE store_id=?", (store,)).fetchone()[0]
    occupied = conn.execute("""
        SELECT COALESCE(SUM(qty_delta),0) FROM inventory_events WHERE store_id=? AND sim_time<=?
        AND event_type IN ('initial','replenish','commit','expire')
    """, (store, now)).fetchone()[0]
    headroom = capacity - occupied
    # Reserve store-wide space for prior commitments in arrival order, including unrelated SKUs.
    arrivals = sorted((rep["arrival_hour"], s, int(rep["qty"]))
                      for s, history in scheduled.items() for rep in history)
    for arrival, s, n in arrivals:
        units = min(n, max(0, headroom))
        headroom -= units
        start = max(0, math.ceil((arrival - now) / REVIEW_HOURS))
        end = math.floor((arrival + meta[s]["shelf_life_hours"] - now) / REVIEW_HOURS)
        if s in items and start < periods and units:
            lots.append(Lot(s, start, end, units))
    supplier_limits = dict(conn.execute("SELECT sku_id, reorder_qty FROM products"))
    start = math.ceil(lead_hours / REVIEW_HOURS)
    for s in items:
        end = math.floor((lead_hours + meta[s]["shelf_life_hours"]) / REVIEW_HOURS)
        if start < periods:
            lots.append(Lot(s, start, end, supplier_limits[s], new=True))
    packs = {(s, rec["product_id"]): int(rec["units_needed"]) for s in items
             for rec in substitutes.get(s, ()) if rec["product_id"] in items}
    baskets = []
    remaining = demand.copy()
    for t in range(periods):
        for lines in patterns:
            if all(remaining[t, s] >= n for s, n in lines.items()):
                baskets.append((t, lines))
                for s, n in lines.items():
                    remaining[t, s] -= n
    cascade = {r["sku_id"]: r["cascade_stockout_probability"] for r in ranking if r["sku_id"] in items}
    return Problem(items, lots, demand, packs, periods, headroom, round(100 * budget),
                   acceptance, holding_daily * REVIEW_HOURS / 24, baskets=baskets, cascade_risk=cascade)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare greedy and joint BARC on the saved synthetic snapshot.")
    parser.add_argument("--time-limit", type=float, default=2.0, help="CP-SAT time limit in seconds")
    parser.add_argument("--acceptance", type=float, default=0.65)
    args = parser.parse_args(argv)
    directory = risk.DEFAULT_ARTIFACT_DIR
    metadata = json.loads((directory / "cascading_risk_evaluation.json").read_text(encoding="utf-8"))
    store, now = metadata["store_id"], metadata["snapshot_hours"][-1]
    scores = pd.read_parquet(directory / "cascading_sku_risks.parquet")
    conn = sqlite3.connect(risk.DEFAULT_DB_PATH.as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        _, subs = risk._build_catalog_and_substitutes(conn)
        problem = build_problem(conn, store, now, scores[scores.store_id == store].to_dict("records"), subs,
                                horizon=metadata["horizon_hours"], acceptance=args.acceptance)
    finally:
        conn.close()
    results = {policy: optimize(problem, policy, args.time_limit) for policy in ("greedy", "joint")}
    print(json.dumps(dict(store=store, as_of_hour=now, skus=list(problem.items),
                          forecast_units=sum(problem.demand.values()), **results), indent=2))
    return int(any(r["constraint_violations"] for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
