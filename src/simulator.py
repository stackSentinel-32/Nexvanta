"""StockRescue AI — Stage 05: Virtual Dark Store Discrete-Event Simulation.

Simulates one or more quick-commerce dark stores using SimPy, seeded RNGs,
a consistent ~100-SKU synthetic grocery catalog (isolated from M5/Instacart/ESCI),
SQLite atomic inventory reservations/commits/releases, Stage 04 operational
substitution with cached similarity lookup, reorder-point replenishment,
storage limits, and FIFO expiry handling.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import simpy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.database import (
    create_replenishment_order,
    expire_batches,
    finalize_order_atomically,
    get_available_inventory,
    get_connection,
    get_on_hand_and_on_order,
    init_schema,
    receive_replenishment,
    record_stockout_event,
    reserve_stock,
    seed_store_and_catalog,
    verify_inventory_conservation,
)
from src.recommendation import recommend_substitutes

if TYPE_CHECKING:
    from src.optimization import ServicePolicy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SYNTHETIC_DIR = PROJECT_ROOT / "dataset" / "synthetic"

# Explicitly documented synthetic customer behaviour assumptions (not measured real-world rates)
SYNTHETIC_BEHAVIOR_ASSUMPTIONS = {
    "substitute_acceptance_prob": 0.65,
    "partial_purchase_prob": 0.50,
    "abandon_on_unmet_prob": 0.30,
    "holding_cost_per_unit_day": 0.02,
}

# Hourly demand multipliers (0..23) reflecting quick-commerce morning and evening peaks
HOURLY_DEMAND_MULTIPLIERS = (
    0.20, 0.15, 0.10, 0.10, 0.15, 0.25,
    0.55, 0.90, 1.15, 1.10, 1.00, 1.15,
    1.25, 1.05, 0.95, 1.00, 1.20, 1.55,
    1.80, 1.75, 1.45, 1.10, 0.70, 0.40,
)

_PRODUCT_TEMPLATES = (
    ("dairy", "milk", ("FreshFarm", "ValleyDairy", "GreenPasture"), (500, 1000), (2.20, 4.20), 7, ("dairy_free", "organic")),
    ("dairy", "yogurt", ("FreshFarm", "PureCulture", "GreekGold"), (250, 500), (1.80, 3.60), 10, ("gluten_free", "organic")),
    ("bakery", "bread", ("HearthBake", "GoldenCrust", "DailyLoaf"), (400, 800), (2.00, 4.00), 5, ("vegan", "whole_grain")),
    ("dairy", "eggs", ("MeadowEgg", "SunnyFarm", "ValleyDairy"), (6, 12), (2.50, 5.20), 14, ("gluten_free", "organic")),
    ("beverages", "orange_juice", ("SunPress", "CitrusCo", "FreshFarm"), (500, 1000), (2.40, 4.80), 12, ("vegan", "gluten_free")),
    ("produce", "apples", ("OrchardBest", "GreenGrove", "CrispyPick"), (500, 1000), (2.10, 4.30), 10, ("vegan", "gluten_free", "organic")),
    ("pantry", "pasta", ("RomaCraft", "GoldenWheat", "CasaMia"), (500, 1000), (1.50, 3.20), 90, ("vegan",)),
    ("pantry", "cereal", ("MorningCrunch", "OatHarvest", "DailyLoaf"), (350, 700), (2.80, 5.00), 60, ("vegan", "whole_grain")),
    ("beverages", "coffee", ("RoastHouse", "BeanCraft", "MorningCrunch"), (250, 500), (4.50, 9.00), 90, ("vegan", "gluten_free")),
    ("frozen", "ice_cream", ("FrostCream", "MeadowSweet", "PureCulture"), (500, 1000), (3.50, 6.50), 45, ("gluten_free",)),
)

FRESH_CATEGORIES = frozenset({"dairy", "bakery", "produce"})


@dataclass(frozen=True)
class Scenario:
    """Policy-independent inputs. The supplier window is relative to the end of warm-up."""

    surge_multiplier: float = 1.0
    surge_window: tuple[int, int] = (16, 21)
    supplier_delay_hours: float = 0.0
    supplier_window: tuple[int, int] = (0, 24)
    short_shelf_life: bool = False

    def __post_init__(self):
        if not (math.isfinite(self.surge_multiplier) and self.surge_multiplier > 0
                and 0 <= self.surge_window[0] < self.surge_window[1] <= 24):
            raise ValueError("Invalid daily demand surge")
        if not (math.isfinite(self.supplier_delay_hours) and self.supplier_delay_hours >= 0
                and 0 <= self.supplier_window[0] < self.supplier_window[1]):
            raise ValueError("Invalid supplier disruption")

    def demand_multiplier(self, hour: int) -> float:
        start, end = self.surge_window
        return self.surge_multiplier if start <= hour % 24 < end else 1.0

    def extra_lead(self, category: str, elapsed: float) -> float:
        start, end = self.supplier_window
        return self.supplier_delay_hours if category in FRESH_CATEGORIES and start <= elapsed < end else 0.0


SCENARIOS = {
    "normal": Scenario(),
    "demand-surge": Scenario(surge_multiplier=2.0),
    "supplier-disruption": Scenario(supplier_delay_hours=18.0),
    "perishable-inventory": Scenario(short_shelf_life=True),
}

def _stockout_origin(available: int, requested: int, prior: int, same_basket: int) -> str:
    """Hold all other lot withdrawals fixed and add back eligible substitute packs."""
    if available + prior >= requested:
        return "prior_substitution"
    if available + same_basket >= requested:
        return "same_basket"
    if available + prior + same_basket >= requested:
        return "combined"
    return "original_or_unresolved"


STOCKOUT_ORIGIN_METRIC_KEYS = {
    "prior_substitution": "prior_substitution_stockouts",
    "same_basket": "same_basket_only_stockouts",
    "combined": "combined_substitution_stockouts",
    "original_or_unresolved": "original_or_unresolved_stockouts",
}


# Shared traits apply across brands and pack sizes in the richer catalog.
_COMPATIBLE_TAGS = {
    "milk": (), "yogurt": ("gluten_free",), "bread": ("vegan",),
    "eggs": ("gluten_free",), "orange_juice": ("vegan", "gluten_free"),
    "apples": ("vegan", "gluten_free"), "pasta": ("vegan",),
    "cereal": ("vegan",), "coffee": ("vegan", "gluten_free"), "ice_cream": (),
}



def generate_synthetic_catalog(
    n_skus: int = 100,
    seed: int = 42,
    *,
    scenario: Scenario | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Generate a deterministic synthetic quick-commerce grocery catalog (~100 SKUs)."""
    rng = random.Random(seed)
    catalog: list[dict[str, Any]] = []
    initial_stock: dict[str, int] = {}
    if scenario is not None and not 60 <= n_skus <= 100:
        raise ValueError("Scenario catalog requires 60–100 SKUs")

    for idx in range(n_skus):
        cat, ptype, brands, qtys, price_rng, shelf_days, tag_pool = _PRODUCT_TEMPLATES[
            idx % len(_PRODUCT_TEMPLATES)
        ]
        variant_num = idx // len(_PRODUCT_TEMPLATES) + 1
        brand = brands[idx % len(brands)]
        qty = qtys[variant_num % len(qtys)]
        price = round(rng.uniform(price_rng[0], price_rng[1]) * (qty / qtys[0]) ** 0.6, 2)
        cost = round(price * rng.uniform(0.55, 0.72), 2)

        tags = [t for t in tag_pool if rng.random() < 0.65]
        sku_id = f"SYN_{idx + 1:03d}"
        name = f"{brand} {ptype.replace('_', ' ').title()} V{variant_num} {qty}"
        text = f"{name} {cat} {' '.join(tags)}".strip()

        init_units = rng.randint(18, 45)
        reorder_point = max(6, int(round(init_units * 0.35)))
        reorder_qty = rng.randint(18, 35)

        if scenario is not None:
            brand_index = (variant_num - 1) % len(brands)
            pack = 1 + 0.5 * ((variant_num - 1) // len(brands))
            brand = brands[brand_index]
            qty = round(qtys[0] * pack)
            price = round(sum(price_rng) / 2 * pack ** 0.9 * (0.94 + 0.06 * brand_index), 2)
            cost = round(0.63 * price, 2)
            tags = list(_COMPATIBLE_TAGS[ptype])
            name = f"{brand} {ptype.replace('_', ' ').title()} {qty}"
            text = f"{name} {cat} {' '.join(tags)}".strip()
            init_units = rng.randint(8, 18)
            reorder_point = max(3, round(init_units * 0.4))
            reorder_qty = rng.randint(8, 18)
            if scenario.short_shelf_life and cat in FRESH_CATEGORIES:
                shelf_days = 2 if cat == "dairy" else 1

        catalog.append(
            {
                "product_id": sku_id,
                "name": name,
                "category": cat,
                "product_type": ptype,
                "brand": brand,
                "quantity": float(qty),
                "price": price,
                "cost": cost,
                "dietary_tags": tags,
                "shelf_life_days": shelf_days,
                "reorder_point": reorder_point,
                "reorder_qty": reorder_qty,
                "text": text,
            }
        )
        initial_stock[sku_id] = init_units

    return catalog, initial_stock


def build_catalog_similarity_fn(
    catalog: list[dict[str, Any]],
    use_embeddings: bool = False,
) -> Callable[[str, list[str]], list[float]]:
    """Precompute and cache catalog text vectors once; never re-encode per order."""
    texts = [item["text"] for item in catalog]
    if use_embeddings:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        vecs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        text_to_vec = {t: vecs[i] for i, t in enumerate(texts)}

        def _emb_sim(req_text: str, cand_texts: list[str]) -> list[float]:
            if not cand_texts:
                return []
            rv = text_to_vec.get(req_text)
            if rv is None:
                rv = model.encode([req_text], normalize_embeddings=True, show_progress_bar=False)[0]
            sims = []
            for ct in cand_texts:
                cv = text_to_vec.get(ct)
                if cv is None:
                    cv = model.encode([ct], normalize_embeddings=True, show_progress_bar=False)[0]
                sims.append(float(max(0.0, min(1.0, float(np.dot(rv, cv))))))
            return sims

        return _emb_sim

    vec = TfidfVectorizer()
    mat = vec.fit_transform(texts)
    text_to_row = {t: i for i, t in enumerate(texts)}

    def _tfidf_sim(req_text: str, cand_texts: list[str]) -> list[float]:
        if not cand_texts:
            return []
        r_idx = text_to_row.get(req_text)
        r_vec = mat[r_idx : r_idx + 1] if r_idx is not None else vec.transform([req_text])
        sims = []
        for ct in cand_texts:
            c_idx = text_to_row.get(ct)
            c_vec = mat[c_idx : c_idx + 1] if c_idx is not None else vec.transform([ct])
            val = float(cosine_similarity(r_vec, c_vec)[0, 0])
            sims.append(max(0.0, min(1.0, val)))
        return sims

    return _tfidf_sim


def run_simulation(
    n_stores: int = 1,
    days: int = 30,
    n_skus: int = 100,
    seed: int = 42,
    base_orders_per_hour: float = 3.5,
    storage_capacity: int = 5000,
    lead_time_range_hours: tuple[float, float] = (8.0, 20.0),
    use_embeddings: bool = False,
    behavior_config: dict[str, float] | None = None,
    db_path: Path | str | None = None,
    metrics_path: Path | None = None,
    policy: str = "baseline",
    barc_budget: float = 60.0,
    solver_time_limit: float = 2.0,
    matched: bool = False,
    warmup_days: int = 0,
    unmet_penalty: float = 0.25,
    basket_utility: bool = True,
    cascade_ranking: bool = True,
    scenario: Scenario | None = None,
    service_policy: ServicePolicy | None = None,
    compare_service: bool = False,
) -> dict[str, Any]:
    """Run a deterministic discrete-event SimPy virtual dark store simulation."""
    behavior = {**SYNTHETIC_BEHAVIOR_ASSUMPTIONS, **(behavior_config or {})}
    matched = matched or scenario is not None
    planning = policy in ("barc", "barc-v2", "greedy")
    track_service = compare_service or policy == "barc-v2"
    if policy not in ("baseline", "barc", "barc-v2", "greedy", "none", "inventory") or not 0 <= warmup_days < days:
        raise ValueError("Invalid policy or warm-up duration")
    if matched and n_stores != 1:
        raise ValueError("Matched evaluation requires one store")
    rng = random.Random(seed)
    catalog, base_initial_stock = (
        generate_synthetic_catalog(n_skus=n_skus, seed=seed, scenario=scenario)
        if scenario is not None else generate_synthetic_catalog(n_skus=n_skus, seed=seed)
    )
    sku_map = {item["product_id"]: item for item in catalog}
    sim_fn = build_catalog_similarity_fn(catalog, use_embeddings=use_embeddings)

    # Skewed SKU popularity weights (synthetic Zipf-like preference)
    popularity_weights = [1.0 / ((i + 1) ** 0.7) for i in range(len(catalog))]
    if scenario is not None:
        popularity_weights = [
            1.0 / ((i % len(_PRODUCT_TEMPLATES) + 1) ** 0.6 * (1 + 0.4 * (i // len(_PRODUCT_TEMPLATES))))
            for i in range(len(catalog))
        ]
    output_dir = DEFAULT_SYNTHETIC_DIR if scenario is None else PROJECT_ROOT / "artifacts" / "scenario_simulation"

    if db_path is None:
        suffix = "" if policy == "baseline" else f"_{policy}"
        db_path = output_dir / f"dark_store_{n_stores}s_{days}d_seed{seed}{suffix}.sqlite"
    if str(db_path) != ":memory:":
        p = Path(db_path)
        if p.exists():
            p.unlink()

    conn = get_connection(db_path)
    try:
        init_schema(conn)

        store_ids = [f"STORE_{i + 1:02d}" for i in range(n_stores)]
        for sid in store_ids:
            seed_store_and_catalog(
                conn=conn,
                store_id=sid,
                store_name=f"Dark Store {sid}",
                storage_capacity=storage_capacity,
                catalog=catalog,
                initial_stock_map=base_initial_stock,
                sim_time=0.0,
            )

        total_hours = float(days) * 24.0
        env = simpy.Environment()

        stats = {
            "requested_units": 0,
            "direct_fulfilled_units": 0,
            "substituted_physical_units": 0,
            "substituted_requested_units": 0,
            "physical_units_sold": 0,
            "requested_units_fulfilled": 0,
            "unmet_units": 0,
            "lost_sales_value": 0.0,
            "revenue": 0.0,
            "cogs": 0.0,
            "holding_cost": 0.0,
            "wastage_units": 0,
            "wastage_cost": 0.0,
            "total_orders": 0,
            "completed_orders": 0,
            "partial_orders": 0,
            "abandoned_orders": 0,
            "substitution_offers": 0,
            "substitution_acceptances": 0,
            "stockout_events": 0,
        }
        if matched:
            stats["same_basket_induced_stockouts"] = 0
        scenario_metrics = (
            "prior_substitution_stockouts", "same_basket_only_stockouts", "combined_substitution_stockouts",
            "original_or_unresolved_stockouts", "multiple_compatible_offers", "delayed_supplier_orders",
            "surge_orders", "received_units",
        )
        if scenario is not None:
            stats.update(dict.fromkeys(scenario_metrics, 0))
        substitution_debits: dict[str, Counter[float]] = defaultdict(Counter)
        batch_expiry: dict[int, float] = {}
        demand_digest = hashlib.sha256()
        order_seq = 0
        managed = {sid: set() for sid in store_ids}
        quotas = {sid: {} for sid in store_ids}
        policy_reviews = 0
        policy_fallbacks = 0
        service_totals = Counter()
        if planning:
            from src import optimization, risk
            service_policy = service_policy or optimization.ServicePolicy()
            _, substitute_map = risk._build_catalog_and_substitutes(conn, similarity_fn=sim_fn)

        def _barc_review(store_id):
            nonlocal policy_reviews, policy_fallbacks
            acceptance = behavior["substitute_acceptance_prob"]
            risks = risk.predict_cascading_risk(
                conn, store_id, env.now, n_scenarios=4, seed=seed,
                substitute_acceptance_prob=acceptance, substitute_map=substitute_map,
            )
            if not cascade_ranking:
                for row in risks["sku_risks"]:
                    row["cascade_stockout_probability"] = row["independent_stockout_probability"]
                    row["cascade_expected_unmet"] = row["independent_expected_unmet"]
            lead = max(lead_time_range_hours)
            if scenario is not None:
                lead += scenario.extra_lead("dairy", env.now - warmup_days * 24)
            problem = optimization.build_problem(
                conn, store_id, env.now, risks["sku_risks"], substitute_map, budget=barc_budget,
                lead_hours=lead, acceptance=acceptance,
                holding_daily=behavior["holding_cost_per_unit_day"], basket_context=track_service,
            )
            problem.unmet_cost = unmet_penalty
            if not basket_utility:
                problem.items = {sku: replace(item, basket_bonus=0) for sku, item in problem.items.items()}
            engine = {"barc": "joint", "greedy": "greedy", "barc-v2": "v2"}[policy]
            plan = optimization.optimize(problem, policy=engine, time_limit=solver_time_limit,
                                         service=service_policy if engine == "v2" else None,
                                         measure_solver=track_service)
            if track_service:
                if compare_service and plan["constraint_violations"]:
                    raise ValueError(f"Invalid development plan: {plan['constraint_violations']}")
                target = round(1000 * service_policy.target * sum(problem.demand.values())) / 1000
                service_totals["service_slack"] += plan.get("service_slack", max(0, target - plan["expected_served"]))
                for key in ("solver_seconds", "forecast_completed_baskets", "representative_baskets"):
                    service_totals[key] += plan[key]
            policy_reviews += 1
            policy_fallbacks += int(plan["fallback"])
            managed[store_id] = set(problem.items)
            quotas[store_id] = {(a["requested"], a["supply"]): a["requested_units"] for a in plan["allocations"]
                                if a["period"] == 0 and a["requested"] != a["supply"]}
            for sku, qty in plan["replenishments"].items():
                _schedule_replenishment(store_id, sku, qty, env.now)
            return problem.budget_cents - round(100 * plan["procurement_spend"]), max(
                0, problem.headroom - sum(plan["replenishments"].values()))

        def _expire_stock(store_id: str) -> None:
            units, cost = expire_batches(conn, store_id, env.now)
            stats["wastage_units"] += units
            stats["wastage_cost"] += cost

        def _schedule_expiry(store_id: str, receipt_hour: float, shelf_days: int) -> None:
            # Use the same fractional-day calculation as the SQLite batch ledger.
            expiry = math.nextafter((receipt_hour / 24 + shelf_days) * 24, math.inf)
            def expire():
                yield env.timeout(expiry - env.now)
                _expire_stock(store_id)
            env.process(expire())

        def _schedule_replenishment(store_id: str, sku_id: str, ordered_qty: int, ordered_at: float) -> None:
            supplier = random.Random(f"{seed}/{store_id}/{sku_id}/{ordered_at}") if matched else rng
            lead = supplier.uniform(lead_time_range_hours[0], lead_time_range_hours[1])
            if scenario is not None:
                delay = scenario.extra_lead(sku_map[sku_id]["category"], ordered_at - warmup_days * 24)
                lead += delay
                stats["delayed_supplier_orders"] += int(delay > 0)
            rep_id = create_replenishment_order(
                conn=conn,
                store_id=store_id,
                sku_id=sku_id,
                ordered_at=ordered_at,
                expected_arrival=ordered_at + lead,
                ordered_qty=ordered_qty,
            )

            def _deliver() -> Any:
                yield env.timeout(lead)
                if scenario is not None:
                    _expire_stock(store_id)
                received = receive_replenishment(conn, rep_id, arrived_at=env.now)
                if scenario is not None:
                    stats["received_units"] += received
                    if received:
                        _schedule_expiry(store_id, env.now, sku_map[sku_id]["shelf_life_days"])

            env.process(_deliver())

        def _choice(sku_id: str, kind: str) -> float:
            if matched:
                return random.Random(f"{seed}/{order_seq}/{sku_id}/{kind}").random()
            return rng.random()

        def _customer_process(store_id: str) -> Any:
            nonlocal order_seq
            while True:
                hour = int(env.now) % 24
                rate = max(0.05, base_orders_per_hour * HOURLY_DEMAND_MULTIPLIERS[hour])
                if scenario is not None:
                    rate = base_orders_per_hour * HOURLY_DEMAND_MULTIPLIERS[hour] * scenario.demand_multiplier(hour)
                    until_boundary = math.floor(env.now) + 1 - env.now
                    inter_arrival = rng.expovariate(rate) if rate > 0 else math.inf
                    if inter_arrival >= until_boundary:
                        yield env.timeout(until_boundary)
                        continue
                else:
                    inter_arrival = rng.expovariate(rate)
                yield env.timeout(inter_arrival)
                if env.now >= total_hours:
                    break

                if planning or matched:
                    _expire_stock(store_id)
                order_seq += 1
                order_id = f"ORD_{store_id}_{order_seq:06d}"
                stats["total_orders"] += 1
                if scenario is not None:
                    stats["surge_orders"] += int(scenario.demand_multiplier(hour) > 1)

                basket_size = rng.randint(2, 5)
                if scenario is not None:
                    req_dietary = ["vegan"] if rng.random() < 0.15 else []
                    basket_weights = [
                        weight if not req_dietary or "vegan" in sku["dietary_tags"] else 0
                        for sku, weight in zip(catalog, popularity_weights)
                    ]
                else:
                    basket_weights = popularity_weights
                chosen_skus = []
                seen_ids = set()
                while len(chosen_skus) < basket_size:
                    pick = rng.choices(catalog, weights=basket_weights, k=1)[0]
                    if pick["product_id"] not in seen_ids:
                        seen_ids.add(pick["product_id"])
                        chosen_skus.append(pick)

                if scenario is None:
                    req_dietary = ["vegan"] if rng.random() < 0.15 else []
                budget_mult = rng.uniform(1.15, 1.60)

                allocations: list[tuple[str, list[tuple[int, int]]]] = []
                substitute_allocations = []
                item_records: list[dict[str, Any]] = []
                requested_total_val = 0.0
                any_unmet = False
                any_partial = False

                for sku in chosen_skus:
                    req_qty = rng.randint(1, 2)
                    if matched:
                        demand_digest.update(repr((env.now, sku["product_id"], req_qty, req_dietary, budget_mult)).encode())
                    sku_id = sku["product_id"]
                    requested_total_val += req_qty * sku["price"]
                    stats["requested_units"] += req_qty

                    avail_map = get_available_inventory(conn, store_id)
                    avail = avail_map.get(sku_id, 0)

                    if avail >= req_qty:
                        batch_allocs = reserve_stock(conn, store_id, sku_id, req_qty, env.now)
                        allocations.append((sku_id, batch_allocs))
                        item_records.append(
                            {
                                "requested_sku_id": sku_id,
                                "fulfilled_sku_id": sku_id,
                                "requested_qty": req_qty,
                                "fulfilled_qty": req_qty,
                                "unmet_qty": 0,
                                "is_substituted": 0,
                                "unit_price": sku["price"],
                                "unit_cost": sku["cost"],
                                "outcome": "fulfilled",
                            }
                        )
                        continue

                    # Out of stock or partial stock encountered
                    if matched:
                        diverted = sum(it["fulfilled_qty"] for it in item_records
                                       if it["is_substituted"] and it["fulfilled_sku_id"] == sku_id)
                        if avail + diverted >= req_qty:
                            stats["same_basket_induced_stockouts"] += 1
                    stats["stockout_events"] += 1
                    note = f"Requested {req_qty}, avail {avail}"
                    if scenario is not None:
                        debits = substitution_debits[sku_id]
                        prior = sum(n for expiry, n in debits.items() if expiry > env.now / 24)
                        origin = _stockout_origin(avail, req_qty, prior, diverted)
                        stats[STOCKOUT_ORIGIN_METRIC_KEYS[origin]] += 1
                        note = json.dumps(dict(order_id=order_id, requested=req_qty, available=avail,
                                               unexpired_prior_substitute_units=prior,
                                               same_basket_substitute_units=diverted, origin=origin))
                    record_stockout_event(conn, store_id, sku_id, env.now, note)

                    if avail > 0 and _choice(sku_id, "partial") < behavior["partial_purchase_prob"]:
                        batch_allocs = reserve_stock(conn, store_id, sku_id, avail, env.now)
                        allocations.append((sku_id, batch_allocs))
                        any_partial = True
                        item_records.append(
                            {
                                "requested_sku_id": sku_id,
                                "fulfilled_sku_id": sku_id,
                                "requested_qty": req_qty,
                                "fulfilled_qty": avail,
                                "unmet_qty": req_qty - avail,
                                "is_substituted": 0,
                                "unit_price": sku["price"],
                                "unit_cost": sku["cost"],
                                "outcome": "partial",
                            }
                        )
                        continue

                    # Try Stage 04 operational substitution
                    constraints = {
                        "requested_units": req_qty,
                        "allow_multipack": True,
                        "max_budget": req_qty * sku["price"] * budget_mult,
                        "required_dietary_tags": req_dietary,
                    }
                    recs = [] if policy == "none" and env.now >= warmup_days * 24 else recommend_substitutes(
                        requested_product=sku,
                        candidates=catalog,
                        inventory=avail_map,
                        constraints=constraints,
                        similarity_fn=sim_fn,
                        top_k=len(catalog) if (planning or policy == "inventory") and env.now >= warmup_days * 24 else 3,
                    )
                    if scenario is not None:
                        stats["multiple_compatible_offers"] += int(len(recs) > 1)
                    if policy == "inventory" and env.now >= warmup_days * 24:
                        recs.sort(key=lambda r: -(avail_map[r["product_id"]] - r["units_needed"]
                                                  - sku_map[r["product_id"]]["reorder_point"]))
                    if planning:
                        recs = [r for r in recs if
                                (sku_id not in managed[store_id] and r["product_id"] not in managed[store_id])
                                or quotas[store_id].get((sku_id, r["product_id"]), 0) >= req_qty]
                    if recs:
                        if planning:
                            key = (sku_id, recs[0]["product_id"])
                            if key in quotas[store_id]:
                                quotas[store_id][key] -= req_qty
                        stats["substitution_offers"] += 1
                        if _choice(sku_id, "accept") < behavior["substitute_acceptance_prob"]:
                            top_sub = recs[0]
                            sub_id = top_sub["product_id"]
                            sub_units = int(top_sub["units_needed"])
                            sub_sku = sku_map[sub_id]
                            batch_allocs = reserve_stock(conn, store_id, sub_id, sub_units, env.now)
                            allocations.append((sub_id, batch_allocs))
                            if scenario is not None:
                                substitute_allocations.append((sub_id, batch_allocs))
                            stats["substitution_acceptances"] += 1
                            item_records.append(
                                {
                                    "requested_sku_id": sku_id,
                                    "fulfilled_sku_id": sub_id,
                                    "requested_qty": req_qty,
                                    "fulfilled_qty": sub_units,
                                    "unmet_qty": 0,
                                    "is_substituted": 1,
                                    "unit_price": sub_sku["price"],
                                    "unit_cost": sub_sku["cost"],
                                    "outcome": "substituted",
                                }
                            )
                            continue

                    # Unmet item
                    any_unmet = True
                    item_records.append(
                        {
                            "requested_sku_id": sku_id,
                            "fulfilled_sku_id": None,
                            "requested_qty": req_qty,
                            "fulfilled_qty": 0,
                            "unmet_qty": req_qty,
                            "is_substituted": 0,
                            "unit_price": sku["price"],
                            "unit_cost": sku["cost"],
                            "outcome": "unmet",
                        }
                    )

                # Decide whether customer abandons entire basket on unmet item
                abandon_rng = random.Random(f"{seed}/{order_seq}/abandon") if matched else rng
                abandoned = any_unmet and abandon_rng.random() < behavior["abandon_on_unmet_prob"]
                if abandoned:
                    stats["abandoned_orders"] += 1
                    abandoned_items = []
                    for it in item_records:
                        orig_sku = sku_map[it["requested_sku_id"]]
                        stats["unmet_units"] += it["requested_qty"]
                        stats["lost_sales_value"] += it["requested_qty"] * orig_sku["price"]
                        abandoned_items.append(
                            {
                                "requested_sku_id": it["requested_sku_id"],
                                "fulfilled_sku_id": None,
                                "requested_qty": it["requested_qty"],
                                "fulfilled_qty": 0,
                                "unmet_qty": it["requested_qty"],
                                "is_substituted": 0,
                                "unit_price": orig_sku["price"],
                                "unit_cost": orig_sku["cost"],
                                "outcome": "abandoned",
                            }
                        )
                    finalize_order_atomically(
                        conn=conn,
                        order_record={
                            "order_id": order_id,
                            "store_id": store_id,
                            "sim_time": env.now,
                            "status": "abandoned",
                            "requested_total_value": requested_total_val,
                            "fulfilled_total_value": 0.0,
                        },
                        order_items=abandoned_items,
                        allocations=allocations,
                        commit=False,
                    )
                else:
                    fulfilled_val = sum(it["fulfilled_qty"] * it["unit_price"] for it in item_records)
                    order_cogs = sum(it["fulfilled_qty"] * it["unit_cost"] for it in item_records)
                    status = "partial" if (any_unmet or any_partial) else "completed"
                    if status == "completed":
                        stats["completed_orders"] += 1
                    else:
                        stats["partial_orders"] += 1

                    for it in item_records:
                        orig_sku = sku_map[it["requested_sku_id"]]
                        if it["is_substituted"]:
                            stats["substituted_physical_units"] += it["fulfilled_qty"]
                            stats["substituted_requested_units"] += it["requested_qty"]
                            stats["requested_units_fulfilled"] += it["requested_qty"]
                        else:
                            stats["direct_fulfilled_units"] += it["fulfilled_qty"]
                            stats["requested_units_fulfilled"] += it["fulfilled_qty"]
                        stats["physical_units_sold"] += it["fulfilled_qty"]
                        stats["unmet_units"] += it["unmet_qty"]
                        stats["lost_sales_value"] += it["unmet_qty"] * orig_sku["price"]

                    stats["revenue"] += fulfilled_val
                    stats["cogs"] += order_cogs

                    finalize_order_atomically(
                        conn=conn,
                        order_record={
                            "order_id": order_id,
                            "store_id": store_id,
                            "sim_time": env.now,
                            "status": status,
                            "requested_total_value": requested_total_val,
                            "fulfilled_total_value": fulfilled_val,
                        },
                        order_items=item_records,
                        allocations=allocations,
                        commit=True,
                    )
                    if scenario is not None:
                        for sub_id, batch_allocs in substitute_allocations:
                            for batch_id, units in batch_allocs:
                                if batch_id not in batch_expiry:
                                    batch_expiry[batch_id] = conn.execute(
                                        "SELECT expiry_day FROM inventory_batches WHERE batch_id=?", (batch_id,)
                                    ).fetchone()[0]
                                substitution_debits[sub_id][batch_expiry[batch_id]] += units

        def _replenishment_process(store_id: str) -> Any:
            while True:
                yield env.timeout(4.0)
                if env.now >= total_hours:
                    break
                if matched or planning:
                    _expire_stock(store_id)
                oh_oo = get_on_hand_and_on_order(conn, store_id)
                if planning and env.now >= warmup_days * 24:
                    remaining_budget, free_space = _barc_review(store_id)
                elif matched or planning:
                    remaining_budget = round(barc_budget * 100)
                    free_space = max(0, storage_capacity - sum(sum(pair) for pair in oh_oo.values()))
                for sku in catalog:
                    sid = sku["product_id"]
                    on_hand, on_order = oh_oo.get(sid, (0, 0))
                    if on_hand + on_order <= sku["reorder_point"]:
                        qty = sku["reorder_qty"]
                        if matched or planning:
                            if sid in managed[store_id]:
                                continue
                            cost_cents = round(100 * sku["cost"])
                            qty = min(qty, free_space, remaining_budget // cost_cents if cost_cents else free_space)
                            remaining_budget -= qty * cost_cents
                            free_space -= qty
                        if qty:
                            _schedule_replenishment(store_id, sid, qty, env.now)

        def _daily_maintenance_process(store_id: str) -> Any:
            while True:
                yield env.timeout(24.0)
                if env.now > total_hours:
                    break
                _expire_stock(store_id)

                total_oh = sum(get_available_inventory(conn, store_id).values())
                if matched and env.now == warmup_days * 24:
                    continue
                stats["holding_cost"] += total_oh * behavior["holding_cost_per_unit_day"]

        for sid in store_ids:
            if scenario is not None:
                for shelf_days in sorted({sku["shelf_life_days"] for sku in catalog}):
                    _schedule_expiry(sid, 0, shelf_days)
            env.process(_customer_process(sid))
            env.process(_replenishment_process(sid))
            env.process(_daily_maintenance_process(sid))

        if warmup_days:
            env.run(until=24 * warmup_days)
            for key in stats:
                stats[key] = 0
        env.run(until=total_hours)
        if matched:
            # Daily charges belong to the day ending at the boundary.
            for sid in store_ids:
                _expire_stock(sid)
                stats["holding_cost"] += sum(get_available_inventory(conn, sid).values()) * behavior["holding_cost_per_unit_day"]

        conservation = verify_inventory_conservation(conn)
    finally:
        conn.close()

    profit = stats["revenue"] - stats["cogs"] - stats["holding_cost"] - stats["wastage_cost"]
    basket_completion_rate = (
        stats["completed_orders"] / stats["total_orders"] if stats["total_orders"] > 0 else 0.0
    )
    sub_accept_rate = (
        stats["substitution_acceptances"] / stats["substitution_offers"]
        if stats["substitution_offers"] > 0
        else 0.0
    )

    result = {
        "config": {
            "n_stores": n_stores,
            "days": days,
            "n_skus": n_skus,
            "seed": seed,
            "storage_capacity": storage_capacity,
            "db_path": str(db_path),
            "synthetic_behavior_assumptions": behavior,
        },
        "metrics": {
            "requested_units": stats["requested_units"],
            "requested_units_fulfilled": stats["requested_units_fulfilled"],
            "physical_units_sold": stats["physical_units_sold"],
            "direct_fulfilled_units": stats["direct_fulfilled_units"],
            "substituted_physical_units": stats["substituted_physical_units"],
            "substituted_requested_units": stats["substituted_requested_units"],
            "unmet_units": stats["unmet_units"],
            "lost_sales_value": round(stats["lost_sales_value"], 2),
            "total_orders": stats["total_orders"],
            "completed_orders": stats["completed_orders"],
            "partial_orders": stats["partial_orders"],
            "abandoned_orders": stats["abandoned_orders"],
            "basket_completion_rate": round(basket_completion_rate, 4),
            "substitution_offers": stats["substitution_offers"],
            "substitution_acceptances": stats["substitution_acceptances"],
            "substitution_acceptance_rate": round(sub_accept_rate, 4),
            "stockout_events": stats["stockout_events"],
            "revenue": round(stats["revenue"], 2),
            "cogs": round(stats["cogs"], 2),
            "holding_cost": round(stats["holding_cost"], 2),
            "wastage_units": stats["wastage_units"],
            "wastage_cost": round(stats["wastage_cost"], 2),
            "profit": round(profit, 2),
        },
        "inventory_conservation": conservation,
    }

    if planning:
        result["config"].update(policy=policy, budget_per_review=barc_budget, solver_time_limit=solver_time_limit)
        result["metrics"].update(barc_reviews=policy_reviews, barc_fallbacks=policy_fallbacks)
        if track_service:
            result["config"].update(service_policy=asdict(service_policy), unmet_penalty=unmet_penalty)
            result["metrics"].update(service_totals)
    if matched:
        result["metrics"]["same_basket_induced_stockouts"] = stats["same_basket_induced_stockouts"]
        result["demand_digest"] = demand_digest.hexdigest()
    if scenario is not None:
        result["config"].update(scenario=asdict(scenario), budget_per_review=barc_budget)
        result["metrics"].update({key: stats[key] for key in scenario_metrics})
    if metrics_path is None:
        suffix = "" if policy == "baseline" else f"_{policy}"
        metrics_path = output_dir / f"sim_metrics_{n_stores}s_{days}d_seed{seed}{suffix}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StockRescue AI — Stage 05 Virtual Dark Store Simulator")
    sub = parser.add_subparsers(dest="command", required=True)

    sm = sub.add_parser("smoke", help="Run a quick 2-day smoke simulation.")
    sm.add_argument("--seed", type=int, default=42)
    sm.add_argument("--use-embeddings", action="store_true")

    rn = sub.add_parser("run", help="Run a configurable virtual dark store simulation.")
    rn.add_argument("--stores", type=int, default=1)
    rn.add_argument("--days", type=int, default=30)
    rn.add_argument("--skus", type=int, default=100)
    rn.add_argument("--seed", type=int, default=42)
    rn.add_argument("--orders-per-hour", type=float, default=3.5)
    rn.add_argument("--storage-capacity", type=int, default=5000)
    rn.add_argument("--use-embeddings", action="store_true")
    rn.add_argument("--policy", choices=("baseline", "greedy", "barc", "barc-v2"), default="baseline")
    rn.add_argument("--solver-time-limit", type=float, default=2.0)
    rn.add_argument("--completion-value", type=float, default=3.0)
    rn.add_argument("--service-target", type=float, default=0.85)
    rn.add_argument("--slack-cost", type=float, default=2.0)
    rn.add_argument("--cascade-cost", type=float, default=0.40)
    rn.add_argument("--unmet-penalty", type=float, default=0.25)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if args.command == "smoke":
        res = run_simulation(n_stores=1, days=2, n_skus=100, seed=args.seed, use_embeddings=args.use_embeddings)
        print(json.dumps(res, indent=2))
    elif args.command == "run":
        service_policy = None
        if args.policy == "barc-v2":
            from src.optimization import ServicePolicy
            service_policy = ServicePolicy(completion_value=args.completion_value, target=args.service_target,
                                          slack_cost=args.slack_cost, cascade_cost=args.cascade_cost)
        res = run_simulation(
            n_stores=args.stores,
            days=args.days,
            n_skus=args.skus,
            seed=args.seed,
            base_orders_per_hour=args.orders_per_hour,
            storage_capacity=args.storage_capacity,
            use_embeddings=args.use_embeddings,
            policy=args.policy,
            solver_time_limit=args.solver_time_limit,
            unmet_penalty=args.unmet_penalty,
            service_policy=service_policy,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
