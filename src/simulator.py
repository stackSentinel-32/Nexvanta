"""StockRescue AI — Stage 05: Virtual Dark Store Discrete-Event Simulation.

Simulates one or more quick-commerce dark stores using SimPy, seeded RNGs,
a consistent ~100-SKU synthetic grocery catalog (isolated from M5/Instacart/ESCI),
SQLite atomic inventory reservations/commits/releases, Stage 04 operational
substitution with cached similarity lookup, reorder-point replenishment,
storage limits, and FIFO expiry handling.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable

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


def generate_synthetic_catalog(
    n_skus: int = 100,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Generate a deterministic synthetic quick-commerce grocery catalog (~100 SKUs)."""
    rng = random.Random(seed)
    catalog: list[dict[str, Any]] = []
    initial_stock: dict[str, int] = {}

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
) -> dict[str, Any]:
    """Run a deterministic discrete-event SimPy virtual dark store simulation."""
    behavior = {**SYNTHETIC_BEHAVIOR_ASSUMPTIONS, **(behavior_config or {})}
    rng = random.Random(seed)
    catalog, base_initial_stock = generate_synthetic_catalog(n_skus=n_skus, seed=seed)
    sku_map = {item["product_id"]: item for item in catalog}
    sim_fn = build_catalog_similarity_fn(catalog, use_embeddings=use_embeddings)

    # Skewed SKU popularity weights (synthetic Zipf-like preference)
    popularity_weights = [1.0 / ((i + 1) ** 0.7) for i in range(len(catalog))]

    if db_path is None:
        db_path = DEFAULT_SYNTHETIC_DIR / f"dark_store_{n_stores}s_{days}d_seed{seed}.sqlite"
    if str(db_path) != ":memory:":
        p = Path(db_path)
        if p.exists():
            p.unlink()

    conn = get_connection(db_path)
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
    order_seq = 0

    def _schedule_replenishment(store_id: str, sku_id: str, ordered_qty: int, ordered_at: float) -> None:
        lead = rng.uniform(lead_time_range_hours[0], lead_time_range_hours[1])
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
            receive_replenishment(conn, rep_id, arrived_at=env.now)

        env.process(_deliver())

    def _customer_process(store_id: str) -> Any:
        nonlocal order_seq
        while True:
            hour = int(env.now) % 24
            rate = max(0.05, base_orders_per_hour * HOURLY_DEMAND_MULTIPLIERS[hour])
            inter_arrival = rng.expovariate(rate)
            yield env.timeout(inter_arrival)
            if env.now >= total_hours:
                break

            order_seq += 1
            order_id = f"ORD_{store_id}_{order_seq:06d}"
            stats["total_orders"] += 1

            basket_size = rng.randint(2, 5)
            chosen_skus = []
            seen_ids = set()
            while len(chosen_skus) < basket_size:
                pick = rng.choices(catalog, weights=popularity_weights, k=1)[0]
                if pick["product_id"] not in seen_ids:
                    seen_ids.add(pick["product_id"])
                    chosen_skus.append(pick)

            req_dietary = ["vegan"] if rng.random() < 0.15 else []
            budget_mult = rng.uniform(1.15, 1.60)

            allocations: list[tuple[str, list[tuple[int, int]]]] = []
            item_records: list[dict[str, Any]] = []
            requested_total_val = 0.0
            any_unmet = False
            any_partial = False

            for sku in chosen_skus:
                req_qty = rng.randint(1, 2)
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
                stats["stockout_events"] += 1
                record_stockout_event(conn, store_id, sku_id, env.now, f"Requested {req_qty}, avail {avail}")

                if avail > 0 and rng.random() < behavior["partial_purchase_prob"]:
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
                recs = recommend_substitutes(
                    requested_product=sku,
                    candidates=catalog,
                    inventory=avail_map,
                    constraints=constraints,
                    similarity_fn=sim_fn,
                    top_k=3,
                )
                if recs:
                    stats["substitution_offers"] += 1
                    if rng.random() < behavior["substitute_acceptance_prob"]:
                        top_sub = recs[0]
                        sub_id = top_sub["product_id"]
                        sub_units = int(top_sub["units_needed"])
                        sub_sku = sku_map[sub_id]
                        batch_allocs = reserve_stock(conn, store_id, sub_id, sub_units, env.now)
                        allocations.append((sub_id, batch_allocs))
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
            abandoned = any_unmet and (rng.random() < behavior["abandon_on_unmet_prob"])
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

    def _replenishment_process(store_id: str) -> Any:
        while True:
            yield env.timeout(4.0)
            if env.now >= total_hours:
                break
            oh_oo = get_on_hand_and_on_order(conn, store_id)
            for sku in catalog:
                sid = sku["product_id"]
                on_hand, on_order = oh_oo.get(sid, (0, 0))
                if on_hand + on_order <= sku["reorder_point"]:
                    _schedule_replenishment(store_id, sid, sku["reorder_qty"], env.now)

    def _daily_maintenance_process(store_id: str) -> Any:
        while True:
            yield env.timeout(24.0)
            if env.now > total_hours:
                break
            exp_units, exp_cost = expire_batches(conn, store_id, env.now)
            stats["wastage_units"] += exp_units
            stats["wastage_cost"] += exp_cost

            total_oh = sum(get_available_inventory(conn, store_id).values())
            stats["holding_cost"] += total_oh * behavior["holding_cost_per_unit_day"]

    for sid in store_ids:
        env.process(_customer_process(sid))
        env.process(_replenishment_process(sid))
        env.process(_daily_maintenance_process(sid))

    env.run(until=total_hours)

    conservation = verify_inventory_conservation(conn)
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

    if metrics_path is None:
        metrics_path = DEFAULT_SYNTHETIC_DIR / f"sim_metrics_{n_stores}s_{days}d_seed{seed}.json"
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if args.command == "smoke":
        res = run_simulation(n_stores=1, days=2, n_skus=100, seed=args.seed, use_embeddings=args.use_embeddings)
        print(json.dumps(res, indent=2))
    elif args.command == "run":
        res = run_simulation(
            n_stores=args.stores,
            days=args.days,
            n_skus=args.skus,
            seed=args.seed,
            base_orders_per_hour=args.orders_per_hour,
            storage_capacity=args.storage_capacity,
            use_embeddings=args.use_embeddings,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
