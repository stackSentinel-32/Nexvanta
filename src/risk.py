"""StockRescue AI — Stage 06: Stockout Risk Prediction.

Extracts historical requested demand (including zero-demand hours) from the
virtual dark store SQLite database without temporal leakage, forecasts 6h/12h/24h
hourly demand using a lightweight seasonal/moving-average model with fallback,
projects FIFO inventory (reservations, expiry, scheduled replenishments), and
estimates stockout probability, expected unmet demand, shortage time, and
direct revenue at risk via seeded demand scenarios.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.database import get_connection
from src.recommendation import recommend_substitutes

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "dataset" / "synthetic" / "dark_store_1s_30d_seed42.sqlite"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "models" / "risk"


def extract_hourly_requested_demand(
    conn: sqlite3.Connection,
    store_id: str,
    as_of_hour: float,
) -> pd.DataFrame:
    """Extract hourly original requested demand up to `as_of_hour`, including zero-demand hours."""
    max_hour = max(0, int(np.floor(as_of_hour)))
    skus = [
        r["sku_id"]
        for r in conn.execute("SELECT sku_id FROM products ORDER BY sku_id").fetchall()
    ]
    rows = conn.execute(
        """
        SELECT
            oi.requested_sku_id AS sku_id,
            CAST(o.sim_time AS INTEGER) AS hour_idx,
            SUM(oi.requested_qty) AS requested_qty
        FROM order_items oi
        INNER JOIN orders o ON oi.order_id = o.order_id
        WHERE o.store_id = ? AND o.sim_time <= ?
        GROUP BY oi.requested_sku_id, CAST(o.sim_time AS INTEGER)
        """,
        (store_id, float(as_of_hour)),
    ).fetchall()

    demand_map: dict[tuple[str, int], int] = {
        (r["sku_id"], min(int(r["hour_idx"]), max_hour)): int(r["requested_qty"])
        for r in rows
    }

    records = []
    for sku_id in skus:
        for h in range(max_hour + 1):
            records.append(
                {
                    "sku_id": sku_id,
                    "hour_idx": h,
                    "requested_qty": demand_map.get((sku_id, h), 0),
                }
            )
    return pd.DataFrame(records)


def extract_inventory_snapshot(
    conn: sqlite3.Connection,
    store_id: str,
    as_of_hour: float,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, list[dict[str, float]]], dict[str, dict[str, Any]]]:
    """Reconstruct leakage-free FIFO batches, scheduled replenishments, and SKU metadata at `as_of_hour`."""
    prod_rows = conn.execute("SELECT * FROM products ORDER BY sku_id").fetchall()
    sku_meta: dict[str, dict[str, Any]] = {}
    for p in prod_rows:
        sku_meta[p["sku_id"]] = {
            "sku_id": p["sku_id"],
            "name": p["name"],
            "price": float(p["price"]),
            "cost": float(p["cost"]),
            "shelf_life_hours": float(p["shelf_life_days"]) * 24.0,
            "reorder_point": int(p["reorder_point"]),
        }

    # Replay inventory_events <= as_of_hour in chronological order to reconstruct FIFO batches
    ev_rows = conn.execute(
        """
        SELECT sku_id, sim_time, event_type, qty_delta
        FROM inventory_events
        WHERE store_id = ? AND sim_time <= ?
        ORDER BY sim_time ASC, event_id ASC
        """,
        (store_id, float(as_of_hour)),
    ).fetchall()

    batches_by_sku: dict[str, list[dict[str, float]]] = {s: [] for s in sku_meta}
    reserved_by_sku: dict[str, int] = {s: 0 for s in sku_meta}

    for ev in ev_rows:
        sid = ev["sku_id"]
        etype = ev["event_type"]
        delta = int(ev["qty_delta"])
        t = float(ev["sim_time"])
        if etype in ("initial", "replenish"):
            batches_by_sku[sid].append(
                {"qty": float(delta), "expiry_hour": t + sku_meta[sid]["shelf_life_hours"]}
            )
        elif etype == "reserve":
            reserved_by_sku[sid] += -delta
        elif etype == "release":
            reserved_by_sku[sid] = max(0, reserved_by_sku[sid] - delta)
        elif etype in ("commit", "expire"):
            if etype == "commit":
                reserved_by_sku[sid] = max(0, reserved_by_sku[sid] - (-delta))
            rem = -delta
            for b in batches_by_sku[sid]:
                if rem <= 0:
                    break
                take = min(b["qty"], float(rem))
                b["qty"] -= take
                rem -= int(take)
            batches_by_sku[sid] = [b for b in batches_by_sku[sid] if b["qty"] > 0]

    # Deduct active un-committed reservations from available FIFO batches
    for sid, res_qty in reserved_by_sku.items():
        rem = float(res_qty)
        for b in batches_by_sku[sid]:
            if rem <= 0:
                break
            take = min(b["qty"], rem)
            b["qty"] -= take
            rem -= take
        batches_by_sku[sid] = [b for b in batches_by_sku[sid] if b["qty"] > 0]

    # Scheduled replenishments ordered <= as_of_hour and not yet arrived
    rep_rows = conn.execute(
        """
        SELECT sku_id, ordered_qty, expected_arrival
        FROM replenishments
        WHERE store_id = ? AND ordered_at <= ? AND (arrived_at IS NULL OR arrived_at > ?)
        ORDER BY expected_arrival ASC
        """,
        (store_id, float(as_of_hour), float(as_of_hour)),
    ).fetchall()

    scheduled_by_sku: dict[str, list[dict[str, float]]] = {s: [] for s in sku_meta}
    for r in rep_rows:
        scheduled_by_sku[r["sku_id"]].append(
            {
                "qty": float(r["ordered_qty"]),
                "arrival_hour": float(r["expected_arrival"]),
            }
        )

    return batches_by_sku, scheduled_by_sku, sku_meta


def forecast_hourly_demand(
    demand_df: pd.DataFrame,
    as_of_hour: float,
    horizon_hours: int,
    trailing_hours: int = 168,
    min_history_hours: int = 24,
    fallback_rate: float = 0.05,
) -> dict[str, np.ndarray]:
    """Forecast hourly demand means for each SKU using hour-of-day seasonal moving average.

    Fallback for insufficient history (< `min_history_hours`): uses overall observed
    mean rate if >= 1 hour exists, else `fallback_rate`.
    """
    start_hour = int(np.floor(as_of_hour)) + 1
    future_hods = [(start_hour + h) % 24 for h in range(horizon_hours)]
    forecasts: dict[str, np.ndarray] = {}

    for sku_id, grp in demand_df.groupby("sku_id", sort=False):
        g = grp.sort_values("hour_idx").tail(trailing_hours)
        n_obs = len(g)
        if n_obs < min_history_hours:
            base_rate = float(g["requested_qty"].mean()) if n_obs > 0 else fallback_rate
            forecasts[sku_id] = np.full(horizon_hours, max(base_rate, 0.0), dtype=np.float64)
            continue

        overall_mean = float(g["requested_qty"].mean())
        g_hod = g.assign(hod=g["hour_idx"] % 24).groupby("hod")["requested_qty"].mean().to_dict()
        hourly_means = np.array(
            [max(float(g_hod.get(hod, overall_mean)), 0.0) for hod in future_hods],
            dtype=np.float64,
        )
        forecasts[sku_id] = hourly_means

    return forecasts


def predict_sku_risk(
    conn: sqlite3.Connection,
    store_id: str,
    as_of_hour: float,
    horizon_hours: int = 24,
    n_scenarios: int = 200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute SKU-level stockout risk predictions over `horizon_hours` using seeded scenarios."""
    demand_df = extract_hourly_requested_demand(conn, store_id, as_of_hour)
    batches_by_sku, scheduled_by_sku, sku_meta = extract_inventory_snapshot(conn, store_id, as_of_hour)
    hourly_forecasts = forecast_hourly_demand(demand_df, as_of_hour, horizon_hours=horizon_hours)

    rng = np.random.default_rng(seed)
    results: list[dict[str, Any]] = []

    for sku_id, meta in sku_meta.items():
        mu = hourly_forecasts[sku_id]
        init_batches = batches_by_sku[sku_id]
        sched_reps = scheduled_by_sku[sku_id]
        avail_now = float(sum(b["qty"] for b in init_batches))

        # Generate (n_scenarios, horizon_hours) Poisson demand paths
        demands = rng.poisson(lam=np.maximum(mu, 0.0), size=(n_scenarios, horizon_hours))

        unmet_totals = np.zeros(n_scenarios, dtype=np.float64)
        shortage_hours: list[float] = []

        for s_idx in range(n_scenarios):
            sim_batches = [{"qty": b["qty"], "expiry_hour": b["expiry_hour"]} for b in init_batches]
            first_shortage: float | None = None

            for h in range(horizon_hours):
                cur_hour = as_of_hour + h + 1.0
                prev_hour = as_of_hour + h

                # Receive any scheduled replenishments arriving in (prev_hour, cur_hour]
                for rep in sched_reps:
                    if prev_hour < rep["arrival_hour"] <= cur_hour:
                        sim_batches.append(
                            {
                                "qty": rep["qty"],
                                "expiry_hour": rep["arrival_hour"] + meta["shelf_life_hours"],
                            }
                        )

                # Expire batches whose expiry_hour <= cur_hour
                sim_batches = [b for b in sim_batches if b["expiry_hour"] > cur_hour and b["qty"] > 0]

                # Consume scenario demand FIFO
                d = float(demands[s_idx, h])
                for b in sim_batches:
                    if d <= 0:
                        break
                    take = min(b["qty"], d)
                    b["qty"] -= take
                    d -= take
                sim_batches = [b for b in sim_batches if b["qty"] > 0]

                if d > 0:
                    unmet_totals[s_idx] += d
                    if first_shortage is None:
                        first_shortage = float(h + 1)

            if first_shortage is not None:
                shortage_hours.append(first_shortage)

        stockout_prob = float(np.mean(unmet_totals > 0))
        expected_unmet = float(np.mean(unmet_totals))
        pred_shortage_hr = float(np.mean(shortage_hours)) if shortage_hours else None
        rev_at_risk = expected_unmet * meta["price"]
        risk_level = "HIGH" if stockout_prob >= 0.6 else ("MEDIUM" if stockout_prob >= 0.25 else "LOW")

        results.append(
            {
                "store_id": store_id,
                "sku_id": sku_id,
                "name": meta["name"],
                "as_of_hour": float(as_of_hour),
                "horizon_hours": int(horizon_hours),
                "available_inventory": int(avail_now),
                "reorder_point": meta["reorder_point"],
                "expected_demand": round(float(np.sum(mu)), 4),
                "stockout_probability": round(stockout_prob, 4),
                "expected_unmet_demand": round(expected_unmet, 4),
                "predicted_shortage_hour": round(pred_shortage_hr, 2) if pred_shortage_hr is not None else None,
                "direct_revenue_at_risk": round(rev_at_risk, 2),
                "risk_level": risk_level,
            }
        )

    results.sort(key=lambda r: (-r["stockout_probability"], -r["direct_revenue_at_risk"], r["sku_id"]))
    return results


def compute_classification_and_shortage_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    actual_shortage_hrs: np.ndarray,
    pred_shortage_hrs: np.ndarray,
) -> dict[str, Any]:
    """Compute precision, recall, F1, and shortage MAE (hours from snapshot) on true positives."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    tp_mask = (y_true == 1) & (y_pred == 1) & ~np.isnan(actual_shortage_hrs) & ~np.isnan(pred_shortage_hrs)
    shortage_mae = float(np.mean(np.abs(actual_shortage_hrs[tp_mask] - pred_shortage_hrs[tp_mask]))) if np.any(tp_mask) else None

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "shortage_mae_hours": round(shortage_mae, 2) if shortage_mae is not None else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "actual_positives": int(np.sum(y_true == 1)),
    }


def evaluate_risk_predictions(
    db_path: Path = DEFAULT_DB_PATH,
    store_id: str = "STORE_01",
    horizons: tuple[int, ...] = (6, 12, 24),
    snapshot_hours: tuple[float, ...] = (168.0, 240.0, 312.0, 384.0, 456.0, 528.0, 600.0, 672.0),
    prob_threshold: float = 0.5,
    n_scenarios: int = 150,
    seed: int = 42,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> dict[str, Any]:
    """Evaluate stockout risk predictions chronologically against observed simulation stockouts."""
    conn = get_connection(db_path)
    try:
        horizon_results: dict[str, Any] = {}
        latest_preds: list[dict[str, Any]] = []

        for h in horizons:
            y_true_all, y_pred_model, y_pred_base = [], [], []
            act_hr_all, mod_hr_all, base_hr_all = [], [], []

            for snap in snapshot_hours:
                preds = predict_sku_risk(
                    conn, store_id, as_of_hour=snap, horizon_hours=h, n_scenarios=n_scenarios, seed=seed
                )
                if h == horizons[-1] and snap == snapshot_hours[-1]:
                    latest_preds = preds

                # Observed stockout events in (snap, snap + h]
                ev_rows = conn.execute(
                    """
                    SELECT sku_id, MIN(sim_time) AS first_time
                    FROM inventory_events
                    WHERE store_id = ? AND event_type = 'stockout'
                      AND sim_time > ? AND sim_time <= ?
                    GROUP BY sku_id
                    """,
                    (store_id, float(snap), float(snap + h)),
                ).fetchall()
                obs_stockout = {r["sku_id"]: float(r["first_time"]) - snap for r in ev_rows}

                for r in preds:
                    sid = r["sku_id"]
                    is_obs = 1 if sid in obs_stockout else 0
                    y_true_all.append(is_obs)
                    act_hr_all.append(obs_stockout.get(sid, np.nan))

                    m_pred = 1 if r["stockout_probability"] >= prob_threshold else 0
                    y_pred_model.append(m_pred)
                    mod_hr_all.append(
                        r["predicted_shortage_hour"] if r["predicted_shortage_hour"] is not None else np.nan
                    )

                    b_pred = 1 if r["available_inventory"] <= r["reorder_point"] else 0
                    y_pred_base.append(b_pred)
                    base_hr_all.append(0.0 if r["available_inventory"] == 0 else float(h) / 2.0)

            yt = np.asarray(y_true_all)
            ah = np.asarray(act_hr_all, dtype=np.float64)
            horizon_results[f"{h}h"] = {
                "scenario_model": compute_classification_and_shortage_metrics(
                    yt, np.asarray(y_pred_model), ah, np.asarray(mod_hr_all, dtype=np.float64)
                ),
                "threshold_baseline": compute_classification_and_shortage_metrics(
                    yt, np.asarray(y_pred_base), ah, np.asarray(base_hr_all, dtype=np.float64)
                ),
            }
    finally:
        conn.close()

    artifact_dir.mkdir(parents=True, exist_ok=True)
    eval_out = {
        "store_id": store_id,
        "snapshot_hours": list(snapshot_hours),
        "prob_threshold": prob_threshold,
        "horizons": horizon_results,
    }
    (artifact_dir / "risk_evaluation_metrics.json").write_text(json.dumps(eval_out, indent=2), encoding="utf-8")
    if latest_preds:
        pd.DataFrame(latest_preds).to_parquet(artifact_dir / "sku_risk_predictions.parquet", index=False)
    return eval_out


# ---------------------------------------------------------------------------
# Stage 07: Cascading Stockout Prediction
# ---------------------------------------------------------------------------


def _build_catalog_and_substitutes(
    conn: sqlite3.Connection,
    top_k_substitutes: int = 3,
    similarity_fn: Callable[[str, list[str]], list[float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Load catalog from SQLite and precompute compatible Stage 04 substitutes per SKU."""
    rows = conn.execute("SELECT * FROM products ORDER BY sku_id").fetchall()
    catalog: list[dict[str, Any]] = []
    for r in rows:
        catalog.append(
            {
                "product_id": r["sku_id"],
                "name": r["name"],
                "category": r["category"],
                "product_type": r["product_type"],
                "brand": r["brand"],
                "quantity": float(r["quantity"]),
                "price": float(r["price"]),
                "cost": float(r["cost"]),
                "dietary_tags": json.loads(r["dietary_tags"]),
                "shelf_life_days": int(r["shelf_life_days"]),
                "reorder_point": int(r["reorder_point"]),
                "text": r["text"],
            }
        )

    if not catalog:
        return [], {}

    if similarity_fn is None:
        texts = [item["text"] for item in catalog]
        vec = TfidfVectorizer()
        mat = vec.fit_transform(texts)
        text_to_row = {t: i for i, t in enumerate(texts)}

        def _cached_sim(req_text: str, cand_texts: list[str]) -> list[float]:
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

        similarity_fn = _cached_sim

    unbounded_inv = {item["product_id"]: 100_000 for item in catalog}
    sub_map: dict[str, list[dict[str, Any]]] = {}
    for item in catalog:
        recs = recommend_substitutes(
            requested_product=item,
            candidates=catalog,
            inventory=unbounded_inv,
            constraints={"requested_units": 1, "allow_multipack": True},
            similarity_fn=similarity_fn,
            top_k=top_k_substitutes,
        )
        sub_map[item["product_id"]] = recs
    return catalog, sub_map


def _consume_fifo(batches: list[dict[str, float]], needed: float) -> tuple[list[dict[str, float]], float]:
    """Consume up to `needed` physical units FIFO; return (remaining_batches, consumed)."""
    consumed = 0.0
    rem = needed
    for b in batches:
        if rem <= 0:
            break
        take = min(b["qty"], rem)
        b["qty"] -= take
        rem -= take
        consumed += take
    return [b for b in batches if b["qty"] > 0], consumed


def predict_cascading_risk(
    conn: sqlite3.Connection,
    store_id: str,
    as_of_hour: float,
    horizon_hours: int = 24,
    n_scenarios: int = 200,
    seed: int = 42,
    substitute_acceptance_prob: float = 0.65,
    max_cascade_depth: int = 3,
    top_k_substitutes: int = 3,
    similarity_fn: Callable[[str, list[str]], list[float]] | None = None,
    substitute_map: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Compare independent vs cascade-aware stockout risk using matched demand scenarios.

    `substitute_acceptance_prob` is a configurable synthetic customer-choice assumption,
    not derived from ESCI similarity scores. Enforces bounded iterations, cycle
    prevention, multi-pack physical accounting, and explicit demand conservation.
    """
    demand_df = extract_hourly_requested_demand(conn, store_id, as_of_hour)
    batches_by_sku, scheduled_by_sku, sku_meta = extract_inventory_snapshot(conn, store_id, as_of_hour)
    hourly_forecasts = forecast_hourly_demand(demand_df, as_of_hour, horizon_hours=horizon_hours)
    sub_map = substitute_map
    if sub_map is None:
        _, sub_map = _build_catalog_and_substitutes(
            conn, top_k_substitutes=top_k_substitutes, similarity_fn=similarity_fn
        )

    sku_ids = sorted(sku_meta.keys())
    n_skus = len(sku_ids)
    rng_demand = np.random.default_rng(seed)
    rng_choice = np.random.default_rng(seed + 10_000)

    # Shared matched demand scenarios: shape (n_skus, n_scenarios, horizon_hours)
    orig_demands = np.zeros((n_skus, n_scenarios, horizon_hours), dtype=np.int64)
    for idx, sid in enumerate(sku_ids):
        mu = np.maximum(hourly_forecasts[sid], 0.0)
        orig_demands[idx] = rng_demand.poisson(lam=mu, size=(n_scenarios, horizon_hours))

    # --- Pass A: Independent (no substitution) on matched scenarios ---
    ind_unmet = np.zeros((n_skus, n_scenarios), dtype=np.float64)
    ind_shortage_hrs: list[list[float]] = [[] for _ in range(n_skus)]

    for idx, sid in enumerate(sku_ids):
        meta = sku_meta[sid]
        init_b = batches_by_sku[sid]
        sched_r = scheduled_by_sku[sid]
        for s in range(n_scenarios):
            sim_b = [{"qty": b["qty"], "expiry_hour": b["expiry_hour"]} for b in init_b]
            first_hr: float | None = None
            for h in range(horizon_hours):
                cur_hr = as_of_hour + h + 1.0
                prev_hr = as_of_hour + h
                for rep in sched_r:
                    if prev_hr < rep["arrival_hour"] <= cur_hr:
                        sim_b.append({"qty": rep["qty"], "expiry_hour": rep["arrival_hour"] + meta["shelf_life_hours"]})
                sim_b = [b for b in sim_b if b["expiry_hour"] > cur_hr and b["qty"] > 0]
                d = float(orig_demands[idx, s, h])
                sim_b, consumed = _consume_fifo(sim_b, d)
                shortfall = d - consumed
                if shortfall > 0:
                    ind_unmet[idx, s] += shortfall
                    if first_hr is None:
                        first_hr = float(h + 1)
            if first_hr is not None:
                ind_shortage_hrs[idx].append(first_hr)

    # --- Pass B: Cascade-Aware on matched scenarios ---
    cas_unmet = np.zeros((n_skus, n_scenarios), dtype=np.float64)
    cas_direct_req = np.zeros((n_skus, n_scenarios), dtype=np.float64)
    cas_sub_fulfilled_req = np.zeros((n_skus, n_scenarios), dtype=np.float64)
    cas_redir_in_req = np.zeros((n_skus, n_scenarios), dtype=np.float64)
    cas_redir_in_phys = np.zeros((n_skus, n_scenarios), dtype=np.float64)
    cas_shortage_hrs: list[list[float]] = [[] for _ in range(n_skus)]
    path_totals: dict[tuple[str, str, int], dict[str, float]] = {}

    sku_to_idx = {sid: i for i, sid in enumerate(sku_ids)}

    for s in range(n_scenarios):
        sim_batches = {
            sid: [{"qty": b["qty"], "expiry_hour": b["expiry_hour"]} for b in batches_by_sku[sid]]
            for sid in sku_ids
        }
        first_hr_map: dict[str, float] = {}

        for h in range(horizon_hours):
            cur_hr = as_of_hour + h + 1.0
            prev_hr = as_of_hour + h

            # 1. Replenishments & expiry across all SKUs
            for sid in sku_ids:
                meta = sku_meta[sid]
                for rep in scheduled_by_sku[sid]:
                    if prev_hr < rep["arrival_hour"] <= cur_hr:
                        sim_batches[sid].append(
                            {"qty": rep["qty"], "expiry_hour": rep["arrival_hour"] + meta["shelf_life_hours"]}
                        )
                sim_batches[sid] = [b for b in sim_batches[sid] if b["expiry_hour"] > cur_hr and b["qty"] > 0]

            # 2. Direct fulfillment of each SKU's original demand
            # Track unmet packets as (origin_idx, current_sku, qty_units, visited_set)
            frontier: list[tuple[int, str, int, frozenset[str]]] = []
            for idx, sid in enumerate(sku_ids):
                d = int(orig_demands[idx, s, h])
                if d <= 0:
                    continue
                sim_batches[sid], consumed = _consume_fifo(sim_batches[sid], float(d))
                consumed_int = int(round(consumed))
                cas_direct_req[idx, s] += consumed_int
                unmet = d - consumed_int
                if unmet > 0:
                    if sid not in first_hr_map:
                        first_hr_map[sid] = float(h + 1)
                    frontier.append((idx, sid, unmet, frozenset({sid})))

            # 3. Bounded cascade propagation (never redirects already-fulfilled demand)
            for depth in range(1, max_cascade_depth + 1):
                if not frontier:
                    break
                next_frontier: list[tuple[int, str, int, frozenset[str]]] = []
                for origin_idx, cur_sid, unmet_qty, visited in frontier:
                    if depth == 1:
                        accepted = int(rng_choice.binomial(unmet_qty, substitute_acceptance_prob))
                        rejected = unmet_qty - accepted
                        cas_unmet[origin_idx, s] += rejected
                    else:
                        accepted = unmet_qty
                    if accepted <= 0:
                        continue

                    remaining_acc = accepted
                    subs = sub_map.get(cur_sid, [])
                    for sub in subs:
                        if remaining_acc <= 0:
                            break
                        target_sid = sub["product_id"]
                        if target_sid in visited:
                            continue
                        units_per_req = int(sub["units_needed"])
                        target_idx = sku_to_idx[target_sid]
                        avail_target = int(sum(b["qty"] for b in sim_batches[target_sid]))
                        max_req_absorbable = avail_target // units_per_req

                        if max_req_absorbable > 0:
                            redir_req = min(remaining_acc, max_req_absorbable)
                            redir_phys = redir_req * units_per_req
                            sim_batches[target_sid], _ = _consume_fifo(sim_batches[target_sid], float(redir_phys))
                            cas_sub_fulfilled_req[origin_idx, s] += redir_req
                            cas_redir_in_req[target_idx, s] += redir_req
                            cas_redir_in_phys[target_idx, s] += redir_phys
                            remaining_acc -= redir_req

                            edge_key = (cur_sid, target_sid, depth)
                            if edge_key not in path_totals:
                                path_totals[edge_key] = {"req_sum": 0.0, "phys_sum": 0.0}
                            path_totals[edge_key]["req_sum"] += redir_req
                            path_totals[edge_key]["phys_sum"] += redir_phys

                    # If remaining_acc > 0 and another depth remains, allow cascade via best unvisited sub
                    if remaining_acc > 0 and depth < max_cascade_depth:
                        unvisited_subs = [sub["product_id"] for sub in subs if sub["product_id"] not in visited]
                        if unvisited_subs:
                            hop_sid = unvisited_subs[0]
                            if hop_sid not in first_hr_map:
                                first_hr_map[hop_sid] = float(h + 1)
                            next_frontier.append(
                                (origin_idx, hop_sid, remaining_acc, visited | {hop_sid})
                            )
                        else:
                            cas_unmet[origin_idx, s] += remaining_acc
                    elif remaining_acc > 0:
                        cas_unmet[origin_idx, s] += remaining_acc

                frontier = next_frontier

        for sid, hr in first_hr_map.items():
            cas_shortage_hrs[sku_to_idx[sid]].append(hr)

    # Explicit demand conservation verification across all SKUs and scenarios
    total_orig_by_sku_scen = orig_demands.sum(axis=2)
    conserved = bool(
        np.allclose(total_orig_by_sku_scen, cas_direct_req + cas_sub_fulfilled_req + cas_unmet)
    )

    sku_risks: list[dict[str, Any]] = []
    secondary_risk_count = 0
    primary_risk_count = 0

    for idx, sid in enumerate(sku_ids):
        meta = sku_meta[sid]
        avail_now = int(sum(b["qty"] for b in batches_by_sku[sid]))
        exp_orig = float(np.mean(total_orig_by_sku_scen[idx]))

        ind_prob = float(np.mean(ind_unmet[idx] > 0))
        ind_exp_unmet = float(np.mean(ind_unmet[idx]))

        # Cascade stockout probability captures both unmet original demand and secondary exhaustion
        cas_prob = max(float(np.mean(cas_unmet[idx] > 0)), float(len(cas_shortage_hrs[idx]) / n_scenarios))

        cas_exp_unmet = float(np.mean(cas_unmet[idx]))
        exp_redir_in_req = float(np.mean(cas_redir_in_req[idx]))
        exp_redir_in_phys = float(np.mean(cas_redir_in_phys[idx]))
        inc_prob = cas_prob - ind_prob

        if ind_prob >= 0.25:
            primary_risk_count += 1
        if inc_prob > 0.02:
            secondary_risk_count += 1

        if inc_prob > 0.02 and ind_prob < 0.25:
            driver = "SECONDARY_CASCADE"
        elif inc_prob > 0.02 and ind_prob >= 0.25:
            driver = "MIXED"
        elif ind_prob >= 0.25:
            driver = "PRIMARY"
        else:
            driver = "LOW"

        sku_risks.append(
            {
                "store_id": store_id,
                "sku_id": sid,
                "name": meta["name"],
                "available_inventory": avail_now,
                "expected_original_demand": round(exp_orig, 4),
                "independent_stockout_probability": round(ind_prob, 4),
                "cascade_stockout_probability": round(cas_prob, 4),
                "incremental_stockout_probability": round(inc_prob, 4),
                "independent_expected_unmet": round(ind_exp_unmet, 4),
                "cascade_expected_unmet": round(cas_exp_unmet, 4),
                "expected_redirected_demand_in": round(exp_redir_in_req, 4),
                "expected_redirected_physical_in": round(exp_redir_in_phys, 4),
                "risk_driver": driver,
                "independent_revenue_at_risk": round(ind_exp_unmet * meta["price"], 2),
                "cascade_revenue_at_risk": round(cas_exp_unmet * meta["price"], 2),
            }
        )

    sku_risks.sort(
        key=lambda r: (
            -r["cascade_stockout_probability"],
            -r["incremental_stockout_probability"],
            -r["expected_redirected_demand_in"],
            r["sku_id"],
        )
    )

    propagation_paths = [
        {
            "source_sku_id": src,
            "target_sku_id": tgt,
            "cascade_depth": depth,
            "avg_redirected_requested_units": round(vals["req_sum"] / n_scenarios, 4),
            "avg_redirected_physical_units": round(vals["phys_sum"] / n_scenarios, 4),
        }
        for (src, tgt, depth), vals in sorted(
            path_totals.items(), key=lambda kv: -kv[1]["req_sum"]
        )
    ]

    total_ind_unmet = float(np.sum(np.mean(ind_unmet, axis=1)))
    total_cas_unmet = float(np.sum(np.mean(cas_unmet, axis=1)))
    total_orig_exp = float(np.sum(np.mean(total_orig_by_sku_scen, axis=1)))
    total_sub_fulfilled = float(np.sum(np.mean(cas_sub_fulfilled_req, axis=1)))

    return {
        "store_id": store_id,
        "as_of_hour": float(as_of_hour),
        "horizon_hours": int(horizon_hours),
        "synthetic_acceptance_prob": substitute_acceptance_prob,
        "demand_conservation_verified": conserved,
        "summary": {
            "total_expected_original_demand": round(total_orig_exp, 2),
            "independent_expected_unmet": round(total_ind_unmet, 2),
            "cascade_expected_unmet": round(total_cas_unmet, 2),
            "expected_substituted_requested_units": round(total_sub_fulfilled, 2),
            "net_unmet_reduction": round(total_ind_unmet - total_cas_unmet, 2),
            "primary_risk_skus": primary_risk_count,
            "secondary_risk_increase_skus": secondary_risk_count,
            "propagation_edge_count": len(propagation_paths),
        },
        "sku_risks": sku_risks,
        "propagation_paths": propagation_paths,
    }


def evaluate_cascading_risk(
    db_path: Path = DEFAULT_DB_PATH,
    store_id: str = "STORE_01",
    horizon_hours: int = 24,
    snapshot_hours: tuple[float, ...] = (168.0, 240.0, 312.0, 384.0, 456.0, 528.0, 600.0, 672.0),
    prob_threshold: float = 0.5,
    n_scenarios: int = 150,
    seed: int = 42,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> dict[str, Any]:
    """Compare independent vs cascade-aware prediction over chronological snapshots."""
    conn = get_connection(db_path)
    try:
        y_true_all, y_pred_ind, y_pred_cas = [], [], []
        dummy_hr = []
        paired_summaries = []
        latest_cascade: dict[str, Any] | None = None

        for snap in snapshot_hours:
            cas_res = predict_cascading_risk(
                conn,
                store_id=store_id,
                as_of_hour=snap,
                horizon_hours=horizon_hours,
                n_scenarios=n_scenarios,
                seed=seed,
            )
            if snap == snapshot_hours[-1]:
                latest_cascade = cas_res
            paired_summaries.append({"as_of_hour": snap, **cas_res["summary"]})

            ev_rows = conn.execute(
                """
                SELECT sku_id
                FROM inventory_events
                WHERE store_id = ? AND event_type = 'stockout'
                  AND sim_time > ? AND sim_time <= ?
                GROUP BY sku_id
                """,
                (store_id, float(snap), float(snap + horizon_hours)),
            ).fetchall()
            obs_set = {r["sku_id"] for r in ev_rows}

            for r in cas_res["sku_risks"]:
                y_true_all.append(1 if r["sku_id"] in obs_set else 0)
                y_pred_ind.append(1 if r["independent_stockout_probability"] >= prob_threshold else 0)
                y_pred_cas.append(1 if r["cascade_stockout_probability"] >= prob_threshold else 0)
                dummy_hr.append(np.nan)
    finally:
        conn.close()

    yt = np.asarray(y_true_all)
    dh = np.asarray(dummy_hr, dtype=np.float64)
    out = {
        "store_id": store_id,
        "horizon_hours": horizon_hours,
        "snapshot_hours": list(snapshot_hours),
        "limitation_note": (
            "Observed DB stockout events do not label whether a stockout was primary or "
            "substitution-induced; therefore controlled paired scenario summaries are also reported."
        ),
        "historical_stockout_classification": {
            "independent": compute_classification_and_shortage_metrics(yt, np.asarray(y_pred_ind), dh, dh),
            "cascade_aware": compute_classification_and_shortage_metrics(yt, np.asarray(y_pred_cas), dh, dh),
        },
        "paired_scenario_summary_avg": {
            "avg_independent_expected_unmet": round(
                float(np.mean([s["independent_expected_unmet"] for s in paired_summaries])), 2
            ),
            "avg_cascade_expected_unmet": round(
                float(np.mean([s["cascade_expected_unmet"] for s in paired_summaries])), 2
            ),
            "avg_net_unmet_reduction": round(
                float(np.mean([s["net_unmet_reduction"] for s in paired_summaries])), 2
            ),
            "avg_secondary_risk_increase_skus": round(
                float(np.mean([s["secondary_risk_increase_skus"] for s in paired_summaries])), 2
            ),
        },
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "cascading_risk_evaluation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if latest_cascade is not None:
        pd.DataFrame(latest_cascade["sku_risks"]).to_parquet(
            artifact_dir / "cascading_sku_risks.parquet", index=False
        )
    return out


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StockRescue AI — Stage 06 Stockout Risk Prediction")
    sub = parser.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("predict", help="Predict SKU stockout risk at a given simulation hour.")
    pr.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    pr.add_argument("--store-id", default="STORE_01")
    pr.add_argument("--as-of-hour", type=float, default=696.0)
    pr.add_argument("--horizon", type=int, default=24)
    pr.add_argument("--n-scenarios", type=int, default=200)
    pr.add_argument("--seed", type=int, default=42)

    ev = sub.add_parser("evaluate", help="Evaluate risk predictions over chronological snapshots.")
    ev.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    ev.add_argument("--store-id", default="STORE_01")
    ev.add_argument("--horizons", type=int, nargs="+", default=[6, 12, 24])
    ev.add_argument("--seed", type=int, default=42)

    cas = sub.add_parser("cascade", help="Predict cascading stockout risk at a simulation hour.")
    cas.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    cas.add_argument("--store-id", default="STORE_01")
    cas.add_argument("--as-of-hour", type=float, default=672.0)
    cas.add_argument("--horizon", type=int, default=24)
    cas.add_argument("--n-scenarios", type=int, default=200)
    cas.add_argument("--seed", type=int, default=42)

    evc = sub.add_parser("evaluate-cascade", help="Compare independent vs cascade-aware risk over snapshots.")
    evc.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    evc.add_argument("--store-id", default="STORE_01")
    evc.add_argument("--horizon", type=int, default=24)
    evc.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if args.command == "predict":
        conn = get_connection(args.db_path)
        try:
            res = predict_sku_risk(
                conn,
                store_id=args.store_id,
                as_of_hour=args.as_of_hour,
                horizon_hours=args.horizon,
                n_scenarios=args.n_scenarios,
                seed=args.seed,
            )
            print(json.dumps(res[:10], indent=2))
        finally:
            conn.close()
    elif args.command == "evaluate":
        res = evaluate_risk_predictions(
            db_path=args.db_path,
            store_id=args.store_id,
            horizons=tuple(args.horizons),
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "cascade":
        conn = get_connection(args.db_path)
        try:
            res = predict_cascading_risk(
                conn,
                store_id=args.store_id,
                as_of_hour=args.as_of_hour,
                horizon_hours=args.horizon,
                n_scenarios=args.n_scenarios,
                seed=args.seed,
            )
            out_preview = {
                "summary": res["summary"],
                "demand_conservation_verified": res["demand_conservation_verified"],
                "top_sku_risks": res["sku_risks"][:5],
                "top_propagation_paths": res["propagation_paths"][:5],
            }
            print(json.dumps(out_preview, indent=2))
        finally:
            conn.close()
    elif args.command == "evaluate-cascade":
        res = evaluate_cascading_risk(
            db_path=args.db_path,
            store_id=args.store_id,
            horizon_hours=args.horizon,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
