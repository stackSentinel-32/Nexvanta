"""Paired synthetic store experiments. Each run owns its database and random streams."""
import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.simulator import SCENARIOS, Scenario, run_simulation

POLICIES = {"none": "none", "similarity": "baseline", "inventory": "inventory",
            "greedy": "greedy", "barc": "barc"}
VARIANTS = {"higher_penalty": {"unmet_penalty": 2.0},
            "no_basket": {"basket_utility": False}, "independent_ranking": {"cascade_ranking": False}}


def run_case(seed, label, days, warmup, limit, skus=20, *, scenario: Scenario | None = None, trace=None,
             compare_service=False):
    if label not in POLICIES and label not in VARIANTS and label != "barc-v2":
        raise ValueError(f"Unknown evaluation policy {label}")
    if trace is not None and scenario is None:
        raise ValueError("Stockout trace requires a scenario")
    start = perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "store.sqlite"
        run = run_simulation(days=days + warmup, n_skus=skus, seed=seed, warmup_days=warmup,
                             policy="barc-v2" if label == "barc-v2" else POLICIES.get(label, "barc"),
                             matched=True, solver_time_limit=limit, compare_service=compare_service,
                             db_path=db, metrics_path=Path(tmp) / "metrics.json",
                             scenario=scenario, **VARIANTS.get(label, {}))
        with closing(sqlite3.connect(db)) as conn:
            spend = conn.execute("""SELECT ordered_at, SUM(ordered_qty * ROUND(cost * 100))
                FROM replenishments JOIN products USING(sku_id) GROUP BY ordered_at""").fetchall()
            if trace is not None:
                trace["arrivals"] = {
                    (hour, sku): arrival for hour, sku, arrival in conn.execute(
                        "SELECT ordered_at, sku_id, expected_arrival FROM replenishments")
                }
                trace["stockouts"] = {
                    (json.loads(note)["order_id"], sku) for sku, note in conn.execute(
                        """SELECT sku_id, note FROM inventory_events
                        WHERE event_type='stockout' AND sim_time>=?""", (warmup * 24,))
                }
    m = run["metrics"]
    conserved = m["requested_units"] == m["requested_units_fulfilled"] + m["unmet_units"]
    if not conserved or not run["inventory_conservation"]["conserved"] or any(c > 6000 for _, c in spend):
        raise ValueError(f"Conservation or budget failure for {label} seed {seed}")
    keys = ("profit", "revenue", "requested_units", "requested_units_fulfilled", "basket_completion_rate",
            "abandoned_orders", "lost_sales_value", "stockout_events", "substitution_offers",
            "substitution_acceptances", "substitution_acceptance_rate", "holding_cost", "wastage_cost",
            "wastage_units", "same_basket_induced_stockouts", "total_orders")
    row = dict(seed=seed, policy=label, **{k: m[k] for k in keys},
               fulfilment=m["requested_units_fulfilled"] / max(1, m["requested_units"]),
               abandonment=m["abandoned_orders"] / max(1, m["total_orders"]),
               procurement=sum(c for t, c in spend if t >= warmup * 24) / 100,
               fallbacks=m.get("barc_fallbacks", 0), demand_digest=run["demand_digest"],
               runtime_seconds=perf_counter()-start)
    if scenario is not None:
        row.update({key: m[key] for key in (
            "prior_substitution_stockouts", "same_basket_only_stockouts", "combined_substitution_stockouts",
            "original_or_unresolved_stockouts", "multiple_compatible_offers", "delayed_supplier_orders",
            "surge_orders", "received_units",
        )})
    if compare_service:
        reviews = m["barc_reviews"]
        row.update(reviews=reviews, solver_seconds=m.get("solver_seconds", 0),
                   mean_service_slack=m.get("service_slack", 0) / max(1, reviews),
                   fallback_frequency=m["barc_fallbacks"] / max(1, reviews),
                   forecast_completed_baskets=m.get("forecast_completed_baskets", 0),
                   representative_baskets=m.get("representative_baskets", 0))
    return row


def verify_matched_conditions(row, trace, reference, reference_trace):
    if row["demand_digest"] != reference["demand_digest"]:
        raise ValueError("Exogenous demand differs across policies")
    arrivals, baseline = trace["arrivals"], reference_trace["arrivals"]
    if any(arrivals[key] != baseline[key] for key in arrivals.keys() & baseline.keys()):
        raise ValueError("Supplier conditions differ for matching SKU orders")


def compare_to_no_substitution(row, trace, reference, reference_trace):
    """Paired policy effects on the same original requests, inclusive of downstream decisions."""
    verify_matched_conditions(row, trace, reference, reference_trace)
    observed, control = trace["stockouts"], reference_trace["stockouts"]
    return dict(policy_only_stockouts=len(observed - control), no_substitution_only_stockouts=len(control - observed))


def run_scenario_smoke(seed, days, warmup, limit, skus):
    rows = []
    for name, scenario in SCENARIOS.items():
        control_trace = {}
        control = run_case(seed, "none", days, warmup, limit, skus, scenario=scenario, trace=control_trace)
        rows.append(dict(scenario=name, **control))
        for policy in ("similarity", "inventory"):
            trace = {}
            row = run_case(seed, policy, days, warmup, limit, skus, scenario=scenario, trace=trace)
            rows.append(dict(scenario=name, **row, **compare_to_no_substitution(row, trace, control, control_trace)))
    return rows


def summarize(frame):
    if frame.groupby("seed").demand_digest.nunique().max() != 1:
        raise ValueError("Exogenous demand differs across policies")
    values = frame.drop(columns=["demand_digest", "runtime_seconds"]).set_index(["policy", "seed"])
    paired = []
    for label, base in [("similarity","none"), ("inventory","similarity"), ("greedy","inventory"),
                        ("barc","similarity"), ("barc","greedy"), *((v,"barc") for v in VARIANTS)]:
        if label in values.index.get_level_values("policy") and base in values.index.get_level_values("policy"):
            diff = values.loc[label].subtract(values.loc[base]).dropna()
            paired.append(diff.assign(comparison=f"{label} minus {base}").reset_index())
    return values.groupby(level="policy").agg(["mean","std"]), pd.concat(paired, ignore_index=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["quick", "extended", "scenario-smoke", "service-dev"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--skus", type=int, help="Scenario smoke catalog size (60–100)")
    parser.add_argument("--days", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--solver-limit", type=float, default=1)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation"))
    args = parser.parse_args(argv)
    if args.mode == "service-dev":
        if (args.seeds not in (None, [41]) or args.days not in (None, 2) or args.warmup != 1
                or args.skus not in (None, 60) or not 0 < args.solver_limit <= 3):
            parser.error("Service development uses seed 41, 60 SKUs, 1+2 days and a solver limit up to 3s")
        rows, traces = [], []
        for label in ("greedy", "barc", "barc-v2"):
            trace = {}
            rows.append(run_case(41, label, 2, 1, args.solver_limit, 60, scenario=SCENARIOS["normal"],
                                 trace=trace, compare_service=True))
            for previous, other in zip(rows[:-1], traces):
                verify_matched_conditions(rows[-1], trace, previous, other)
            traces.append(trace)
        print(json.dumps(rows, indent=2))
        return
    if args.mode == "scenario-smoke":
        seeds = args.seeds or [42]
        days = 2 if args.days is None else args.days
        skus = 60 if args.skus is None else args.skus
        if len(seeds) != 1 or not 1 <= days <= 3 or not 0 <= args.warmup <= 1 or not 60 <= skus <= 100:
            parser.error("Scenario smoke uses one seed, 1–3 scored days, 0–1 warm-up days and 60–100 SKUs")
        rows = run_scenario_smoke(seeds[0], days, args.warmup, args.solver_limit, skus)
        print(json.dumps(rows, indent=2))
        return
    if args.skus is not None:
        parser.error("--skus applies to scenario-smoke")
    args.seeds = args.seeds or [42, 43, 44]
    days = args.days if args.days is not None else (7 if args.mode == "quick" else 14)
    if days < 1 or args.warmup < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive evaluation days, nonnegative warm-up and distinct seeds")
    start = perf_counter()
    rows = []
    for seed in args.seeds:
        variants = list(VARIANTS) if seed == args.seeds[0] or args.mode == "extended" else []
        for label in [*POLICIES, *variants]:
            rows.append(run_case(seed, label, days, args.warmup, args.solver_limit))
            print(seed, label, round(rows[-1]["runtime_seconds"], 2), flush=True)
    table = pd.DataFrame(rows)
    summary, paired = summarize(table)
    out = args.output / args.mode
    out.mkdir(exist_ok=True, parents=True)
    table.to_csv(out / "runs.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9,4))
    for ax, col in zip(axes, ["profit","fulfilment"]):
        table[table.policy.isin(POLICIES)].pivot(index="policy", columns="seed", values=col).reindex(POLICIES).plot.bar(ax=ax)
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "comparison.png")
    plt.close(fig)
    summary.columns = ["_".join(pair) for pair in summary.columns]
    payload = dict(days=days, warmup=args.warmup, seeds=args.seeds, solver_limit=args.solver_limit,
                   seconds=perf_counter()-start, policy=json.loads(summary.to_json(orient="index")),
                   paired_means=json.loads(paired.drop(columns="seed").groupby("comparison").mean().to_json(orient="index")))
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
