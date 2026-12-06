"""Paired synthetic store experiments. Each run owns its database and random streams."""
import argparse
import json
import sqlite3
import tempfile
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.simulator import run_simulation

POLICIES = {"none": "none", "similarity": "baseline", "inventory": "inventory",
            "greedy": "greedy", "barc": "barc"}
VARIANTS = {"higher_penalty": {"unmet_penalty": 2.0},
            "no_basket": {"basket_utility": False}, "independent_ranking": {"cascade_ranking": False}}


def run_case(seed, label, days, warmup, limit, skus=20):
    if label not in POLICIES and label not in VARIANTS:
        raise ValueError(f"Unknown evaluation policy {label}")
    start = perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "store.sqlite"
        run = run_simulation(days=days + warmup, n_skus=skus, seed=seed, warmup_days=warmup,
                             policy=POLICIES.get(label, "barc"), matched=True, solver_time_limit=limit,
                             db_path=db, metrics_path=Path(tmp) / "metrics.json", **VARIANTS.get(label, {}))
        conn = sqlite3.connect(db)
        spend = conn.execute("""SELECT ordered_at, SUM(ordered_qty * ROUND(cost * 100))
            FROM replenishments JOIN products USING(sku_id) GROUP BY ordered_at""").fetchall()
        conn.close()
    m = run["metrics"]
    conserved = m["requested_units"] == m["requested_units_fulfilled"] + m["unmet_units"]
    if not conserved or not run["inventory_conservation"]["conserved"] or any(c > 6000 for _, c in spend):
        raise ValueError(f"Conservation or budget failure for {label} seed {seed}")
    keys = ("profit", "revenue", "requested_units", "requested_units_fulfilled", "basket_completion_rate",
            "abandoned_orders", "lost_sales_value", "stockout_events", "substitution_offers",
            "substitution_acceptances", "substitution_acceptance_rate", "holding_cost", "wastage_cost",
            "wastage_units", "same_basket_induced_stockouts", "total_orders")
    return dict(seed=seed, policy=label, **{k: m[k] for k in keys},
                fulfilment=m["requested_units_fulfilled"] / max(1, m["requested_units"]),
                abandonment=m["abandoned_orders"] / max(1, m["total_orders"]),
                procurement=sum(c for t, c in spend if t >= warmup * 24) / 100,
                fallbacks=m.get("barc_fallbacks", 0), demand_digest=run["demand_digest"],
                runtime_seconds=perf_counter()-start)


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
    parser.add_argument("mode", choices=["quick","extended"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42,43,44])
    parser.add_argument("--days", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--solver-limit", type=float, default=1)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation"))
    args = parser.parse_args(argv)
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
