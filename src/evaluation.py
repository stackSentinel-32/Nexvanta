"""Paired synthetic store experiments. Each run owns its database and random streams."""
import argparse
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.optimization import ServicePolicy
from src.simulator import SCENARIOS, Scenario, run_simulation

POLICIES = {"none": "none", "similarity": "baseline", "inventory": "inventory",
            "greedy": "greedy", "barc": "barc"}
VARIANTS = {"higher_penalty": {"unmet_penalty": 2.0},
            "no_basket": {"basket_utility": False}, "independent_ranking": {"cascade_ranking": False}}

STAGE14_POLICIES = ("none", "similarity", "inventory", "greedy", "barc", "barc-v2")
STAGE14_SEEDS = (42, 43, 44)
STAGE14_SKUS = 60
STAGE14_WARMUP_DAYS = 1
STAGE14_SCORED_DAYS = 7
STAGE14_SOLVER_LIMIT = 3.0
STAGE14_DEV_SEED = 41
STAGE14_ABLATION_DAYS = 2

STAGE14_PAIRED_COMPARISONS = (
    ("similarity", "none"),
    ("inventory", "similarity"),
    ("greedy", "inventory"),
    ("barc", "similarity"),
    ("barc", "greedy"),
    ("barc-v2", "similarity"),
    ("barc-v2", "greedy"),
    ("barc-v2", "barc"),
)

# Bounded development-seed (seed 41) V2 ablations and sensitivity configurations.
# Strictly isolated from evaluation seeds 42-44; never used to retune frozen evaluation policies.
V2_ABLATIONS = {
    "greedy": {"policy": "greedy"},
    "barc": {"policy": "barc"},
    "barc-v2": {"policy": "barc-v2", "service_policy": ServicePolicy(3.0, 0.85, 2.0, 0.40)},
    "v2_no_completion": {"policy": "barc-v2", "service_policy": ServicePolicy(0.0, 0.85, 2.0, 0.40)},
    "v2_no_service_floor": {"policy": "barc-v2", "service_policy": ServicePolicy(3.0, 0.0, 0.0, 0.40)},
    "v2_no_cascade_cost": {"policy": "barc-v2", "service_policy": ServicePolicy(3.0, 0.85, 2.0, 0.0)},
    "v2_independent_ranking": {
        "policy": "barc-v2",
        "service_policy": ServicePolicy(3.0, 0.85, 2.0, 0.40),
        "cascade_ranking": False,
    },
    "v2_completion_1.0": {"policy": "barc-v2", "service_policy": ServicePolicy(1.0, 0.85, 2.0, 0.40)},
    "v2_completion_6.0": {"policy": "barc-v2", "service_policy": ServicePolicy(6.0, 0.85, 2.0, 0.40)},
    "v2_target_0.75": {"policy": "barc-v2", "service_policy": ServicePolicy(3.0, 0.75, 2.0, 0.40)},
    "v2_target_0.95": {"policy": "barc-v2", "service_policy": ServicePolicy(3.0, 0.95, 2.0, 0.40)},
    "v2_slack_0.5": {"policy": "barc-v2", "service_policy": ServicePolicy(3.0, 0.85, 0.5, 0.40)},
    "v2_cascade_1.0": {"policy": "barc-v2", "service_policy": ServicePolicy(3.0, 0.85, 2.0, 1.0)},
}

ATTRIBUTION_METHODOLOGY_NOTE = (
    "Stockout cascade indicators (same_basket_induced_stockouts, prior_substitution_stockouts, "
    "same_basket_only_stockouts, combined_substitution_stockouts) measure conditional batch-accounting "
    "attribution holding other withdrawals, receipts, and expiry fixed. Counterfactual metrics "
    "(policy_only_stockouts, no_substitution_only_stockouts) compare identical exogenous order requests "
    "against the matched no-substitution policy, capturing combined downstream effects of substitutions, "
    "basket completion/abandonment, and replenishment timing rather than isolated causal proof."
)


def _resolve_policy_spec(label: str, service_policy: ServicePolicy | None = None):
    if label in POLICIES:
        return POLICIES[label], service_policy, {}
    if label in VARIANTS:
        return "barc", service_policy, dict(VARIANTS[label])
    if label == "barc-v2":
        return "barc-v2", service_policy, {}
    if label in V2_ABLATIONS:
        spec = V2_ABLATIONS[label]
        svc = service_policy if service_policy is not None else spec.get("service_policy")
        overrides = {k: v for k, v in spec.items() if k not in ("policy", "service_policy")}
        return spec["policy"], svc, overrides
    raise ValueError(f"Unknown evaluation policy {label}")


def run_case(seed, label, days, warmup, limit, skus=20, *, scenario: Scenario | None = None, trace=None,
             compare_service=False, service_policy: ServicePolicy | None = None):
    sim_policy, svc, overrides = _resolve_policy_spec(label, service_policy=service_policy)
    if trace is not None and scenario is None:
        raise ValueError("Stockout trace requires a scenario")
    is_planning = sim_policy in ("greedy", "barc", "barc-v2")
    start = perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "store.sqlite"
        run = run_simulation(days=days + warmup, n_skus=skus, seed=seed, warmup_days=warmup,
                             policy=sim_policy,
                             matched=True, solver_time_limit=limit,
                             compare_service=(compare_service and is_planning),
                             service_policy=svc,
                             db_path=db, metrics_path=Path(tmp) / "metrics.json",
                             scenario=scenario, **overrides)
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
    keys = ("profit", "revenue", "cogs", "requested_units", "requested_units_fulfilled", "unmet_units",
            "substituted_requested_units", "substituted_physical_units", "basket_completion_rate",
            "abandoned_orders", "lost_sales_value", "stockout_events", "substitution_offers",
            "substitution_acceptances", "substitution_acceptance_rate", "holding_cost", "wastage_cost",
            "wastage_units", "same_basket_induced_stockouts", "total_orders")
    scored_spend = [c for t, c in spend if t >= warmup * 24]
    row = dict(seed=seed, policy=label, **{k: m[k] for k in keys},
               fulfilment=m["requested_units_fulfilled"] / max(1, m["requested_units"]),
               abandonment=m["abandoned_orders"] / max(1, m["total_orders"]),
               procurement=sum(scored_spend) / 100,
               max_review_spend=max(scored_spend, default=0) / 100,
               fallbacks=m.get("barc_fallbacks", 0), demand_digest=run["demand_digest"],
               runtime_seconds=perf_counter() - start)
    if scenario is not None:
        row.update({key: m[key] for key in (
            "prior_substitution_stockouts", "same_basket_only_stockouts", "combined_substitution_stockouts",
            "original_or_unresolved_stockouts", "multiple_compatible_offers", "delayed_supplier_orders",
            "surge_orders", "received_units",
        )})
    if compare_service:
        reviews = m.get("barc_reviews", 0)
        row.update(reviews=reviews, solver_seconds=m.get("solver_seconds", 0.0),
                   mean_service_slack=m.get("service_slack", 0.0) / max(1, reviews),
                   fallback_frequency=m.get("barc_fallbacks", 0) / max(1, reviews),
                   forecast_completed_baskets=m.get("forecast_completed_baskets", 0.0),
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
    for label, base in [("similarity", "none"), ("inventory", "similarity"), ("greedy", "inventory"),
                        ("barc", "similarity"), ("barc", "greedy"), *((v, "barc") for v in VARIANTS)]:
        if label in values.index.get_level_values("policy") and base in values.index.get_level_values("policy"):
            diff = values.loc[label].subtract(values.loc[base]).dropna()
            paired.append(diff.assign(comparison=f"{label} minus {base}").reset_index())
    return values.groupby(level="policy").agg(["mean", "std"]), pd.concat(paired, ignore_index=True)


def summarize_comprehensive(frame: pd.DataFrame):
    """Compute scenario-wise statistics, overall statistics, and paired policy differences."""
    if frame.groupby(["scenario", "seed"]).demand_digest.nunique().max() != 1:
        raise ValueError("Exogenous demand differs across policies within a scenario-seed pair")

    drop_cols = [c for c in ("demand_digest", "runtime_seconds") if c in frame.columns]
    values = frame.drop(columns=drop_cols).set_index(["scenario", "policy", "seed"])

    scenario_stats = values.groupby(level=["scenario", "policy"]).agg(["mean", "std"])
    overall_stats = values.groupby(level="policy").agg(["mean", "std"])

    by_policy = frame.drop(columns=drop_cols).set_index(["policy", "scenario", "seed"])
    available_policies = set(by_policy.index.get_level_values("policy"))

    paired_frames = []
    for label, base in STAGE14_PAIRED_COMPARISONS:
        if label in available_policies and base in available_policies:
            diff = by_policy.loc[label].subtract(by_policy.loc[base]).dropna(how="all")
            paired_frames.append(diff.assign(comparison=f"{label} minus {base}").reset_index())

    paired_df = pd.concat(paired_frames, ignore_index=True) if paired_frames else pd.DataFrame()
    if not paired_df.empty:
        paired_vals = paired_df.set_index(["scenario", "comparison", "seed"])
        paired_scenario_stats = paired_vals.groupby(level=["scenario", "comparison"]).agg(["mean", "std"])
        paired_overall_stats = paired_vals.groupby(level="comparison").agg(["mean", "std"])
    else:
        paired_scenario_stats = pd.DataFrame()
        paired_overall_stats = pd.DataFrame()

    return scenario_stats, overall_stats, paired_df, paired_scenario_stats, paired_overall_stats


def _serialize_trace(trace: dict) -> dict:
    return {
        "arrivals": [[float(h), str(sku), float(arr)] for (h, sku), arr in sorted(trace["arrivals"].items())],
        "stockouts": [[str(oid), str(sku)] for oid, sku in sorted(trace["stockouts"])],
    }


def _deserialize_trace(payload: dict) -> dict:
    return {
        "arrivals": {(float(h), str(sku)): float(arr) for h, sku, arr in payload["arrivals"]},
        "stockouts": {(str(oid), str(sku)) for oid, sku in payload["stockouts"]},
    }


def _load_checkpoint(checkpoint_path: Path) -> dict[str, tuple[dict, dict]]:
    cache: dict[str, tuple[dict, dict]] = {}
    if not checkpoint_path.exists():
        return cache
    with checkpoint_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            cache[record["run_key"]] = (record["row"], _deserialize_trace(record["trace"]))
    return cache


def _append_checkpoint(checkpoint_path: Path, run_key: str, row: dict, trace: dict) -> None:
    payload = {"run_key": run_key, "row": row, "trace": _serialize_trace(trace)}
    with checkpoint_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _flatten_multiindex_stats(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = ["_".join(pair) for pair in out.columns]
    return out


def summarize_v2_ablations(ablation_df: pd.DataFrame) -> pd.DataFrame:
    """Attach profit, fulfilment, completion, and wastage deltas vs barc-v2, barc, and greedy."""
    out = ablation_df.copy()
    by_label = out.set_index("policy")
    for ref_name, suffix in (("barc-v2", "v2"), ("barc", "barc"), ("greedy", "greedy")):
        if ref_name in by_label.index:
            ref = by_label.loc[ref_name]
            out[f"profit_vs_{suffix}"] = out["profit"] - float(ref["profit"])
            out[f"fulfilment_vs_{suffix}"] = out["fulfilment"] - float(ref["fulfilment"])
            out[f"completion_vs_{suffix}"] = out["basket_completion_rate"] - float(ref["basket_completion_rate"])
            out[f"wastage_cost_vs_{suffix}"] = out["wastage_cost"] - float(ref["wastage_cost"])
    return out


def _save_comprehensive_plot(main_df: pd.DataFrame, policies: tuple[str, ...], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, title in zip(
        axes,
        ("profit", "basket_completion_rate"),
        ("Mean Realized Profit by Scenario", "Mean Basket Completion Rate by Scenario"),
    ):
        piv = (
            main_df.groupby(["scenario", "policy"])[col]
            .mean()
            .unstack("policy")
            .reindex(columns=[p for p in policies if p in set(main_df["policy"])])
        )
        piv.plot.bar(ax=ax)
        ax.set_title(title)
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_comprehensive_evaluation(
    out_dir: Path,
    *,
    scenarios: tuple[str, ...] = tuple(SCENARIOS.keys()),
    policies: tuple[str, ...] = STAGE14_POLICIES,
    seeds: tuple[int, ...] | list[int] = STAGE14_SEEDS,
    skus: int = STAGE14_SKUS,
    warmup: int = STAGE14_WARMUP_DAYS,
    days: int = STAGE14_SCORED_DAYS,
    solver_limit: float = STAGE14_SOLVER_LIMIT,
    run_ablations: bool = True,
    ablation_seed: int = STAGE14_DEV_SEED,
    ablation_days: int = STAGE14_ABLATION_DAYS,
    ablation_labels: tuple[str, ...] = tuple(V2_ABLATIONS.keys()),
    overwrite: bool = False,
    verbose: bool = True,
) -> dict:
    """Execute resumable Stage 14 multi-scenario evaluation and seed-41 V2 ablations."""
    seeds_tuple = tuple(int(s) for s in seeds)
    if len(set(seeds_tuple)) != len(seeds_tuple):
        raise ValueError("Evaluation seeds must be distinct")
    if run_ablations and ablation_seed in seeds_tuple:
        raise ValueError("Development ablation seed must remain isolated from evaluation seeds")
    if "none" not in policies:
        raise ValueError("Comprehensive evaluation requires 'none' policy as matched control")
    if any(name not in SCENARIOS for name in scenarios):
        raise ValueError("Unknown scenario requested")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    checkpoint_path = out_dir / "checkpoint.jsonl"

    manifest = {
        "skus": int(skus),
        "warmup": int(warmup),
        "days": int(days),
        "solver_limit": float(solver_limit),
        "ablation_seed": int(ablation_seed),
        "ablation_days": int(ablation_days),
    }

    if overwrite:
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        if manifest_path.exists():
            manifest_path.unlink()
    elif manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(
                f"Existing checkpoint in {out_dir} has parameters {existing} != {manifest}. "
                "Pass --overwrite or specify a different --output directory."
            )

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cache = _load_checkpoint(checkpoint_path)

    start_wall = perf_counter()
    skipped_runs = 0
    executed_runs = 0

    ordered_policies = ("none", *[p for p in policies if p != "none"])
    policy_rank = {p: idx for idx, p in enumerate(policies)}
    main_rows: list[dict] = []

    for scenario_name in scenarios:
        scenario_obj = SCENARIOS[scenario_name]
        for seed in seeds_tuple:
            group_rows: dict[str, dict] = {}
            group_traces: dict[str, dict] = {}
            for label in ordered_policies:
                run_key = (
                    f"main|{scenario_name}|seed={seed}|policy={label}"
                    f"|skus={skus}|w={warmup}|d={days}|lim={solver_limit:g}"
                )
                if run_key in cache:
                    base_row, trace = cache[run_key]
                    skipped_runs += 1
                    status_tag = "cached"
                else:
                    trace = {}
                    raw_row = run_case(
                        seed, label, days, warmup, solver_limit, skus,
                        scenario=scenario_obj, trace=trace, compare_service=True,
                    )
                    base_row = {"scenario": scenario_name, **raw_row}
                    _append_checkpoint(checkpoint_path, run_key, base_row, trace)
                    cache[run_key] = (base_row, trace)
                    executed_runs += 1
                    status_tag = f"{base_row['runtime_seconds']:.2f}s"

                # Verify matched conditions against all previously processed policies in this (scenario, seed)
                for prev_label, prev_row in group_rows.items():
                    verify_matched_conditions(base_row, trace, prev_row, group_traces[prev_label])

                group_rows[label] = base_row
                group_traces[label] = trace
                if verbose:
                    print(f"[main] {scenario_name} seed={seed} policy={label} ({status_tag})", flush=True)

            control_row = group_rows["none"]
            control_trace = group_traces["none"]
            for label in sorted(group_rows, key=lambda p: policy_rank[p]):
                row = dict(group_rows[label])
                if label == "none":
                    row.update(policy_only_stockouts=0, no_substitution_only_stockouts=0)
                else:
                    row.update(compare_to_no_substitution(row, group_traces[label], control_row, control_trace))
                main_rows.append(row)

    main_df = pd.DataFrame(main_rows)
    (
        scenario_stats,
        overall_stats,
        paired_df,
        paired_scenario_stats,
        paired_overall_stats,
    ) = summarize_comprehensive(main_df)

    ablation_records: list[dict] = []
    if run_ablations:
        ab_rows: list[dict] = []
        ab_traces: list[dict] = []
        for label in ablation_labels:
            run_key = (
                f"ablation|normal|seed={ablation_seed}|label={label}"
                f"|skus={skus}|w={warmup}|d={ablation_days}|lim={solver_limit:g}"
            )
            if run_key in cache:
                ab_row, trace = cache[run_key]
                skipped_runs += 1
                status_tag = "cached"
            else:
                trace = {}
                raw_row = run_case(
                    ablation_seed, label, ablation_days, warmup, solver_limit, skus,
                    scenario=SCENARIOS["normal"], trace=trace, compare_service=True,
                )
                ab_row = {"scenario": "normal", **raw_row}
                _append_checkpoint(checkpoint_path, run_key, ab_row, trace)
                cache[run_key] = (ab_row, trace)
                executed_runs += 1
                status_tag = f"{ab_row['runtime_seconds']:.2f}s"

            for prev_row, prev_trace in zip(ab_rows, ab_traces):
                verify_matched_conditions(ab_row, trace, prev_row, prev_trace)

            ab_rows.append(ab_row)
            ab_traces.append(trace)
            if verbose:
                print(f"[ablation-seed{ablation_seed}] normal policy={label} ({status_tag})", flush=True)

        ablation_df = summarize_v2_ablations(pd.DataFrame(ab_rows))
        ablation_df.to_csv(out_dir / "ablation_seed41.csv", index=False)
        ablation_records = json.loads(ablation_df.to_json(orient="records"))

    main_df.to_csv(out_dir / "runs.csv", index=False)
    scen_flat = _flatten_multiindex_stats(scenario_stats)
    over_flat = _flatten_multiindex_stats(overall_stats)
    scen_flat.reset_index().to_csv(out_dir / "scenario_summary.csv", index=False)
    if not paired_df.empty:
        paired_df.to_csv(out_dir / "paired_differences.csv", index=False)
        paired_scen_flat = _flatten_multiindex_stats(paired_scenario_stats)
        paired_over_flat = _flatten_multiindex_stats(paired_overall_stats)
        paired_scen_flat.reset_index().to_csv(out_dir / "paired_summary.csv", index=False)
    else:
        paired_scen_flat = pd.DataFrame()
        paired_over_flat = pd.DataFrame()

    _save_comprehensive_plot(main_df, policies, out_dir / "comparison.png")

    scenario_nested = {
        scen: json.loads(scen_flat.loc[scen].to_json(orient="index"))
        for scen in scen_flat.index.get_level_values("scenario").unique()
    }
    paired_scenario_nested = (
        {
            scen: json.loads(paired_scen_flat.loc[scen].to_json(orient="index"))
            for scen in paired_scen_flat.index.get_level_values("scenario").unique()
        }
        if not paired_scen_flat.empty
        else {}
    )

    payload = {
        "config": {
            "scenarios": list(scenarios),
            "policies": list(policies),
            "seeds": list(seeds_tuple),
            "skus": int(skus),
            "warmup_days": int(warmup),
            "scored_days": int(days),
            "solver_limit_seconds": float(solver_limit),
            "review_budget": 60.0,
            "ablation_seed": int(ablation_seed) if run_ablations else None,
            "ablation_scored_days": int(ablation_days) if run_ablations else None,
        },
        "integrity_checks": {
            "planned_main_runs": len(scenarios) * len(seeds_tuple) * len(policies),
            "completed_main_runs": len(main_df),
            "completed_ablation_runs": len(ablation_records),
            "skipped_from_checkpoint": skipped_runs,
            "newly_executed_runs": executed_runs,
            "all_demand_conserved": bool(
                (main_df["requested_units"] == main_df["requested_units_fulfilled"] + main_df["unmet_units"]).all()
            ),
            "all_budget_compliant": bool((main_df["max_review_spend"] <= 60.0).all()),
            "all_matched_conditions_verified": True,
        },
        "attribution_methodology_note": ATTRIBUTION_METHODOLOGY_NOTE,
        "elapsed_wall_seconds": round(perf_counter() - start_wall, 3),
        "scenario_policy_summary": scenario_nested,
        "overall_policy_summary": json.loads(over_flat.to_json(orient="index")),
        "scenario_paired_summary": paired_scenario_nested,
        "overall_paired_summary": (
            json.loads(paired_over_flat.to_json(orient="index")) if not paired_over_flat.empty else {}
        ),
        "seed41_v2_ablations": ablation_records,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["quick", "extended", "scenario-smoke", "service-dev", "comprehensive", "comprehensive-smoke"],
    )
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--skus", type=int, help="Scenario smoke catalog size (60–100)")
    parser.add_argument("--days", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--solver-limit", type=float)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing Stage 14 checkpoints and restart")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip development seed-41 V2 ablations")
    args = parser.parse_args(argv)

    if args.mode == "comprehensive":
        solver_limit = STAGE14_SOLVER_LIMIT if args.solver_limit is None else args.solver_limit
        if (
            args.seeds not in (None, list(STAGE14_SEEDS))
            or args.days not in (None, STAGE14_SCORED_DAYS)
            or args.warmup != STAGE14_WARMUP_DAYS
            or args.skus not in (None, STAGE14_SKUS)
            or solver_limit != STAGE14_SOLVER_LIMIT
        ):
            parser.error(
                "Stage 14 comprehensive mode freezes 60 SKUs, 1 warm-up day, 7 scored days, "
                "seeds 42 43 44, and a 3.0s solver limit."
            )
        out = args.output / "comprehensive"
        payload = run_comprehensive_evaluation(
            out,
            run_ablations=not args.skip_ablations,
            overwrite=args.overwrite,
        )
        print(json.dumps(payload["integrity_checks"], indent=2))
        return

    if args.mode == "comprehensive-smoke":
        seeds = args.seeds or [42]
        days = 1 if args.days is None else args.days
        skus = STAGE14_SKUS if args.skus is None else args.skus
        solver_limit = 1.0 if args.solver_limit is None else args.solver_limit
        if len(seeds) != 1 or not 1 <= days <= 2 or not 0 <= args.warmup <= 1 or not 0 < solver_limit <= 3:
            parser.error("Comprehensive smoke uses 1 seed, 1–2 scored days, 0–1 warm-up days and solver limit <= 3s")
        out = args.output / "comprehensive_smoke"
        payload = run_comprehensive_evaluation(
            out,
            scenarios=("normal",),
            policies=STAGE14_POLICIES,
            seeds=tuple(seeds),
            skus=skus,
            warmup=args.warmup,
            days=days,
            solver_limit=solver_limit,
            run_ablations=not args.skip_ablations,
            ablation_seed=STAGE14_DEV_SEED,
            ablation_days=1,
            ablation_labels=("greedy", "barc", "barc-v2", "v2_no_service_floor"),
            overwrite=args.overwrite,
        )
        print(json.dumps(payload["integrity_checks"], indent=2))
        return

    solver_limit = 1.0 if args.solver_limit is None else args.solver_limit
    if args.mode == "service-dev":
        if (args.seeds not in (None, [41]) or args.days not in (None, 2) or args.warmup != 1
                or args.skus not in (None, 60) or not 0 < solver_limit <= 3):
            parser.error("Service development uses seed 41, 60 SKUs, 1+2 days and a solver limit up to 3s")
        rows, traces = [], []
        for label in ("greedy", "barc", "barc-v2"):
            trace = {}
            rows.append(run_case(41, label, 2, 1, solver_limit, 60, scenario=SCENARIOS["normal"],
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
        rows = run_scenario_smoke(seeds[0], days, args.warmup, solver_limit, skus)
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
            rows.append(run_case(seed, label, days, args.warmup, solver_limit))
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
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, col in zip(axes, ["profit", "fulfilment"]):
        table[table.policy.isin(POLICIES)].pivot(index="policy", columns="seed", values=col).reindex(POLICIES).plot.bar(ax=ax)
        ax.set_ylabel(col)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out / "comparison.png")
    plt.close(fig)
    summary.columns = ["_".join(pair) for pair in summary.columns]
    payload = dict(days=days, warmup=args.warmup, seeds=args.seeds, solver_limit=solver_limit,
                   seconds=perf_counter() - start, policy=json.loads(summary.to_json(orient="index")),
                   paired_means=json.loads(paired.drop(columns="seed").groupby("comparison").mean().to_json(orient="index")))
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
