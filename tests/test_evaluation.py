"""Matched synthetic comparisons and independently checked realized accounting."""
import sqlite3

import pandas as pd
import pytest

from src import evaluation
from src.simulator import SCENARIOS


def test_matched_demand_policy_isolation_and_reproducibility():
    def run(policy):
        result = evaluation.run_case(31, policy, 2, 1, 1)
        result.pop("runtime_seconds")
        return result
    off = run("none")
    on = run("similarity")
    assert off == run("none")
    assert off["demand_digest"] == on["demand_digest"]
    assert off["total_orders"] == on["total_orders"]
    assert off["requested_units"] == on["requested_units"]
    assert off["substitution_offers"] == 0 < on["substitution_offers"]
    assert off["procurement"] <= 12 * 60
    assert 0 <= off["fulfilment"] <= 1


def test_metrics_against_order_ledger_and_conservation(monkeypatch):
    simulate = evaluation.run_simulation

    def checked(**kwargs):
        result = simulate(**kwargs)
        m = result["metrics"]
        conn = sqlite3.connect(kwargs["db_path"])
        revenue, count = conn.execute("""SELECT SUM(fulfilled_total_value), COUNT(*) FROM orders
                                        WHERE sim_time >= 24""").fetchone()
        conn.close()
        assert m["total_orders"] == count
        assert m["revenue"] == pytest.approx(revenue, abs=0.01)
        assert m["profit"] == pytest.approx(revenue - m["cogs"] - m["holding_cost"] - m["wastage_cost"], abs=0.02)
        assert m["requested_units"] == m["requested_units_fulfilled"] + m["unmet_units"]
        assert result["inventory_conservation"]["conserved"]
        return result
    monkeypatch.setattr(evaluation, "run_simulation", checked)
    evaluation.run_case(30, "barc", 1, 1, 1)


def test_paired_aggregation_matches_by_seed():
    rows = [(2,"barc",12), (1,"greedy",3), (1,"barc",4), (2,"greedy",8)]
    frame = pd.DataFrame(rows, columns=["seed","policy","profit"]).assign(demand_digest="abc",runtime_seconds=0)
    summary, paired = evaluation.summarize(frame)
    assert summary.loc["barc", ("profit","mean")] == 8
    assert summary.loc["barc", ("profit","std")] == pytest.approx(32**0.5)
    assert paired.set_index("seed").profit.to_dict() == {1:1, 2:4}
    frame.loc[0,"demand_digest"] = "different"
    with pytest.raises(ValueError, match="demand"):
        evaluation.summarize(frame)


def test_disruption_is_reproducible_and_matched_with_stockout_attribution():
    scenario = SCENARIOS["supplier-disruption"]

    def run(policy):
        trace = {}
        row = evaluation.run_case(42, policy, 2, 1, 1, 60, scenario=scenario, trace=trace)
        row.pop("runtime_seconds")
        return row, trace

    baseline, reference = run("none")
    observed, trace = run("similarity")
    assert run("similarity") == (observed, trace)
    assert baseline["requested_units"] == observed["requested_units"]
    assert baseline["delayed_supplier_orders"] and observed["delayed_supplier_orders"]
    assert reference["arrivals"].keys() & trace["arrivals"].keys()
    assert observed["multiple_compatible_offers"] > 0
    assert observed["prior_substitution_stockouts"] > 0
    assert observed["stockout_events"] == sum(observed[k] for k in (
        "prior_substitution_stockouts", "same_basket_only_stockouts", "combined_substitution_stockouts",
        "original_or_unresolved_stockouts",
    ))
    paired = evaluation.compare_to_no_substitution(observed, trace, baseline, reference)
    assert paired["policy_only_stockouts"] - paired["no_substitution_only_stockouts"] == (
        observed["stockout_events"] - baseline["stockout_events"]
    )


def test_counterfactual_requires_matching_arrivals():
    row = {"demand_digest": "same"}
    with pytest.raises(ValueError, match="Supplier"):
        evaluation.compare_to_no_substitution(
            row, {"arrivals": {(4, "SYN_001"): 16}}, row, {"arrivals": {(4, "SYN_001"): 20}},
        )

def test_service_development_run_conserves_and_reports_forecast_separately():
    row = evaluation.run_case(41, "barc-v2", 1, 1, 0, 60, scenario=SCENARIOS["normal"], compare_service=True)
    assert row["reviews"] == 6 and row["fallback_frequency"] == 1
    assert row["requested_units_fulfilled"] <= row["requested_units"]
    assert row["mean_service_slack"] >= 0
    assert 0 <= row["forecast_completed_baskets"] <= row["representative_baskets"]
    assert 0 <= row["basket_completion_rate"] <= 1
