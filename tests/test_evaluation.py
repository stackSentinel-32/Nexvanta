"""Matched synthetic comparisons and independently checked realized accounting."""
import sqlite3

import pandas as pd
import pytest

from src import evaluation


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
