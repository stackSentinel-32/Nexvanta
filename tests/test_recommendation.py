"""Focused unit tests for Stage 04 substitute recommendation and ESCI metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.recommendation import (
    compute_ranking_metrics_at_k,
    evaluate_esci_scores,
    recommend_substitutes,
)


def _fixed_sim(_req: str, cands: list[str]) -> list[float]:
    return [0.9 if "oat" in c.lower() else 0.7 for c in cands]


def test_compatibility_filtering_missing_mandatory_and_dietary() -> None:
    requested = {
        "product_id": "P0",
        "product_type": "plant_milk",
        "price": 4.00,
        "quantity": 1000,
        "brand": "OatCo",
        "text": "OatCo Organic Oat Milk 1L",
    }
    candidates = [
        # Valid compatible candidate
        {"product_id": "P1", "product_type": "plant_milk", "price": 4.20, "quantity": 1000, "brand": "OatCo", "dietary_tags": ["vegan", "dairy_free"], "text": "OatCo Barista Oat Milk 1L"},
        # Wrong product type
        {"product_id": "P2", "product_type": "cheese", "price": 4.00, "quantity": 1000, "brand": "OatCo", "dietary_tags": ["vegan"], "text": "Vegan Cheese"},
        # Missing mandatory price
        {"product_id": "P3", "product_type": "plant_milk", "price": None, "quantity": 1000, "brand": "OatCo", "dietary_tags": ["vegan"], "text": "Oat Milk"},
        # Missing dietary_tags when dietary constraint is required -> must be rejected
        {"product_id": "P4", "product_type": "plant_milk", "price": 3.50, "quantity": 1000, "brand": "AlmondCo", "dietary_tags": None, "text": "Almond Milk"},
        # Exceeds hard budget
        {"product_id": "P5", "product_type": "plant_milk", "price": 6.00, "quantity": 1000, "brand": "OatCo", "dietary_tags": ["vegan"], "text": "Premium Oat Milk"},
    ]
    inventory = {"P1": 5, "P2": 5, "P3": 5, "P4": 5, "P5": 5}
    constraints = {"required_dietary_tags": ["vegan"], "max_budget": 5.00}

    recs = recommend_substitutes(
        requested, candidates, inventory, constraints=constraints, similarity_fn=_fixed_sim
    )
    assert [r["product_id"] for r in recs] == ["P1"]
    assert recs[0]["units_needed"] == 1
    assert "type=plant_milk" in recs[0]["explanation"]


def test_multipack_and_inventory_limits() -> None:
    requested = {
        "product_id": "P0",
        "product_type": "juice",
        "price": 5.00,
        "quantity": 1000,
        "brand": "Fresh",
        "text": "Fresh Orange Juice 1L",
    }
    candidates = [
        # 500ml pack -> needs 2 units; inventory has 3 -> allowed!
        {"product_id": "P_500", "product_type": "juice", "price": 2.40, "quantity": 500, "brand": "Fresh", "text": "Fresh Orange Juice 500ml"},
        # 250ml pack -> needs 4 units; inventory only has 2 -> rejected!
        {"product_id": "P_250", "product_type": "juice", "price": 1.20, "quantity": 250, "brand": "Fresh", "text": "Fresh Orange Juice 250ml"},
    ]
    inventory = {"P_500": 3, "P_250": 2}

    recs = recommend_substitutes(requested, candidates, inventory, similarity_fn=_fixed_sim)
    assert [r["product_id"] for r in recs] == ["P_500"]
    assert recs[0]["units_needed"] == 2
    assert recs[0]["total_price"] == pytest.approx(4.80)
    assert "multi-pack(2x500)" in recs[0]["explanation"]

    # Disabling multipack rejects P_500
    recs_no_mp = recommend_substitutes(
        requested, candidates, inventory, constraints={"allow_multipack": False}, similarity_fn=_fixed_sim
    )
    assert recs_no_mp == []


def test_empty_candidates_returns_empty_list() -> None:
    requested = {"product_id": "P0", "product_type": "milk", "price": 3.0, "quantity": 500}
    assert recommend_substitutes(requested, [], inventory={}) == []


def test_ranking_metrics_and_esci_denominators() -> None:
    # Query 1: 2 positives at ranks 1 and 3 (0-indexed 0 and 2)
    y_bin = np.array([1, 0, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    m = compute_ranking_metrics_at_k(y_bin, scores, k=5)

    assert m["precision_at_k"] == pytest.approx(2 / 5)
    assert m["recall_at_k"] == pytest.approx(1.0)
    expected_dcg = 1.0 / np.log2(2) + 1.0 / np.log2(4)
    expected_idcg = 1.0 / np.log2(2) + 1.0 / np.log2(3)
    assert m["ndcg_at_k"] == pytest.approx(expected_dcg / expected_idcg)

    # Query 2 has NO 'S' labels (only 'E' and 'C') -> tests denominator separation
    test_df = pd.DataFrame(
        [
            {"query_id": 1, "esci_label": "S"},
            {"query_id": 1, "esci_label": "E"},
            {"query_id": 2, "esci_label": "E"},
            {"query_id": 2, "esci_label": "C"},
        ]
    )
    res = evaluate_esci_scores(test_df, np.array([0.9, 0.1, 0.8, 0.2]), k=5)
    assert res["total_queries"] == 2
    assert res["queries_with_substitutes"] == 1
    assert res["queries_without_substitutes"] == 1
    assert res["metrics_over_queries_with_substitutes"]["recall@5"] == pytest.approx(1.0)
    assert res["metrics_over_all_queries"]["recall@5"] == pytest.approx(0.5)
