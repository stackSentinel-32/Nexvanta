"""Focused unit tests for Stage 03 Instacart basket intelligence."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.basket import (
    build_association_graph,
    evaluate_basket_retrieval,
    get_associated_products,
    get_product_importance,
    load_association_graph,
    mine_associations,
    save_artifacts,
)


def _write_synthetic_instacart(path: Path) -> Path:
    """Create a small synthetic Instacart Parquet fixture with prior and train splits."""
    rows = [
        # Prior Order 1: {1: Milk, 2: Bread} (with duplicate Milk row to test deduplication!)
        {"order_id": 1, "user_id": 1, "product_id": 1, "product_name": "Milk", "aisle_id": 1, "aisle": "dairy", "department_id": 1, "department": "dairy", "eval_set": "prior", "source_split": "prior", "order_number": 1, "order_dow": 0, "order_hour_of_day": 10, "days_since_prior_order": None, "add_to_cart_order": 1, "reordered": 0},
        {"order_id": 1, "user_id": 1, "product_id": 1, "product_name": "Milk", "aisle_id": 1, "aisle": "dairy", "department_id": 1, "department": "dairy", "eval_set": "prior", "source_split": "prior", "order_number": 1, "order_dow": 0, "order_hour_of_day": 10, "days_since_prior_order": None, "add_to_cart_order": 2, "reordered": 0},
        {"order_id": 1, "user_id": 1, "product_id": 2, "product_name": "Bread", "aisle_id": 2, "aisle": "bakery", "department_id": 2, "department": "bakery", "eval_set": "prior", "source_split": "prior", "order_number": 1, "order_dow": 0, "order_hour_of_day": 10, "days_since_prior_order": None, "add_to_cart_order": 3, "reordered": 0},
        # Prior Order 2: {1: Milk, 2: Bread}
        {"order_id": 2, "user_id": 2, "product_id": 1, "product_name": "Milk", "aisle_id": 1, "aisle": "dairy", "department_id": 1, "department": "dairy", "eval_set": "prior", "source_split": "prior", "order_number": 1, "order_dow": 1, "order_hour_of_day": 11, "days_since_prior_order": None, "add_to_cart_order": 1, "reordered": 0},
        {"order_id": 2, "user_id": 2, "product_id": 2, "product_name": "Bread", "aisle_id": 2, "aisle": "bakery", "department_id": 2, "department": "bakery", "eval_set": "prior", "source_split": "prior", "order_number": 1, "order_dow": 1, "order_hour_of_day": 11, "days_since_prior_order": None, "add_to_cart_order": 2, "reordered": 0},
        # Prior Order 3: {1: Milk, 3: Eggs}
        {"order_id": 3, "user_id": 3, "product_id": 1, "product_name": "Milk", "aisle_id": 1, "aisle": "dairy", "department_id": 1, "department": "dairy", "eval_set": "prior", "source_split": "prior", "order_number": 1, "order_dow": 2, "order_hour_of_day": 12, "days_since_prior_order": None, "add_to_cart_order": 1, "reordered": 0},
        {"order_id": 3, "user_id": 3, "product_id": 3, "product_name": "Eggs", "aisle_id": 1, "aisle": "dairy", "department_id": 1, "department": "dairy", "eval_set": "prior", "source_split": "prior", "order_number": 1, "order_dow": 2, "order_hour_of_day": 12, "days_since_prior_order": None, "add_to_cart_order": 2, "reordered": 0},
        # Prior Order 4: {4: Banana}
        {"order_id": 4, "user_id": 4, "product_id": 4, "product_name": "Banana", "aisle_id": 3, "aisle": "produce", "department_id": 3, "department": "produce", "eval_set": "prior", "source_split": "prior", "order_number": 1, "order_dow": 3, "order_hour_of_day": 13, "days_since_prior_order": None, "add_to_cart_order": 1, "reordered": 0},
        # Train Order 10 (held-out! Must NOT be used in prior mining): {1: Milk, 2: Bread}
        {"order_id": 10, "user_id": 1, "product_id": 1, "product_name": "Milk", "aisle_id": 1, "aisle": "dairy", "department_id": 1, "department": "dairy", "eval_set": "train", "source_split": "train", "order_number": 2, "order_dow": 4, "order_hour_of_day": 9, "days_since_prior_order": 5.0, "add_to_cart_order": 1, "reordered": 1},
        {"order_id": 10, "user_id": 1, "product_id": 2, "product_name": "Bread", "aisle_id": 2, "aisle": "bakery", "department_id": 2, "department": "bakery", "eval_set": "train", "source_split": "train", "order_number": 2, "order_dow": 4, "order_hour_of_day": 9, "days_since_prior_order": 5.0, "add_to_cart_order": 2, "reordered": 1},
        # Train Order 11: {4: Banana, 5: Apple} (Apple only appears in train, testing isolation)
        {"order_id": 11, "user_id": 4, "product_id": 4, "product_name": "Banana", "aisle_id": 3, "aisle": "produce", "department_id": 3, "department": "produce", "eval_set": "train", "source_split": "train", "order_number": 2, "order_dow": 5, "order_hour_of_day": 14, "days_since_prior_order": 3.0, "add_to_cart_order": 1, "reordered": 1},
        {"order_id": 11, "user_id": 4, "product_id": 5, "product_name": "Apple", "aisle_id": 3, "aisle": "produce", "department_id": 3, "department": "produce", "eval_set": "train", "source_split": "train", "order_number": 2, "order_dow": 5, "order_hour_of_day": 14, "days_since_prior_order": 3.0, "add_to_cart_order": 2, "reordered": 0},
    ]
    out_file = path / "instacart_baskets.parquet"
    pd.DataFrame(rows).to_parquet(out_file, index=False)
    return out_file


def test_support_directional_confidence_lift_and_deduplication(tmp_path: Path) -> None:
    parquet_p = _write_synthetic_instacart(tmp_path)
    edges, products, summary = mine_associations(
        parquet_path=parquet_p,
        n_orders=10,
        min_cooccurrence=2,
        min_support=0.1,
        min_lift=1.0,
        min_confidence=0.0,
    )

    # Only 4 prior orders; train orders (10, 11) and Apple (5) must be excluded
    assert summary["sampled_prior_orders"] == 4
    assert 5 not in set(products["product_id"])

    # Milk appeared in 3 unique prior orders (duplicate in order 1 deduplicated)
    milk_row = products.loc[products["product_id"] == 1].iloc[0]
    assert milk_row["order_count"] == 3
    assert milk_row["support"] == pytest.approx(3 / 4)

    # Pair (Milk=1, Bread=2) co-occurred in 2 of 4 orders -> support=0.5
    # Directional confidence: Milk->Bread = 2/3, Bread->Milk = 2/2 = 1.0
    # Lift = 0.5 / ((3/4)*(2/4)) = 4/3
    ab = edges[(edges["source_product_id"] == 1) & (edges["target_product_id"] == 2)].iloc[0]
    ba = edges[(edges["source_product_id"] == 2) & (edges["target_product_id"] == 1)].iloc[0]
    assert ab["support"] == pytest.approx(0.5)
    assert ab["confidence"] == pytest.approx(2 / 3)
    assert ba["confidence"] == pytest.approx(1.0)
    assert ab["lift"] == pytest.approx(4 / 3)


def test_complete_basket_sampling_and_threshold_filtering(tmp_path: Path) -> None:
    parquet_p = _write_synthetic_instacart(tmp_path)

    # Sample 2 complete prior orders (orders 1 and 2) -> both have {Milk, Bread}
    edges, products, summary = mine_associations(
        parquet_path=parquet_p,
        n_orders=2,
        min_cooccurrence=2,
        min_support=0.5,
        min_lift=0.5,
        min_confidence=0.0,
    )
    assert summary["sampled_prior_orders"] == 2
    assert set(products["product_id"]) == {1, 2}

    # High min_cooccurrence filters out all pairs
    edges_filtered, _, _ = mine_associations(
        parquet_path=parquet_p,
        n_orders=4,
        min_cooccurrence=5,
        min_support=0.0,
        min_lift=1.0,
    )
    assert edges_filtered.empty


def test_graph_reconstruction_lookup_and_evaluation(tmp_path: Path) -> None:
    parquet_p = _write_synthetic_instacart(tmp_path)
    edges, products, _ = mine_associations(
        parquet_path=parquet_p,
        n_orders=10,
        min_cooccurrence=2,
        min_support=0.1,
        min_lift=1.0,
        min_confidence=0.0,
    )
    artifact_dir = tmp_path / "artifacts"
    save_artifacts(edges, products, artifact_dir=artifact_dir)

    graph, loaded_products = load_association_graph(artifact_dir)
    assert graph.number_of_edges() == len(edges)

    assocs = get_associated_products(graph, product_id=1, top_k=5)
    assert assocs.iloc[0]["target_product_id"] == 2

    imp = get_product_importance(loaded_products, product_id=1)
    assert imp is not None
    assert 0.0 <= imp["importance_score"] <= 1.0

    metrics = evaluate_basket_retrieval(
        parquet_path=parquet_p,
        graph=graph,
        products_df=loaded_products,
        n_eval_orders=10,
        k=1,
    )
    assert metrics["evaluated_train_orders"] == 2
    # On train order 10 ({Milk -> Bread}), association graph hits Bread at K=1 (0.5 overall across 2 orders)
    assert metrics["association_graph"]["hit_rate@1"] == pytest.approx(0.5)
    assert metrics["association_graph"]["recall@1"] == pytest.approx(0.5)
