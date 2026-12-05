"""StockRescue AI — Stage 03: Instacart Basket Intelligence & Co-Purchase Graph.

Mines product frequencies and unordered pair co-occurrences from complete prior
baskets using DuckDB, constructs a weighted directed NetworkX association graph,
computes an interpretable basket importance score, and evaluates retrieval
against a popularity baseline on held-out train baskets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INSTACART_PATH = PROJECT_ROOT / "dataset" / "processed" / "instacart_baskets.parquet"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "models" / "basket"


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


def mine_associations(
    parquet_path: Path = DEFAULT_INSTACART_PATH,
    n_orders: int | None = 100_000,
    min_cooccurrence: int = 20,
    min_support: float = 0.0002,
    min_lift: float = 1.2,
    min_confidence: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Mine product frequencies and directional association edges from prior baskets.

    Samples complete prior orders deterministically (never individual item rows),
    deduplicates products within each order, and avoids dense matrix enumeration.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(f"Processed Instacart Parquet not found: {parquet_path}")

    p_sql = _sql_path(parquet_path)
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit = '4GB'")
    con.execute("SET threads = 2")
    try:
        limit_clause = f"ORDER BY order_id LIMIT {int(n_orders)}" if n_orders is not None else ""
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE sampled_prior_orders AS
            SELECT DISTINCT order_id
            FROM read_parquet('{p_sql}')
            WHERE source_split = 'prior'
            {limit_clause}
            """
        )
        total_orders = con.execute("SELECT COUNT(*) FROM sampled_prior_orders").fetchone()[0]
        if total_orders == 0:
            raise ValueError("No prior orders found in Instacart dataset.")

        # Deduplicate (order_id, product_id) within each basket
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE basket_items AS
            SELECT DISTINCT
                b.order_id,
                b.product_id
            FROM read_parquet('{p_sql}') b
            INNER JOIN sampled_prior_orders s ON b.order_id = s.order_id
            WHERE b.source_split = 'prior'
            """
        )

        # Product metadata lookup
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE product_meta AS
            SELECT DISTINCT
                product_id,
                product_name,
                aisle_id,
                aisle,
                department_id,
                department
            FROM read_parquet('{p_sql}')
            """
        )

        # Product order frequencies
        products_df = con.execute(
            f"""
            SELECT
                bi.product_id,
                pm.product_name,
                pm.aisle_id,
                pm.aisle,
                pm.department_id,
                pm.department,
                COUNT(*) AS order_count,
                CAST(COUNT(*) AS DOUBLE) / {float(total_orders)} AS support
            FROM basket_items bi
            LEFT JOIN product_meta pm ON bi.product_id = pm.product_id
            GROUP BY 1, 2, 3, 4, 5, 6
            ORDER BY order_count DESC, bi.product_id ASC
            """
        ).df()

        # Unordered co-occurring pairs (a.product_id < b.product_id)
        min_co_sql = max(int(min_cooccurrence), 1)
        pairs_df = con.execute(
            f"""
            WITH pair_counts AS (
                SELECT
                    a.product_id AS prod_a,
                    b.product_id AS prod_b,
                    COUNT(*) AS cooccurrence_count
                FROM basket_items a
                INNER JOIN basket_items b
                    ON a.order_id = b.order_id
                    AND a.product_id < b.product_id
                GROUP BY 1, 2
                HAVING COUNT(*) >= {min_co_sql}
                   AND (CAST(COUNT(*) AS DOUBLE) / {float(total_orders)}) >= {float(min_support)}
            )
            SELECT
                pc.prod_a,
                pc.prod_b,
                pc.cooccurrence_count,
                CAST(pc.cooccurrence_count AS DOUBLE) / {float(total_orders)} AS support
            FROM pair_counts pc
            """
        ).df()
    finally:
        con.close()

    # Compute directional edges (A -> B and B -> A)
    count_map = dict(zip(products_df["product_id"], products_df["order_count"]))
    name_map = dict(zip(products_df["product_id"], products_df["product_name"]))

    edge_rows: list[dict[str, Any]] = []
    for row in pairs_df.itertuples(index=False):
        cnt_a = count_map[row.prod_a]
        cnt_b = count_map[row.prod_b]
        sup_a = cnt_a / total_orders
        sup_b = cnt_b / total_orders
        lift = row.support / (sup_a * sup_b)
        if lift < min_lift:
            continue

        conf_ab = row.cooccurrence_count / cnt_a
        conf_ba = row.cooccurrence_count / cnt_b

        if conf_ab >= min_confidence:
            edge_rows.append(
                {
                    "source_product_id": int(row.prod_a),
                    "target_product_id": int(row.prod_b),
                    "source_product_name": name_map.get(row.prod_a, ""),
                    "target_product_name": name_map.get(row.prod_b, ""),
                    "cooccurrence_count": int(row.cooccurrence_count),
                    "support": float(row.support),
                    "confidence": float(conf_ab),
                    "lift": float(lift),
                }
            )
        if conf_ba >= min_confidence:
            edge_rows.append(
                {
                    "source_product_id": int(row.prod_b),
                    "target_product_id": int(row.prod_a),
                    "source_product_name": name_map.get(row.prod_b, ""),
                    "target_product_name": name_map.get(row.prod_a, ""),
                    "cooccurrence_count": int(row.cooccurrence_count),
                    "support": float(row.support),
                    "confidence": float(conf_ba),
                    "lift": float(lift),
                }
            )

    edges_df = pd.DataFrame(
        edge_rows,
        columns=[
            "source_product_id",
            "target_product_id",
            "source_product_name",
            "target_product_name",
            "cooccurrence_count",
            "support",
            "confidence",
            "lift",
        ],
    )
    if not edges_df.empty:
        edges_df = edges_df.sort_values(
            ["confidence", "lift", "cooccurrence_count"], ascending=[False, False, False]
        ).reset_index(drop=True)

    products_df = compute_product_importance(products_df, edges_df)
    summary = {
        "sampled_prior_orders": int(total_orders),
        "unique_products_in_sample": int(len(products_df)),
        "filtered_unordered_pairs": int(len(pairs_df)),
        "directed_edges": int(len(edges_df)),
    }
    return edges_df, products_df, summary


def compute_product_importance(
    products_df: pd.DataFrame,
    edges_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute an interpretable basket importance score for each product.

    Formula:
        raw_score(i) = support(i) * (1 + sum_{j in out(i)} confidence(i -> j) * ln(1 + lift(i, j)))
        importance_score(i) = raw_score(i) / max_k(raw_score(k))

    Limitations:
        Measures historical co-purchase prevalence and association strength only.
        Does not represent causal dependency, abandonment probability, or revenue impact.
    """
    out = products_df.copy()
    if edges_df.empty:
        out["assoc_strength"] = 0.0
    else:
        tmp = edges_df.copy()
        tmp["edge_contrib"] = tmp["confidence"] * np.log1p(tmp["lift"])
        agg = tmp.groupby("source_product_id", as_index=False)["edge_contrib"].sum().rename(
            columns={"source_product_id": "product_id", "edge_contrib": "assoc_strength"}
        )
        out = out.merge(agg, on="product_id", how="left")
        out["assoc_strength"] = out["assoc_strength"].fillna(0.0)

    out["raw_importance"] = out["support"] * (1.0 + out["assoc_strength"])
    max_imp = float(out["raw_importance"].max()) if not out.empty else 0.0
    out["importance_score"] = out["raw_importance"] / max_imp if max_imp > 0.0 else 0.0
    return out.drop(columns=["raw_importance"]).sort_values(
        "importance_score", ascending=False
    ).reset_index(drop=True)


def build_association_graph(
    edges_df: pd.DataFrame,
    products_df: pd.DataFrame | None = None,
) -> nx.DiGraph:
    """Construct a weighted directed NetworkX graph from association edges and product scores."""
    graph = nx.DiGraph()
    if products_df is not None and not products_df.empty:
        for row in products_df.itertuples(index=False):
            graph.add_node(
                int(row.product_id),
                product_name=row.product_name,
                order_count=int(row.order_count),
                support=float(row.support),
                importance_score=float(getattr(row, "importance_score", 0.0)),
            )

    for row in edges_df.itertuples(index=False):
        graph.add_edge(
            int(row.source_product_id),
            int(row.target_product_id),
            weight=float(row.confidence),
            confidence=float(row.confidence),
            lift=float(row.lift),
            support=float(row.support),
            cooccurrence_count=int(row.cooccurrence_count),
        )
    return graph


def load_association_graph(artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> tuple[nx.DiGraph, pd.DataFrame]:
    """Reconstruct the association graph from saved Parquet artifacts."""
    edges_df = pd.read_parquet(artifact_dir / "association_edges.parquet")
    products_df = pd.read_parquet(artifact_dir / "product_scores.parquet")
    return build_association_graph(edges_df, products_df), products_df


def get_associated_products(
    graph: nx.DiGraph,
    product_id: int,
    top_k: int = 10,
) -> pd.DataFrame:
    """Retrieve top-K outgoing associated products sorted by confidence then lift."""
    pid = int(product_id)
    if pid not in graph:
        return pd.DataFrame(
            columns=["target_product_id", "target_product_name", "confidence", "lift", "support", "cooccurrence_count"]
        )
    rows = []
    for nbr, attrs in graph[pid].items():
        rows.append(
            {
                "target_product_id": int(nbr),
                "target_product_name": graph.nodes[nbr].get("product_name", ""),
                "confidence": float(attrs["confidence"]),
                "lift": float(attrs["lift"]),
                "support": float(attrs["support"]),
                "cooccurrence_count": int(attrs["cooccurrence_count"]),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["confidence", "lift"], ascending=[False, False]).head(top_k).reset_index(drop=True)


def get_product_importance(products_df: pd.DataFrame, product_id: int) -> dict[str, Any] | None:
    """Look up importance score and frequency metadata for a single product."""
    match = products_df.loc[products_df["product_id"] == int(product_id)]
    if match.empty:
        return None
    row = match.iloc[0]
    return {
        "product_id": int(row["product_id"]),
        "product_name": str(row["product_name"]),
        "order_count": int(row["order_count"]),
        "support": float(row["support"]),
        "importance_score": float(row["importance_score"]),
    }


def evaluate_basket_retrieval(
    parquet_path: Path,
    graph: nx.DiGraph,
    products_df: pd.DataFrame,
    n_eval_orders: int = 10_000,
    k: int = 10,
) -> dict[str, Any]:
    """Evaluate association graph vs popularity baseline on held-out train baskets.

    For each held-out train order with >= 2 distinct products, the first half of
    items (ordered by add_to_cart_order) forms the query basket and the remaining
    items form the held-out target set.
    """
    p_sql = _sql_path(parquet_path)
    con = duckdb.connect(database=":memory:")
    try:
        df = con.execute(
            f"""
            WITH eval_orders AS (
                SELECT order_id
                FROM read_parquet('{p_sql}')
                WHERE source_split = 'train'
                GROUP BY order_id
                HAVING COUNT(DISTINCT product_id) >= 2
                ORDER BY order_id
                LIMIT {int(n_eval_orders)}
            )
            SELECT b.order_id, b.product_id, b.add_to_cart_order
            FROM read_parquet('{p_sql}') b
            INNER JOIN eval_orders e ON b.order_id = e.order_id
            WHERE b.source_split = 'train'
            ORDER BY b.order_id, b.add_to_cart_order, b.product_id
            """
        ).df()
    finally:
        con.close()

    if df.empty:
        raise ValueError("No held-out train baskets with >= 2 products found for evaluation.")

    popular_ranking = products_df.sort_values("order_count", ascending=False)["product_id"].astype(int).tolist()

    assoc_recalls: list[float] = []
    assoc_hits: list[float] = []
    pop_recalls: list[float] = []
    pop_hits: list[float] = []

    for _, grp in df.groupby("order_id", sort=False):
        items = list(dict.fromkeys(grp["product_id"].astype(int).tolist()))
        if len(items) < 2:
            continue
        split_idx = max(1, len(items) // 2)
        query_items = set(items[:split_idx])
        target_items = set(items[split_idx:])

        # Association graph recommendation: sum outgoing confidence from query items
        scores: dict[int, float] = {}
        for q in query_items:
            if q in graph:
                for nbr, attrs in graph[q].items():
                    if nbr not in query_items:
                        scores[nbr] = scores.get(nbr, 0.0) + float(attrs["confidence"])
        assoc_recs = [pid for pid, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]]

        # Popularity baseline recommendation
        pop_recs: list[int] = []
        for pid in popular_ranking:
            if pid not in query_items:
                pop_recs.append(pid)
                if len(pop_recs) == k:
                    break

        assoc_overlap = len(set(assoc_recs) & target_items)
        pop_overlap = len(set(pop_recs) & target_items)

        assoc_recalls.append(assoc_overlap / len(target_items))
        assoc_hits.append(1.0 if assoc_overlap > 0 else 0.0)
        pop_recalls.append(pop_overlap / len(target_items))
        pop_hits.append(1.0 if pop_overlap > 0 else 0.0)

    return {
        "evaluated_train_orders": len(assoc_recalls),
        "k": int(k),
        "association_graph": {
            f"recall@{k}": float(np.mean(assoc_recalls)),
            f"hit_rate@{k}": float(np.mean(assoc_hits)),
        },
        "popularity_baseline": {
            f"recall@{k}": float(np.mean(pop_recalls)),
            f"hit_rate@{k}": float(np.mean(pop_hits)),
        },
    }


def save_artifacts(
    edges_df: pd.DataFrame,
    products_df: pd.DataFrame,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> dict[str, str]:
    """Persist association edges and product importance scores as Parquet."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    edges_path = artifact_dir / "association_edges.parquet"
    products_path = artifact_dir / "product_scores.parquet"
    edges_df.to_parquet(edges_path, index=False)
    products_df.to_parquet(products_path, index=False)
    return {"edges": str(edges_path), "product_scores": str(products_path)}


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StockRescue AI — Stage 03 Basket Intelligence")
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("mine", help="Mine co-purchase associations from prior orders.")
    m.add_argument("--instacart-path", type=Path, default=DEFAULT_INSTACART_PATH)
    m.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    m.add_argument("--n-orders", type=int, default=100_000)
    m.add_argument("--min-cooccurrence", type=int, default=20)
    m.add_argument("--min-support", type=float, default=0.0002)
    m.add_argument("--min-lift", type=float, default=1.2)
    m.add_argument("--min-confidence", type=float, default=0.01)

    ev = sub.add_parser("evaluate", help="Evaluate mined graph on held-out train baskets.")
    ev.add_argument("--instacart-path", type=Path, default=DEFAULT_INSTACART_PATH)
    ev.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    ev.add_argument("--n-eval-orders", type=int, default=10_000)
    ev.add_argument("--k", type=int, default=10)

    lk = sub.add_parser("lookup", help="Look up associations and importance for a product.")
    lk.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    lk.add_argument("--product-id", type=int, required=True)
    lk.add_argument("--top-k", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "mine":
        edges_df, products_df, summary = mine_associations(
            parquet_path=args.instacart_path,
            n_orders=args.n_orders,
            min_cooccurrence=args.min_cooccurrence,
            min_support=args.min_support,
            min_lift=args.min_lift,
            min_confidence=args.min_confidence,
        )
        paths = save_artifacts(edges_df, products_df, artifact_dir=args.artifact_dir)
        print(json.dumps({"summary": summary, "artifacts": paths}, indent=2))
    elif args.command == "evaluate":
        graph, products_df = load_association_graph(args.artifact_dir)
        metrics = evaluate_basket_retrieval(
            parquet_path=args.instacart_path,
            graph=graph,
            products_df=products_df,
            n_eval_orders=args.n_eval_orders,
            k=args.k,
        )
        (args.artifact_dir / "evaluation_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        print(json.dumps(metrics, indent=2))
    elif args.command == "lookup":
        graph, products_df = load_association_graph(args.artifact_dir)
        imp = get_product_importance(products_df, args.product_id)
        assocs = get_associated_products(graph, args.product_id, top_k=args.top_k)
        print(json.dumps({"product": imp, "associations": assocs.to_dict(orient="records")}, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
