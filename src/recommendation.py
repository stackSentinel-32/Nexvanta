"""StockRescue AI — Stage 04: ESCI Substitute Benchmarking & Operational Substitution.

Contains two strictly separated components:
1. ESCI Relevance Benchmarking: TF-IDF baseline vs pretrained
   `sentence-transformers/all-MiniLM-L6-v2` evaluated on held-out US-English
   test queries using Precision@5, Recall@5, and binary NDCG@5 (S = Substitute).
2. Operational Product Substitution: deterministic compatibility filtering
   (inventory, product type, mandatory attributes, dietary tags, hard budget,
   multi-pack equivalence) followed by weighted multi-criteria ranking.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ESCI_PATH = PROJECT_ROOT / "dataset" / "processed" / "esci_relevance.parquet"
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "models" / "recommendation"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace("'", "''")


# ---------------------------------------------------------------------------
# Component 1: ESCI Relevance Benchmarking
# ---------------------------------------------------------------------------


def compute_ranking_metrics_at_k(
    y_true_binary: np.ndarray,
    scores: np.ndarray,
    k: int = 5,
) -> dict[str, float]:
    """Compute Precision@K, Recall@K, and binary NDCG@K for a single query."""
    if len(y_true_binary) == 0:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "ndcg_at_k": 0.0}

    order = np.argsort(-scores, kind="mergesort")
    top_k_rel = y_true_binary[order[:k]]

    denom_k = min(k, len(y_true_binary))
    precision = float(np.sum(top_k_rel) / denom_k) if denom_k > 0 else 0.0

    total_rel = int(np.sum(y_true_binary))
    recall = float(np.sum(top_k_rel) / total_rel) if total_rel > 0 else 0.0

    if total_rel == 0:
        ndcg = 0.0
    else:
        discounts = 1.0 / np.log2(np.arange(2, len(top_k_rel) + 2))
        dcg = float(np.sum(top_k_rel * discounts))
        ideal_len = min(k, total_rel)
        idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_len + 2))))
        ndcg = dcg / idcg if idcg > 0 else 0.0

    return {"precision_at_k": precision, "recall_at_k": recall, "ndcg_at_k": ndcg}


def load_esci_benchmark_sample(
    esci_path: Path = DEFAULT_ESCI_PATH,
    n_test_queries: int = 2000,
    n_train_fit_rows: int = 50_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a deterministic query-level held-out test sample and train corpus for TF-IDF."""
    if not esci_path.exists():
        raise FileNotFoundError(f"Processed ESCI Parquet not found: {esci_path}")

    p_sql = _sql_path(esci_path)
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit = '4GB'")
    try:
        test_df = con.execute(
            f"""
            WITH sampled_queries AS (
                SELECT DISTINCT query_id
                FROM read_parquet('{p_sql}')
                WHERE split = 'test' AND product_locale = 'us'
                ORDER BY query_id
                LIMIT {int(n_test_queries)}
            )
            SELECT
                e.example_id,
                e.query_id,
                e.query,
                e.product_id,
                e.product_text,
                e.esci_label,
                e.split
            FROM read_parquet('{p_sql}') e
            INNER JOIN sampled_queries q ON e.query_id = q.query_id
            WHERE e.split = 'test' AND e.product_locale = 'us'
            ORDER BY e.query_id, e.example_id
            """
        ).df()

        train_texts_df = con.execute(
            f"""
            SELECT query, product_text
            FROM read_parquet('{p_sql}')
            WHERE split = 'train' AND product_locale = 'us'
            ORDER BY example_id
            LIMIT {int(n_train_fit_rows)}
            """
        ).df()
    finally:
        con.close()

    test_df["query"] = test_df["query"].fillna("")
    test_df["product_text"] = test_df["product_text"].fillna("")
    return train_texts_df, test_df


def evaluate_esci_scores(
    test_df: pd.DataFrame,
    scores: np.ndarray,
    k: int = 5,
) -> dict[str, Any]:
    """Aggregate Precision@K, Recall@K, and NDCG@K across queries with explicit denominators."""
    df = test_df[["query_id", "esci_label"]].copy()
    df["score"] = scores
    df["is_substitute"] = (df["esci_label"] == "S").astype(int)

    all_p, all_r, all_ndcg = [], [], []
    sub_p, sub_r, sub_ndcg = [], [], []
    queries_without_sub = 0

    for _, grp in df.groupby("query_id", sort=False):
        y_bin = grp["is_substitute"].to_numpy()
        q_scores = grp["score"].to_numpy()
        m = compute_ranking_metrics_at_k(y_bin, q_scores, k=k)
        all_p.append(m["precision_at_k"])
        all_r.append(m["recall_at_k"])
        all_ndcg.append(m["ndcg_at_k"])
        if int(np.sum(y_bin)) > 0:
            sub_p.append(m["precision_at_k"])
            sub_r.append(m["recall_at_k"])
            sub_ndcg.append(m["ndcg_at_k"])
        else:
            queries_without_sub += 1

    return {
        "total_queries": len(all_p),
        "queries_with_substitutes": len(sub_p),
        "queries_without_substitutes": queries_without_sub,
        "metrics_over_queries_with_substitutes": {
            f"precision@{k}": float(np.mean(sub_p)) if sub_p else 0.0,
            f"recall@{k}": float(np.mean(sub_r)) if sub_r else 0.0,
            f"ndcg@{k}": float(np.mean(sub_ndcg)) if sub_ndcg else 0.0,
        },
        "metrics_over_all_queries": {
            f"precision@{k}": float(np.mean(all_p)) if all_p else 0.0,
            f"recall@{k}": float(np.mean(all_r)) if all_r else 0.0,
            f"ndcg@{k}": float(np.mean(all_ndcg)) if all_ndcg else 0.0,
        },
    }


def score_tfidf_esci(train_texts_df: pd.DataFrame, test_df: pd.DataFrame) -> np.ndarray:
    """Compute TF-IDF cosine similarity between query and product_text."""
    corpus = pd.concat(
        [
            train_texts_df["query"].fillna(""),
            train_texts_df["product_text"].fillna(""),
        ],
        ignore_index=True,
    )
    vectorizer = TfidfVectorizer(max_features=50_000, stop_words="english")
    vectorizer.fit(corpus)

    unique_queries = test_df["query"].unique().tolist()
    unique_products = test_df["product_text"].unique().tolist()

    q_mat = vectorizer.transform(unique_queries)
    p_mat = vectorizer.transform(unique_products)

    q_idx = {q: i for i, q in enumerate(unique_queries)}
    p_idx = {p: i for i, p in enumerate(unique_products)}

    scores = np.empty(len(test_df), dtype=np.float32)
    for row_i, (q_txt, p_txt) in enumerate(zip(test_df["query"], test_df["product_text"])):
        qv = q_mat[q_idx[q_txt]]
        pv = p_mat[p_idx[p_txt]]
        scores[row_i] = float(qv.multiply(pv).sum())
    return scores


def score_sentence_transformer_esci(
    test_df: pd.DataFrame,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode unique queries and product texts once in bounded batches and compute cosine similarity."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    unique_queries = test_df["query"].unique().tolist()
    unique_products = test_df["product_text"].unique().tolist()

    q_emb = model.encode(
        unique_queries,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    p_emb = model.encode(
        unique_products,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    q_idx = {q: i for i, q in enumerate(unique_queries)}
    p_idx = {p: i for i, p in enumerate(unique_products)}

    q_rows = np.array([q_idx[q] for q in test_df["query"]], dtype=np.int64)
    p_rows = np.array([p_idx[p] for p in test_df["product_text"]], dtype=np.int64)
    scores = np.sum(q_emb[q_rows] * p_emb[p_rows], axis=1)
    return scores.astype(np.float32)


def run_esci_benchmark(
    esci_path: Path = DEFAULT_ESCI_PATH,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    n_test_queries: int = 2000,
    batch_size: int = 64,
    k: int = 5,
) -> dict[str, Any]:
    """Run TF-IDF vs all-MiniLM-L6-v2 benchmark on held-out US ESCI test queries."""
    train_texts_df, test_df = load_esci_benchmark_sample(
        esci_path=esci_path,
        n_test_queries=n_test_queries,
    )

    label_counts = test_df["esci_label"].value_counts().to_dict()
    tfidf_scores = score_tfidf_esci(train_texts_df, test_df)
    tfidf_metrics = evaluate_esci_scores(test_df, tfidf_scores, k=k)

    st_scores = score_sentence_transformer_esci(test_df, batch_size=batch_size)
    st_metrics = evaluate_esci_scores(test_df, st_scores, k=k)

    results = {
        "benchmark_scope": {
            "locale": "us",
            "split": "test",
            "evaluated_rows": int(len(test_df)),
            "unique_queries": int(test_df["query_id"].nunique()),
            "unique_product_texts": int(test_df["product_text"].nunique()),
            "esci_label_distribution": {str(k_): int(v) for k_, v in label_counts.items()},
        },
        "tfidf_baseline": tfidf_metrics,
        "sentence_transformer_minilm": st_metrics,
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifact_dir / "esci_benchmark_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# Component 2: Operational Product Substitution
# ---------------------------------------------------------------------------

DEFAULT_SUBSTITUTION_WEIGHTS = {
    "semantic": 0.45,
    "price": 0.25,
    "quantity": 0.20,
    "brand": 0.10,
}


def _default_tfidf_similarity(requested_text: str, candidate_texts: list[str]) -> list[float]:
    if not candidate_texts:
        return []
    vec = TfidfVectorizer()
    mat = vec.fit_transform([requested_text] + candidate_texts)
    sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
    return [float(max(0.0, min(1.0, s))) for s in sims]


def _is_valid_positive_number(val: Any) -> bool:
    if val is None:
        return False
    try:
        f = float(val)
        return math.isfinite(f) and f > 0.0
    except (TypeError, ValueError):
        return False


def recommend_substitutes(
    requested_product: dict[str, Any],
    candidates: list[dict[str, Any]],
    inventory: dict[str, int],
    constraints: dict[str, Any] | None = None,
    similarity_fn: Callable[[str, list[str]], list[float]] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Filter compatible operational substitutes and rank them with deterministic explanations.

    Mandatory attributes (`product_type`, `price`, `quantity`) must be present and valid;
    unknown mandatory attributes or missing dietary tags when dietary constraints exist
    are rejected rather than assumed compatible.
    """
    cfg = constraints or {}
    requested_units = int(cfg.get("requested_units", 1))
    allow_multipack = bool(cfg.get("allow_multipack", True))
    max_budget = cfg.get("max_budget")
    required_dietary = set(cfg.get("required_dietary_tags") or [])
    weights = {**DEFAULT_SUBSTITUTION_WEIGHTS, **(cfg.get("weights") or {})}

    req_id = requested_product.get("product_id")
    req_type = requested_product.get("product_type")
    req_price = requested_product.get("price")
    req_qty = requested_product.get("quantity")
    req_brand = str(requested_product.get("brand") or "").strip().lower()
    req_text = str(requested_product.get("text") or requested_product.get("name") or "")

    if not req_type or not _is_valid_positive_number(req_price) or not _is_valid_positive_number(req_qty):
        raise ValueError("Requested product is missing mandatory attributes (product_type, price, quantity).")

    target_qty = float(req_qty) * requested_units
    target_total_price = float(req_price) * requested_units

    compatible: list[dict[str, Any]] = []
    for cand in candidates:
        cid = cand.get("product_id")
        if cid is None or cid == req_id:
            continue

        c_type = cand.get("product_type")
        c_price = cand.get("price")
        c_qty = cand.get("quantity")
        # Reject unknown mandatory attributes
        if not c_type or not _is_valid_positive_number(c_price) or not _is_valid_positive_number(c_qty):
            continue
        if c_type != req_type:
            continue

        # Dietary compatibility: reject if required tags exist and candidate tags are missing/incomplete
        if required_dietary:
            raw_tags = cand.get("dietary_tags")
            if raw_tags is None:
                continue
            cand_tags = set(raw_tags)
            if not required_dietary.issubset(cand_tags):
                continue

        # Quantity & multi-pack equivalence
        c_qty_f = float(c_qty)
        if c_qty_f >= target_qty:
            units_needed = 1
        else:
            if not allow_multipack:
                continue
            units_needed = int(math.ceil(target_qty / c_qty_f))

        avail = int(inventory.get(cid, 0))
        if avail < units_needed or avail <= 0:
            continue

        total_price = float(c_price) * units_needed
        if max_budget is not None and total_price > float(max_budget):
            continue

        compatible.append(
            {
                "candidate": cand,
                "units_needed": units_needed,
                "total_price": total_price,
                "supplied_qty": units_needed * c_qty_f,
            }
        )

    if not compatible:
        return []

    cand_texts = [
        str(item["candidate"].get("text") or item["candidate"].get("name") or "")
        for item in compatible
    ]
    sim_fn = similarity_fn or _default_tfidf_similarity
    sem_scores = sim_fn(req_text, cand_texts)

    ranked: list[dict[str, Any]] = []
    for item, sem in zip(compatible, sem_scores):
        cand = item["candidate"]
        units_needed = item["units_needed"]
        total_price = item["total_price"]
        supplied_qty = item["supplied_qty"]

        sem_score = float(max(0.0, min(1.0, sem)))
        price_score = float(min(target_total_price / total_price, 1.0)) if total_price > 0 else 0.0
        qty_score = float(min(target_qty / supplied_qty, 1.0)) if supplied_qty > 0 else 0.0
        c_brand = str(cand.get("brand") or "").strip().lower()
        brand_score = 1.0 if (req_brand and c_brand and req_brand == c_brand) else 0.0

        total_score = (
            weights["semantic"] * sem_score
            + weights["price"] * price_score
            + weights["quantity"] * qty_score
            + weights["brand"] * brand_score
        )

        explanation_parts = [
            f"type={cand.get('product_type')}",
            f"units={units_needed}",
            f"total_price={total_price:.2f}",
            f"semantic={sem_score:.2f}",
        ]
        if units_needed > 1:
            explanation_parts.append(f"multi-pack({units_needed}x{cand.get('quantity')})")
        if brand_score == 1.0:
            explanation_parts.append("same_brand")

        ranked.append(
            {
                "product_id": cand["product_id"],
                "name": cand.get("name", cand.get("text", "")),
                "units_needed": units_needed,
                "total_price": round(total_price, 4),
                "total_score": round(float(total_score), 6),
                "score_components": {
                    "semantic": round(sem_score, 4),
                    "price": round(price_score, 4),
                    "quantity": round(qty_score, 4),
                    "brand": round(brand_score, 4),
                },
                "explanation": "; ".join(explanation_parts),
            }
        )

    ranked.sort(key=lambda r: (-r["total_score"], r["total_price"], str(r["product_id"])))
    return ranked[:top_k]


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StockRescue AI — Stage 04 Substitute Recommendation")
    sub = parser.add_subparsers(dest="command", required=True)

    bm = sub.add_parser("benchmark", help="Run ESCI TF-IDF vs all-MiniLM-L6-v2 benchmark.")
    bm.add_argument("--esci-path", type=Path, default=DEFAULT_ESCI_PATH)
    bm.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    bm.add_argument("--n-test-queries", type=int, default=2000)
    bm.add_argument("--batch-size", type=int, default=64)
    bm.add_argument("--k", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        res = run_esci_benchmark(
            esci_path=args.esci_path,
            artifact_dir=args.artifact_dir,
            n_test_queries=args.n_test_queries,
            batch_size=args.batch_size,
            k=args.k,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
