"""Retrieval metrics with binary relevance, matching the BEIR definitions.

A "run" maps each query id to its ranked list of doc ids (best first).
"""

import math


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant docs that appear in the top k."""
    if not relevant:
        return 0.0
    hits = sum(1 for d in ranked[:k] if d in relevant)
    return hits / len(relevant)


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Normalised discounted cumulative gain at k.

    DCG adds 1 / log2(rank + 1) for every relevant doc at 1-based rank <= k.
    It is divided by the best possible DCG, where all relevant docs are ranked first.
    """
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal


def mrr_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """1 / rank of the first relevant doc in the top k, or 0 if none."""
    for i, d in enumerate(ranked[:k]):
        if d in relevant:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_run(
    run: dict[str, list[str]], qrels: dict[str, set[str]], ks: tuple[int, ...] = (5, 10, 100)
) -> dict[str, float]:
    """Average every metric over the labelled queries.

    A labelled query that is missing from the run counts as 0, so a retriever
    cannot look better by skipping hard queries.
    """
    out: dict[str, float] = {}
    n = len(qrels)
    for k in ks:
        out[f"recall@{k}"] = sum(recall_at_k(run.get(q, []), r, k) for q, r in qrels.items()) / n
    out["ndcg@10"] = sum(ndcg_at_k(run.get(q, []), r, 10) for q, r in qrels.items()) / n
    out["mrr@10"] = sum(mrr_at_k(run.get(q, []), r, 10) for q, r in qrels.items()) / n
    return out
