"""Combine several ranked lists with reciprocal rank fusion (RRF).

RRF gives each document sum(1 / (k + rank)) over the lists it appears in
(rank is 1-based). It uses only ranks, not raw scores, so BM25 scores and
cosine similarities, which live on different scales, can be mixed safely.
Reference: Cormack, Clarke & Buettcher, SIGIR 2009 (k = 60 in the paper).
"""


def rrf(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> list[str]:
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
    # Sort by score, then by doc id so ties are broken the same way every run.
    return [d for d, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]
