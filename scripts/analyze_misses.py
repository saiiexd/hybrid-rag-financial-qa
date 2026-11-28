"""Automatic error analysis of the selected retrieval setup on the test split.

A "miss" is a test question where no labelled-relevant post is in the top 10.
Every miss is compared with the questions the system gets right ("hits"), on
quantities that can be measured without human judgement:

  depth      : best rank of a relevant post in the fused list (top 100 of each
               search). "ranked too low" = found at 11-100+, "never found" = in
               neither search's top 100.
  overlap    : share of the question's BM25 terms (stemmed, no stopwords) that
               appear in the relevant post, best over its relevant posts.
               Low overlap means the post uses different words.
  q_terms    : number of BM25 terms in the question.
  cut        : a relevant post is longer than the embedding cut (dense.MAX_CHARS).

These are correlations, not proven causes. Missing labels (a retrieved post
that answers the question but was never labelled) cannot be measured this way.

Usage: uv run python scripts/analyze_misses.py   (needs Ollama for query embeddings)
Writes results/miss_analysis.json.
"""

import json
from pathlib import Path

import numpy as np

from hybrid_rag.bm25 import BM25, tokenize, top_k
from hybrid_rag.data import load_corpus, load_qrels, load_queries
from hybrid_rag.dense import MAX_CHARS, QUERY_PREFIX, DenseIndex, embed
from hybrid_rag.hybrid import rrf
from hybrid_rag.retriever import INDEX, RetrievalConfig

OUT = Path("results/miss_analysis.json")


def summary(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"median": round(float(np.median(a)), 3), "mean": round(float(a.mean()), 3), "n": len(a)}


def share(flags: list[bool]) -> dict:
    return {"rate": round(sum(flags) / len(flags), 3), "n": len(flags)}


def main() -> None:
    cfg = RetrievalConfig.from_dev_results()
    doc_ids, texts = load_corpus()
    text = dict(zip(doc_ids, texts))
    queries = load_queries()
    qrels = load_qrels("test")
    qids = sorted(qrels, key=int)

    bm25 = BM25().fit(texts)
    dense = DenseIndex.load(INDEX, doc_ids)
    qvecs = np.concatenate([embed([queries[q] for q in qids[i : i + 64]], QUERY_PREFIX) for i in range(0, len(qids), 64)])

    rows = []
    for q, v in zip(qids, qvecs):
        b = [doc_ids[i] for i in top_k(bm25.scores(queries[q]), cfg.first_stage_k)]
        d = [doc_ids[i] for i in top_k(dense.vectors @ v, cfg.first_stage_k)]
        fused = rrf([b, d], k=cfg.rrf_k, weights=[cfg.bm25_weight, 1.0])
        rel = qrels[q]
        ranks = [fused.index(r) + 1 for r in rel if r in fused]
        q_terms = set(tokenize(queries[q]))
        overlap = max((len(q_terms & set(tokenize(text[r]))) / len(q_terms) if q_terms else 0.0) for r in rel)
        rows.append({
            "qid": q,
            "hit": bool(ranks) and min(ranks) <= 10,
            "best_rank": min(ranks) if ranks else None,
            "overlap": overlap,
            "q_terms": len(q_terms),
            "cut": any(len(text[r]) > MAX_CHARS for r in rel),
            "n_relevant": len(rel),
        })

    misses = [r for r in rows if not r["hit"]]
    hits = [r for r in rows if r["hit"]]
    low = 0.25  # "low overlap": at most a quarter of the question's terms appear in the relevant post
    out = {
        "split": "test",
        "setup": {"first": cfg.first, "rrf_k": cfg.rrf_k, "bm25_weight": cfg.bm25_weight, "reranker": cfg.reranker},
        "questions": len(rows),
        "misses": len(misses),
        "depth (misses)": {
            "ranked too low (relevant post at rank 11+ in the fused list)": share([r["best_rank"] is not None for r in misses]),
            "never found (in neither search's top 100)": share([r["best_rank"] is None for r in misses]),
        },
        "overlap with relevant post": {"misses": summary([r["overlap"] for r in misses]), "hits": summary([r["overlap"] for r in hits])},
        f"low overlap (<= {low})": {"misses": share([r["overlap"] <= low for r in misses]), "hits": share([r["overlap"] <= low for r in hits])},
        "question terms": {"misses": summary([r["q_terms"] for r in misses]), "hits": summary([r["q_terms"] for r in hits])},
        "short question (<= 3 terms)": {"misses": share([r["q_terms"] <= 3 for r in misses]), "hits": share([r["q_terms"] <= 3 for r in hits])},
        "relevant post cut before embedding": {"misses": share([r["cut"] for r in misses]), "hits": share([r["cut"] for r in hits])},
        "relevant posts per question": {"misses": summary([r["n_relevant"] for r in misses]), "hits": summary([r["n_relevant"] for r in hits])},
        "rows": rows,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
