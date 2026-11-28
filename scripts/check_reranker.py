"""Known-answer check for the reranker wiring (dev split only).

BEIR reranks the BM25 top 100 with a MiniLM cross-encoder and reports a large
nDCG@10 gain on FiQA (0.236 -> 0.347 on test). If our reranker is wired
correctly, the same protocol should give a similar lift on dev. This is what
lets us say "reranking does not help on top of dense" instead of "our reranker
is broken".

Usage: uv run python scripts/check_reranker.py
Writes results/reranker_check_dev.json.
"""

import json
import time
from pathlib import Path

from hybrid_rag.bm25 import BM25, top_k
from hybrid_rag.data import load_corpus, load_qrels, load_queries
from hybrid_rag.metrics import evaluate_run
from hybrid_rag.rerank import DEFAULT_MODEL, Reranker


def main() -> None:
    doc_ids, texts = load_corpus()
    id_to_text = dict(zip(doc_ids, texts))
    queries = load_queries()
    qrels = load_qrels("dev")
    qids = sorted(qrels, key=int)

    bm25 = BM25().fit(texts)
    bm25_run = {q: [doc_ids[i] for i in top_k(bm25.scores(queries[q]), 100)] for q in qids}

    reranker = Reranker(DEFAULT_MODEL)
    t = time.perf_counter()
    reranked = {q: reranker.rerank(queries[q], bm25_run[q], [id_to_text[d] for d in bm25_run[q]]) for q in qids}
    seconds = time.perf_counter() - t

    out = {
        "split": "dev",
        "queries": len(qids),
        "protocol": "rerank BM25 top 100 with " + DEFAULT_MODEL,
        "bm25": {k: round(v, 4) for k, v in evaluate_run(bm25_run, qrels).items()},
        "bm25 + rerank": {k: round(v, 4) for k, v in evaluate_run(reranked, qrels).items()},
        "pairs_per_second": round(len(qids) * 100 / seconds, 1),
    }
    Path("results/reranker_check_dev.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
