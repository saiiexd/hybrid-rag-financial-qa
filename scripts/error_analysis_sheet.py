"""Build the worksheet for the error analysis of retrieval misses.

Picks 20 test questions (fixed seed) where the selected setup has no labelled-
relevant post in its top 10, and writes results/error_analysis.csv with what
you need to judge each miss: the question, the top 3 retrieved posts, the
labelled-relevant post(s), and where each search ranked them (top 20 only).
The "cause" and "notes" columns are left empty for you to fill in.

Usage: uv run python scripts/error_analysis_sheet.py
"""

import csv
import json
import random
from pathlib import Path

from hybrid_rag.data import load_corpus, load_qrels, load_queries

RESULTS = Path("results")
OUT = RESULTS / "error_analysis.csv"
N = 20
SNIPPET = 600


def rank_in(run: list[str], doc: str) -> str:
    return str(run.index(doc) + 1) if doc in run else ">20"


def main() -> None:
    if OUT.exists():  # never overwrite your labels
        raise SystemExit(f"{OUT} exists; delete it first if you really want a new sheet")
    doc_ids, texts = load_corpus()
    text = dict(zip(doc_ids, texts))
    queries = load_queries()
    qrels = load_qrels("test")
    saved = json.loads((RESULTS / "runs" / "test_runs.json").read_text())
    runs = saved["runs"]
    selected = runs[saved["selected"]]

    misses = sorted((q for q in qrels if not set(selected[q][:10]) & set(qrels[q])), key=int)
    sample = sorted(random.Random(0).sample(misses, N), key=int)

    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "retrieved_top3", "relevant_posts", "relevant_ranks (top 20 of each setup)",
                    "cause (vocabulary / too short / label missing / long post cut / other)", "notes"])
        for q in sample:
            top3 = "\n\n".join(f"[{i}] {text[d][:SNIPPET]}" for i, d in enumerate(selected[q][:3], start=1))
            rel = "\n\n".join(f"[{d}] {text[d][:SNIPPET]}" for d in qrels[q])
            ranks = "; ".join(
                f"{d}: " + ", ".join(f"{name.split(' ')[0]} {rank_in(run[q], d)}" for name, run in runs.items())
                for d in qrels[q]
            )
            w.writerow([q, queries[q], top3, rel, ranks, "", ""])
    print(f"{len(misses)} of {len(qrels)} test questions have no relevant post in the top 10; wrote {N} to {OUT}")


if __name__ == "__main__":
    main()
