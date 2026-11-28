"""Evaluate answer generation on a fixed sample of FiQA test questions.

FiQA has relevance labels for documents but no reference answers, so answer
"correctness" is NOT measured. What is measured:

Label-based (objective):
  - context_hit     : at least one labelled-relevant doc is in the top-5 context
  - cited           : the answer cites at least one passage
  - relevant_cited  : at least one cited passage is labelled relevant
  - invalid_cite    : the answer cites a label that was not given (e.g. [D9])
  - abstained       : the answer is the exact "I don't know" sentence
Judge-based (subjective, see README limitations):
  - faithfulness    : an LLM judge says whether every claim is supported by the
                      passages (SUPPORTED / PARTIAL / UNSUPPORTED)

Also writes results/generation_manual_check.csv: 20 answers for a human to label
blind (the judge verdict is not in the file), so the judge can be checked
against a person afterwards.

Usage: uv run python scripts/eval_generation.py [--n 100] [--no-judge]
"""

import argparse
import csv
import json
import random

from pathlib import Path

import httpx
import numpy as np

from hybrid_rag.data import load_corpus, load_qrels, load_queries
from hybrid_rag.generate import GEN_MODEL, PASSAGE_CHARS, answer, chat

RESULTS = Path("results")
CONTEXT_K = 5
JUDGE_MODEL = GEN_MODEL

JUDGE_PROMPT = """You check whether an answer is supported by source passages.
Passages:
{passages}

Answer:
{answer}

Is every factual claim or piece of advice in the answer supported by the passages?
Reply with exactly one word: SUPPORTED (all claims supported), PARTIAL (some claims unsupported), or UNSUPPORTED (main claims unsupported)."""


def judge(answer_text: str, passages: list[tuple[str, str]], client: httpx.Client) -> str:
    blocks = "\n\n".join(f"[D{i}]\n{t[:PASSAGE_CHARS]}" for i, (_, t) in enumerate(passages, start=1))
    reply = chat([{"role": "user", "content": JUDGE_PROMPT.format(passages=blocks, answer=answer_text)}],
                 model=JUDGE_MODEL, client=client, num_predict=8)
    return parse_verdict(reply)


def parse_verdict(reply: str) -> str:
    # "UNSUPPORTED" contains "SUPPORTED", so check it first.
    up = reply.upper()
    for word in ("UNSUPPORTED", "PARTIAL", "SUPPORTED"):
        if word in up:
            return word
    return "UNPARSEABLE"


def rate(rows, key, where=None):
    pool = [r for r in rows if where is None or where(r)]
    return {"rate": round(sum(bool(r[key]) for r in pool) / len(pool), 3) if pool else None, "n": len(pool)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--no-judge", action="store_true")
    args = p.parse_args()

    doc_ids, texts = load_corpus()
    id_to_text = dict(zip(doc_ids, texts))
    queries = load_queries()
    qrels = load_qrels("test")
    saved = json.loads((RESULTS / "runs" / "test_runs.json").read_text())
    runs = saved["runs"][saved["selected"]]  # the retrieval setup chosen on dev
    sample = random.Random(0).sample(sorted(qrels, key=int), args.n)

    client = httpx.Client(timeout=600)
    rows = []
    for i, qid in enumerate(sample, start=1):
        ctx_ids = runs[qid][:CONTEXT_K]
        passages = [(d, id_to_text[d]) for d in ctx_ids]
        a = answer(queries[qid], passages, client=client)
        rel = qrels[qid]
        row = {
            "qid": qid,
            "question": queries[qid],
            "answer": a.text,
            "context_ids": ctx_ids,
            "cited_ids": a.cited_doc_ids,
            "context_hit": any(d in rel for d in ctx_ids),
            "cited": bool(a.cited_doc_ids),
            "relevant_cited": any(d in rel for d in a.cited_doc_ids),
            "invalid_cite": bool(a.invalid_labels),
            "abstained": a.abstained,
            "seconds": round(a.seconds, 2),
        }
        if not args.no_judge and not a.abstained:
            row["faithfulness"] = judge(a.text, passages, client)
        rows.append(row)
        print(f"{i}/{len(sample)} q{qid} hit={row['context_hit']} cited={row['cited']} "
              f"rel_cited={row['relevant_cited']} abst={row['abstained']} {row.get('faithfulness', '')} {a.seconds:.1f}s", flush=True)

    answered = lambda r: not r["abstained"]  # noqa: E731
    secs = np.array([r["seconds"] for r in rows])
    summary = {
        "questions": len(rows),
        "sample_seed": 0,
        "context_k": CONTEXT_K,
        "generator": GEN_MODEL,
        "retrieval": saved["selected"],
        "context_hit": rate(rows, "context_hit"),
        "abstained": rate(rows, "abstained"),
        "cited (answered)": rate(rows, "cited", answered),
        "invalid_cite (answered)": rate(rows, "invalid_cite", answered),
        "relevant_cited (answered)": rate(rows, "relevant_cited", answered),
        "relevant_cited (answered, relevant doc in context)": rate(rows, "relevant_cited", lambda r: answered(r) and r["context_hit"]),
        "abstained (no relevant doc in context)": rate(rows, "abstained", lambda r: not r["context_hit"]),
        "abstained (relevant doc in context)": rate(rows, "abstained", lambda r: r["context_hit"]),
        "latency_s": {"p50": round(float(np.percentile(secs, 50)), 2), "p95": round(float(np.percentile(secs, 95)), 2)},
    }
    if not args.no_judge:
        judged = [r for r in rows if "faithfulness" in r]
        counts = {k: sum(r["faithfulness"] == k for r in judged) for k in ["SUPPORTED", "PARTIAL", "UNSUPPORTED", "UNPARSEABLE"]}
        summary["faithfulness (judge, answered)"] = {"judge": JUDGE_MODEL, "n": len(judged), **counts}

    (RESULTS / "generation_test.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    manual = RESULTS / "generation_manual_check.csv"
    if manual.exists():  # never overwrite human labels
        print(f"{manual} exists, not overwritten")
        print(json.dumps(summary, indent=2))
        return
    with open(manual, "w", newline="") as f:
        w = csv.writer(f)
        # No judge column: label blind, then compare with "faithfulness" in generation_test.json.
        w.writerow(["qid", "question", "answer", "passages", "your_label (SUPPORTED/PARTIAL/UNSUPPORTED)"])
        for r in [r for r in rows if not r["abstained"]][:20]:
            ps = "\n\n".join(f"[D{i}] {id_to_text[d][:PASSAGE_CHARS]}" for i, d in enumerate(r["context_ids"], start=1))
            w.writerow([r["qid"], r["question"], r["answer"], ps, ""])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
