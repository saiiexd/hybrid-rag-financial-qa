"""Evaluate every retrieval setup on a FiQA split.

dev  : runs the tuning grid and writes the best setup (highest nDCG@10 over ALL
       setups, including the simple ones) to results/retrieval_dev.json.
test : runs the ablation once with the settings chosen on dev, adds a paired
       bootstrap confidence interval for each setup's difference from the chosen
       one, and writes results/retrieval_test.json plus per-query runs.

Cross-encoder scores are cached in results/cache/, so a re-run does not
rescore the same (question, post) pairs.

Usage:
  uv run python scripts/eval_retrieval.py --split dev
  uv run python scripts/eval_retrieval.py --split test
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from hybrid_rag.bm25 import BM25, top_k
from hybrid_rag.data import load_corpus, load_qrels, load_queries
from hybrid_rag.dense import QUERY_PREFIX, DenseIndex, embed
from hybrid_rag.hybrid import rrf
from hybrid_rag.metrics import evaluate_run, ndcg_at_k
from hybrid_rag.rerank import DEFAULT_MODEL, Reranker
from hybrid_rag.retriever import INDEX

RESULTS = Path("results")
CACHE = RESULTS / "cache"
FIRST_STAGE_K = 100
RRF_GRID = [10, 30, 60, 100]
BM25_WEIGHT_GRID = [1.0, 0.5, 0.25]  # dense weight is always 1.0
DEPTH_GRID = [10, 20, 50, 100]
RERANKERS = [DEFAULT_MODEL, "BAAI/bge-reranker-base"]


class CachedReranker:
    """Scores each (query, doc) pair once and keeps the scores on disk."""

    def __init__(self, model_name: str, id_to_text: dict[str, str], split: str):
        self.model_name = model_name
        self.id_to_text = id_to_text
        self.path = CACHE / f"rerank_{model_name.replace('/', '__')}_{split}.json"
        self.cache: dict[str, float] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.reranker: Reranker | None = None
        self.seconds = 0.0
        self.pairs = 0

    def rerank(self, qid: str, query: str, doc_ids: list[str]) -> list[str]:
        missing = [d for d in doc_ids if f"{qid}|{d}" not in self.cache]
        if missing:
            if self.reranker is None:
                self.reranker = Reranker(self.model_name)
            t = time.perf_counter()
            scores = self.reranker.model.predict(
                [(query, self.id_to_text[d]) for d in missing], batch_size=64, show_progress_bar=False
            )
            self.seconds += time.perf_counter() - t
            self.pairs += len(missing)
            for d, s in zip(missing, scores):
                self.cache[f"{qid}|{d}"] = float(s)
        return sorted(doc_ids, key=lambda d: -self.cache[f"{qid}|{d}"])

    def save(self) -> None:
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.cache))

    def close(self) -> None:
        self.save()
        self.reranker = None
        torch.cuda.empty_cache()

    def ms_per_pair(self) -> float | None:
        return round(self.seconds / self.pairs * 1000, 3) if self.pairs else None


def first_stage(split: str):
    doc_ids, texts = load_corpus()
    queries = load_queries()
    qrels = load_qrels(split)
    qids = sorted(qrels, key=int)

    bm25 = BM25().fit(texts)
    t = time.perf_counter()
    bm25_run = {q: [doc_ids[i] for i in top_k(bm25.scores(queries[q]), FIRST_STAGE_K)] for q in qids}
    bm25_ms = (time.perf_counter() - t) / len(qids) * 1000

    dense = DenseIndex.load(INDEX, doc_ids)
    t = time.perf_counter()
    qvecs = np.concatenate([embed([queries[q] for q in qids[i : i + 64]], QUERY_PREFIX) for i in range(0, len(qids), 64)])
    dense_run = {q: [doc_ids[i] for i in top_k(dense.vectors @ v, FIRST_STAGE_K)] for q, v in zip(qids, qvecs)}
    dense_ms = (time.perf_counter() - t) / len(qids) * 1000

    timing = {"bm25_ms": round(bm25_ms, 2), "dense_ms (batched query embedding + search)": round(dense_ms, 2)}
    return doc_ids, texts, queries, qrels, qids, bm25_run, dense_run, timing


def fuse(bm25_run, dense_run, qids, k, bm25_weight):
    return {q: rrf([bm25_run[q], dense_run[q]], k=k, weights=[bm25_weight, 1.0]) for q in qids}


def with_rerank(cr: CachedReranker, run, queries, qids, depth):
    return {q: cr.rerank(q, queries[q], run[q][:depth]) + run[q][depth:] for q in qids}


def rounded(m):
    return {k: round(v, 4) for k, v in m.items()}


def build_run(cfg, bm25_run, dense_run, qids, queries, rerankers):
    """cfg: {"first": "bm25"|"dense"|"hybrid", "rrf_k", "bm25_weight", "reranker", "depth"}."""
    if cfg["first"] == "bm25":
        run = bm25_run
    elif cfg["first"] == "dense":
        run = dense_run
    else:
        run = fuse(bm25_run, dense_run, qids, cfg["rrf_k"], cfg["bm25_weight"])
    if cfg.get("reranker"):
        run = with_rerank(rerankers[cfg["reranker"]], run, queries, qids, cfg["depth"])
    return run


def name_of(cfg):
    s = cfg["first"]
    if s == "hybrid":
        s += f" rrf_k={cfg['rrf_k']} bm25_w={cfg['bm25_weight']}"
    if cfg.get("reranker"):
        s += f" + rerank {cfg['reranker'].split('/')[-1]} depth={cfg['depth']}"
    return s


def run_dev():
    doc_ids, texts, queries, qrels, qids, bm25_run, dense_run, timing = first_stage("dev")
    id_to_text = dict(zip(doc_ids, texts))
    rerankers = {n: CachedReranker(n, id_to_text, "dev") for n in RERANKERS}

    configs = [{"first": "bm25"}, {"first": "dense"}]
    configs += [{"first": "hybrid", "rrf_k": k, "bm25_weight": w} for k in RRF_GRID for w in BM25_WEIGHT_GRID]
    rows, cfg_by_name = {}, {}
    for cfg in configs:
        rows[name_of(cfg)] = rounded(evaluate_run(build_run(cfg, bm25_run, dense_run, qids, queries, rerankers), qrels))
        cfg_by_name[name_of(cfg)] = cfg
    best_hybrid = max((c for c in configs if c["first"] == "hybrid"), key=lambda c: rows[name_of(c)]["ndcg@10"])

    # Rerank the two strongest first stages: dense, and the best hybrid.
    for base in [{"first": "dense"}, best_hybrid]:
        for n in RERANKERS:
            for depth in DEPTH_GRID:
                cfg = {**base, "reranker": n, "depth": depth}
                rows[name_of(cfg)] = rounded(evaluate_run(build_run(cfg, bm25_run, dense_run, qids, queries, rerankers), qrels))
                cfg_by_name[name_of(cfg)] = cfg
                rerankers[n].save()  # keep scores if the run is interrupted
                print(f"{rows[name_of(cfg)]['ndcg@10']:.4f}  {name_of(cfg)}", flush=True)
    cost = {n: cr.ms_per_pair() for n, cr in rerankers.items()}
    for cr in rerankers.values():
        cr.close()

    best_name = max(rows, key=lambda n: rows[n]["ndcg@10"])
    best_rerank = max((n for n in rows if "rerank" in n), key=lambda n: rows[n]["ndcg@10"])
    out = {
        "split": "dev", "queries": len(qids), "first_stage_k": FIRST_STAGE_K,
        "selection_metric": "ndcg@10",
        "selected": cfg_by_name[best_name], "selected_name": best_name,
        "best_hybrid": best_hybrid, "best_rerank": cfg_by_name[best_rerank],
        "rows": dict(sorted(rows.items(), key=lambda kv: -kv[1]["ndcg@10"])),
        "timing_ms_per_query": timing,
        "rerank_ms_per_pair (this run, 0 if all cached)": cost,
    }
    (RESULTS / "retrieval_dev.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ["selected_name", "best_hybrid", "best_rerank"]}, indent=2))
    for n, m in list(out["rows"].items())[:8]:
        print(f"{m['ndcg@10']:.4f}  {n}")


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0):
    """95% CI of mean(a - b) by resampling queries with replacement."""
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return round(float(diff.mean()), 4), [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def run_test():
    dev = json.loads((RESULTS / "retrieval_dev.json").read_text())
    doc_ids, texts, queries, qrels, qids, bm25_run, dense_run, timing = first_stage("test")
    id_to_text = dict(zip(doc_ids, texts))
    names = [m for m in {dev["best_rerank"].get("reranker")} if m]
    rerankers = {n: CachedReranker(n, id_to_text, "test") for n in names}

    setups = {
        "bm25": {"first": "bm25"},
        "dense": {"first": "dense"},
        "hybrid (best on dev)": dev["best_hybrid"],
        "best rerank setup on dev": dev["best_rerank"],
    }
    selected_label = next((k for k, c in setups.items() if c == dev["selected"]), None)
    if selected_label is None:
        setups["selected on dev"] = dev["selected"]
        selected_label = "selected on dev"

    runs, rows, per_query, ms = {}, {}, {}, {}
    for label, cfg in setups.items():
        t = time.perf_counter()
        runs[label] = build_run(cfg, bm25_run, dense_run, qids, queries, rerankers)
        ms[label] = round((time.perf_counter() - t) / len(qids) * 1000, 2)
        rows[label] = {"config": name_of(cfg), **rounded(evaluate_run(runs[label], qrels))}
        per_query[label] = np.array([ndcg_at_k(runs[label][q], qrels[q], 10) for q in qids])
    for cr in rerankers.values():
        cr.close()

    sel = per_query[selected_label]
    for label in setups:
        if label != selected_label:
            d, ci = paired_bootstrap(per_query[label], sel)
            rows[label]["ndcg@10 diff vs selected (95% CI)"] = {"diff": d, "ci": ci}

    out = {"split": "test", "queries": len(qids), "selected": selected_label, "rows": rows,
           "timing_ms_per_query": timing, "stage_ms_per_query (after first stage)": ms}
    (RESULTS / "retrieval_test.json").write_text(json.dumps(out, indent=2))
    (RESULTS / "runs").mkdir(exist_ok=True)
    (RESULTS / "runs" / "test_runs.json").write_text(
        json.dumps({"selected": selected_label, "runs": {n: {q: r[:20] for q, r in run.items()} for n, run in runs.items()}})
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "test"], required=True)
    args = p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    run_dev() if args.split == "dev" else run_test()
