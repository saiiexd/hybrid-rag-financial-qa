"""The retrieval pipeline used by the API.

Supported setups: BM25 only, dense only, or BM25 + dense fused with RRF, each
optionally followed by a cross-encoder rerank. Which one runs is read from
results/retrieval_dev.json ("selected"), the setup with the best nDCG@10 on
the FiQA dev split. The test split was only used once, for the final numbers.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from hybrid_rag.bm25 import BM25, top_k
from hybrid_rag.data import load_corpus
from hybrid_rag.dense import DenseIndex
from hybrid_rag.hybrid import rrf
from hybrid_rag.rerank import Reranker

INDEX = Path("data/index/nomic.npy")
DEV_RESULTS = Path("results/retrieval_dev.json")


@dataclass
class RetrievalConfig:
    first: str = "dense"  # "bm25", "dense" or "hybrid"
    first_stage_k: int = 100  # candidates taken from each first-stage retriever
    rrf_k: int = 60
    bm25_weight: float = 1.0  # RRF weight of the BM25 list (dense is 1.0)
    reranker: str | None = None  # cross-encoder model name, or None
    depth: int = 20  # how many candidates the cross-encoder rescores

    @classmethod
    def from_dev_results(cls, path: Path = DEV_RESULTS) -> "RetrievalConfig":
        selected = json.loads(path.read_text())["selected"]
        return cls(**selected)


class Retriever:
    def __init__(self, config: RetrievalConfig | None = None):
        self.config = config or (RetrievalConfig.from_dev_results() if DEV_RESULTS.exists() else RetrievalConfig())
        self.doc_ids, self.texts = load_corpus()
        self.id_to_text = dict(zip(self.doc_ids, self.texts))
        c = self.config
        self.bm25 = BM25().fit(self.texts) if c.first in ("bm25", "hybrid") else None
        self.dense = DenseIndex.load(INDEX, self.doc_ids) if c.first in ("dense", "hybrid") else None
        self.reranker = Reranker(c.reranker) if c.reranker else None

    def _bm25(self, query: str, k: int) -> list[str]:
        return [self.doc_ids[i] for i in top_k(self.bm25.scores(query), k)]

    def _dense(self, query: str, k: int) -> list[str]:
        return [self.doc_ids[i] for i in top_k(self.dense.scores(query), k)]

    def search(self, query: str, k: int = 10) -> list[str]:
        return self.trace(query, k)["ranked"]

    def trace(self, query: str, k: int = 10) -> dict:
        """Like search, but also returns each first-stage list and the time each stage took.

        The web page uses this to show where every result came from.
        """
        c = self.config
        lists: dict[str, list[str]] = {}
        ms: dict[str, float] = {}
        if self.bm25 is not None:
            t = time.perf_counter()
            lists["bm25"] = self._bm25(query, c.first_stage_k)
            ms["bm25"] = (time.perf_counter() - t) * 1000
        if self.dense is not None:
            t = time.perf_counter()
            lists["dense"] = self._dense(query, c.first_stage_k)
            ms["dense"] = (time.perf_counter() - t) * 1000
        if c.first == "hybrid":
            t = time.perf_counter()
            ranked = rrf([lists["bm25"], lists["dense"]], k=c.rrf_k, weights=[c.bm25_weight, 1.0])
            ms["fusion"] = (time.perf_counter() - t) * 1000
        else:
            ranked = lists[c.first]
        if self.reranker is not None:
            t = time.perf_counter()
            head = ranked[: c.depth]
            ranked = self.reranker.rerank(query, head, [self.id_to_text[d] for d in head]) + ranked[c.depth :]
            ms["rerank"] = (time.perf_counter() - t) * 1000
        return {"ranked": ranked[:k], "lists": lists, "ms": {s: round(v, 2) for s, v in ms.items()}}
