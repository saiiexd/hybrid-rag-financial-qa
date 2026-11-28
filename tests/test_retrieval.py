"""Hand-computed checks for the metrics, BM25 and RRF."""

import math

import numpy as np
import pytest

from hybrid_rag.bm25 import BM25, tokenize, top_k
from hybrid_rag.hybrid import rrf
from hybrid_rag.metrics import evaluate_run, mrr_at_k, ndcg_at_k, recall_at_k


def test_recall():
    assert recall_at_k(["a", "x", "c"], {"a", "c"}, 2) == 0.5
    assert recall_at_k(["a", "x", "c"], {"a", "c"}, 3) == 1.0
    assert recall_at_k(["x"], set(), 1) == 0.0


def test_ndcg_by_hand():
    # Relevant docs at ranks 1 and 3: DCG = 1/log2(2) + 1/log2(4) = 1.5
    # Ideal: ranks 1 and 2: 1 + 1/log2(3)
    expected = 1.5 / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "b", "c"], {"a", "c"}, 10) == pytest.approx(expected)
    assert ndcg_at_k(["a", "c"], {"a", "c"}, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], {"a"}, 10) == 0.0


def test_ndcg_ideal_is_capped_at_k():
    # 3 relevant docs but k = 1: a hit at rank 1 is already perfect.
    assert ndcg_at_k(["a"], {"a", "b", "c"}, 1) == pytest.approx(1.0)


def test_mrr():
    assert mrr_at_k(["x", "a"], {"a"}, 10) == 0.5
    assert mrr_at_k(["x", "a"], {"a"}, 1) == 0.0


def test_missing_query_counts_as_zero():
    qrels = {"q1": {"a"}, "q2": {"b"}}
    run = {"q1": ["a"]}  # q2 skipped
    assert evaluate_run(run, qrels)["recall@5"] == 0.5


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The Taxes are DEDUCTIBLE!") == ["tax", "deduct"]


def test_bm25_by_hand():
    docs = ["apple banana", "apple apple cherry", "dog"]
    bm = BM25(k1=0.9, b=0.4).fit(docs)
    s = bm.scores("apple")
    # doc 0: tf=1, len=2, avg_len=2 -> tf part = 1 * 1.9 / (1 + 0.9) = 1, idf = log(1 + 1.5/2.5)
    assert s[0] == pytest.approx(math.log(1.6), rel=1e-5)
    assert s[1] > s[0] > 0  # more occurrences, only slightly longer
    assert s[2] == 0
    assert list(top_k(bm.scores("cherry"), 1)) == [1]


def test_bm25_unknown_query_scores_zero():
    bm = BM25().fit(["apple"])
    assert np.all(bm.scores("zebra") == 0)


def test_rrf_by_hand():
    # a: 1/61   b: 1/62 + 1/61   c: 1/62
    assert rrf([["a", "b"], ["b", "c"]], k=60) == ["b", "a", "c"]


def test_rrf_weights():
    assert rrf([["a"], ["b"]], weights=[1.0, 2.0]) == ["b", "a"]
