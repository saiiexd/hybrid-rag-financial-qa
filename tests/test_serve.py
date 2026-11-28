"""API tests with a fake retriever and generator (no Ollama, no GPU needed)."""

from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from hybrid_rag.generate import Answer
from hybrid_rag.serve import app


@dataclass
class FakeConfig:
    first: str = "hybrid"
    rrf_k: int = 10
    bm25_weight: float = 0.5


class FakeRetriever:
    config = FakeConfig()
    id_to_text = {"1": "Dividends are taxed.", "2": "Index funds are cheap.", "3": "Unrelated post."}

    def search(self, query, k=5):
        return self.trace(query, k)["ranked"]

    def trace(self, query, k=5):
        # "1" is rank 2 in BM25 and rank 1 in dense; "2" appears only in dense.
        return {"ranked": ["1", "2"][:k], "lists": {"bm25": ["3", "1"], "dense": ["1", "2"]}, "ms": {"bm25": 0.1}}


def fake_answer(question, passages):
    return Answer(text="They are taxed [D1].", passages=passages, cited_doc_ids=["1"], seconds=0.1)


def make_client():
    app.state.retriever = FakeRetriever()
    app.state.answer_fn = fake_answer
    return TestClient(app)


def test_search_returns_texts():
    with make_client() as c:
        r = c.post("/search", json={"question": "dividend tax", "k": 1})
    assert r.status_code == 200
    assert r.json()["results"] == [{"doc_id": "1", "text": "Dividends are taxed."}]


def test_ask_marks_cited_sources():
    with make_client() as c:
        body = c.post("/ask", json={"question": "dividend tax"}).json()
    assert body["answer"] == "They are taxed [D1]."
    assert [s["cited"] for s in body["sources"]] == [True, False]
    assert body["sources"][0]["label"] == "D1"


def test_ask_explains_where_each_source_came_from():
    with make_client() as c:
        body = c.post("/ask", json={"question": "are dividends taxed"}).json()
    s1, s2 = body["sources"]
    assert s1["ranks"] == {"bm25": 2, "dense": 1}
    assert s2["ranks"] == {"bm25": None, "dense": 2}
    # RRF part = weight / (k + rank), with k = 10, BM25 weight 0.5, dense weight 1.0.
    assert s1["rrf_parts"]["bm25"] == pytest.approx(0.5 / 12)
    assert s1["rrf_parts"]["dense"] == pytest.approx(1 / 11)
    assert s2["rrf_parts"]["bm25"] == 0.0
    # "Dividends" and "taxed" share stems with the question; "are" is a stopword.
    text = s1["text"]
    assert [text[a:b] for a, b in s1["keyword_spans"]] == ["Dividends", "taxed"]
    assert [x["doc_id"] for x in body["lanes"]["bm25"]] == ["3", "1"]


def test_retrieve_does_not_call_the_llm():
    def must_not_run(question, passages):
        raise AssertionError("LLM called")

    with make_client() as c:
        app.state.answer_fn = must_not_run
        r = c.post("/retrieve", json={"question": "dividend tax"})
    assert r.status_code == 200
    assert "answer" not in r.json()


def test_ask_rejects_empty_question():
    with make_client() as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422


def test_generation_failure_is_503():
    def broken(question, passages):
        raise RuntimeError("ollama down")

    with make_client() as c:
        app.state.answer_fn = broken
        assert c.post("/ask", json={"question": "dividend tax"}).status_code == 503
