"""API tests with a fake retriever and generator (no Ollama, no GPU needed)."""

from fastapi.testclient import TestClient

from finrag.generate import Answer
from finrag.serve import app


class FakeRetriever:
    id_to_text = {"1": "Dividends are taxed.", "2": "Index funds are cheap."}

    def search(self, query, k=5):
        return ["1", "2"][:k]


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


def test_ask_rejects_empty_question():
    with make_client() as c:
        assert c.post("/ask", json={"question": ""}).status_code == 422


def test_generation_failure_is_503():
    def broken(question, passages):
        raise RuntimeError("ollama down")

    with make_client() as c:
        app.state.answer_fn = broken
        assert c.post("/ask", json={"question": "dividend tax"}).status_code == 503
