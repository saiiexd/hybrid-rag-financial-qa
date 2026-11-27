"""HTTP API and a small web page for asking questions.

Run:  uv run uvicorn finrag.serve:app --port 8000
Then open http://127.0.0.1:8000

The retriever is loaded once at startup (about 10 s: BM25 build + vector
load + reranker). Ollama must be running with nomic-embed-text and
qwen3:4b-instruct pulled.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from finrag import generate

STATIC = Path(__file__).resolve().parents[2] / "static"
CONTEXT_K = 5


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=CONTEXT_K, ge=1, le=20)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests set app.state.retriever to a fake before startup, so only load the real one if missing.
    if getattr(app.state, "retriever", None) is None:
        from finrag.retriever import Retriever

        app.state.retriever = Retriever()
    if getattr(app.state, "answer_fn", None) is None:
        app.state.answer_fn = generate.answer
    yield


app = FastAPI(title="finrag", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(q: Question):
    r = app.state.retriever
    ids = r.search(q.question, k=q.k)
    return {"results": [{"doc_id": d, "text": r.id_to_text[d]} for d in ids]}


@app.post("/ask")
def ask(q: Question):
    r = app.state.retriever
    ids = r.search(q.question, k=q.k)
    passages = [(d, r.id_to_text[d]) for d in ids]
    try:
        a = app.state.answer_fn(q.question, passages)
    except Exception as e:  # Ollama down or model missing
        raise HTTPException(status_code=503, detail=f"generation failed: {e}") from e
    return {
        "answer": a.text,
        "abstained": a.abstained,
        "seconds": round(a.seconds, 2),
        "invalid_citations": a.invalid_labels,
        "sources": [
            {"label": f"D{i}", "doc_id": d, "text": t, "cited": d in a.cited_doc_ids}
            for i, (d, t) in enumerate(passages, start=1)
        ],
    }


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
