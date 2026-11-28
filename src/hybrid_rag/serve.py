"""HTTP API and a small web page for asking questions.

Run:  uv run uvicorn hybrid_rag.serve:app --port 8000
Then open http://127.0.0.1:8000

The retriever is loaded once at startup (about 10 s: BM25 build + vector
load). Ollama must be running with nomic-embed-text and qwen3:4b-instruct
pulled. The retrieval setup is the one selected on dev (results/retrieval_dev.json).
"""

import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from hybrid_rag import generate
from hybrid_rag.bm25 import match_spans

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "static"
RESULTS = ROOT / "results"
CONTEXT_K = 5
LANE_N = 10  # how many results of each first-stage list the page shows


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=CONTEXT_K, ge=1, le=20)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests set app.state.retriever to a fake before startup, so only load the real one if missing.
    if getattr(app.state, "retriever", None) is None:
        from hybrid_rag.retriever import Retriever

        app.state.retriever = Retriever()
    if getattr(app.state, "answer_fn", None) is None:
        app.state.answer_fn = generate.answer
    yield


app = FastAPI(title="Hybrid RAG for Financial QA", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(q: Question):
    r = app.state.retriever
    ids = r.search(q.question, k=q.k)
    return {"results": [{"doc_id": d, "text": r.id_to_text[d]} for d in ids]}


def explain(question: str, k: int) -> dict:
    """Retrieve, and record where each result came from (rank in each list, RRF parts)."""
    r = app.state.retriever
    t = r.trace(question, k=k)
    cfg = asdict(r.config)
    weights = {"bm25": cfg["bm25_weight"], "dense": 1.0}
    sources = []
    for i, d in enumerate(t["ranked"], start=1):
        ranks = {name: (lst.index(d) + 1 if d in lst else None) for name, lst in t["lists"].items()}
        rrf_parts = (
            {name: (weights[name] / (cfg["rrf_k"] + rank) if rank else 0.0) for name, rank in ranks.items()}
            if cfg["first"] == "hybrid" else {}
        )
        text = r.id_to_text[d]
        sources.append({
            "label": f"D{i}", "doc_id": d, "text": text,
            "ranks": ranks, "rrf_parts": rrf_parts, "keyword_spans": match_spans(text, question),
        })
    lanes = {
        name: [{"doc_id": d, "snippet": r.id_to_text[d][:160]} for d in lst[:LANE_N]]
        for name, lst in t["lists"].items()
    }
    return {"config": cfg, "ms": t["ms"], "lanes": lanes, "sources": sources,
            "passage_chars": generate.PASSAGE_CHARS}


@app.post("/retrieve")
def retrieve(q: Question):
    """Retrieval only, with the explanation. Fast (no LLM), so the page can show it first."""
    return explain(q.question, q.k)


@app.post("/ask")
def ask(q: Question):
    out = explain(q.question, q.k)
    passages = [(s["doc_id"], s["text"]) for s in out["sources"]]
    try:
        a = app.state.answer_fn(q.question, passages)
    except Exception as e:  # Ollama down or model missing
        raise HTTPException(status_code=503, detail=f"generation failed: {e}") from e
    for s in out["sources"]:
        s["cited"] = s["doc_id"] in a.cited_doc_ids
    return {
        "answer": a.text,
        "abstained": a.abstained,
        "seconds": round(a.seconds, 2),
        "invalid_citations": a.invalid_labels,
        **out,
    }


@app.get("/stats")
def stats():
    """The measured results, read from results/ so the page never shows stale numbers."""
    out = {}
    test = RESULTS / "retrieval_test.json"
    if test.exists():
        d = json.loads(test.read_text())
        out["retrieval"] = {"split": d["split"], "queries": d["queries"], "selected": d["selected"], "rows": d["rows"]}
    gen = RESULTS / "generation_test.json"
    if gen.exists():
        out["generation"] = json.loads(gen.read_text())["summary"]
    return out


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
