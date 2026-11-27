"""Dense (embedding) retrieval with nomic-embed-text served by a local Ollama.

nomic-embed-text was trained with task prefixes: documents must start with
"search_document: " and queries with "search_query: ". Ollama does not add
them, so this module does. Without them retrieval quality drops.

Vectors are L2-normalised, so cosine similarity is a plain dot product, and
exact search over 57k vectors is one matrix-vector product (no vector
database needed at this size).
"""

from pathlib import Path

import httpx
import numpy as np

OLLAMA = "http://127.0.0.1:11434"
MODEL = "nomic-embed-text"
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
MAX_CHARS = 6000  # about 1.5k tokens; longer documents are cut (about 1% of FiQA)


def embed(texts: list[str], prefix: str, client: httpx.Client | None = None) -> np.ndarray:
    """Embed a batch of texts and return an (n, dim) float32 array of unit vectors."""
    own = client is None
    client = client or httpx.Client(timeout=300)
    try:
        payload = {
            "model": MODEL,
            "input": [prefix + t[:MAX_CHARS] for t in texts],
            "truncate": True,
            "options": {"num_ctx": 2048},
        }
        r = client.post(f"{OLLAMA}/api/embed", json=payload)
        r.raise_for_status()
        vecs = np.asarray(r.json()["embeddings"], dtype=np.float32)
    finally:
        if own:
            client.close()
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


class DenseIndex:
    def __init__(self, doc_ids: list[str], vectors: np.ndarray):
        assert len(doc_ids) == len(vectors)
        self.doc_ids = doc_ids
        self.vectors = vectors

    def scores(self, query: str) -> np.ndarray:
        q = embed([query], QUERY_PREFIX)[0]
        return self.vectors @ q

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.vectors)
        path.with_suffix(".ids.txt").write_text("\n".join(self.doc_ids))

    @classmethod
    def load(cls, path: Path, expected_ids: list[str]) -> "DenseIndex":
        ids = path.with_suffix(".ids.txt").read_text().split("\n")
        if ids != expected_ids:
            raise ValueError("index was built for a different corpus order; rebuild it")
        return cls(ids, np.load(path))
