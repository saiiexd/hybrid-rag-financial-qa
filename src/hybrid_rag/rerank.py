"""Second-stage reranking with a cross-encoder.

A bi-encoder (the embedding model) encodes the query and each document
separately, which is fast but coarse. A cross-encoder reads the query and one
document together and outputs a relevance score. It is far more accurate but
far slower, so it only rescores the top candidates from the first stage.
"""

from sentence_transformers import CrossEncoder

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        self.model_name = model_name
        self.model = CrossEncoder(model_name, max_length=512, device=device)

    def rerank(self, query: str, doc_ids: list[str], texts: list[str], batch_size: int = 64) -> list[str]:
        """Return doc_ids sorted by cross-encoder score, best first."""
        if not doc_ids:
            return []
        scores = self.model.predict([(query, t) for t in texts], batch_size=batch_size, show_progress_bar=False)
        order = sorted(range(len(doc_ids)), key=lambda i: -float(scores[i]))
        return [doc_ids[i] for i in order]
