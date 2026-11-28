"""BM25 keyword retrieval, written from scratch on a sparse matrix.

BM25 scores a document for a query by summing, over the query terms:

    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))

tf is how often the term appears in the document. k1 controls how quickly
repeated terms stop adding score, and b controls how much long documents are
penalised. idf gives rare terms more weight than common ones.

Because the formula only depends on (term, document), every weight can be
computed once at index time. A query score is then the sum of a few columns
of one sparse matrix.
"""

import re

import numpy as np
import Stemmer
from scipy import sparse

TOKEN_RE = re.compile(r"[a-z0-9]+")

# A short English stopword list (the most frequent function words).
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have if in into is it its of on or
    such that the their then there these they this to was were will with i you he she
    we me my your our do does did so not no can just than too very""".split()
)

_stemmer = Stemmer.Stemmer("english")


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, stem (Snowball English)."""
    words = [w for w in TOKEN_RE.findall(text.lower()) if w not in STOPWORDS]
    return _stemmer.stemWords(words)


def match_spans(text: str, query: str) -> list[tuple[int, int]]:
    """Character spans of the words in text that BM25 matches to the query.

    A word matches when its stem equals a query stem, so "taxes" in the text
    matches "taxed" in the query. Used to highlight keyword hits on the web page.
    """
    query_stems = set(tokenize(query))
    matches = [m for m in TOKEN_RE.finditer(text.lower()) if m.group() not in STOPWORDS]
    stems = _stemmer.stemWords([m.group() for m in matches])
    return [(m.start(), m.end()) for m, s in zip(matches, stems) if s in query_stems]


class BM25:
    def __init__(self, k1: float = 0.9, b: float = 0.4):
        # k1=0.9, b=0.4 are the Anserini/Pyserini defaults. (The original BEIR paper used
        # Elasticsearch, whose defaults are k1=1.2, b=0.75.)
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.weights: sparse.csc_matrix | None = None  # docs x terms

    def fit(self, texts: list[str]) -> "BM25":
        rows, cols, vals = [], [], []
        doc_lens = np.zeros(len(texts), dtype=np.float32)
        for i, text in enumerate(texts):
            counts: dict[int, int] = {}
            tokens = tokenize(text)
            doc_lens[i] = len(tokens)
            for tok in tokens:
                j = self.vocab.setdefault(tok, len(self.vocab))
                counts[j] = counts.get(j, 0) + 1
            rows.extend([i] * len(counts))
            cols.extend(counts.keys())
            vals.extend(counts.values())

        n_docs = len(texts)
        tf = sparse.csr_matrix(
            (np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n_docs, len(self.vocab))
        )
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        # Lucene's idf: always positive, even for terms in more than half the docs.
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        avg_len = doc_lens.mean() if n_docs else 1.0
        norm = self.k1 * (1 - self.b + self.b * doc_lens / avg_len)  # one value per doc
        tf = tf.tocoo()
        data = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        self.weights = sparse.csc_matrix((data, (tf.row, tf.col)), shape=tf.shape)
        return self

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for one query (repeated query terms count once)."""
        assert self.weights is not None, "call fit() first"
        term_ids = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not term_ids:
            return np.zeros(self.weights.shape[0], dtype=np.float32)
        return np.asarray(self.weights[:, term_ids].sum(axis=1)).ravel()


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores, best first."""
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]
