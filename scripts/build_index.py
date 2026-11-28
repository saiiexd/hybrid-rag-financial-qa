"""Embed the whole FiQA corpus with nomic-embed-text and save the vectors.

Writes data/index/nomic.npy and data/index/nomic.ids.txt (doc id order).
Progress is saved in parts, so an interrupted run resumes where it stopped.
The BM25 index is not saved: it rebuilds in about 4 seconds.

Usage: uv run python scripts/build_index.py
"""

import time
from pathlib import Path

import httpx
import numpy as np

from hybrid_rag.data import load_corpus
from hybrid_rag.dense import DOC_PREFIX, DenseIndex, embed

OUT = Path("data/index/nomic.npy")
PARTS = Path("data/index/parts")
BATCH = 64
PART_SIZE = 4096


def main() -> None:
    ids, texts = load_corpus()
    PARTS.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(timeout=600)
    start = time.time()
    for p, lo in enumerate(range(0, len(texts), PART_SIZE)):
        part = PARTS / f"{p:03d}.npy"
        if part.exists():
            continue
        chunk = texts[lo : lo + PART_SIZE]
        vecs = np.concatenate([embed(chunk[i : i + BATCH], DOC_PREFIX, client) for i in range(0, len(chunk), BATCH)])
        np.save(part, vecs)
        done = min(lo + PART_SIZE, len(texts))
        print(f"{done}/{len(texts)} docs, {time.time() - start:.0f} s", flush=True)

    vectors = np.concatenate([np.load(f) for f in sorted(PARTS.glob("*.npy"))])
    DenseIndex(ids, vectors).save(OUT)
    print(f"saved {OUT} {vectors.shape}")


if __name__ == "__main__":
    main()
