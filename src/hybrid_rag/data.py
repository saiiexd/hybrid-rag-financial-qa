"""Load the FiQA corpus, queries and relevance labels (qrels) from data/raw/."""

from pathlib import Path

import pandas as pd

RAW = Path("data/raw")


def load_corpus(raw_dir: Path = RAW) -> tuple[list[str], list[str]]:
    """Return (doc_ids, texts) in a fixed order. Every index file depends on this order."""
    df = pd.read_parquet(raw_dir / "corpus.parquet")
    df = df.sort_values("_id", kind="stable").reset_index(drop=True)
    titles = df["title"].fillna("").astype(str)
    texts = df["text"].fillna("").astype(str)
    # FiQA titles are all empty, but keep the join so the code works on other BEIR sets.
    full = [f"{t}\n{x}".strip() if t else x for t, x in zip(titles, texts)]
    return df["_id"].astype(str).tolist(), full


def load_queries(raw_dir: Path = RAW) -> dict[str, str]:
    df = pd.read_parquet(raw_dir / "queries.parquet")
    return dict(zip(df["_id"].astype(str), df["text"].astype(str)))


def load_qrels(split: str, raw_dir: Path = RAW) -> dict[str, set[str]]:
    """Return {query_id: {relevant doc ids}} for split 'train', 'dev' or 'test'.

    FiQA labels are binary (score is always 1), so a set is enough.
    """
    df = pd.read_csv(raw_dir / f"qrels_{split}.tsv", sep="\t", dtype=str)
    qrels: dict[str, set[str]] = {}
    for qid, did, score in df[["query-id", "corpus-id", "score"]].itertuples(index=False):
        if int(score) > 0:
            qrels.setdefault(qid, set()).add(did)
    return qrels
