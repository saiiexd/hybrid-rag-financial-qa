"""Download the FiQA-2018 benchmark (BEIR version) into data/raw/.

Source: Hugging Face datasets BeIR/fiqa (corpus, queries) and BeIR/fiqa-qrels
(relevance labels). License: CC BY-SA 4.0.

Usage: uv run python scripts/download_fiqa.py
"""

from pathlib import Path

import httpx

BASE = "https://huggingface.co/datasets"
FILES = {
    "corpus.parquet": f"{BASE}/BeIR/fiqa/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "queries.parquet": f"{BASE}/BeIR/fiqa/resolve/main/queries/queries-00000-of-00001.parquet",
    "qrels_train.tsv": f"{BASE}/BeIR/fiqa-qrels/resolve/main/train.tsv",
    "qrels_dev.tsv": f"{BASE}/BeIR/fiqa-qrels/resolve/main/dev.tsv",
    "qrels_test.tsv": f"{BASE}/BeIR/fiqa-qrels/resolve/main/test.tsv",
}


def main() -> None:
    out_dir = Path("data/raw")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = out_dir / name
        if path.exists():
            print(f"skip {name} (already downloaded)")
            continue
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        print(f"saved {name} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
