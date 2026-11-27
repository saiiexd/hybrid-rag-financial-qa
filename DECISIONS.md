# Decisions

Each entry: what was decided, why, and what was rejected.

**2026-11-27: rebuild v1 (Cohere, upload-a-PDF) as a measured RAG system on FiQA.**
v1 had no evaluation, so nothing about its quality could be claimed. FiQA-2018 (BEIR) has human
relevance labels for 648 test questions, which gives real retrieval numbers, and the finance domain fits
fintech roles. Rejected: RBI circulars (no labels, a hand-made set would be small and unverified) and
SciFact (labelled, but a weaker domain). The v1 code is still on `main` in git history.

**Local models only (Ollama + Hugging Face), no paid API.** Results are reproducible, there is no API key or cost,
and it runs on a 6 GB laptop GPU. Trade-off: a 4B generator is weaker than a hosted model, and the
system cannot be deployed on a free host as it is.

**BM25 written from scratch on a scipy sparse matrix** instead of a library (rank_bm25, bm25s) or
Elasticsearch. It is small (about 60 lines), fast enough (0.2 ms per query), and it can be explained line by line in
an interview. It was checked against the BEIR paper's BM25 number (0.243 vs 0.236 nDCG@10 on test).

**No chunking.** FiQA posts have a median of 90 words, and the labels are per post. Chunking would mean mapping
chunk hits back to posts and would add a setting to tune for no clear gain. Posts longer than
6,000 characters are cut before embedding (about 1% of posts).

**Exact vector search with numpy, no vector database.** 57,638 × 768 floats is 177 MB, and one
matrix-vector product per query is fast. A vector DB (FAISS/HNSW, pgvector, Qdrant) is worth it at millions
of vectors, or when the index must be shared between processes.

**Fusion by RRF, not score addition.** BM25 scores are unbounded and cosine scores lie in [-1, 1].
Adding them needs per-query normalisation and a weight to tune. RRF uses ranks only and has one setting.

**Tune on dev, report test once.** The RRF k, rerank depth and reranker model were chosen on the 500 dev
questions. The test numbers in the README come from one run with those settings.

**Generation evaluated without reference answers.** FiQA has none, so correctness is not claimed.
Measured instead: citation validity, whether a cited post is labelled relevant, abstention, and an
LLM-judge faithfulness score whose limits are stated (same model as the generator). The judge is checked
against 20 human labels (step 7 in STEPS.md).
