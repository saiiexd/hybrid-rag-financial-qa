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
Elasticsearch. It is small (about 60 lines), fast enough (about 0.3 ms per query), and every line of it is
easy to inspect. It was checked against the BEIR paper's BM25 number (0.243 vs 0.236 nDCG@10 on test).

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
LLM-judge faithfulness score whose limits are stated (same model as the generator). The judge has not been
validated against human labels; this is stated as a limitation in the README.

**2026-11-28: final pipeline is hybrid (RRF k=10, BM25 weight 0.5) with no reranker.**
Chosen by the rule fixed before any results: highest dev nDCG@10 over all 30 setups. On dev it beat dense alone
by only 0.006, so the test run reported each setup's difference with a paired-bootstrap 95% CI. On test, hybrid
beats dense by 0.014 [0.004, 0.023]. The reranker (MiniLM, depth 10) scored below dense alone on dev. On test it was not
significantly different from hybrid (−0.008 [−0.020, +0.004]), and it adds about 53 ms per question, so it was
dropped. The reranker itself was checked and works: on BM25's top 100 it lifts dev nDCG@10 from 0.260 to 0.358,
similar to BEIR's published lift.
Rejected: keeping the reranker because the original design had one. Equal-weight RRF was also rejected: it
scored below dense alone on dev (0.379 vs 0.398).

**The manual-check CSV does not show the judge's verdict.** The human labels blind and compares afterwards with
`results/generation_test.json`. Showing the judge's label next to the empty column would bias the agreement number.
