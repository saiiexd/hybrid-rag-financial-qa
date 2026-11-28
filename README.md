# Hybrid RAG for Financial QA

Measured retrieval-augmented generation on the FiQA-2018 benchmark.

A question-answering system for personal-finance and investing questions. It retrieves forum posts from
the FiQA-2018 corpus (57,638 posts) and has a local LLM answer with citations to them. Every stage is measured
against FiQA's human relevance labels, and settings were chosen on the dev split before the test split was run once.

Everything runs locally (Ollama + Hugging Face models) on a 6 GB laptop GPU. There is no paid API.

**Demo:** https://saiiexd.github.io/hybrid-rag-financial-qa/ replays real answers recorded from the local system
(live questions need the local setup below).

![Web page: an answer with citations D1 to D3 and the five source posts](docs/screenshot.png)

## At a glance

- **Retrieval:** hybrid search (BM25 written from scratch + dense embeddings, merged with weighted reciprocal rank
  fusion) reaches **0.391 nDCG@10** on 648 FiQA test questions, beating dense search alone by 0.014 (95% CI
  excludes zero). BM25 alone scores 0.243, close to the published 0.236.
- **Method:** 30 setups tuned on the dev split; the test split was run once. A cross-encoder reranker was tested
  and dropped because it did not help on top of dense search.
- **Error analysis:** in 64% of the 212 test misses the right post was retrieved but ranked too low, and low
  word overlap is about 10 times more common in misses than in hits.
- **Generation:** a local 4B model answers from the top 5 posts with citations: 100% of answers cite a post, none
  cite a post they were not given, and 93% cite a correct post when one was available.
- **Honest limits:** answer correctness is not measured (FiQA has no reference answers), and the LLM judge is not
  validated against human labels.

## Pipeline

```
question ─┬─ BM25 (written from scratch, scipy sparse matrix) ── top 100 ─┐
          └─ dense (nomic-embed-text, exact numpy search) ─────── top 100 ─┴─ weighted RRF ── top 5 ── qwen3:4b-instruct ── answer with [D1]..[D5] citations
```

A cross-encoder reranking stage is implemented and was evaluated, but it is **not** in the final pipeline
because it did not help (see results).

## Retrieval results (test, 648 questions, run once)

| Setup | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | nDCG@10 vs selected (95% CI) |
|---|---|---|---|---|---|
| **Hybrid: RRF k=10, BM25 weight 0.5 (selected on dev)** | **0.391** | **0.469** | **0.688** | **0.468** | — |
| Dense + MiniLM cross-encoder rerank, depth 10 | 0.383 | 0.450 | 0.682 | 0.460 | −0.008 [−0.020, +0.004] |
| Dense only | 0.377 | 0.450 | 0.682 | 0.455 | −0.014 [−0.023, −0.004] |
| BM25 only | 0.243 | 0.304 | 0.534 | 0.306 | −0.148 [−0.168, −0.128] |

The confidence intervals come from a paired bootstrap over test questions (10,000 resamples). Our BM25 scores
0.243 nDCG@10, close to the 0.236 the BEIR paper reports for FiQA, which is a sanity check on the implementation.

Source: `results/retrieval_test.json`. The dev tuning grid (30 setups) is in `results/retrieval_dev.json`.

### What the numbers say

1. **Dense retrieval does most of the work.** It is 0.134 nDCG@10 above BM25 on test.
2. **Hybrid fusion helps a little, but only with a lower BM25 weight.** With equal weights, RRF fusion scored
   *below* dense alone on dev (0.379 vs 0.398). With the BM25 list's votes halved, hybrid beats dense by 0.014 on
   test, and the 95% CI excludes zero. The gain is real but small (about 4% relative).
3. **Cross-encoder reranking adds nothing clear on top of dense retrieval.**
   - On dev, every reranked dense or hybrid setup scored below its first stage, and scores fell further as rerank
     depth grew (bge-reranker-base at depth 100: 0.325 vs 0.398 for dense).
   - On test, dense + MiniLM scored slightly above dense alone (0.383 vs 0.377). That difference was not tested for
     significance. Against hybrid, the reranked setup is not significantly different, and it adds about 53 ms per question.
   - The reranker itself works. Reranking the BM25 top 100 on dev lifts nDCG@10 from 0.260 to 0.358
     (`results/reranker_check_dev.json`). That is a lift similar to the BEIR baseline on test (0.236 to 0.347).
   - So the reranker fixes weak BM25 rankings but not dense ones. One possible reason, not yet tested: both rerankers
     were trained on MS MARCO (web search), and the dense model already captures what they add.
4. **Choosing on dev mattered.** On dev, the original design (equal-weight RRF) scored below dense alone
   (0.379 vs 0.398). The BM25 weight was the setting that made hybrid worth having.

### Where retrieval fails (all 212 test misses, measured automatically)

A miss is a test question with no labelled-relevant post in the top 10 (212 of 648). Each miss is compared with
the 436 hits on quantities that need no human judgement (`scripts/analyze_misses.py`, `results/miss_analysis.json`).

| Measure | Misses | Hits |
|---|---|---|
| Relevant post found, but ranked 11th or lower | 64% | — |
| Relevant post in neither search's top 100 | 36% | — |
| Share of question terms that appear in the relevant post (median) | 0.40 | 0.67 |
| Low term overlap (at most 25% of question terms in the post) | 27% | 2.5% |
| Short question (3 terms or fewer) | 7.1% | 2.8% |
| Relevant post cut before embedding | 0.9% | 0.2% |
| Labelled-relevant posts per question (mean) | 2.1 | 2.9 |

What this suggests (correlations, not proven causes):
- **Most misses are a ranking problem, not a search problem.** In 64% of misses a relevant post was retrieved but
  ranked below 10th, so a better second stage could recover them. The off-the-shelf rerankers did not; a reranker
  trained on finance Q&A is the obvious next experiment.
- **Different wording is the clearest signal.** Low term overlap is about 10 times more common in misses than in
  hits. Dense search is meant to handle this, and it does not fully.
- **Questions with fewer labelled answers miss more often** (2.1 vs 2.9 labelled posts). Fewer targets make a miss
  more likely, and some of these misses may be relevant posts nobody labelled. That cannot be measured automatically.
- **Short questions and cut posts are minor** (7% and under 1% of misses).

## Generation results (100 test questions, fixed random sample, seed 0)

FiQA has relevance labels but **no reference answers**, so answer correctness is not measured. The table shows what
can be measured.

| Metric | Value | n |
|---|---|---|
| A labelled-relevant post is in the top-5 context | 61% | 100 |
| Answered (did not abstain) | 87% | 100 |
| Answers that cite at least one passage | 100% | 87 |
| Answers that cite a label that was not given (e.g. [D9]) | 0% | 87 |
| Answers that cite a labelled-relevant post | 59% | 87 |
| ... when a relevant post was in the context | 93% | 55 |
| Abstained when no labelled-relevant post was in the context | 18% | 39 |
| Abstained even though a relevant post was in the context | 10% | 61 |
| Judge: all claims supported by the passages | 83 of 87 (95%) | 87 |
| Judge: some claims unsupported (PARTIAL) | 4 of 87 | 87 |
| Answer latency, p50 / p95 | 3.2 s / 4.0 s | 100 |

Source: `results/generation_test.json`.

How to read it:
- **Citation format is reliable** (100% cite, 0 invalid labels). When a relevant post is in the context, the model cites it 93% of the time.
- **The model rarely abstains when retrieval misses.** When no labelled-relevant post was in the top 5, it still
  answered 82% of the time. Part of this is expected, because FiQA labels are incomplete and an unlabelled post can
  still answer the question. How much of this is a labelling gap was not measured.
- **The judge's 95% "supported" is not yet trustworthy.** The judge is the same 4B model as the generator, and LLM
  judges tend to rate their own outputs well. It has not been checked against human labels, so treat it as indicative only.

## Limitations

- One dataset (FiQA), English only, one domain.
- Relevance labels are incomplete, so some "misses" are relevant posts nobody labelled. This affects every number above.
- No reference answers: correctness and completeness of answers are not claimed.
- Generation is evaluated on 100 questions, so rates have wide error bars (about ±10 points at 50%).
- The LLM judge has not been validated against human labels, and the error analysis is automatic, not a
  hand review of individual misses. `scripts/label.py` supports both human checks if they are done later.
- A 4B local model is weaker than hosted models, and live questions need a GPU and Ollama. Without them, the page
  replays recorded answers (see below).
- Reranker speed inside the dev tuning run was much slower than in isolation (about 17 to 35 pairs/s vs 243 pairs/s
  for MiniLM in `check_reranker.py`). The cause was not found, so timings from that run are not reported.

## Run it

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), and an NVIDIA GPU
(a 6 GB card is enough).

```
uv sync
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct

uv run python scripts/download_fiqa.py            # FiQA into data/raw/
uv run python scripts/build_index.py              # embeds 57,638 posts, about 25 min on an RTX 3050
uv run python scripts/eval_retrieval.py --split dev    # tuning grid, writes results/retrieval_dev.json
uv run python scripts/eval_retrieval.py --split test   # run once, writes results/retrieval_test.json
uv run python scripts/check_reranker.py                # dev only: reranker wiring check
uv run python scripts/analyze_misses.py                # error analysis of all test misses
uv run python scripts/eval_generation.py --n 100       # writes results/generation_test.json
uv run python scripts/record_demo.py                   # needs the server running; writes static/demo.json
uv run pytest                                     # 20 tests, no GPU or Ollama needed

uv run uvicorn hybrid_rag.serve:app --port 8000       # API + web page at http://127.0.0.1:8000
```

The API reads the selected setup from `results/retrieval_dev.json`. Endpoints:
- `POST /retrieve`: retrieval only, with an explanation of each result (its rank in the keyword and meaning lists,
  its RRF score parts, and which words matched the question). It runs no LLM, so it is fast.
- `POST /ask`: the same, plus the answer and which posts it cited. It returns 503 if the LLM call fails.
- `POST /search` (plain ranked results), `GET /stats` (the measured results from `results/`), `GET /health`.

The web page shows the answer and its five sources. Two collapsed sections explain how the posts were chosen
(rank in each search, merge score) and the measured results. It calls `/retrieve` first so the sources appear
before the answer, and reads every number from the API, so it cannot go stale. `?q=your+question` in the URL
runs a question directly.

**Recorded demo (no GPU needed to view).** `scripts/record_demo.py` saves real `/ask` outputs for nine fixed
questions, plus the measured results, into `static/demo.json`. When the page finds no API behind it (for example
when `static/` is served as a plain website), it replays those recordings and says clearly that they are recorded.
Try it locally with `python -m http.server -d static 8765`. The same page is published to GitHub Pages by
`.github/workflows/pages.yml` on every push that changes `static/`.

## Layout

```
src/hybrid_rag/   data.py, metrics.py, bm25.py, dense.py, hybrid.py, rerank.py, retriever.py, generate.py, serve.py
scripts/      download_fiqa.py, build_index.py, eval_retrieval.py, check_reranker.py, analyze_misses.py, eval_generation.py, record_demo.py, error_analysis_sheet.py, label.py
tests/        metric, BM25, generation-parsing and API tests
static/       the web page (index.html) and its recorded demo (demo.json)
results/      every number in this README
docs/         README screenshot
DECISIONS.md  what was decided and why
```

## Data

FiQA-2018 from the BEIR benchmark (Maia et al., 2018; Thakur et al., 2021), downloaded from the Hugging Face
datasets `BeIR/fiqa` and `BeIR/fiqa-qrels`, licensed CC BY-SA 4.0. The data is not stored in this repository;
`scripts/download_fiqa.py` fetches it.

The previous version (Cohere API, upload-a-PDF, no evaluation) is in git history on `main`.
