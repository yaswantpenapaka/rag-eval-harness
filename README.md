# RAG Eval Harness

**Problem.** There is no reproducible, evidence-backed way to know whether a RAG assistant is
accurate and grounded, or whether a change (hybrid search, reranking, a stricter prompt...)
actually helped. Eyeballing a few answers or reporting one average hides noise and trade-offs.

**What this project does.** It builds an advanced RAG system as the *system under test*,
climbs a ladder of techniques one change at a time, and measures each step on a fixed golden
set with retrieval metrics, answer metrics, a validated LLM judge, and paired statistics
(bootstrap confidence intervals, permutation tests, Holm correction).

```text
L0 dense -> L1 BM25 -> L2 hybrid (RRF) -> L3 + cross-encoder rerank -> L4 + parent-child
      -> L5 + HyDE / multi-query -> L6 grounded JSON citations (+ tuned abstention)
```

Docs: [architecture](docs/architecture.md) · [experiment design](docs/experiment_design.md) ·
[metrics](docs/metrics.md) · [labelling guide](docs/LABELING.md)

## Results

Retrieval numbers below are real (computed on this repo's golden test split, CPU, no LLM involved).

### Retrieval ladder (test split: 150 answerable questions, passage level)

| Level | Config | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| L0 | dense (bge-small, FAISS) | 0.743 | 0.783 | 0.808 | 0.764 | 0.739 |
| L1 | BM25 | 0.696 | 0.719 | 0.772 | 0.741 | 0.708 |
| L2 | hybrid BM25 + dense, RRF | 0.741 | 0.793 | 0.825 | 0.792 | 0.760 |
| L3 | L2 + cross-encoder rerank | **0.792** | **0.829** | 0.836 | **0.859** | **0.811** |
| L4 | L3 + parent-child chunks | 0.769 | 0.797 | **0.838** | 0.844 | 0.798 |

### Hypotheses

Effect = mean per-question difference (B - A). 95% paired bootstrap CI (10,000 resamples);
two-sided paired permutation p-value (10,000 sign flips); Holm-adjusted across H1-H5.

| ID | Comparison | Metric | n | Effect | 95% CI | p | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|---|
| H1 | L0 dense -> L2 hybrid | Recall@5 | 150 | +0.010 | [-0.029, +0.048] | 0.65 | 0.65 | not supported |
| H2 | L2 hybrid -> L3 rerank | MRR | 150 | +0.067 | [+0.033, +0.102] | < 0.001 | < 0.001 | supported |
| H3 | L4 plain -> L6a grounded | hallucination rate | - | - | - | - | - | <!-- LLM-PENDING --> pending real LLM run |
| H4 | L6a -> L6b abstention | refusal on unanswerable | - | - | - | - | - | pending real LLM run |
| H5a/b | L4 -> L5 HyDE / multi-query | Recall@5 (hard) | - | - | - | - | - | pending real LLM run |
| H6 | judge vs human | Cohen's kappa | - | - | - | - | - | pending human labels |

Reading H1: hybrid search is *not* a clear win over dense on this corpus; the CI includes zero.
Reranking (H2) is the step that reliably helps. L4's smaller child chunks trade a little
Recall@5 for full-passage context at generation time.

### Generation and judge

<!-- LLM-RESULTS-START -->
Pending: generation, faithfulness, abstention and judge numbers are filled in only from real
Gemini runs (see "LLM stage" below). Nothing here is estimated.
<!-- LLM-RESULTS-END -->

## How to run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # add ".[bertscore]" for BERTScore
cp .env.example .env               # put GEMINI_API_KEY in .env (never commit it)

rag-eval prepare                   # download dataset, write data/golden/*.jsonl
make retrieval                     # L0-L4 retrieval metrics (no LLM)
make offline                       # whole pipeline with the deterministic FakeLLM (plumbing check)
rag-eval run -c configs/l4_parent_child.yaml -c configs/l6a_grounded.yaml -c configs/l6b_abstain.yaml --split llm_subset
rag-eval run --retrieval-only -c configs/l5_hyde.yaml -c configs/l5_multiquery.yaml --split llm_subset
rag-eval compare                   # H1-H5
rag-eval make-labels <run_id>      # human labelling sheet from a real run
rag-eval validate-judge <run_id> --pairwise-with <other_run_id>   # H6 + bias checks
rag-eval report                    # results/REPORT.md
```

Other entry points: `make check` (ruff, mypy, pytest), `dvc repro` (pipeline in `dvc.yaml`),
`mlflow ui --backend-store-uri sqlite:///mlflow.db`, `make api` then
`POST /runs {"config": "l3_rerank", "retrieval_only": true}` and `GET /runs/{id}`.

### LLM stage and free-tier quota (choice recorded here)

* **Model:** `gemini-3.5-flash-lite` for generation, query rewriting **and** judging (one judge
  model throughout). `gemini-2.5-flash` returned 404 "no longer available to new users" for this
  key. Override with `GEMINI_MODEL` in `.env` or the environment.
* **Subset:** the free tier caps requests per minute and per day, and the full test split needs
  roughly 1,000 calls. The LLM stage therefore runs on a fixed seeded subset of the test split,
  `data/golden/llm_subset.jsonl`: **all 14 hard questions + 46 other answerable (60 answerable)
  + all 20 unanswerable = 80 questions**, identical for every LLM config so comparisons stay
  paired. About 480 calls in total. Retrieval-only hypotheses (H1, H2) use the full test split.
* Calls are rate-limited client side (`RAG_EVAL_LLM_RPM`), retried with exponential backoff on
  429/5xx, and cached in SQLite, so an interrupted run resumes for free.

## Repository layout

```text
configs/            one YAML per ladder level (the only thing that differs between levels)
data/               unanswerable.yaml (authored), golden/ splits (committed), raw/ (DVC, ignored)
docs/               architecture, experiment design, metrics, labelling guide
src/rag_eval/       config, data, chunking, retrieval, llm, generation, metrics, judge, stats,
                    reports, runner, storage, tracking, cli, api
tests/              unit tests (chunking, RRF, metrics, stats, schema, cache) + offline end-to-end
results/            REPORT.md, hypotheses_*.json (committed); runs/, results.db (ignored)
```

## Limitations

* **Mostly single-hop questions.** rag-mini-wikipedia is factoid QA; multi-hop and long-form
  behaviour is not measured. Step-back prompting and metadata filtering were skipped for this
  reason (no multi-hop questions, no metadata).
* **Proxy relevance labels.** Relevance = passage contains the normalised answer string
  (DPR-style). Questions with yes/no or very common answers are excluded to keep this meaningful.
* **Small subsets.** 20 unanswerable and 14 hard questions give wide CIs; they are reported, not hidden.
* **LLM judge risk.** The judge shares a model family with the generator; H6 (human kappa),
  length bias, position bias and rerun consistency quantify how far to trust it.
* **Free-tier quota** limits the LLM stage to an 80-question subset (see above).

## Data and licence

Dataset: [rag-datasets/rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia),
CC BY 3.0 (derived from the CMU/Smith et al. question-answer dataset). The 30 unanswerable
questions in `data/unanswerable.yaml` are authored by this project. Code: MIT (see LICENSE).
