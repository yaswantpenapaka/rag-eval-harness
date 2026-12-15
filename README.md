# RAG Eval Harness

[![DagsHub](https://img.shields.io/badge/DagsHub-rag--eval--harness-blue)](https://dagshub.com/yaswantpenapaka/rag-eval-harness)
[![DagsHub MLflow](https://img.shields.io/badge/MLflow-experiments-orange)](https://dagshub.com/yaswantpenapaka/rag-eval-harness.mlflow)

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

All numbers below are real. Everything runs on the full golden test split (150 answerable + 20 unanswerable questions). Retrieval L0-L4 needs no LLM. Generation and query rewriting use OpenAI `gpt-5.4-mini` (snapshot `gpt-5.4-mini-2026-03-17`, temperature 0); the judge is the TypeSafe Jev decision model `jev-1.13.0`. Nothing is estimated or mocked.

### Retrieval ladder (test split: 150 answerable questions, passage level)

| Level | Config | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| L0 | dense (bge-small, FAISS) | 0.743 | 0.783 | 0.808 | 0.764 | 0.739 |
| L1 | BM25 | 0.696 | 0.719 | 0.772 | 0.741 | 0.708 |
| L2 | hybrid BM25 + dense, RRF | 0.741 | 0.793 | 0.825 | 0.792 | 0.760 |
| L3 | L2 + cross-encoder rerank | **0.792** | **0.829** | 0.836 | **0.859** | **0.811** |
| L4 | L3 + parent-child chunks | 0.769 | 0.797 | 0.838 | 0.844 | 0.798 |
| L5 | L4 + HyDE (gpt-5.4-mini) | 0.782 | **0.829** | **0.867** | 0.849 | **0.811** |
| L5 | L4 + multi-query (3 rewrites) | 0.769 | 0.805 | 0.859 | 0.849 | 0.808 |

On the 14 hard (vague-subject) questions Recall@5 is 0.321 for L4, 0.429 with HyDE and 0.357
with multi-query. Over all 150 answerable questions (exploratory, not in the Holm family):
HyDE Recall@5 +0.032 (95% CI [-0.002, +0.070], p = 0.10); multi-query +0.008 ([-0.017, +0.035], p = 0.63).

### Hypotheses

Effect = mean per-question difference (B - A). 95% paired bootstrap CI (10,000 resamples);
two-sided paired permutation p-value (10,000 sign flips); Holm-adjusted across H1-H5.

| ID | Comparison | Metric | n | Effect | 95% CI | p | p (Holm) | Verdict |
|---|---|---|---|---|---|---|---|---|
| H1 | L0 dense -> L2 hybrid | Recall@5 | 150 | +0.010 | [-0.029, +0.048] | 0.65 | 1.00 | not supported |
| H2 | L2 hybrid -> L3 rerank | MRR | 150 | +0.067 | [+0.033, +0.102] | < 0.001 | 0.001 | **supported** |
| H3 | L4 plain -> L6a grounded | hallucination rate | 170 | -0.159 | [-0.218, -0.106] | < 0.001 | < 0.001 | **supported** (0.188 -> 0.029) |
| H4 | L6a -> L6b gate | refusal on unanswerable | 20 | +0.000 | [+0.000, +0.000] | 1.00 | 1.00 | not supported (L6a already refuses 20/20: ceiling) |
| H4b | L6a -> L6b gate (guardrail) | judge correct, answerable | 150 | -0.013 | [-0.040, +0.013] | 0.63 | - | guardrail holds: drop at most 4 pts (CI) |
| H5a | L4 -> L5 HyDE (hard) | Recall@5 | 14 | +0.107 | [+0.000, +0.286] | 0.50 | 1.00 | not supported (n = 14, CI touches 0) |
| H5b | L4 -> L5 multi-query (hard) | Recall@5 | 14 | +0.036 | [+0.000, +0.107] | 1.00 | 1.00 | not supported |
| H6 | Jev judge vs human labels (L6a) | Cohen's kappa | 50 | 0.922 | [0.706, 1.000] | - | - | **supported** (CI lower bound >= 0.6; raw agreement 0.98) |

Reading H1: hybrid search is *not* a clear win over dense on this corpus; the CI includes zero.
Reranking (H2) is the step that reliably helps. L4's smaller child chunks trade a little
Recall@5 for full-passage context at generation time.

### Generation and judge

<!-- LLM-RESULTS-START -->
Generator `gpt-5.4-mini` (OpenAI, temperature 0, strict JSON-schema output for L6), judge
`jev-1.13.0` (TypeSafe Jev decision model). Full test split: 170 questions (150 answerable,
20 unanswerable). Answer metrics are over answerable questions; an abstention scores 0.
"Judge correct" = Jev p(correct) >= 0.5. "Hallucination" = Jev p(supported by the retrieved
passages) < 0.5, over all 170 questions (an abstention makes no claims). BERTScore is F1 with
`roberta-large`, no baseline rescaling (secondary metric; its range is compressed near 0.9).

| Config | judge correct | hallucination rate | EM | token F1 | BERTScore F1 | refusal (unanswerable) | false refusal (answerable) | citation validity | mean judge p(correct) | mean judge confidence |
|---|---|---|---|---|---|---|---|---|---|---|
| L4 plain prompt | 0.807 | 0.188 | 0.433 | 0.651 | 0.941 | 0.000 | 0.000 | - | 0.809 | 0.894 |
| L6a grounded JSON + citations | **0.820** | 0.029 | 0.420 | 0.637 | 0.899 | **1.000** | 0.040 | 0.984 | 0.848 | 0.910 |
| L6b + abstention gate | 0.807 | **0.024** | 0.387 | 0.616 | 0.868 | **1.000** | 0.073 | 0.986 | 0.857 | 0.904 |

What this shows:
* **The grounded prompt is what stops hallucination (H3, supported).** With the plain prompt,
  `gpt-5.4-mini` answered all 20 unanswerable questions from its own memory ("Guido van Rossum",
  "828 metres", ...) instead of saying the passages don't contain it: refusal 0/20, and 32 of
  170 answers made claims the passages do not support. The strict citation prompt refuses 20/20 and
  cuts the hallucination rate from 0.188 to 0.029 (-15.9 points, CI [-21.8, -10.6]).
* The abstention gate (L6b) adds nothing on top (H4: L6a is already at the 20/20 ceiling) and
  costs answerable questions: false refusals rise from 4.0% to 7.3%, but judged correctness stays
  within the guardrail (H4b, -1.3 points, CI [-4.0, +1.3]).
* HyDE gives the biggest retrieval gain (Recall@5 0.797 -> 0.829 overall, 0.321 -> 0.429 on hard
  questions), but with only 14 hard questions neither query-rewriting hypothesis survives the test.
* Lexical scores mislead again: L4 has the best EM, F1 and BERTScore while being the system that
  hallucinates. Reference-overlap metrics do not see unsupported claims or missed refusals.
* Citation validity is 0.98: the few misses are ids the model cited that were not in its context.
  Bracketed ids such as "[p1335]" are normalised to "p1335" before scoring.

**Judge validation** (`rag-eval validate-judge`, L6a run; details in `results/judge_validation.json`):
* Rerun consistency: 30 re-judged answers, 100% identical verdicts (kappa 1.0), mean |delta p(correct)| = 0.003.
* Position bias (pairwise A/B as a Jev choice question, both orders, 30 pairs L6a vs L4): the same
  answer wins in 83% of pairs; slot A wins 51.7% (no first-position preference).
* Length bias: Spearman rho = -0.36 between p(correct) and answer length (n = 144), also -0.36
  within answers that contain the reference (n = 93): no verbosity reward; if anything, longer
  answers get slightly lower confidence.
* **Agreement with humans (H6, supported):** on 50 hand-labelled L6a answers
  (`data/labels/human_labels_template.csv`), Cohen's kappa = 0.922 (95% bootstrap CI
  [0.706, 1.000]), raw agreement 0.98 (49 of 50).
* **Calibration against the human labels:** ECE (10 bins) 0.022, Brier 0.014 (mean judge
  p(correct) 0.842 vs a human "correct" rate of 0.86), so Jev's probabilities can be read as
  confidences on this data.
* For contrast, calibration against **lexical proxies** is poor (ECE 0.41 / Brier 0.38 vs exact
  match, 0.21 / 0.19 vs token F1 >= 0.5) because EM and F1 mark paraphrased correct answers
  wrong; the human labels show the gap is the proxy's fault, not the judge's.

Cost of the whole LLM stage: about 770 OpenAI calls (351k input / 27k output tokens, ~$0.39 at
$0.75 / $4.50 per 1M) and about 360 Jev calls (~0.4M input tokens, ~$0.02). All responses are cached
in `artifacts/llm_cache.sqlite`, so re-running costs nothing.
<!-- LLM-RESULTS-END -->

### Where the results live

All results above come from the OpenAI `gpt-5.4-mini` + TypeSafe Jev `jev-1.13.0` runs on the full test split. The files behind them are committed in this repo:

* [`results/REPORT.md`](results/REPORT.md): the generated report (retrieval, generation and judge tables, hypotheses, judge validation, failure analysis).
* [`results/hypotheses_test.json`](results/hypotheses_test.json): H1-H5 statistics (effects, bootstrap CIs, permutation p-values, Holm adjustment).
* [`results/judge_validation.json`](results/judge_validation.json): Jev judge validation (H6 human agreement, calibration, rerun consistency, position and length bias).
* [`results/runs/`](results/runs/)`<run>/`: one folder per real run on the test split. The `*__gpt-5.4-mini` folders are the OpenAI runs (L4, L5 HyDE, L5 multi-query, L6a, L6b); the `*__none` folders are the retrieval-only runs (L0-L4). Each folder holds:
  * `summary.json`: aggregate metrics for the run
  * `per_question.parquet`: per-question answers and judge verdicts (retrieval runs: per-question retrieval metrics)
  * `config.yaml`: the exact config the run used
* [`data/labels/human_labels_template.csv`](data/labels/human_labels_template.csv): the 50 hand-labelled L6a answers used for H6 and the human calibration.
* MLflow experiments on DagsHub: <https://dagshub.com/yaswantpenapaka/rag-eval-harness.mlflow>

## How to run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"            # add ".[bertscore]" for BERTScore
cp .env.example .env               # put OPENAI_API_KEY and TYPESAFE_API_KEY in .env (never commit it)

rag-eval prepare                   # download dataset, write data/golden/*.jsonl
make retrieval                     # L0-L4 retrieval metrics (no LLM)
make offline                       # whole pipeline with the deterministic FakeLLM (plumbing check)
rag-eval run -c configs/l4_parent_child.yaml -c configs/l6a_grounded.yaml -c configs/l6b_abstain.yaml
rag-eval run --retrieval-only -c configs/l5_hyde.yaml -c configs/l5_multiquery.yaml
rag-eval compare                   # H1-H5
rag-eval make-labels <run_id>      # human labelling sheet from a real run
rag-eval validate-judge <run_id> --pairwise-with <other_run_id>   # H6 + bias checks
rag-eval report                    # results/REPORT.md
```

Other entry points: `make check` (ruff, mypy, pytest), `dvc repro` (pipeline in `dvc.yaml`),
`mlflow ui --backend-store-uri sqlite:///mlflow.db`, `make api` then
`POST /runs {"config": "l3_rerank", "retrieval_only": true}` and `GET /runs/{id}`.

### LLM providers (choice recorded here)

* **Generator / query rewriter:** OpenAI `gpt-5.4-mini` (the newest "mini" model listed by
  `models.list` for this key; served snapshot `gpt-5.4-mini-2026-03-17`), temperature 0. L6 uses
  OpenAI structured output with a strict JSON schema mirroring the Pydantic `GroundedAnswer`.
  Prompts are unchanged from the Gemini runs, so plain / grounded / abstain compare like for like.
* **Judge:** TypeSafe Jev `jev-1.13.0`, a decision model. One call per answer asks two fixed-option
  questions, correctness {correct, incorrect} and faithfulness {supported, unsupported}, and
  returns a probability for each option, so every verdict carries a confidence that can be
  checked for calibration. For unanswerable questions, "correct" means the system declined.
  Using a different model family as judge also avoids a model grading its own answers.
* **Switching:** `models.llm_provider: openai | gemini` and `models.judge_provider: jev | openai | gemini`
  in the config YAML, or `RAG_EVAL_LLM_PROVIDER` / `RAG_EVAL_JUDGE_PROVIDER`; models via
  `OPENAI_MODEL`, `GEMINI_MODEL` or `RAG_EVAL_LLM_MODEL`. Gemini remains supported.
* **Cost guard:** token usage from every response is logged per run (`llm_usage` in
  `summary.json`, also stored in the cache) and a run stops if its estimated spend passes
  `RAG_EVAL_MAX_COST_USD` (default $10). Responses are cached in SQLite keyed by provider, model
  and request, so an interrupted run resumes for free.

## Experiment tracking and data versioning (DagsHub)

The same DagsHub setup as CineIQ: DVC stores the pipeline data, MLflow stores every run.

* DagsHub repo (mirror of this GitHub repo): <https://dagshub.com/yaswantpenapaka/rag-eval-harness>
* MLflow experiments: <https://dagshub.com/yaswantpenapaka/rag-eval-harness.mlflow>
  (experiment `rag-eval-harness`)
* DVC pipeline and data: <https://dagshub.com/yaswantpenapaka/rag-eval-harness> (Data tab shows
  the DVC-tracked `data/raw` and `results/runs/*`; the pipeline is defined in `dvc.yaml`,
  locked in `dvc.lock`)

`dvc.yaml` stages: `prepare`, `retrieval` (L0-L4), `llm`, `report`. The lock file covers
`prepare`, `retrieval` and `report`; the `llm` stage is left unlocked until the planned rerun
(OpenAI generation, Jev judging).

```bash
# DVC remote (credentials stay in .dvc/config.local, which git ignores)
dvc remote add -d origin https://dagshub.com/yaswantpenapaka/rag-eval-harness.dvc
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <dagshub-username>
dvc remote modify origin --local password <dagshub-token>
dvc pull        # fetch data/raw and retrieval run outputs
dvc push        # upload new outputs
```

To log new runs to DagsHub instead of the local `mlflow.db`, set these in `.env`
(see `.env.example`):

```bash
RAG_EVAL_MLFLOW_URI=https://dagshub.com/yaswantpenapaka/rag-eval-harness.mlflow
MLFLOW_TRACKING_USERNAME=<dagshub-username>
MLFLOW_TRACKING_PASSWORD=<dagshub-token>
```

`scripts/migrate_mlflow_to_dagshub.py` copies runs from the local `mlflow.db` to DagsHub
(idempotent via a `source_run_id` tag). Gemini generation/judge runs are copied with the tag
`status=archived_gemini`.

## Repository layout

```text
configs/            one YAML per ladder level (the only thing that differs between levels)
data/               unanswerable.yaml (authored), golden/ splits (committed), raw/ (DVC, ignored)
data/labels/        human_labels_template.csv (50 hand-labelled L6a answers)
docs/               architecture, experiment design, metrics, labelling guide
src/rag_eval/       config, data, chunking, retrieval, llm, generation, metrics, judge, stats,
                    reports, runner, storage, tracking, cli, api
tests/              unit tests (chunking, RRF, metrics, stats, schema, cache) + offline end-to-end
results/            REPORT.md, hypotheses_test.json, judge_validation.json (committed); results.db (ignored)
results/runs/       real test-split runs: *__gpt-5.4-mini (OpenAI + Jev) and *__none (retrieval only),
                    each with config.yaml, summary.json, per_question.parquet (committed); *__mock ignored
results/archive/    gemini_llm_subset/ (earlier Gemini runs on an 80-question subset, superseded)
```

## Archived runs

Earlier Gemini generation/judge runs on an 80-question subset (`llm_subset`) are kept for reference in [`results/archive/gemini_llm_subset/`](results/archive/gemini_llm_subset/). They are superseded by the OpenAI `gpt-5.4-mini` + Jev runs on the full test split reported above.

## Limitations

* **Mostly single-hop questions.** rag-mini-wikipedia is factoid QA; multi-hop and long-form
  behaviour is not measured. Step-back prompting and metadata filtering were skipped for this
  reason (no multi-hop questions, no metadata).
* **Proxy relevance labels.** Relevance = passage contains the normalised answer string
  (DPR-style). Questions with yes/no or very common answers are excluded to keep this meaningful.
* **Small subsets.** 20 unanswerable and 14 hard questions give wide CIs; they are reported, not hidden.
* **Human labels are a sample.** H6 and the human calibration use 50 labelled L6a answers from
  one labeller, so the kappa CI is wide ([0.706, 1.000]) and other configs are not hand-checked.
* **LLM judge risk.** Jev is a different model family from the generator (no self-grading), and
  H6 (human kappa), calibration, length bias, position bias and rerun consistency quantify how far to trust it.

## Data and licence

Dataset: [rag-datasets/rag-mini-wikipedia](https://huggingface.co/datasets/rag-datasets/rag-mini-wikipedia),
CC BY 3.0 (derived from the CMU/Smith et al. question-answer dataset). The 30 unanswerable
questions in `data/unanswerable.yaml` are authored by this project. Code: MIT (see LICENSE).
