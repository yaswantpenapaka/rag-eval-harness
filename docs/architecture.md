# Architecture

The harness has two halves: a **system under test** (an advanced RAG pipeline whose
behaviour is set by one YAML file per ladder level) and an **evaluation layer** that
scores every question and compares configs with paired statistics.

```mermaid
flowchart LR
    subgraph Data
        HF[(rag-mini-wikipedia<br/>3,200 passages, 918 QA)] --> GOLD[golden.py<br/>answer-containment labels<br/>seeded val/test split]
        UQ[unanswerable.yaml<br/>authored, verified absent] --> GOLD
    end
    subgraph SUT["System under test (configs/*.yaml)"]
        Q[question] --> QT{query transform<br/>none / HyDE / multi-query}
        QT --> BM25[BM25] & DENSE[FAISS dense<br/>bge-small]
        BM25 & DENSE --> RRF[RRF fusion]
        RRF --> RR[cross-encoder rerank<br/>top-20]
        RR --> GATE{abstention gate<br/>top score < t?}
        GATE -- no --> GEN[Generator<br/>plain or grounded JSON]
        GATE -- yes --> ABS[abstain]
    end
    subgraph LLM
        GEN --> IF[[LLMClient Protocol]]
        IF --> OAI[OpenAIClient] & GEM[GeminiClient] & JEV[JevClient] & FAKE[FakeLLM]
        IF -.-> CACHE[(SQLite cache)]
    end
    subgraph Eval
        GOLD --> RUN[runner.py]
        RUN --> RM[retrieval metrics] & AM[answer metrics] & J[LLM judge]
        RM & AM & J --> STORE[(Parquet + SQLite<br/>+ MLflow)]
        STORE --> HYP[hypotheses.py<br/>bootstrap CI, permutation p, Holm]
        STORE --> DIAG[failure + misleading-metric reports]
        J --> JV[judge validation<br/>kappa, length/position bias, reruns]
    end
```

## Package layout

| Module | Responsibility |
|---|---|
| `config.py` | Pydantic experiment config (YAML) and env settings (`.env`, `RAG_EVAL_*`) |
| `data/` | dataset download, golden-set construction, splits |
| `chunking.py` | fixed-size word windows; parent ids for parent-child |
| `retrieval/` | encoders (Protocols + sentence-transformers), FAISS, BM25, RRF, configurable `Retriever` |
| `llm/` | `LLMClient` Protocol, `OpenAIClient` (default generator), `GeminiClient` (optional), `JevClient` (TypeSafe decision model, judge), `FakeLLM`, `CachedLLM` (keyed by provider+model, stores token usage), usage ledger + spend guard |
| `generation/` | prompts, Pydantic `GroundedAnswer` schema, `Generator` |
| `metrics/` | retrieval, answer-correctness and grounding metrics |
| `judge/` | rubric + claim-support judge, pairwise judge, judge validation |
| `stats/` | paired bootstrap, permutation test, Holm, Cohen's kappa (numpy, from scratch) |
| `reports/` | hypothesis registry, failure/misleading-metric analysis, Markdown report |
| `runner.py` / `components.py` / `storage.py` / `tracking.py` | orchestration, model memoisation, persistence, MLflow |
| `cli.py` / `api/app.py` | Typer CLI and FastAPI service |

## Design choices worth defending

* **One retriever class, many configs.** Ladder levels differ only in YAML, so a diff of two
  configs is exactly the change being measured.
* **Protocols at the seams** (`Embedder`, `Reranker`, `LLMClient`). Tests inject tiny fakes,
  so the full pipeline is tested in under a minute without network or GPU.
* **Passage-level retrieval evaluation.** Chunks map back to their parent passage, so chunking
  strategies are compared on the same relevance labels.
* **Exact FAISS index.** With ~10k chunks, exact search is fast and removes ANN error as a confound.
* **Deterministic, cached LLM calls.** Temperature 0 plus a prompt-hash cache make runs
  reproducible and resumable under free-tier quotas. A `salt` field deliberately bypasses the
  cache when we *want* a fresh sample (judge rerun consistency).
* **Mock runs can't masquerade as results.** Run ids end in `__mock`, reports list them
  separately, and LLM-dependent hypotheses refuse to use them.
