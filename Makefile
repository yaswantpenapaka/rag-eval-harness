# Common tasks. Run "make help" to list them.
PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin
LADDER_RETRIEVAL := configs/l0_dense.yaml configs/l1_bm25.yaml configs/l2_hybrid.yaml configs/l3_rerank.yaml configs/l4_parent_child.yaml
LLM_GEN := configs/l4_parent_child.yaml configs/l6a_grounded.yaml configs/l6b_abstain.yaml
LLM_RETRIEVAL := configs/l5_hyde.yaml configs/l5_multiquery.yaml

.PHONY: help install lint format typecheck test check prepare retrieval llm offline compare report labels api

help:  ## List targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install:  ## Create venv and install with dev extras
	$(PY) -m venv $(VENV) && $(BIN)/pip install -U pip && $(BIN)/pip install -e ".[dev]"

lint:  ## Ruff lint + format check
	$(BIN)/ruff check . && $(BIN)/ruff format --check .

format:  ## Auto-format
	$(BIN)/ruff check --fix . && $(BIN)/ruff format .

typecheck:  ## Mypy
	$(BIN)/mypy src

test:  ## Unit + end-to-end tests (offline, no downloads)
	RAG_EVAL_OFFLINE=1 $(BIN)/pytest

check: lint typecheck test  ## Everything CI runs

prepare:  ## Download dataset, build golden splits
	$(BIN)/rag-eval prepare

retrieval:  ## L0-L4 retrieval metrics (no LLM needed)
	$(BIN)/rag-eval run --retrieval-only $(addprefix -c ,$(LADDER_RETRIEVAL))

llm:  ## Generation + judge (L4, L6a, L6b) and LLM query rewriting (L5); needs OPENAI_API_KEY + TYPESAFE_API_KEY
	$(BIN)/rag-eval run $(addprefix -c ,$(LLM_GEN)) && $(BIN)/rag-eval run --retrieval-only $(addprefix -c ,$(LLM_RETRIEVAL))

offline:  ## Whole pipeline with the deterministic FakeLLM (plumbing check, not results)
	$(BIN)/rag-eval run --offline $(addprefix -c ,$(LLM_GEN) $(LLM_RETRIEVAL))

compare:  ## Hypothesis tests (bootstrap CI, permutation p, Holm)
	$(BIN)/rag-eval compare

report:  ## results/REPORT.md
	$(BIN)/rag-eval report

labels:  ## Human-labelling sheet from the real L6a run
	$(BIN)/rag-eval make-labels l6a_grounded__test__$$($(BIN)/python -c "from rag_eval.config import get_settings as g, load_config as l; print(g().resolve_llm(l('configs/l6a_grounded.yaml'))[1])")

api:  ## Serve the FastAPI app on :8000
	$(BIN)/uvicorn rag_eval.api.app:app --reload
