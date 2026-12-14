"""FastAPI service: POST /runs starts an evaluation in the background, GET /runs/{id} polls it.

Job state is kept in memory (single-process demo service); finished runs are
also persisted by the normal storage layer (Parquet + SQLite), so results
survive a restart even though job ids do not.
"""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from rag_eval.config import get_settings, load_config

CONFIG_DIR = Path("configs")

app = FastAPI(title="RAG Eval Harness", version="0.1.0")
_jobs: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


class RunRequest(BaseModel):
    config: str  # name of a YAML in configs/, e.g. "l3_rerank"
    split: Literal["validation", "test"] = "test"
    retrieval_only: bool = False
    judge: bool = True
    offline: bool | None = None  # None -> follow RAG_EVAL_OFFLINE / key availability


class RunStatus(BaseModel):
    job_id: str
    status: Literal["queued", "running", "finished", "failed"]
    config: str
    summary: dict[str, Any] | None = None
    error: str | None = None


def _execute(job_id: str, req: RunRequest) -> None:
    from rag_eval.cli import execute_run  # lazy: keeps app start-up (and /health) fast

    with _lock:
        _jobs[job_id]["status"] = "running"
    try:
        settings = get_settings()
        if req.offline is not None:
            settings.offline = req.offline
        cfg = load_config(CONFIG_DIR / f"{req.config}.yaml")
        summary = execute_run(cfg, settings, req.split, req.retrieval_only, req.judge)
        with _lock:
            _jobs[job_id].update(status="finished", summary=summary)
    except Exception as exc:  # surface any failure to the poller instead of losing it
        with _lock:
            _jobs[job_id].update(status="failed", error=str(exc))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/runs", response_model=RunStatus, status_code=202)
def create_run(req: RunRequest, background: BackgroundTasks) -> RunStatus:
    if not (CONFIG_DIR / f"{req.config}.yaml").exists():
        raise HTTPException(404, f"unknown config {req.config!r}")
    job_id = uuid.uuid4().hex[:12]
    with _lock:
        _jobs[job_id] = {"job_id": job_id, "status": "queued", "config": req.config}
    background.add_task(_execute, job_id, req)
    return RunStatus(**_jobs[job_id])


@app.get("/runs/{job_id}", response_model=RunStatus)
def get_run(job_id: str) -> RunStatus:
    with _lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "run not found")
    return RunStatus(**job)
