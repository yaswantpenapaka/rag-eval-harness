"""SQLite response cache keyed by a hash of (model, request).

Why: free-tier quotas are small and runs must be resumable and reproducible. A
re-run with an unchanged prompt costs nothing and returns the identical text.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import asdict
from pathlib import Path

from rag_eval.llm.base import LLMClient, LLMRequest


class CachedLLM:
    def __init__(self, inner: LLMClient, path: str | Path) -> None:
        self.inner = inner
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False + a lock: the FastAPI app may call from worker threads.
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, model TEXT, task TEXT,"
            " response TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    @property
    def model_id(self) -> str:
        return self.inner.model_id

    @staticmethod
    def key(model: str, request: LLMRequest) -> str:
        payload = json.dumps({"model": model, **asdict(request)}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def generate(self, request: LLMRequest) -> str:
        k = self.key(self.inner.model_id, request)
        with self._lock:
            row = self._conn.execute("SELECT response FROM llm_cache WHERE key=?", (k,)).fetchone()
        if row is not None:
            self.hits += 1
            return str(row[0])
        self.misses += 1
        text = self.inner.generate(request)  # outside the lock: network call
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, model, task, response) VALUES (?,?,?,?)",
                (k, self.inner.model_id, request.task, text),
            )
            self._conn.commit()
        return text
