"""SQLite response cache keyed by a hash of (provider, model, request).

Why: API calls cost money/quota and runs must be resumable and reproducible. A
re-run with an unchanged prompt costs nothing and returns the identical text.
Token usage of the original call is stored next to the response, so the total
spend of a set of runs can be read back from the cache.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import asdict
from pathlib import Path

from rag_eval.llm.base import LLMClient, LLMRequest, Usage, UsageReportingLLM


class CachedLLM:
    def __init__(self, inner: LLMClient, path: str | Path) -> None:
        self.inner = inner
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False + a lock: the FastAPI app may call from worker threads.
        # timeout: several run processes may share one cache file.
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._lock = threading.Lock()
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, model TEXT, task TEXT,"
            " response TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(llm_cache)")}
        for col in ("provider TEXT", "input_tokens INTEGER", "output_tokens INTEGER"):
            if col.split()[0] not in cols:
                try:
                    self._conn.execute(f"ALTER TABLE llm_cache ADD COLUMN {col}")
                except sqlite3.OperationalError as exc:  # another process added it first
                    if "duplicate column" not in str(exc):
                        raise
        self._conn.commit()
        self.hits = 0
        self.misses = 0

    @property
    def model_id(self) -> str:
        return self.inner.model_id

    @property
    def provider(self) -> str:
        return str(getattr(self.inner, "provider", "") or "")

    @staticmethod
    def key(model: str, request: LLMRequest, provider: str = "") -> str:
        payload = json.dumps(
            {"provider": provider, "model": model, **asdict(request)}, sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def generate(self, request: LLMRequest) -> str:
        k = self.key(self.inner.model_id, request, self.provider)
        with self._lock:
            row = self._conn.execute("SELECT response FROM llm_cache WHERE key=?", (k,)).fetchone()
        if row is not None:
            self.hits += 1
            return str(row[0])
        self.misses += 1
        usage = Usage()
        if isinstance(self.inner, UsageReportingLLM):  # outside the lock: network call
            text, usage = self.inner.generate_with_usage(request)
        else:
            text = self.inner.generate(request)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, model, task, response, provider,"
                " input_tokens, output_tokens) VALUES (?,?,?,?,?,?,?)",
                (
                    k,
                    self.inner.model_id,
                    request.task,
                    text,
                    self.provider,
                    usage.input_tokens,
                    usage.output_tokens,
                ),
            )
            self._conn.commit()
        return text
