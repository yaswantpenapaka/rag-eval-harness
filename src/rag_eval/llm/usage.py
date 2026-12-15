"""Process-wide token / cost ledger with a spend guard.

Prices are USD per 1M tokens, from the providers' public price pages (Dec 2026):
gpt-5.4-mini $0.75 in / $4.50 out; TypeSafe Jev bills input tokens only
($0.042 per 1M). Unknown models are counted but costed at 0 and flagged.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from rag_eval.llm.base import Usage

log = logging.getLogger(__name__)

PRICES_PER_M: dict[str, tuple[float, float]] = {
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
    "jev-1.13.0": (0.042, 0.0),
}


class BudgetExceededError(RuntimeError):
    """Estimated spend in this process passed the configured cap: stop the run."""


def price_for(model: str) -> tuple[float, float] | None:
    for name, price in PRICES_PER_M.items():
        if model == name or model.startswith(name + "-"):  # dated snapshots
            return price
    return None


def estimate_cost(model: str, usage: Usage) -> float:
    price = price_for(model)
    if price is None:
        return 0.0
    return ((usage.input_tokens or 0) * price[0] + (usage.output_tokens or 0) * price[1]) / 1e6


@dataclass
class _Line:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class UsageLedger:
    max_cost_usd: float = 10.0
    lines: dict[str, _Line] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, provider: str, model: str, usage: Usage) -> None:
        cost = estimate_cost(model, usage)
        with self._lock:
            line = self.lines.setdefault(f"{provider}:{model}", _Line())
            line.calls += 1
            line.input_tokens += usage.input_tokens or 0
            line.output_tokens += usage.output_tokens or 0
            line.cost_usd += cost
            total = sum(x.cost_usd for x in self.lines.values())
        if price_for(model) is None:
            log.warning("no price for %s; its cost is counted as 0", model)
        if total > self.max_cost_usd:
            raise BudgetExceededError(
                f"estimated spend ${total:.2f} passed the cap ${self.max_cost_usd:.2f}"
                " (RAG_EVAL_MAX_COST_USD); cached calls are kept"
            )

    @property
    def total_cost(self) -> float:
        with self._lock:
            return sum(x.cost_usd for x in self.lines.values())

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {k: vars(v).copy() for k, v in self.lines.items()}


LEDGER = UsageLedger()


def usage_delta(
    before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Per provider:model usage between two snapshots (for one run's summary)."""
    out: dict[str, dict[str, Any]] = {}
    for key, line in after.items():
        prev = before.get(key, {})
        d = {k: line[k] - prev.get(k, 0) for k in line}
        if d["calls"]:
            out[key] = d
    return out
