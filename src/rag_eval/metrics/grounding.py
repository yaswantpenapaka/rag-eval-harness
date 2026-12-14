"""Non-LLM grounding checks for cited answers and abstention bookkeeping."""

from __future__ import annotations

from rag_eval.metrics.answer import normalize_answer


def citation_validity(citations: list[str], context_ids: list[str]) -> float | None:
    """Share of cited ids that were actually shown to the model (catches invented ids)."""
    if not citations:
        return None
    shown = set(context_ids)
    return sum(c in shown for c in citations) / len(citations)


def citation_support(answer: str, citations: list[str], contexts: dict[str, str]) -> float | None:
    """Token-overlap support: fraction of the answer's content tokens found in the cited
    context text. Cheap lexical proxy; the LLM judge's claim check is the main signal."""
    toks = [t for t in normalize_answer(answer).split() if len(t) > 2]
    if not toks or not citations:
        return None
    cited_text = " ".join(normalize_answer(contexts.get(c, "")) for c in citations).split()
    vocab = set(cited_text)
    return sum(t in vocab for t in toks) / len(toks)
