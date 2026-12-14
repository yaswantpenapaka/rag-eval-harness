"""Reference-based answer metrics.

Implemented by hand (EM/F1 follow the SQuAD evaluation script, ROUGE-L is LCS
F-measure) to keep them transparent and dependency-free. BERTScore is optional
because it pulls a large model; install the [bertscore] extra to enable it.
"""

from __future__ import annotations

import re
import string
from collections import Counter

import numpy as np

from rag_eval.retrieval.encoders import Embedder

_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize_answer(s: str) -> str:
    """SQuAD normalisation: lowercase, drop punctuation and articles, squash whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, ref: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(ref))


def contains_reference(pred: str, ref: str) -> float:
    """Normalised reference appears inside the prediction. Long-form answers rarely
    match exactly, so this lenient variant is reported next to EM."""
    r = normalize_answer(ref)
    return float(bool(r) and f" {r} " in f" {normalize_answer(pred)} ")


def token_f1(pred: str, ref: str) -> float:
    p, r = normalize_answer(pred).split(), normalize_answer(ref).split()
    if not p or not r:
        return float(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def _lcs_len(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 on normalised tokens."""
    p, r = normalize_answer(pred).split(), normalize_answer(ref).split()
    if not p or not r:
        return 0.0
    lcs = _lcs_len(p, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def embedding_cosine(preds: list[str], refs: list[str], embedder: Embedder) -> list[float]:
    """Cosine similarity of normalised sentence embeddings (batched)."""
    if not preds:
        return []
    a, b = embedder.encode(preds), embedder.encode(refs)
    return [float(x) for x in np.sum(a * b, axis=1)]


def bertscore_f1(preds: list[str], refs: list[str]) -> list[float] | None:
    """BERTScore F1, or None if the optional dependency is missing."""
    try:
        from bert_score import score
    except ImportError:
        return None
    _, _, f1 = score(preds, refs, lang="en", verbose=False)
    return [float(x) for x in f1]
