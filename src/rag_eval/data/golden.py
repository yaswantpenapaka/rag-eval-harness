"""Build the golden evaluation set: deterministic sample + split, plus authored unanswerables.

Relevance labels. The dataset has no question->passage mapping, so we use the
standard *answer-containment* proxy (as in DPR): a passage is relevant if it
contains the normalised reference answer as a whole phrase. To keep that proxy
meaningful we only keep questions whose answer:
  * is not yes/no (yes/no answers appear everywhere and say nothing about retrieval),
  * is at least 3 characters long, and
  * occurs in 1..MAX_RELEVANT passages (very common strings like years are ambiguous).

"Hard" questions (for H5) are flagged by properties of the question itself, not by
any system's behaviour, to avoid selection bias:
  * vague: contains an unresolved pronoun (e.g. "When did *he* die?"), or
  * paraphrased: < 50% of the question's content words appear in its best relevant passage.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

MAX_RELEVANT = 5
PRONOUN_RE = re.compile(r"\b(he|she|his|her|him|it|its|they|their|them)\b", re.IGNORECASE)
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "with",
        "and",
        "or",
        "is",
        "was",
        "were",
        "are",
        "be",
        "been",
        "did",
        "do",
        "does",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "many",
        "much",
    ]
)


@dataclass
class GoldenItem:
    """One evaluation question."""

    qid: str
    question: str
    reference: str
    answerable: bool
    relevant_ids: list[int] = field(default_factory=list)
    hard: bool = False
    source: str = "rag-mini-wikipedia"  # or "authored" for our unanswerable questions


def norm_text(s: str) -> str:
    """Lowercase, strip punctuation, collapse spaces, pad with spaces for phrase matching."""
    return " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip() + " "


def content_words(s: str) -> set[str]:
    return {w for w in norm_text(s).split() if w not in STOPWORDS}


def relevant_passages(answer: str, norm_passages: dict[int, str]) -> list[int]:
    needle = " " + norm_text(answer).strip() + " "
    return [pid for pid, p in norm_passages.items() if needle in p]


def is_hard(question: str, relevant_texts: list[str]) -> bool:
    if PRONOUN_RE.search(question):
        return True
    q = content_words(question)
    if not q or not relevant_texts:
        return False
    best = max(len(q & content_words(t)) / len(q) for t in relevant_texts)
    return best < 0.5


def build_golden(
    corpus: dict[int, str],
    qa: pd.DataFrame,
    unanswerable_path: Path,
    n_test: int = 150,
    n_val: int = 50,
    seed: int = 13,
) -> dict[str, list[GoldenItem]]:
    """Return {"validation": [...], "test": [...]} with a fixed-seed sample."""
    norm_passages = {pid: norm_text(t) for pid, t in corpus.items()}
    pool: list[GoldenItem] = []
    seen: set[str] = set()
    for row in qa.sort_values("id").itertuples():
        question, answer = str(row.question).strip(), str(row.answer).strip()
        ans_norm = norm_text(answer).strip()
        if ans_norm in {"yes", "no"} or len(ans_norm) < 3 or question.lower() in seen:
            continue
        rel = relevant_passages(answer, norm_passages)
        if not 1 <= len(rel) <= MAX_RELEVANT:
            continue
        seen.add(question.lower())
        hard = is_hard(question, [corpus[i] for i in rel])
        pool.append(GoldenItem(f"q{row.id}", question, answer, True, rel, hard))

    if len(pool) < n_test + n_val:
        raise ValueError(f"only {len(pool)} eligible questions, need {n_test + n_val}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    val = [pool[i] for i in order[:n_val]]
    test = [pool[i] for i in order[n_val : n_val + n_test]]

    unans = load_unanswerable(unanswerable_path, corpus)
    n_unans_val = len(unans) // 3  # one third for threshold tuning, rest held out
    shuffled = [unans[i] for i in rng.permutation(len(unans))]
    return {"validation": val + shuffled[:n_unans_val], "test": test + shuffled[n_unans_val:]}


def llm_subset(test: list[GoldenItem], n_answerable: int = 60, seed: int = 7) -> list[GoldenItem]:
    """Fixed, seeded subset of the test split for the (quota-limited) LLM stage.

    Contains every hard answerable question (so H5 keeps all of its few cases),
    random other answerable questions up to n_answerable, and all unanswerable ones.
    Every LLM config runs on exactly these questions, so comparisons stay paired.
    """
    hard = [it for it in test if it.answerable and it.hard]
    easy = [it for it in test if it.answerable and not it.hard]
    unans = [it for it in test if not it.answerable]
    rng = np.random.default_rng(seed)
    n_easy = max(n_answerable - len(hard), 0)
    picked = [easy[i] for i in sorted(rng.choice(len(easy), size=n_easy, replace=False))]
    return hard + picked + unans


def load_unanswerable(path: Path, corpus: dict[int, str]) -> list[GoldenItem]:
    """Load our hand-written unanswerable questions and *verify* their entity is absent.

    Each entry names a key `entity`; if any passage mentions it, the question might be
    answerable and the build fails loudly instead of silently mislabelling it.
    """
    with open(path, encoding="utf-8") as fh:
        entries = yaml.safe_load(fh)["questions"]
    norm_passages = [norm_text(t) for t in corpus.values()]
    items = []
    for e in entries:
        needle = " " + norm_text(e["entity"]).strip() + " "
        if any(needle in p for p in norm_passages):
            raise ValueError(f"unanswerable entity {e['entity']!r} appears in the corpus")
        items.append(GoldenItem(e["id"], e["question"], "", False, [], False, source="authored"))
    return items


def save_split(items: list[GoldenItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")


def load_split(path: Path) -> list[GoldenItem]:
    with open(path, encoding="utf-8") as fh:
        return [GoldenItem(**json.loads(line)) for line in fh if line.strip()]
