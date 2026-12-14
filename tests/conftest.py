"""Shared fixtures: a tiny in-memory corpus and fake encoders (no downloads, no network)."""

from __future__ import annotations

import pytest

from rag_eval.data.golden import GoldenItem

CORPUS = {
    0: "Uruguay is a country in South America. Its capital is Montevideo.",
    1: "Montevideo was founded by the Spanish in the early 18th century as a military stronghold.",
    2: "The kangaroo is a marsupial found in Australia. Kangaroos move by hopping.",
    3: "Abraham Lincoln was the sixteenth President of the United States.",
    4: "Lincoln was assassinated in 1865 by John Wilkes Booth at Ford's Theatre.",
    5: "Avogadro's number is named after the Italian scientist Amedeo Avogadro.",
}


@pytest.fixture
def corpus() -> dict[int, str]:
    return dict(CORPUS)


@pytest.fixture
def golden() -> list[GoldenItem]:
    return [
        GoldenItem("q1", "What is the capital of Uruguay?", "Montevideo", True, [0, 1]),
        GoldenItem("q2", "Who assassinated Lincoln?", "John Wilkes Booth", True, [4], hard=True),
        GoldenItem("q3", "Where are kangaroos found?", "Australia", True, [2]),
        GoldenItem("q4", "Who is Avogadro's number named after?", "Amedeo Avogadro", True, [5]),
        GoldenItem("u1", "Who founded Zerodha?", "", False, [], source="authored"),
        GoldenItem("u2", "How tall is the Burj Khalifa?", "", False, [], source="authored"),
    ]
