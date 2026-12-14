"""All prompt templates in one place, so a prompt change is one reviewable diff.

Context blocks are rendered as "[id] text" lines; the ids are what grounded
answers cite and what the citation-support metric checks.
"""

from __future__ import annotations

Context = tuple[str, str]  # (context id, text)


def render_contexts(contexts: list[Context]) -> str:
    return "\n".join(f"[{cid}] {' '.join(text.split())}" for cid, text in contexts)


PLAIN_SYSTEM = "You are a helpful assistant that answers questions about Wikipedia articles."

PLAIN_TEMPLATE = """Use the context to answer the question. Answer in one short sentence or phrase.

Context:
{contexts}

Question: {question}
Answer:"""

GROUNDED_SYSTEM = "You answer strictly from the provided context. You never use outside knowledge."

GROUNDED_TEMPLATE = """Answer the question using ONLY the context below.
Rules:
- Every fact in the answer must be supported by the cited context ids.
- "citations" must list the ids (exactly as written in brackets) that support the answer.
- If the context does not contain the answer, set "abstain" to true, "answer" to "" and
  "citations" to [].
- Keep "answer" to one short sentence or phrase.
Return JSON: {{"answer": string, "citations": [string], "abstain": boolean}}

Context:
{contexts}

Question: {question}"""

HYDE_TEMPLATE = """Write a short encyclopedic passage (2-3 sentences) answering the question.
It is fine to guess; the passage is only used to search for real documents.

Question: {question}
Passage:"""

MULTI_QUERY_TEMPLATE = """Rewrite the question in {n} different ways to help a search engine find
the answer. Make implicit subjects explicit where possible. One rewrite per line, no numbering.

Question: {question}"""

JUDGE_SYSTEM = "You are a strict, fair evaluator of question-answering systems."

JUDGE_TEMPLATE = """Evaluate the system answer.

1. Split the system answer into atomic factual claims. For each claim decide whether it is
   supported by the CONTEXT (not by your own knowledge).
2. correctness (1-5): does the answer convey the same information as the REFERENCE?
   5 = fully correct, 3 = partially correct, 1 = wrong or missing.
3. faithfulness (1-5): is everything in the answer supported by the CONTEXT?
   5 = fully supported, 3 = partly supported, 1 = mostly unsupported.
Judge meaning, not wording or length.

Context:
{contexts}

Question: {question}
Reference answer: {reference}
System answer: {answer}

Return JSON: {{"claims": [{{"claim": string, "supported": boolean}}],
"correctness": integer, "faithfulness": integer, "rationale": string}}"""

PAIRWISE_TEMPLATE = """Two answers to the same question are shown. Using the reference answer,
decide which answer is better (more correct; then more concise). Judge meaning, not length.

Question: {question}
Reference answer: {reference}
Answer A: {answer_a}
Answer B: {answer_b}

Return JSON: {{"winner": "A" or "B", "rationale": string}}"""
