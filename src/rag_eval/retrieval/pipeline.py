"""The configurable retriever: one class covers every ladder level via config flags."""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_eval.chunking import Chunk
from rag_eval.config import RetrievalConfig
from rag_eval.generation import prompts
from rag_eval.llm.base import LLMClient, LLMRequest
from rag_eval.retrieval.bm25 import BM25Index
from rag_eval.retrieval.dense import DenseIndex
from rag_eval.retrieval.encoders import Reranker
from rag_eval.retrieval.fusion import reciprocal_rank_fusion


@dataclass
class RetrievalResult:
    chunk_ids: list[str]  # final chunk ranking
    passage_ids: list[int]  # unique parent passages in ranked order (used for metrics)
    top_score: float | None  # best reranker score; drives the abstention gate
    queries: list[str] = field(default_factory=list)  # queries actually issued


class Retriever:
    def __init__(
        self,
        cfg: RetrievalConfig,
        chunks: list[Chunk],
        passages: dict[int, str],
        *,
        dense: DenseIndex | None = None,
        bm25: BM25Index | None = None,
        reranker: Reranker | None = None,
        llm: LLMClient | None = None,
        parent_context: bool = False,
    ) -> None:
        self.cfg = cfg
        self.by_id = {c.chunk_id: c for c in chunks}
        self.passages = passages
        self.dense, self.bm25, self.reranker, self.llm = dense, bm25, reranker, llm
        self.parent_context = parent_context
        if cfg.mode in ("dense", "hybrid") and dense is None:
            raise ValueError("dense index required")
        if cfg.mode in ("bm25", "hybrid") and bm25 is None:
            raise ValueError("bm25 index required")
        if cfg.rerank and reranker is None:
            raise ValueError("reranker required")
        if cfg.query_transform != "none" and llm is None:
            raise ValueError("an LLM is required for query transformation")

    # -- first stage -------------------------------------------------------
    def _first_stage(self, query: str, dense_text: str | None = None) -> list[str]:
        """Ranked chunk ids for one query. `dense_text` (HyDE) replaces the query
        on the dense side only; BM25 keeps the user's words."""
        n = self.cfg.candidates
        lists: list[list[str]] = []
        if self.cfg.mode in ("dense", "hybrid"):
            assert self.dense is not None
            hits = (
                self.dense.search_text_as_document(dense_text, n)
                if dense_text
                else self.dense.search(query, n)
            )
            lists.append([cid for cid, _ in hits])
        if self.cfg.mode in ("bm25", "hybrid"):
            assert self.bm25 is not None
            lists.append([cid for cid, _ in self.bm25.search(query, n)])
        if len(lists) == 1:
            return lists[0]
        return [cid for cid, _ in reciprocal_rank_fusion(lists, k=self.cfg.rrf_k)]

    def _llm(self, task: str, prompt: str) -> str:
        assert self.llm is not None
        return self.llm.generate(LLMRequest(task=task, prompt=prompt))

    # -- full pipeline -------------------------------------------------------
    def retrieve(self, question: str) -> RetrievalResult:
        queries = [question]
        if self.cfg.query_transform == "hyde":
            fake_doc = self._llm("hyde", prompts.HYDE_TEMPLATE.format(question=question))
            ranking = self._first_stage(question, dense_text=fake_doc)
            queries.append(fake_doc)
        elif self.cfg.query_transform == "multi_query":
            raw = self._llm(
                "multi_query",
                prompts.MULTI_QUERY_TEMPLATE.format(n=self.cfg.n_queries, question=question),
            )
            rewrites = [ln.strip(" -*\t") for ln in raw.splitlines() if ln.strip()]
            queries += rewrites[: self.cfg.n_queries]
            ranking = [
                cid
                for cid, _ in reciprocal_rank_fusion(
                    [self._first_stage(q) for q in queries], k=self.cfg.rrf_k
                )
            ]
        else:
            ranking = self._first_stage(question)

        top_score: float | None = None
        if self.cfg.rerank:
            assert self.reranker is not None
            head, tail = ranking[: self.cfg.rerank_top_n], ranking[self.cfg.rerank_top_n :]
            # Always rerank against the ORIGINAL question: rewrites help recall, but the
            # final relevance judgement should be about what the user asked.
            scores = self.reranker.score(question, [self.by_id[c].text for c in head])
            order = sorted(range(len(head)), key=lambda i: -scores[i])
            ranking = [head[i] for i in order] + tail
            top_score = scores[order[0]] if order else None

        passage_ids: list[int] = []
        for cid in ranking:
            pid = self.by_id[cid].parent_id
            if pid not in passage_ids:
                passage_ids.append(pid)
        return RetrievalResult(ranking, passage_ids, top_score, queries)

    def contexts(self, result: RetrievalResult) -> list[prompts.Context]:
        """What the LLM sees: top chunks, or (parent-child) their whole parent passages."""
        k = self.cfg.context_k
        if self.parent_context:
            return [(f"p{pid}", self.passages[pid]) for pid in result.passage_ids[:k]]
        return [(cid, self.by_id[cid].text) for cid in result.chunk_ids[:k]]
