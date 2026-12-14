"""LLM clients behind one small interface (real Gemini, deterministic fake, disk cache)."""

from rag_eval.llm.base import LLMClient, LLMRequest
from rag_eval.llm.cache import CachedLLM
from rag_eval.llm.fake import FakeLLM

__all__ = ["CachedLLM", "FakeLLM", "LLMClient", "LLMRequest", "build_llm"]


def build_llm(
    model: str,
    *,
    fake: bool,
    api_key: str | None = None,
    cache_path: str | None = None,
    rpm: int = 8,
) -> LLMClient:
    """Factory used by the CLI/API: pick fake vs Gemini and wrap it in the disk cache."""
    client: LLMClient
    if fake:
        client = FakeLLM()
    else:
        from rag_eval.llm.gemini import GeminiClient  # lazy: only needed with a key

        if not api_key:
            raise ValueError("GEMINI_API_KEY is required unless offline mode is on")
        client = GeminiClient(model=model, api_key=api_key, rpm=rpm)
    return CachedLLM(client, cache_path) if cache_path else client
