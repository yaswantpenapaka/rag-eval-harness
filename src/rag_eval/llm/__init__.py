"""LLM clients behind one small interface (OpenAI, Gemini, Jev, deterministic fake, cache)."""

from rag_eval.llm.base import LLMClient, LLMRequest, QuotaExhaustedError, Usage
from rag_eval.llm.cache import CachedLLM
from rag_eval.llm.fake import FakeLLM

__all__ = [
    "CachedLLM",
    "FakeLLM",
    "LLMClient",
    "LLMRequest",
    "QuotaExhaustedError",
    "Usage",
    "build_llm",
]


def build_llm(
    model: str,
    *,
    fake: bool,
    api_key: str | None = None,
    cache_path: str | None = None,
    rpm: int = 8,
    provider: str = "openai",
) -> LLMClient:
    """Factory used by the CLI/API: pick fake / OpenAI / Gemini / Jev and wrap it in the cache."""
    client: LLMClient
    if fake:
        client = FakeLLM()
    elif provider == "openai":
        from rag_eval.llm.openai_client import OpenAIClient

        if not api_key:
            raise ValueError("OPENAI_API_KEY is required unless offline mode is on")
        client = OpenAIClient(model=model, api_key=api_key)
    elif provider == "gemini":
        from rag_eval.llm.gemini import GeminiClient  # lazy: only needed with a key

        if not api_key:
            raise ValueError("GEMINI_API_KEY is required unless offline mode is on")
        client = GeminiClient(model=model, api_key=api_key, rpm=rpm)
    elif provider == "jev":
        from rag_eval.llm.jev import JevClient

        if not api_key:
            raise ValueError("TYPESAFE_API_KEY is required unless offline mode is on")
        client = JevClient(api_key=api_key, model=model)
    else:
        raise ValueError(f"unknown provider {provider!r}")
    return CachedLLM(client, cache_path) if cache_path else client
