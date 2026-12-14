"""Resolve a settings string to a backend."""

from __future__ import annotations

from deskgraph.config import Settings
from deskgraph.llm.base import LLMBackend


def get_backend(settings: Settings | None = None) -> LLMBackend:
    settings = settings or Settings.from_env()
    kind = settings.llm_backend.lower()

    if kind == "stub":
        from deskgraph.llm.stub import StubBackend

        return StubBackend(settings.llm_model)
    if kind == "ollama":
        from deskgraph.llm.ollama import OllamaBackend

        return OllamaBackend(settings.llm_model, base_url=settings.llm_base_url)
    if kind in {"openai", "openai_compat", "openrouter"}:
        from deskgraph.llm.openai_compat import OpenAICompatBackend

        return OpenAICompatBackend(
            settings.llm_model,
            base_url=settings.llm_base_url or "https://api.openai.com/v1",
            api_key=settings.llm_api_key,
        )
    raise ValueError(f"unknown LLM backend {settings.llm_backend!r}")
