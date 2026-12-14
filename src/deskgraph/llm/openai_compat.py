"""Any OpenAI-compatible chat completions endpoint.

Covers OpenAI itself, OpenRouter, vLLM, LM Studio and llama.cpp's server, which
is enough to re-run the evaluation against a hosted model without a second
backend. The key is read from settings and never logged.
"""

from __future__ import annotations

import httpx

from deskgraph.llm.base import LLMError, PromptedBackend
from deskgraph.llm.prompts import PROMPT_VERSION


class OpenAICompatBackend(PromptedBackend):
    name = "openai_compat"
    prompt_version = PROMPT_VERSION

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        timeout_s: float = 90.0,
        temperature: float = 0.0,
    ) -> None:
        super().__init__(model)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.temperature = temperature

    def generate_json(self, system: str, user: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            response = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": self.model,
                    "temperature": self.temperature,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=self.timeout_s,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"openai-compatible request failed: {exc}") from exc
        payload = response.json()
        try:
            return str(payload["choices"][0]["message"]["content"])
        except (KeyError, IndexError) as exc:
            raise LLMError(f"unexpected response shape: {payload}") from exc
