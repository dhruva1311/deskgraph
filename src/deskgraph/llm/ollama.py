"""A locally hosted model over Ollama's HTTP API.

Local inference is the point rather than a convenience: a service desk reads
HR records, asset tags and employee names, and that is exactly the content a
managed API should not see. Running on hardware you own removes the question.
"""

from __future__ import annotations

import httpx

from deskgraph.llm.base import LLMError, PromptedBackend
from deskgraph.llm.prompts import PROMPT_VERSION

DEFAULT_BASE_URL = "http://localhost:11434"


class OllamaBackend(PromptedBackend):
    name = "ollama"
    prompt_version = PROMPT_VERSION

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        *,
        base_url: str | None = None,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
    ) -> None:
        super().__init__(model)
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout_s = timeout_s
        self.temperature = temperature

    def generate_json(self, system: str, user: str) -> str:
        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    # Ollama's own JSON mode is cheaper and more reliable than
                    # asking for JSON in the prompt and hoping.
                    "format": "json",
                    "options": {"temperature": self.temperature, "seed": 7},
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=self.timeout_s,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"ollama request failed: {exc}") from exc
        payload = response.json()
        content = payload.get("message", {}).get("content", "")
        if not content:
            raise LLMError("ollama returned an empty message")
        return str(content)

    @staticmethod
    def available(base_url: str | None = None) -> bool:
        """Cheap reachability probe, used to skip tests rather than fail them."""
        try:
            resp = httpx.get(f"{(base_url or DEFAULT_BASE_URL).rstrip('/')}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False
