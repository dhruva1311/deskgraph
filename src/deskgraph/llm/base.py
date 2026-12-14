"""The model boundary.

A backend answers two questions: what kind of request is this, and what should
be done about it. Everything else — retrieval, tool calls, the guardrail — is
the graph's job, so swapping a model cannot change the shape of the pipeline.

`PromptedBackend` carries the shared work of talking to a real model: build a
prompt, get JSON back, validate it against the pydantic model, and on failure
retry once with the validation error appended. Concrete backends implement
`generate_json` and nothing else.
"""

from __future__ import annotations

import abc
import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, ValidationError

from deskgraph.types import AgentDecision, Citation, Classification, Decision, RequestType

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class ClassifyRequest:
    ticket_text: str


@dataclass(frozen=True)
class DecideRequest:
    ticket_text: str
    request_type: RequestType
    facts_summary: str
    citations: list[Citation] = field(default_factory=list)


class _DecisionProposal(BaseModel):
    """What the model is asked for, before citations are resolved.

    Citation ids come back as strings and are resolved against the excerpts
    the model was actually shown, so a hallucinated id drops out instead of
    becoming a citation nobody can follow.
    """

    decision: Decision
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    citation_ids: list[str] = Field(default_factory=list)
    escalate_to: str | None = None


class LLMError(RuntimeError):
    """The model could not be reached or would not produce usable output."""


@runtime_checkable
class LLMBackend(Protocol):
    name: str
    model: str
    prompt_version: str

    def classify(self, request: ClassifyRequest) -> Classification: ...
    def decide(self, request: DecideRequest) -> AgentDecision: ...


class PromptedBackend(abc.ABC):
    """Shared prompt-build / parse / validate / repair loop."""

    name = "prompted"
    prompt_version = "unset"

    def __init__(self, model: str, *, max_repairs: int = 1) -> None:
        self.model = model
        self.max_repairs = max_repairs

    @abc.abstractmethod
    def generate_json(self, system: str, user: str) -> str:
        """Return the model's raw text. Implementations must not parse it."""

    # ------------------------------------------------------------ helpers

    def _structured(
        self, system: str, user: str, model_cls: type[Any]
    ) -> Any:
        """Call the model and coerce the answer into `model_cls`.

        One repair attempt is allowed, with the validation error fed back. A
        second would mostly buy latency: in practice a model that fails schema
        twice is failing for a reason the error text does not convey, and the
        caller is better served by a clean exception it can attribute.
        """
        attempt_user = user
        last_error: Exception | None = None
        for attempt in range(self.max_repairs + 1):
            raw = self.generate_json(system, attempt_user)
            try:
                payload = _extract_json(raw)
                return model_cls.model_validate(payload)
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt == self.max_repairs:
                    break
                attempt_user = (
                    f"{user}\n\nYour previous reply could not be used:\n{exc}\n"
                    "Reply with JSON only, matching the schema exactly."
                )
        raise LLMError(f"{self.name}:{self.model} produced unusable output: {last_error}")

    def classify(self, request: ClassifyRequest) -> Classification:
        from deskgraph.llm.prompts import CLASSIFY_SYSTEM, build_classify_user

        result = self._structured(
            CLASSIFY_SYSTEM, build_classify_user(request), Classification
        )
        assert isinstance(result, Classification)
        return result

    def decide(self, request: DecideRequest) -> AgentDecision:
        from deskgraph.llm.prompts import DECIDE_SYSTEM, build_decide_user

        proposal = self._structured(
            DECIDE_SYSTEM, build_decide_user(request), _DecisionProposal
        )
        chosen = [c for c in request.citations if c.chunk_id in set(proposal.citation_ids)]
        # A model that cites nothing, or cites a chunk it was not shown, gets
        # no citations rather than invented ones. The graph escalates on an
        # uncited decision, so this degrades safely instead of silently.
        return AgentDecision(
            decision=proposal.decision,
            confidence=proposal.confidence,
            rationale=proposal.rationale.strip(),
            citations=chosen,
            escalate_to=proposal.escalate_to,
        )


def _extract_json(raw: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model reply.

    Models wrap JSON in prose and fences often enough that failing on it would
    make the repair loop the common path rather than the exception.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"```\s*$", "", text).strip()
    try:
        parsed: dict[str, Any] = json.loads(text)
    except json.JSONDecodeError:
        match = _JSON_BLOCK.search(text)
        if match is None:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")
    return parsed
