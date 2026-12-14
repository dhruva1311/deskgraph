"""Model backends behind one two-method interface."""

from deskgraph.llm.base import ClassifyRequest, DecideRequest, LLMBackend, LLMError
from deskgraph.llm.prompts import PROMPT_VERSION
from deskgraph.llm.registry import get_backend

__all__ = [
    "PROMPT_VERSION",
    "ClassifyRequest",
    "DecideRequest",
    "LLMBackend",
    "LLMError",
    "get_backend",
]
