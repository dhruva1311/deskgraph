"""The state that flows between graph phases."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from deskgraph.types import (
    AgentDecision,
    Citation,
    Classification,
    EntitlementFacts,
    Ticket,
    ToolCallRecord,
)


class GraphState(TypedDict, total=False):
    """LangGraph channel definitions.

    `tool_calls`, `phases_run` and `errors` accumulate with `operator.add`
    rather than being overwritten. A phase that fails halfway still leaves its
    tool records in the state, which is what the attribution logic needs: a
    trace that stops at the point of failure is far less useful than one that
    shows what had already been established when it failed.
    """

    ticket: Ticket
    classification: Classification
    entitlement: EntitlementFacts
    citations: list[Citation]
    decision: AgentDecision
    response_text: str
    guard_tripped: bool
    engine_decision: str
    tool_calls: Annotated[list[ToolCallRecord], operator.add]
    phases_run: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
