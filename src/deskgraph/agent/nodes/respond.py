"""Phase 5: write the employee-facing reply and record the outcome.

The reply is assembled in Python rather than generated. The decision and its
rationale are already fixed by this point, and asking a model to restate them
adds a chance of saying something the decision does not support in exchange
for slightly better prose.
"""

from __future__ import annotations

from typing import Any

from deskgraph.agent.scaffold import NodeFn, phase
from deskgraph.agent.state import GraphState
from deskgraph.types import AgentDecision, Decision, ToolCallRecord

_OPENING = {
    Decision.APPROVE: "Your request has been approved.",
    Decision.DENY: "Your request has not been approved.",
    Decision.ESCALATE: "Your request has been passed to a human reviewer.",
    Decision.NEEDS_INFO: "We need a little more detail before we can assess this.",
}

_TICKET_STATUS = {
    Decision.APPROVE: "approved",
    Decision.DENY: "declined",
    Decision.ESCALATE: "escalated",
    Decision.NEEDS_INFO: "awaiting_info",
}

_ROUTED_TO = {
    "security_team": "the security team",
    "line_manager": "your line manager",
    "service_desk_human": "a service desk engineer",
}


def _compose(decision: AgentDecision) -> str:
    parts = [_OPENING[decision.decision], decision.rationale.strip()]
    if decision.decision is Decision.ESCALATE and decision.escalate_to:
        routed = _ROUTED_TO.get(decision.escalate_to, decision.escalate_to)
        parts.append(f"It is now with {routed}.")
    if decision.citations:
        refs = ", ".join(
            f"{c.policy_id} § {c.section}" for c in decision.citations[:2]
        )
        parts.append(f"Assessed against {refs}.")
    return " ".join(p for p in parts if p)


def make_respond_node(deps: Any) -> NodeFn:
    @phase("respond")
    def respond(state: GraphState) -> dict[str, Any]:
        ticket = state["ticket"]
        decision = state.get("decision")
        if decision is None:
            # Reached when classification short-circuits the workflow.
            classification = state.get("classification")
            rationale = (
                classification.rationale
                if classification is not None
                else "The request could not be routed."
            )
            decision = AgentDecision(
                decision=Decision.NEEDS_INFO,
                confidence=0.0,
                rationale=(
                    "Could you say which device, product or system this is about, and "
                    f"what you would like done? ({rationale})"
                ),
            )

        text = _compose(decision)
        records: list[ToolCallRecord] = []
        _, rec = deps.tools.call(
            "ticket_system.update_ticket",
            {
                "ticket_id": ticket.ticket_id,
                "status": _TICKET_STATUS[decision.decision],
                "note": decision.rationale[:400],
            },
        )
        records.append(rec)

        return {"decision": decision, "response_text": text, "tool_calls": records}

    return respond
