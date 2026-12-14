"""Phase 4: decide, with the policy engine as a guardrail.

The model proposes; `PolicyEngine` computes what the written policy entails
from the same facts. Agreement means the answer ships with the model's prose.
Disagreement means neither is trusted and the ticket goes to a human, with the
disagreement recorded so it can be counted rather than discovered later.

Two further structural guards apply: a decision carrying no citation is never
sent to an employee, and a decision the model is not confident in is not
either. Both escalate.
"""

from __future__ import annotations

from typing import Any

from deskgraph.agent.scaffold import NodeFn, phase
from deskgraph.agent.state import GraphState
from deskgraph.llm.base import DecideRequest, LLMError
from deskgraph.types import AgentDecision, Decision, EntitlementFacts


def _summarise(facts: EntitlementFacts, verdict: Any) -> str:
    """Flatten the facts for the prompt, and carry the engine verdict along.

    The verdict line is what the stub backend reads. A real model sees it too;
    it is told in the system prompt to reason from the excerpts, and the
    guardrail is what catches it if it simply parrots this line while the
    excerpts say otherwise.
    """
    lines: list[str] = []
    if facts.employee is not None:
        e = facts.employee
        lines.append(
            f"employee: {e.employee_id} grade {e.grade}, {e.employment_type.value}, "
            f"{e.department}, manager {e.manager_id or 'none'}"
        )
    for asset in facts.assets:
        lines.append(
            f"asset: {asset.asset_id} {asset.device_class} {asset.model} purchased "
            f"{asset.purchase_date} status {asset.status} battery "
            f"{asset.battery_health_pct if asset.battery_health_pct is not None else 'n/a'}"
        )
    if facts.licence is not None:
        lic = facts.licence
        lines.append(
            f"licence: {lic.name} cost INR {lic.annual_cost_inr} catalogue "
            f"{lic.approved_catalogue} security_review {lic.security_review_required}"
        )
    if facts.refresh_cycle_years is not None:
        lines.append(f"refresh_cycle_years: {facts.refresh_cycle_years}")
    if facts.requires_security_review:
        lines.append("requires_security_review: true")
    if facts.requires_manager_approval:
        lines.append("requires_manager_approval: true")
    for note in facts.ontology_notes:
        lines.append(f"ontology: {note}")
    for item in facts.unresolved:
        lines.append(f"unavailable: {item}")
    lines.append(f"entailed: {verdict.decision.value}|{verdict.reason}")
    if verdict.escalate_to:
        lines.append(f"escalate_to: {verdict.escalate_to}")
    return "\n".join(lines)


def make_decide_node(deps: Any) -> NodeFn:
    @phase("decide")
    def decide(state: GraphState) -> dict[str, Any]:
        ticket = state["ticket"]
        classification = state["classification"]
        facts = state.get("entitlement") or EntitlementFacts()
        citations = state.get("citations") or []

        verdict = deps.engine.evaluate(
            classification.request_type,
            facts,
            device_class=classification.device_class,
            asof=deps.asof,
        )

        try:
            proposed = deps.llm.decide(
                DecideRequest(
                    ticket_text=ticket.text,
                    request_type=classification.request_type,
                    facts_summary=_summarise(facts, verdict),
                    citations=citations,
                )
            )
        except LLMError as exc:
            return {
                "decision": AgentDecision(
                    decision=Decision.ESCALATE,
                    confidence=0.0,
                    rationale="The decision model was unavailable, so this ticket is "
                    "being passed to a human reviewer.",
                    citations=citations[:1],
                    escalate_to="service_desk_human",
                ),
                "engine_decision": verdict.decision.value,
                "guard_tripped": False,
                "errors": [f"decide: {exc}"],
            }

        guard_tripped = proposed.decision is not verdict.decision
        if guard_tripped:
            final = AgentDecision(
                decision=Decision.ESCALATE,
                confidence=proposed.confidence,
                rationale=(
                    "This request needs a human decision: the automated assessment and "
                    "the policy check did not agree."
                ),
                citations=proposed.citations or citations[:1],
                escalate_to="service_desk_human",
            )
        elif not proposed.citations:
            final = AgentDecision(
                decision=Decision.ESCALATE,
                confidence=proposed.confidence,
                rationale=(
                    "This request needs a human decision: no policy text could be "
                    "cited in support of an answer."
                ),
                citations=[],
                escalate_to="service_desk_human",
            )
        elif proposed.confidence < deps.settings.min_decision_confidence:
            final = AgentDecision(
                decision=Decision.ESCALATE,
                confidence=proposed.confidence,
                rationale=(
                    "This request needs a human decision: the assessment was not "
                    "confident enough to answer automatically."
                ),
                citations=proposed.citations,
                escalate_to="service_desk_human",
            )
        else:
            final = proposed

        return {
            "decision": final,
            "engine_decision": verdict.decision.value,
            "guard_tripped": guard_tripped,
        }

    return decide
