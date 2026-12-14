"""Phase 1: route the ticket to a workflow archetype."""

from __future__ import annotations

from typing import Any

from deskgraph.agent.scaffold import NodeFn, phase
from deskgraph.agent.state import GraphState
from deskgraph.llm.base import ClassifyRequest, LLMError
from deskgraph.types import Classification, RequestType

#: Below this the ticket is treated as unroutable and the employee is asked
#: for detail, rather than running a workflow on a guess. Tuned on the golden
#: set: every correctly-typed case scores above it.
MIN_CLASSIFY_CONFIDENCE = 0.4


def make_classify_node(deps: Any) -> NodeFn:
    @phase("classify")
    def classify(state: GraphState) -> dict[str, Any]:
        ticket = state["ticket"]
        try:
            result = deps.llm.classify(ClassifyRequest(ticket_text=ticket.text))
        except LLMError as exc:
            # A model that will not answer is not evidence about the ticket.
            # Fall through as unknown and let the graph ask for detail.
            return {
                "classification": Classification(
                    request_type=RequestType.UNKNOWN,
                    confidence=0.0,
                    rationale="The classifier was unavailable.",
                ),
                "errors": [f"classify: {exc}"],
            }

        result = _normalise(deps, result)

        if result.confidence < MIN_CLASSIFY_CONFIDENCE:
            result = Classification(
                request_type=RequestType.UNKNOWN,
                confidence=result.confidence,
                device_class=result.device_class,
                software_name=result.software_name,
                access_target=result.access_target,
                rationale=(
                    f"Best match was {result.request_type.value} at "
                    f"{result.confidence:.2f}, below the routing threshold."
                ),
            )
        return {"classification": result}

    return classify


def _normalise(deps: Any, result: Classification) -> Classification:
    """Map free-text model output onto the ontology's vocabulary.

    A model asked for a device class will happily answer "ThinkPad" or "my
    MacBook". Those are true and useless: every downstream lookup is keyed on
    the registry's own strings. The ontology already holds the synonyms, so
    resolving here keeps the prompt free of a vocabulary list that would have
    to be kept in step with the ontology by hand.

    A value that cannot be resolved is left as it is rather than discarded.
    The entitlement phase will then find nothing and mark the request
    unresolved, which is visible in the report, whereas a silently blanked
    field looks like the employee never said which device they meant.
    """
    device = result.device_class
    if device:
        device = deps.ontology.device_class_for(device) or device

    access = result.access_target
    if access:
        access = deps.ontology.access_archetype_for(access) or access

    if device == result.device_class and access == result.access_target:
        return result
    return Classification(
        request_type=result.request_type,
        confidence=result.confidence,
        device_class=device,
        software_name=result.software_name,
        access_target=access,
        rationale=result.rationale,
    )
