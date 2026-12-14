"""Phase 3: retrieve the policy text the decision will be justified by.

Retrieval is confined to the governing policy wherever one is known. The
ontology names it for device-shaped requests and the archetype names it for
the rest, so by this point the question is which clause applies, not which
document. Searching the whole corpus would only add ways to answer correctly
while citing the wrong policy, which reads as authoritative and is not.
"""

from __future__ import annotations

from typing import Any

from deskgraph.agent.scaffold import NodeFn, phase
from deskgraph.agent.state import GraphState


def make_retrieve_node(deps: Any) -> NodeFn:
    @phase("retrieve_policy")
    def retrieve(state: GraphState) -> dict[str, Any]:
        ticket = state["ticket"]
        classification = state["classification"]
        archetype = deps.archetypes.for_type(classification.request_type)

        # The archetype wins over the device class. An incident that mentions a
        # laptop is still governed by the incident policy, and deriving the
        # policy from the device first quietly cited the refresh policy at
        # employees reporting a lost machine. The device class is only a
        # fallback for archetypes that do not name a policy of their own.
        policy_id = archetype.governing_policy
        if policy_id is None and classification.device_class:
            policy_id = deps.ontology.governing_policy(classification.device_class)

        query = archetype.retrieval_query(ticket=ticket.text, classification=classification)
        citations = deps.index.search(
            query, top_k=deps.settings.top_k, policy_id=policy_id
        )

        if not citations and policy_id is not None:
            # Fall back to the whole corpus rather than deciding uncited. A
            # citation from the wrong policy is visible in the answer and in
            # the eval report; no citation at all forces an escalation that
            # hides whether retrieval or the model was at fault.
            citations = deps.index.search(query, top_k=deps.settings.top_k)

        return {"citations": citations}

    return retrieve
