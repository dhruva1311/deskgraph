"""The workflow, as a LangGraph state machine.

    START
      |
      v
   classify ------(unroutable)------.
      |                              |
      v                              |
  gather_entitlement                 |
      |                              |
      v                              |
  retrieve_policy                    |
      |                              |
      v                              |
    decide                           |
      |                              |
      v                              v
    respond  <-----------------------'
      |
      v
     END

The single conditional edge is the whole of the control flow, and that is
deliberate. Branching per request type was the first design; it produced five
near-identical paths that drifted, and moved the real differences — which
tools to call, which policy to cite — out of data and into the graph. Those
differences now live in `scaffold.ARCHETYPES`, and adding a request type is a
registry entry rather than a new branch.
"""

from __future__ import annotations

import time
from typing import Any, cast

from langgraph.graph import END, START, StateGraph

from deskgraph.agent.deps import AgentDeps
from deskgraph.agent.nodes import (
    make_classify_node,
    make_decide_node,
    make_entitlement_node,
    make_respond_node,
    make_retrieve_node,
)
from deskgraph.agent.state import GraphState
from deskgraph.types import (
    AgentDecision,
    AgentResult,
    Classification,
    Decision,
    EntitlementFacts,
    RequestType,
    Ticket,
)


def route_after_classify(state: GraphState) -> str:
    """Skip the workflow when there is nothing to assess."""
    classification = state.get("classification")
    if classification is None or classification.request_type is RequestType.UNKNOWN:
        return "respond"
    return "gather_entitlement"


def build_graph(deps: AgentDeps) -> Any:
    builder: StateGraph[GraphState] = StateGraph(GraphState)
    # LangGraph's add_node overloads describe a node as returning the state
    # type. Ours return a partial update, which the runtime merges and which
    # the overloads do not express, so the cast is at this boundary only.
    builder.add_node("classify", cast(Any, make_classify_node(deps)))
    builder.add_node("gather_entitlement", cast(Any, make_entitlement_node(deps)))
    builder.add_node("retrieve_policy", cast(Any, make_retrieve_node(deps)))
    builder.add_node("decide", cast(Any, make_decide_node(deps)))
    builder.add_node("respond", cast(Any, make_respond_node(deps)))

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        route_after_classify,
        {"gather_entitlement": "gather_entitlement", "respond": "respond"},
    )
    builder.add_edge("gather_entitlement", "retrieve_policy")
    builder.add_edge("retrieve_policy", "decide")
    builder.add_edge("decide", "respond")
    builder.add_edge("respond", END)
    return builder.compile()


class ServiceDeskAgent:
    """A compiled graph plus the bookkeeping the evaluation harness reads."""

    def __init__(self, deps: AgentDeps | None = None) -> None:
        self.deps = deps or AgentDeps()
        self.graph = build_graph(self.deps)

    def run(self, ticket: Ticket) -> AgentResult:
        started = time.perf_counter()
        final: GraphState = cast(GraphState, self.graph.invoke({"ticket": ticket}))
        elapsed = (time.perf_counter() - started) * 1000

        classification = final.get("classification") or Classification(
            request_type=RequestType.UNKNOWN, confidence=0.0
        )
        decision = final.get("decision") or AgentDecision(
            decision=Decision.ESCALATE,
            confidence=0.0,
            rationale="The workflow did not produce a decision.",
            escalate_to="service_desk_human",
        )
        return AgentResult(
            ticket_id=ticket.ticket_id,
            classification=classification,
            entitlement=final.get("entitlement") or EntitlementFacts(),
            retrieved=final.get("citations") or [],
            decision=decision,
            response_text=final.get("response_text", ""),
            tool_calls=final.get("tool_calls") or [],
            phases_run=final.get("phases_run") or [],
            duration_ms=round(elapsed, 2),
            backend=self.deps.llm.name,
            model=self.deps.llm.model,
            prompt_version=self.deps.llm.prompt_version,
            graph_errors=final.get("errors") or [],
            guard_tripped=bool(final.get("guard_tripped", False)),
            engine_decision=final.get("engine_decision"),
        )

    def close(self) -> None:
        self.deps.close()

    def __enter__(self) -> ServiceDeskAgent:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def mermaid(self) -> str:
        """The diagram in the README is generated from the compiled graph."""
        return str(self.graph.get_graph().draw_mermaid())
