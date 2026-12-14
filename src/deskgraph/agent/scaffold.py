"""Scaffolding every phase gets, and the archetypes phases are composed into.

Two things live here.

`@phase` is the wrapper a node is written against. It records that the phase
ran, times it, and converts an exception into a recorded error plus an
escalation rather than a crashed graph. A service desk that 500s on an
unexpected ticket is worse than one that escalates it.

`WorkflowArchetype` is the shape of a workflow. Adding a request type means
registering an archetype and writing whatever phase logic is genuinely new,
not rewiring the graph: the graph reads the archetype to decide which policy
to retrieve against and which tools are worth calling.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

from deskgraph.agent.state import GraphState
from deskgraph.types import RequestType

log = logging.getLogger("deskgraph.agent")

NodeFn = Callable[[GraphState], dict[str, Any]]


def phase(name: str) -> Callable[[NodeFn], NodeFn]:
    """Wrap a node with timing, tracing and error containment."""

    def deco(fn: NodeFn) -> NodeFn:
        @wraps(fn)
        def wrapper(state: GraphState) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                update = fn(state)
            except Exception as exc:  # noqa: BLE001 - containment is the point
                log.exception("phase %s failed", name)
                return {
                    "phases_run": [name],
                    "errors": [f"{name}: {type(exc).__name__}: {exc}"],
                }
            elapsed = (time.perf_counter() - started) * 1000
            log.debug("phase %s ok in %.1fms", name, elapsed)
            update.setdefault("phases_run", [name])
            return update

        return wrapper

    return deco


@dataclass(frozen=True)
class WorkflowArchetype:
    """A named pattern: which phases run, and what they are allowed to touch.

    `governing_policy` is a hint, not the authority. The ontology owns the
    mapping from device class to policy document, and where it has an answer
    it wins; this field covers the request types whose policy does not depend
    on which device was named.
    """

    name: str
    request_type: RequestType
    description: str
    phases: tuple[str, ...]
    tools: tuple[str, ...] = ()
    governing_policy: str | None = None
    terminal_without_tools: bool = False
    retrieval_query_template: str = "{ticket}"

    def retrieval_query(self, *, ticket: str, classification: Any = None) -> str:
        return self.retrieval_query_template.format(
            ticket=ticket,
            device=getattr(classification, "device_class", "") or "",
            software=getattr(classification, "software_name", "") or "",
            access=getattr(classification, "access_target", "") or "",
        )


_FULL = ("classify", "gather_entitlement", "retrieve_policy", "decide", "respond")

ARCHETYPES: dict[RequestType, WorkflowArchetype] = {
    RequestType.HARDWARE_REFRESH: WorkflowArchetype(
        name="EntitlementAgainstAssetAge",
        request_type=RequestType.HARDWARE_REFRESH,
        description=(
            "Compare the age of a held asset against the refresh cycle for its class, "
            "with an exception rule on battery health."
        ),
        phases=_FULL,
        tools=("hr_directory.get_employee", "asset_registry.get_devices"),
        governing_policy="hardware-refresh-policy",
        retrieval_query_template="{device} refresh cycle eligibility battery {ticket}",
    ),
    RequestType.PERIPHERAL_REQUEST: WorkflowArchetype(
        name="EntitlementAgainstGradeCap",
        request_type=RequestType.PERIPHERAL_REQUEST,
        description="Count what is already issued against a per-grade cap.",
        phases=_FULL,
        tools=("hr_directory.get_employee", "asset_registry.get_devices"),
        governing_policy="peripherals-policy",
        retrieval_query_template="{device} entitlement by grade cap {ticket}",
    ),
    RequestType.SOFTWARE_LICENCE: WorkflowArchetype(
        name="CatalogueLookupWithThresholds",
        request_type=RequestType.SOFTWARE_LICENCE,
        description=(
            "Resolve a product in the catalogue, then apply the cost threshold, the "
            "security review flag and the employment-type rule."
        ),
        phases=_FULL,
        tools=("hr_directory.get_employee", "licence_catalogue.lookup"),
        governing_policy="software-licensing-policy",
        retrieval_query_template="{software} licence approval cost security review {ticket}",
    ),
    RequestType.ACCESS_REQUEST: WorkflowArchetype(
        name="OntologyGatedApproval",
        request_type=RequestType.ACCESS_REQUEST,
        description=(
            "Resolve the access archetype in the ontology and apply the eligibility "
            "and approval rules for the requester's employment type."
        ),
        phases=_FULL,
        tools=("hr_directory.get_employee",),
        governing_policy="access-control-policy",
        retrieval_query_template="{access} access approval eligibility {ticket}",
    ),
    RequestType.INCIDENT: WorkflowArchetype(
        name="UnconditionalEscalation",
        request_type=RequestType.INCIDENT,
        description="Incidents are never decided here; they are routed to a human queue.",
        phases=_FULL,
        tools=("hr_directory.get_employee",),
        governing_policy="incident-escalation-policy",
        retrieval_query_template="incident severity escalation automation boundary {ticket}",
    ),
    RequestType.UNKNOWN: WorkflowArchetype(
        name="ClarificationOnly",
        request_type=RequestType.UNKNOWN,
        description="Nothing matched; ask the employee for more detail.",
        phases=("classify", "respond"),
        terminal_without_tools=True,
    ),
}


@dataclass
class ArchetypeRegistry:
    """Lookup with a safe default, so an unmapped type cannot crash the graph."""

    archetypes: dict[RequestType, WorkflowArchetype] = field(
        default_factory=lambda: dict(ARCHETYPES)
    )

    def for_type(self, request_type: RequestType) -> WorkflowArchetype:
        return self.archetypes.get(request_type, self.archetypes[RequestType.UNKNOWN])

    def names(self) -> list[str]:
        return sorted(a.name for a in self.archetypes.values())
