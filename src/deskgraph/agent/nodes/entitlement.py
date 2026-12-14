"""Phase 2: assemble checkable facts from the MCP tools and the ontology.

This is where a tool failure stops being an exception and becomes a recorded
fact about what could not be established. Nothing here decides anything; the
phase's only job is to produce an `EntitlementFacts` that is either complete
or honest about what is missing.
"""

from __future__ import annotations

from typing import Any

from deskgraph.agent.scaffold import NodeFn, phase
from deskgraph.agent.state import GraphState
from deskgraph.types import (
    Asset,
    Employee,
    EntitlementFacts,
    RequestType,
    SoftwareLicence,
    ToolCallRecord,
)


def make_entitlement_node(deps: Any) -> NodeFn:
    @phase("gather_entitlement")
    def gather(state: GraphState) -> dict[str, Any]:
        ticket = state["ticket"]
        classification = state["classification"]
        records: list[ToolCallRecord] = []
        unresolved: list[str] = []
        notes: list[str] = []

        employee_raw, rec = deps.tools.call(
            "hr_directory.get_employee", {"employee_id": ticket.employee_id}
        )
        records.append(rec)
        employee = Employee.model_validate(employee_raw) if rec.ok else None
        if not rec.ok:
            # not_found is a fact: this person is not in HR. Anything else
            # means we could not find out, which is a different situation and
            # must not be collapsed into the same answer.
            if rec.error_code == "not_found":
                notes.append("employee_not_found")
            else:
                unresolved.append(f"hr_directory unavailable ({rec.error_code})")

        assets: list[Asset] = []
        licence: SoftwareLicence | None = None
        entitled: list[str] = []
        cycle: float | None = None
        needs_security = False
        needs_manager = False

        if classification.request_type in {
            RequestType.HARDWARE_REFRESH,
            RequestType.PERIPHERAL_REQUEST,
        }:
            rows, rec = deps.tools.call(
                "asset_registry.get_devices", {"employee_id": ticket.employee_id}
            )
            records.append(rec)
            if rec.ok:
                assets = [Asset.model_validate(r) for r in rows or []]
                entitled = sorted({a.device_class for a in assets})
            else:
                unresolved.append(f"asset_registry unavailable ({rec.error_code})")

            if employee is not None and classification.device_class:
                cycle = deps.ontology.refresh_cycle_years(
                    classification.device_class,
                    employment_type=employee.employment_type.value,
                )

        if classification.request_type is RequestType.SOFTWARE_LICENCE:
            if classification.software_name:
                row, rec = deps.tools.call(
                    "licence_catalogue.lookup", {"name": classification.software_name}
                )
                records.append(rec)
                if rec.ok:
                    licence = SoftwareLicence.model_validate(row)
                    needs_security = licence.security_review_required
                else:
                    unresolved.append(f"licence_catalogue unavailable ({rec.error_code})")
            else:
                notes.append("no_software_named")

        if classification.request_type is RequestType.ACCESS_REQUEST and employee is not None:
            target = classification.access_target or ""
            archetype = deps.ontology.access_archetype_for(target) or target
            try:
                rule = deps.ontology.access_rule(
                    archetype, employment_type=employee.employment_type.value
                )
            except Exception:  # noqa: BLE001 - unknown archetype is a data gap
                unresolved.append(f"no ontology rule for access target {target!r}")
            else:
                needs_security = rule.requires_security_review
                needs_manager = rule.requires_manager_approval
                if not rule.eligible:
                    notes.append("not_eligible")
                notes.append(f"archetype:{rule.archetype}")

        facts = EntitlementFacts(
            employee=employee,
            assets=assets,
            licence=licence,
            entitled_device_classes=entitled,
            refresh_cycle_years=cycle,
            requires_security_review=needs_security,
            requires_manager_approval=needs_manager,
            ontology_notes=notes,
            unresolved=unresolved,
        )
        return {"entitlement": facts, "tool_calls": records}

    return gather
