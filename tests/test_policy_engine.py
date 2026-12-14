"""The rules, exercised directly against the ontology and the seed data."""

from __future__ import annotations

from datetime import date

import pytest

from deskgraph.agent.policy_engine import PolicyEngine
from deskgraph.config import EVAL_ASOF
from deskgraph.types import (
    Asset,
    Decision,
    Employee,
    EmploymentType,
    EntitlementFacts,
    RequestType,
    SoftwareLicence,
)


@pytest.fixture(scope="module")
def engine() -> PolicyEngine:
    return PolicyEngine()


def emp(grade: str = "G3", kind: str = "full_time") -> Employee:
    return Employee(
        employee_id="E-1",
        name="Test Person",
        grade=grade,
        department="Engineering",
        employment_type=EmploymentType(kind),
        manager_id="M-1",
        location="Bengaluru",
        start_date=date(2024, 1, 1),
    )


def asset(cls: str = "laptop", purchased: str = "2020-01-01", battery: int | None = 90) -> Asset:
    return Asset(
        asset_id="A-1",
        owner_id="E-1",
        device_class=cls,
        model="Test",
        purchase_date=date.fromisoformat(purchased),
        warranty_end=date(2030, 1, 1),
        status="active",
        battery_health_pct=battery,
    )


def ev(engine: PolicyEngine, rt: RequestType, facts: EntitlementFacts, device=None):  # noqa: ANN001,ANN201
    return engine.evaluate(rt, facts, device_class=device, asof=EVAL_ASOF)


# ------------------------------------------------------------ availability

def test_an_unavailable_system_escalates_rather_than_denies(engine: PolicyEngine) -> None:
    """Section 6 of the access policy. The most expensive rule to get wrong."""
    facts = EntitlementFacts(employee=emp(), unresolved=["asset_registry unavailable"])
    verdict = ev(engine, RequestType.HARDWARE_REFRESH, facts, "laptop")
    assert verdict.decision is Decision.ESCALATE
    assert verdict.escalate_to == "service_desk_human"


def test_an_unavailable_system_does_not_approve_either(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(
        employee=emp(), assets=[asset()], unresolved=["hr_directory unavailable"]
    )
    assert ev(engine, RequestType.HARDWARE_REFRESH, facts, "laptop").decision is Decision.ESCALATE


def test_an_unidentifiable_requester_escalates(engine: PolicyEngine) -> None:
    assert ev(engine, RequestType.ACCESS_REQUEST, EntitlementFacts()).decision is Decision.ESCALATE


# --------------------------------------------------------- hardware refresh

def test_a_device_past_its_cycle_is_approved(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), assets=[asset(purchased="2022-01-01")])
    assert ev(engine, RequestType.HARDWARE_REFRESH, facts, "laptop").decision is Decision.APPROVE


def test_a_device_inside_its_cycle_is_denied(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), assets=[asset(purchased="2025-06-01")])
    assert ev(engine, RequestType.HARDWARE_REFRESH, facts, "laptop").decision is Decision.DENY


def test_a_failing_battery_is_approved_inside_the_cycle(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(
        employee=emp(), assets=[asset(purchased="2025-06-01", battery=52)]
    )
    verdict = ev(engine, RequestType.HARDWARE_REFRESH, facts, "laptop")
    assert verdict.decision is Decision.APPROVE
    assert "battery" in verdict.reason.lower()


def test_normal_battery_wear_is_not_an_exception(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(
        employee=emp(), assets=[asset(purchased="2025-06-01", battery=72)]
    )
    assert ev(engine, RequestType.HARDWARE_REFRESH, facts, "laptop").decision is Decision.DENY


def test_contractors_wait_a_year_longer(engine: PolicyEngine) -> None:
    """3.7 years: eligible for a permanent employee, not for a contractor."""
    held = [asset(purchased="2023-04-01", battery=74)]
    permanent = EntitlementFacts(employee=emp(kind="full_time"), assets=held)
    contractor = EntitlementFacts(employee=emp(kind="contractor"), assets=held)
    rt = RequestType.HARDWARE_REFRESH
    assert ev(engine, rt, permanent, "laptop").decision is Decision.APPROVE
    assert ev(engine, rt, contractor, "laptop").decision is Decision.DENY


def test_the_oldest_device_of_the_class_is_assessed(engine: PolicyEngine) -> None:
    newer = asset(purchased="2026-01-01")
    older = asset(purchased="2019-01-01").model_copy(update={"asset_id": "A-2"})
    facts = EntitlementFacts(employee=emp(), assets=[newer, older])
    verdict = ev(engine, RequestType.HARDWARE_REFRESH, facts, "laptop")
    assert verdict.decision is Decision.APPROVE
    assert "A-2" in verdict.reason


def test_no_device_on_record_asks_for_detail(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), assets=[])
    assert (
        ev(engine, RequestType.HARDWARE_REFRESH, facts, "laptop").decision
        is Decision.NEEDS_INFO
    )


def test_an_unnamed_device_asks_for_detail(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), assets=[asset()])
    assert ev(engine, RequestType.HARDWARE_REFRESH, facts).decision is Decision.NEEDS_INFO


# ------------------------------------------------------------- peripherals

@pytest.mark.parametrize(
    ("grade", "held", "expected"),
    [
        ("G3", 0, Decision.APPROVE),
        ("G3", 1, Decision.DENY),
        ("G4", 1, Decision.APPROVE),
        ("G4", 2, Decision.DENY),
        ("M2", 1, Decision.APPROVE),
        ("M2", 2, Decision.DENY),
    ],
)
def test_monitor_cap_by_grade(engine: PolicyEngine, grade: str, held: int, expected) -> None:
    monitors = [
        asset(cls="monitor", battery=None).model_copy(update={"asset_id": f"A-{i}"})
        for i in range(held)
    ]
    facts = EntitlementFacts(employee=emp(grade=grade), assets=monitors)
    assert ev(engine, RequestType.PERIPHERAL_REQUEST, facts, "monitor").decision is expected


def test_docks_are_one_per_person_regardless_of_grade(engine: PolicyEngine) -> None:
    for grade in ("G1", "M3"):
        none_held = EntitlementFacts(employee=emp(grade=grade))
        one_held = EntitlementFacts(
            employee=emp(grade=grade), assets=[asset(cls="dock", battery=None)]
        )
        rt = RequestType.PERIPHERAL_REQUEST
        assert ev(engine, rt, none_held, "dock").decision is Decision.APPROVE
        assert ev(engine, rt, one_held, "dock").decision is Decision.DENY


# ---------------------------------------------------------------- licences

def lic(cost: int, *, catalogue: bool = True, security: bool = False) -> SoftwareLicence:
    return SoftwareLicence(
        name="test-tool",
        annual_cost_inr=cost,
        security_review_required=security,
        approved_catalogue=catalogue,
    )


def test_a_cheap_catalogue_licence_is_approved(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), licence=lic(36000))
    assert ev(engine, RequestType.SOFTWARE_LICENCE, facts).decision is Decision.APPROVE


def test_cost_above_the_threshold_goes_to_the_manager(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), licence=lic(72000))
    verdict = ev(engine, RequestType.SOFTWARE_LICENCE, facts)
    assert verdict.decision is Decision.ESCALATE and verdict.escalate_to == "line_manager"


def test_the_threshold_is_inclusive(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), licence=lic(50000))
    assert ev(engine, RequestType.SOFTWARE_LICENCE, facts).decision is Decision.APPROVE


def test_off_catalogue_software_goes_to_security(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), licence=lic(0, catalogue=False))
    verdict = ev(engine, RequestType.SOFTWARE_LICENCE, facts)
    assert verdict.decision is Decision.ESCALATE and verdict.escalate_to == "security_team"


def test_the_security_flag_applies_even_when_free(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), licence=lic(0, security=True))
    verdict = ev(engine, RequestType.SOFTWARE_LICENCE, facts)
    assert verdict.decision is Decision.ESCALATE and verdict.escalate_to == "security_team"


def test_interns_get_free_tools_but_not_paid_ones(engine: PolicyEngine) -> None:
    intern = emp(kind="intern")
    paid = EntitlementFacts(employee=intern, licence=lic(36000))
    free = EntitlementFacts(employee=intern, licence=lic(0))
    assert ev(engine, RequestType.SOFTWARE_LICENCE, paid).decision is Decision.DENY
    assert ev(engine, RequestType.SOFTWARE_LICENCE, free).decision is Decision.APPROVE


def test_an_unnamed_product_asks_for_detail(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), licence=None)
    assert ev(engine, RequestType.SOFTWARE_LICENCE, facts).decision is Decision.NEEDS_INFO


# ------------------------------------------------------------------ access

def test_security_reviewed_access_escalates_for_eligible_staff(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(), requires_security_review=True)
    verdict = ev(engine, RequestType.ACCESS_REQUEST, facts)
    assert verdict.decision is Decision.ESCALATE and verdict.escalate_to == "security_team"


def test_ineligible_staff_are_declined_without_referral(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(
        employee=emp(kind="contractor"),
        requires_security_review=True,
        ontology_notes=["not_eligible"],
    )
    assert ev(engine, RequestType.ACCESS_REQUEST, facts).decision is Decision.DENY


def test_manager_approval_routes_to_the_manager(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp(kind="contractor"), requires_manager_approval=True)
    verdict = ev(engine, RequestType.ACCESS_REQUEST, facts)
    assert verdict.decision is Decision.ESCALATE and verdict.escalate_to == "line_manager"


def test_plain_access_for_permanent_staff_is_approved(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp())
    assert ev(engine, RequestType.ACCESS_REQUEST, facts).decision is Decision.APPROVE


# --------------------------------------------------------------- incidents

def test_incidents_always_escalate(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp())
    verdict = ev(engine, RequestType.INCIDENT, facts)
    assert verdict.decision is Decision.ESCALATE
    assert verdict.required_policy_id == "incident-escalation-policy"


def test_unroutable_requests_ask_for_detail(engine: PolicyEngine) -> None:
    facts = EntitlementFacts(employee=emp())
    assert ev(engine, RequestType.UNKNOWN, facts).decision is Decision.NEEDS_INFO
