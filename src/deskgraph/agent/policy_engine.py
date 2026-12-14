"""The deterministic reading of the written policy.

This module is the guardrail. The LLM proposes a decision; this computes the
one the policy entails from the ontology and the facts the tools returned. If
the two disagree the graph escalates to a human instead of shipping either,
and the disagreement is recorded.

Putting the rules in code is a deliberate knowledge-placement choice rather
than a lack of faith in the model. These rules are short, total, and have a
correct answer that an auditor can check; a prompt that re-derives them on
every ticket is slower, costs more, and is wrong a few percent of the time
with no way to tell which few. The reasoning is written up in
docs/knowledge-placement.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from deskgraph.ontology.graph import ServiceDeskOntology, load_ontology
from deskgraph.types import (
    Decision,
    EntitlementFacts,
    RequestType,
)


@dataclass(frozen=True)
class EngineVerdict:
    """What the policy entails, with the reason stated in business terms."""

    decision: Decision
    reason: str
    escalate_to: str | None = None
    required_policy_id: str | None = None


class PolicyEngine:
    def __init__(self, ontology: ServiceDeskOntology | None = None) -> None:
        self.ontology = ontology or load_ontology()

    def evaluate(
        self,
        request_type: RequestType,
        facts: EntitlementFacts,
        *,
        device_class: str | None = None,
        asof: date,
    ) -> EngineVerdict:
        """Compute the entailed outcome.

        Unavailability is handled first and uniformly: if a fact the rule needs
        could not be fetched, the answer is escalate, never deny. Section 6 of
        the access control policy says so explicitly, and it is the rule most
        likely to be got wrong by a system that treats a missing value as a
        falsy one.
        """
        if facts.unresolved:
            return EngineVerdict(
                Decision.ESCALATE,
                "An entitlement system was unavailable, so the request could not be "
                f"assessed ({'; '.join(facts.unresolved)}).",
                escalate_to="service_desk_human",
                required_policy_id="access-control-policy",
            )
        if facts.employee is None:
            return EngineVerdict(
                Decision.ESCALATE,
                "The requester could not be identified in the HR directory.",
                escalate_to="service_desk_human",
            )

        match request_type:
            case RequestType.HARDWARE_REFRESH:
                return self._hardware_refresh(facts, device_class, asof)
            case RequestType.PERIPHERAL_REQUEST:
                return self._peripheral(facts, device_class)
            case RequestType.SOFTWARE_LICENCE:
                return self._licence(facts)
            case RequestType.ACCESS_REQUEST:
                return self._access(facts)
            case RequestType.INCIDENT:
                return EngineVerdict(
                    Decision.ESCALATE,
                    "Incidents are not resolved by the automated service desk and are "
                    "routed to a human queue.",
                    escalate_to="service_desk_human",
                    required_policy_id="incident-escalation-policy",
                )
            case _:
                return EngineVerdict(
                    Decision.NEEDS_INFO,
                    "The request could not be matched to a known service-desk workflow.",
                )

    # --------------------------------------------------------------- rules

    def _hardware_refresh(
        self, facts: EntitlementFacts, device_class: str | None, asof: date
    ) -> EngineVerdict:
        policy = "hardware-refresh-policy"
        employee = facts.employee
        assert employee is not None
        if not device_class:
            return EngineVerdict(
                Decision.NEEDS_INFO,
                "The request does not say which device is to be replaced.",
                required_policy_id=policy,
            )

        owned = [a for a in facts.assets if a.device_class == device_class]
        if not owned:
            return EngineVerdict(
                Decision.NEEDS_INFO,
                f"No active {device_class} is recorded against this employee, so the "
                "request cannot be assessed. The asset tag is needed.",
                required_policy_id=policy,
            )

        device = min(owned, key=lambda a: a.purchase_date)
        cycle = self.ontology.refresh_cycle_years(
            device_class, employment_type=employee.employment_type.value
        )
        if cycle is None:
            return EngineVerdict(
                Decision.ESCALATE,
                f"No refresh cycle is defined for {device_class}.",
                escalate_to="service_desk_human",
                required_policy_id=policy,
            )

        age = device.age_years(asof=asof)
        if age >= cycle:
            return EngineVerdict(
                Decision.APPROVE,
                f"{device.asset_id} is {age:.1f} years old, at or beyond the "
                f"{cycle:.0f}-year cycle for a {device_class}"
                + (
                    " issued to a non-permanent employee."
                    if employee.employment_type.value != "full_time"
                    else "."
                ),
                required_policy_id=policy,
            )

        threshold = self.ontology.battery_threshold_pct(device_class)
        if (
            threshold is not None
            and device.battery_health_pct is not None
            and device.battery_health_pct < threshold
        ):
            return EngineVerdict(
                Decision.APPROVE,
                f"Battery health on {device.asset_id} is {device.battery_health_pct}%, "
                f"below the {threshold}% threshold, so a battery replacement is "
                "approved. This is not a refresh and the refresh clock is unchanged.",
                required_policy_id=policy,
            )

        remaining = cycle - age
        return EngineVerdict(
            Decision.DENY,
            f"{device.asset_id} is {age:.1f} years old against a {cycle:.0f}-year "
            f"cycle, so it becomes eligible in about {remaining:.1f} years. Battery "
            "health is within normal wear.",
            required_policy_id=policy,
        )

    def _peripheral(self, facts: EntitlementFacts, device_class: str | None) -> EngineVerdict:
        policy = "peripherals-policy"
        employee = facts.employee
        assert employee is not None
        if not device_class:
            return EngineVerdict(
                Decision.NEEDS_INFO,
                "The request does not say which peripheral is wanted.",
                required_policy_id=policy,
            )

        held = len([a for a in facts.assets if a.device_class == device_class])
        if device_class == "monitor":
            cap = self.ontology.monitor_entitlement(employee.grade)
        else:
            cap = self.ontology.standard_entitlement(device_class)

        if cap is None:
            return EngineVerdict(
                Decision.ESCALATE,
                f"No entitlement is defined for {device_class}.",
                escalate_to="service_desk_human",
                required_policy_id=policy,
            )
        if held < cap:
            return EngineVerdict(
                Decision.APPROVE,
                f"Grade {employee.grade} is entitled to {cap} {device_class}(s) and "
                f"{held} is currently issued.",
                required_policy_id=policy,
            )
        return EngineVerdict(
            Decision.DENY,
            f"Grade {employee.grade} is capped at {cap} {device_class}(s) and {held} "
            "is already issued. An exception must be raised by the line manager.",
            required_policy_id=policy,
        )

    def _licence(self, facts: EntitlementFacts) -> EngineVerdict:
        policy = "software-licensing-policy"
        employee = facts.employee
        assert employee is not None
        licence = facts.licence
        if licence is None:
            return EngineVerdict(
                Decision.NEEDS_INFO,
                "The request does not name a specific piece of software.",
                required_policy_id=policy,
            )

        if not licence.approved_catalogue:
            return EngineVerdict(
                Decision.ESCALATE,
                f"{licence.name} is not in the approved catalogue, so it is referred "
                "to the security team for review.",
                escalate_to="security_team",
                required_policy_id=policy,
            )
        if licence.security_review_required:
            return EngineVerdict(
                Decision.ESCALATE,
                f"{licence.name} carries a standing security review flag, which "
                "applies regardless of cost.",
                escalate_to="security_team",
                required_policy_id=policy,
            )
        if licence.annual_cost_inr > 0 and not self.ontology.paid_licence_allowed(
            employee.employment_type.value
        ):
            return EngineVerdict(
                Decision.DENY,
                "Interns are not issued paid software licences. Free tools in the "
                "catalogue are available on the same terms as permanent staff.",
                required_policy_id=policy,
            )
        threshold = self.ontology.licence_manager_approval_threshold_inr()
        if licence.annual_cost_inr > threshold:
            return EngineVerdict(
                Decision.ESCALATE,
                f"{licence.name} costs INR {licence.annual_cost_inr:,} a year, above "
                f"the INR {threshold:,} threshold, so line manager approval is required.",
                escalate_to="line_manager",
                required_policy_id=policy,
            )
        return EngineVerdict(
            Decision.APPROVE,
            f"{licence.name} is in the approved catalogue at INR "
            f"{licence.annual_cost_inr:,} a year, within the INR {threshold:,} "
            "threshold and carrying no security review flag.",
            required_policy_id=policy,
        )

    def _access(self, facts: EntitlementFacts) -> EngineVerdict:
        policy = "access-control-policy"
        employee = facts.employee
        assert employee is not None

        if facts.requires_security_review and not _eligible(facts):
            return EngineVerdict(
                Decision.DENY,
                f"{employee.employment_type.value.replace('_', ' ').title()}s are not "
                "eligible for production access under any circumstances, so the "
                "request is declined without referral.",
                required_policy_id=policy,
            )
        if not _eligible(facts):
            return EngineVerdict(
                Decision.DENY,
                "This access is not available to this employment type.",
                required_policy_id=policy,
            )
        if facts.requires_security_review:
            return EngineVerdict(
                Decision.ESCALATE,
                "This access is referred to the security team in every case, for all "
                "grades.",
                escalate_to="security_team",
                required_policy_id=policy,
            )
        if facts.requires_manager_approval:
            return EngineVerdict(
                Decision.ESCALATE,
                "Non-permanent staff require line manager approval for this access, "
                "recorded against the engagement.",
                escalate_to="line_manager",
                required_policy_id=policy,
            )
        return EngineVerdict(
            Decision.APPROVE,
            "Permanent employees are granted this access on request once device "
            "compliance is confirmed.",
            required_policy_id=policy,
        )


def _eligible(facts: EntitlementFacts) -> bool:
    return "not_eligible" not in facts.ontology_notes
