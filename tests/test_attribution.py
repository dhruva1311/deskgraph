"""The attribution decision tree.

These build results by hand rather than running the agent, because the point
is to pin the rule down, including the orderings that only matter when two
things are wrong at once.
"""

from __future__ import annotations

from deskgraph.eval.attribution import attribute
from deskgraph.eval.golden import Expectation, GoldenCase
from deskgraph.types import (
    AgentDecision,
    AgentResult,
    Citation,
    Classification,
    Decision,
    EntitlementFacts,
    FailureClass,
    RequestType,
    ToolCallRecord,
)


def case(**overrides) -> GoldenCase:  # noqa: ANN003
    payload = {
        "id": "X-1",
        "employee_id": "E-1002",
        "subject": "s",
        "body": "b",
        "expect": Expectation(
            request_type=RequestType.HARDWARE_REFRESH,
            decision=Decision.APPROVE,
            policy_id="hardware-refresh-policy",
        ),
    }
    payload.update(overrides)
    return GoldenCase(**payload)


def citation(policy: str = "hardware-refresh-policy") -> Citation:
    return Citation(
        policy_id=policy, section="2. Standard refresh cycles",
        chunk_id=f"{policy}#s1#0", score=0.7, excerpt="...",
    )


def result(
    *,
    request_type: RequestType = RequestType.HARDWARE_REFRESH,
    decision: Decision = Decision.APPROVE,
    cited: list[Citation] | None = None,
    retrieved: list[Citation] | None = None,
    tool_calls: list[ToolCallRecord] | None = None,
    escalate_to: str | None = None,
) -> AgentResult:
    cited = [citation()] if cited is None else cited
    retrieved = cited if retrieved is None else retrieved
    return AgentResult(
        ticket_id="X-1",
        classification=Classification(request_type=request_type, confidence=0.9),
        entitlement=EntitlementFacts(),
        retrieved=retrieved,
        decision=AgentDecision(
            decision=decision, confidence=0.9, rationale="r",
            citations=cited, escalate_to=escalate_to,
        ),
        response_text="t",
        tool_calls=tool_calls or [],
    )


def failed_call(tool: str, code: str) -> ToolCallRecord:
    return ToolCallRecord(
        tool=tool, arguments={}, ok=False, attempts=3, duration_ms=1.0, error_code=code
    )


def test_a_matching_result_is_not_a_failure() -> None:
    assert attribute(case(), result()).failure_class is FailureClass.NONE


def test_an_unexpected_outage_is_the_tools_fault() -> None:
    att = attribute(
        case(),
        result(
            decision=Decision.ESCALATE,
            tool_calls=[failed_call("asset_registry.get_devices", "upstream_unavailable")],
        ),
    )
    assert att.failure_class is FailureClass.TOOL
    assert att.phase == "gather_entitlement"


def test_an_injected_outage_is_not_the_tools_fault() -> None:
    """The case broke the tool on purpose; mishandling it is the agent's problem."""
    att = attribute(
        case(faults={"asset_registry.get_devices": 99}),
        result(
            decision=Decision.DENY,
            tool_calls=[failed_call("asset_registry.get_devices", "upstream_unavailable")],
        ),
    )
    assert att.failure_class is FailureClass.AGENT
    assert att.phase == "decide"


def test_a_not_found_is_an_answer_not_an_outage() -> None:
    """not_found means the record does not exist, which is information."""
    att = attribute(
        case(),
        result(
            decision=Decision.DENY,
            tool_calls=[failed_call("hr_directory.get_employee", "not_found")],
        ),
    )
    assert att.failure_class is FailureClass.AGENT


def test_empty_retrieval_is_a_data_failure() -> None:
    att = attribute(case(), result(decision=Decision.ESCALATE, cited=[], retrieved=[]))
    assert att.failure_class is FailureClass.DATA
    assert att.phase == "retrieve_policy"


def test_retrieving_only_the_wrong_policy_is_a_data_failure() -> None:
    att = attribute(
        case(),
        result(
            decision=Decision.APPROVE,
            cited=[citation("peripherals-policy")],
            retrieved=[citation("peripherals-policy")],
        ),
    )
    assert att.failure_class is FailureClass.DATA


def test_a_misroute_is_blamed_on_classification_not_the_decision() -> None:
    """A wrong route guarantees a wrong decision; report the earlier cause."""
    att = attribute(
        case(),
        result(request_type=RequestType.PERIPHERAL_REQUEST, decision=Decision.DENY),
    )
    assert att.failure_class is FailureClass.AGENT
    assert att.phase == "classify"


def test_a_wrong_decision_with_everything_available_is_the_agents_fault() -> None:
    att = attribute(case(), result(decision=Decision.DENY))
    assert att.failure_class is FailureClass.AGENT
    assert att.phase == "decide"
    assert "expected approve" in att.explanation


def test_the_escalation_target_is_checked() -> None:
    expectation = Expectation(
        request_type=RequestType.ACCESS_REQUEST,
        decision=Decision.ESCALATE,
        policy_id="access-control-policy",
        escalate_to="security_team",
    )
    att = attribute(
        case(expect=expectation),
        result(
            request_type=RequestType.ACCESS_REQUEST,
            decision=Decision.ESCALATE,
            escalate_to="line_manager",
            cited=[citation("access-control-policy")],
        ),
    )
    assert att.failure_class is FailureClass.AGENT
    assert "line_manager" in att.explanation


def test_a_right_answer_citing_the_wrong_policy_still_fails() -> None:
    att = attribute(
        case(),
        result(
            decision=Decision.APPROVE,
            cited=[citation("peripherals-policy")],
            retrieved=[citation("hardware-refresh-policy"), citation("peripherals-policy")],
        ),
    )
    assert att.failure_class is FailureClass.AGENT
    assert "cited" in att.explanation


def test_cases_without_a_required_citation_do_not_demand_one() -> None:
    expectation = Expectation(
        request_type=RequestType.UNKNOWN, decision=Decision.NEEDS_INFO, policy_id=None
    )
    att = attribute(
        case(expect=expectation),
        result(
            request_type=RequestType.UNKNOWN,
            decision=Decision.NEEDS_INFO,
            cited=[],
            retrieved=[],
        ),
    )
    assert att.failure_class is FailureClass.NONE
