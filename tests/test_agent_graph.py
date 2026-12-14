"""End-to-end behaviour of the compiled graph."""

from __future__ import annotations

import pytest

from deskgraph.types import Decision, RequestType


def test_graph_runs_every_phase_for_a_routable_ticket(make_agent, ticket) -> None:
    agent = make_agent()
    result = agent.run(
        ticket("E-1002", "My ThinkPad is over five years old. Am I due a replacement?")
    )
    assert result.phases_run == [
        "classify",
        "gather_entitlement",
        "retrieve_policy",
        "decide",
        "respond",
    ]
    assert not result.graph_errors


def test_an_unroutable_ticket_short_circuits_to_respond(make_agent, ticket) -> None:
    agent = make_agent()
    result = agent.run(ticket("E-1001", "Is the canteen open on Saturday?"))
    assert result.phases_run == ["classify", "respond"]
    assert result.classification.request_type is RequestType.UNKNOWN
    assert result.decision.decision is Decision.NEEDS_INFO
    assert not any(c.tool.startswith("hr_directory") for c in result.tool_calls)


def test_every_answered_ticket_carries_a_citation(make_agent, ticket) -> None:
    agent = make_agent()
    for employee, body in [
        ("E-1002", "My ThinkPad is over five years old. Am I due a replacement?"),
        ("E-1001", "Could I get a second screen for my desk?"),
        ("E-1001", "Please buy me a Figma licence."),
    ]:
        result = agent.run(ticket(employee, body))
        assert result.decision.citations, f"{body!r} answered without a citation"


def test_the_outcome_is_written_back_to_the_ticket(make_agent, ticket) -> None:
    agent = make_agent()
    result = agent.run(ticket("E-1002", "Could I get a dock for my desk?"))
    writes = [c for c in result.tool_calls if c.tool == "ticket_system.update_ticket"]
    assert len(writes) == 1 and writes[0].ok


def test_an_incident_outranks_the_refresh_it_mentions(make_agent, ticket) -> None:
    """The employee really is past their cycle; the incident still wins."""
    agent = make_agent()
    result = agent.run(
        ticket(
            "E-1002",
            "My laptop is over five years old and due a refresh anyway, but this "
            "morning it will not boot at all.",
        )
    )
    assert result.classification.request_type is RequestType.INCIDENT
    assert result.decision.decision is Decision.ESCALATE
    assert {c.policy_id for c in result.decision.citations} == {"incident-escalation-policy"}


def test_a_lost_device_cites_the_incident_policy(make_agent, ticket) -> None:
    """Regression: device-derived routing cited the refresh policy here."""
    agent = make_agent()
    result = agent.run(ticket("E-1007", "I left my laptop on the airport bus yesterday."))
    assert "incident-escalation-policy" in {c.policy_id for c in result.decision.citations}


# -------------------------------------------------------- degraded systems

def test_a_dead_asset_registry_escalates_instead_of_denying(make_agent, ticket) -> None:
    body = "My ThinkPad is over five years old. Am I due a replacement?"
    healthy = make_agent().run(ticket("E-1002", body))
    degraded = make_agent({"asset_registry.get_devices": 99}).run(ticket("E-1002", body))

    assert healthy.decision.decision is Decision.APPROVE
    assert degraded.decision.decision is Decision.ESCALATE
    assert degraded.decision.escalate_to == "service_desk_human"
    assert degraded.entitlement.unresolved


def test_a_dead_hr_directory_escalates(make_agent, ticket) -> None:
    result = make_agent({"hr_directory.get_employee": 99}).run(
        ticket("E-1001", "Could I be set up with VPN access?")
    )
    assert result.decision.decision is Decision.ESCALATE
    assert result.decision.escalate_to == "service_desk_human"


def test_transient_faults_inside_the_retry_budget_are_invisible(make_agent, ticket) -> None:
    body = "My ThinkPad is over five years old. Am I due a replacement?"
    healthy = make_agent().run(ticket("E-1002", body))
    flaky = make_agent({"asset_registry.get_devices": 2}).run(ticket("E-1002", body))
    assert flaky.decision.decision is healthy.decision.decision
    assert any(c.attempts == 3 for c in flaky.tool_calls)


def test_a_tool_failure_is_recorded_even_when_the_answer_is_right(make_agent, ticket) -> None:
    result = make_agent({"asset_registry.get_devices": 2}).run(
        ticket("E-1002", "My ThinkPad is over five years old. Am I due a replacement?")
    )
    assert all(c.ok for c in result.tool_calls)
    assert max(c.attempts for c in result.tool_calls) == 3


# ------------------------------------------------------------- guardrails

def test_a_disagreeing_model_escalates_rather_than_shipping(
    make_agent, ticket, monkeypatch
) -> None:
    """The guardrail, forced: make the model answer the opposite of the rules."""
    from deskgraph.types import AgentDecision

    agent = make_agent()
    real_decide = agent.deps.llm.decide

    def contrary(request):  # noqa: ANN001, ANN202
        proposal = real_decide(request)
        flipped = (
            Decision.DENY if proposal.decision is Decision.APPROVE else Decision.APPROVE
        )
        return AgentDecision(
            decision=flipped,
            confidence=0.99,
            rationale=proposal.rationale,
            citations=proposal.citations,
        )

    monkeypatch.setattr(agent.deps.llm, "decide", contrary)
    result = agent.run(ticket("E-1002", "My ThinkPad is over five years old. Replacement?"))
    assert result.guard_tripped
    assert result.decision.decision is Decision.ESCALATE
    assert result.decision.escalate_to == "service_desk_human"


def test_an_uncited_decision_escalates(make_agent, ticket, monkeypatch) -> None:
    from deskgraph.types import AgentDecision

    agent = make_agent()
    real_decide = agent.deps.llm.decide

    def uncited(request):  # noqa: ANN001, ANN202
        proposal = real_decide(request)
        return AgentDecision(
            decision=proposal.decision,
            confidence=0.99,
            rationale=proposal.rationale,
            citations=[],
        )

    monkeypatch.setattr(agent.deps.llm, "decide", uncited)
    result = agent.run(ticket("E-1002", "My ThinkPad is over five years old. Replacement?"))
    assert result.decision.decision is Decision.ESCALATE
    assert not result.guard_tripped


def test_a_low_confidence_decision_escalates(make_agent, ticket, monkeypatch) -> None:
    from deskgraph.types import AgentDecision

    agent = make_agent()
    real_decide = agent.deps.llm.decide

    def unsure(request):  # noqa: ANN001, ANN202
        proposal = real_decide(request)
        return AgentDecision(
            decision=proposal.decision,
            confidence=0.1,
            rationale=proposal.rationale,
            citations=proposal.citations,
        )

    monkeypatch.setattr(agent.deps.llm, "decide", unsure)
    result = agent.run(ticket("E-1002", "My ThinkPad is over five years old. Replacement?"))
    assert result.decision.decision is Decision.ESCALATE


def test_a_failing_model_does_not_crash_the_graph(make_agent, ticket, monkeypatch) -> None:
    from deskgraph.llm.base import LLMError

    agent = make_agent()

    def broken(_request):  # noqa: ANN001, ANN202
        raise LLMError("model is down")

    monkeypatch.setattr(agent.deps.llm, "decide", broken)
    result = agent.run(ticket("E-1002", "My ThinkPad is over five years old. Replacement?"))
    assert result.decision.decision is Decision.ESCALATE
    assert result.graph_errors


def test_a_failing_classifier_asks_for_detail(make_agent, ticket, monkeypatch) -> None:
    from deskgraph.llm.base import LLMError

    agent = make_agent()

    def broken(_request):  # noqa: ANN001, ANN202
        raise LLMError("classifier is down")

    monkeypatch.setattr(agent.deps.llm, "classify", broken)
    result = agent.run(ticket("E-1002", "My ThinkPad is over five years old. Replacement?"))
    assert result.classification.request_type is RequestType.UNKNOWN
    assert result.decision.decision is Decision.NEEDS_INFO


def test_a_phase_that_raises_is_contained(make_agent, ticket, monkeypatch) -> None:
    """`@phase` must turn an unexpected exception into a recorded error."""
    import deskgraph.agent.nodes.retrieve as retrieve_module

    agent = make_agent()

    def exploding(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("index on fire")

    monkeypatch.setattr(agent.deps.index, "search", exploding)
    _ = retrieve_module
    result = agent.run(ticket("E-1002", "My ThinkPad is over five years old. Replacement?"))
    assert result.graph_errors
    assert result.decision.decision is Decision.ESCALATE


@pytest.mark.parametrize(
    ("employee", "body", "expected"),
    [
        ("E-1002", "My ThinkPad is over five years old. Replacement?", Decision.APPROVE),
        ("E-1004", "My laptop feels slow, could I get a newer one?", Decision.DENY),
        ("E-1005", "My MacBook only holds charge for an hour now.", Decision.APPROVE),
        ("E-1001", "Could I get a second screen for my desk?", Decision.DENY),
        ("E-1002", "Could I get a dock for my desk?", Decision.APPROVE),
        ("E-1008", "Can I install Obsidian for my notes?", Decision.APPROVE),
        ("E-1008", "Could I get a Figma licence?", Decision.DENY),
        ("E-1006", "Could I get access to the production cluster?", Decision.DENY),
        ("E-1002", "Please grant me local admin rights.", Decision.ESCALATE),
    ],
)
def test_representative_outcomes(make_agent, ticket, employee, body, expected) -> None:
    agent = make_agent()
    assert agent.run(ticket(employee, body)).decision.decision is expected
