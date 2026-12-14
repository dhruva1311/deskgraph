from __future__ import annotations

import pytest

from deskgraph.config import RetryPolicy
from deskgraph.mcp_server.reliability import (
    AuthError,
    CircuitBreaker,
    FaultInjector,
    NotFoundError,
    ToolError,
    UpstreamError,
    require_auth,
    resilient_call,
)

FAST = RetryPolicy(attempts=3, base_delay_s=0.0, max_delay_s=0.0, jitter=0.0)


def test_successful_call_reports_one_attempt() -> None:
    outcome = resilient_call(lambda: 42, policy=FAST, sleep=lambda _: None)
    assert outcome.ok and outcome.value == 42 and outcome.attempts == 1


def test_retryable_error_is_retried_until_it_succeeds() -> None:
    calls = {"n": 0}

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:
            raise UpstreamError()
        return "ok"

    outcome = resilient_call(flaky, policy=FAST, sleep=lambda _: None)
    assert outcome.ok and outcome.attempts == 3 and calls["n"] == 3


def test_retry_budget_is_finite() -> None:
    outcome = resilient_call(
        lambda: (_ for _ in ()).throw(UpstreamError()), policy=FAST, sleep=lambda _: None
    )
    assert not outcome.ok
    assert outcome.error is not None and outcome.error.code == "upstream_unavailable"


def test_non_retryable_errors_are_not_retried() -> None:
    """Retrying a not_found cannot help and only makes the failure slower."""
    calls = {"n": 0}

    def missing() -> None:
        calls["n"] += 1
        raise NotFoundError("employee E-404")

    outcome = resilient_call(missing, policy=FAST, sleep=lambda _: None)
    assert not outcome.ok and calls["n"] == 1


def test_unexpected_exceptions_become_tool_errors() -> None:
    outcome = resilient_call(
        lambda: (_ for _ in ()).throw(ZeroDivisionError("boom")),
        policy=FAST,
        sleep=lambda _: None,
    )
    assert not outcome.ok
    assert outcome.error is not None and outcome.error.code == "internal_error"


def test_circuit_breaker_opens_and_short_circuits() -> None:
    breaker = CircuitBreaker(threshold=2, cooldown_s=60)
    for _ in range(2):
        resilient_call(
            lambda: (_ for _ in ()).throw(UpstreamError()),
            policy=RetryPolicy(attempts=1, base_delay_s=0.0),
            breaker=breaker,
            sleep=lambda _: None,
        )
    assert breaker.is_open
    outcome = resilient_call(lambda: "would succeed", policy=FAST, breaker=breaker)
    assert not outcome.ok
    assert outcome.error is not None and outcome.error.code == "circuit_open"


def test_circuit_breaker_closes_after_cooldown() -> None:
    breaker = CircuitBreaker(threshold=1, cooldown_s=0.0)
    breaker.record_failure()
    assert not breaker.is_open


def test_auth_rejects_a_wrong_token() -> None:
    require_auth("good", "good")
    with pytest.raises(AuthError):
        require_auth("bad", "good")
    with pytest.raises(AuthError):
        require_auth(None, "good")


def test_fault_injector_exhausts_its_budget() -> None:
    injector = FaultInjector(fail_tools={"a.b": 2})
    for _ in range(2):
        with pytest.raises(ToolError):
            injector.maybe_fail("a.b")
    injector.maybe_fail("a.b")  # budget spent, no longer raises


def test_fault_injector_ignores_other_tools() -> None:
    FaultInjector(fail_tools={"a.b": 5}).maybe_fail("c.d")
