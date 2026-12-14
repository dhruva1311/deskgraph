"""Reliability wrappers shared by every MCP tool.

The contract these enforce is the point of the module: a tool never raises
into the agent. It returns either a payload or a `ToolError`, and the attempt
count and latency are recorded either way. That is what lets the evaluation
harness separate "the integration broke" from "the agent reasoned badly"
without guessing.
"""

from __future__ import annotations

import functools
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ParamSpec, TypeVar

from deskgraph.config import RetryPolicy

P = ParamSpec("P")
T = TypeVar("T")


class ToolError(Exception):
    """A structured failure that is returned to the caller, not raised at it."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable

    def to_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message}}


class AuthError(ToolError):
    def __init__(self, message: str = "invalid or missing bearer token") -> None:
        super().__init__("unauthenticated", message, retryable=False)


class NotFoundError(ToolError):
    def __init__(self, what: str) -> None:
        super().__init__("not_found", f"{what} does not exist", retryable=False)


class UpstreamError(ToolError):
    """A transient fault in the system behind the tool."""

    def __init__(self, message: str = "upstream system unavailable") -> None:
        super().__init__("upstream_unavailable", message, retryable=True)


class TimeoutError_(ToolError):
    def __init__(self, seconds: float) -> None:
        super().__init__("timeout", f"call exceeded {seconds}s", retryable=True)


@dataclass
class FaultInjector:
    """Deterministic fault injection, used by the reliability tests and by the
    evaluation harness's degraded-tool profile.

    Real outages are not reproducible, so the only way to assert that the graph
    escalates rather than denies when the asset registry is down is to be able
    to turn the asset registry off on purpose.
    """

    fail_tools: dict[str, int] = field(default_factory=dict)
    fail_with: str = "upstream"
    _seen: dict[str, int] = field(default_factory=dict)

    def maybe_fail(self, tool: str) -> None:
        budget = self.fail_tools.get(tool, 0)
        if budget <= 0:
            return
        seen = self._seen.get(tool, 0)
        if seen >= budget:
            return
        self._seen[tool] = seen + 1
        if self.fail_with == "timeout":
            raise TimeoutError_(0.0)
        if self.fail_with == "auth":
            raise AuthError()
        raise UpstreamError(f"injected fault {seen + 1}/{budget} for {tool}")

    def reset(self) -> None:
        self._seen.clear()


@dataclass
class CircuitBreaker:
    """Stops hammering a system that is already failing.

    Opens after `threshold` consecutive failures and stays open for
    `cooldown_s`. While open, calls fail immediately with `circuit_open`, which
    the attribution logic treats as a tool failure rather than an agent one.
    """

    threshold: int = 4
    cooldown_s: float = 10.0
    _failures: int = 0
    _opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if time.monotonic() - self._opened_at >= self.cooldown_s:
            self._opened_at = None
            self._failures = 0
            return False
        return True

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.threshold:
            self._opened_at = time.monotonic()


@dataclass
class CallOutcome:
    """What `resilient_call` observed, regardless of success."""

    ok: bool
    value: Any = None
    error: ToolError | None = None
    attempts: int = 0
    duration_ms: float = 0.0


def _backoff_delay(attempt: int, policy: RetryPolicy, rng: random.Random) -> float:
    raw = min(policy.base_delay_s * (2 ** (attempt - 1)), policy.max_delay_s)
    return float(raw * (1.0 + rng.uniform(-policy.jitter, policy.jitter)))


def resilient_call(
    fn: Callable[[], T],
    *,
    policy: RetryPolicy,
    breaker: CircuitBreaker | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> CallOutcome:
    """Run `fn` under the retry, timeout and circuit-breaker policy.

    Retries are attempted only for errors that declare themselves retryable.
    Retrying a `not_found` or an auth failure cannot help and would turn a
    clear signal into a slow one.
    """
    rng = rng or random.Random(0xD00D)
    started = time.perf_counter()

    if breaker is not None and breaker.is_open:
        return CallOutcome(
            ok=False,
            error=ToolError("circuit_open", "circuit breaker open", retryable=True),
            attempts=0,
            duration_ms=0.0,
        )

    last: ToolError | None = None
    for attempt in range(1, policy.attempts + 1):
        call_started = time.perf_counter()
        try:
            value = fn()
        except ToolError as exc:
            last = exc
            if breaker is not None:
                breaker.record_failure()
            if not exc.retryable or attempt == policy.attempts:
                break
            sleep(_backoff_delay(attempt, policy, rng))
            continue
        except Exception as exc:  # noqa: BLE001 - deliberately converted, never escapes
            last = ToolError("internal_error", str(exc), retryable=False)
            if breaker is not None:
                breaker.record_failure()
            break
        else:
            elapsed = (time.perf_counter() - call_started) * 1000
            if elapsed > policy.timeout_s * 1000:
                last = TimeoutError_(policy.timeout_s)
                if breaker is not None:
                    breaker.record_failure()
                if attempt == policy.attempts:
                    break
                sleep(_backoff_delay(attempt, policy, rng))
                continue
            if breaker is not None:
                breaker.record_success()
            return CallOutcome(
                ok=True,
                value=value,
                attempts=attempt,
                duration_ms=(time.perf_counter() - started) * 1000,
            )

    return CallOutcome(
        ok=False,
        error=last or ToolError("unknown", "call failed with no error recorded"),
        attempts=policy.attempts if last and last.retryable else 1,
        duration_ms=(time.perf_counter() - started) * 1000,
    )


def require_auth(token: str | None, expected: str) -> None:
    """Bearer-token check applied at the tool boundary.

    Deliberately at the boundary rather than inside each backend: the backends
    model systems that already trust their caller, and the token is what the
    MCP server presents on their behalf.
    """
    if not token or token != expected:
        raise AuthError()


def tool_name(fn: Callable[P, T]) -> str:
    return getattr(fn, "__tool_name__", fn.__name__)


def named_tool(name: str) -> Callable[[Callable[P, T]], Callable[P, T]]:
    def deco(fn: Callable[P, T]) -> Callable[P, T]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            return fn(*args, **kwargs)

        wrapper.__tool_name__ = name  # type: ignore[attr-defined]
        return wrapper

    return deco
