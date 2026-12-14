"""The canonical tool layer.

There is exactly one implementation of each tool. The MCP server in
`server.py` exposes it over stdio, and `InProcessToolClient` calls it directly
for fast tests and evaluation runs. Having one implementation is what makes
the in-process path trustworthy: if the two could drift, a green eval run over
the fast path would say nothing about the served one, so the integration test
asserts that both return byte-identical payloads for the same arguments.

Every call returns a `ToolCallRecord` alongside the payload, successful or
not. The record is the raw material for failure attribution.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from deskgraph.config import RetryPolicy, Settings
from deskgraph.mcp_server.backends import (
    AssetRegistry,
    HRDirectory,
    LicenceCatalogue,
    TicketSystem,
)
from deskgraph.mcp_server.reliability import (
    CircuitBreaker,
    FaultInjector,
    ToolError,
    require_auth,
    resilient_call,
)
from deskgraph.types import ToolCallRecord


@dataclass(frozen=True)
class ToolSpec:
    """An MCP tool declaration.

    The schema is written out by hand rather than derived from a signature so
    that the description an LLM reads and the validation the server applies
    cannot drift apart.
    """

    name: str
    description: str
    input_schema: dict[str, Any]


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="hr_directory.get_employee",
        description=(
            "Look up one employee's HR record: grade, department, employment type, "
            "manager and location. Returns not_found if the employee id is unknown."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "employee_id": {"type": "string", "description": "e.g. E-1002 or M-2001"}
            },
            "required": ["employee_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="asset_registry.get_devices",
        description=(
            "List the assets currently issued to an employee. Retired, lost and "
            "in-repair assets are excluded unless include_inactive is true."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "employee_id": {"type": "string"},
                "device_class": {
                    "type": "string",
                    "description": "Optional filter, e.g. laptop, monitor, phone, dock.",
                },
                "include_inactive": {"type": "boolean", "default": False},
            },
            "required": ["employee_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="asset_registry.get_device",
        description="Fetch a single asset by its asset tag, e.g. A-5002.",
        input_schema={
            "type": "object",
            "properties": {"asset_id": {"type": "string"}},
            "required": ["asset_id"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="licence_catalogue.lookup",
        description=(
            "Look up a software licence by name. Software that is not in the "
            "approved catalogue returns approved_catalogue=false with a standing "
            "security review flag rather than an error."
        ),
        input_schema={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name="ticket_system.update_ticket",
        description="Record an outcome against a ticket. The only write tool.",
        input_schema={
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string"},
                "status": {
                    "type": "string",
                    "enum": ["approved", "declined", "escalated", "awaiting_info"],
                },
                "note": {"type": "string"},
            },
            "required": ["ticket_id", "status", "note"],
            "additionalProperties": False,
        },
    ),
)

TOOL_NAMES: tuple[str, ...] = tuple(spec.name for spec in TOOL_SPECS)


@dataclass
class ToolSet:
    """Auth, retry, circuit breaking and recording around the fake systems."""

    settings: Settings = field(default_factory=Settings)
    faults: FaultInjector = field(default_factory=FaultInjector)
    hr: HRDirectory = field(init=False)
    assets: AssetRegistry = field(init=False)
    licences: LicenceCatalogue = field(init=False)
    tickets: TicketSystem = field(init=False)
    _breakers: dict[str, CircuitBreaker] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.hr = HRDirectory(faults=self.faults)
        self.assets = AssetRegistry(faults=self.faults)
        self.licences = LicenceCatalogue(faults=self.faults)
        self.tickets = TicketSystem(faults=self.faults)

    # ------------------------------------------------------------ dispatch

    def _handlers(self) -> dict[str, Callable[..., Any]]:
        return {
            "hr_directory.get_employee": self.hr.get_employee,
            "asset_registry.get_devices": self.assets.get_devices,
            "asset_registry.get_device": self.assets.get_device,
            "licence_catalogue.lookup": self.licences.lookup,
            "ticket_system.update_ticket": self.tickets.update_ticket,
        }

    def _breaker(self, name: str) -> CircuitBreaker:
        return self._breakers.setdefault(name, CircuitBreaker())

    def call(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        token: str | None = None,
        policy: RetryPolicy | None = None,
    ) -> tuple[Any, ToolCallRecord]:
        """Invoke a tool. Never raises; failures come back in the record.

        An unknown tool name and a bad token are both answered the same way as
        an upstream outage, because from the agent's point of view they are the
        same kind of event: the fact it asked for is unavailable, and guessing
        is not an option.
        """
        args = dict(arguments or {})
        policy = policy or self.settings.retry

        def record(
            ok: bool,
            *,
            attempts: int,
            duration_ms: float,
            error: ToolError | None = None,
            summary: str | None = None,
        ) -> ToolCallRecord:
            return ToolCallRecord(
                tool=name,
                arguments=args,
                ok=ok,
                attempts=attempts,
                duration_ms=round(duration_ms, 3),
                error_code=error.code if error else None,
                error_message=error.message if error else None,
                result_summary=summary,
            )

        try:
            require_auth(token, self.settings.mcp_auth_token)
        except ToolError as exc:
            return None, record(False, attempts=1, duration_ms=0.0, error=exc)

        handler = self._handlers().get(name)
        if handler is None:
            err = ToolError("unknown_tool", f"no tool named {name!r}")
            return None, record(False, attempts=1, duration_ms=0.0, error=err)

        outcome = resilient_call(
            lambda: handler(**args),
            policy=policy,
            breaker=self._breaker(name),
        )
        if not outcome.ok:
            return None, record(
                False,
                attempts=outcome.attempts,
                duration_ms=outcome.duration_ms,
                error=outcome.error,
            )
        return outcome.value, record(
            True,
            attempts=outcome.attempts,
            duration_ms=outcome.duration_ms,
            summary=_summarise(outcome.value),
        )


def _summarise(value: Any) -> str:
    if isinstance(value, list):
        return f"{len(value)} row(s)"
    if isinstance(value, dict):
        keys = ", ".join(sorted(value)[:4])
        return f"object({keys})"
    return type(value).__name__
