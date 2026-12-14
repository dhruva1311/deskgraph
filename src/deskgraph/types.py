"""Core domain types.

Every value that crosses a phase boundary in the agent graph is one of these
models. They are deliberately strict: the evaluation harness reads the same
objects the agent produces, so a field that is loose here becomes an
unattributable failure there.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class RequestType(StrEnum):
    """The workflow archetype a ticket is routed to."""

    HARDWARE_REFRESH = "hardware_refresh"
    PERIPHERAL_REQUEST = "peripheral_request"
    SOFTWARE_LICENCE = "software_licence"
    ACCESS_REQUEST = "access_request"
    INCIDENT = "incident"
    UNKNOWN = "unknown"


class Decision(StrEnum):
    """Terminal outcome of the workflow."""

    APPROVE = "approve"
    DENY = "deny"
    ESCALATE = "escalate"
    NEEDS_INFO = "needs_info"


class FailureClass(StrEnum):
    """Where the root cause of a failed evaluation case lies.

    The three values map onto the three things that can be independently
    wrong in a retrieval-augmented, tool-using agent. Keeping them separate
    is what makes a regression actionable: an `AGENT` regression is a code or
    prompt change, a `TOOL` regression is an integration or reliability
    problem, and a `DATA` regression means the corpus, the seed systems or
    the golden case itself is at fault.
    """

    AGENT = "agent"
    TOOL = "tool"
    DATA = "data"
    NONE = "none"


class EmploymentType(StrEnum):
    FULL_TIME = "full_time"
    CONTRACTOR = "contractor"
    INTERN = "intern"


class Employee(BaseModel):
    """A record as returned by the HR directory tool."""

    model_config = {"frozen": True}

    employee_id: str
    name: str
    grade: str
    department: str
    employment_type: EmploymentType
    manager_id: str | None = None
    location: str
    start_date: date


class Asset(BaseModel):
    """A record as returned by the asset registry tool."""

    model_config = {"frozen": True}

    asset_id: str
    owner_id: str
    device_class: str
    model: str
    purchase_date: date
    warranty_end: date
    status: Literal["active", "retired", "lost", "in_repair"]
    battery_health_pct: int | None = None

    def age_years(self, *, asof: date) -> float:
        """Age in years, used against the refresh cycle from the ontology."""
        return (asof - self.purchase_date).days / 365.25


class SoftwareLicence(BaseModel):
    model_config = {"frozen": True}

    name: str
    annual_cost_inr: int
    security_review_required: bool
    approved_catalogue: bool


class Ticket(BaseModel):
    """The unit of work entering the graph."""

    model_config = {"frozen": True}

    ticket_id: str
    employee_id: str
    subject: str
    body: str
    submitted_at: datetime

    @property
    def text(self) -> str:
        return f"{self.subject}\n\n{self.body}"


class Citation(BaseModel):
    """A pointer back into the policy corpus.

    A decision without at least one citation is never returned to an
    employee; the graph escalates instead. Ungrounded approvals are the
    expensive failure mode in this domain, so the guard is structural rather
    than a prompt instruction.
    """

    model_config = {"frozen": True}

    policy_id: str
    section: str
    chunk_id: str
    score: float
    excerpt: str


class ToolCallRecord(BaseModel):
    """One attempt to reach an enterprise system, successful or not.

    The evaluation harness reads these to decide whether a failed case was
    the tool's fault before it blames the agent.
    """

    tool: str
    arguments: dict[str, Any]
    ok: bool
    attempts: int
    duration_ms: float
    error_code: str | None = None
    error_message: str | None = None
    result_summary: str | None = None


class EntitlementFacts(BaseModel):
    """Structured facts assembled from tools plus the ontology.

    This is the boundary between retrieved prose and checkable fact. The
    decide phase is only allowed to reason over this object and the
    citations, never over raw tool payloads.
    """

    employee: Employee | None = None
    assets: list[Asset] = Field(default_factory=list)
    licence: SoftwareLicence | None = None
    entitled_device_classes: list[str] = Field(default_factory=list)
    refresh_cycle_years: float | None = None
    requires_security_review: bool = False
    requires_manager_approval: bool = False
    ontology_notes: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True when nothing the decide phase needs is missing."""
        return self.employee is not None and not self.unresolved


class Classification(BaseModel):
    model_config = {"frozen": True}

    request_type: RequestType
    confidence: float = Field(ge=0.0, le=1.0)
    device_class: str | None = None
    software_name: str | None = None
    access_target: str | None = None
    rationale: str = ""

    @field_validator("device_class", "software_name", "access_target")
    @classmethod
    def _blank_to_none(cls, v: str | None) -> str | None:
        return v or None


class AgentDecision(BaseModel):
    """The decide phase's output, before it is turned into prose."""

    model_config = {"frozen": True}

    decision: Decision
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    citations: list[Citation] = Field(default_factory=list)
    escalate_to: str | None = None


class AgentResult(BaseModel):
    """Everything one run of the graph produced, including its trace.

    `tool_calls` and `retrieved` are not debug output: the attribution logic
    in `deskgraph.eval.attribution` is a pure function of this object, so a
    failure can be explained without re-running the agent.
    """

    ticket_id: str
    classification: Classification
    entitlement: EntitlementFacts
    retrieved: list[Citation] = Field(default_factory=list)
    decision: AgentDecision
    response_text: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    phases_run: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0
    backend: str = "unknown"
    model: str = "unknown"
    prompt_version: str = "unknown"
    graph_errors: list[str] = Field(default_factory=list)
    #: True when the model's proposed decision and the policy engine's
    #: entailed decision disagreed, so the graph escalated instead of
    #: shipping either. Counted rather than merely logged: the rate is the
    #: clearest single signal of how much a given model can be trusted here.
    guard_tripped: bool = False
    engine_decision: str | None = None

    @property
    def tool_failures(self) -> list[ToolCallRecord]:
        return [c for c in self.tool_calls if not c.ok]
