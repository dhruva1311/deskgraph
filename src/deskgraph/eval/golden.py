"""The golden dataset: loading, validation and the expectation model.

Validation is not ceremony. A golden case that names an employee who is not in
the seed data, or expects a citation from a policy that is not in the corpus,
is unsatisfiable: the agent cannot pass it however well it behaves. Catching
that at load time is what keeps `FailureClass.DATA` rare and meaningful rather
than being the bucket everything confusing falls into.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

from deskgraph.config import DATA_DIR, GOLDEN_DIR
from deskgraph.types import Decision, RequestType, Ticket

GOLDEN_PATH = GOLDEN_DIR / "tickets.yaml"


class Expectation(BaseModel):
    model_config = {"frozen": True}

    request_type: RequestType
    decision: Decision
    policy_id: str | None = None
    escalate_to: str | None = None


class GoldenCase(BaseModel):
    model_config = {"frozen": True}

    id: str
    employee_id: str
    subject: str
    body: str
    expect: Expectation
    faults: dict[str, int] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    difficulty: str = "medium"
    note: str = ""

    def to_ticket(self, *, submitted_at: datetime | None = None) -> Ticket:
        return Ticket(
            ticket_id=self.id,
            employee_id=self.employee_id,
            subject=self.subject,
            body=self.body.strip(),
            submitted_at=submitted_at or datetime(2026, 12, 1, 9, 0, 0),
        )


class GoldenSuite(BaseModel):
    model_config = {"frozen": True}

    version: int
    reviewed_by: str
    asof: date
    cases: list[GoldenCase]

    def by_id(self, case_id: str) -> GoldenCase | None:
        return next((c for c in self.cases if c.id == case_id), None)

    def filter(
        self, *, tags: list[str] | None = None, exclude_tags: list[str] | None = None
    ) -> list[GoldenCase]:
        cases = self.cases
        if tags:
            cases = [c for c in cases if any(t in c.tags for t in tags)]
        if exclude_tags:
            cases = [c for c in cases if not any(t in c.tags for t in exclude_tags)]
        return cases


class GoldenError(RuntimeError):
    """The dataset cannot be trusted as an oracle."""


def load_suite(path: Path | None = None) -> GoldenSuite:
    path = path or GOLDEN_PATH
    with path.open(encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    try:
        return GoldenSuite.model_validate(raw)
    except ValidationError as exc:
        raise GoldenError(f"{path.name} is not a valid golden suite:\n{exc}") from exc


def validate_suite(suite: GoldenSuite) -> list[str]:
    """Return every reason a case could not be satisfied. Empty means sound."""
    problems: list[str] = []

    seen: set[str] = set()
    for case in suite.cases:
        if case.id in seen:
            problems.append(f"{case.id}: duplicate case id")
        seen.add(case.id)

    with (DATA_DIR / "seed" / "hr_directory.json").open(encoding="utf-8") as fh:
        employees = {row["employee_id"] for row in json.load(fh)["employees"]}

    from deskgraph.rag.documents import load_policies

    policies = {doc.policy_id for doc in load_policies()}

    from deskgraph.mcp_server.toolset import TOOL_NAMES

    for case in suite.cases:
        if case.employee_id not in employees:
            problems.append(f"{case.id}: employee {case.employee_id} is not in the seed data")
        if case.expect.policy_id and case.expect.policy_id not in policies:
            problems.append(
                f"{case.id}: expects a citation from {case.expect.policy_id!r}, "
                "which is not in the corpus"
            )
        for tool in case.faults:
            if tool not in TOOL_NAMES:
                problems.append(f"{case.id}: injects a fault into unknown tool {tool!r}")
        if case.expect.decision is Decision.ESCALATE and not case.expect.escalate_to:
            problems.append(f"{case.id}: expects escalate but names no escalate_to")
        if case.expect.request_type is RequestType.UNKNOWN and case.expect.policy_id:
            problems.append(f"{case.id}: an unroutable ticket cannot require a citation")

    return problems
