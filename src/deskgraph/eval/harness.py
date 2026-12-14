"""Run the golden suite and produce a report.

Fault-injecting cases get their own agent, because a `FaultInjector` carries
state and a broken asset registry must not leak into the next ticket. Every
other case shares one agent, so the index is built and the model loaded once.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from deskgraph.agent.deps import AgentDeps
from deskgraph.agent.graph import ServiceDeskAgent
from deskgraph.agent.tool_client import InProcessToolClient
from deskgraph.config import Settings
from deskgraph.eval.attribution import Attribution, attribute
from deskgraph.eval.golden import GoldenCase, GoldenSuite, load_suite, validate_suite
from deskgraph.mcp_server.reliability import FaultInjector
from deskgraph.mcp_server.toolset import ToolSet
from deskgraph.rag.index import PolicyIndex
from deskgraph.types import AgentResult, FailureClass


@dataclass
class CaseOutcome:
    case_id: str
    passed: bool
    expected_request_type: str
    actual_request_type: str
    expected_decision: str
    actual_decision: str
    expected_policy_id: str | None
    cited_policy_ids: list[str]
    expected_escalate_to: str | None
    actual_escalate_to: str | None
    failure_class: str
    failure_phase: str | None
    explanation: str
    guard_tripped: bool
    tool_calls: int
    tool_failures: int
    duration_ms: float
    tags: list[str] = field(default_factory=list)
    difficulty: str = "medium"


@dataclass
class EvalReport:
    """Everything needed to compare two runs without rerunning either."""

    run_at: str
    backend: str
    model: str
    prompt_version: str
    embedding_model: str
    chunk_strategy: str
    suite_version: int
    total: int
    passed: int
    classification_accuracy: float
    decision_accuracy: float
    citation_accuracy: float
    escalation_accuracy: float
    tool_success_rate: float
    guard_trip_rate: float
    latency_ms_mean: float
    latency_ms_p95: float
    failures_by_class: dict[str, int]
    failures_by_phase: dict[str, int]
    accuracy_by_difficulty: dict[str, float]
    cases: list[CaseOutcome]

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pass_rate"] = round(self.pass_rate, 4)
        return payload


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(int(round((pct / 100.0) * (len(ordered) - 1))), len(ordered) - 1)
    return ordered[index]


def _build_agent(
    settings: Settings, index: PolicyIndex, faults: dict[str, int] | None
) -> ServiceDeskAgent:
    injector = FaultInjector(fail_tools=dict(faults or {}))
    tools = InProcessToolClient(
        toolset=ToolSet(settings=settings, faults=injector), settings=settings
    )
    return ServiceDeskAgent(AgentDeps(settings=settings, index=index, tools=tools))


def run_suite(
    *,
    settings: Settings | None = None,
    suite: GoldenSuite | None = None,
    index: PolicyIndex | None = None,
    cases: list[GoldenCase] | None = None,
    strict: bool = True,
) -> EvalReport:
    settings = settings or Settings.from_env()
    suite = suite or load_suite()

    problems = validate_suite(suite)
    if problems and strict:
        raise RuntimeError(
            "the golden suite is not satisfiable:\n  - " + "\n  - ".join(problems)
        )

    if index is None:
        index = PolicyIndex(settings=settings)
        index.build()

    selected = cases if cases is not None else suite.cases
    shared = _build_agent(settings, index, None)

    outcomes: list[CaseOutcome] = []
    results: list[AgentResult] = []
    attributions: list[Attribution] = []

    try:
        for case in selected:
            agent = shared if not case.faults else _build_agent(settings, index, case.faults)
            try:
                result = agent.run(case.to_ticket())
            finally:
                if agent is not shared:
                    agent.close()

            attribution = attribute(case, result)
            results.append(result)
            attributions.append(attribution)
            outcomes.append(
                CaseOutcome(
                    case_id=case.id,
                    passed=attribution.passed,
                    expected_request_type=case.expect.request_type.value,
                    actual_request_type=result.classification.request_type.value,
                    expected_decision=case.expect.decision.value,
                    actual_decision=result.decision.decision.value,
                    expected_policy_id=case.expect.policy_id,
                    cited_policy_ids=sorted({c.policy_id for c in result.decision.citations}),
                    expected_escalate_to=case.expect.escalate_to,
                    actual_escalate_to=result.decision.escalate_to,
                    failure_class=attribution.failure_class.value,
                    failure_phase=attribution.phase,
                    explanation=attribution.explanation,
                    guard_tripped=result.guard_tripped,
                    tool_calls=len(result.tool_calls),
                    tool_failures=len(result.tool_failures),
                    duration_ms=result.duration_ms,
                    tags=list(case.tags),
                    difficulty=case.difficulty,
                )
            )
    finally:
        shared.close()

    return _summarise(settings, suite, selected, outcomes, results, attributions)


def _summarise(
    settings: Settings,
    suite: GoldenSuite,
    cases: list[GoldenCase],
    outcomes: list[CaseOutcome],
    results: list[AgentResult],
    attributions: list[Attribution],
) -> EvalReport:
    total = len(outcomes) or 1

    type_hits = sum(
        1 for c, r in zip(cases, results, strict=True)
        if r.classification.request_type is c.expect.request_type
    )
    decision_hits = sum(
        1 for c, r in zip(cases, results, strict=True)
        if r.decision.decision is c.expect.decision
    )
    citation_cases = [
        (c, r) for c, r in zip(cases, results, strict=True) if c.expect.policy_id is not None
    ]
    citation_hits = sum(
        1
        for c, r in citation_cases
        if c.expect.policy_id in {x.policy_id for x in r.decision.citations}
    )
    escalation_cases = [
        (c, r) for c, r in zip(cases, results, strict=True) if c.expect.escalate_to is not None
    ]
    escalation_hits = sum(
        1 for c, r in escalation_cases if r.decision.escalate_to == c.expect.escalate_to
    )

    all_calls = [call for r in results for call in r.tool_calls]
    tool_ok = sum(1 for call in all_calls if call.ok)

    latencies = [r.duration_ms for r in results]

    by_class: dict[str, int] = {}
    by_phase: dict[str, int] = {}
    for att in attributions:
        if att.passed:
            continue
        by_class[att.failure_class.value] = by_class.get(att.failure_class.value, 0) + 1
        if att.phase:
            by_phase[att.phase] = by_phase.get(att.phase, 0) + 1

    by_difficulty: dict[str, float] = {}
    for level in sorted({o.difficulty for o in outcomes}):
        subset = [o for o in outcomes if o.difficulty == level]
        by_difficulty[level] = round(sum(o.passed for o in subset) / len(subset), 4)

    backend = results[0].backend if results else settings.llm_backend
    model = results[0].model if results else settings.llm_model
    prompt_version = results[0].prompt_version if results else "unknown"

    return EvalReport(
        run_at=datetime.now(UTC).isoformat(timespec="seconds"),
        backend=backend,
        model=model,
        prompt_version=prompt_version,
        embedding_model=settings.embedding_model,
        chunk_strategy=settings.chunk_strategy,
        suite_version=suite.version,
        total=len(outcomes),
        passed=sum(1 for o in outcomes if o.passed),
        classification_accuracy=round(type_hits / total, 4),
        decision_accuracy=round(decision_hits / total, 4),
        citation_accuracy=round(citation_hits / (len(citation_cases) or 1), 4),
        escalation_accuracy=round(escalation_hits / (len(escalation_cases) or 1), 4),
        tool_success_rate=round(tool_ok / (len(all_calls) or 1), 4),
        guard_trip_rate=round(sum(1 for r in results if r.guard_tripped) / total, 4),
        latency_ms_mean=round(statistics.fmean(latencies) if latencies else 0.0, 2),
        latency_ms_p95=round(_percentile(latencies, 95), 2),
        failures_by_class=by_class,
        failures_by_phase=by_phase,
        accuracy_by_difficulty=by_difficulty,
        cases=outcomes,
    )


def timed_run(**kwargs: Any) -> tuple[EvalReport, float]:
    started = time.perf_counter()
    report = run_suite(**kwargs)
    return report, time.perf_counter() - started


__all__ = ["CaseOutcome", "EvalReport", "FailureClass", "run_suite", "timed_run"]
