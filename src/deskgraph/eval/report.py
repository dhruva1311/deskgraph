"""Writing, reading and diffing evaluation reports.

A report is a file, not a console message. CI compares the run it just made
against the baseline committed to the repository, and the gate is the
comparison rather than an absolute threshold: a model version bump or a prompt
edit that costs accuracy fails the build and names the cases it broke.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deskgraph.config import REPORT_DIR
from deskgraph.eval.harness import EvalReport

BASELINE_PATH = REPORT_DIR / "baseline.json"

#: Headline metrics the gate watches. Latency is reported but not gated: it is
#: dominated by whichever machine CI happens to allocate.
GATED_METRICS = (
    "pass_rate",
    "classification_accuracy",
    "decision_accuracy",
    "citation_accuracy",
    "escalation_accuracy",
)

#: Accuracy is allowed to move down by this much before it counts as a
#: regression. With 48 cases one case is about 0.021, so this tolerates
#: nothing: any single case flipping to a failure fails the build.
TOLERANCE = 0.0005


def write_report(report: EvalReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(report.to_dict(), fh, indent=2, sort_keys=False)
        fh.write("\n")
    return path


def read_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return data


@dataclass(frozen=True)
class MetricDelta:
    metric: str
    baseline: float
    current: float

    @property
    def delta(self) -> float:
        return self.current - self.baseline

    @property
    def regressed(self) -> bool:
        return self.delta < -TOLERANCE


@dataclass(frozen=True)
class Comparison:
    metrics: list[MetricDelta]
    newly_failing: list[dict[str, Any]]
    newly_passing: list[str]
    baseline_label: str
    current_label: str

    @property
    def regressed(self) -> bool:
        return any(m.regressed for m in self.metrics) or bool(self.newly_failing)

    def summary(self) -> str:
        lines = [
            f"baseline: {self.baseline_label}",
            f"current:  {self.current_label}",
            "",
            f"{'metric':<26}{'baseline':>10}{'current':>10}{'delta':>10}",
        ]
        for m in self.metrics:
            flag = "  REGRESSION" if m.regressed else ""
            lines.append(
                f"{m.metric:<26}{m.baseline:>10.4f}{m.current:>10.4f}{m.delta:>+10.4f}{flag}"
            )
        if self.newly_failing:
            lines.append("")
            lines.append(f"{len(self.newly_failing)} case(s) newly failing:")
            for case in self.newly_failing:
                lines.append(
                    f"  {case['case_id']:<8} [{case['failure_class']}/{case['failure_phase']}] "
                    f"{case['explanation']}"
                )
        if self.newly_passing:
            lines.append("")
            lines.append(f"{len(self.newly_passing)} case(s) newly passing: "
                         + ", ".join(self.newly_passing))
        return "\n".join(lines)


def _label(data: dict[str, Any]) -> str:
    return (
        f"{data.get('backend')}:{data.get('model')} "
        f"prompt={data.get('prompt_version')} "
        f"embed={data.get('embedding_model')} "
        f"chunks={data.get('chunk_strategy')} "
        f"({data.get('run_at')})"
    )


def compare(baseline: dict[str, Any], current: dict[str, Any]) -> Comparison:
    metrics = [
        MetricDelta(
            metric=name,
            baseline=float(baseline.get(name, 0.0)),
            current=float(current.get(name, 0.0)),
        )
        for name in GATED_METRICS
    ]

    base_failing = {
        c["case_id"]: c for c in baseline.get("cases", []) if not c.get("passed")
    }
    cur_failing = {c["case_id"]: c for c in current.get("cases", []) if not c.get("passed")}

    newly_failing = [c for cid, c in cur_failing.items() if cid not in base_failing]
    newly_passing = sorted(cid for cid in base_failing if cid not in cur_failing)

    return Comparison(
        metrics=metrics,
        newly_failing=sorted(newly_failing, key=lambda c: str(c["case_id"])),
        newly_passing=newly_passing,
        baseline_label=_label(baseline),
        current_label=_label(current),
    )


def to_markdown(report: EvalReport) -> str:
    """A report a human can read in a pull request."""
    failing = [c for c in report.cases if not c.passed]
    lines = [
        "# Evaluation report",
        "",
        f"- **Run** {report.run_at}",
        f"- **Backend** `{report.backend}:{report.model}`",
        f"- **Prompt** `{report.prompt_version}`",
        f"- **Embeddings** `{report.embedding_model}`, chunking `{report.chunk_strategy}`",
        f"- **Suite** v{report.suite_version}, {report.total} cases",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Cases passed | {report.passed}/{report.total} ({report.pass_rate:.1%}) |",
        f"| Classification accuracy | {report.classification_accuracy:.1%} |",
        f"| Decision accuracy | {report.decision_accuracy:.1%} |",
        f"| Citation accuracy | {report.citation_accuracy:.1%} |",
        f"| Escalation-target accuracy | {report.escalation_accuracy:.1%} |",
        f"| Tool call success rate | {report.tool_success_rate:.1%} |",
        f"| Guardrail trip rate | {report.guard_trip_rate:.1%} |",
        f"| Latency mean / p95 | {report.latency_ms_mean:.0f} ms"
        f" / {report.latency_ms_p95:.0f} ms |",
        "",
        "## Accuracy by difficulty",
        "",
        "| Difficulty | Pass rate |",
        "| --- | ---: |",
    ]
    for level, rate in report.accuracy_by_difficulty.items():
        lines.append(f"| {level} | {rate:.1%} |")

    lines += ["", "## Failures by attributed cause", "", "| Cause | Count |", "| --- | ---: |"]
    if report.failures_by_class:
        for cause, count in sorted(report.failures_by_class.items()):
            lines.append(f"| {cause} | {count} |")
    else:
        lines.append("| (none) | 0 |")

    if failing:
        lines += [
            "",
            "## Failing cases",
            "",
            "| Case | Cause | Phase | Explanation |",
            "| --- | --- | --- | --- |",
        ]
        for case in failing:
            lines.append(
                f"| `{case.case_id}` | {case.failure_class} | {case.failure_phase or '-'} "
                f"| {case.explanation} |"
            )
    return "\n".join(lines) + "\n"
