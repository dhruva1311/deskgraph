"""The regression gate.

CI's only job after the tests is to decide whether this run is worse than the
baseline. These tests pin that decision down, including the case that matters
most: a run whose headline numbers are unchanged but whose failures have moved
to different cases.
"""

from __future__ import annotations

import json

from deskgraph.eval.report import compare, read_report, to_markdown, write_report


def report(
    *, pass_rate: float = 1.0, decision: float = 1.0, failing: list[str] | None = None
) -> dict:
    failing = failing or []
    cases = [
        {
            "case_id": cid,
            "passed": False,
            "failure_class": "agent",
            "failure_phase": "decide",
            "explanation": "wrong",
        }
        for cid in failing
    ]
    cases.append(
        {
            "case_id": "OK-1",
            "passed": True,
            "failure_class": "none",
            "failure_phase": None,
            "explanation": "",
        }
    )
    return {
        "backend": "stub",
        "model": "deterministic-v1",
        "prompt_version": "v1",
        "embedding_model": "e",
        "chunk_strategy": "markdown_section",
        "run_at": "2026-12-15T00:00:00+00:00",
        "pass_rate": pass_rate,
        "classification_accuracy": 1.0,
        "decision_accuracy": decision,
        "citation_accuracy": 1.0,
        "escalation_accuracy": 1.0,
        "cases": cases,
    }


def test_an_identical_run_does_not_regress() -> None:
    assert not compare(report(), report()).regressed


def test_a_drop_in_a_gated_metric_regresses() -> None:
    comparison = compare(report(decision=1.0), report(decision=0.9))
    assert comparison.regressed
    assert any(m.regressed and m.metric == "decision_accuracy" for m in comparison.metrics)


def test_an_improvement_does_not_regress() -> None:
    assert not compare(report(decision=0.9), report(decision=1.0)).regressed


def test_a_new_failure_regresses_even_at_the_same_pass_rate() -> None:
    """One case fixed and a different one broken nets to zero on the headline."""
    before = report(pass_rate=0.9, failing=["A-1"])
    after = report(pass_rate=0.9, failing=["B-2"])
    comparison = compare(before, after)
    assert comparison.regressed
    assert [c["case_id"] for c in comparison.newly_failing] == ["B-2"]
    assert comparison.newly_passing == ["A-1"]


def test_a_fixed_case_is_reported_without_regressing() -> None:
    comparison = compare(report(pass_rate=0.9, failing=["A-1"]), report())
    assert not comparison.regressed
    assert comparison.newly_passing == ["A-1"]


def test_the_summary_names_the_broken_case() -> None:
    summary = compare(report(), report(pass_rate=0.9, failing=["C-3"])).summary()
    assert "C-3" in summary
    assert "REGRESSION" in summary or "newly failing" in summary


def test_the_summary_labels_both_runs() -> None:
    summary = compare(report(), report()).summary()
    assert "stub:deterministic-v1" in summary


def test_a_report_round_trips_through_disk(tmp_path) -> None:
    from deskgraph.eval.harness import EvalReport

    payload = EvalReport(
        run_at="now", backend="stub", model="m", prompt_version="v",
        embedding_model="e", chunk_strategy="markdown_section", suite_version=1,
        total=2, passed=1, classification_accuracy=1.0, decision_accuracy=0.5,
        citation_accuracy=1.0, escalation_accuracy=1.0, tool_success_rate=1.0,
        guard_trip_rate=0.0, latency_ms_mean=1.0, latency_ms_p95=2.0,
        failures_by_class={"agent": 1}, failures_by_phase={"decide": 1},
        accuracy_by_difficulty={"easy": 1.0}, cases=[],
    )
    path = write_report(payload, tmp_path / "r.json")
    loaded = read_report(path)
    assert loaded["decision_accuracy"] == 0.5
    assert loaded["pass_rate"] == 0.5
    assert json.loads(path.read_text(encoding="utf-8"))["backend"] == "stub"


def test_markdown_mentions_the_configuration_that_produced_it() -> None:
    from deskgraph.eval.harness import EvalReport

    payload = EvalReport(
        run_at="now", backend="ollama", model="qwen", prompt_version="v9",
        embedding_model="bge", chunk_strategy="markdown_section", suite_version=3,
        total=1, passed=1, classification_accuracy=1.0, decision_accuracy=1.0,
        citation_accuracy=1.0, escalation_accuracy=1.0, tool_success_rate=1.0,
        guard_trip_rate=0.0, latency_ms_mean=1.0, latency_ms_p95=1.0,
        failures_by_class={}, failures_by_phase={}, accuracy_by_difficulty={}, cases=[],
    )
    text = to_markdown(payload)
    for token in ("ollama", "qwen", "v9", "bge"):
        assert token in text
