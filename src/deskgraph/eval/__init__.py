"""Golden-dataset evaluation with failure attribution."""

from deskgraph.eval.attribution import Attribution, attribute
from deskgraph.eval.golden import GoldenCase, GoldenSuite, load_suite, validate_suite
from deskgraph.eval.harness import CaseOutcome, EvalReport, run_suite
from deskgraph.eval.report import compare, read_report, to_markdown, write_report

__all__ = [
    "Attribution",
    "CaseOutcome",
    "EvalReport",
    "GoldenCase",
    "GoldenSuite",
    "attribute",
    "compare",
    "load_suite",
    "read_report",
    "run_suite",
    "to_markdown",
    "validate_suite",
    "write_report",
]
