from __future__ import annotations

import pytest
import yaml

from deskgraph.eval.golden import GoldenError, load_suite, validate_suite


@pytest.fixture(scope="module")
def suite():  # noqa: ANN201
    return load_suite()


def test_the_shipped_suite_is_satisfiable(suite) -> None:
    """Every case must name a real employee and a policy that exists."""
    assert validate_suite(suite) == []


def test_the_suite_is_not_trivially_small(suite) -> None:
    assert len(suite.cases) >= 40


def test_case_ids_are_unique(suite) -> None:
    ids = [c.id for c in suite.cases]
    assert len(ids) == len(set(ids))


def test_every_decision_outcome_is_represented(suite) -> None:
    outcomes = {c.expect.decision.value for c in suite.cases}
    assert outcomes == {"approve", "deny", "escalate", "needs_info"}


def test_every_request_type_is_represented(suite) -> None:
    types = {c.expect.request_type.value for c in suite.cases}
    assert types == {
        "hardware_refresh",
        "peripheral_request",
        "software_licence",
        "access_request",
        "incident",
        "unknown",
    }


def test_degraded_cases_exist_and_expect_escalation(suite) -> None:
    degraded = [c for c in suite.cases if c.faults]
    assert len(degraded) >= 2
    persistent = [c for c in degraded if any(v > 10 for v in c.faults.values())]
    assert persistent, "expected at least one unrecoverable outage case"
    for c in persistent:
        assert c.expect.decision.value == "escalate"


def test_hard_cases_carry_a_reviewer_note(suite) -> None:
    """A hard case without an explanation cannot be reviewed by a domain expert."""
    for c in suite.cases:
        if c.difficulty == "hard":
            assert c.note.strip(), f"{c.id} is marked hard but has no note"


def test_filtering_by_tag(suite) -> None:
    degraded = suite.filter(tags=["degraded"])
    assert degraded and all("degraded" in c.tags for c in degraded)
    rest = suite.filter(exclude_tags=["degraded"])
    assert rest and not any("degraded" in c.tags for c in rest)


def test_validation_catches_an_unknown_employee(tmp_path) -> None:
    with open("golden/tickets.yaml", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["cases"][0]["employee_id"] = "E-DOES-NOT-EXIST"
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    problems = validate_suite(load_suite(path))
    assert any("not in the seed data" in p for p in problems)


def test_validation_catches_a_missing_policy(tmp_path) -> None:
    with open("golden/tickets.yaml", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw["cases"][0]["expect"]["policy_id"] = "no-such-policy"
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    problems = validate_suite(load_suite(path))
    assert any("not in the corpus" in p for p in problems)


def test_a_malformed_suite_is_rejected(tmp_path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("version: 1\ncases: [{id: x}]\n", encoding="utf-8")
    with pytest.raises(GoldenError):
        load_suite(path)
