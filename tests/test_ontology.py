from __future__ import annotations

import pytest

from deskgraph.ontology.graph import OntologyError, ServiceDeskOntology


def test_loads_and_validates(ontology: ServiceDeskOntology) -> None:
    assert ontology.stats()["triples"] > 100


def test_validation_rejects_a_leaf_class_without_a_registry_key(tmp_path) -> None:
    source = ServiceDeskOntology().path.read_text(encoding="utf-8")
    broken = source.replace('sd:Dock     sd:deviceKey "dock"     ;', "sd:Dock")
    path = tmp_path / "broken.ttl"
    path.write_text(broken, encoding="utf-8")
    with pytest.raises(OntologyError, match="deviceKey"):
        ServiceDeskOntology(path)


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("my macbook is slow", "laptop"),
        ("the thinkpad will not charge", "laptop"),
        ("i want a second screen", "monitor"),
        ("requesting a display", "monitor"),
        ("need a dock for my desk", "dock"),
        ("my iphone is old", "phone"),
        ("completely unrelated text", None),
    ],
)
def test_device_class_resolution(ontology: ServiceDeskOntology, phrase: str, expected) -> None:
    assert ontology.device_class_for(phrase) == expected


def test_bare_screen_is_not_a_monitor_synonym(ontology: ServiceDeskOntology) -> None:
    """Regression: "screen recorder" was routed to the peripherals workflow."""
    assert ontology.device_class_for("a licence for a screen recorder") != "monitor"


def test_contractor_laptop_cycle_is_longer(ontology: ServiceDeskOntology) -> None:
    assert ontology.refresh_cycle_years("laptop", employment_type="full_time") == 3.0
    assert ontology.refresh_cycle_years("laptop", employment_type="contractor") == 4.0


def test_cycle_without_an_override_falls_back(ontology: ServiceDeskOntology) -> None:
    assert ontology.refresh_cycle_years("phone", employment_type="contractor") == 2.0


def test_monitor_entitlement_by_grade(ontology: ServiceDeskOntology) -> None:
    assert ontology.monitor_entitlement("G3") == 1
    assert ontology.monitor_entitlement("G4") == 2
    assert ontology.monitor_entitlement("M1") == 2
    assert ontology.monitor_entitlement("NOT-A-GRADE") is None


def test_access_rules_differ_by_employment_type(ontology: ServiceDeskOntology) -> None:
    permanent = ontology.access_rule("production", employment_type="full_time")
    contractor = ontology.access_rule("production", employment_type="contractor")
    assert permanent.eligible and permanent.requires_security_review
    assert not contractor.eligible


def test_vpn_requires_manager_approval_only_for_non_permanent(
    ontology: ServiceDeskOntology,
) -> None:
    assert not ontology.access_rule("vpn", employment_type="full_time").requires_manager_approval
    assert ontology.access_rule("vpn", employment_type="contractor").requires_manager_approval


def test_unknown_archetype_raises(ontology: ServiceDeskOntology) -> None:
    with pytest.raises(OntologyError):
        ontology.access_rule("teleportation", employment_type="full_time")


def test_governing_policy_mapping(ontology: ServiceDeskOntology) -> None:
    assert ontology.governing_policy("laptop") == "hardware-refresh-policy"
    assert ontology.governing_policy("monitor") == "peripherals-policy"


def test_licensing_thresholds(ontology: ServiceDeskOntology) -> None:
    assert ontology.licence_manager_approval_threshold_inr() == 50000
    assert ontology.paid_licence_allowed("intern") is False
    assert ontology.paid_licence_allowed("full_time") is True
