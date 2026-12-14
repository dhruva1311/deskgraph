from __future__ import annotations

from deskgraph.config import Settings
from deskgraph.mcp_server.reliability import FaultInjector
from deskgraph.mcp_server.toolset import TOOL_NAMES, TOOL_SPECS, ToolSet

TOKEN = Settings().mcp_auth_token


def test_every_spec_has_a_handler(toolset: ToolSet) -> None:
    assert set(TOOL_NAMES) == set(toolset._handlers())


def test_every_spec_declares_a_closed_schema() -> None:
    """additionalProperties must be false so a typo'd argument is rejected."""
    for spec in TOOL_SPECS:
        assert spec.input_schema["additionalProperties"] is False
        assert spec.input_schema["required"]
        assert spec.description.strip()


def test_lookup_succeeds_and_records_the_call(toolset: ToolSet) -> None:
    payload, record = toolset.call(
        "hr_directory.get_employee", {"employee_id": "E-1002"}, token=TOKEN
    )
    assert payload["name"] == "Rohan Shetty"
    assert record.ok and record.attempts == 1 and record.error_code is None


def test_missing_record_is_not_found_rather_than_an_outage(toolset: ToolSet) -> None:
    payload, record = toolset.call(
        "hr_directory.get_employee", {"employee_id": "E-9999"}, token=TOKEN
    )
    assert payload is None and record.error_code == "not_found"


def test_bad_token_is_rejected(toolset: ToolSet) -> None:
    _, record = toolset.call(
        "hr_directory.get_employee", {"employee_id": "E-1002"}, token="wrong"
    )
    assert record.error_code == "unauthenticated"


def test_unknown_tool_is_reported_not_raised(toolset: ToolSet) -> None:
    _, record = toolset.call("nope.nope", {}, token=TOKEN)
    assert record.error_code == "unknown_tool"


def test_inactive_assets_are_excluded_by_default(toolset: ToolSet) -> None:
    active, _ = toolset.call(
        "asset_registry.get_devices", {"employee_id": "E-1007"}, token=TOKEN
    )
    everything, _ = toolset.call(
        "asset_registry.get_devices",
        {"employee_id": "E-1007", "include_inactive": True},
        token=TOKEN,
    )
    assert {a["asset_id"] for a in active} == {"A-5007"}
    assert "A-5015" in {a["asset_id"] for a in everything}


def test_off_catalogue_software_is_an_answer_not_an_error(toolset: ToolSet) -> None:
    payload, record = toolset.call(
        "licence_catalogue.lookup", {"name": "Screenpal"}, token=TOKEN
    )
    assert record.ok
    assert payload["approved_catalogue"] is False
    assert payload["security_review_required"] is True


def test_transient_faults_are_absorbed_by_retries() -> None:
    tools = ToolSet(faults=FaultInjector(fail_tools={"hr_directory.get_employee": 2}))
    payload, record = tools.call(
        "hr_directory.get_employee", {"employee_id": "E-1002"}, token=TOKEN
    )
    assert record.ok and record.attempts == 3 and payload is not None


def test_persistent_faults_exhaust_the_budget() -> None:
    tools = ToolSet(faults=FaultInjector(fail_tools={"hr_directory.get_employee": 99}))
    payload, record = tools.call(
        "hr_directory.get_employee", {"employee_id": "E-1002"}, token=TOKEN
    )
    assert payload is None and record.error_code == "upstream_unavailable"


def test_ticket_updates_are_recorded(toolset: ToolSet) -> None:
    toolset.call(
        "ticket_system.update_ticket",
        {"ticket_id": "T-1", "status": "approved", "note": "ok"},
        token=TOKEN,
    )
    assert toolset.tickets.updates[-1]["ticket_id"] == "T-1"
