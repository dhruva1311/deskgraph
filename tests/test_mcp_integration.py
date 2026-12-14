"""The served path must agree with the fast path.

Evaluation runs call the toolset in process. That is only legitimate if the
MCP server returns the same answers, so this module spawns the real server
over stdio and compares. Without it, a green eval would say nothing about
what a deployed client would see.
"""

from __future__ import annotations

import pytest

from deskgraph.agent.tool_client import InProcessToolClient, StdioMCPToolClient
from deskgraph.mcp_server.toolset import TOOL_NAMES

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def mcp_client():  # noqa: ANN201
    client = StdioMCPToolClient()
    yield client
    client.close()


def test_server_advertises_every_tool(mcp_client: StdioMCPToolClient) -> None:
    assert set(mcp_client.list_tools()) == set(TOOL_NAMES)


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("hr_directory.get_employee", {"employee_id": "E-1002"}),
        ("hr_directory.get_employee", {"employee_id": "M-2001"}),
        ("asset_registry.get_devices", {"employee_id": "E-1009"}),
        ("asset_registry.get_devices", {"employee_id": "E-1007"}),
        ("asset_registry.get_device", {"asset_id": "A-5002"}),
        ("licence_catalogue.lookup", {"name": "figma"}),
        ("licence_catalogue.lookup", {"name": "not-in-the-catalogue"}),
    ],
)
def test_in_process_and_served_payloads_match(
    mcp_client: StdioMCPToolClient, tool: str, args: dict
) -> None:
    direct, direct_record = InProcessToolClient().call(tool, args)
    served, served_record = mcp_client.call(tool, args)
    assert direct_record.ok is served_record.ok
    assert direct == served


def test_errors_survive_the_transport(mcp_client: StdioMCPToolClient) -> None:
    payload, record = mcp_client.call("hr_directory.get_employee", {"employee_id": "E-404"})
    assert payload is None
    assert record.ok is False
    assert record.error_code == "not_found"


def test_server_side_faults_are_reported_with_their_attempt_count() -> None:
    """A tool broken inside the server must look broken to the client."""
    client = StdioMCPToolClient(
        env={"DESKGRAPH_FAULT_TOOLS": "hr_directory.get_employee:99"}
    )
    try:
        payload, record = client.call("hr_directory.get_employee", {"employee_id": "E-1002"})
        assert payload is None
        assert record.error_code == "upstream_unavailable"
        assert record.attempts == 3
    finally:
        client.close()


def test_server_side_transient_faults_recover() -> None:
    client = StdioMCPToolClient(
        env={"DESKGRAPH_FAULT_TOOLS": "hr_directory.get_employee:2"}
    )
    try:
        payload, record = client.call("hr_directory.get_employee", {"employee_id": "E-1002"})
        assert record.ok and record.attempts == 3
        assert payload is not None and payload["name"] == "Rohan Shetty"
    finally:
        client.close()
