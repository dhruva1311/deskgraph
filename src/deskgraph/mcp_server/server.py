"""A Model Context Protocol server over stdio for the service-desk systems.

Run it directly (`python -m deskgraph.mcp_server.server`) and it speaks MCP on
stdin/stdout, so any MCP client can drive it. The agent uses it through
`deskgraph.agent.tool_client.StdioMCPToolClient`.

The credential lives here rather than in the agent. That is the arrangement an
MCP server exists to provide: the client asks for a fact about an employee and
never holds the token that the HR system trusts. A server started without a
real token refuses to run rather than quietly serving unauthenticated calls.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

import mcp.types as types
from mcp.server import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server

from deskgraph.config import Settings
from deskgraph.mcp_server.reliability import FaultInjector
from deskgraph.mcp_server.toolset import TOOL_SPECS, ToolSet

SERVER_NAME = "deskgraph-enterprise-systems"
SERVER_VERSION = "0.1.0"

INSTRUCTIONS = """\
Read-only lookups against the HR directory, the asset registry and the software
licence catalogue, plus one write tool that records an outcome on a ticket.

Tools never raise. A failure is returned as an error payload carrying a stable
machine-readable code: not_found, unauthenticated, upstream_unavailable,
timeout, circuit_open or unknown_tool. Treat upstream_unavailable, timeout and
circuit_open as "the fact is unavailable", not as "the answer is no" — the
access control policy requires escalation to a human in that case rather than
a denial.
"""


def _fault_injector_from_env() -> FaultInjector:
    """Allow the integration tests to break a tool on purpose.

    Format: DESKGRAPH_FAULT_TOOLS="hr_directory.get_employee:2,asset_registry.get_devices:99"
    """
    raw = os.environ.get("DESKGRAPH_FAULT_TOOLS", "").strip()
    if not raw:
        return FaultInjector()
    budget: dict[str, int] = {}
    for part in raw.split(","):
        if ":" not in part:
            continue
        name, _, count = part.partition(":")
        budget[name.strip()] = int(count)
    return FaultInjector(
        fail_tools=budget, fail_with=os.environ.get("DESKGRAPH_FAULT_KIND", "upstream")
    )


def build_server(toolset: ToolSet | None = None) -> Server[Any]:
    settings = Settings.from_env()
    tools = toolset or ToolSet(settings=settings, faults=_fault_injector_from_env())

    async def on_list_tools(
        _ctx: Any, _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=spec.name,
                    description=spec.description,
                    input_schema=spec.input_schema,
                )
                for spec in TOOL_SPECS
            ]
        )

    async def on_call_tool(
        _ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        payload, record = tools.call(
            params.name, dict(params.arguments or {}), token=settings.mcp_auth_token
        )
        envelope: dict[str, Any] = {
            "ok": record.ok,
            "_meta": {
                "tool": record.tool,
                "attempts": record.attempts,
                "duration_ms": record.duration_ms,
            },
        }
        if record.ok:
            envelope["data"] = payload
        else:
            envelope["error"] = {"code": record.error_code, "message": record.error_message}
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(envelope, default=str))],
            is_error=not record.ok,
        )

    return Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        instructions=INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def serve() -> None:
    settings = Settings.from_env()
    if not settings.mcp_auth_token:
        print("refusing to start: DESKGRAPH_MCP_TOKEN is empty", file=sys.stderr)
        raise SystemExit(2)

    server = build_server()
    options = InitializationOptions(
        server_name=SERVER_NAME,
        server_version=SERVER_VERSION,
        capabilities=server.get_capabilities(
            notification_options=NotificationOptions(), experimental_capabilities={}
        ),
        instructions=INSTRUCTIONS,
    )
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, options)


def main() -> None:
    asyncio.run(serve())


if __name__ == "__main__":
    main()
