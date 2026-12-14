"""How the agent reaches the enterprise systems.

Two clients implement the same protocol:

* `InProcessToolClient` calls `ToolSet` directly. Used by unit tests and by
  evaluation runs, where spawning a subprocess per ticket would dominate the
  measurement.
* `StdioMCPToolClient` speaks MCP to the server in
  `deskgraph.mcp_server.server` over a stdio subprocess. This is the path a
  real deployment uses.

`tests/test_mcp_integration.py` asserts the two return identical payloads for
the same arguments, which is what entitles the fast path to stand in for the
served one.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any, Protocol, runtime_checkable

from deskgraph.config import Settings
from deskgraph.mcp_server.toolset import ToolSet
from deskgraph.types import ToolCallRecord


@runtime_checkable
class ToolClient(Protocol):
    """Everything the agent is allowed to assume about its tools."""

    def call(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> tuple[Any, ToolCallRecord]:
        """Return a payload and a record. Must not raise for tool failures."""
        ...

    def close(self) -> None: ...


class InProcessToolClient:
    """Direct calls into the toolset, no transport."""

    def __init__(self, toolset: ToolSet | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.toolset = toolset or ToolSet(settings=self.settings)

    def call(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> tuple[Any, ToolCallRecord]:
        return self.toolset.call(
            name, dict(arguments or {}), token=self.settings.mcp_auth_token
        )

    def close(self) -> None:  # noqa: D102 - nothing to release
        return None

    def __enter__(self) -> InProcessToolClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class MCPConnectionError(RuntimeError):
    """The server could not be started or the handshake failed."""


class StdioMCPToolClient:
    """A synchronous facade over an async MCP stdio session.

    The agent graph is synchronous, and making it async purely to accommodate
    a transport would push that choice into every node and every test. Instead
    the session lives on its own event loop in a daemon thread and calls are
    marshalled onto it. One subprocess and one handshake are paid for per
    client, not per tool call.
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        command: str | None = None,
        args: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        startup_timeout_s: float = 30.0,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._command = command or sys.executable
        self._args = list(args or ["-m", "deskgraph.mcp_server.server"])
        self._env = {**os.environ, **(env or {})}
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._session: Any = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, name="deskgraph-mcp-client", daemon=True
        )
        self._thread.start()
        if not self._ready.wait(startup_timeout_s):
            raise MCPConnectionError(f"MCP server did not start within {startup_timeout_s}s")
        if self._error is not None:
            raise MCPConnectionError(str(self._error)) from self._error

    # ------------------------------------------------------------- plumbing

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._session_lifetime())
        except BaseException as exc:  # noqa: BLE001 - surfaced to the constructor
            self._error = exc
            self._ready.set()
        finally:
            self._loop.close()

    async def _session_lifetime(self) -> None:
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        params = StdioServerParameters(command=self._command, args=self._args, env=self._env)
        try:
            async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                self._session = session
                self._ready.set()
                while not self._stop.is_set():
                    await asyncio.sleep(0.02)
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            self._ready.set()
            raise

    # ----------------------------------------------------------------- api

    def list_tools(self) -> list[str]:
        async def _list() -> list[str]:
            result = await self._session.list_tools()
            return [str(t.name) for t in result.tools]

        names: list[str] = self._submit(_list())
        return names

    def call(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> tuple[Any, ToolCallRecord]:
        args = dict(arguments or {})
        started = time.perf_counter()

        async def _call() -> Any:
            return await self._session.call_tool(name, args)

        try:
            result = self._submit(_call())
        except Exception as exc:  # noqa: BLE001 - transport faults are tool failures
            return None, ToolCallRecord(
                tool=name,
                arguments=args,
                ok=False,
                attempts=1,
                duration_ms=(time.perf_counter() - started) * 1000,
                error_code="transport_error",
                error_message=str(exc),
            )
        return _decode(name, args, result, (time.perf_counter() - started) * 1000)

    def _submit(self, coro: Any) -> Any:
        if self._session is None:
            raise MCPConnectionError("session is not connected")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=60.0)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=10.0)
        self._session = None

    def __enter__(self) -> StdioMCPToolClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _decode(
    name: str, args: dict[str, Any], result: Any, elapsed_ms: float
) -> tuple[Any, ToolCallRecord]:
    """Unpack the server's JSON envelope back into a payload and a record."""
    text = ""
    for block in getattr(result, "content", []) or []:
        if getattr(block, "type", None) == "text":
            text = block.text
            break
    try:
        envelope = json.loads(text) if text else {}
    except json.JSONDecodeError:
        return None, ToolCallRecord(
            tool=name,
            arguments=args,
            ok=False,
            attempts=1,
            duration_ms=elapsed_ms,
            error_code="malformed_response",
            error_message=text[:200],
        )

    meta = envelope.get("_meta", {})
    attempts = int(meta.get("attempts", 1))
    if envelope.get("ok"):
        return envelope.get("data"), ToolCallRecord(
            tool=name,
            arguments=args,
            ok=True,
            attempts=attempts,
            duration_ms=elapsed_ms,
            result_summary=str(meta.get("duration_ms", "")),
        )
    err = envelope.get("error", {}) or {}
    return None, ToolCallRecord(
        tool=name,
        arguments=args,
        ok=False,
        attempts=attempts,
        duration_ms=elapsed_ms,
        error_code=err.get("code", "unknown"),
        error_message=err.get("message", ""),
    )
