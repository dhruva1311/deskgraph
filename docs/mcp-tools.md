# The MCP server

`deskgraph.mcp_server.server` is a Model Context Protocol server over stdio.
Run it with `deskgraph serve-mcp` and any MCP client can drive it.

```
deskgraph serve-mcp
# or, to point a client at it directly:
python -m deskgraph.mcp_server.server
```

## Why the agent does not hold the credential

The server reads `DESKGRAPH_MCP_TOKEN` from its own environment and presents
it to the systems behind it. The agent asks for a fact about an employee and
never holds the token the HR system trusts. That separation is most of the
reason to put a tool behind MCP rather than importing it: the client's blast
radius is the tool surface, not the credential.

A server started with an empty token refuses to run rather than quietly
serving unauthenticated calls.

## The tools

| Tool | Reads or writes | Notes |
| --- | --- | --- |
| `hr_directory.get_employee` | read | Grade, department, employment type, manager |
| `asset_registry.get_devices` | read | Excludes retired, lost and in-repair assets unless asked |
| `asset_registry.get_device` | read | By asset tag |
| `licence_catalogue.lookup` | read | A catalogue miss is an answer, not an error |
| `ticket_system.update_ticket` | **write** | The only write tool |

Schemas are hand-written in `toolset.py` with `additionalProperties: false`,
so a misspelled argument is rejected rather than ignored. They are written out
rather than derived from a signature so the description a model reads and the
validation the server applies cannot drift apart.

## Tools never raise

Every call returns either a payload or a structured error, plus a record of
how many attempts it took and how long it took. The error codes are stable:

| Code | Meaning | Retried | How the agent must treat it |
| --- | --- | --- | --- |
| `not_found` | The record does not exist | no | Information. This is an answer. |
| `unauthenticated` | Bad or missing token | no | The fact is unavailable |
| `upstream_unavailable` | Transient fault behind the tool | yes | The fact is unavailable |
| `timeout` | Call exceeded its budget | yes | The fact is unavailable |
| `circuit_open` | Breaker tripped after repeated failure | — | The fact is unavailable |
| `unknown_tool` | No such tool | no | The fact is unavailable |

The distinction between the first row and the rest is the whole point.
"Unavailable" must never be collapsed into "no": section 6 of the access
control policy requires escalation to a human, and three golden cases fail
loudly if that stops happening.

## Reliability

`reliability.py` wraps every call with:

- **Retries** — up to three attempts with exponential backoff and jitter, and
  only for errors that declare themselves retryable. Retrying a `not_found`
  cannot help and would turn a clear signal into a slow one.
- **Timeouts** — per call, surfaced as a retryable `timeout`.
- **A circuit breaker** — per tool, opening after four consecutive failures so
  a system that is already down is not hammered.
- **Auth** — a bearer-token check at the tool boundary rather than inside each
  backend, because the backends model systems that already trust their caller.

## Breaking a tool on purpose

Real outages are not reproducible, so the server accepts a fault budget:

```bash
DESKGRAPH_FAULT_TOOLS="hr_directory.get_employee:2" deskgraph serve-mcp
DESKGRAPH_FAULT_TOOLS="asset_registry.get_devices:99" DESKGRAPH_FAULT_KIND=timeout \
  deskgraph serve-mcp
```

A budget of 2 means the next two calls fail and the third succeeds, which is
how the retry path is tested. A budget of 99 is an outage.

## Two clients, one implementation

`InProcessToolClient` calls the toolset directly and is what unit tests and
evaluation runs use, because spawning a subprocess per ticket would dominate
the measurement. `StdioMCPToolClient` speaks the real protocol and is what a
deployment uses.

The fast path is only legitimate if the served path agrees with it, so
`tests/test_mcp_integration.py` spawns the real server and asserts that both
return identical payloads for the same arguments, including errors and
attempt counts.
