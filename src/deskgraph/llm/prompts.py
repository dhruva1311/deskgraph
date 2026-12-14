"""Versioned prompts.

`PROMPT_VERSION` is written into every evaluation report. A prompt edit that
changes results therefore shows up as a labelled regression rather than as an
unexplained drift between two runs of "the same" system.

The prompts deliberately contain no policy facts. Thresholds, cycles and
entitlements live in the ontology and the policy engine, and the retrieved
excerpts carry the prose. A prompt that restated "laptops refresh at three
years" would be a fourth copy of that number to keep in step with the other
three.
"""

from __future__ import annotations

from deskgraph.llm.base import ClassifyRequest, DecideRequest

PROMPT_VERSION = "2026-12-15.v3"

CLASSIFY_SYSTEM = """\
You route IT service-desk tickets. Reply with JSON only.

Schema:
{
  "request_type": one of ["hardware_refresh","peripheral_request",
                          "software_licence","access_request","incident","unknown"],
  "confidence": number between 0 and 1,
  "device_class": string or null,
  "software_name": string or null,
  "access_target": string or null,
  "rationale": short string
}

Routing rules:
- An unplanned interruption to a working service is an "incident": a device
  that will not start, a failed login, a lost or stolen device, something
  broken. Urgency alone does not make a request an incident.
- A ticket that mixes an incident with a request is an "incident".
- Replacing or upgrading a laptop, desktop, phone or tablet is
  "hardware_refresh". Set device_class to the device named.
- Asking for a monitor, dock, keyboard, mouse or headset is
  "peripheral_request". Set device_class.
- Asking to buy or install software is "software_licence". Set software_name to
  the product only, without words like "licence" or "subscription".
- Asking to be given access to a system, network or permission is
  "access_request". Set access_target to the thing access is wanted to.
- If none of these fit, use "unknown" with low confidence.
"""

DECIDE_SYSTEM = """\
You decide IT service-desk requests. Reply with JSON only.

Schema:
{
  "decision": one of ["approve","deny","escalate","needs_info"],
  "confidence": number between 0 and 1,
  "rationale": string, two sentences at most, addressed to the employee,
  "citation_ids": array of chunk ids you relied on, drawn only from the
                  excerpts provided,
  "escalate_to": one of ["security_team","line_manager","service_desk_human"] or null
}

Rules you must follow:
- Decide only from the entitlement facts and the policy excerpts given. Do not
  use outside knowledge of how IT departments usually work.
- Every decision must cite at least one excerpt by its chunk id.
- If a fact you need is missing because a system was unavailable, escalate to
  "service_desk_human". Never deny a request because information was missing,
  and never approve one by assuming the missing check would have passed.
- If the employee has not said which device or product they mean, use
  "needs_info".
"""


def build_classify_user(request: ClassifyRequest) -> str:
    return f"Ticket:\n---\n{request.ticket_text.strip()}\n---\n\nJSON:"


def build_decide_user(request: DecideRequest) -> str:
    excerpts = "\n\n".join(
        f"[{c.chunk_id}] ({c.policy_id} — {c.section})\n{c.excerpt}"
        for c in request.citations
    ) or "(no policy excerpts were retrieved)"
    return (
        f"Ticket:\n---\n{request.ticket_text.strip()}\n---\n\n"
        f"Request type: {request.request_type.value}\n\n"
        f"Entitlement facts:\n{request.facts_summary}\n\n"
        f"Policy excerpts:\n{excerpts}\n\nJSON:"
    )
