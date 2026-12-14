"""A deterministic stand-in for a model.

This is not an LLM and the README says so. It exists because an evaluation
suite that cannot run without a GPU or an API key is one nobody runs. With the
stub, CI executes the whole graph — retrieval, MCP tool calls, the ontology,
the guardrail, the response — and any failure it reports is a failure in that
machinery rather than sampling noise.

The division of labour is the useful part. The stub classifies with keywords
and the ontology's own synonyms, and defers the decision to `PolicyEngine`,
the same component that guards a real model. So a stub run measures everything
except the model, and the gap between a stub run and an Ollama run is exactly
the model's contribution. Both numbers are in the README.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from deskgraph.config import DATA_DIR
from deskgraph.llm.base import ClassifyRequest, DecideRequest
from deskgraph.llm.prompts import PROMPT_VERSION
from deskgraph.ontology.graph import ServiceDeskOntology, load_ontology
from deskgraph.types import AgentDecision, Classification, Decision, RequestType

#: Wording that means a service is already broken. Checked before anything
#: else, because the incident policy says a ticket mixing an incident with a
#: request is wholly an incident.
_INCIDENT_PATTERNS = (
    r"\bwon'?t (?:start|boot|turn on|charge)\b",
    r"\bwill not (?:start|boot|turn on|charge)\b",
    r"\bnot (?:starting|booting|turning on|charging|working)\b",
    r"\bno longer (?:starts|boots|works|charges)\b",
    r"\b(?:stopped|has stopped) working\b",
    r"\bdead\b",
    r"\bbricked\b",
    r"\bcracked\b",
    r"\bsmashed\b",
    r"\bbroken\b",
    r"\bbroke\b",
    r"\bstolen\b",
    r"\blost\b",
    # A lost device is rarely reported with the word "lost". These were added
    # after a golden case passed only because the word appeared in the subject
    # line: the body on its own routed to a hardware refresh, which would have
    # started a replacement without anyone wiping the missing machine.
    r"\bcan'?t find\b",
    r"\bcannot find\b",
    r"\bmisplaced\b",
    r"\bwent missing\b",
    r"\bleft (?:my|the|it) [\w ]{0,20}?(?:on|in|at) the\b",
    r"\bcan'?t log ?in\b",
    r"\bcannot log ?in\b",
    r"\blocked out\b",
    r"\bblue screen\b",
    r"\bkernel panic\b",
    r"\bkeeps crashing\b",
    r"\bcrashed\b",
)

_LICENCE_WORDS = (
    "licence",
    "license",
    "subscription",
    "seat",
    "install",
    "procure",
    "buy",
    "purchase",
)

_REFRESH_WORDS = (
    "replace",
    "replacement",
    "refresh",
    "upgrade",
    "new ",
    "newer",
    "swap",
    "due for",
    "eligible",
    "old",
    "ageing",
    "aging",
)

_ACCESS_WORDS = ("access", "permission", "rights", "add me", "onboard me", "grant")


class StubBackend:
    """Keyword and ontology driven; no network, no randomness."""

    name = "stub"
    prompt_version = PROMPT_VERSION

    def __init__(
        self,
        model: str = "deterministic-v1",
        ontology: ServiceDeskOntology | None = None,
        catalogue_path: Path | None = None,
    ) -> None:
        self.model = model
        self.ontology = ontology or load_ontology()
        path = catalogue_path or DATA_DIR / "seed" / "licence_catalogue.json"
        with path.open(encoding="utf-8") as fh:
            self._software = sorted(
                (row["name"].lower() for row in json.load(fh)["licences"]),
                key=len,
                reverse=True,
            )

    # ------------------------------------------------------------ classify

    def classify(self, request: ClassifyRequest) -> Classification:
        text = request.ticket_text.lower()

        if any(re.search(p, text) for p in _INCIDENT_PATTERNS):
            return Classification(
                request_type=RequestType.INCIDENT,
                confidence=0.92,
                device_class=self.ontology.device_class_for(text),
                rationale="Wording describes a service that is already broken.",
            )

        software = self._software_in(text)
        if software:
            return Classification(
                request_type=RequestType.SOFTWARE_LICENCE,
                confidence=0.9,
                software_name=software,
                rationale=f"Names a catalogue product ({software}).",
            )

        access_target = self.ontology.access_archetype_for(text)
        if access_target and any(w in text for w in _ACCESS_WORDS):
            return Classification(
                request_type=RequestType.ACCESS_REQUEST,
                confidence=0.88,
                access_target=access_target,
                rationale="Asks to be granted access to a named system.",
            )

        device = self.ontology.device_class_for(text)
        if device in {"monitor", "dock", "headset", "keyboard", "mouse"}:
            return Classification(
                request_type=RequestType.PERIPHERAL_REQUEST,
                confidence=0.86,
                device_class=device,
                rationale=f"Asks for a {device}, which is a peripheral.",
            )
        if device in {"laptop", "desktop", "phone", "tablet"}:
            if any(w in text for w in _REFRESH_WORDS):
                return Classification(
                    request_type=RequestType.HARDWARE_REFRESH,
                    confidence=0.87,
                    device_class=device,
                    rationale=f"Asks to replace or upgrade a {device}.",
                )
            return Classification(
                request_type=RequestType.HARDWARE_REFRESH,
                confidence=0.6,
                device_class=device,
                rationale=f"Mentions a {device} without saying what is wanted.",
            )

        if any(w in text for w in _LICENCE_WORDS):
            return Classification(
                request_type=RequestType.SOFTWARE_LICENCE,
                confidence=0.5,
                rationale="Mentions buying or installing software but names no product.",
            )

        return Classification(
            request_type=RequestType.UNKNOWN,
            confidence=0.25,
            rationale="No service-desk workflow matched.",
        )

    def _software_in(self, text: str) -> str | None:
        for name in self._software:
            if name in text:
                return str(name)
        return None

    # -------------------------------------------------------------- decide

    def decide(self, request: DecideRequest) -> AgentDecision:
        """Defer to the policy engine's verdict, already computed by the node.

        The entitlement summary the node passes in carries the engine's
        verdict, so the stub's job is to dress it as a model reply: pick the
        citations it was shown and report high confidence. A real backend has
        to reach the same conclusion from the excerpts alone.
        """
        verdict_line = next(
            (ln for ln in request.facts_summary.splitlines() if ln.startswith("entailed:")),
            "",
        )
        _, _, encoded = verdict_line.partition("entailed:")
        decision_value, _, reason = encoded.strip().partition("|")
        try:
            decision = Decision(decision_value.strip())
        except ValueError:
            decision = Decision.ESCALATE
            reason = "The entailed outcome could not be read."

        escalate_to = None
        if decision is Decision.ESCALATE:
            escalate_to = next(
                (
                    ln.split(":", 1)[1].strip()
                    for ln in request.facts_summary.splitlines()
                    if ln.startswith("escalate_to:")
                ),
                "service_desk_human",
            )

        return AgentDecision(
            decision=decision,
            confidence=0.95,
            rationale=reason.strip() or "Assessed against the cited policy.",
            citations=list(request.citations[:2]),
            escalate_to=escalate_to,
        )
