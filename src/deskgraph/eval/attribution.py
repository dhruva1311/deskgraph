"""Deciding whose fault a failed case is.

The rule is a short decision tree over the trace, applied in a fixed order.
Order matters more than cleverness here: an unexpected tool failure explains
everything downstream of it, so asking "did the agent reason badly?" before
"was the data even available?" produces confident nonsense.

    1. Did a tool fail that the case did not deliberately break?
         yes -> TOOL. Nothing downstream is evidence about the agent.
    2. Is the case satisfiable at all - did retrieval surface the policy the
       expectation requires?
         no  -> DATA. The corpus or the index cannot support a correct answer.
    3. Otherwise the facts were available and the policy was in hand.
         -> AGENT, named by the phase that diverged first.

Step 3 reports the earliest diverging phase rather than the final one.
A misrouted ticket produces a wrong decision as a matter of course, and
recording that as a decision failure would send someone to read the wrong
prompt.
"""

from __future__ import annotations

from dataclasses import dataclass

from deskgraph.eval.golden import GoldenCase
from deskgraph.types import AgentResult, FailureClass

#: Error codes that mean "the system could not answer", as opposed to
#: "the system answered, and the answer was no".
_UNAVAILABLE = {"upstream_unavailable", "timeout", "circuit_open", "transport_error"}


@dataclass(frozen=True)
class Attribution:
    failure_class: FailureClass
    phase: str | None
    explanation: str

    @property
    def passed(self) -> bool:
        return self.failure_class is FailureClass.NONE


def _matches(case: GoldenCase, result: AgentResult) -> tuple[bool, bool, bool, bool]:
    """(type_ok, decision_ok, citation_ok, escalation_ok)."""
    type_ok = result.classification.request_type is case.expect.request_type
    decision_ok = result.decision.decision is case.expect.decision

    if case.expect.policy_id is None:
        citation_ok = True
    else:
        cited = {c.policy_id for c in result.decision.citations}
        citation_ok = case.expect.policy_id in cited

    if case.expect.escalate_to is None:
        escalation_ok = True
    else:
        escalation_ok = result.decision.escalate_to == case.expect.escalate_to

    return type_ok, decision_ok, citation_ok, escalation_ok


def attribute(case: GoldenCase, result: AgentResult) -> Attribution:
    type_ok, decision_ok, citation_ok, escalation_ok = _matches(case, result)
    if type_ok and decision_ok and citation_ok and escalation_ok:
        return Attribution(FailureClass.NONE, None, "matched the expectation")

    # 1. Tool failures the case did not ask for.
    uninjected = [
        call
        for call in result.tool_failures
        if call.error_code in _UNAVAILABLE and call.tool not in case.faults
    ]
    if uninjected:
        call = uninjected[0]
        return Attribution(
            FailureClass.TOOL,
            "gather_entitlement",
            f"{call.tool} failed with {call.error_code} after {call.attempts} "
            "attempt(s); this was not an injected fault",
        )

    # 2. Could a correct answer have been supported at all?
    if case.expect.policy_id is not None:
        retrieved_policies = {c.policy_id for c in result.retrieved}
        if not result.retrieved:
            return Attribution(
                FailureClass.DATA,
                "retrieve_policy",
                "retrieval returned nothing, so no answer could have been cited",
            )
        if case.expect.policy_id not in retrieved_policies and type_ok:
            return Attribution(
                FailureClass.DATA,
                "retrieve_policy",
                f"the ticket was routed correctly but {case.expect.policy_id} never "
                f"appeared in the retrieved set (got {sorted(retrieved_policies)}); "
                "the clause is missing from the corpus or unreachable at this top_k",
            )

    # 3. The agent had what it needed.
    if not type_ok:
        return Attribution(
            FailureClass.AGENT,
            "classify",
            f"routed as {result.classification.request_type.value} at "
            f"{result.classification.confidence:.2f}, expected "
            f"{case.expect.request_type.value}",
        )
    if not decision_ok:
        return Attribution(
            FailureClass.AGENT,
            "decide",
            f"decided {result.decision.decision.value}, expected "
            f"{case.expect.decision.value}",
        )
    if not escalation_ok:
        return Attribution(
            FailureClass.AGENT,
            "decide",
            f"escalated to {result.decision.escalate_to!r}, expected "
            f"{case.expect.escalate_to!r}",
        )
    return Attribution(
        FailureClass.AGENT,
        "decide",
        f"answered correctly but cited "
        f"{sorted({c.policy_id for c in result.decision.citations}) or 'nothing'} "
        f"rather than {case.expect.policy_id}",
    )
