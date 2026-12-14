# Evaluation

The agent is measured by a golden suite of 48 hand-written cases, each stating
the outcome the written policy entails for the synthetic data in `data/seed/`.
Every failure is attributed to one of three causes before it is reported.

## Why attribution

"Accuracy went down" is not actionable. The three things that can independently
be wrong in a retrieval-augmented, tool-using agent have three different
owners:

- **`agent`** — a prompt, a model version, or the graph's own logic.
- **`tool`** — an integration or a reliability problem.
- **`data`** — the corpus, the index, the seed systems, or the golden case.

`deskgraph.eval.attribution` is a pure function of the recorded trace, so a
failure can be explained without re-running anything.

## The decision tree

Applied in this order, and the order carries the argument:

1. **Did a tool fail that the case did not deliberately break?** If so the
   cause is `tool`, and nothing downstream is evidence about the agent. Asking
   "did it reason badly?" before "was the fact even available?" produces
   confident nonsense.
2. **Could a correct answer have been supported?** If retrieval returned
   nothing, or never surfaced the policy the expectation requires while the
   ticket was routed correctly, the cause is `data`.
3. **Otherwise the agent had what it needed.** The cause is `agent`, named by
   the phase that diverged *first* — a misrouted ticket is reported against
   `classify`, not against the wrong decision that inevitably followed.

Error codes matter here. `not_found` means the record does not exist, which is
information; `upstream_unavailable`, `timeout`, `circuit_open` and
`transport_error` mean the fact could not be obtained, which is not.

## Deliberately broken tools

Three cases carry a `faults` block that breaks a tool for that case only.

- **DG-01** is HR-01 with the asset registry down. HR-01 approves; DG-01 must
  escalate. Approving would be guessing and denying would punish an employee
  for an outage.
- **DG-02** is AC-01 with the HR directory down, for the same reason.
- **DG-03** breaks the asset registry twice inside a three-attempt retry
  budget. The call recovers, so the answer must match HR-01 exactly. A case
  that escalates here means retries are not working.

These exist because "unavailable is not a denial" is the single most expensive
mistake this system could make, and it is the kind that only shows up in
production.

## Metrics

| Metric | What it answers |
| --- | --- |
| Pass rate | Did the case match on every dimension at once |
| Classification accuracy | Was the ticket routed to the right workflow |
| Decision accuracy | Was the outcome right |
| Citation accuracy | Was it justified from the governing policy |
| Escalation-target accuracy | Did it reach the right human |
| Tool success rate | Did the integrations hold up |
| Guardrail trip rate | How often the model and the policy engine disagreed |

Citation accuracy is tracked separately on purpose. A right answer citing the
wrong document reads as authoritative and cannot be checked by the person
reading it, so it is scored as a failure rather than a pass with a caveat.

## The regression gate

`deskgraph eval --gate` compares the run against `eval_reports/baseline.json`
and fails on either of:

- a drop in any gated metric beyond a tolerance of 0.0005, which with 48 cases
  is less than one case, so any single case flipping fails the build; or
- **any newly failing case, even at an unchanged pass rate.** One case fixed
  and a different one broken nets to zero on the headline and is exactly the
  kind of silent movement a gate exists to catch.

The report records the backend, the model, the prompt version, the embedding
model and the chunking strategy, so a model version bump that costs accuracy
is labelled rather than mysterious.

## Running it without a model

The default backend is a deterministic stub. It is not an LLM: it classifies
with keywords and the ontology's synonyms, and defers the decision to
`PolicyEngine`. Everything else is real — the MCP tools, the vector index,
the ontology, the guardrail, the response.

That makes CI hermetic, and it makes the measurement decomposable: a stub run
measures the whole system *except* the model, so the gap between a stub run
and a real-model run on the same suite is the model's contribution and nothing
else.

## Retrieval, measured separately

`experiments/probes.yaml` holds 25 probes pairing a question with the section
that answers it. The golden suite would move for a dozen reasons; the probe
set isolates retrieval so a chunking or embedding change can be attributed.
Results live in `experiments/results/`.

## Known gaps

- **48 cases is small.** It is enough to pin the rules down and not enough to
  measure a few points of difference between two good models.
- **One case fails by design.** SL-09 names a product outside the catalogue.
  The stub has no vocabulary for it and asks for detail instead of referring
  it to security. It is kept in the suite because the stub-to-model gap is the
  point.
- **The expectations are mine.** They are marked
  `reviewed_by: domain-expert-review-2026-12`, which in a real deployment would
  be a named person who owns the policy.
