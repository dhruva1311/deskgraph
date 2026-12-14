# Where a fact belongs

Every fact this system knows lives in exactly one of four places. Putting one
in the wrong place is not a style question: it decides whether the fact can be
cited to an employee, whether changing it needs a deploy, who is allowed to
change it, and whether getting it wrong is detectable.

This document is the decision rule and the log of what was decided. New facts
get added to the log with the reasoning, not just the outcome.

## The four places

| Place | Holds | Changed by | Cost of being wrong |
| --- | --- | --- | --- |
| **Ontology** (`service_desk.ttl`) | Structural facts with exactly one correct value: class hierarchy, refresh cycles, grade caps, which archetype needs which approval | Anyone who can edit Turtle; validated at load | Caught by `ServiceDeskOntology.validate()` or by the golden suite |
| **Policy corpus** (`data/policies/`) | The prose an employee is entitled to be shown | Policy owners, in markdown | Visible: the citation shown is the text that exists |
| **Policy engine** (`policy_engine.py`) | The procedure that combines facts into an outcome | Engineers, with tests | Caught by the golden suite |
| **Prompt** (`prompts.py`) | Task framing, output schema, routing hints | Engineers, versioned | Caught by the golden suite, attributed to `agent/classify` or `agent/decide` |

## The rule

Ask three questions in order.

1. **Does this fact have exactly one correct value that someone could check
   against a table?** If yes it goes in the **ontology**. A laptop refresh
   cycle is three years. There is no judgement in that, and a model that
   re-derives it from prose on every ticket is slower, costs more, and is
   wrong a small fraction of the time with no way to know which tickets.

2. **Does an employee need to be shown this in the policy's own words?** If
   yes it goes in the **corpus** and must be retrievable. "Battery health
   between 60 and 80 percent is considered normal wear" is a sentence someone
   will want to read when they are told no.

3. **Is it a procedure over facts rather than a fact?** If yes it goes in the
   **policy engine**. "Approve if past the cycle, else approve if the battery
   is below threshold, else deny" is three ontology lookups and two
   comparisons.

Anything left is prompt material, and in practice that is only the shape of
the task and the shape of the answer.

## The log

| Fact | Placed in | Why | Open question |
| --- | --- | --- | --- |
| Laptop / desktop / phone / tablet refresh cycles | Ontology | One correct number per class; read by the engine and never by the model | — |
| Contractor laptop cycle of 4 years | Ontology, as an override property | It is the same kind of fact as the base cycle, and modelling it as an override keeps the exception next to the rule | Should employment type become a first-class dimension if a third variation appears? |
| Battery threshold of 60 percent | Ontology | A number with one correct value | — |
| "Battery health between 60 and 80 percent is normal wear" | Corpus only | Nothing reads it; it exists to be quoted to someone who was declined | — |
| Monitor caps by grade | Ontology | A table, literally rendered as a table in the policy too | — |
| Dock / keyboard / mouse / headset entitlement of 1 | Ontology, as `standardEntitlement` | Same shape as the monitor cap but grade-independent | — |
| Licence cost threshold of INR 50,000 | Ontology | One number, referenced by the engine | Thresholds change yearly; a version-dated value may be needed |
| "Interns are not issued paid licences" | Ontology (`paidLicenceAllowed`) **and** corpus | The engine needs the flag; the employee needs the sentence. Deliberate duplication, in two forms that cannot silently disagree, because the golden suite checks both the outcome and the citation | — |
| Which policy governs which device class | Ontology (`governedBy`) | It decides which document a citation must come from, so it has to be exact | — |
| Device and access synonyms ("notebook", "prod db") | Ontology (`skos:altLabel`) | Vocabulary belongs with the thing it names, and a non-engineer can extend it | Substring matching makes short synonyms dangerous — see below |
| The order of the decision rules | Policy engine | A procedure, not a fact | — |
| "Unavailable is not a denial" | Policy engine **and** prompt **and** corpus | The most expensive rule to get wrong, so it is stated three times and pinned by three golden cases | — |
| Severity definitions | Corpus only | Nothing in the automated path reasons over severity; incidents escalate regardless | If severity ever drives routing it moves to the ontology |
| Output schemas | Prompt | The shape of an answer, not a fact about the business | — |

## What this has already caught

**A synonym that was too short.** `"screen"` was an `altLabel` of
`sd:Monitor`. Synonyms are matched as substrings, so a request for "a licence
for a screen recorder" resolved to a monitor and was routed to the peripherals
workflow. The ontology was right to own the vocabulary; the entry was wrong.
Fixed by replacing it with `"second screen"`, `"extra screen"` and friends,
and pinned by `test_bare_screen_is_not_a_monitor_synonym`.

**A policy derived from the wrong place.** The retrieval phase asked the
ontology which policy governed the device class it had been given. For an
employee reporting a lost laptop that produced the hardware refresh policy,
so the escalation was correct but was justified with a clause about refresh
eligibility. The archetype owns the governing policy; the device class is only
a fallback. Pinned by `test_a_lost_device_cites_the_incident_policy`.

Both were found by the evaluation harness, which attributed the first to
`agent/classify` and the second to `data/retrieve_policy` — the right two
places to look.

## Open questions for review

- **Ontology versioning.** The ontology carries `owl:versionInfo`, but nothing
  reads it. When a threshold changes, decisions taken before the change should
  arguably still be explicable under the old value.
- **Who owns the Turtle.** The intent is that a domain expert can edit it.
  That is plausible for entitlement numbers and synonyms, less so for the
  eligibility-rule blank nodes.
- **Duplication between the ontology and the corpus.** Four facts are stated
  in both. The golden suite checks the outcome and the citation separately, so
  a disagreement fails a case rather than passing silently — but nothing
  checks them against each other directly.
