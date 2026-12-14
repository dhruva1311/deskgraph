# DeskGraph

An IT service-desk agent built as a **LangGraph** state machine over **MCP**
tools, **RAG** retrieval and an **OWL/RDF** ontology — with an evaluation
harness that attributes every failure to the agent, the tool, or the data.

An employee raises a ticket. The agent routes it, gathers checkable facts from
the enterprise systems over a real MCP server, retrieves the governing policy
clause, decides, and answers with a citation — or escalates to a named human
when it should not decide alone.

```
$ deskgraph ask "My ThinkPad is over five years old and really slow. Am I due a replacement?" \
    --employee E-1002

routed as   : hardware_refresh (0.87)
decision    : approve
tools       : hr_directory.get_employee, asset_registry.get_devices, ticket_system.update_ticket
citations   : hardware-refresh-policy § 2. Standard refresh cycles

Your request has been approved. A-5002 is 5.8 years old, at or beyond the
3-year cycle for a laptop. Assessed against hardware-refresh-policy § 2.
Standard refresh cycles.
```

Break the asset registry and the same ticket does not flip to a denial:

```
$ DESKGRAPH_FAULT_TOOLS="asset_registry.get_devices:99" deskgraph ask "..." --employee E-1002

decision    : escalate
escalated to: service_desk_human

Your request has been passed to a human reviewer. An entitlement system was
unavailable, so the request could not be assessed. It is now with a service
desk engineer.
```

---

## Results

48 golden cases, each stating the outcome the written policy entails. Run with
the deterministic stub backend, so this measures the whole system *except* the
model: retrieval, MCP tools, the ontology, the guardrails and the graph.

| Metric | |
| --- | ---: |
| Cases passed | **47 / 48 (97.9%)** |
| Classification accuracy | 100.0% |
| Decision accuracy | 97.9% |
| Citation accuracy | 100.0% |
| Escalation-target accuracy | 93.8% |
| Tool call success rate | 98.4% |
| Latency mean / p95 | 113 ms / 247 ms |

The one failure is deliberate and documented: `SL-09` names a product outside
the catalogue, which the keyword stub has no vocabulary for. It stays in the
suite because the gap between a stub run and a real-model run on the same
cases *is* the model's contribution, and both numbers are reportable.

### What a real model changes

The same 48 cases through `qwen2.5vl:3b` on Ollama, CPU only
([full report](experiments/results/eval-ollama-qwen2.5vl-3b.md)):

| | Stub | qwen2.5vl:3b |
| --- | ---: | ---: |
| Cases passed | 47 / 48 (97.9%) | 38 / 48 (79.2%) |
| Classification accuracy | 100.0% | 95.8% |
| Decision accuracy | 97.9% | 83.3% |
| Citation accuracy | 100.0% | 95.7% |
| Guardrail trip rate | 0.0% | 14.6% |
| Latency mean | 113 ms | 35,573 ms |

A 3.8B model scoring below a keyword stub on a rule-shaped task is the
expected result, and the useful part is *how* it loses. Nine of its ten
failures are over-caution — escalating or asking for more information where
the policy entailed a clear decision — and seven of those are the guardrail
firing, the model having proposed something the policy engine would not
support. **No employee was told "no" on a request the policy allows.**

The tenth is the one that matters. `IN-04` was approved outright when it
should have gone to a human, and the harness attributes it to `classify`,
not to `decide`: the ticket was misrouted to the hardware-refresh workflow,
so the policy engine checked it against the refresh rules and agreed with
the model. **The guardrail protects the decision, not the routing.** It can
only check an answer against the policy it was told applies, and a bad route
hands it the wrong policy. That is an argument for a second check at the
routing boundary, and it is open work rather than something this repository
already solves.

**Retrieval** was tuned against a separate 25-probe set rather than by taste:

| Model | Dim | R@1 | R@3 | MRR | Query |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`BAAI/bge-small-en-v1.5`** | 384 | **0.880** | **1.000** | **0.933** | 89 ms |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 0.880 | 0.960 | 0.923 | 105 ms |
| `sentence-transformers/all-mpnet-base-v2` | 768 | 0.840 | 1.000 | 0.920 | 173 ms |
| `sentence-transformers/paraphrase-MiniLM-L3-v2` | 384 | 0.720 | 0.960 | 0.833 | 190 ms |

The largest model is not the best here: `all-mpnet-base-v2` costs twice the
dimensions and three times the build time to score below a 384-dim model.
Chunking was swept the same way — `markdown_section` at 400/60 won, because
policy sections are already the unit a human quotes and the heading carries
most of the retrievable signal. Full tables in
[`experiments/results/`](experiments/results/).

These are the defaults in `config.py`. Nothing in this repository is the
default because it was written first.

---

## How it works

```mermaid
graph TD;
    __start__([start]):::first
    classify(classify)
    gather_entitlement(gather_entitlement)
    retrieve_policy(retrieve_policy)
    decide(decide)
    respond(respond)
    __end__([end]):::last
    __start__ --> classify;
    classify -.unroutable.-> respond;
    classify --> gather_entitlement;
    gather_entitlement --> retrieve_policy;
    retrieve_policy --> decide;
    decide --> respond;
    respond --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

| Phase | What it does |
| --- | --- |
| `classify` | Routes the ticket to a workflow archetype and normalises the model's free text through the ontology's vocabulary |
| `gather_entitlement` | Calls the MCP tools and the ontology, producing facts that are either complete or honest about what is missing |
| `retrieve_policy` | Retrieves from the governing policy only — by this point the question is which clause applies, not which document |
| `decide` | The model proposes; a deterministic policy engine checks; disagreement escalates |
| `respond` | Composes the reply in Python and writes the outcome back to the ticket |

One conditional edge is the whole of the control flow. Branching per request
type was the first design and produced five near-identical paths that drifted;
the real differences — which tools to call, which policy governs — now live in
`ARCHETYPES` as data, so adding a request type is a registry entry.

### The guardrail

The model proposes a decision. `PolicyEngine` computes what the written policy
entails from the same facts. If they disagree, **neither ships** — the ticket
goes to a human and the disagreement is counted as a guardrail trip, which is
a reported metric.

Three further guards are structural rather than prompt instructions, because a
prompt instruction is a request and these are requirements. A decision
escalates if it carries **no citation**, if **confidence is below the floor**,
or if the **engine disagrees**.

### Unavailable is not a denial

The most expensive mistake this system could make is treating a fact it could
not fetch as a negative one. If the HR directory is down, the answer is not
"you are not entitled to this" — it is "a human needs to look".

That rule is stated in the policy engine, in the prompt and in the corpus, and
is pinned by three golden cases that break a tool on purpose. One of them
breaks it transiently, inside the retry budget, and asserts the answer is
*identical* to the healthy run.

---

## Quickstart

```bash
git clone https://github.com/dhruva1311/deskgraph && cd deskgraph
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

deskgraph validate                       # ontology, corpus and golden suite
deskgraph ask "Could I get a second monitor?" --employee E-1002
deskgraph eval --gate                    # the golden suite, gated on the baseline
pytest -q                                # 169 tests
```

No API key and no GPU. The default backend is a deterministic stub, so the
full graph runs offline.

### With a real model

```bash
deskgraph eval --backend ollama --model qwen2.5:7b
deskgraph eval --backend openai_compat --model gpt-4o-mini \
  --base-url https://api.openai.com/v1
```

Set `DESKGRAPH_LLM_API_KEY` for hosted endpoints. The report records the
backend, model, prompt version, embedding model and chunking strategy, so two
runs are always comparable.

### As an MCP server

```bash
deskgraph serve-mcp     # speaks MCP on stdio; any client can drive it
```

See [`docs/mcp-tools.md`](docs/mcp-tools.md) for the tool contracts, the error
taxonomy, and how to break a tool on purpose.

---

## Evaluation and CI

`deskgraph eval --gate` fails the build on either a drop in any gated metric,
or **any newly failing case even at an unchanged pass rate** — one case fixed
and a different one broken nets to zero on the headline, and that is exactly
the silent movement a gate exists to catch.

Each failure is attributed before it is reported:

1. **Did a tool fail that the case did not deliberately break?** → `tool`.
   Nothing downstream is evidence about the agent.
2. **Could a correct answer have been supported at all?** → `data`.
3. **Otherwise** → `agent`, named by the phase that diverged *first*. A
   misrouted ticket is reported against `classify`, not against the wrong
   decision that inevitably followed it.

The harness found two real bugs in this repository while it was being built:

- Incident tickets mentioning a laptop were escalated correctly but justified
  with the *hardware refresh* policy, because retrieval derived the governing
  document from the device class instead of the archetype. Reported as
  `data/retrieve_policy`.
- A request for "a licence for a screen recorder" was routed to the
  peripherals workflow, because `"screen"` was a substring synonym of
  `sd:Monitor` in the ontology. Reported as `agent/classify`.

Both were reported against the right phase without anyone reading a log.
More in [`docs/evaluation.md`](docs/evaluation.md).

---

## Where a fact lives

Every fact lives in exactly one of four places, and the choice decides whether
it can be cited, who can change it, and whether getting it wrong is
detectable.

| Place | Holds | Example |
| --- | --- | --- |
| **Ontology** | Structural facts with one correct value | Laptop refresh cycle is 3 years, 4 for contractors |
| **Corpus** | Prose an employee is entitled to be shown | "Battery health between 60 and 80 percent is normal wear" |
| **Policy engine** | Procedures over facts | Past cycle, else battery exception, else deny |
| **Prompt** | Task framing and output schema | The JSON shape of a decision |

The prompts contain no policy facts at all. A prompt that restated "laptops
refresh at three years" would be a fourth copy of a number that already exists
in three places.

The full decision rule, the log of what was placed where and why, and the open
questions are in
[`docs/knowledge-placement.md`](docs/knowledge-placement.md).

---

## Layout

```
src/deskgraph/
  agent/          LangGraph phases, archetypes, the policy engine, tool clients
  mcp_server/     the MCP server, tool schemas, retry/breaker/auth, fake systems
  rag/            corpus parsing, 4 chunking strategies, embedders, vector stores
  ontology/       service_desk.ttl and typed SPARQL accessors
  llm/            stub, Ollama and OpenAI-compatible backends; versioned prompts
  eval/           golden suite, attribution, harness, reports and the gate
data/policies/    6 synthetic policy documents
data/seed/        synthetic HR, asset and licence records
golden/           48 golden cases, 3 of which break a tool on purpose
experiments/      chunking sweep, embedding comparison, 25 retrieval probes
docs/             knowledge placement, evaluation, MCP tools, playbook
```

Python 3.11+, fully type-annotated, `mypy --strict` clean, `ruff` clean,
169 tests.

---

## Honest limitations

- **The data is synthetic.** Six policies, fourteen employees, no real person
  or organisation. The architecture is the artefact, not the corpus.
- **48 golden cases is small.** Enough to pin the rules down, not enough to
  separate two good models by a few points.
- **The stub backend is not an LLM.** It is a keyword classifier that defers
  to the policy engine. It exists so CI can run the whole graph hermetically,
  and the README says so wherever its numbers appear.
- **The expectations are the author's.** They are marked
  `reviewed_by: domain-expert-review-2026-12`; in a real deployment that would
  be a named person who owns the policy.
- **The fake enterprise systems are in-memory.** Latency and failure modes are
  simulated deliberately rather than observed, which is what makes the
  degraded-tool cases reproducible and also what makes them unlike production.

## Licence

MIT.
