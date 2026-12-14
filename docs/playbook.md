# Playbook

Patterns worth reusing, and the mistakes that produced them. Entries are added
when something is learned, not when something is finished.

## Adding a request type

1. Add a `WorkflowArchetype` to `ARCHETYPES` in `agent/scaffold.py`: which
   tools are worth calling, which policy governs it, and the retrieval query
   template.
2. Add the rule to `PolicyEngine.evaluate`.
3. Add the vocabulary to the ontology, not to the prompt.
4. Add golden cases, including at least one where the answer is counter-
   intuitive.

The graph itself does not change. An earlier design branched per request type
and produced five near-identical paths that drifted apart; the differences
that actually exist are data, and they live in the archetype.

## Patterns

### Propose, then check

The model proposes a decision; a deterministic engine computes what the policy
entails from the same facts. Agreement ships. Disagreement escalates to a
human and is counted as a guardrail trip.

This gives a number that is otherwise hard to get: how often a given model
disagrees with the rules on real tickets. It also means a model swap cannot
silently change outcomes — it changes the trip rate first, and the trip rate
is in the report.

### Structural guards beat prompt instructions

Three things escalate regardless of what the model said: a decision with no
citation, a decision below the confidence floor, and a decision the engine
disagrees with. None of these is a prompt instruction, because a prompt
instruction is a request and these are requirements.

### Unavailable is not a denial

If a fact a rule needs could not be fetched, the answer is escalate. Never
deny — that punishes an employee for an outage. Never approve — that is
guessing. This is stated in the engine, in the prompt and in the corpus, and
pinned by three golden cases that break a tool on purpose.

### One implementation, two transports

The in-process and MCP clients share a single tool implementation, and an
integration test asserts they return identical payloads. Without that test a
green evaluation over the fast path would say nothing about what a deployed
client sees.

### Fingerprint the index, do not flag it

The policy index is keyed by a hash of the embedding model, the chunking
configuration and the corpus. Changing any of them cannot read vectors built
under the old configuration, because there is no collection there to read.

This replaced a `len(store) != len(chunks)` check, which passed happily while
serving 256-dimensional vectors to a 384-dimensional query.

## Mistakes

### A falsy object is not an absent one

`self.store = store or get_store(...)` silently discarded an injected store,
because an empty store has `__len__` of 0. The chunking sweep was unknowingly
measuring Chroma. `store if store is not None else ...`.

### Loop variables in closures

The recursive chunker bound its part counter as a default argument, so every
flush after the first reused the id it was defined with and three documents
collapsed onto three ids. Chroma's duplicate-id check caught it; nothing else
would have. `ruff`'s `B023` catches the general case and is enabled.

### Short synonyms are dangerous

Synonyms are matched as substrings. `"screen"` as a label for a monitor
swallowed "screen recorder". Prefer multi-word synonyms.

### Derive from the most specific thing that knows

Retrieval asked the ontology which policy governed the device class, so a lost
laptop was answered with the refresh policy. The archetype knows what kind of
request it is; the device class only knows what hardware was mentioned.

### A keyword classifier reads the subject line too

A golden case for a lost device passed only because the word "lost" appeared
in the subject. The body on its own routed to a hardware refresh, which would
have started a replacement without anyone wiping the missing machine. Test
classification on the body alone.

### `print(a) or b` prints a and discards b

The CLI's "no citations" fallback never printed. `ruff`'s `F541` found the
f-string next to it, which is how anyone noticed.
