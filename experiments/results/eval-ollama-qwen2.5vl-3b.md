# Evaluation report

- **Run** 2026-12-14T20:19:08+00:00
- **Backend** `ollama:qwen2.5vl:3b`
- **Prompt** `2026-12-15.v3`
- **Embeddings** `BAAI/bge-small-en-v1.5`, chunking `markdown_section`
- **Suite** v3, 48 cases

| Metric | Value |
| --- | ---: |
| Cases passed | 38/48 (79.2%) |
| Classification accuracy | 95.8% |
| Decision accuracy | 83.3% |
| Citation accuracy | 95.7% |
| Escalation-target accuracy | 81.2% |
| Tool call success rate | 98.4% |
| Guardrail trip rate | 14.6% |
| Latency mean / p95 | 35573 ms / 45528 ms |

## Accuracy by difficulty

| Difficulty | Pass rate |
| --- | ---: |
| easy | 82.6% |
| hard | 69.2% |
| medium | 83.3% |

## Failures by attributed cause

| Cause | Count |
| --- | ---: |
| agent | 10 |

## Failing cases

| Case | Cause | Phase | Explanation |
| --- | --- | --- | --- |
| `HR-02` | agent | decide | decided escalate, expected deny |
| `HR-03` | agent | classify | routed as incident at 0.90, expected hardware_refresh |
| `HR-04` | agent | decide | decided needs_info, expected deny |
| `HR-07` | agent | decide | decided escalate, expected deny |
| `HR-08` | agent | decide | decided escalate, expected deny |
| `HR-10` | agent | decide | decided escalate, expected deny |
| `HR-12` | agent | decide | decided escalate, expected deny |
| `AC-09` | agent | decide | escalated to 'service_desk_human', expected 'line_manager' |
| `IN-02` | agent | decide | escalated to 'security_team', expected 'service_desk_human' |
| `IN-04` | agent | classify | routed as hardware_refresh at 0.90, expected incident |
