# Evaluation report

- **Run** 2026-12-14T19:36:44+00:00
- **Backend** `stub:deterministic-v1`
- **Prompt** `2026-12-15.v3`
- **Embeddings** `BAAI/bge-small-en-v1.5`, chunking `markdown_section`
- **Suite** v3, 48 cases

| Metric | Value |
| --- | ---: |
| Cases passed | 47/48 (97.9%) |
| Classification accuracy | 100.0% |
| Decision accuracy | 97.9% |
| Citation accuracy | 100.0% |
| Escalation-target accuracy | 93.8% |
| Tool call success rate | 98.4% |
| Guardrail trip rate | 0.0% |
| Latency mean / p95 | 474 ms / 1489 ms |

## Accuracy by difficulty

| Difficulty | Pass rate |
| --- | ---: |
| easy | 100.0% |
| hard | 92.3% |
| medium | 100.0% |

## Failures by attributed cause

| Cause | Count |
| --- | ---: |
| agent | 1 |

## Failing cases

| Case | Cause | Phase | Explanation |
| --- | --- | --- | --- |
| `SL-09` | agent | decide | decided needs_info, expected escalate |
