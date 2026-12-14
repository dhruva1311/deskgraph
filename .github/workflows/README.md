`ci.yml` runs three jobs in sequence: lint and strict types, the test suite on
Python 3.11 and 3.12 with the MCP integration tests separated out, and finally
the golden suite behind a regression gate against `eval_reports/baseline.json`.

The evaluation job needs no API key: the default backend is the deterministic
stub described in the README, so the whole graph is exercised hermetically.
