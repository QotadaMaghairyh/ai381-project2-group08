# Student 3 — Fault Injection & Recovery Log

- Simulated upstream outage (`LLM_UPSTREAM` unreachable) -> expected `502`/`503` from `llm-gateway`, incremented error ratio, no raw PII.
- Telemetry check: `[REDACTED_EMAIL]` | span status: `simulated_503`.
- Drift check: `{'psi': 27.630993, 'threshold': 0.2, 'drifted': True}`.
- Recovery: restore `LLM_UPSTREAM` to `http://ollama:11434` (or host/Compose endpoint) and verify error rate returns to baseline.
