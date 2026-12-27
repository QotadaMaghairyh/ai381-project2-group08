# Student 3 — Fault Injection & Recovery (Group 08)
- Precondition: Point `LLM_UPSTREAM` away from `http://ollama:11434` (e.g., unreachable local/cluster port) or stop upstream to simulate gateway failures.
- Expected Flow:
  1. Baseline request: `/health` returns `200` and normal traffic increments `llm_requests_total`.
  2. Upstream failure: `llm-gateway` returns `502`/`503` without leaking secrets or raw PII in telemetry.
  3. Metrics & Alerting: `llm_errors_total` increments; SLO burn rules in `monitoring/slo-alerts.yaml` guard against zero-traffic false positives.
  4. Recovery: Restore `LLM_UPSTREAM`, verify `/health` (`200`), confirm `llm-gateway` pod readiness (`1/1 Running`), and verify Argo CD `Synced / Healthy`.
- Verification Status: Unit/mock gateway and telemetry fault tests are covered in `tests/test_student3_observability.py`; live end-to-end re-run against Ollama + Agent + Prometheus alert firing remains pending team integration.
