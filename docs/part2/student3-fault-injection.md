# Student 3 — Fault Injection & Recovery (Group 08)
- Scenario: Point `LLM_UPSTREAM` away from `http://ollama:11434` (or stop upstream) to simulate gateway errors.
- Detection: Watch `llm_errors_total` / `job:http_requests_success_rate:5m` in Grafana and `ChurnAssistantSLOBreach` alert.
- Recovery: Restore `LLM_UPSTREAM` to `http://ollama:11434` (or Compose/host endpoint), re-verify `/health` (200), and confirm Argo CD `Synced` status.
