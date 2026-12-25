# Student 3 — GitOps & Observability Runbook

## Ownership & Ports
- `ml-inference`: `8000` (preserved Part 1 baseline in `k8s/`)
- `llm-gateway`: `8001` (`llm/gateway.py`, upstream `LLM_UPSTREAM` default `http://ollama:11434`)
- `agent`: `8002` (Student 1)
- `ollama`: `11434` (may run outside cluster on host/Compose when Codespaces/cluster memory is constrained; document networking explicitly)

## GitOps Sync & Rollback
1. Verify Argo CD `Application` in `deploy/argocd/application.yaml` points to `QotadaMaghairyh/ai381-project2-group08`.
2. Check sync status and pod readiness in `churn-assistant`.
3. Roll back via Git revert on the PR/branch or Kubernetes rollout undo on the affected Deployment.

## Fault Injection & Triage
- Simulate upstream outage by stopping/pointing `LLM_UPSTREAM` to an unreachable port; expect `502`/`503` from `llm-gateway` and incremented error counters without leaking secrets or raw PII in telemetry.
- Check `drift/check_drift.py` PSI output alongside `monitoring/slo-alerts.yaml` and `monitoring/grafana-dashboard.json`.
