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

## Verified Runs (2026-12-25)
- Drift PSI (`tenure_months`, `churn_v1.csv` vs `churn_v2.csv`): `psi=0.015764`, `threshold=0.2`, `drifted=False`.
- Gateway `/health`: `200` on `llm-gateway-5c567cf5f6-z4n52` (port `8000`, Service `8001`).
- GitOps & Monitoring: Argo CD `churn-assistant-student3` (`Synced`), `kube-prometheus-stack` running in `monitoring` with `churn-grafana-dashboard` and `churn-assistant-slo-rules`.
