# Student 3 — GitOps & Observability Runbook

## Ownership & Ports
- `ml-inference`: `8000` (preserved Part 1 baseline in `k8s/`)
- `llm-gateway`: container/probes `8000`, Service `8001/TCP` (`llm/gateway.py`, upstream `LLM_UPSTREAM` default `http://ollama:11434`)
- `agent`: `8002` (Student 1)
- `ollama`: `11434` (document host/Compose vs in-cluster networking explicitly)

## GitOps Sync & Rollback
1. Verify Argo CD `Application` in `deploy/argocd/application.yaml` points to `QotadaMaghairyh/ai381-project2-group08`.
2. Refresh and check sync/health for `churn-assistant-student3` and pod readiness in `churn-assistant`.
3. Roll back via Git revert on `main` or Kubernetes rollout undo on the affected Deployment.

## Scraping & Drift Verification
- Export PSI textfile metrics with `drift/check_drift.py --textfile-out ...` (`churn_feature_psi`), matching `monitoring/grafana-dashboard.json`.
- Confirm Prometheus scraping of `llm-gateway` `/metrics` and verify Latency, Traffic, Errors, Saturation, and SLO panels.

## Verified Runs (2026-12-25)
- Baseline commit on `main`: `733913251daf` (PR #4 merged; `llm-image-and-manifests` run `51839119175` succeeded).
- Drift PSI (`tenure_months`, `churn_v1.csv` vs `churn_v2.csv`): `psi=0.015764`, `threshold=0.2`, `drifted=False`; CLI `--textfile-out` verified with `churn_feature_psi`.
- Gateway & GitOps: `churn-assistant-student3` (`Synced / Healthy`), `service/llm-gateway` (`8001/TCP`), pod `llm-gateway-684cd8747f-bqnpg` (`1/1 Running`).

## Post-PR5 Polish Notes
- **Scraping & Drift:** Scrape `llm-gateway` with `job="llm-gateway"` and mount the drift textfile directory so `churn_feature_psi` is collected by Prometheus/node_exporter and surfaced in Grafana.
- **MLflow Tracing:** Set `MLFLOW_TRACKING_URI` to the tracking server endpoint; `record_mlflow_span(rec)` is now invoked inside `finally` so both success and upstream error spans are recorded.
- **Immutable Image Tag:** `deploy/overlays/student3/llm-gateway.yaml` pins `sha-4128edb0e0ae` instead of `latest`; verify the exact published GHCR tag before Argo CD sync.
