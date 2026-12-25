# Student 3 — GitOps & Observability Architecture (Group 08)
- Cluster: Minikube (Docker driver), `churn-assistant` namespace (`llm-gateway` container/probes on port `8000`, ClusterIP Service `8001/TCP` -> `8000`).
- GitOps: Argo CD (`argocd` namespace) managing `churn-assistant-student3` (`Synced / Healthy`) from `deploy/overlays/student3`.
- CI/CD Gate: `Dockerfile.llm` and `.github/workflows/llm-image.yml` validate syntax/manifests and build/push SHA-tagged GHCR images using lowercase repository owner (`ghcr.io/<owner>/ai381-llm-gateway`). Image tag promotion remains gated on Student 2 evaluation.
- Runtime Note (Ollama / Agent): External/sidecar or Compose-backed Ollama is documented until full cluster integration with Student 4; MLflow span recording is wired in `llm/gateway.py` via `llm/telemetry.py` pending live tracking verification with Student 1.
- Monitoring: `kube-prometheus-stack` (`monitoring` namespace), `churn-grafana-dashboard` ConfigMap (7 panels, `churn_feature_psi`), and `churn-assistant-slo-rules` PrometheusRule (`llm_requests_total` / `llm_errors_total`).
