# Student 3 — GitOps & Observability Architecture (Group 08)
- Cluster: Minikube (Docker driver), `churn-assistant` namespace (`llm-gateway` on port 8000, Service 8001 -> 8000).
- GitOps: Argo CD (`argocd` namespace) managing `churn-assistant-student3` from `deploy/overlays/student3`.
- CI/CD Gate: `.github/workflows/llm-image.yml` validates syntax, Kustomize overlay, and builds image on PR (image tag promotion remains gated on Student 2 evaluation).
- Runtime Note (Ollama / Agent): External/sidecar or Compose-backed Ollama is documented until full cluster integration with Student 4; MLflow tracing backend is optional via `MLFLOW_TRACKING_URI` pending Student 1 trace schema sync.
- Monitoring: `kube-prometheus-stack` (`monitoring` namespace), `churn-grafana-dashboard` ConfigMap (including Saturation), `churn-assistant-slo-rules` PrometheusRule.
