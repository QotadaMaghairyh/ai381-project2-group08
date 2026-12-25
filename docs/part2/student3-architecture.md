# Student 3 — GitOps & Observability Architecture (Group 08)
- Cluster: Minikube (Docker driver), `churn-assistant` namespace (`llm-gateway` on port 8000, Service 8001 -> 8000).
- GitOps: Argo CD (`argocd` namespace) managing `churn-assistant-student3` from `deploy/overlays/student3`.
- Monitoring: `kube-prometheus-stack` (`monitoring` namespace), `churn-grafana-dashboard` ConfigMap, `churn-assistant-slo-rules` PrometheusRule.
