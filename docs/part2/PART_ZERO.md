# AI381 Project Part 2 — Group 08 foundation

Status: design baseline prepared from the actual Part 1 main and official Lab 6 starter. Not a running Part 2 implementation. No tests of the live system have been performed by this audit.

## Baseline
- Source: https://github.com/QotadaMaghairyh/ai381-project1-group08
- main commit inspected: `a991d7bd3aded2f8a94681bba8c9a960c434cdb3`.
- Proposed separate repository: `QotadaMaghairyh/ai381-project2-group08`; preserve source history; leave Part 1 remote and files unchanged.
- Keep `src/`, `data/`, `artifacts/`, original root Dockerfile, tests, CI, k8s and existing documentation as the initial baseline. Do not replace them with a lab starter.
- Part 1 already has GET /health, POST /predict and GET /metrics; model artifact and metadata are tracked; k8s Service is `ml-inference:8000`. Part 1 has no Argo CD application or Grafana files in inspected tree.
- Part 1 main was reported as not protected by GitHub. Verify protection separately in new repo; do not claim gate enforcement until demonstrated.
- Preserve older COST.md and MODEL_SELECTION.md content when extending them; those files describe classic ML, not LLM experiments.

## Roles and branch ownership
All paths are reserved, not implemented by this foundation. Prefer existing Lab 6 `llm/` module names to avoid unnecessary renaming.

| Student | Branch | Owned paths / tasks |
|---|---|---|
| 1 Qatada | `student1/agent-rag` | `llm/agent.py`, `llm/retrieval.py`, `llm/docs/`, `llm/api.py`, `llm/Dockerfile.agent`, `llm/tests/test_agent*`, agent trace call sites and tests |
| 2 Mohammad | `student2/evaluation-safety` | `llm/guardrails.py`, `llm/eval/`, `llm/tests/test_guardrails*`, `llm/tests/test_eval*`, `.github/workflows/llm-eval.yml` |
| 3 Aws | `student3/gitops-observability` | `deploy/`, `monitoring/`, `drift/`, `llm/gateway.py`, `llm/telemetry.py`, `.github/workflows/llm-image.yml`, GitOps update workflow, `ARCHITECTURE.md`, deployment runbook |
| 4 Yamen | `student4/llm-finops` | `llm/choose_model.py`, `llm/settings.py`, `llm/benchmark.py`, `llm/docker-compose.yml`, `benchmarks/`, `COST.md`, `MODEL_SELECTION.md` (extend Part 1 sections) |

Shared: dependency files, README, contracts and changes to existing Part 1 CI must be coordinated in small PRs. Student 3 owns deployment manifests including Ollama; Student 4 supplies model/runtime parameters. Student 1 owns agent image; Student 3 owns gateway image configuration. Do not silently overwrite others' work.

## Reuse map from official Lab 6 starter ZIP
- S1: agent.py, retrieval.py, docs, test_agent.py and fake_llm.py (adapt; add HTTP API, validate allowed tool name and arguments, handle missing fields; do not fabricate probabilities).
- S2: guardrails.py, eval/run_eval.py, eval/golden.example.jsonl, tests and workflow (adapt: example is not final golden set; starter skips tool cases in CI; run real Part 1 API in CI and verify tool results; avoid raw PII in traces/reports; compare with baseline and fail regression).
- S3: gateway.py, deploy/, monitoring/, drift/, GitOps/image workflows (adapt service names, namespace, registry, model backend, chart queries and image tags to this repo; ensure evaluation gates delivery). Trace rejected requests without raw input; no credentials or PII in spans. Avoid triggering deployment on docs-only changes.
- S4: choose_model.py, settings.py, benchmark.py, docker-compose.yml (verify image tags, SDK versions, runtime limits and model availability; measure two models on same workload; no assumed results). No Azure/Terraform requirement for Part 2.
- Do not copy entire starter. In particular do not overwrite the group model, data, training, CI, artifacts or historical docs. The starter is reference code, not completed project work.

## Shared interface
See INTERFACES.md and examples/. The baseline contract is proposed for team adoption. Any incompatible change requires coordination.

## Workflow
Create new repo from pinned baseline with full Git history. Use new main for foundation commit only, then create four branches from that commit. Invite teammates individually (verify GitHub usernames); each accepts invitation and makes own commits. Use PRs and merge only after tests/review. Keep `main` passing; ensure actual LLM eval gate blocks changes and image publication/deployment cannot bypass gate; configure GitHub required checks when available and verify. Local unit mocks unblock work but real LLM + real /predict integration and deployment are mandatory for final evidence. Use Codespaces if verified resources suffice, Ollama Compose next to cluster if needed (document networking and reason). Do not expose services or credentials publicly.

## Final acceptance (not completed by Part Zero)
- real Ollama selected using choose_model.py, real agent invokes Part 1 /predict; retrieval with source references;
- golden set regression gate in CI; PII, injection, input limit guardrails;
- GitOps application + valid manifests; dashboard with four golden signals, token metrics, drift; SLO/alert; LLM/retrieval/tool traces;
- measured unit cost and before/after optimization; two-model memo with all six criteria;
- live PR -> CI -> gate -> Argo sync and diagnosed fault; final main; personal commits, 6–8 minute individual video and self-check per member.

Use the e-learning instructions supplied by the team as the current requirements; do not treat Lab 6 numeric golden-set requirements or Azure as additional project requirements. Final deadline extension is not confirmed by this audit.
