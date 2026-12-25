# Shared interface contracts — v0.1 (proposed)

## Existing Part 1 API (verified source, not runtime)
`POST /predict` accepts five required fields:
- `tenure_months`: integer 0–120
- `monthly_charges`: number >0 and <=1000
- `contract`: month-to-month | one-year | two-year
- `internet_service`: dsl | fiber | none
- `support_calls`: integer 0–50
Response: `churn_probability` number 0–1 (rounded to 3 decimals), `model_version` string. Invalid body: FastAPI validation response 422. GET /health provides status and metadata. GET /metrics provides `http_requests_total{path,status}`, `http_request_duration_seconds{path}` histogram and `churn_prediction_probability` histogram. Existing k8s service DNS: `http://ml-inference:8000` in same namespace. Do not invent customer fields or predict using LLM.

## Proposed Agent API (S1)
- `POST /chat`: JSON `{"question":"..."}`. Single turn; no conversation memory required.
- Success HTTP 200: `answer` string, `sources` list of document filenames, `tool_calls` list with `name`, `arguments`, `result`. For tool calls only allow `predict_churn`; arguments match existing API; result is real ML response. If incomplete, ask for missing values, never guess. For domain information, cite actual retrieved sources; no fabricated policies.
- Refusal HTTP 200 (intentional response): `answer`, `sources: []`, `tool_calls: []`, `refused` reason code. No raw sensitive content echoed. Invalid body: 422; unavailable upstream: 502/503 with sanitized error; never return fake probability.
- GET /health: liveness; GET /ready: readiness with model/backend checks appropriate to deployment; GET /metrics: agent instrumentation. Internal `llm.agent.answer(question, client=None, model=None) -> dict` remains compatible with Lab 6; API delegates to it. Tests may inject fake client or mock HTTP. No mocks in final deployed request path.

## Guardrails (S2)
`llm.guardrails.check_input(text: str) -> Verdict` with `.ok: bool`, `.reason: str` (stable code, not raw user input), `.lang: str` (`ar` or `en`); `refusal(lang: str) -> str`. Reuse starter signature. Check before any LLM, retrieval, tool, or raw-input tracing; use bounded input size (proposed 2000 characters, configurable, agreed with S1/S2). Check tool arguments against actual schema, allowlisted tool only; test direct and indirect injection and redaction. Evaluation accesses /chat or `answer()` by agreed adapter; compare structured real tool result against actual /predict, not substring like `0.` alone. Golden-set size chosen by coverage, not Lab 6 quota.

## LLM and networking (S3/S4)
- OpenAI-compatible API `/v1/chat/completions`, `/v1/models` through Ollama or gateway.
- `LLM_BASE_URL`: default local `http://localhost:8001/v1`; cluster `http://llm-gateway:8001/v1` (proposed name).
- `LLM_UPSTREAM`: gateway target `http://ollama:11434` within cluster or Compose network. If Compose beside cluster, verify actual host reachability; never use cluster localhost for host service.
- `LLM_MODEL`: selected by S4 and shared with all; no assumed final value. `LLM_API_KEY` if needed, via env/secret, not git. `CHURN_API_URL`: local `http://localhost:8000`, same namespace `http://ml-inference:8000`. `MLFLOW_TRACKING_URI`: configured by S3; no hardcoded credentials.
- Agent port 8002 proposed; gateway 8001; ML API 8000; Ollama 11434; MLflow 5000. Service names proposed; verify resources and networking.

## Tracing and metrics (S1/S3)
Spans: `agent`, `retrieval`, `llm`, `predict_churn`; record durations, sanitized outcome, model version and actual token usage when provided; trace ID for correlation; redact PII before tracing; do not autolog raw prompts before guardrails. S3 provides telemetry helpers, S1 adds calls at correct boundaries. Existing starter gateway metrics: `llm_requests_total{model,status}`, `llm_prompt_tokens_total{model}`, `llm_generation_tokens_total{model}`, `llm_request_latency_seconds{model}`, `llm_time_to_first_token_seconds{model}`. Proposed agent metrics: `agent_requests_total{status}`, `agent_request_duration_seconds` histogram, `agent_tool_calls_total{status}`. Saturation from CPU/memory (cluster metrics); drift from actual reference/current samples; S3 defines SLO/alert using observed performance. Do not label metrics with user data or request IDs.

## CI handoff (S2/S3)
Evaluation workflow must run on relevant PRs and enforce quality before shipping. Use same selected model for baseline/candidate and reproducible settings; run Part 1 API on runner for tool cases; no live cluster dependency. Mocks for unit tests only. Do not skip real golden set silently. Use distinct required status check, verify protection and gate fail/pass; delivery workflow must respect successful gate for shipped commit. Define paths and dependencies together to avoid skipped required checks and GitOps loops.

## Fixtures
Examples are synthetic illustrations, not measured predictions or golden test results. No real customer data.
