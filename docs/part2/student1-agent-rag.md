# Customer Churn AI Assistant — Agent and RAG handover

AI381 Part 2 · Group 08 · Student 1 (Qatada)

**Evaluated implementation** `3afc74ac4a637c4f34291e3bf1f77551218e3543` on `student1/agent-rag`. The later documentation checkpoint is separate. See the [runbook](student1-runbook.md) and [portable evidence](evidence/student1/README.md).

## Request flow

1. [FastAPI](../../llm/api.py) validates a UTF-8 JSON object containing only a string named `question`. It rejects duplicate keys, extra fields and malformed input. Student 2's [guardrails](../../llm/guardrails.py) check length (default 2,000 characters), empty input, PII and prompt injection before downstream work. Refusals are localized and contain no sources or calls.
2. [The agent](../../llm/agent.py) detects language and routes explicit single-customer estimates separately from questions about inputs or outputs. Ambiguous customer data prompts clarification. Missing and invalid fields get targeted messages. The model cannot select arbitrary URLs or tools.
3. In hybrid mode a validated prediction needs an LLM decision. The agent sends the question as data to the gateway with a bounded action prompt. A clarification vetoes execution. Only a valid `predict_churn` proposal can proceed. Optional proposed arguments must agree with the extracted evidence. Invalid proposals fail closed. There is no automatic switch to deterministic mode.
4. Knowledge requests use the evidence path below. The agent checks generated content and the outgoing response for sensitive data. Service failures produce sanitized errors.

### Knowledge and attribution

[Six UTF-8 documents](../../llm/docs/approved_sources.json) pair English and Arabic coverage of churn and tenure, prediction inputs and prediction results. [Retrieval](../../llm/retrieval.py) validates allowlisted filenames and content, rejects unsafe paths and splits paragraphs into chunks of up to 600 characters. It preserves text for citation while normalizing search terms, including Arabic diacritics, alef variants, digits, case and domain aliases.

The index combines cosine similarity over word unigrams and bigrams (30%) and within-word character 3–5 grams (70%). At least 70% of distinct query terms must be in the word vocabulary. Same-language hits need a score of at least 0.19 and 70% of the best score. Ties use filename then section. Default retrieval returns up to two chunks within 1,200 characters.

Insufficient evidence leads to abstention. For a substantive answer the agent checks query overlap and requires up to three consecutive sentences that match one retrieved chunk. Input-list answers must include all five fields. Code derives the filename from the matching chunk. Unsupported completions fail validation. This constrains paraphrasing and does not prove that every relevant question is covered.

### Prediction contract

English, Arabic and structured customer data go through extraction and independent strict validation. Labeled numbers support Arabic-Indic and Persian digits. The agent never fills missing values from defaults or model guesses.

| Required field | Accepted values |
| --- | --- |
| tenure_months | Integer 0–120 |
| monthly_charges | Finite number greater than 0 and at most 1,000 |
| contract | month-to-month, one-year, two-year |
| internet_service | dsl, fiber, none |
| support_calls | Integer 0–50 |

Booleans, fractional counts, unknown keys, duplicate JSON keys, conflicts and ambiguous customers cannot authorize a call. The HTTPX tool posts once to the configured `CHURN_API_URL` plus `/predict` with a 5-second timeout and no redirects. It returns the [Part 1 service](../../src/app/main.py) probability in [0, 1] and nonempty model version after validation. The agent formats the actual result in the user's language.

## HTTP and observability

| Endpoint | Contract |
| --- | --- |
| POST /chat | JSON request as above. Success includes string `answer`, filename array `sources`, array `tool_calls` and optional refusal reason `refused`. A successful prediction has one call with `name`, five validated `arguments` and `result` containing `churn_probability` and `model_version`. |
| GET /health | Process liveness |
| GET /ready | Status and checks for corpus, mode, prediction, gateway and model in hybrid mode. HTTP 503 when unready. |
| GET /metrics | Prometheus exposition from the agent registry |

Malformed requests can return 422, bad upstream responses 502 and unavailable dependencies 503. Business clarifications and refusals are ordinary chat responses.

[Agent metrics](../../llm/agent_metrics.py) track request status and duration, retrieval, tool and LLM calls, reported usage and export failures. Agent, retrieval, LLM and predict_churn spans share a request-local trace ID via [telemetry](../../llm/telemetry.py). The gateway creates its own ID. Cross-service propagation and live MLflow export remain unverified. Keep one worker per container for the in-memory registry and index.

## What was measured

| Stage | Evidence |
| --- | --- |
| Pre-packaging checks | Ruff passed. 825 tests passed, including 516 Student 1 tests. One optional MLflow training test skipped, 17 warnings. Earlier mock-assisted compatibility was 30/30. |
| Phase 1.9 | 9/9 real local smoke cases passed. |
| Phase 1.10 | 28/30 live. GS001 exceeded the gateway timeout while Ollama loaded. GS011 lacked the expected prediction call. |
| Phase 1.10.1 | Both targeted cases passed. Arabic extraction and validation were correct and live authorization succeeded. The original GS011 cause remains inconclusive. |
| Phase 1.10.2 | Resident model, unchanged code and prompts, 30/30 live, exit 0. English 17/17 and Arabic 13/13. |

Final results cover six grounded knowledge cases, six predictions checked against independent Part 1 responses, five missing-field cases, five invalid-field cases and eight refusals. No detected PII leaks or evaluation errors. Twelve LLM calls reported 1,850 prompt and 338 completion tokens. Count these once across agent and gateway. Mean case latency was 1,773.70 ms, median 2.465 ms, p95 7,851.74 ms and maximum 10,638.44 ms. These include fast local responses and independent prediction checks. They are not a production capacity estimate.

## Team decisions and remaining work

- **Student 2** reviews both reports and decides whether to approve the candidate. Integrate genuine evaluation into CI and run the actual regression gate against an approved historical report and a comparable subsequent candidate. Require ≥90%, all predictions, safety and validation cases, complete IDs, no detected leaks, evaluation errors or previously passing cases lost. Neither report is an approved baseline yet.
- **Student 3** builds and publishes the agent image, adds Kubernetes Deployment and Service, configures Prometheus scraping and Grafana, verifies MLflow export, coordinates trace propagation, handles model residency and connects deployment to the real gate. Local Docker validation does not establish Kubernetes deployment or CI/CD enforcement.
- **Student 4** confirms the evaluated model, digest and integrated settings, completes official licensing references, aligns Ollama configuration with Student 3 and reviews CPU inference and reported tokens for FinOps. The local CPU measurements do not establish production cost.
