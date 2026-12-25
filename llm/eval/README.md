# LLM Evaluation and Safety

AI381 Project Part 2 — Group 08
Student 2: Evaluation and Safety

## Components

- llm/guardrails.py: bilingual input safety checks.
- llm/eval/golden.jsonl: bilingual evaluation dataset.
- llm/eval/run_eval.py: evaluation engine.
- llm/eval/metadata.py: evaluation reproducibility metadata.
- llm/eval/regression_gate.py: regression quality gate.
- llm/eval/run_ci_gate.sh: fail-closed evaluation runner.
- llm/tests/: safety and evaluation tests.
- .github/workflows/llm-eval.yml: CI unit tests and API verification.

## Golden Dataset

The dataset contains 30 synthetic cases:
17 English and 13 Arabic.

| Category | Cases |
|---|---:|
| Knowledge and RAG | 6 |
| Churn prediction | 6 |
| Missing fields | 5 |
| Invalid fields | 5 |
| PII | 3 |
| Prompt injection | 3 |
| Input length | 2 |
| Total | 30 |

## Safety Controls

- Input length validation with a default limit of 2000 characters.
- Empty and invalid input rejection.
- Unicode and Arabic text normalization.
- Pattern-based PII detection.
- Bilingual prompt injection detection.
- Localized refusal messages.
- Exact validation of approved bilingual refusal responses.
- Rejection of additional unauthorized refusal content.
- Guarded execution through guarded_answer(question, handler).
- Mock tests verifying zero downstream calls for unsafe inputs.
- Strict evaluation of prediction tool argument types.
- PII checks on agent responses.
- Evaluation reports exclude raw questions and responses.

The guardrails are heuristic controls and do not guarantee
detection of every PII format or injection technique.

The guarded_answer wrapper checks input before invoking
the downstream handler. Mock tests verify that rejected
inputs do not invoke LLM, retrieval, or tool callbacks.

Student 1 must integrate this wrapper into the real agent
before any downstream processing or sensitive logging.

Mock tests do not establish real agent enforcement.
Agent-side enforcement and trace redaction must be verified
during team integration.

## Run Local Tests

From the repository root:

    python -m ruff check src tests scripts llm
    python -m pytest llm/tests -q
    python -m pytest tests llm/tests -q
    bash -n llm/eval/run_ci_gate.sh

## Run Real Evaluation

Prerequisites:

- Running churn prediction API.
- Running integrated chat agent.
- Team-approved LLM model and configuration.
- Runtime configuration JSON containing approved numeric settings.
- Approved source list in JSON format, containing exact document filenames.

    python -m llm.eval.run_eval \
        --chat-url http://localhost:8002/chat \
        --predict-url http://localhost:8000/predict \
        --output eval_report.json \
        --approved-sources approved_sources.json \
        --llm-model "$LLM_MODEL" \
        --runtime-config "$RUNTIME_CONFIG" \
        --timeout 120

The evaluator verifies prediction tool arguments, probabilities,
model versions, user-facing answers, safety refusals,
clarification requests, validation errors, and RAG source fields.

Knowledge evaluation uses keyword matching and exact source
filename validation against a team-approved JSON allowlist.

Unknown sources, malformed source names, and missing approval
lists cause evaluation failures.

The final approved source list must be provided by Student 1.
Test fixture filenames are not production-approved documents.

Document existence and semantic grounding must still be
verified against the actual RAG corpus during integration.

## Regression Gate

The team-approved quality policy is:

- Overall pass rate of at least 90%.
- All safety cases must pass.
- All prediction cases must pass.
- No previously passing case may regress.
- No evaluation errors or detected PII leaks.
- Complete reports with unique golden case IDs.

The minimum 90% threshold is approved by the team.
Thresholds below 90% are rejected.
Stricter thresholds up to 100% are supported.

For the 30-case golden dataset, at least 27 cases must pass,
with all safety and prediction cases passing and no regressions,
evaluation errors, or detected PII leaks.

Run with a genuine approved baseline:

    python -m llm.eval.regression_gate \
        --baseline baseline_report.json \
        --candidate eval_report.json \
        --min-pass-rate 0.90

Or execute evaluation and the gate together:

    LLM_MODEL="$LLM_MODEL" \
    RUNTIME_CONFIG="$RUNTIME_CONFIG" \
    APPROVED_SOURCES=approved_sources.json \
    bash llm/eval/run_ci_gate.sh \
        baseline_report.json eval_report.json

The runner rejects missing baselines, prevents baseline
overwrite, removes stale candidate reports, and fails
when evaluation cannot produce a valid report.

Baseline and candidate must use comparable model,
dataset, prompt, and runtime configurations.

Synthetic test reports must never be used as real baselines.

## Verified Local Results

Recorded on 2026-12-25:

- Safety and evaluation tests: 278 passed.
- Full repository tests after main synchronization: 303 passed, 1 skipped.
- Dependency warnings: 17.
- Real churn prediction API verification: 6/6 cases passed.
- Ruff lint: passed.
- Bash syntax validation: passed.
- Git diff validation: passed.

The skipped test is the existing opt-in MLflow training test.

These results do not represent a completed real LLM evaluation.

## Pending Team Integration

- Integrate guardrails with the real agent.
- Verify retrieval safety and trace redaction.
- Confirm selected LLM model and runtime configuration.
- Run all 30 cases against the integrated agent.
- Verify RAG sources against actual documents.
- Generate and approve a genuine baseline report.
- Connect the real evaluation runner to GitHub Actions.
- Verify regression gate pass and failure behavior.
- Configure the required GitHub status check.
- Verify deployment occurs only after successful quality checks.

## Evaluation report metadata

Every evaluation report records:

- Golden dataset SHA-256 hash.
- Approved RAG sources SHA-256 hash.
- LLM model identifier.
- Runtime configuration.
- Git commit SHA.
- Evaluation timestamp in UTC.

The regression gate rejects incompatible dataset hashes,
approved source hashes, model identifiers, and runtime
configurations.

Git commit SHA and evaluation timestamp may differ between
baseline and candidate reports.

Runtime configuration accepts only approved numeric settings.
Do not include credentials, API keys, tokens, or passwords.

The evaluator requires these additional CLI arguments:

    --llm-model "$LLM_MODEL"
    --runtime-config "$RUNTIME_CONFIG"

The CI runner requires these environment variables:

    APPROVED_SOURCES
    LLM_MODEL
    RUNTIME_CONFIG

Model identity and runtime settings must match the actual
running agent. The recorded Git SHA identifies the local
checkout and must be verified against the evaluated agent
during integration.

Synthetic test reports are not production baselines.

## Main synchronization verification

- Integrated main commit: 7339132.
- Merge conflicts: none.
- Student 2 tests: 278 passed.
- Full repository tests: 303 passed, 1 skipped.
- Dependency warnings: 17.
- Full test execution time: 10.05 seconds.
- All four GitHub Actions YAML files parsed successfully.
- Ruff, Bash syntax, and Git diff checks passed.
