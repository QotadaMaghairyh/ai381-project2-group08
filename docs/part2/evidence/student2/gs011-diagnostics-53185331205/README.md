# GS011 Hybrid Authorization Diagnostics

## Execution Details

- Pull Request: #12
- Workflow Run ID: 53185331205
- Attempt: 1
- Evaluated SHA: 7f3e4c6d4bbc80d3ec9764961d587e133d09ffa8
- Model: qwen2.5:3b
- Agent mode: hybrid
- Prediction diagnostics: enabled

[GitHub Actions Run](https://github.com/QotadaMaghairyh/ai381-project2-group08/actions/runs/53185331205)

## Evaluation Results

- Golden evaluation: 29/30
- Pass rate: 96.67%
- Prediction: 5/6
- All other categories passed.
- Failed case: GS011
- Failure reason: tool_call_count
- Regression Gate: FAILED
- Exit code: 1
- No successful gate receipt was included.

## Diagnostic Findings

The diagnostic artifact contains 16 events with
16 unique trace IDs.

Report ordering and validation groups were checked
before sequential correlation.

The fifth diagnostic event corresponds to GS011
under the isolated sequential evaluation assumptions.

| Field | Observed value |
|---|---|
| Trace ID | 395f42896ed34db9ae09510d4e852127 |
| Validation | valid |
| Proposal | valid |
| Decision | clarify |
| Route | clarification |
| Execution | not_attempted |
| Tool attempts | 0 |
| Tool count | 0 |

## Analysis

The evidence supports a hybrid authorization
clarification veto despite successful input validation.

The prediction tool was never invoked for this request.
This explains the tool_call_count failure.

The underlying reason for the intermittent model
decision remains under investigation.

## Quality Gate Behavior

The regression gate detected the failure and returned
a non-zero exit status.

The approved baseline and evaluation criteria
were preserved.

## Evidence Integrity

- eval_report.json
- agent-decisions.jsonl
- SHA256SUMS

Original artifact contents are preserved unchanged.
No raw agent logs are included.

Verify integrity from this directory:

    sha256sum -c SHA256SUMS
