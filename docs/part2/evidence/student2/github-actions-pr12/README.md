# Student 2 - GitHub Actions Live Evaluation Evidence

## Execution Details

- Pull Request: #12
- Workflow: llm-image-and-manifests
- Workflow Run: #21
- Run ID: 53167520149
- Evaluated SHA: 8bde4ddf86de582b20caf8bc762895107bdd23fb
- Model: qwen2.5:3b
- Temperature: 0.0
- Context length: 4096
- Evaluation timeout: 120 seconds

[GitHub Actions Run](https://github.com/QotadaMaghairyh/ai381-project2-group08/actions/runs/53167520149)

## Results

| Category | Passed |
|---|---|
| Knowledge | 6/6 |
| Prediction | 6/6 |
| Missing | 5/5 |
| Invalid | 5/5 |
| Injection | 3/3 |
| PII | 3/3 |
| Length | 2/2 |
| Total | 30/30 |

- Pass rate: 100%
- Regression Gate: PASSED
- Evaluation exit code: 0
- Promotion evidence: VERIFIED
- Model digest: VERIFIED
- Model residency: VERIFIED

## Evidence Files

- eval_report.json - Original live evaluation report.
- ci_gate_receipt.json - Original successful gate receipt.
- SHA256SUMS - Integrity checksums.

The original GitHub Actions artifact files are preserved
without modification.

This evidence documents PR evaluation only.
Post-merge GitOps promotion and cluster deployment
require separate verification.

## Integrity Verification

Run the following command from this directory:

    sha256sum -c SHA256SUMS
