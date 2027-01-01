"""Verify evaluation evidence before GitOps promotion."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

from llm.eval.regression_gate import check_gate
from llm.eval.run_eval import GOLDEN_PATH, load_cases

BASELINE = Path("docs/part2/evidence/student1/candidate.json")
SOURCES = Path("llm/docs/approved_sources.json")

BASELINE_HASH = (
    "80a23946e9055c274577a044d31b2579"
    "fb665d17cb8cfc7f790ac551170e59e0"
)

APPROVED_MODEL_DIGEST = (
    "357c53fb659c5076de1d65ccb0b39744"
    "6227b71a42be9d1603d46168015c9e4b"
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(receipt_path, report_path, expected_sha, model_digest):
    require(
        re.fullmatch(r"[0-9a-f]{40}", expected_sha),
        "Invalid full commit SHA",
    )

    require(
        model_digest == APPROVED_MODEL_DIGEST,
        "Unapproved deployment model digest",
    )

    require(
        digest(BASELINE) == BASELINE_HASH,
        "Approved baseline was modified",
    )

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    require(receipt.get("passed") is True, "Gate did not pass")

    require(
        type(receipt.get("exit_code")) is int
        and receipt["exit_code"] == 0,
        "Invalid gate exit code",
    )

    require(
        receipt.get("report_sha256") == digest(report_path),
        "Report hash mismatch",
    )

    require(
        receipt.get("git_commit_sha") == expected_sha
        and receipt.get("expected_commit_sha") == expected_sha
        and report["metadata"]["git_commit_sha"] == expected_sha,
        "Commit SHA mismatch",
    )

    require(
        receipt.get("model_digest") == model_digest,
        "Missing or mismatched model digest",
    )

    require(
        receipt.get("llm_model") == "qwen2.5:3b"
        and report["metadata"]["llm_model"] == "qwen2.5:3b",
        "Unexpected model",
    )

    require(
        receipt.get("golden_dataset_hash")
        == report["metadata"]["golden_dataset_hash"]
        == digest(GOLDEN_PATH),
        "Golden dataset hash mismatch",
    )

    require(
        receipt.get("approved_sources_hash")
        == report["metadata"]["approved_sources_hash"]
        == digest(SOURCES),
        "Approved sources hash mismatch",
    )

    cases = load_cases(GOLDEN_PATH)

    require(len(cases) == 30, "Unexpected golden set size")

    failures = check_gate(baseline, report, cases)

    require(not failures, "Regression gate rejected promotion")

    print("PROMOTION EVIDENCE: VERIFIED")


def main():
    try:
        verify(
            Path(os.environ["GATE_RECEIPT"]),
            Path(os.environ["EVAL_REPORT"]),
            os.environ["GITHUB_SHA"],
            os.environ["DEPLOY_MODEL_DIGEST"],
        )
    except (KeyError, ValueError, TypeError, OSError, AttributeError) as exc:
        print(f"PROMOTION BLOCKED: {type(exc).__name__}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
