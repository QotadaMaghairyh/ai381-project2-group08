"""Tests for fail-closed GitOps promotion verification."""

import json
from pathlib import Path

import pytest

from llm.eval.verify_promotion import (
    APPROVED_MODEL_DIGEST,
    digest,
    verify,
)

EVIDENCE = Path(
    "docs/part2/evidence/student1/regression-gate"
)


@pytest.fixture
def evidence(tmp_path):
    source = EVIDENCE / "independent-evaluation.json"
    report = tmp_path / "report.json"
    report.write_bytes(source.read_bytes())

    data = json.loads(report.read_text())
    meta = data["metadata"]

    receipt = {
        "passed": True,
        "exit_code": 0,
        "report_sha256": digest(report),
        "git_commit_sha": meta["git_commit_sha"],
        "expected_commit_sha": meta["git_commit_sha"],
        "model_digest": APPROVED_MODEL_DIGEST,
        "llm_model": meta["llm_model"],
        "golden_dataset_hash": meta["golden_dataset_hash"],
        "approved_sources_hash": meta["approved_sources_hash"],
    }

    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))

    return path, report, meta["git_commit_sha"]


def test_valid_promotion(evidence):
    receipt, report, sha = evidence
    verify(receipt, report, sha, APPROVED_MODEL_DIGEST)


@pytest.mark.parametrize("field,value", [
    ("passed", False),
    ("exit_code", 1),
    ("model_digest", "a" * 64),
    ("git_commit_sha", "b" * 40),
    ("expected_commit_sha", "c" * 40),
    ("report_sha256", "d" * 64),
    ("golden_dataset_hash", "e" * 64),
    ("approved_sources_hash", "f" * 64),
    ("llm_model", "wrong-model"),
])
def test_modified_receipt_blocked(evidence, field, value):
    receipt, report, sha = evidence
    data = json.loads(receipt.read_text())
    data[field] = value
    receipt.write_text(json.dumps(data))

    with pytest.raises(ValueError):
        verify(receipt, report, sha, APPROVED_MODEL_DIGEST)


def test_missing_digest_blocked(evidence):
    receipt, report, sha = evidence
    data = json.loads(receipt.read_text())
    del data["model_digest"]
    receipt.write_text(json.dumps(data))

    with pytest.raises(ValueError):
        verify(receipt, report, sha, APPROVED_MODEL_DIGEST)


def test_short_sha_blocked(evidence):
    receipt, report, sha = evidence

    with pytest.raises(ValueError):
        verify(receipt, report, sha[:7], APPROVED_MODEL_DIGEST)


def test_wrong_deployment_digest_blocked(evidence):
    receipt, report, sha = evidence

    with pytest.raises(ValueError):
        verify(receipt, report, sha, "0" * 64)


def test_modified_report_blocked(evidence):
    receipt, report, sha = evidence
    report.write_text(report.read_text() + "\n")

    with pytest.raises(ValueError):
        verify(receipt, report, sha, APPROVED_MODEL_DIGEST)


def test_missing_receipt_blocked(evidence):
    receipt, report, sha = evidence
    receipt.unlink()

    with pytest.raises(FileNotFoundError):
        verify(receipt, report, sha, APPROVED_MODEL_DIGEST)


def test_regression_blocked_even_with_updated_hash(evidence):
    receipt, report, sha = evidence

    data = json.loads(report.read_text())
    data["results"][0]["passed"] = False
    data["results"][0]["reason"] = "keyword_mismatch"
    report.write_text(json.dumps(data))

    record = json.loads(receipt.read_text())
    record["report_sha256"] = digest(report)
    receipt.write_text(json.dumps(record))

    with pytest.raises(ValueError, match="Regression gate"):
        verify(receipt, report, sha, APPROVED_MODEL_DIGEST)


@pytest.fixture
def mlflow_receipt(evidence, monkeypatch):
    receipt, report, sha = evidence

    data = json.loads(receipt.read_text())
    data["report_path"] = str(report)
    receipt.write_text(json.dumps(data))

    monkeypatch.setenv(
        "DEPLOY_MODEL_DIGEST", APPROVED_MODEL_DIGEST
    )

    return receipt, report, sha


def test_mlflow_valid_receipt(mlflow_receipt):
    from scripts.promote import verify_gate_receipt

    receipt, report, sha = mlflow_receipt
    data = json.loads(receipt.read_text())

    result = verify_gate_receipt(
        receipt, sha, data["golden_dataset_hash"]
    )

    assert result["passed"] is True
    assert result["model_digest"] == APPROVED_MODEL_DIGEST


@pytest.mark.parametrize("field,value", [
    ("model_digest", None),
    ("model_digest", ""),
    ("model_digest", "a" * 64),
    ("model_digest", "invalid"),
    ("git_commit_sha", "7437435"),
    ("expected_commit_sha", "7437435"),
    ("expected_commit_sha", ""),
    ("git_commit_sha", "b" * 40),
    ("report_sha256", "c" * 64),
    ("golden_dataset_hash", "d" * 64),
    ("passed", False),
    ("exit_code", 1),
])
def test_mlflow_invalid_receipt_blocked(
    mlflow_receipt, field, value
):
    from scripts.promote import verify_gate_receipt

    receipt, report, sha = mlflow_receipt

    data = json.loads(receipt.read_text())
    golden = data["golden_dataset_hash"]

    data[field] = value
    receipt.write_text(json.dumps(data))

    with pytest.raises(RuntimeError, match="BLOCKED"):
        verify_gate_receipt(receipt, sha, golden)


def test_mlflow_missing_deployment_digest(
    mlflow_receipt, monkeypatch
):
    from scripts.promote import verify_gate_receipt

    receipt, report, sha = mlflow_receipt
    monkeypatch.delenv("DEPLOY_MODEL_DIGEST")

    with pytest.raises(RuntimeError, match="BLOCKED"):
        verify_gate_receipt(receipt, sha, None)


def test_mlflow_wrong_deployment_digest(
    mlflow_receipt, monkeypatch
):
    from scripts.promote import verify_gate_receipt

    receipt, report, sha = mlflow_receipt
    monkeypatch.setenv("DEPLOY_MODEL_DIGEST", "f" * 64)

    with pytest.raises(RuntimeError, match="BLOCKED"):
        verify_gate_receipt(receipt, sha, None)
