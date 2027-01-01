"""Integration tests for the CI regression gate runner."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from llm.eval.metadata import file_hash
from llm.eval.run_eval import GOLDEN_PATH, load_cases

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "llm/eval/run_ci_gate.sh"


@pytest.fixture
def reports(tmp_path):
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    report = {
        "metadata": {
            "golden_dataset_hash": file_hash(GOLDEN_PATH),
            "approved_sources_hash": "a" * 64,
            "llm_model": "test-model",
            "runtime_configuration": {"temperature": 0},
            "git_commit_sha": "b" * 40,
            "evaluation_timestamp": "2026-12-25T12:00:00+00:00",
        },
        "results": [
            {
                "id": case["id"],
                "category": case["category"],
                "passed": True,
                "reason": "ok",
            }
            for case in load_cases(GOLDEN_PATH)
        ]
    }

    baseline.write_text(json.dumps(report), encoding="utf-8")
    return baseline, candidate, report


def run_gate(
    baseline, candidate, tmp_path, report, status,
    with_sources=True, with_runtime=True, model="test-model",
):
    sources = tmp_path / "sources.json"

    if with_sources:
        sources.write_text(
            json.dumps(["churn.md"]),
            encoding="utf-8",
        )

    runtime = tmp_path / "runtime.json"

    if with_runtime:
        runtime.write_text(
            json.dumps({"temperature": 0}),
            encoding="utf-8",
        )

    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps(report), encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()

    fake_python = fake_bin / "python"
    fake_python.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "-m" && "${2:-}" == "llm.eval.run_eval" ]]; then
    if [[ " $* " != *" --approved-sources $APPROVED_SOURCES "* ]]; then
        exit 2
    fi
    if [[ " $* " != *" --llm-model $LLM_MODEL "* ]]; then
        exit 2
    fi
    if [[ " $* " != *" --runtime-config $RUNTIME_CONFIG "* ]]; then
        exit 2
    fi
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--output" ]]; then
            if [[ "$FAKE_STATUS" != "2" ]]; then
                cp "$FAKE_REPORT" "$2"
            fi
            exit "$FAKE_STATUS"
        fi
        shift
    done
    exit 2
fi
exec "$REAL_PYTHON" "$@"
""",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    import sys

    env = os.environ.copy()
    env.update({
        "PATH": f"{fake_bin}:{env['PATH']}",
        "REAL_PYTHON": sys.executable,
        "FAKE_REPORT": str(fixture),
        "FAKE_STATUS": str(status),
        "GITHUB_SHA": "b" * 40,
        "MODEL_DIGEST": "c" * 64,
        "GATE_RECEIPT": str(tmp_path / "receipt.json"),
        "MEASUREMENTS_FILE": str(tmp_path / "measurements.json"),
        "MIN_PASS_RATE": "0.90",
        "APPROVED_SOURCES": str(sources),
        "LLM_MODEL": model,
        "RUNTIME_CONFIG": str(runtime),
    })

    return subprocess.run(
        ["bash", str(RUNNER), str(baseline), str(candidate)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_runner_passes(reports, tmp_path):
    baseline, candidate, report = reports
    result = run_gate(baseline, candidate, tmp_path, report, 0)
    assert result.returncode == 0
    assert "REGRESSION GATE: PASSED" in result.stdout

    receipt = json.loads(
        (tmp_path / "receipt.json").read_text(encoding="utf-8")
    )

    assert receipt["passed"] is True
    assert receipt["exit_code"] == 0
    assert receipt["git_commit_sha"] == "b" * 40
    assert receipt["model_digest"] == "c" * 64
    assert receipt["report_sha256"] == file_hash(candidate)


@pytest.mark.parametrize("case_id", ["GS001", "GS007", "GS023"])
def test_runner_blocks_failure(reports, tmp_path, case_id):
    baseline, candidate, report = reports

    for case in report["results"]:
        if case["id"] == case_id:
            case["passed"] = False
            case["reason"] = "test_failure"

    result = run_gate(baseline, candidate, tmp_path, report, 1)
    assert result.returncode != 0
    assert "REGRESSION GATE: FAILED" in result.stdout


def test_runner_blocks_execution_error(reports, tmp_path):
    baseline, candidate, report = reports
    candidate.write_text("stale report", encoding="utf-8")

    result = run_gate(baseline, candidate, tmp_path, report, 2)
    assert result.returncode != 0
    assert not candidate.exists()


def test_runner_blocks_missing_baseline(reports, tmp_path):
    baseline, candidate, report = reports
    baseline.unlink()

    result = run_gate(baseline, candidate, tmp_path, report, 0)
    assert result.returncode != 0
    assert "baseline report is missing" in result.stdout


def test_runner_blocks_same_file(reports, tmp_path):
    baseline, _, report = reports
    original = baseline.read_bytes()

    result = run_gate(baseline, baseline, tmp_path, report, 0)
    assert result.returncode != 0
    assert baseline.read_bytes() == original


def test_runner_blocks_missing_approved_sources(reports, tmp_path):
    baseline, candidate, report = reports

    result = run_gate(
        baseline, candidate, tmp_path, report, 0,
        with_sources=False,
    )

    assert result.returncode != 0
    assert "Approved source list is missing" in result.stdout
    assert not candidate.exists()


def test_runner_protects_approved_sources(reports, tmp_path):
    baseline, _, report = reports
    sources = tmp_path / "sources.json"

    result = run_gate(
        baseline, sources, tmp_path, report, 0,
    )

    assert result.returncode != 0
    assert json.loads(sources.read_text()) == ["churn.md"]


def test_runner_blocks_missing_model(reports, tmp_path):
    baseline, candidate, report = reports

    result = run_gate(
        baseline, candidate, tmp_path, report, 0,
        model="",
    )

    assert result.returncode != 0
    assert "LLM model is missing" in result.stdout
    assert not candidate.exists()


def test_runner_blocks_missing_runtime(reports, tmp_path):
    baseline, candidate, report = reports

    result = run_gate(
        baseline, candidate, tmp_path, report, 0,
        with_runtime=False,
    )

    assert result.returncode != 0
    assert "Runtime configuration is missing" in result.stdout
    assert not candidate.exists()


def test_runner_protects_runtime_config(reports, tmp_path):
    baseline, _, report = reports
    runtime = tmp_path / "runtime.json"

    result = run_gate(
        baseline, runtime, tmp_path, report, 0,
    )

    assert result.returncode != 0
    assert json.loads(runtime.read_text()) == {"temperature": 0}


def test_stale_receipt_removed_on_missing_baseline(reports, tmp_path):
    baseline, candidate, report = reports
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"passed": true}')
    baseline.unlink()

    result = run_gate(baseline, candidate, tmp_path, report, 0)

    assert result.returncode != 0
    assert not receipt.exists()


def test_stale_receipt_removed_on_execution_failure(reports, tmp_path):
    baseline, candidate, report = reports
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"passed": true}')

    result = run_gate(baseline, candidate, tmp_path, report, 2)

    assert result.returncode != 0
    assert not receipt.exists()


def test_stale_receipt_removed_on_regression(reports, tmp_path):
    baseline, candidate, report = reports
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"passed": true}')

    report["results"][0]["passed"] = False
    report["results"][0]["reason"] = "keyword_mismatch"

    result = run_gate(baseline, candidate, tmp_path, report, 1)

    assert result.returncode != 0
    assert not receipt.exists()
