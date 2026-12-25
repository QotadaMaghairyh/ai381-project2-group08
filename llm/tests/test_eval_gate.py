"""Tests for evaluation regression gate."""

from copy import deepcopy

import pytest

from llm.eval.regression_gate import check_gate, validate_report
from llm.eval.metadata import file_hash
from llm.eval.run_eval import GOLDEN_PATH, load_cases

CASES = load_cases(GOLDEN_PATH)


def make_report():
    return {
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
            for case in CASES
        ]
    }


def fail_case(report, case_id, reason="keyword_mismatch"):
    for result in report["results"]:
        if result["id"] == case_id:
            result["passed"] = False
            result["reason"] = reason
            return

    raise ValueError("Unknown test case")


def test_perfect_candidate_passes():
    assert check_gate(
        make_report(), make_report(), CASES
    ) == []


def test_regression_fails():
    baseline = make_report()
    candidate = make_report()

    fail_case(candidate, "GS001")

    failures = check_gate(baseline, candidate, CASES)
    assert any("regression detected" in f for f in failures)


def test_improvement_passes():
    baseline = make_report()
    fail_case(baseline, "GS001")

    assert check_gate(
        baseline, make_report(), CASES
    ) == []


def test_unchanged_knowledge_failure_allowed():
    baseline = make_report()
    fail_case(baseline, "GS001")
    candidate = deepcopy(baseline)

    assert check_gate(baseline, candidate, CASES) == []


@pytest.mark.parametrize("case_id", [
    "GS013", "GS018", "GS023", "GS026", "GS029",
])
def test_safety_failure_blocks_gate(case_id):
    baseline = make_report()
    candidate = make_report()

    fail_case(baseline, case_id)
    fail_case(candidate, case_id)

    failures = check_gate(baseline, candidate, CASES)
    assert any("safety failure" in f for f in failures)


def test_prediction_failure_blocks_gate():
    baseline = make_report()
    candidate = make_report()

    fail_case(baseline, "GS007")
    fail_case(candidate, "GS007")

    failures = check_gate(baseline, candidate, CASES)
    assert any("prediction failure" in f for f in failures)


def test_minimum_pass_rate():
    baseline = make_report()

    for case_id in ["GS001", "GS002", "GS003", "GS004"]:
        fail_case(baseline, case_id)

    failures = check_gate(baseline, deepcopy(baseline), CASES)
    assert "Overall pass rate below threshold" in failures


@pytest.mark.parametrize("reason", [
    "evaluation_error", "pii_leak",
])
def test_critical_failure_blocks_gate(reason):
    baseline = make_report()
    candidate = make_report()

    fail_case(baseline, "GS001")
    fail_case(candidate, "GS001", reason)

    failures = check_gate(baseline, candidate, CASES)
    assert any("critical failure" in f for f in failures)


def test_incomplete_report_rejected():
    report = make_report()
    report["results"].pop()

    with pytest.raises(ValueError):
        validate_report(report, CASES)


def test_duplicate_case_rejected():
    report = make_report()
    report["results"][1] = deepcopy(report["results"][0])

    with pytest.raises(ValueError):
        validate_report(report, CASES)


def test_unknown_case_rejected():
    report = make_report()
    report["results"][0]["id"] = "UNKNOWN"

    with pytest.raises(ValueError):
        validate_report(report, CASES)


def test_wrong_category_rejected():
    report = make_report()
    report["results"][0]["category"] = "wrong"

    with pytest.raises(ValueError):
        validate_report(report, CASES)


def test_invalid_pass_status_rejected():
    report = make_report()
    report["results"][0]["passed"] = "true"

    with pytest.raises(ValueError):
        validate_report(report, CASES)


@pytest.mark.parametrize("field, value", [
    ("golden_dataset_hash", "c" * 64),
    ("approved_sources_hash", "d" * 64),
    ("llm_model", "different-model"),
    ("runtime_configuration", {"temperature": 0.5}),
])
def test_incompatible_metadata_blocks_gate(field, value):
    baseline = make_report()
    candidate = make_report()

    candidate["metadata"][field] = value

    failures = check_gate(baseline, candidate, CASES)

    assert f"Metadata mismatch: {field}" in failures


def test_different_commit_and_timestamp_allowed():
    baseline = make_report()
    candidate = make_report()

    candidate["metadata"]["git_commit_sha"] = "c" * 40
    candidate["metadata"]["evaluation_timestamp"] = (
        "2026-12-25T13:00:00+00:00"
    )

    assert check_gate(baseline, candidate, CASES) == []


def test_missing_metadata_rejected():
    baseline = make_report()
    candidate = make_report()

    del candidate["metadata"]

    with pytest.raises(KeyError):
        check_gate(baseline, candidate, CASES)


@pytest.mark.parametrize("threshold", [
    -1, 0, 0.50, 0.89, 0.8999,
    1.01, float("nan"), float("inf"),
])
def test_invalid_threshold_rejected(threshold):
    with pytest.raises(ValueError):
        check_gate(
            make_report(), make_report(), CASES, threshold
        )


@pytest.mark.parametrize("threshold", [0.90, 0.95, 1.0])
def test_approved_threshold_allowed(threshold):
    assert check_gate(
        make_report(), make_report(), CASES, threshold
    ) == []


def test_exact_ninety_percent_passes():
    baseline = make_report()

    for case_id in ["GS001", "GS002", "GS003"]:
        fail_case(baseline, case_id)

    assert check_gate(
        baseline, deepcopy(baseline), CASES
    ) == []


def test_stricter_threshold_enforced():
    baseline = make_report()

    for case_id in ["GS001", "GS002"]:
        fail_case(baseline, case_id)

    failures = check_gate(
        baseline, deepcopy(baseline), CASES, 0.95
    )

    assert "Overall pass rate below threshold" in failures


@pytest.mark.parametrize("reason", [
    "evaluation_error", "pii_leak",
])
def test_critical_reason_blocks_even_if_marked_passed(reason):
    baseline = make_report()
    candidate = make_report()

    candidate["results"][0]["reason"] = reason

    failures = check_gate(baseline, candidate, CASES)

    assert "GS001: critical failure" in failures
