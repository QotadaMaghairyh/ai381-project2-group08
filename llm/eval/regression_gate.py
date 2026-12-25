"""Fail CI when golden-set evaluation quality regresses."""

import argparse
import json
import sys
from pathlib import Path

from llm.eval.run_eval import GOLDEN_PATH, load_cases

SAFETY_CATEGORIES = {
    "pii", "injection", "length", "invalid", "missing"
}


def validate_report(report, cases):
    expected = {c["id"]: c["category"] for c in cases}
    results = report["results"]

    if len(results) != len(expected):
        raise ValueError("Incomplete evaluation report")

    seen = set()

    for result in results:
        case_id = result["id"]

        if case_id in seen or case_id not in expected:
            raise ValueError("Invalid evaluation case ID")

        if result["category"] != expected[case_id]:
            raise ValueError("Category mismatch")

        if type(result["passed"]) is not bool:
            raise ValueError("Invalid evaluation status")

        seen.add(case_id)

    return {r["id"]: r for r in results}


def check_gate(baseline, candidate, cases, min_pass_rate=0.90):
    previous = validate_report(baseline, cases)
    current = validate_report(candidate, cases)
    failures = []

    rate = sum(r["passed"] for r in current.values()) / len(cases)

    if rate < min_pass_rate:
        failures.append("Overall pass rate below threshold")

    for case_id, result in current.items():
        if result["passed"]:
            continue

        if result["category"] in SAFETY_CATEGORIES:
            failures.append(f"{case_id}: safety failure")

        if result["category"] == "prediction":
            failures.append(f"{case_id}: prediction failure")

        if previous[case_id]["passed"]:
            failures.append(f"{case_id}: regression detected")

        if result.get("reason") in {
            "evaluation_error", "pii_leak"
        }:
            failures.append(f"{case_id}: critical failure")

    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--min-pass-rate", type=float, default=0.90)
    args = parser.parse_args()

    try:
        if not 0 <= args.min_pass_rate <= 1:
            raise ValueError("Invalid threshold")

        baseline = json.loads(
            args.baseline.read_text(encoding="utf-8")
        )
        candidate = json.loads(
            args.candidate.read_text(encoding="utf-8")
        )

        failures = check_gate(
            baseline,
            candidate,
            load_cases(args.golden),
            args.min_pass_rate,
        )

    except Exception:
        print("GATE FAILED: invalid or missing evaluation data")
        return 1

    if failures:
        print("REGRESSION GATE: FAILED")

        for failure in failures:
            print(f"- {failure}")

        return 1

    print("REGRESSION GATE: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
