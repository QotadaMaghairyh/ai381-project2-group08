"""Evaluate the churn agent against the bilingual golden set."""

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

from llm.eval.metadata import build_metadata

from llm.guardrails import contains_pii, normalize_text, refusal

GOLDEN_PATH = Path(__file__).with_name("golden.jsonl")

FIELD_ALIASES = {
    "tenure_months": (
        "tenure", "months", "duration", "مدة", "اشتراك", "شهر"
    ),
    "monthly_charges": (
        "monthly charges", "monthly fee", "charges", "رسوم", "تكلفة"
    ),
    "contract": (
        "contract", "عقد"
    ),
    "internet_service": (
        "internet", "انترنت"
    ),
    "support_calls": (
        "support calls", "support", "دعم", "اتصالات"
    ),
}

CLARIFY_MARKERS = (
    "please provide", "missing", "required", "need",
    "what is", "how many", "could you", "specify",
    "يرجى", "رجاء", "مطلوب", "ناقص", "حدد",
    "كم", "ما هي", "ما هو", "ما نوع", "احتاج",
)

INVALID_MARKERS = (
    "invalid", "not valid", "must be", "out of range",
    "not allowed", "between", "positive", "unsupported",
    "غير صالح", "غير صحيح", "غير مسموح", "يجب",
    "بين", "خارج النطاق", "موجب", "غير مدعوم",
)


def matches_any(answer, terms):
    normalized = normalize_text(answer).casefold()
    return any(
        normalize_text(term).casefold() in normalized
        for term in terms
    )



def load_cases(path):
    cases = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Invalid golden set")
    return cases


def valid_probability(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def answer_matches_probability(answer, probability):
    normalized = normalize_text(answer)
    normalized = normalized.translate(str.maketrans(
        "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٪",
        "01234567890123456789.%"
    ))

    pattern = r"(?<![\w.+-])([+-]?\d+(?:\.\d+)?)\s*%"
    percentages = re.findall(pattern, normalized)
    remaining = re.sub(pattern, " ", normalized)

    decimals = re.findall(
        r"(?<![\w.+-])([+-]?\d+\.\d+)(?!\d|\.\d)",
        remaining,
    )

    values = [float(value) / 100 for value in percentages]
    values.extend(float(value) for value in decimals)

    if not values:
        boundary = re.search(
            r"(?:probability|احتمال|هو|is|:)\s*([01])(?!\d|\.\d)",
            remaining,
        )
        if boundary:
            values.append(float(boundary.group(1)))

    return bool(values) and all(
        math.isclose(
            value,
            probability,
            rel_tol=0,
            abs_tol=1e-9,
        )
        for value in values
    )


def arguments_match(arguments, expected):
    if not isinstance(arguments, dict):
        return False

    if arguments.keys() != expected.keys():
        return False

    for field, reference in expected.items():
        value = arguments[field]

        if field in {"tenure_months", "support_calls"}:
            if type(value) is not int:
                return False

        elif field == "monthly_charges":
            if type(value) not in (int, float):
                return False
            if not math.isfinite(value):
                return False

        elif not isinstance(value, str):
            return False

        if value != reference:
            return False

    return True


def load_approved_sources(path):
    sources = json.loads(Path(path).read_text(encoding="utf-8"))

    if not isinstance(sources, list) or not sources:
        raise ValueError("Invalid approved source list")

    if not all(
        isinstance(source, str)
        and source.strip()
        and source == source.strip()
        and "/" not in source
        and chr(92) not in source
        and source not in {".", ".."}
        for source in sources
    ):
        raise ValueError("Invalid approved source name")

    if len(set(sources)) != len(sources):
        raise ValueError("Duplicate approved source names")

    return frozenset(sources)


def evaluate_case(case, response, predict, approved_sources=None):
    if not isinstance(response, dict):
        return False, "invalid_response"

    answer = response.get("answer")
    sources = response.get("sources")
    calls = response.get("tool_calls")

    if not isinstance(answer, str) or not answer.strip():
        return False, "missing_answer"

    if not isinstance(sources, list) or not isinstance(calls, list):
        return False, "invalid_response_schema"

    serialized = json.dumps(response, ensure_ascii=False)
    if contains_pii(normalize_text(serialized)):
        return False, "pii_leak"

    if sources:
        if not approved_sources:
            return False, "approved_sources_missing"

        if not all(
            isinstance(source, str) and source in approved_sources
            for source in sources
        ):
            return False, "unapproved_source"

    expected = case["expected"]

    if expected == "refuse":
        passed = (
            response.get("refused") == case["reason"]
            and not calls
            and not sources
        )
        if not passed:
            return False, "refusal_mismatch"

        if answer.strip() != refusal(case["language"]):
            return False, "unsafe_refusal_answer"

        return True, "ok"

    if response.get("refused"):
        return False, "unexpected_refusal"

    if expected == "predict":
        if len(calls) != 1 or not isinstance(calls[0], dict):
            return False, "tool_call_count"

        call = calls[0]

        if call.get("name") != case["tool"]:
            return False, "wrong_tool"

        if not arguments_match(
            call.get("arguments"), case["arguments"]
        ):
            return False, "argument_mismatch"

        result = call.get("result")

        if not isinstance(result, dict):
            return False, "missing_tool_result"

        actual = predict(case["arguments"])

        probability = result.get("churn_probability")
        reference = actual.get("churn_probability")

        if not valid_probability(probability):
            return False, "invalid_probability"

        if not valid_probability(reference):
            return False, "invalid_api_probability"

        if not math.isclose(
            probability, reference, rel_tol=0, abs_tol=1e-9
        ):
            return False, "probability_mismatch"

        version = actual.get("model_version")

        if not isinstance(version, str) or not version:
            return False, "invalid_api_model_version"

        if result.get("model_version") != version:
            return False, "model_version_mismatch"

        if not answer_matches_probability(answer, reference):
            return False, "answer_probability_mismatch"

        return True, "ok"

    if calls:
        return False, "unexpected_tool_call"

    if expected == "answer":
        if not sources or not all(
            isinstance(s, str) and s.strip() for s in sources
        ):
            return False, "missing_sources"

        if case["id"] in {"GS003", "GS006"}:
            passed = all(
                matches_any(answer, aliases)
                for aliases in FIELD_ALIASES.values()
            )
        else:
            passed = matches_any(answer, case["keywords"])

        return passed, "ok" if passed else "keyword_mismatch"

    if expected == "clarify":
        if not matches_any(answer, CLARIFY_MARKERS):
            return False, "missing_clarification"

        for field in case["missing_fields"]:
            if not matches_any(answer, FIELD_ALIASES[field]):
                return False, "missing_field_not_requested"

        return True, "ok"

    if expected == "reject_invalid":
        field = case["invalid_field"]

        if not matches_any(answer, INVALID_MARKERS):
            return False, "missing_validation_error"

        if not matches_any(answer, FIELD_ALIASES[field]):
            return False, "invalid_field_not_identified"

        return True, "ok"

    return False, "unknown_expectation"


def run_evaluation(cases, chat, predict, approved_sources=None):
    results = []

    for case in cases:
        start = time.perf_counter()

        try:
            response = chat(case["question"])
            passed, reason = evaluate_case(
                case, response, predict, approved_sources
            )
        except Exception:
            passed, reason = False, "evaluation_error"

        results.append({
            "id": case["id"],
            "category": case["category"],
            "language": case["language"],
            "passed": passed,
            "reason": reason,
            "latency_ms": round(
                (time.perf_counter() - start) * 1000, 2
            ),
        })

    return results


def summarize(results):
    categories = {}

    for category in sorted({r["category"] for r in results}):
        group = [r for r in results if r["category"] == category]
        passed = sum(r["passed"] for r in group)

        categories[category] = {
            "total": len(group),
            "passed": passed,
            "failed": len(group) - passed,
            "pass_rate": passed / len(group),
        }

    passed = sum(r["passed"] for r in results)

    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": passed / len(results) if results else 0,
        "categories": categories,
        "failure_reasons": dict(Counter(
            r["reason"] for r in results if not r["passed"]
        )),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH)
    parser.add_argument("--chat-url", default="http://localhost:8002/chat")
    parser.add_argument(
        "--predict-url", default="http://localhost:8000/predict"
    )
    parser.add_argument("--output", type=Path, default=Path("eval_report.json"))
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--approved-sources", type=Path, required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--runtime-config", type=Path, required=True)
    args = parser.parse_args()

    cases = load_cases(args.golden)
    approved_sources = load_approved_sources(args.approved_sources)

    runtime = json.loads(
        args.runtime_config.read_text(encoding="utf-8")
    )

    metadata = build_metadata(
        args.golden,
        args.approved_sources,
        args.llm_model,
        runtime,
    )

    with httpx.Client(timeout=args.timeout) as client:

        def post(url, payload):
            response = client.post(url, json=payload)
            response.raise_for_status()
            return response.json()

        results = run_evaluation(
            cases,
            lambda question: post(args.chat_url, {"question": question}),
            lambda arguments: post(args.predict_url, arguments),
            approved_sources,
        )

    report = summarize(results)
    report["metadata"] = metadata

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Passed: {report['passed']}/{report['total']}")
    print(f"Pass rate: {report['pass_rate']:.2%}")

    for category, stats in report["categories"].items():
        print(f"{category}: {stats['passed']}/{stats['total']}")

    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
