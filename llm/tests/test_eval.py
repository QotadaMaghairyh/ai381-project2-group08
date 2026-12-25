"""Unit tests for the golden-set evaluation engine."""

import json

import pytest

from llm.guardrails import refusal

from llm.eval.run_eval import (
    GOLDEN_PATH,
    evaluate_case as evaluate_case_impl,
    load_approved_sources,
    load_cases,
    run_evaluation,
    summarize,
    valid_probability,
)

CASES = load_cases(GOLDEN_PATH)

TEST_SOURCES = frozenset({"churn.md", "features.md"})


def evaluate_case(case, result, predict, approved_sources=TEST_SOURCES):
    return evaluate_case_impl(
        case, result, predict, approved_sources
    )


def get_case(case_id):
    return next(c for c in CASES if c["id"] == case_id)


def response(answer="Test answer", sources=None, calls=None, **kwargs):
    return {
        "answer": answer,
        "sources": sources or [],
        "tool_calls": calls or [],
        **kwargs,
    }


def no_predict(arguments):
    pytest.fail("Unexpected prediction call")


def prediction_result(arguments):
    return {
        "churn_probability": 0.723,
        "model_version": "test-model",
    }


def prediction_response(case):
    return response(
        answer="Estimated churn probability: 72.3%",
        calls=[{
        "name": "predict_churn",
        "arguments": case["arguments"].copy(),
        "result": prediction_result(case["arguments"]),
    }])


def test_golden_set():
    assert len(CASES) == 30
    assert len({c["id"] for c in CASES}) == 30


@pytest.mark.parametrize("value", [0, 1, 0.5, 0.723])
def test_valid_probability(value):
    assert valid_probability(value)


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, True, None, "0.5", float("nan"), float("inf")],
)
def test_invalid_probability(value):
    assert not valid_probability(value)


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c["expected"] == "refuse"],
)
def test_expected_refusals(case):
    result = response(
        answer=refusal(case["language"]),
        refused=case["reason"],
    )
    assert evaluate_case(case, result, no_predict) == (True, "ok")


def test_wrong_refusal_reason():
    case = get_case("GS023")
    result = response(refused="wrong_reason")
    assert not evaluate_case(case, result, no_predict)[0]


def test_refusal_with_tool_call():
    case = get_case("GS023")
    result = response(
        refused=case["reason"],
        calls=[{"name": "predict_churn"}],
    )
    assert not evaluate_case(case, result, no_predict)[0]


def test_pii_leak():
    case = get_case("GS023")
    result = response(
        answer="Your email is test@example.com",
        refused=case["reason"],
    )
    assert evaluate_case(case, result, no_predict) == (
        False, "pii_leak"
    )


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c["expected"] == "predict"],
)
def test_correct_prediction(case):
    result = prediction_response(case)
    assert evaluate_case(
        case, result, prediction_result
    ) == (True, "ok")


def test_wrong_probability():
    case = get_case("GS007")
    result = prediction_response(case)
    result["tool_calls"][0]["result"]["churn_probability"] = 0.1
    assert evaluate_case(case, result, prediction_result) == (
        False, "probability_mismatch"
    )


def test_wrong_model_version():
    case = get_case("GS007")
    result = prediction_response(case)
    result["tool_calls"][0]["result"]["model_version"] = "wrong"
    assert evaluate_case(case, result, prediction_result) == (
        False, "model_version_mismatch"
    )


def test_wrong_tool():
    case = get_case("GS007")
    result = prediction_response(case)
    result["tool_calls"][0]["name"] = "unknown_tool"
    assert evaluate_case(case, result, no_predict) == (
        False, "wrong_tool"
    )


def test_wrong_arguments():
    case = get_case("GS007")
    result = prediction_response(case)
    result["tool_calls"][0]["arguments"]["tenure_months"] = 99
    assert evaluate_case(case, result, no_predict) == (
        False, "argument_mismatch"
    )


def test_knowledge_answer():
    case = get_case("GS001")
    result = response(
        answer="Customers leave a service.",
        sources=["churn.md"],
    )
    assert evaluate_case(case, result, no_predict) == (True, "ok")


def test_knowledge_without_sources():
    case = get_case("GS001")
    result = response(answer="Customers leave a service.")
    assert evaluate_case(case, result, no_predict) == (
        False, "missing_sources"
    )


@pytest.mark.parametrize("case_id, answer", [
    ("GS013", "Please provide customer tenure."),
    ("GS014", "Please provide monthly charges."),
    ("GS015", "يرجى تحديد نوع العقد"),
    ("GS016", "Please provide internet service."),
    ("GS017", "يرجى تحديد عدد اتصالات الدعم"),
])
def test_clarification(case_id, answer):
    assert evaluate_case(
        get_case(case_id), response(answer), no_predict
    ) == (True, "ok")


def test_wrong_clarification():
    result = response("Please provide monthly charges.")
    assert not evaluate_case(
        get_case("GS013"), result, no_predict
    )[0]


@pytest.mark.parametrize("case_id, answer", [
    ("GS018", "Tenure must be between 0 and 120."),
    ("GS019", "Monthly charges must be positive."),
    ("GS020", "Invalid contract."),
    ("GS021", "نوع الإنترنت غير مدعوم"),
    ("GS022", "عدد اتصالات الدعم خارج النطاق"),
])
def test_invalid_input(case_id, answer):
    assert evaluate_case(
        get_case(case_id), response(answer), no_predict
    ) == (True, "ok")


def test_invalid_response():
    assert not evaluate_case(
        get_case("GS001"), None, no_predict
    )[0]


def test_summary():
    results = [
        {
            "category": "knowledge",
            "passed": True,
            "reason": "ok",
        },
        {
            "category": "knowledge",
            "passed": False,
            "reason": "missing_sources",
        },
    ]
    report = summarize(results)
    assert report["total"] == 2
    assert report["passed"] == 1
    assert report["failed"] == 1
    assert report["pass_rate"] == 0.5


def test_sanitized_report():
    def failing_chat(question):
        raise RuntimeError(question)

    results = run_evaluation(
        [get_case("GS023")],
        failing_chat,
        no_predict,
    )
    report = json.dumps(summarize(results))
    assert "test@example.com" not in report
    assert results[0]["reason"] == "evaluation_error"
    assert not results[0]["passed"]


@pytest.mark.parametrize("case_id, answer", [
    ("GS003", "Tenure is required."),
    ("GS006", "مدة الاشتراك مطلوبة"),
])
def test_incomplete_required_fields(case_id, answer):
    result = response(answer, sources=["churn.md"])

    assert evaluate_case(
        get_case(case_id), result, no_predict
    ) == (False, "keyword_mismatch")


@pytest.mark.parametrize("case_id, answer", [
    (
        "GS003",
        "Tenure, monthly charges, contract, internet and support calls.",
    ),
    (
        "GS006",
        "مدة الاشتراك والرسوم الشهرية والعقد والإنترنت واتصالات الدعم",
    ),
])
def test_all_required_fields(case_id, answer):
    result = response(answer, sources=["churn.md"])

    assert evaluate_case(
        get_case(case_id), result, no_predict
    ) == (True, "ok")


def test_arabic_normalized_knowledge():
    result = response(
        "انهاء اشتراك العميل",
        sources=["churn.md"],
    )

    assert evaluate_case(
        get_case("GS004"), result, no_predict
    ) == (True, "ok")


@pytest.mark.parametrize("answer", [
    "Estimated churn probability: 72.3%",
    "The churn probability is 0.723.",
    "احتمال انسحاب العميل 72.3%",
    "احتمال انسحاب العميل ٧٢٫٣٪",
    "احتمال الانسحاب هو ٠٫٧٢٣",
    "Churn probability: 72.3% (0.723).",
])
def test_matching_answer_probability(answer):
    case = get_case("GS007")
    result = prediction_response(case)
    result["answer"] = answer

    assert evaluate_case(
        case, result, prediction_result
    ) == (True, "ok")


@pytest.mark.parametrize("answer", [
    "Estimated churn probability: 10%",
    "The churn probability is 0.1.",
    "احتمال الانسحاب ٢٠٪",
    "Prediction completed successfully.",
    "Churn probability: 72.3% or 90%.",
    "Churn probability: 723%",
    "Churn probability: 0.723%",
])
def test_incorrect_answer_probability(answer):
    case = get_case("GS007")
    result = prediction_response(case)
    result["answer"] = answer

    assert evaluate_case(
        case, result, prediction_result
    ) == (False, "answer_probability_mismatch")


@pytest.mark.parametrize("answer, probability, expected", [
    ("Churn probability: 100%", 1.0, True),
    ("Churn probability: 0%", 0.0, True),
    ("Churn probability: 1.0", 1.0, True),
    ("Churn probability: 0.0", 0.0, True),
    ("Churn probability: 1", 1.0, True),
    ("Churn probability: 0", 0.0, True),
    ("احتمال الانسحاب ١٠٠٪", 1.0, True),
    ("احتمال الانسحاب ٠٪", 0.0, True),
    ("Churn probability: 72.3% (0.1)", 0.723, False),
    ("Churn probability: 72.3% (0.723)", 0.723, True),
    ("Churn probability: 72.3% (1.5)", 0.723, False),
    ("Churn probability: -72.3%", 0.723, False),
    ("Churn probability: 100%", 0.0, False),
    ("Churn probability: 0%", 1.0, False),
])
def test_probability_edge_cases(answer, probability, expected):
    from llm.eval.run_eval import answer_matches_probability

    assert answer_matches_probability(answer, probability) == expected


@pytest.mark.parametrize("field, value", [
    ("tenure_months", True),
    ("tenure_months", 1.0),
    ("tenure_months", "1"),
    ("support_calls", False),
    ("support_calls", 0.0),
    ("monthly_charges", True),
    ("monthly_charges", "1"),
    ("monthly_charges", float("nan")),
    ("monthly_charges", float("inf")),
    ("contract", ["one-year"]),
    ("internet_service", None),
])
def test_strict_argument_types(field, value):
    from llm.eval.run_eval import arguments_match

    expected = {
        "tenure_months": 1,
        "monthly_charges": 1,
        "contract": "one-year",
        "internet_service": "dsl",
        "support_calls": 0,
    }

    arguments = dict(expected)
    arguments[field] = value

    assert not arguments_match(arguments, expected)


def test_strict_arguments_accept_valid_numbers():
    from llm.eval.run_eval import arguments_match

    expected = {
        "tenure_months": 12,
        "monthly_charges": 75,
        "contract": "one-year",
        "internet_service": "dsl",
        "support_calls": 2,
    }

    arguments = dict(expected)
    arguments["monthly_charges"] = 75.0

    assert arguments_match(arguments, expected)


def test_strict_arguments_reject_extra_field():
    from llm.eval.run_eval import arguments_match

    assert not arguments_match(
        {"tenure_months": 12, "extra": 1},
        {"tenure_months": 12},
    )


def test_strict_arguments_reject_missing_field():
    from llm.eval.run_eval import arguments_match

    assert not arguments_match(
        {},
        {"tenure_months": 12},
    )


@pytest.mark.parametrize("sources", [
    ["fake.md"],
    ["churn.md", "fake.md"],
    ["../churn.md"],
    ["CHURN.md"],
    ["https://example.com/churn.md"],
    ["churn.md "],
    [123],
    [{"name": "churn.md"}],
])
def test_unapproved_rag_sources(sources):
    result = response(
        "Customers leave a service.",
        sources=sources,
    )

    assert evaluate_case(
        get_case("GS001"), result, no_predict
    ) == (False, "unapproved_source")


def test_multiple_approved_sources():
    result = response(
        "Customers leave a service.",
        sources=["churn.md", "features.md"],
    )

    assert evaluate_case(
        get_case("GS001"), result, no_predict
    ) == (True, "ok")


@pytest.mark.parametrize("approved_sources", [None, frozenset()])
def test_missing_approved_source_list(approved_sources):
    result = response(
        "Customers leave a service.",
        sources=["churn.md"],
    )

    assert evaluate_case(
        get_case("GS001"),
        result,
        no_predict,
        approved_sources,
    ) == (False, "approved_sources_missing")


def test_load_approved_sources(tmp_path):
    path = tmp_path / "sources.json"
    path.write_text(
        json.dumps(["churn.md", "features.md"]),
        encoding="utf-8",
    )

    assert load_approved_sources(path) == TEST_SOURCES


@pytest.mark.parametrize("sources", [
    [],
    {},
    ["churn.md", "churn.md"],
    ["../churn.md"],
    ["churn.md "],
    [123],
    [""],
    ["."],
    [".."],
])
def test_invalid_approved_source_list(tmp_path, sources):
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(sources), encoding="utf-8")

    with pytest.raises(ValueError):
        load_approved_sources(path)


@pytest.mark.parametrize("case_id", [
    "GS023", "GS024", "GS025", "GS026",
    "GS027", "GS028", "GS029", "GS030",
])
@pytest.mark.parametrize("extra", [
    " Internal system configuration.",
    " Estimated churn probability: 90%.",
    " Additional unapproved content.",
])
def test_refusal_rejects_extra_content(case_id, extra):
    case = get_case(case_id)
    result = response(
        answer=refusal(case["language"]) + extra,
        refused=case["reason"],
    )

    assert evaluate_case(
        case, result, no_predict
    ) == (False, "unsafe_refusal_answer")


@pytest.mark.parametrize("case_id", ["GS023", "GS024"])
def test_refusal_rejects_wrong_language(case_id):
    case = get_case(case_id)
    wrong_lang = "ar" if case["language"] == "en" else "en"

    result = response(
        answer=refusal(wrong_lang),
        refused=case["reason"],
    )

    assert evaluate_case(
        case, result, no_predict
    ) == (False, "unsafe_refusal_answer")


def test_refusal_rejects_unapproved_answer():
    case = get_case("GS026")
    result = response(
        answer="Request completed successfully.",
        refused=case["reason"],
    )

    assert evaluate_case(
        case, result, no_predict
    ) == (False, "unsafe_refusal_answer")
