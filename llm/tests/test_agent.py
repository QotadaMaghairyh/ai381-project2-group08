"""Agent integration with controlled text completions and an isolated ML fixture."""

import json
import re
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from llm import agent, retrieval
from llm.eval.run_eval import (
    GOLDEN_PATH,
    evaluate_case,
    load_approved_sources,
    load_cases,
)


PREDICT = (
    "Calculate churn for a customer with 22 months tenure, a one-year contract, "
    "monthly charges 53.75, DSL internet and 4 support calls."
)
RESULT = {"churn_probability": 0.137, "model_version": "fixture-v2"}
ACTION = '{"action":"predict_churn"}'


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setenv("CHURN_API_URL", "https://ml.test")
    monkeypatch.setenv("LLM_MODEL", "test-model:small")
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "AGENT_MODE"):
        monkeypatch.delenv(name, raising=False)


def completion(text, **extra):
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            **extra,
        },
    )


@pytest.fixture
def downstream():
    """Mock the gateway by selecting two sentences from the actual best passage."""
    seen = []

    def handle(request):
        seen.append(request)
        if request.url.path == "/predict":
            assert str(request.url) == "https://ml.test/predict"
            assert "authorization" not in request.headers
            return httpx.Response(200, json=RESULT)
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content)
        assert set(body) == {"model", "messages", "stream", "temperature"}
        assert body["stream"] is False and body["temperature"] == 0
        system, user = body["messages"]
        assert [system["role"], user["role"]] == ["system", "user"]
        assert all(1 <= len(m["content"]) <= 4000 for m in body["messages"])
        payload = json.loads(user["content"])
        assert payload["question"] not in system["content"]
        if "evidence" in payload:
            assert len("\n\n".join(payload["evidence"])) <= retrieval.MAX_CONTEXT_CHARS
            sentences = re.split(r"(?<=[.!?؟])\s+", payload["evidence"][0])
            return completion(" ".join(sentences[:2]))
        return completion(ACTION)

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        yield client, seen


@pytest.mark.parametrize(
    ("question", "source", "fragment"),
    [
        ("Explain subscriber attrition.", "churn_basics_en.txt", "leave a service"),
        ("ما المقصود بتسرّب العملاء؟", "churn_basics_ar.txt", "ترك العميل"),
        ("What does tenure_months mean?", "churn_basics_en.txt", "in months"),
        (
            "Which fields does /predict return?",
            "prediction_results_en.txt",
            "model_version",
        ),
        ("أين أجد معرّف إصدار النموذج؟", "prediction_results_ar.txt", "model_version"),
        ("Which contract values are accepted?", "prediction_inputs_en.txt", "two-year"),
        ("ما القيم المقبولة لخدمة الإنترنت؟", "prediction_inputs_ar.txt", "fiber"),
    ],
)
def test_real_corpus_extractive_generation(question, source, fragment, downstream):
    client, seen = downstream
    result = agent.answer(question, client)
    assert result["tool_calls"] == [] and result["sources"] == [source]
    assert fragment in result["answer"]
    assert result["answer"] in (retrieval.DOCS_DIR / source).read_text(encoding="utf-8")
    (req,) = seen
    assert str(req.url) == "http://localhost:8001/v1/chat/completions"
    assert json.loads(req.content)["model"] == "test-model:small"
    assert req.extensions["timeout"]["read"] == 65
    assert "authorization" not in req.headers
    assert not client.is_closed
    assert agent._last_run.get().operation == "generation"


@pytest.mark.parametrize(
    "question",
    [
        "Predict churn: what information is required?",
        "Which fields are needed to predict churn?",
        "ما المدخلات اللازمة للتنبؤ بانسحاب العميل؟",
    ],
)
def test_requirements_are_knowledge_even_with_prediction_terms(question, downstream):
    client, seen = downstream
    result = agent.answer(question, client)
    assert all(
        field in result["answer"] for field in agent.CustomerArguments.model_fields
    )
    assert len(seen) == 1 and result["tool_calls"] == []
    assert "prediction_inputs" in result["sources"][0]


def test_index_initialized_once_across_requests(monkeypatch, downstream):
    client, _ = downstream
    agent._index.cache_clear()
    original = retrieval.build_index
    builds = []

    def count(chunks):
        builds.append(1)
        return original(chunks)

    monkeypatch.setattr(retrieval, "build_index", count)
    with ThreadPoolExecutor(max_workers=3) as pool:
        replies = list(
            pool.map(lambda _: agent.answer("Define churn", client), range(5))
        )
    assert builds == [1] and all(reply["sources"] for reply in replies)


@pytest.mark.parametrize("mode", ["deterministic", "hybrid"])
def test_explicit_mode_and_credential_scope(monkeypatch, downstream, mode):
    client, seen = downstream
    monkeypatch.setenv("AGENT_MODE", mode)
    monkeypatch.setenv("LLM_API_KEY", "fixture-credential")
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.test/v1/")
    result = agent.answer(PREDICT, client, model="explicit:demo")
    assert result["tool_calls"][0]["result"] == RESULT
    assert result["answer"] == "Estimated churn probability is 0.137."
    assert agent._last_run.get().mode == mode
    if mode == "hybrid":
        gateway, prediction = seen
        assert str(gateway.url) == "https://gateway.test/v1/chat/completions"
        assert gateway.headers["authorization"] == "Bearer fixture-credential"
        assert json.loads(gateway.content)["model"] == "explicit:demo"
        assert agent._last_run.get().operation == "tool_proposal"
    else:
        (prediction,) = seen
        assert agent._last_run.get().operation is None
    assert "authorization" not in prediction.headers
    assert "authorization" not in client.headers
    assert not client.is_closed


def test_deterministic_only_bypasses_prediction_llm(monkeypatch, downstream):
    client, seen = downstream
    monkeypatch.setenv("AGENT_MODE", "deterministic")
    agent.answer("What does model_version mean?", client)
    assert [r.url.path for r in seen] == ["/v1/chat/completions"]


def test_hybrid_clarify_vetoes_execution():
    seen = []

    def veto(req):
        seen.append(req.url.path)
        return completion('{"action":"clarify"}')

    with httpx.Client(transport=httpx.MockTransport(veto)) as client:
        reply = agent.answer(PREDICT, client)
    assert seen == ["/v1/chat/completions"] and not reply["tool_calls"]
    assert agent._last_run.get().route == "clarification"


def test_verified_optional_proposal_arguments():
    args = agent.extract_customer_fields(PREDICT).fields
    seen = []

    def respond(req):
        seen.append(req.url.path)
        if req.url.path == "/predict":
            assert json.loads(req.content) == args
            return httpx.Response(200, json=RESULT)
        return completion(json.dumps({"action": "predict_churn", "arguments": args}))

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert agent.answer(PREDICT, client)["tool_calls"][0]["arguments"] == args
    assert seen == ["/v1/chat/completions", "/predict"]


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("What is the chance of thunderstorms?", "unsupported"),
        ("ما مواعيد رحلات الطيران؟", "unsupported"),
        ("What is the churn probability for this customer?", "clarification"),
        ("Predict churn with 10 months tenure and DSL", "clarification"),
        (PREDICT + " Or fiber.", "clarification"),
        (PREDICT.replace("22 months", "132 months"), "invalid"),
        (json.dumps(agent.extract_customer_fields(PREDICT).fields), "clarification"),
    ],
)
def test_no_http_when_evidence_or_intent_insufficient(downstream, question, route):
    client, seen = downstream
    reply = agent.answer(question, client)
    assert reply["answer"] and reply["sources"] == reply["tool_calls"] == seen == []
    assert agent._last_run.get().route == route


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (None, None),
        ({}, None),
        (
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        ),
        (
            {
                "prompt_tokens": 21,
                "completion_tokens": 6,
                "total_tokens": 27,
                "raw": "discard",
            },
            {"prompt_tokens": 21, "completion_tokens": 6, "total_tokens": 27},
        ),
        ({"prompt_tokens": True, "completion_tokens": -1, "total_tokens": "30"}, None),
    ],
)
def test_usage_is_context_local_and_never_part_of_output(usage, expected):
    def respond(req):
        if req.url.path == "/predict":
            return httpx.Response(200, json=RESULT)
        return completion(ACTION, **({"usage": usage} if usage is not None else {}))

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert set(agent.answer(PREDICT, client)) == {"answer", "tool_calls", "sources"}
        assert agent._last_run.get().usage == expected
        agent.answer("Predict churn", client)
        assert agent._last_run.get().usage is None


@pytest.mark.parametrize("case", load_cases(GOLDEN_PATH), ids=lambda c: c["id"])
def test_mock_assisted_agent_against_evaluator(case, downstream):
    client, seen = downstream
    sources = load_approved_sources(retrieval.DOCS_DIR / "approved_sources.json")
    response = agent.answer(case["question"], client)
    assert evaluate_case(case, response, lambda _: RESULT, sources) == (True, "ok")
    paths = {
        "predict": ["/v1/chat/completions", "/predict"],
        "answer": ["/v1/chat/completions"],
    }
    assert [req.url.path for req in seen] == paths.get(case["expected"], [])
    if case["expected"] == "predict":
        assert json.loads(seen[-1].content) == case["arguments"]
