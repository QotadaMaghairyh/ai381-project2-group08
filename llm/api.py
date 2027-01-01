"""Student 1 HTTP service. Run with python -m uvicorn llm.api:app --port 8002."""

import os
import re
import time
from contextlib import asynccontextmanager, suppress
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict

from llm import agent, agent_metrics, retrieval


class ChatRequest(BaseModel):
    # Length and emptiness belong to the bilingual guardrails.
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    question: str


class ToolCall(BaseModel):
    name: Literal["predict_churn"]
    arguments: agent.CustomerArguments
    result: agent.PredictionResult


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    tool_calls: list[ToolCall]
    refused: str | None = None


async def _body(request: Request) -> ChatRequest:
    """Parse once with the agent's duplicate-key checks and never echo a bad body."""
    media_type = (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
    )
    if media_type != "application/json" and not (
        media_type.startswith("application/") and media_type.endswith("+json")
    ):
        raise HTTPException(422, "invalid_request")
    try:
        raw = (await request.body()).decode("utf-8")
        body = ChatRequest.model_validate(agent._parse_object(raw))
        # JSON escapes can introduce unpaired surrogates after UTF-8 decoding.
        body.question.encode("utf-8")
        return body
    except (ValueError, RecursionError):
        raise HTTPException(422, "invalid_request") from None


def _service_error(exc: agent.AgentError | agent.PredictionError) -> HTTPException:
    code = exc.code if isinstance(exc, agent.AgentError) else str(exc)
    if code in agent.UNAVAILABLE_CODES:
        return HTTPException(503, code)
    if code in agent.BAD_UPSTREAM_CODES:
        return HTTPException(502, code)
    if code in {"gateway_message_limit", "sensitive_request"}:
        return HTTPException(422, code)
    if code == "gateway_http_error" and isinstance(exc, agent.AgentError):
        return HTTPException(503 if exc.status_code == 503 else 502, code)
    return HTTPException(502, "upstream_error")


def _corpus_ready() -> bool:
    """Detect missing or changed documents even when the serving index is warm."""
    try:
        chunks = retrieval.load_documents(retrieval.DOCS_DIR)
        with agent._index_lock:
            index = agent._index()
        return (
            bool(chunks)
            and isinstance(index, retrieval.RetrievalIndex)
            and tuple(chunks) == index.chunks
            and index.word_matrix.shape[0]
            == index.character_matrix.shape[0]
            == len(chunks)
        )
    except (OSError, ValueError, RecursionError):
        return False


def _probe(client, url: str, headers: dict | None = None) -> dict:
    """Read only successful JSON objects. Never forward diagnostics or redirects."""
    try:
        response = client.get(
            url, headers=headers or {}, timeout=2.0, follow_redirects=False
        )
        if response.status_code == 200:
            return agent._parse_object(response.content.decode("utf-8"))
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, RecursionError):
        pass
    return {}


def _readiness(client) -> dict[str, bool]:
    checks = {
        "corpus": _corpus_ready(),
        "mode": os.getenv("AGENT_MODE", "hybrid") in {"hybrid", "deterministic"},
        "prediction": False,
        "gateway": False,
        "model": False,
    }
    try:
        ml = agent._prediction_url().removesuffix("/predict")
        checks["prediction"] = _probe(client, ml + "/health").get("status") == "ok"
    except agent.PredictionError:
        pass

    try:
        base = agent._gateway_url().removesuffix("/chat/completions")
    except agent.AgentError:
        return checks
    key = os.getenv("LLM_API_KEY")
    if key and (not key.isascii() or not key.isprintable() or key.strip() != key):
        return checks
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    health = _probe(client, base.removesuffix("/v1") + "/health", headers)
    checks["gateway"] = health.get("status") == "ok"

    # The gateway can report liveness even when Ollama has no matching model.
    model = os.getenv("LLM_MODEL", "")
    if re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,199}", model
    ) and not agent._sensitive(model):
        models = _probe(client, base + "/models", headers).get("data")
        checks["model"] = isinstance(models, list) and any(
            isinstance(item, dict) and item.get("id") == model for item in models
        )
    return checks


def create_app(client=None) -> FastAPI:
    """Share one synchronous client per application lifespan, or borrow the caller's."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if client is not None:
            yield
        else:
            with httpx.Client(follow_redirects=False) as owned:
                app.state.client = owned
                try:
                    yield
                finally:
                    app.state.client = None

    app = FastAPI(title="AI381 Customer Churn Assistant", lifespan=lifespan)
    app.state.client = client

    metrics = agent_metrics.AgentMetrics()

    @app.middleware("http")
    async def observe_chat(request: Request, call_next):
        if request.method != "POST" or request.url.path != "/chat":
            return await call_next(request)
        start = time.perf_counter()
        binding = agent_metrics.current.set(metrics)
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            agent_metrics.current.reset(binding)
            run = getattr(request.state, "agent_run", None)
            with suppress(Exception):
                metrics.finish(
                    status, run.route if run else "", time.perf_counter() - start
                )

    @app.get("/metrics", response_class=Response)
    def scrape():
        return Response(
            generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST
        )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if app.state.client is None:
            raise HTTPException(503, "client_unavailable")
        checks = _readiness(app.state.client)
        ok = all(checks.values())
        return JSONResponse(
            {"status": "ready" if ok else "not_ready", "checks": checks},
            status_code=200 if ok else 503,
        )

    @app.post(
        "/chat",
        response_model=ChatResponse,
        response_model_exclude_none=True,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {"schema": ChatRequest.model_json_schema()}
                },
            }
        },
        responses={
            422: {"description": "Invalid request"},
            502: {"description": "Invalid upstream response"},
            503: {"description": "Dependency unavailable"},
        },
    )
    def chat(request: Request, body: ChatRequest = Depends(_body)):
        if app.state.client is None:
            raise HTTPException(503, "client_unavailable")
        try:
            result = agent.answer(body.question, client=app.state.client)
            return ChatResponse.model_validate(result)
        except (agent.AgentError, agent.PredictionError) as exc:
            raise _service_error(exc) from None
        except Exception:
            raise HTTPException(500, "internal_error") from None
        finally:
            # Transfer only safe operation metadata from the worker thread.
            request.state.agent_run = agent._last_run.get()

    return app


app = create_app()
