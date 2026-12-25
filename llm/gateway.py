from __future__ import annotations

import os
import time
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

from llm.telemetry import new_trace_id, record_mlflow_span, span

UPSTREAM_URL = os.getenv("LLM_UPSTREAM", "http://ollama:11434").rstrip("/")
DEFAULT_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")
TIMEOUT_SECONDS = float(os.getenv("LLM_GATEWAY_TIMEOUT", "60"))

app = FastAPI(title="AI381 LLM Gateway", version="0.1.0")

METRICS: dict[str, float] = {
    "llm_requests_total": 0.0,
    "llm_errors_total": 0.0,
    "llm_prompt_tokens_total": 0.0,
    "llm_generation_tokens_total": 0.0,
    "llm_latency_seconds_sum": 0.0,
}


class ChatMessage(BaseModel):
    role: str
    content: str = Field(min_length=1, max_length=4000)


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    temperature: float = 0.2
    stream: bool = False


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "upstream": UPSTREAM_URL}


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
            resp = await client.get(f"{UPSTREAM_URL}/api/tags")
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"upstream unavailable: {type(exc).__name__}") from exc

    models = [
        {"id": item.get("name", DEFAULT_MODEL), "object": "model"}
        for item in data.get("models", [])
    ]
    return {"object": "list", "data": models}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
    trace_id = new_trace_id()
    model = req.model or DEFAULT_MODEL
    start = time.perf_counter()
    METRICS["llm_requests_total"] += 1.0

    payload = {
        "model": model,
        "messages": [m.model_dump() for m in req.messages],
        "stream": False,
        "options": {"temperature": req.temperature},
    }

    rec: dict[str, Any] = {}
    try:
        with span("llm_gateway", trace_id=trace_id, attributes={"model": model}) as span_rec:
            rec = span_rec
            async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
                resp = await client.post(f"{UPSTREAM_URL}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
    except httpx.HTTPError as exc:
        METRICS["llm_errors_total"] += 1.0
        rec["status"] = "error"
        raise HTTPException(status_code=502, detail=f"upstream error: {type(exc).__name__}") from exc
    finally:
        if rec:
            rec.setdefault("duration_seconds", round(time.perf_counter() - start, 6))
            record_mlflow_span(rec)

    elapsed = time.perf_counter() - start
    prompt_tokens = float(data.get("prompt_eval_count") or 0)
    gen_tokens = float(data.get("eval_count") or 0)
    METRICS["llm_prompt_tokens_total"] += prompt_tokens
    METRICS["llm_generation_tokens_total"] += gen_tokens
    METRICS["llm_latency_seconds_sum"] += elapsed

    content = (data.get("message") or {}).get("content", "")
    return {
        "id": f"chatcmpl-{trace_id[:12]}",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(gen_tokens),
            "total_tokens": int(prompt_tokens + gen_tokens),
        },
    }


@app.get("/metrics")
def metrics() -> Response:
    lines = [
        "# TYPE llm_requests_total counter",
        f"llm_requests_total {METRICS['llm_requests_total']}",
        "# TYPE llm_errors_total counter",
        f"llm_errors_total {METRICS['llm_errors_total']}",
        "# TYPE llm_prompt_tokens_total counter",
        f"llm_prompt_tokens_total {METRICS['llm_prompt_tokens_total']}",
        "# TYPE llm_generation_tokens_total counter",
        f"llm_generation_tokens_total {METRICS['llm_generation_tokens_total']}",
        "# TYPE llm_latency_seconds_sum counter",
        f"llm_latency_seconds_sum {METRICS['llm_latency_seconds_sum']}",
    ]
    return Response(content="\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")
