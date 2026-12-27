from __future__ import annotations

import os
import re
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
_TOKEN_RE = re.compile(r"(?i)(bearer|api[_-]?key|token|password|secret)\s*[:=]?\s*\S+")


def redact_text(value: str | None) -> str:
    if not value:
        return ""
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", value)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    redacted = _TOKEN_RE.sub(r"\1=[REDACTED]", redacted)
    return redacted[:256]


def new_trace_id() -> str:
    return uuid.uuid4().hex


def mlflow_tracking_uri() -> str | None:
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    return uri or None


@contextmanager
def span(
    name: str,
    *,
    trace_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    start = time.perf_counter()
    record: dict[str, Any] = {
        "span": name,
        "trace_id": trace_id or new_trace_id(),
        "status": "ok",
        "attributes": {
            k: redact_text(str(v)) if isinstance(v, str) else v
            for k, v in (attributes or {}).items()
            if k not in {"prompt", "raw_input", "authorization", "api_key"}
        },
    }
    try:
        yield record
    except Exception as exc:
        record["status"] = "error"
        record["error_type"] = type(exc).__name__
        raise
    finally:
        record["duration_seconds"] = round(time.perf_counter() - start, 6)


def record_mlflow_span(record: dict[str, Any]) -> bool:
    uri = mlflow_tracking_uri()
    if not uri:
        return False
    try:
        import mlflow
        mlflow.set_tracking_uri(uri)
        experiment = os.getenv("MLFLOW_EXPERIMENT_NAME", "ai381-llm-gateway")
        mlflow.set_experiment(experiment)
        span_name = str(record.get("span", "llm_gateway"))
        attrs = {
            "trace_id": str(record.get("trace_id", "")),
            "status": str(record.get("status", "ok")),
            "duration_seconds": str(record.get("duration_seconds", 0.0)),
        }
        if hasattr(mlflow, "start_span"):
            with mlflow.start_span(name=span_name) as ml_span:
                if hasattr(ml_span, "set_attributes"):
                    ml_span.set_attributes(attrs)
            return True
        with mlflow.start_run(run_name=f"llm-span-{span_name}", nested=True):
            mlflow.log_params(attrs)
            mlflow.log_metric("duration_seconds", float(record.get("duration_seconds", 0.0)))
        return True
    except Exception:
        return False
