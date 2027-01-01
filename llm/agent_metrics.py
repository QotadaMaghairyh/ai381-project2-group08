"""Per-app Prometheus metrics and best-effort delivery to Student 3's exporter.

Only POST /chat contributes requests and latency (through response construction).
Request statuses: success, refused, clarification, invalid, unsupported, error.
Operations count completed attempts (success/error), including response validation.
An empty retrieval is a successful search. LLM usage is gateway-reported, so do
not sum these token counters with the gateway's own view of the same traffic.
"""

import json
import logging
import os
from contextlib import suppress
from contextvars import ContextVar
from queue import Queue
from threading import Lock, Thread

from prometheus_client import CollectorRegistry, Counter, Histogram

from llm import telemetry


_diagnostics = logging.getLogger("uvicorn.error.agent_prediction")


class AgentMetrics:
    def __init__(self):
        self.registry = CollectorRegistry()

        def counter(name, description, labels=()):
            return Counter("agent_" + name, description, labels, registry=self.registry)

        self.requests = counter(
            "requests_total", "Completed POST /chat requests.", ("status",)
        )
        self.decisions = counter(
            "prediction_decisions_total",
            "Hybrid authorization outcomes for validated prediction requests.",
            ("decision",),
        )
        self.duration = Histogram(
            "agent_request_duration_seconds",
            "POST /chat response construction time.",
            buckets=(
                0.005,
                0.01,
                0.025,
                0.05,
                0.1,
                0.25,
                0.5,
                1,
                2.5,
                5,
                10,
                20,
                40,
                65,
                90,
            ),
            registry=self.registry,
        )
        self.operations = {
            "predict_churn": counter(
                "tool_calls_total", "Prediction POST attempts.", ("status",)
            ),
            "retrieval": counter(
                "retrieval_requests_total",
                "Retrieval attempts including index access.",
                ("status",),
            ),
            "llm": counter(
                "llm_calls_total", "Gateway completion POST attempts.", ("status",)
            ),
        }
        self.prompt = counter(
            "llm_prompt_tokens_total", "Valid reported prompt tokens."
        )
        self.completion = counter(
            "llm_completion_tokens_total", "Valid reported completion tokens."
        )
        self.usage = counter(
            "llm_usage_reports_total",
            "Gateway token coverage: complete, partial or unavailable.",
            ("status",),
        )
        self.failures = counter(
            "telemetry_export_failures_total",
            "Configured span exports failed or dropped.",
        )

    def observe(self, record: dict) -> None:
        name = record["span"]
        if name == "agent":
            decision = record["attributes"].get("decision")
            if decision in ("authorized", "clarify", "rejected", "unavailable"):
                self.decisions.labels(decision).inc()
        if name in self.operations:
            status = "success" if record["status"] == "ok" else "error"
            self.operations[name].labels(status).inc()
        if name == "llm":
            attrs = record["attributes"]
            reported = 0
            for key, counter in (
                ("prompt_tokens", self.prompt),
                ("completion_tokens", self.completion),
            ):
                if key in attrs:
                    counter.inc(attrs[key])
                    reported += 1
            self.usage.labels(("unavailable", "partial", "complete")[reported]).inc()

    def finish(self, status_code: int, route: str, duration: float) -> None:
        status = "success"
        if status_code >= 400:
            status = "error"
        elif route in {"refused", "clarification", "invalid", "unsupported"}:
            status = route
        self.requests.labels(status).inc()
        self.duration.observe(duration)


# AnyIO copies this binding into FastAPI's synchronous handler thread.
current: ContextVar[AgentMetrics | None] = ContextVar("agent_metrics", default=None)


class _Exports:
    """One lazy daemon per process. Never wait for MLflow in a request.

    No agent retries. A stuck SDK call occupies the worker, then excess records
    are dropped and counted. Pending records may be lost at process shutdown.
    """

    def __init__(self, capacity: int = 256):
        self.queue = Queue(maxsize=capacity)
        self.lock = Lock()
        self.worker = Thread(
            target=self._consume, name="agent-span-export", daemon=True
        )

    def submit(self, record: dict, failures: Counter | None):
        with self.lock:
            if not self.worker.is_alive():
                self.worker.start()
        self.queue.put_nowait((record, failures))

    def _consume(self):
        while True:
            record, failures = self.queue.get()
            try:
                try:
                    ok = telemetry.record_mlflow_span(record)
                except Exception:
                    ok = False
                if not ok and failures is not None:
                    failures.inc()
            finally:
                self.queue.task_done()


_exports = _Exports()


def publish(record: dict) -> None:
    """Observe one completed agent-side span. Only enqueue when configured."""
    if (
        record["span"] == "agent"
        and "validation" in record["attributes"]
        and os.getenv("AGENT_PREDICTION_DIAGNOSTICS") == "1"
    ):
        # Never serialize the whole span. The trace ID stays out of metric labels.
        with suppress(Exception):
            fields = (
                "mode", "route", "validation", "proposal", "decision",
                "execution", "tool_attempts", "tool_count",
            )
            event = {key: record["attributes"][key] for key in fields}
            event["trace_id"] = record["trace_id"]
            _diagnostics.info("agent_prediction %s", json.dumps(event))
    metrics = current.get()
    failures = metrics.failures if metrics is not None else None
    if metrics is not None:
        metrics.observe(record)
    try:
        if telemetry.mlflow_tracking_uri():
            _exports.submit(record, failures)
    except Exception:
        if failures is not None:
            failures.inc()
