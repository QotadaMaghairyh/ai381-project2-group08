from __future__ import annotations

import csv
import importlib
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from drift.check_drift import evaluate_drift, population_stability_index
from llm.telemetry import new_trace_id, record_mlflow_span, redact_text, span


class TestStudent3Observability(unittest.TestCase):
    def test_psi_no_drift_and_drift(self) -> None:
        expected = [10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
        same = [10, 12, 14, 16, 18, 20, 22, 24, 26, 28]
        shifted = [60, 65, 70, 75, 80, 85, 90, 95, 100, 105]

        no_drift = evaluate_drift(expected, same, threshold=0.2)
        self.assertEqual(no_drift["psi"], 0.0)
        self.assertFalse(no_drift["drifted"])

        drifted = evaluate_drift(expected, shifted, threshold=0.2)
        self.assertGreaterEqual(drifted["psi"], 0.2)
        self.assertTrue(drifted["drifted"])
        self.assertEqual(population_stability_index(expected, shifted), drifted["psi"])

    def test_drift_cli_textfile_export(self) -> None:
        from drift import check_drift

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            exp_csv = tmp / "exp.csv"
            act_csv = tmp / "act.csv"
            prom_out = tmp / "drift.prom"

            for path, vals in [(exp_csv, [1, 2, 3, 4, 5]), (act_csv, [10, 20, 30, 40, 50])]:
                with path.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["tenure_months"])
                    w.writeheader()
                    for v in vals:
                        w.writerow({"tenure_months": v})

            argv = [
                "check_drift.py",
                "--expected",
                str(exp_csv),
                "--actual",
                str(act_csv),
                "--column",
                "tenure_months",
                "--threshold",
                "0.2",
                "--textfile-out",
                str(prom_out),
            ]
            with patch.object(sys, "argv", argv):
                check_drift._cli()

            content = prom_out.read_text(encoding="utf-8")
            self.assertIn('churn_feature_psi{feature="tenure_months"}', content)
            self.assertIn("# TYPE churn_feature_psi gauge", content)

    def test_telemetry_redaction_and_mlflow_without_uri(self) -> None:
        redacted = redact_text("Bearer sk-secret-12345")
        self.assertNotIn("sk-secret-12345", redacted)

        tid = new_trace_id()
        with span("llm_gateway", trace_id=tid, attributes={"model": "qwen2.5:1.5b"}) as rec:
            rec["status"] = "ok"

        with patch("llm.telemetry.mlflow_tracking_uri", return_value=""):
            self.assertFalse(record_mlflow_span(rec))

    def test_telemetry_mlflow_mock_span_recording(self) -> None:
        recorded: list[str] = []

        class _Span:
            def __init__(self, name: str) -> None:
                self.name = name
                self.attrs: dict[str, object] = {}

            def __enter__(self) -> "_Span":
                recorded.append(self.name)
                return self

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

            def set_attributes(self, attrs: dict[str, object]) -> None:
                self.attrs.update(attrs)

        dummy_mlflow = types.SimpleNamespace(
            set_tracking_uri=lambda uri: None,
            set_experiment=lambda name: None,
            start_span=lambda name=None, **kwargs: _Span(str(name or "span")),
        )

        tid = new_trace_id()
        with span("llm_gateway", trace_id=tid, attributes={"model": "qwen2.5:1.5b"}) as rec:
            rec["status"] = "ok"
            rec["duration_seconds"] = 0.12

        with (
            patch.dict(sys.modules, {"mlflow": dummy_mlflow}),
            patch("llm.telemetry.mlflow_tracking_uri", return_value="http://127.0.0.1:5000"),
        ):
            ok = record_mlflow_span(rec)
            self.assertTrue(ok)
            self.assertEqual(recorded, ["llm_gateway"])

    def test_gateway_metrics_and_health_with_mock_deps(self) -> None:
        class _FakeHTTPStatusError(Exception):
            def __init__(self, status_code: int = 502) -> None:
                self.response = types.SimpleNamespace(status_code=status_code)

        class _FakeAsyncClient:
            def __init__(self, timeout: float = 10.0) -> None:
                self.timeout = timeout

            async def __aenter__(self) -> "_FakeAsyncClient":
                return self

            async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

            async def post(self, *args: object, **kwargs: object) -> object:
                raise _FakeHTTPStatusError(502)

        class _FakeFastAPI:
            def __init__(self, title: str = "", **kwargs: object) -> None:
                self.routes: dict[tuple[str, str], object] = {}

            def get(self, path: str):
                def _dec(fn):
                    self.routes[("GET", path)] = fn
                    return fn
                return _dec

            def post(self, path: str):
                def _dec(fn):
                    self.routes[("POST", path)] = fn
                    return fn
                return _dec

        class _FakeResponse:
            def __init__(self, content: str = "", media_type: str = "") -> None:
                self.content = content
                self.media_type = media_type

        fake_fastapi = types.SimpleNamespace(FastAPI=_FakeFastAPI, HTTPException=Exception, Response=_FakeResponse)
        fake_httpx = types.SimpleNamespace(AsyncClient=_FakeAsyncClient, HTTPStatusError=_FakeHTTPStatusError)
        fake_pydantic = types.SimpleNamespace(BaseModel=object, Field=lambda *a, **kw: None)

        with (
            patch.dict(
                sys.modules,
                {
                    "fastapi": fake_fastapi,
                    "httpx": fake_httpx,
                    "pydantic": fake_pydantic,
                },
            ),
            patch.dict(os.environ, {"LLM_UPSTREAM": "http://127.0.0.1:59999"}),
        ):
            import llm.gateway as gw
            importlib.reload(gw)

            health = gw.health()
            self.assertEqual(health["status"], "ok")
            metrics_text = gw.metrics()
            self.assertIn("llm_requests_total", metrics_text.content)



    def test_chat_completions_fault_injection_and_recovery(self) -> None:
        import asyncio
        import importlib
        import sys
        import types
        from unittest.mock import patch

        class _FakeHTTPStatusError(Exception):
            pass

        class _FakeResp:
            def __init__(self, payload: dict[str, object], status_code: int = 200) -> None:
                self._payload = payload
                self.status_code = status_code

            def raise_for_status(self) -> None:
                if self.status_code >= 400:
                    raise _FakeHTTPStatusError(f"HTTP {self.status_code}")

            def json(self) -> dict[str, object]:
                return self._payload

        class _ScriptedClient:
            mode = "ok"

            def __init__(self, timeout: float = 10.0) -> None:
                self.timeout = timeout

            async def __aenter__(self) -> "_ScriptedClient":
                return self

            async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

            async def post(self, *args: object, **kwargs: object) -> _FakeResp:
                if _ScriptedClient.mode == "fail":
                    raise _FakeHTTPStatusError("upstream down")
                return _FakeResp(
                    {
                        "message": {"content": "ok"},
                        "prompt_eval_count": 12,
                        "eval_count": 8,
                    }
                )

        class _FakeHTTPException(Exception):
            def __init__(self, status_code: int, detail: str = "") -> None:
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        class _FakeFastAPI:
            def __init__(self, title: str = "", **kwargs: object) -> None:
                self.routes: dict[tuple[str, str], object] = {}

            def get(self, path: str):
                def _dec(fn):
                    self.routes[("GET", path)] = fn
                    return fn
                return _dec

            def post(self, path: str):
                def _dec(fn):
                    self.routes[("POST", path)] = fn
                    return fn
                return _dec

        class _FakeResponse:
            def __init__(self, content: str = "", media_type: str = "") -> None:
                self.content = content
                self.media_type = media_type

        class _FakeField:
            def __init__(self, default: object = None, **kwargs: object) -> None:
                self.default = default

        class _FakeBaseModel:
            def __init__(self, **kwargs: object) -> None:
                for k, v in kwargs.items():
                    setattr(self, k, v)

        recorded_spans: list[dict[str, object]] = []

        fake_fastapi = types.SimpleNamespace(
            FastAPI=_FakeFastAPI,
            HTTPException=_FakeHTTPException,
            Response=_FakeResponse,
        )
        fake_httpx = types.SimpleNamespace(
            AsyncClient=_ScriptedClient,
            HTTPError=_FakeHTTPStatusError,
            HTTPStatusError=_FakeHTTPStatusError,
        )
        fake_pydantic = types.SimpleNamespace(
            BaseModel=_FakeBaseModel,
            Field=lambda default=None, **kw: default,
        )

        with (
            patch.dict(
                sys.modules,
                {
                    "fastapi": fake_fastapi,
                    "httpx": fake_httpx,
                    "pydantic": fake_pydantic,
                },
            ),
            patch.dict(os.environ, {"LLM_UPSTREAM": "http://127.0.0.1:59999"}),
        ):
            import llm.gateway as gw
            importlib.reload(gw)
            gw.httpx.AsyncClient = _ScriptedClient
            gw.httpx.HTTPError = _FakeHTTPStatusError
            gw.HTTPException = _FakeHTTPException

            with patch.object(gw, "record_mlflow_span", side_effect=lambda r: recorded_spans.append(dict(r))):
                msg = gw.ChatMessage(role="user", content="hi")
                msg.model_dump = lambda: {"role": "user", "content": "hi"}
                req = gw.ChatCompletionRequest(model="qwen2.5:1.5b", messages=[msg], temperature=0.0)

                # 1. Success
                _ScriptedClient.mode = "ok"
                out = asyncio.run(gw.chat_completions(req))
                self.assertEqual(out["choices"][0]["message"]["content"], "ok")
                self.assertEqual(recorded_spans[-1]["status"], "ok")

                # 2. Upstream failure + error counter + error span
                _ScriptedClient.mode = "fail"
                before_errors = gw.METRICS["llm_errors_total"]
                with self.assertRaises(_FakeHTTPException) as ctx:
                    asyncio.run(gw.chat_completions(req))
                self.assertEqual(ctx.exception.status_code, 502)
                self.assertEqual(gw.METRICS["llm_errors_total"], before_errors + 1.0)
                self.assertEqual(recorded_spans[-1]["status"], "error")
                self.assertIn("duration_seconds", recorded_spans[-1])
                self.assertGreaterEqual(float(recorded_spans[-1]["duration_seconds"]), 0.0)

                # 3. Recovery
                _ScriptedClient.mode = "ok"
                recovered = asyncio.run(gw.chat_completions(req))
                self.assertEqual(recovered["choices"][0]["message"]["content"], "ok")
                self.assertEqual(recorded_spans[-1]["status"], "ok")
                self.assertIn("duration_seconds", recorded_spans[-1])
                self.assertGreaterEqual(float(recorded_spans[-1]["duration_seconds"]), 0.0)


if __name__ == "__main__":
    unittest.main()
