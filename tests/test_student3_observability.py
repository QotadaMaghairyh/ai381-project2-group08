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


if __name__ == "__main__":
    unittest.main()
