"""Opt-in real MLflow verification; all training and exports stay in a sandbox."""

import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    os.getenv("AI381_MLFLOW_E2E") != "1",
    reason="Real training is opt-in: set AI381_MLFLOW_E2E=1 on a suitable machine",
)


def _hashes(directory):
    return {
        str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.rglob("*")) if path.is_file()
    }


def _run(sandbox, env, *args, expected=0, timeout=90, input_text=None):
    result = subprocess.run(
        [sys.executable, "-B", *args], cwd=sandbox, env=env,
        capture_output=True, text=True, timeout=timeout, input=input_text,
    )
    assert result.returncode == expected, (
        f"Command {args[:2]} returned {result.returncode}, expected {expected}.\n"
        f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
    )
    return result


def _registry_state(client):
    model = client.get_registered_model("churn-model")
    versions = client.search_model_versions("name = 'churn-model'")
    fields = (
        "version", "run_id", "source", "status", "creation_timestamp",
        "last_updated_timestamp", "description", "tags", "aliases",
    )
    return {
        "registered_names": sorted(item.name for item in client.search_registered_models()),
        "aliases": dict(model.aliases),
        "updated": model.last_updated_timestamp,
        "tags": dict(model.tags),
        "description": model.description,
        "versions": [
            {field: getattr(version, field) for field in fields}
            for version in sorted(versions, key=lambda item: int(item.version))
        ],
    }


def test_mlflow_training_to_inference(tmp_path, monkeypatch):
    """Train the unchanged candidates and verify real registry/export behavior."""
    originals = _hashes(ROOT / "artifacts")
    report_path = Path(os.getenv(
        "AI381_MLFLOW_E2E_REPORT", str(tmp_path / "verification-report.json"),
    )).resolve()
    assert not report_path.is_relative_to(ROOT), "Report must be outside the checkout"
    report = {
        "status": "failed", "stage": "dependencies", "checks": [],
        "backend": "isolated SQLite with local artifacts",
        "synthetic_baseline_is_not_a_real_model_improvement": True,
    }
    old_uris = None
    sandbox = None
    try:
        # Imports happen only after the opt-in check; no fixture trains a model.
        import joblib
        import mlflow
        import mlflow.sklearn
        import numpy as np
        import pandas as pd
        from mlflow.models import Model

        assert mlflow.__version__ == "2.18.0"
        assert mlflow.active_run() is None
        old_uris = (mlflow.get_tracking_uri(), mlflow.get_registry_uri())
        sandbox = tmp_path / "sandbox"
        sandbox.mkdir()
        for name in ("src", "scripts"):
            shutil.copytree(
                ROOT / name, sandbox / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        (sandbox / "data").mkdir()
        shutil.copy2(ROOT / "data/churn_v1.csv", sandbox / "data/churn_v1.csv")
        # Even MLflow's fallback directories are now outside the real checkout.
        monkeypatch.chdir(sandbox)
        uri = f"sqlite:///{sandbox / 'mlflow.db'}"
        batch = f"e2e-{uuid.uuid4().hex}"
        sha = os.getenv("GITHUB_SHA") or subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
        ).strip()
        settings = {
            "MLFLOW_TRACKING_URI": uri, "MLFLOW_REGISTRY_URI": uri,
            "BATCH": batch, "GIT_SHA": sha, "DATA_FILE": "data/churn_v1.csv",
            "MODEL_DIR": str(sandbox / "artifacts"),
            "PYTHONPATH": str(sandbox), "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1", "BLIS_NUM_THREADS": "1",
            "TMPDIR": str(sandbox),
        }
        for key in ("MLFLOW_RUN_ID", "MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME"):
            monkeypatch.delenv(key, raising=False)
        for key, value in settings.items():
            monkeypatch.setenv(key, value)
        env = os.environ.copy()
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)
        client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
        location = (sandbox / "mlartifacts").as_uri()
        experiment_id = client.create_experiment("churn", artifact_location=location)
        assert client.get_experiment(experiment_id).artifact_location == location
        gate = runpy.run_path(str(sandbox / "scripts/promote.py"))
        budget, gain = gate["LATENCY_BUDGET_MS"], gate["MIN_GAIN"]
        assert (budget, gain) == (25.0, 0.005), "Do not weaken the project thresholds"
        report["thresholds"] = {"p95_ms": budget, "minimum_f1_gain": gain}

        report["stage"] = "training and tracking"
        _run(sandbox, env, "-m", "src.train.train_mlflow", timeout=360)
        runs = client.search_runs([experiment_id], f"tags.batch = '{batch}'")
        assert len(runs) == 3
        assert {run.data.params["model"] for run in runs} == {
            "logreg", "random_forest", "gradient_boosting",
        }
        digest = hashlib.sha256((sandbox / "data/churn_v1.csv").read_bytes()).hexdigest()[:12]
        customer = {
            "tenure_months": 12, "monthly_charges": 65.0, "support_calls": 1,
            "contract": "month-to-month", "internet_service": "fiber",
        }
        features = [
            "tenure_months", "monthly_charges", "support_calls", "contract", "internet_service",
        ]
        frame = pd.DataFrame([customer])[features]
        predictions = {}
        report["candidate_metrics"] = {}
        for run in runs:
            assert run.info.status == "FINISHED"
            assert run.data.params["data_file"] == "data/churn_v1.csv"
            assert run.data.params["data_sha256"] == digest
            assert run.data.tags["git_sha"] == sha
            assert run.info.artifact_uri.startswith(location + "/")
            metrics = run.data.metrics
            assert {"auc", "f1", "p95_latency_ms", "size_kb"} <= metrics.keys()
            assert all(math.isfinite(value) for value in metrics.values())
            assert 0 <= metrics["auc"] <= 1 and 0 <= metrics["f1"] <= 1
            assert metrics["p95_latency_ms"] >= 0 and metrics["size_kb"] > 0
            assert {f"f1_contract_{value}" for value in (
                "month-to-month", "one-year", "two-year",
            )} <= metrics.keys()
            assert any(key.startswith("clf__") for key in run.data.params)
            model_uri = run.data.tags["model_uri"]
            assert model_uri == f"runs:/{run.info.run_id}/model"
            download_dir = sandbox / "downloads" / run.info.run_id
            download_dir.mkdir(parents=True)
            model_path = Path(mlflow.artifacts.download_artifacts(
                artifact_uri=model_uri, dst_path=str(download_dir),
            ))
            description = Model.load(str(model_path / "MLmodel"))
            assert description.signature is not None
            assert description.signature.inputs.input_names() == features
            assert description.signature.outputs is not None
            example = description.saved_input_example_info
            assert example and (model_path / example["artifact_path"]).is_file()
            assert json.loads((model_path / example["artifact_path"]).read_text())
            model = mlflow.sklearn.load_model(model_uri)
            probability = float(model.predict_proba(frame)[0, 1])
            assert math.isfinite(probability) and 0 <= probability <= 1
            predictions[run.info.run_id] = probability
            report["candidate_metrics"][run.data.params["model"]] = {
                key: metrics[key] for key in ("f1", "auc", "p95_latency_ms", "size_kb")
            }
        report["checks"].append("three finished, fully logged and loadable candidates")
        eligible = [run for run in runs if run.data.metrics["p95_latency_ms"] <= budget]
        assert eligible, "No model meets the unchanged 25 ms latency gate"
        selected = max(eligible, key=lambda run: run.data.metrics["f1"])
        exports = sandbox / "artifacts"
        assert not exports.exists(), "Bootstrap must not use the committed champion"
        assert not client.search_registered_models(), "Registry must start empty"

        # Isolated test evidence for MLflow integration only.
        # Never use these fixtures as production evaluation evidence.
        test_digest = "a" * 64
        golden_hash = "b" * 64

        gate_report = sandbox / "test-gate-report.json"
        gate_receipt = sandbox / "test-gate-receipt.json"

        gate_report.write_text(json.dumps({
            "test_fixture": True,
            "metadata": {
                "git_commit_sha": sha,
                "golden_dataset_hash": golden_hash,
            },
        }))

        gate_receipt.write_text(json.dumps({
            "test_fixture": True,
            "passed": True,
            "exit_code": 0,
            "git_commit_sha": sha,
            "expected_commit_sha": sha,
            "golden_dataset_hash": golden_hash,
            "model_digest": test_digest,
            "llm_model": "test-only",
            "report_path": str(gate_report),
            "report_sha256": hashlib.sha256(
                gate_report.read_bytes()
            ).hexdigest(),
        }))

        env["DEPLOY_MODEL_DIGEST"] = test_digest
        report["synthetic_gate_fixture"] = True

        def promote(*extra, expected=0):
            return _run(
                sandbox, env, "scripts/promote.py", "--batch", batch,
                "--gate-receipt", str(gate_receipt),
                "--expected-commit-sha", sha,
                "--expected-golden-hash", golden_hash,
                *extra, expected=expected,
            )

        def verify_export(version):
            assert set(_hashes(exports)) == {"model.joblib", "metadata.json", "champion.json"}
            metadata = json.loads((exports / "metadata.json").read_text())
            assert metadata == json.loads((exports / "champion.json").read_text())
            assert metadata["mlflow_run_id"] == selected.info.run_id
            assert metadata["mlflow_model_version"] == int(version.version)
            assert version.run_id == selected.info.run_id and version.status == "READY"
            assert metadata["model_version"] == sha[:7]
            assert metadata["model"] == selected.data.params["model"]
            assert metadata["data_sha256"] == digest
            assert metadata["data_file"] == "data/churn_v1.csv"
            for key in ("f1", "auc"):
                assert metadata[key] == round(selected.data.metrics[key], 3)
            assert metadata["p95_latency_ms"] == round(selected.data.metrics["p95_latency_ms"], 2)
            exported = joblib.load(exports / "model.joblib").predict_proba(frame)
            registered = mlflow.sklearn.load_model("models:/churn-model@champion").predict_proba(frame)
            np.testing.assert_allclose(exported, registered, rtol=0, atol=1e-12)
            assert abs(exported[0, 1] - predictions[selected.info.run_id]) < 1e-12
            # Fresh interpreter avoids conftest's temporary model and cached API imports.
            _run(sandbox, env, "-c", '''
import json, sys
from fastapi.testclient import TestClient
from src.app.main import app
expected = json.load(sys.stdin)
with TestClient(app) as client:
    health = client.get('/health')
    assert health.status_code == 200
    assert health.json() == {'status': 'ok', **expected['metadata']}
    prediction = client.post('/predict', json=expected['customer'])
    assert prediction.status_code == 200
    assert prediction.json() == {
        'churn_probability': expected['probability'],
        'model_version': expected['metadata']['model_version'],
    }
''', input_text=json.dumps({
                "customer": customer, "metadata": metadata,
                "probability": round(predictions[selected.info.run_id], 3),
            }))

        report["stage"] = "first promotion, registry, export and inference"
        result = promote()
        assert "No champion yet" in result.stdout and "PROMOTED:" in result.stdout
        first = client.get_model_version_by_alias("churn-model", "champion")
        assert len(client.search_model_versions("name = 'churn-model'")) == 1
        verify_export(first)
        report["checks"].append("bootstrap promotion, registry alias, export and API consistency")

        report["stage"] = "synthetic improvement baseline"
        synthetic = sandbox / "synthetic-baseline.json"
        baseline_f1 = selected.data.metrics["f1"] - gain - 0.01
        assert 0 <= baseline_f1 <= 1
        # Keep the complete verified sandbox metadata, including latency.
        # Only the baseline model label and F1 are synthetic.
        synthetic_champion = json.loads((exports / "champion.json").read_text())
        synthetic_champion.update({
            "model": "SYNTHETIC BASELINE: gate test only, not a trained model",
            "f1": baseline_f1,
        })
        synthetic.write_text(json.dumps(synthetic_champion))
        result = promote("--champion-file", str(synthetic))
        assert "PROMOTED:" in result.stdout
        improved = client.get_model_version_by_alias("churn-model", "champion")
        assert int(improved.version) > int(first.version)
        assert len(client.search_model_versions("name = 'churn-model'")) == 2
        verify_export(improved)
        report["checks"].append("improvement branch using a labeled synthetic baseline")

        report["stage"] = "rejection and state preservation"
        champion = json.loads((exports / "champion.json").read_text())
        assert selected.data.metrics["f1"] < champion["f1"] + gain
        before_exports, before_registry = _hashes(exports), _registry_state(client)
        result = promote(expected=1)
        assert "BLOCKED: F1" in result.stdout
        assert _hashes(exports) == before_exports
        assert _registry_state(client) == before_registry
        report["checks"].append("insufficient-gain rejection leaves exports and registry unchanged")
        report["stage"], report["status"] = "complete", "passed"
    except BaseException as error:
        # No exception text, input rows, models, environment, or DB enter the report.
        report["status"], report["error_type"] = "failed", type(error).__name__
        raise
    finally:
        if old_uris is not None:
            mlflow.set_tracking_uri(old_uris[0])
            mlflow.set_registry_uri(old_uris[1])
        preserved = _hashes(ROOT / "artifacts") == originals
        report["committed_artifacts_unchanged"] = preserved
        if not preserved:
            report["status"] = "failed"
        cleanup_error = None
        try:
            if sandbox is not None and sandbox.exists():
                shutil.rmtree(sandbox)
        except OSError as error:
            cleanup_error = error
            report.update(status="failed", stage="sandbox cleanup", error_type=type(error).__name__)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        assert preserved, "Committed artifacts changed during verification"
        if cleanup_error is not None:
            raise cleanup_error
