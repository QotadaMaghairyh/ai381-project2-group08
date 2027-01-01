"""Lab 3: the promotion gate. Only a better model becomes the champion.

    python scripts/promote.py                      # compares this batch's best candidate with the champion
    python scripts/promote.py --batch abc1234      # a specific batch (default: the BATCH or GIT_SHA environment variable)

How it decides (you write the thresholds, see the TODOs):
1. Pick the best candidate of the batch by F1 among those that are fast enough (p95 latency budget).
2. Compare it with the current champion, whose numbers live in artifacts/champion.json (a CI runner forgets
     everything between runs, so the champion's numbers are kept in Git). In CI the workflow passes the champion
     from the base branch with --champion-file, so a pull request is judged against what is on main today.
3. Better by at least MIN_GAIN F1 points -> promote: register the model in MLflow, set the alias "champion",
     export it to artifacts/ (this is what the Dockerfile packages) and write the new artifacts/champion.json.
     Not better -> exit code 1. In CI that is a red run: the gate blocked the model.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
from mlflow import MlflowClient

REGISTERED_NAME = "churn-model"
ARTIFACTS = Path("artifacts")
CHAMPION_FILE = ARTIFACTS / "champion.json"
GATE_RECEIPT_FILE = ARTIFACTS / "ci_gate_receipt.json"
LATENCY_BUDGET_MS = 25.0  # TODO 1: choose your own p95 latency budget and say why in MODEL_SELECTION.md
MIN_GAIN = 0.005  # TODO 2: how much better (F1 points) must a model be to replace the champion, and why?


def _resolve_expected_commit_sha(explicit_sha: str | None) -> str:
    sha = (explicit_sha or os.getenv("GITHUB_SHA") or os.getenv("GIT_SHA") or "").strip().lower()
    if sha:
        return sha
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip().lower()
    except Exception:
        return ""


def _sha_matches(actual: str, expected: str) -> bool:
    return (
        isinstance(actual, str)
        and isinstance(expected, str)
        and re.fullmatch(r"[0-9a-f]{40}", actual) is not None
        and actual == expected
    )


def verify_gate_receipt(
    receipt_path: Path,
    expected_commit_sha: str | None,
    expected_golden_hash: str | None,
) -> dict:
    if not receipt_path.is_file():
        raise RuntimeError(f"BLOCKED: missing CI gate receipt at {receipt_path}")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"BLOCKED: invalid CI gate receipt JSON: {exc}") from exc

    if not isinstance(receipt, dict):
        raise RuntimeError("BLOCKED: CI gate receipt must be a JSON object.")

    if receipt.get("passed") is not True or receipt.get("exit_code") != 0:
        raise RuntimeError("BLOCKED: CI gate receipt does not indicate a passing run (fail-closed).")

    report_raw = (receipt.get("report_path") or "").strip()
    expected_report_sha = (receipt.get("report_sha256") or "").strip().lower()
    report_path = Path(report_raw)
    if not report_raw or not report_path.is_file() or not expected_report_sha:
        raise RuntimeError("BLOCKED: gate report missing or report_sha256 unset.")

    actual_report_sha = hashlib.sha256(report_path.read_bytes()).hexdigest().lower()
    if actual_report_sha != expected_report_sha:
        raise RuntimeError(
            f"BLOCKED: gate report SHA-256 mismatch (actual={actual_report_sha}, receipt={expected_report_sha})."
        )

    receipt_sha = (receipt.get("git_commit_sha") or "").strip().lower()
    expected_sha = _resolve_expected_commit_sha(expected_commit_sha)
    if not receipt_sha or not expected_sha:
        raise RuntimeError("BLOCKED: missing commit SHA for CI gate verification.")
    if not _sha_matches(receipt_sha, expected_sha):
        raise RuntimeError(f"BLOCKED: commit SHA mismatch (receipt={receipt_sha}, expected={expected_sha}).")

    receipt_expected_sha = (receipt.get("expected_commit_sha") or "").strip().lower()
    if not _sha_matches(receipt_expected_sha, expected_sha):
        raise RuntimeError(
            f"BLOCKED: receipt expected_commit_sha mismatch ({receipt_expected_sha} != {expected_sha})."
        )

    golden_hash = (receipt.get("golden_dataset_hash") or "").strip().lower()
    if not golden_hash:
        raise RuntimeError("BLOCKED: golden_dataset_hash missing in CI gate receipt.")

    expected_golden = (expected_golden_hash or "").strip().lower()
    if expected_golden and golden_hash != expected_golden:
        raise RuntimeError(
            f"BLOCKED: golden_dataset_hash mismatch (receipt={golden_hash}, expected={expected_golden})."
        )

    model_digest = receipt.get("model_digest")
    expected_digest = os.getenv("DEPLOY_MODEL_DIGEST", "")

    if not isinstance(model_digest, str) or not re.fullmatch(
        r"[0-9a-f]{64}", model_digest
    ):
        raise RuntimeError("BLOCKED: Missing or invalid model digest.")

    if not re.fullmatch(r"[0-9a-f]{64}", expected_digest):
        raise RuntimeError("BLOCKED: Missing or invalid deployment digest.")

    if model_digest != expected_digest:
        raise RuntimeError("BLOCKED: Model digest mismatch.")

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        metadata = report["metadata"]
        if not isinstance(metadata, dict):
            raise ValueError("Invalid metadata")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("BLOCKED: Invalid report metadata.") from exc

    if not _sha_matches(metadata.get("git_commit_sha"), expected_sha):
        raise RuntimeError("BLOCKED: Report commit SHA mismatch.")

    if metadata.get("golden_dataset_hash") != golden_hash:
        raise RuntimeError("BLOCKED: Report dataset hash mismatch.")

    return receipt


def best_candidate(batch: str) -> dict:
    runs = mlflow.search_runs(
        experiment_names=["churn"], filter_string=f"tags.batch = '{batch}'", output_format="list"
    )
    fast = [r for r in runs if r.data.metrics.get("p95_latency_ms", 1e9) <= LATENCY_BUDGET_MS]
    if not runs:
        sys.exit(f"No runs found for batch '{batch}'. Did train_mlflow.py run against the same MLflow server?")
    if not fast:
        sys.exit(f"BLOCKED: no candidate is within the {LATENCY_BUDGET_MS} ms latency budget.")
    run = max(fast, key=lambda r: r.data.metrics["f1"])
    return {
        "run_id": run.info.run_id,
        "model": run.data.params["model"],
        "f1": run.data.metrics["f1"],
        "auc": run.data.metrics["auc"],
        "p95_latency_ms": run.data.metrics["p95_latency_ms"],
        "data_file": run.data.params.get("data_file", os.getenv("DATA_FILE", "data/churn_v1.csv")),
        "data_sha256": run.data.params["data_sha256"],
        "model_uri": run.data.tags["model_uri"],
    }


def current_champion(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def promote(candidate: dict, gate_receipt: dict) -> None:
    client = MlflowClient()
    version = mlflow.register_model(candidate["model_uri"], REGISTERED_NAME)
    client.set_registered_model_alias(REGISTERED_NAME, "champion", version.version)

    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}@champion")
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACTS / "model.joblib")
    meta = {
        "model_version": os.getenv("GIT_SHA", "local")[:7],  # the Dockerfile overwrites this with the image's commit
        "mlflow_run_id": candidate["run_id"],
        "mlflow_model_version": int(version.version),
        "model": candidate["model"],
        "data_file": candidate["data_file"],
        "data_sha256": candidate["data_sha256"],
        "auc": round(candidate["auc"], 3),
        "f1": round(candidate["f1"], 3),
        "p95_latency_ms": round(candidate["p95_latency_ms"], 2),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gate_commit_sha": gate_receipt["git_commit_sha"],
        "gate_report_sha256": gate_receipt["report_sha256"],
        "golden_dataset_hash": gate_receipt["golden_dataset_hash"],
        "gate_llm_model": gate_receipt.get("llm_model", ""),
        "gate_model_digest": gate_receipt["model_digest"],
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    CHAMPION_FILE.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"PROMOTED: {candidate['model']} is the new champion (MLflow version {version.version}).")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=os.getenv("BATCH", os.getenv("GIT_SHA", "local")[:7]))
    ap.add_argument("--champion-file", type=Path, default=CHAMPION_FILE, help="the champion to beat")
    ap.add_argument("--gate-receipt", type=Path, default=GATE_RECEIPT_FILE, help="CI gate receipt JSON")
    ap.add_argument(
        "--expected-commit-sha",
        default=os.getenv("EXPECTED_COMMIT_SHA", ""),
        help="expected commit SHA (defaults to GITHUB_SHA/GIT_SHA/HEAD)",
    )
    ap.add_argument(
        "--expected-golden-hash",
        default=os.getenv("EXPECTED_GOLDEN_HASH", ""),
        help="optional expected golden_dataset_hash",
    )
    a = ap.parse_args()

    try:
        gate_receipt = verify_gate_receipt(
            a.gate_receipt,
            a.expected_commit_sha,
            a.expected_golden_hash,
        )
    except RuntimeError as exc:
        print(exc)
        return 1

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    candidate, champion = best_candidate(a.batch), current_champion(a.champion_file)
    print(f"best candidate: {candidate['model']}  f1 {candidate['f1']:.3f}  p95 {candidate['p95_latency_ms']:.1f} ms")

    if champion is None:
        print("No champion yet: the first model inside the latency budget is promoted.")
        promote(candidate, gate_receipt)
        return 0
    print(f"champion:       {champion['model']}  f1 {champion['f1']:.3f}  p95 {champion['p95_latency_ms']:.1f} ms")
    if candidate["f1"] >= champion["f1"] + MIN_GAIN:
        promote(candidate, gate_receipt)
        return 0
    print(f"BLOCKED: F1 {candidate['f1']:.3f} is not at least {MIN_GAIN} better than the champion's {champion['f1']:.3f}.")
    return 1


if __name__ == "__main__":
    sys.exit(main())