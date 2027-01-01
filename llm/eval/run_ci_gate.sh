#!/usr/bin/env bash

set -euo pipefail

BASELINE="${1:?Baseline report is required}"
OUTPUT="${2:-eval_report.json}"
CHAT_URL="${CHAT_URL:-http://localhost:8002/chat}"
PREDICT_URL="${PREDICT_URL:-http://localhost:8000/predict}"
MIN_PASS_RATE="${MIN_PASS_RATE:-0.90}"
GATE_RECEIPT="${GATE_RECEIPT:-artifacts/ci_gate_receipt.json}"

for protected in "$BASELINE" "$OUTPUT" "${APPROVED_SOURCES:-}" "${RUNTIME_CONFIG:-}"; do
    if [[ -n "$protected" ]] && [[ "$(realpath -m -- "$GATE_RECEIPT")" == "$(realpath -m -- "$protected")" ]]; then
        echo "ERROR: Receipt must be separate from evaluation files."
        exit 1
    fi
done

rm -f -- "$GATE_RECEIPT"

cleanup_failed_receipt() {
    local status=$?
    if [[ "$status" -ne 0 ]]; then
        rm -f -- "$GATE_RECEIPT"
    fi
}

trap cleanup_failed_receipt EXIT


if [[ ! -s "$BASELINE" ]]; then
    echo "ERROR: Real baseline report is missing."
    exit 1
fi

if [[ "$(realpath -m "$BASELINE")" == "$(realpath -m "$OUTPUT")" ]]; then
    echo "ERROR: Baseline and candidate must be separate files."
    exit 1
fi

APPROVED_SOURCES="${APPROVED_SOURCES:-}"

if [[ ! -s "$APPROVED_SOURCES" ]]; then
    echo "ERROR: Approved source list is missing."
    exit 1
fi

if [[ "$(realpath -m "$APPROVED_SOURCES")" == "$(realpath -m "$OUTPUT")" ]]; then
    echo "ERROR: Output must not overwrite approved sources."
    exit 1
fi

LLM_MODEL="${LLM_MODEL:-}"
RUNTIME_CONFIG="${RUNTIME_CONFIG:-}"

if [[ -z "${LLM_MODEL//[[:space:]]/}" ]]; then
    echo "ERROR: LLM model is missing."
    exit 1
fi

if [[ ! -s "$RUNTIME_CONFIG" ]]; then
    echo "ERROR: Runtime configuration is missing."
    exit 1
fi

if [[ "$(realpath -m "$RUNTIME_CONFIG")" == "$(realpath -m "$OUTPUT")" ]]; then
    echo "ERROR: Output must not overwrite runtime configuration."
    exit 1
fi

if ! python -c '
import sys
from llm.eval.regression_gate import MIN_APPROVED_PASS_RATE

try:
    valid = MIN_APPROVED_PASS_RATE <= float(sys.argv[1]) <= 1
except ValueError:
    valid = False

sys.exit(0 if valid else 1)
' "$MIN_PASS_RATE"; then
    echo "ERROR: Minimum pass rate must be between 0.90 and 1.00."
    exit 1
fi

rm -f -- "$OUTPUT"

eval_status=0

python -m llm.eval.run_eval \
    --chat-url "$CHAT_URL" \
    --predict-url "$PREDICT_URL" \
    --output "$OUTPUT" \
    --approved-sources "$APPROVED_SOURCES" \
    --llm-model "$LLM_MODEL" \
    --runtime-config "$RUNTIME_CONFIG" \
    --timeout 120 || eval_status=$?

echo "Evaluation exit status: $eval_status"

if [[ "$eval_status" -gt 1 || ! -s "$OUTPUT" ]]; then
    echo "ERROR: Evaluation did not produce a valid report."
    exit 1
fi

python -m llm.eval.regression_gate \
    --baseline "$BASELINE" \
    --candidate "$OUTPUT" \
    --min-pass-rate "$MIN_PASS_RATE"

mkdir -p "$(dirname "$GATE_RECEIPT")"

REPORT_PATH="$OUTPUT" \
GATE_RECEIPT="$GATE_RECEIPT" \
EXPECTED_SHA="${GITHUB_SHA:-${GIT_SHA:-}}" \
MODEL_DIGEST_ENV="${MODEL_DIGEST:-}" \
python - <<'PY'
import hashlib
import json
import os
import subprocess
from pathlib import Path

report_path = Path(os.environ["REPORT_PATH"])
receipt_path = Path(os.environ["GATE_RECEIPT"])

if not report_path.is_file() or report_path.stat().st_size == 0:
    raise SystemExit("ERROR: Evaluation report missing when writing gate receipt.")

report = json.loads(report_path.read_text(encoding="utf-8"))
meta = report.get("metadata")
if not isinstance(meta, dict):
    raise SystemExit("ERROR: Evaluation report metadata is missing or invalid.")

commit_sha = (meta.get("git_commit_sha") or "").strip().lower()
if not commit_sha:
    raise SystemExit("ERROR: git_commit_sha missing from evaluation report metadata.")

expected_sha = (os.environ.get("EXPECTED_SHA") or "").strip().lower()
if not expected_sha:
    try:
        expected_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip().lower()
    except Exception as exc:
        raise SystemExit(f"ERROR: Unable to resolve expected commit SHA: {exc}") from exc

if len(commit_sha) != 40 or not all(c in "0123456789abcdef" for c in commit_sha):
    raise SystemExit("ERROR: git_commit_sha must be a full 40-character SHA.")
if len(expected_sha) != 40 or not all(c in "0123456789abcdef" for c in expected_sha):
    raise SystemExit("ERROR: expected commit SHA must be a full 40-character SHA.")
if commit_sha != expected_sha:
    raise SystemExit(
        f"ERROR: Gate commit SHA mismatch (report={commit_sha}, expected={expected_sha})."
    )

golden_hash = (meta.get("golden_dataset_hash") or "").strip().lower()
approved_hash = (meta.get("approved_sources_hash") or "").strip().lower()
llm_model = (meta.get("llm_model") or "").strip()

if not golden_hash or not llm_model:
    raise SystemExit("ERROR: Required reproducibility metadata missing from report.")

model_digest = (
    meta.get("model_digest")
    or report.get("model_digest")
    or os.environ.get("MODEL_DIGEST_ENV")
    or ""
).strip()

if not model_digest:
    raise SystemExit("ERROR: model_digest missing from evaluation report and runtime.")

receipt = {
    "passed": True,
    "exit_code": 0,
    "report_path": str(report_path),
    "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
    "git_commit_sha": commit_sha,
    "expected_commit_sha": expected_sha,
    "golden_dataset_hash": golden_hash,
    "approved_sources_hash": approved_hash,
    "llm_model": llm_model,
    "model_digest": model_digest,
}

receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
PY