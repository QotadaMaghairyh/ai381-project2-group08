#!/usr/bin/env bash

set -euo pipefail

BASELINE="${1:?Baseline report is required}"
OUTPUT="${2:-eval_report.json}"
CHAT_URL="${CHAT_URL:-http://localhost:8002/chat}"
PREDICT_URL="${PREDICT_URL:-http://localhost:8000/predict}"
MIN_PASS_RATE="${MIN_PASS_RATE:-0.90}"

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
