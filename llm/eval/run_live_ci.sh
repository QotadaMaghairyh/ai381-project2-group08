#!/usr/bin/env bash
set -euo pipefail

: "${GITHUB_SHA:?Missing GitHub SHA}"
: "${GATEWAY_IMAGE:?Missing gateway image}"
: "${AGENT_IMAGE:?Missing agent image}"
: "${RUNNER_TEMP:?Missing runner temporary directory}"
: "${GITHUB_OUTPUT:?Missing GitHub output}"

EXPECTED_DIGEST="357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b"

export LLM_MODEL="qwen2.5:3b"
export APPROVED_SOURCES="llm/docs/approved_sources.json"
export RUNTIME_CONFIG="docs/part2/evidence/student1/runtime.json"
export MIN_PASS_RATE="0.90"

BASELINE="docs/part2/evidence/student1/candidate.json"

[[ "$GITHUB_SHA" =~ ^[0-9a-f]{40}$ ]]
[[ "$(git rev-parse HEAD)" == "$GITHUB_SHA" ]]
if [[ "${GITHUB_EVENT_NAME:-}" == "pull_request" ]]; then
    [[ "$GATEWAY_IMAGE" =~ ^sha256:[0-9a-f]{64}$ ]]
    docker image inspect "$GATEWAY_IMAGE" >/dev/null
    [[ "$AGENT_IMAGE" =~ ^sha256:[0-9a-f]{64}$ ]]
    docker image inspect "$AGENT_IMAGE" >/dev/null
else
    [[ "$GATEWAY_IMAGE" =~ @sha256:[0-9a-f]{64}$ ]]
    [[ "$AGENT_IMAGE" =~ @sha256:[0-9a-f]{64}$ ]]
    OWNER="${GITHUB_REPOSITORY_OWNER,,}"
    test "${AGENT_IMAGE%@*}" = "ghcr.io/$OWNER/ai381-agent"
    test "${GATEWAY_IMAGE%@*}" = "ghcr.io/$OWNER/ai381-llm-gateway"
fi

OUT=$(mktemp -d "$RUNNER_TEMP/live-gate.XXXXXXXX")

export GATE_RECEIPT="$OUT/ci_gate_receipt.json"
export EVAL_REPORT="$OUT/eval_report.json"

echo "evidence_dir=$OUT" >> "$GITHUB_OUTPUT"

cleanup() {
    if [[ -n "${AGENT_CONTAINER:-}" ]]; then
        docker logs "$AGENT_CONTAINER" \
            > "$RUNNER_TEMP/agent-api.log" 2>&1 || true

        docker rm -f "$AGENT_CONTAINER" \
            >/dev/null 2>&1 || true
    fi

    if [[ -n "${ML_PID:-}" ]]; then
        kill "$ML_PID" 2>/dev/null || true
    fi

    docker rm -f ai381-ci-gateway ai381-ci-ollama \
        >/dev/null 2>&1 || true

    docker network rm ai381-ci-network \
        >/dev/null 2>&1 || true
}

trap cleanup EXIT

wait_for_service() {
    local url="$1"

    for attempt in $(seq 1 90); do
        if curl -fsS --max-time 5 "$url" \
            >/dev/null 2>&1; then
            return 0
        fi
        sleep 2
    done

    echo "ERROR: Service unavailable: $url"
    return 1
}

echo "Starting isolated evaluation services"

docker network create ai381-ci-network

docker run -d \
    --name ai381-ci-ollama \
    --network ai381-ci-network \
    --network-alias ollama \
    -p 127.0.0.1:11434:11434 \
    -e OLLAMA_CONTEXT_LENGTH=4096 \
    -e OLLAMA_KEEP_ALIVE=10m \
    -e OLLAMA_NUM_PARALLEL=1 \
    -e OLLAMA_MAX_LOADED_MODELS=1 \
    ollama/ollama:0.40.26

wait_for_service http://127.0.0.1:11434/api/version

docker exec ai381-ci-ollama ollama pull "$LLM_MODEL"

MODEL_DIGEST=$(curl -fsS \
    http://127.0.0.1:11434/api/tags |
    jq -er --arg model "$LLM_MODEL" \
    '.models[] | select(.name == $model) | .digest')

if [[ "$MODEL_DIGEST" != "$EXPECTED_DIGEST" ]]; then
    echo "ERROR: Unapproved Ollama model digest"
    exit 1
fi

export MODEL_DIGEST
export DEPLOY_MODEL_DIGEST="$EXPECTED_DIGEST"

echo "Model digest verified"

if [[ "${GITHUB_EVENT_NAME:-}" != "pull_request" ]]; then
    docker pull "$GATEWAY_IMAGE"
    docker pull "$AGENT_IMAGE"
fi

docker run -d \
    --name ai381-ci-gateway \
    --network ai381-ci-network \
    -p 127.0.0.1:8001:8000 \
    -e LLM_UPSTREAM=http://ollama:11434 \
    -e LLM_MODEL="$LLM_MODEL" \
    -e LLM_GATEWAY_TIMEOUT=60 \
    "$GATEWAY_IMAGE"

python -m uvicorn src.app.main:app \
    --host 127.0.0.1 --port 8000 \
    --no-access-log \
    > "$RUNNER_TEMP/ml-api.log" 2>&1 &

ML_PID=$!

echo "Starting evaluated agent container"

AGENT_CONTAINER=$(docker run -d \
    --name ai381-ci-agent \
    --network host \
    --cap-drop ALL \
    --security-opt no-new-privileges \
    -e AGENT_MODE=hybrid \
    -e LLM_MODEL="$LLM_MODEL" \
    -e CHURN_API_URL=http://127.0.0.1:8000 \
    -e LLM_BASE_URL=http://127.0.0.1:8001/v1 \
    -e AGENT_PREDICTION_DIAGNOSTICS="${AGENT_PREDICTION_DIAGNOSTICS:-0}" \
    "$AGENT_IMAGE" \
    python -m uvicorn llm.api:app \
    --host 127.0.0.1 --port 8002 \
    --workers 1 --log-level info --no-access-log)

EXPECTED_AGENT_ID=$(docker image inspect \
    --format '{{.Id}}' "$AGENT_IMAGE")

RUNNING_AGENT_ID=$(docker inspect \
    --format '{{.Image}}' "$AGENT_CONTAINER")

test "$EXPECTED_AGENT_ID" = "$RUNNING_AGENT_ID"

echo "Agent container image identity verified"

wait_for_service http://127.0.0.1:8000/health
wait_for_service http://127.0.0.1:8001/health
wait_for_service http://127.0.0.1:8002/ready

echo "Warming up approved model"

curl -fsS --max-time 300 \
    http://127.0.0.1:11434/api/chat \
    -H "Content-Type: application/json" \
    -d '{
        "model":"qwen2.5:3b",
        "stream":false,
        "messages":[{"role":"user","content":"OK"}],
        "options":{"temperature":0.0,"num_predict":3}
    }' | jq -e '.done == true' >/dev/null

curl -fsS http://127.0.0.1:11434/api/ps |
    jq -e --arg digest "$EXPECTED_DIGEST" \
    'any(.models[]; .digest == $digest and .context_length == 4096)' \
    >/dev/null

echo "Model residency verified"

export CHAT_URL=http://127.0.0.1:8002/chat
export PREDICT_URL=http://127.0.0.1:8000/predict

bash llm/eval/run_ci_gate.sh \
    "$BASELINE" "$EVAL_REPORT"

test -s "$GATE_RECEIPT"
test -s "$EVAL_REPORT"

python -m llm.eval.verify_promotion

echo "verified_image=$GATEWAY_IMAGE" >> "$GITHUB_OUTPUT"
echo "verified_agent_image=$AGENT_IMAGE" >> "$GITHUB_OUTPUT"
echo "verified_sha=$GITHUB_SHA" >> "$GITHUB_OUTPUT"
echo "verified_model_digest=$MODEL_DIGEST" >> "$GITHUB_OUTPUT"

echo "LIVE EVALUATION AND REGRESSION GATE PASSED"
