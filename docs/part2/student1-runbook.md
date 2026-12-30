# Local hybrid agent runbook

Use Bash from the repository root with Docker, curl and the Python 3.11 development environment. The original Codespace interpreter was `/home/codespace/.local/share/ai381-group08/venv/bin/python`. See [architecture and ownership](student1-agent-rag.md) and [report verification](evidence/student1/README.md).

## Inspect before starting

```bash
set -eo pipefail
export N=ai381-p19-3afc74a TAG=ai381-agent:phase1.8-ceb9da3
P=/home/codespace/.local/share/ai381-group08/venv/bin/python
"$P" -V
git rev-parse HEAD
git status -sb
docker ps -a --filter "name=$N"
docker image inspect "$TAG" ollama/ollama:0.40.26-rocm --format '{{.Id}}'
docker volume inspect "$N-models" --format '{{.Name}}'
```

On another host set P to its equivalent interpreter. If all four containers are running, skip startup. If all four exist but are stopped, use the following command. For a partial restart, start only the stopped names in the same order.

```bash
docker start "$N-ollama" "$N-ml" "$N-gateway" "$N-agent"
```

## Recreate containers only when absent

The [agent Dockerfile](../../llm/Dockerfile.agent) uses Python 3.11 slim, UID/GID 10001, root-owned code and corpus, a liveness check and one Uvicorn worker. The recorded agent image ID begins `57ae3ad249d9`. Its tag predates the Dockerfile commit. Only the Dockerfile changed in that commit. For a future independent build use `docker build -f llm/Dockerfile.agent -t ai381-agent:local .` and set `TAG=ai381-agent:local`. Floating base tags and transitive dependencies may change the result.

The following local harness requires the Ollama image (recorded ID prefix `cb39ad80439c`), a populated model volume, the packaged ML artifacts and free loopback ports. It reuses the Python image for two disposable containers and copies the gateway and prediction files into them. These are local integration containers, separate from team deployment images. Stop if the model is missing. Confirm the selected artifact with Student 4 before provisioning.

```bash
docker network inspect "$N" >/dev/null 2>&1 || docker network create "$N"
docker volume inspect "$N-models" >/dev/null
docker run -d --name "$N-ollama" --network "$N" --network-alias ollama -p 127.0.0.1:11434:11434 -v "$N-models:/root/.ollama" -e OLLAMA_HOST=0.0.0.0:11434 -e OLLAMA_CONTEXT_LENGTH=4096 -e OLLAMA_KEEP_ALIVE=10m -e OLLAMA_NUM_PARALLEL=1 -e OLLAMA_MAX_LOADED_MODELS=1 ollama/ollama:0.40.26-rocm
curl -fsS --retry 10 --retry-connrefused http://127.0.0.1:11434/api/version
docker create --name "$N-ml" --network "$N" --network-alias prediction --cap-drop=ALL --security-opt no-new-privileges --no-healthcheck -p 127.0.0.1:8000:8000 "$TAG" python -m uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --no-access-log
tar -cf - src/__init__.py src/schema.py src/app/__init__.py src/app/main.py artifacts/model.joblib artifacts/metadata.json | docker cp - "$N-ml:/app"
docker create --name "$N-gateway" --network "$N" --network-alias gateway --cap-drop=ALL --security-opt no-new-privileges --no-healthcheck -p 127.0.0.1:8001:8000 -e LLM_UPSTREAM=http://ollama:11434 -e LLM_MODEL=qwen2.5:3b -e LLM_GATEWAY_TIMEOUT=60 "$TAG" python -m uvicorn llm.gateway:app --host 0.0.0.0 --port 8000 --no-access-log
docker cp llm/gateway.py "$N-gateway:/app/llm/gateway.py"
docker start "$N-ml" "$N-gateway"
docker run -d --name "$N-agent" --network "$N" --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777 --cap-drop=ALL --security-opt no-new-privileges -p 127.0.0.1:8002:8002 -e AGENT_MODE=hybrid -e CHURN_API_URL=http://prediction:8000 -e LLM_BASE_URL=http://gateway:8000/v1 -e LLM_MODEL=qwen2.5:3b "$TAG"
```

## Verify readiness and residency

The selected local model is Qwen2.5 3B Q4_K_M on CPU. The integrated path uses hybrid mode, non-streaming generation, temperature 0, context 4096 and one parallel Ollama request. The gateway forwards only temperature in options. No fixed seed or output cap was sent for evaluated requests. Direct benchmark settings do not describe the integrated run.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8001/health
curl -fsS http://127.0.0.1:8001/v1/models
curl -fsS http://127.0.0.1:8002/health
curl -fsS --retry 10 --retry-connrefused http://127.0.0.1:8002/ready
docker exec "$N-agent" printenv AGENT_MODE LLM_MODEL
docker exec "$N-gateway" printenv LLM_GATEWAY_TIMEOUT
```

Require HTTP 200, all five readiness checks true, hybrid mode, `qwen2.5:3b` and gateway timeout 60 seconds. Readiness checks model availability through the gateway. A model can still be unloaded after ten idle minutes. Run this bounded check immediately before a future evaluation. It records warm-up separately and uses a three-token cap only for the warm-up.

```bash
OUT=$(mktemp -d "${TMPDIR:-/tmp}/ai381-eval.XXXXXXXX")
echo "$OUT"
"$P" - "$OUT" <<'PY'
import json, sys, time
from pathlib import Path
import httpx
url = "http://127.0.0.1:11434/api/"
name = "qwen2.5:3b"
digest = "357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b"
def present(path):
    models = httpx.get(url + path, timeout=6).raise_for_status().json()["models"]
    return any(m["name"] == name and m["digest"] == digest
               and (path == "tags" or m["context_length"] == 4096) for m in models)
assert present("tags"), "Check local model and digest"
loaded = present("ps")
seconds = 0
if not loaded:
    start = time.monotonic()
    response = httpx.post(url + "chat", timeout=120, json={
        "model": name, "stream": False, "messages": [{"role": "user", "content": "OK"}],
        "options": {"temperature": 0, "num_predict": 3}})
    assert response.raise_for_status().json()["done"]
    seconds = time.monotonic() - start
assert present("ps"), "Check residency and context length"
(Path(sys.argv[1]) / "warmup.json").write_text(json.dumps(
    {"resident_before": loaded, "seconds": seconds, "digest": digest}))
PY
```

## Future live evaluation

Use a fresh output directory from the step above. Avoid concurrent traffic while measuring deltas. The evaluator records the current Git revision. The following uses the portable copy of the original runtime JSON and writes outside the checkout.

```bash
capture_metrics() {
  for port in 8000 8001 8002; do
    curl -fsS --max-time 8 "http://127.0.0.1:$port/metrics" > "$OUT/$port-$1.prom"
  done
}
test ! -e "$OUT/eval_report.json"
capture_metrics before
rc=0
"$P" -B -m llm.eval.run_eval --golden llm/eval/golden.jsonl \
  --chat-url http://127.0.0.1:8002/chat --predict-url http://127.0.0.1:8000/predict \
  --timeout 120 --approved-sources llm/docs/approved_sources.json \
  --llm-model qwen2.5:3b --runtime-config docs/part2/evidence/student1/runtime.json \
  --output "$OUT/eval_report.json" > "$OUT/eval.log" 2>&1 || rc=$?
echo "$rc" | tee "$OUT/exit.txt"
capture_metrics after
cat "$OUT/eval.log"
test "$rc" -eq 0
```

Preserve failures and exit codes. A passing evaluator does not enforce the regression gate. After Student 2 approves a historical report, use `python -m llm.eval.regression_gate --baseline "$APPROVED_REPORT" --candidate "$OUT/eval_report.json"` with the approved path and a subsequent report. Keep evidence outside temporary storage for handover after reviewing it for sensitive content.

## Troubleshooting and shutdown

- If readiness fails, inspect the failing check, Docker network aliases, corpus manifest, model tag and service URLs. Never substitute deterministic output for a failed dependency.
- A cold load can exceed the gateway's 60 seconds. The agent waits 65 seconds for the gateway (5 seconds to connect), so increasing only the evaluator's 120 seconds cannot fix it. Gate startup on a bounded warm-up and residency check. Coordinate timeout changes across services.
- On a missing tool call, compare status counters, validated fields and the authorization decision using isolated synthetic data. Preserve clarification vetoes. Avoid raw production logging.
- Compare counters after minus before on the same processes. Check for restarts first. Missing token reports mean unknown usage. The gateway and agent count the same generation.
- After handover, stop the local stack with `docker stop -t 10 "$N-agent" "$N-gateway" "$N-ml" "$N-ollama"`. For optional retirement remove only those stopped containers with `docker rm "$N-agent" "$N-gateway" "$N-ml" "$N-ollama"`, then remove the unused network with `docker network rm "$N"`. Retain the model volume and evidence.
