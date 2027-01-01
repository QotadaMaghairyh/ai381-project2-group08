# Phase 1.13 | Genuine regression gate evidence

**Technical result — PASSED, exit 0.** The unchanged [Student 2 runner](../../../../../llm/eval/run_ci_gate.sh) compared the [resident-model candidate](../candidate.json) with a [fresh evaluation](independent-evaluation.json) in Qatada's Codespace on 2026-12-30. Both passed 30/30. The minimum was 90%, but the rule against losing any previously passing case required all 30 to pass again. No regressions, evaluation errors or detected PII leaks were recorded.

The fresh run evaluated `74374354a5cdcad4e1a44fcf88c17ac141dfb543`. The candidate evaluated `3afc74ac4a637c4f34291e3bf1f77551218e3543`. Only documentation and evidence changed between them. The dataset, approved source manifest, model and runtime metadata matched. This publication follows both runs.

## Runtime and scope

The live hybrid agent used Ollama 0.40.26 with `qwen2.5:3b` Q4_K_M, digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`. Both runs used temperature 0, context 4096, a 60-second gateway timeout and a 120-second evaluator timeout.

Cold loading took about 108 seconds of a 109.316-second direct warm-up. The model was resident before measurement. Cold loading alone exceeded the gateway timeout, so this result only covers a warm service. The runner took 62.291 seconds. Mean case latency was 2,030.26 ms and nearest-rank p95 was 8,031.46 ms.

The 12 LLM calls reported 1,850 prompt and 338 completion tokens. Agent and gateway counts describe the same 2,188 tokens. Twelve successful prediction requests cover six tool calls and six evaluator reference checks.

Student 2's formal baseline approval and CI/CD enforcement remain pending. Live MLflow export remains unverified.

## Review without rerunning inference

The five original files below were copied unchanged from Phase 1.13 run `run-EsLGPDM7`. The saved command includes the historical output directory. Do not replay it in place because the runner removes its output before writing.

- [Independent report](independent-evaluation.json) and [per-case comparison](comparison.json) with previous and fresh rows
- [Gate output](gate.log), [exit code](exit.txt) and [recorded command](command.txt)

[Measurements](measurements.json) combines selected runtime fields, timings and before/after counter differences. Raw interactions, private credentials and service logs are excluded.

From this directory verify the package and its separate input candidate.

```bash
sha256sum -c SHA256SUMS
echo '80a23946e9055c274577a044d31b2579fb665d17cb8cfc7f790ac551170e59e0  ../candidate.json' | sha256sum -c -
```
