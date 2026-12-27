# Model Selection - Part 2 (Student 4: LLM Serving & FinOps)

## Candidates Evaluated
- Local Ollama on NVIDIA GeForce RTX 3050 (4 GB VRAM, ~16 GB RAM)
- `qwen2.5:3b` (Selected Default)
- `llama3.2:3b` (Baseline Comparison)

## Benchmark Summary (Warm Requests, `benchmarks/results.json`)
- `qwen2.5:3b`: warmup load `6793.6ms` (`42.13 tok/s`), avg TPS `~60.66 tok/s`, wall times `2.249s` - `9.863s`.
- `llama3.2:3b`: warmup load `8585.09ms` (`62.10 tok/s`), avg TPS `~43.91 tok/s`, wall times `2.277s` - `6.844s`.

## Six-Criteria Evaluation
1. Throughput & Latency: `qwen2.5:3b` leads in steady-state generation TPS across `p1` - `p5`.
2. VRAM Fit: Both ~3B models fit within 4GB VRAM/RAM constraints without OOM.
3. Quality & Format: Both handle short QA, JSON, math, and code prompts; verify exact outputs in `benchmarks/results.json`.
4. Cold vs. Warm: Cold starts add tens of seconds of load overhead; keep-alive tuning is required.
5. Data Residency: 100%% local execution via Ollama keeps prompts and responses on-device.
6. Cost Efficiency: Zero per-token API fees; predictable local/self-hosted compute amortizable by request volume.
