# FinOps & Cost Analysis - Part 2 (Student 4)

## Pricing Basis
- Local baseline: NVIDIA GeForce RTX 3050 (4 GB VRAM) + ~16 GB RAM via Ollama (`$0.00` per-token API fee).
- Reference cloud GPU comparison (illustrative planning basis, verify current vendor rates before billing): small GPU instance amortized per active hour vs. bursty traffic.

## Before Optimization (Cold Start / Unpinned `keep_alive`)
- First-request load overhead observed in manual tests: tens of seconds (`~32.9s` - `46.8s` load time on cold starts).
- Risk: High p99 latency under intermittent traffic.

## After Optimization (Warm Pool + `keep_alive` Tuning)
- Warmup load drops to milliseconds (`~3.6ms` - `12.7ms`), keeping `qwen2.5:3b` around `~60.66 tok/s` average generation.
- Recommendation: Keep `qwen2.5:3b` warm for active windows (`keep_alive` e.g. `10m`-`30m`), and evict (`keep_alive=0`) during idle periods to free VRAM.
