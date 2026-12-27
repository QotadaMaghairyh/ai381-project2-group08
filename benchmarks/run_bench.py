import argparse, json, time, urllib.request

def call_ollama(model: str, prompt: str, keep_alive=None, timeout: int = 300):
    payload = {"model": model, "prompt": prompt, "stream": False}
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    wall_s = time.perf_counter() - t0
    eval_count = body.get("eval_count", 0)
    eval_ns = body.get("eval_duration", 0)
    load_ns = body.get("load_duration", 0)
    prompt_ns = body.get("prompt_eval_duration", 0)
    total_ns = body.get("total_duration", 0)
    tps = (eval_count / (eval_ns / 1e9)) if eval_ns > 0 else 0.0
    return {
        "model": model,
        "wall_s": round(wall_s, 3),
        "load_ms": round(load_ns / 1e6, 2),
        "prompt_eval_ms": round(prompt_ns / 1e6, 2),
        "eval_ms": round(eval_ns / 1e6, 2),
        "total_ms": round(total_ns / 1e6, 2),
        "eval_count": eval_count,
        "tokens_per_sec": round(tps, 2),
        "response_preview": body.get("response", "")[:120].replace("\n", " "),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "llama3.2:3b"])
    ap.add_argument("--prompts", default="benchmarks/prompts.json")
    ap.add_argument("--out", default="benchmarks/results.json")
    ap.add_argument("--keep-alive", default=None)
    ap.add_argument("--cold-each", action="store_true")
    args = ap.parse_args()
    prompts = json.load(open(args.prompts, encoding="utf-8"))
    results = []
    for m in args.models:
        if not args.cold_each:
            warm = call_ollama(m, "Reply with OK.", keep_alive=args.keep_alive)
            print(f"[WARMUP] {m}: load={warm['load_ms']}ms tps={warm['tokens_per_sec']}")
        for item in prompts:
            ka = 0 if args.cold_each else args.keep_alive
            r = call_ollama(m, item["prompt"], keep_alive=ka)
            r["prompt_id"] = item["id"]
            r["category"] = item["category"]
            r["mode"] = "cold" if args.cold_each else "warm"
            results.append(r)
            print(f"{m} [{r['mode']}] {item['id']}: wall={r['wall_s']}s load={r['load_ms']}ms tps={r['tokens_per_sec']}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(results)} records to {args.out}")

if __name__ == "__main__":
    main()
