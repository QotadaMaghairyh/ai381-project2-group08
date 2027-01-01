# Model Selection & Promotion Gate Decisions (Student 1)

## Candidate Models
- **logreg (`LogisticRegression(max_iter=1000)`)**: Linear baseline with standardized numerical features and one-hot encoded categorical features. Achieved **F1 = 0.495**, **AUC = 0.798**, **p95 latency ~ 3.5 ms**, and **size = 4 KB**.
- **random_forest (`RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)`)**: Depth-constrained ensemble of 200 trees. Achieved **F1 = 0.454**, **AUC = 0.759**, **p95 latency ~ 13.5 ms**, and **size = 3160 KB**.
- **gradient_boosting (`GradientBoostingClassifier(random_state=42)`)**: Sequential boosted trees candidate. Achieved **F1 = 0.417**, **AUC = 0.748**, **p95 latency ~ 4.2 ms**, and **size = 142 KB**.

## Promotion Gate Thresholds
- **p95 Latency Budget (`LATENCY_BUDGET_MS = 25.0` ms)**: Ensures real-time single-row inference stays well within interactive service latency limits while accommodating tree-based models.
- **Minimum F1 Gain (`MIN_GAIN = 0.005`)**: Prevents noisy or marginal model swaps in production unless there is a meaningful F1 improvement over the current champion.

## Selected Champion (`churn-model` v1)
- Promoted **`logreg`** (`run_id: a10fb18d2f324d4d9f7e84ae33b16ca3`) as the initial champion on `data/churn_v1.csv` (`data_sha256: 76a6447e764b`), offering the strongest F1 and AUC alongside ultra-low latency (~3.5 ms) and compact artifact size (4 KB).

## Data Hash Logging (`data_sha256`)
- Logging `data_sha256` provides exact data lineage and reproducibility so any changes to training data contents—even under the same file name—are traceable to specific model runs.


---
## Part 2 — Local LLM Comparison (Student 4)

- **Selected Default:** `qwen2.5:3b` (Baseline comparison: `llama3.2:3b`).
- **Six Doctor Criteria:**
  1. **Quality:** Verified across English & Arabic Customer Churn prompts (`p1`-`p5`, `ar1`-`ar5`) in `benchmarks/results_v2.json`.
  2. **Arabic Ability:** `qwen2.5:3b` leads throughput on Arabic Churn tasks (`chat/warm` avg 63.95 tok/s vs `llama3.2:3b` 46.73 tok/s).
  3. **Latency vs. Throughput:** Distinguish generation throughput (`tokens/s`) from end-to-end latency (`wall_s`, which includes prompt evaluation and request overhead). `chat/warm` averages: `qwen2.5:3b` 63.95 tok/s / 3.425s; `llama3.2:3b` 46.73 tok/s / 4.212s.
  4. **Cost:** Zero per-token API fee locally; pair measured runtime metrics with estimated unit-cost planning in `COST.md`.
  5. **License (Official Sources to Verify in Final PR):** Qwen 2.5 3B (Qwen Research License): https://ollama.com/library/qwen2.5:3b | Llama 3.2 3B (Llama 3.2 Community License): https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct | Digest (qwen2.5:3b, Q4_K_M): 357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b
  6. **Data Residency:** 100% local execution on-device via Ollama (`http://localhost:11434`), keeping customer churn data off external APIs.
- **Additional Operational Criteria:** VRAM fit (RTX 3050 4 GB VRAM) and Cold vs. Warm (`keep_alive`) behavior.
