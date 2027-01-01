# Student 1 live evaluation evidence

The evaluated revision was `3afc74ac4a637c4f34291e3bf1f77551218e3543`. Both runs used the unchanged Student 2 evaluator, the same six-source manifest and 30 golden cases, hybrid routing, a real gateway and the Part 1 service. The documentation commit comes later. Student 2 must review the candidate before adoption.

| File | Origin and interpretation |
| --- | --- |
| [original.json](original.json) | Phase 1.10, 28/30, exit 1. Cold model start. |
| [candidate.json](candidate.json) | Phase 1.10.2, 30/30, exit 0. Model already resident. No extra warm-up request. |
| [runtime.json](runtime.json) | Identical evaluator metadata settings for both runs. Timeout is the evaluator's HTTP timeout in seconds. |
| [comparison.json](comparison.json) | Old and new result rows joined by ID. GS001 and GS011 improved. No case newly failed. |
| [analysis.json](analysis.json) | Final latency statistics in ms, language counts as passed and total, and counter deltas from immediately before and after the final run. p95 uses nearest rank. |
| [SHA256SUMS](SHA256SUMS) | Checksums for the five JSON files. |

Reports are byte copies of `eval_report.json` from the external evidence tree under `phase1.10-3afc74a/` and `phase1.10.2-3afc74a/`. The other JSON files come from the latter directory. Phase 1.10.1 was isolated diagnosis between runs. Its requests are excluded from final deltas. Only case outcomes, metadata, timing and aggregate counters are included. No raw interactions or service logs are needed.

Verify from the repository root with the project Python environment active.

```bash
(cd docs/part2/evidence/student1 && sha256sum -c SHA256SUMS)
python - <<'PY'
import json
from pathlib import Path
from llm.eval.metadata import compare_metadata, file_hash
from llm.eval.regression_gate import validate_report
from llm.eval.run_eval import load_cases

base = Path("docs/part2/evidence/student1")
def read(name):
    return json.loads((base / (name + ".json")).read_text())

golden = "llm/eval/golden.jsonl"
reports = [read("original"), read("candidate")]
rows = [validate_report(r, load_cases(golden)) for r in reports]
a, b = [r["metadata"] for r in reports]
assert not compare_metadata(a, b)
assert a["golden_dataset_hash"] == file_hash(golden)
assert a["approved_sources_hash"] == file_hash("llm/docs/approved_sources.json")
assert a["runtime_configuration"] == read("runtime")
assert a["git_commit_sha"] == b["git_commit_sha"] == "3afc74ac4a637c4f34291e3bf1f77551218e3543"
assert read("comparison") == {i: {"old": rows[0][i], "new": rows[1][i]} for i in rows[0]}
assert [sum(x["passed"] for x in group.values()) for group in rows] == [28, 30]
PY
```

See the [runbook](../../student1-runbook.md) for reproduction. A fresh run records its own timestamp and current Git SHA. Comparing these two reports does not establish historical regression-gate success.
