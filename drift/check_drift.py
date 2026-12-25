from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable


def population_stability_index(
    expected: Iterable[float],
    actual: Iterable[float],
    bins: int = 5,
    eps: float = 1e-6,
) -> float:
    exp_list = [float(x) for x in expected]
    act_list = [float(x) for x in actual]
    if not exp_list or not act_list:
        raise ValueError("expected and actual must be non-empty")

    low = min(min(exp_list), min(act_list))
    high = max(max(exp_list), max(act_list))
    if math.isclose(low, high):
        return 0.0

    width = (high - low) / bins
    psi = 0.0
    for i in range(bins):
        left = low + i * width
        right = high if i == bins - 1 else low + (i + 1) * width
        in_exp = sum(1 for v in exp_list if (left <= v <= right if i == bins - 1 else left <= v < right))
        in_act = sum(1 for v in act_list if (left <= v <= right if i == bins - 1 else left <= v < right))
        p_exp = max(in_exp / len(exp_list), eps)
        p_act = max(in_act / len(act_list), eps)
        psi += (p_act - p_exp) * math.log(p_act / p_exp)
    return round(psi, 6)


def evaluate_drift(expected: Iterable[float], actual: Iterable[float], threshold: float = 0.2) -> dict[str, object]:
    psi = population_stability_index(expected, actual)
    return {"psi": psi, "threshold": threshold, "drifted": psi >= threshold}


def _cli() -> None:
    import argparse
    import csv
    import json

    p = argparse.ArgumentParser(description="Compute PSI drift between two CSV columns.")
    p.add_argument("--expected", required=True)
    p.add_argument("--actual", required=True)
    p.add_argument("--column", required=True)
    p.add_argument("--threshold", type=float, default=0.2)
    p.add_argument("--textfile-out", default="")
    args = p.parse_args()

    def _load(path: str) -> list[float]:
        with open(path, newline="", encoding="utf-8") as f:
            return [float(r[args.column]) for r in csv.DictReader(f) if r.get(args.column) not in (None, "")]

    res = evaluate_drift(_load(args.expected), _load(args.actual), threshold=args.threshold)
    out = {"column": args.column, **res}
    if args.textfile_out:
        prom = (
            "# HELP churn_feature_psi Population Stability Index for numeric drift features\n"
            "# TYPE churn_feature_psi gauge\n"
            f'churn_feature_psi{{feature="{args.column}"}} {res["psi"]}\n'
        )
        out_path = Path(args.textfile_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(prom, encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    _cli()
