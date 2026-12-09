# -*- coding: utf-8 -*-
"""Create a deterministic 40-item manual QC sample for Strict v2 scoring."""
from __future__ import annotations

import collections
import json
import pathlib

BENCH_DIR = pathlib.Path(__file__).resolve().parent.parent / "benchmark"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"


def main() -> None:
    items = {r["qid"]: r for r in map(json.loads, (BENCH_DIR / "test_400_v2.jsonl").read_text(encoding="utf-8").splitlines())}
    details = json.loads((RESULTS_DIR / "test_400_v2_details_deepseek-v4.1-flash.json").read_text(encoding="utf-8"))
    pool: dict[str, list[dict]] = collections.defaultdict(list)
    for method, rows in details.items():
        for row in rows:
            reason = row["strict_reason"]
            if row["strict_correct"]:
                bucket = "correct_numeric_label_match" if reason == "numeric_label_match" else "correct_" + reason
            elif reason == "missing_unit":
                bucket = "wrong_missing_unit"
            elif reason == "wrong_number_or_unit":
                bucket = "wrong_number_or_unit"
            elif reason.startswith("missing_extrema_label"):
                bucket = "wrong_extrema_label"
            elif reason == "fabricated_quantity":
                bucket = "wrong_fabricated_quantity"
            elif reason == "fabricated_final_number":
                bucket = "wrong_fabricated_final_number"
            elif reason == "failed_to_abstain":
                bucket = "wrong_failed_to_abstain"
            elif reason == "descriptive_mismatch":
                bucket = "wrong_descriptive_mismatch"
            else:
                continue
            pool[bucket].append({"method": method, **row, "benchmark": items[row["qid"]]})
    quotas = {
        "correct_numeric_match": 5, "correct_numeric_label_match": 5,
        "correct_valid_abstention": 5, "correct_descriptive_keywords": 5,
        "wrong_number_or_unit": 5, "wrong_extrema_label": 4,
        "wrong_fabricated_quantity": 2, "wrong_fabricated_final_number": 1,
        "wrong_failed_to_abstain": 1, "wrong_descriptive_mismatch": 7,
    }
    selected = []
    for bucket, quota in quotas.items():
        candidates = sorted(pool.get(bucket, []), key=lambda r: (r["method"], r["qid"]))
        if len(candidates) < quota:
            raise ValueError(f"Insufficient QC samples for {bucket}: {len(candidates)} < {quota}")
        selected.extend({**r, "sample_bucket": bucket, "manual_agrees": None, "manual_note": ""} for r in candidates[:quota])
    if len(selected) != 40:
        raise AssertionError(len(selected))
    out = {
        "metric": "Strict v2", "backbone": "deepseek-v4.1-flash", "n": 40,
        "n_expected_correct": 20, "n_expected_wrong": 20,
        "manual_review_status": "pending", "manual_agreement": None,
        "samples": selected,
    }
    (RESULTS_DIR / "strict_scorer_manual_qc_40.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("selected", len(selected), collections.Counter(r["sample_bucket"] for r in selected))


if __name__ == "__main__":
    main()
