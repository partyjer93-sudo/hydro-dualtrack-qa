# -*- coding: utf-8 -*-
"""Validate two blinded human annotation CSVs and compute field-wise Cohen's kappa."""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import re
from pathlib import Path
from typing import Any

CORE_FIELDS = [
    "question_clear", "answerable_from_evidence", "single_correct_answer",
    "units_caliber_consistent", "evidence_sufficient", "benchmark_decision", "issue_category",
]
ALLOWED = {
    "question_clear": {"YES", "NO", "UNCERTAIN"},
    "answerable_from_evidence": {"YES", "NO", "UNCERTAIN"},
    "single_correct_answer": {"YES", "NO", "UNCERTAIN"},
    "units_caliber_consistent": {"YES", "NO", "NA", "UNCERTAIN"},
    "evidence_sufficient": {"YES", "PARTIAL", "NO"},
    "benchmark_decision": {"PASS", "REVISE", "EXCLUDE"},
    "issue_category": {
        "NONE", "AMBIGUOUS_QUESTION", "WRONG_ANSWER", "UNIT_CALIBER",
        "AGGREGATION_OVERLAP", "MISSING_EVIDENCE", "UNANSWERABLE_MISLABELED",
        "SOURCE_CONFLICT", "OTHER",
    },
}
REQUIRED_FIELDS = CORE_FIELDS + ["proposed_answer", "evidence_passage_ids"]


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = [{str(k): str(v or "").strip() for k, v in row.items() if k is not None} for row in reader]
    return fields, rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def validate(rows: list[dict[str, str]], fields: list[str], expected_ids: set[str], label: str) -> dict[str, Any]:
    missing_columns = sorted(set(REQUIRED_FIELDS + ["blind_id", "question", "evidence_refs"]) - set(fields))
    ids = [r.get("blind_id", "") for r in rows]
    duplicate_ids = sorted(k for k, v in collections.Counter(ids).items() if v > 1)
    observed_ids = set(ids)
    missing_ids = sorted(expected_ids - observed_ids)
    extra_ids = sorted(observed_ids - expected_ids)
    missing_values: dict[str, list[str]] = {}
    invalid_values: dict[str, list[dict[str, str]]] = {}
    warnings: list[dict[str, str]] = []
    for field in REQUIRED_FIELDS:
        missing_values[field] = [r.get("blind_id", "") for r in rows if not r.get(field, "").strip()]
    for field, allowed in ALLOWED.items():
        bad = [
            {"blind_id": r.get("blind_id", ""), "value": r.get(field, "")}
            for r in rows if r.get(field, "").strip() and r.get(field, "").strip().upper() not in allowed
        ]
        if bad:
            invalid_values[field] = bad
        for row in rows:
            if field in row:
                row[field] = row[field].strip().upper()
    for row in rows:
        bid = row.get("blind_id", "")
        if row.get("answerable_from_evidence") == "YES" and not row.get("proposed_answer", "").strip():
            warnings.append({"blind_id": bid, "warning": "answerable_YES_without_proposed_answer"})
        answer = row.get("proposed_answer", "")
        without_years = re.sub(r"(?<!\d)(?:19|20)\d{2}(?!\d)", "", answer)
        without_dates = re.sub(r"\d{1,2}月(?:\d{1,2}日)?|\d{1,2}日|\d{1,2}时(?:\d{1,2}分)?", "", without_years)
        if row.get("answerable_from_evidence") == "YES" and re.search(r"\d", without_dates) and not row.get("proposed_unit", "").strip():
            warnings.append({"blind_id": bid, "warning": "numeric_answer_without_proposed_unit"})
        if row.get("benchmark_decision") == "PASS" and row.get("issue_category") not in {"", "NONE"}:
            warnings.append({"blind_id": bid, "warning": "PASS_with_non_NONE_issue_category"})
    blocking = bool(missing_columns or duplicate_ids or missing_ids or extra_ids or invalid_values or any(missing_values.values()))
    return {
        "label": label,
        "status": "FAIL" if blocking else "PASS",
        "n_rows": len(rows),
        "missing_columns": missing_columns,
        "duplicate_blind_ids": duplicate_ids,
        "missing_blind_ids": missing_ids,
        "extra_blind_ids": extra_ids,
        "missing_values": missing_values,
        "invalid_values": invalid_values,
        "warnings": warnings,
    }


def kappa(pairs: list[tuple[str, str]], n_boot: int, seed: int) -> dict[str, Any]:
    n = len(pairs)
    if not n:
        return {"n": 0, "observed_agreement": None, "expected_agreement": None, "cohen_kappa": None, "ci95": [None, None], "categories": []}
    a = collections.Counter(x for x, _ in pairs)
    b = collections.Counter(y for _, y in pairs)
    categories = sorted(set(a) | set(b))
    observed = sum(x == y for x, y in pairs) / n
    expected = sum((a[c] / n) * (b[c] / n) for c in categories)
    value = None if abs(1.0 - expected) < 1e-15 else (observed - expected) / (1.0 - expected)
    rng = random.Random(seed)
    boot: list[float] = []
    for _ in range(n_boot):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        sa = collections.Counter(x for x, _ in sample)
        sb = collections.Counter(y for _, y in sample)
        po = sum(x == y for x, y in sample) / n
        pe = sum((sa[c] / n) * (sb[c] / n) for c in categories)
        if abs(1.0 - pe) >= 1e-15:
            boot.append((po - pe) / (1.0 - pe))
    boot.sort()
    ci = [boot[int(0.025 * (len(boot) - 1))], boot[int(0.975 * (len(boot) - 1))]] if boot else [None, None]
    return {
        "n": n,
        "observed_agreement": round(observed, 6),
        "expected_agreement": round(expected, 6),
        "cohen_kappa": None if value is None else round(value, 6),
        "ci95": None if value is None else [round(ci[0], 6), round(ci[1], 6)],
        "bootstrap_valid_replicates": len(boot),
        "categories": categories,
        "annotator_a_counts": {c: a[c] for c in categories},
        "annotator_b_counts": {c: b[c] for c in categories},
    }


def self_test() -> None:
    perfect = kappa([("YES", "YES")] * 40 + [("NO", "NO")] * 40, 100, 1)
    chance = kappa([("YES", "YES")] * 20 + [("YES", "NO")] * 20 + [("NO", "YES")] * 20 + [("NO", "NO")] * 20, 100, 1)
    constant = kappa([("YES", "YES")] * 80, 100, 1)
    assert perfect["cohen_kappa"] == 1.0
    assert chance["cohen_kappa"] == 0.0
    assert constant["cohen_kappa"] is None
    print("SELF_TEST_PASS perfect=1 chance=0 constant=undefined")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=Path)
    parser.add_argument("--b", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    for name in ("a", "b", "manifest", "out"):
        if getattr(args, name) is None:
            parser.error(f"--{name} is required unless --self-test is used")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    by_id = {r["blind_id"]: r for r in manifest}
    if len(by_id) != len(manifest):
        raise ValueError("Duplicate blind_id in admin manifest")
    expected_ids = set(by_id)
    fields_a, rows_a = read_csv(args.a)
    fields_b, rows_b = read_csv(args.b)
    report_a = validate(rows_a, fields_a, expected_ids, "annotator_A")
    report_b = validate(rows_b, fields_b, expected_ids, "annotator_B")
    args.out.mkdir(parents=True, exist_ok=True)
    completion = {
        "status": "PASS" if report_a["status"] == report_b["status"] == "PASS" else "FAIL",
        "expected_n": len(expected_ids),
        "annotator_A": report_a,
        "annotator_B": report_b,
        "note": "PASS means structural completeness only; it is not a human-validity or agreement threshold.",
    }
    write_json(args.out / "completion_report.json", completion)
    if completion["status"] != "PASS":
        print(json.dumps(completion, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    map_a = {r["blind_id"]: r for r in rows_a}
    map_b = {r["blind_id"]: r for r in rows_b}
    ids = sorted(expected_ids)
    results = []
    for index, field in enumerate(CORE_FIELDS):
        pairs = [(map_a[bid][field], map_b[bid][field]) for bid in ids]
        result = {"field": field, **kappa(pairs, args.bootstrap, args.seed + index)}
        results.append(result)
    summary = {
        "status": "COMPLETE",
        "n_items": len(ids),
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "sample_design": "risk_enriched_not_prevalence_sample",
        "interpretation": "Cohen kappa measures inter-annotator agreement, not benchmark accuracy or model performance.",
        "fields": results,
    }
    write_json(args.out / "kappa_by_field.json", summary)
    write_csv(args.out / "kappa_by_field.csv", [
        "field", "n", "observed_agreement", "expected_agreement", "cohen_kappa", "ci95_low", "ci95_high", "bootstrap_valid_replicates"
    ], [
        {
            "field": r["field"], "n": r["n"], "observed_agreement": r["observed_agreement"],
            "expected_agreement": r["expected_agreement"], "cohen_kappa": r["cohen_kappa"],
            "ci95_low": r["ci95"][0] if r["ci95"] else None, "ci95_high": r["ci95"][1] if r["ci95"] else None,
            "bootstrap_valid_replicates": r["bootstrap_valid_replicates"],
        } for r in results
    ])
    disagreements = []
    for bid in ids:
        diff = [field for field in CORE_FIELDS if map_a[bid][field] != map_b[bid][field]]
        if not diff:
            continue
        row = {
            "blind_id": bid, "qid": by_id[bid]["qid"], "question_type": by_id[bid]["question_type"],
            "question": by_id[bid]["question"], "disagreement_fields": ";".join(diff),
        }
        for field in CORE_FIELDS + ["proposed_answer", "proposed_unit", "extremum_label", "evidence_passage_ids", "notes"]:
            row[f"A_{field}"] = map_a[bid].get(field, "")
            row[f"B_{field}"] = map_b[bid].get(field, "")
        disagreements.append(row)
    disagreement_fields = ["blind_id", "qid", "question_type", "question", "disagreement_fields"]
    for field in CORE_FIELDS + ["proposed_answer", "proposed_unit", "extremum_label", "evidence_passage_ids", "notes"]:
        disagreement_fields.extend([f"A_{field}", f"B_{field}"])
    write_csv(args.out / "disagreements.csv", disagreement_fields, disagreements)
    reference_rows = []
    for bid in ids:
        expected = "NO" if by_id[bid]["question_type"].startswith(("T5_", "T6_")) else "YES"
        reference_rows.append({
            "blind_id": bid, "qid": by_id[bid]["qid"], "question_type": by_id[bid]["question_type"],
            "benchmark_expected_answerable": expected,
            "A_answerable": map_a[bid]["answerable_from_evidence"],
            "B_answerable": map_b[bid]["answerable_from_evidence"],
            "A_matches_benchmark_label": int(map_a[bid]["answerable_from_evidence"] == expected),
            "B_matches_benchmark_label": int(map_b[bid]["answerable_from_evidence"] == expected),
        })
    write_csv(args.out / "reference_comparison.csv", list(reference_rows[0]), reference_rows)
    reference_summary = {
        "n": len(reference_rows),
        "A_exact_label_agreement": sum(r["A_matches_benchmark_label"] for r in reference_rows) / len(reference_rows),
        "B_exact_label_agreement": sum(r["B_matches_benchmark_label"] for r in reference_rows) / len(reference_rows),
        "caveat": "UNCERTAIN counts as disagreement. T5 evidence packets may contain retrieval context only; disagreement flags a review candidate, not a proven benchmark error.",
    }
    write_json(args.out / "reference_comparison.json", reference_summary)
    print(json.dumps({
        "status": "COMPLETE", "n_items": len(ids), "n_disagreement_items": len(disagreements),
        "kappa": {r["field"]: r["cohen_kappa"] for r in results}, "out": str(args.out),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
