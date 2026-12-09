# -*- coding: utf-8 -*-
"""Export Observed Agreement (Po), expected agreement (Pe), Cohen's kappa, and full
Annotator A x Annotator B contingency tables for the 80-item blinded human review.
Read-only over frozen human-review CSVs; outputs new summary artifacts only.
"""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import sys
from typing import Any

_PROJ_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from eemv_graph.benchmark.human_review_v2.calculate_kappa import CORE_FIELDS, kappa, read_csv

ROOT = pathlib.Path(__file__).resolve().parent
ADMIN = ROOT / "admin"
COMPLETED = ADMIN / "completed"
RESULTS = COMPLETED / "results"


def build_contingency(pairs: list[tuple[str, str]], categories: list[str]) -> dict[str, Any]:
    counts = collections.Counter(pairs)
    n = len(pairs)
    matrix: dict[str, dict[str, int]] = {}
    row_totals: dict[str, int] = {}
    col_totals: dict[str, int] = {c: 0 for c in categories}
    for ca in categories:
        matrix[ca] = {}
        rsum = 0
        for cb in categories:
            val = int(counts[(ca, cb)])
            matrix[ca][cb] = val
            rsum += val
            col_totals[cb] += val
        row_totals[ca] = rsum

    n_agree = sum(matrix[c][c] for c in categories)
    po = n_agree / n if n else 0.0
    # Marginal dominance (max category proportion across combined ratings) to diagnose Prevalence Paradox
    combined_counts = {c: row_totals[c] + col_totals[c] for c in categories}
    top_cat = max(categories, key=lambda c: combined_counts[c]) if categories else None
    top_share = (combined_counts[top_cat] / (2 * n)) if (top_cat is not None and n) else 0.0

    # Binary one-vs-rest Po/Prevalence/Bias for dominant class (helpful for 2x2 paradox explanation)
    binary_2x2 = None
    if top_cat is not None and n:
        a_yy = sum(1 for x, y in pairs if x == top_cat and y == top_cat)
        b_yn = sum(1 for x, y in pairs if x == top_cat and y != top_cat)
        c_ny = sum(1 for x, y in pairs if x != top_cat and y == top_cat)
        d_nn = sum(1 for x, y in pairs if x != top_cat and y != top_cat)
        pabak = 2.0 * ((a_yy + d_nn) / n) - 1.0
        binary_2x2 = {
            "positive_class": top_cat,
            "a_both_pos": a_yy,
            "b_A_pos_B_other": b_yn,
            "c_A_other_B_pos": c_ny,
            "d_both_other": d_nn,
            "prevalence_index": round(abs(a_yy - d_nn) / n, 6),
            "bias_index": round(abs(b_yn - c_ny) / n, 6),
            "binary_po": round((a_yy + d_nn) / n, 6),
            "pabak": round(pabak, 6),
        }

    return {
        "n": n,
        "n_agree": n_agree,
        "observed_agreement_po": round(po, 6),
        "categories": categories,
        "matrix_A_rows_B_cols": matrix,
        "row_totals_A": row_totals,
        "col_totals_B": col_totals,
        "dominant_category": top_cat,
        "dominant_rating_share": round(top_share, 6),
        "dominant_vs_rest_2x2": binary_2x2,
    }


def main() -> None:
    _, rows_a = read_csv(COMPLETED / "response_annotator_A_normalized.csv")
    _, rows_b = read_csv(COMPLETED / "response_annotator_B.csv")
    existing_kappa = json.loads((RESULTS / "kappa_by_field.json").read_text(encoding="utf-8"))
    existing_by_field = {row["field"]: row for row in existing_kappa["fields"]}

    map_a = {r["blind_id"]: r for r in rows_a}
    map_b = {r["blind_id"]: r for r in rows_b}
    ids = sorted(set(map_a) & set(map_b))
    if len(ids) != 80:
        raise ValueError(f"Expected 80 matched blind_ids, got {len(ids)}")

    fields_out: list[dict[str, Any]] = []
    flat_csv_rows: list[dict[str, Any]] = []

    for idx, field in enumerate(CORE_FIELDS):
        pairs = [(map_a[bid][field].strip().upper(), map_b[bid][field].strip().upper()) for bid in ids]
        kres = kappa(pairs, existing_kappa["bootstrap"], existing_kappa["seed"] + idx)
        ref = existing_by_field[field]
        if kres["cohen_kappa"] != ref["cohen_kappa"] or kres["observed_agreement"] != ref["observed_agreement"]:
            raise ValueError(f"Mismatch vs kappa_by_field.json on {field}: {kres} vs {ref}")
        cats = kres["categories"]
        cont = build_contingency(pairs, cats)
        entry = {
            "field": field,
            "n": cont["n"],
            "n_agree": cont["n_agree"],
            "observed_agreement_po": kres["observed_agreement"],
            "expected_agreement_pe": kres["expected_agreement"],
            "cohen_kappa": kres["cohen_kappa"],
            "kappa_ci95": kres["ci95"],
            "categories": cats,
            "contingency_matrix_A_rows_B_cols": cont["matrix_A_rows_B_cols"],
            "row_totals_A": cont["row_totals_A"],
            "col_totals_B": cont["col_totals_B"],
            "dominant_category": cont["dominant_category"],
            "dominant_rating_share": cont["dominant_rating_share"],
            "dominant_vs_rest_2x2": cont["dominant_vs_rest_2x2"],
        }
        fields_out.append(entry)
        for ca in cats:
            for cb in cats:
                cnt = cont["matrix_A_rows_B_cols"][ca][cb]
                flat_csv_rows.append({
                    "field": field,
                    "annotator_A": ca,
                    "annotator_B": cb,
                    "count": cnt,
                    "proportion": round(cnt / cont["n"], 6),
                    "is_agreement": int(ca == cb),
                    "field_po": kres["observed_agreement"],
                    "field_pe": kres["expected_agreement"],
                    "field_kappa": kres["cohen_kappa"],
                    "field_kappa_ci95_low": kres["ci95"][0],
                    "field_kappa_ci95_high": kres["ci95"][1],
                })

    key_four = ("answerable_from_evidence", "evidence_sufficient", "benchmark_decision", "question_clear")
    by_f = {e["field"]: e for e in fields_out}
    out = {
        "status": "COMPLETE",
        "generated_date": "2026-11-24",
        "n_items": len(ids),
        "source_A": "eemv_graph/benchmark/human_review_v2/admin/completed/response_annotator_A_normalized.csv",
        "source_B": "eemv_graph/benchmark/human_review_v2/admin/completed/response_annotator_B.csv",
        "note": (
            "Measures inter-annotator agreement on the n=80 risk-enriched double-blind review sample, "
            "not model accuracy. Co-reporting Observed Agreement (Po) alongside Cohen's kappa and "
            "contingency matrices addresses the classic high-prevalence paradox (e.g., question_clear Po=0.925 "
            "with Pe=0.914 yields kappa=0.127 despite 74/80 unanimous YES/YES agreement)."
        ),
        "headline_four_dimensions": {
            f: {
                "n_agree": by_f[f]["n_agree"],
                "n": by_f[f]["n"],
                "observed_agreement_po": by_f[f]["observed_agreement_po"],
                "expected_agreement_pe": by_f[f]["expected_agreement_pe"],
                "cohen_kappa": by_f[f]["cohen_kappa"],
                "kappa_ci95": by_f[f]["kappa_ci95"],
                "dominant_category": by_f[f]["dominant_category"],
                "dominant_rating_share": by_f[f]["dominant_rating_share"],
            }
            for f in key_four
        },
        "fields": fields_out,
    }
    json_path = RESULTS / "agreement_contingency_tables.json"
    csv_path = RESULTS / "agreement_contingency_tables.csv"
    json_path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_csv_rows[0]))
        writer.writeheader()
        writer.writerows(flat_csv_rows)
    print(json.dumps(out["headline_four_dimensions"], ensure_ascii=False, indent=2))
    print("EXPORTED:", json_path, csv_path)


if __name__ == "__main__":
    main()
