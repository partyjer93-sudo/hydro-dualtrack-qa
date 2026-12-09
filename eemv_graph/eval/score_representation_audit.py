# -*- coding: utf-8 -*-
"""Score human-verified OpenIE vs. EEMV representation quality audit workbook (supp_v4_representation_audit.xlsx).

Usage:
  python eemv_graph/eval/score_representation_audit.py
  python eemv_graph/eval/score_representation_audit.py --xlsx path/to/verified.xlsx
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np
import openpyxl
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_XLSX = ROOT / "eemv_graph" / "eval" / "results" / "supp_v4" / "representation_audit" / "supp_v4_representation_audit.xlsx"
OUT_JSON = ROOT / "eemv_graph" / "eval" / "results" / "supp_v4" / "representation_audit" / "human_verified_representation_scores.json"

DIMS = ("entity", "time", "caliber", "val_unit", "complete")


def _paired_binary_stats(a: list[int], b: list[int], n_boot: int = 5000, seed: int = 20261124) -> dict[str, Any]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    n = len(arr_a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (arr_a[idx] - arr_b[idx]).mean(axis=1)
    n10 = int(((arr_a == 1) & (arr_b == 0)).sum())
    n01 = int(((arr_a == 0) & (arr_b == 1)).sum())
    disc = n10 + n01
    p_val = float(binomtest(n10, n=disc, p=0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    g_val = round((n10 / disc) - 0.5, 4) if disc > 0 else 0.0
    return {
        "n": n,
        "eemv_acc": round(float(arr_a.mean()), 4),
        "openie_acc": round(float(arr_b.mean()), 4),
        "delta_eemv_minus_openie": round(float((arr_a - arr_b).mean()), 4),
        "delta_ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "n10_eemv_only": n10,
        "n01_openie_only": n01,
        "mcnemar_p": round(p_val, 6),
        "cohens_g": g_val,
    }


def _to_int01(val: Any) -> int | None:
    if val is None or str(val).strip() == "":
        return None
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes", "y"}:
        return 1
    if s in {"0", "0.0", "false", "no", "n"}:
        return 0
    raise ValueError(f"Expected 0/1 in human audit column, got: {val!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", type=pathlib.Path, default=DEFAULT_XLSX)
    args = parser.parse_args()

    wb = openpyxl.load_workbook(args.xlsx, data_only=True)
    ws = wb["02_Human_Audit_Sheet"]
    rows = list(ws.iter_rows(values_only=True))
    headers = [str(h) for h in rows[0]]
    h2i = {h: i for i, h in enumerate(headers)}

    valid_rows = []
    skipped_invalid = 0
    unfilled = 0
    logic_errors = {"eemv": [], "openie": []}
    for r in rows[1:]:
        valid_flag = _to_int01(r[h2i["human_is_valid_quant_fact"]])
        if valid_flag is None:
            unfilled += 1
            continue
        if valid_flag == 0:
            skipped_invalid += 1
            continue
        rec = {
            "fact_idx": r[h2i["fact_idx"]],
            "passage_id": r[h2i["passage_id"]],
            "doc_id": r[h2i["doc_id"]],
            "notes": str(r[h2i["human_notes"]] or "").strip(),
        }
        for d in DIMS:
            ev = _to_int01(r[h2i[f"human_eemv_{d}"]])
            ov = _to_int01(r[h2i[f"human_oie_{d}"]])
            if ev is None or ov is None:
                raise ValueError(f"Missing human score on {rec['fact_idx']} dim={d}")
            rec[f"eemv_{d}"] = ev
            rec[f"oie_{d}"] = ov
        if rec["eemv_complete"] != int(rec["eemv_entity"] and rec["eemv_time"] and rec["eemv_caliber"] and rec["eemv_val_unit"]):
            logic_errors["eemv"].append(rec["fact_idx"])
        if rec["oie_complete"] != int(rec["oie_entity"] and rec["oie_time"] and rec["oie_caliber"] and rec["oie_val_unit"]):
            logic_errors["openie"].append(rec["fact_idx"])
        valid_rows.append(rec)

    if not valid_rows:
        print(f"No human-verified rows found yet (unfilled={unfilled}, skipped_invalid={skipped_invalid}).")
        print(f"Please fill human_* columns (0/1) in {args.xlsx} -> sheet 02_Human_Audit_Sheet and rerun.")
        return

    # Conditional accuracy given val_unit == 1
    def _cond_given_val(prefix: str) -> dict[str, Any]:
        sub = [r for r in valid_rows if r[f"{prefix}_val_unit"] == 1]
        n_sub = len(sub)
        if n_sub == 0:
            return {"n_recalled": 0}
        return {
            "n_recalled": n_sub,
            "entity_given_recall": round(sum(r[f"{prefix}_entity"] for r in sub) / n_sub, 4),
            "time_given_recall": round(sum(r[f"{prefix}_time"] for r in sub) / n_sub, 4),
            "caliber_given_recall": round(sum(r[f"{prefix}_caliber"] for r in sub) / n_sub, 4),
            "complete_given_recall": round(sum(r[f"{prefix}_complete"] for r in sub) / n_sub, 4),
        }

    # Per-report complete fact match breakdown
    by_doc_map: dict[str, list[dict[str, Any]]] = {}
    for r in valid_rows:
        by_doc_map.setdefault(str(r["doc_id"]), []).append(r)
    by_report = {}
    for doc_id in sorted(by_doc_map):
        sub = by_doc_map[doc_id]
        by_report[doc_id] = _paired_binary_stats(
            [r["eemv_complete"] for r in sub],
            [r["oie_complete"] for r in sub],
        )

    # Failure pattern breakdown (entity, time, caliber, val_unit) when complete == 0
    import collections
    fail_eemv = collections.Counter(
        f"E={r['eemv_entity']},T={r['eemv_time']},C={r['eemv_caliber']},V={r['eemv_val_unit']}"
        for r in valid_rows if r["eemv_complete"] == 0
    )
    fail_oie = collections.Counter(
        f"E={r['oie_entity']},T={r['oie_time']},C={r['oie_caliber']},V={r['oie_val_unit']}"
        for r in valid_rows if r["oie_complete"] == 0
    )

    report = {
        "xlsx_source": str(args.xlsx),
        "n_valid_verified_facts": len(valid_rows),
        "n_skipped_non_quant_spans": skipped_invalid,
        "n_unfilled_rows": unfilled,
        "n_rows_with_human_notes": sum(1 for r in valid_rows if r["notes"]),
        "logic_consistency_errors": logic_errors,
        "dimensions": {
            d: _paired_binary_stats([r[f"eemv_{d}"] for r in valid_rows], [r[f"oie_{d}"] for r in valid_rows])
            for d in DIMS
        },
        "conditional_given_value_recalled": {
            "EEMV": _cond_given_val("eemv"),
            "OpenIE": _cond_given_val("oie"),
        },
        "by_report_complete_match": by_report,
        "failure_patterns_when_incomplete": {
            "EEMV": dict(fail_eemv.most_common()),
            "OpenIE": dict(fail_oie.most_common()),
        },
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved human-verified representation report -> {OUT_JSON}")


if __name__ == "__main__":
    main()

