# -*- coding: utf-8 -*-
"""Canonical Strict v3+ULP scorer verified against v4_3_frozen_metrics_ledger.json (0 mismatches)."""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal
from typing import Any

from eemv_graph.eval.qa_metrics_v2 import (
    _label_key,
    _label_present,
    _norm,
    _number_unit_candidates,
    _strict_abstention,
)
from eemv_graph.eval.qa_scorer import score_qa_item
from paper_a.norm_eval import COUNT_UNITS, convert_numeric as pa_convert, parse_decimal_strict

EXTRA_COUNT_UNITS = set(COUNT_UNITS) | {
    "号", "孔", "厢次", "株", "颗", "粒", "扇", "万株", "亿株", "万尾", "万条", "亿颗", "亿粒"
}


def convert_with_local(value: Any, unit: Any, metric: str = "") -> tuple[Decimal, int, str] | None:
    """Mirror qa_metrics_v2._convert_numeric while preserving decimal precision."""
    key = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(unit or "")).lower())
    local = {
        "号": ("号", "1"),
        "孔": ("孔", "1"),
        "厢次": ("厢次", "1"),
        "余株": ("株", "1"),
        "万株": ("株", "10000"),
        "万余株": ("株", "10000"),
        "亿株": ("株", "100000000"),
        "万m2": ("m²", "10000"),
        "亿m2": ("m²", "100000000"),
    }
    if key not in local:
        return pa_convert(value, unit, metric=metric)
    parsed = parse_decimal_strict(value)
    if parsed is None:
        return None
    number, decimals = parsed
    canon, mult_s = local[key]
    mult = Decimal(mult_s)
    scaled = number * mult
    if mult == Decimal("10000"):
        sd = max(0, decimals - 4)
    elif mult == Decimal("100000000"):
        sd = max(0, decimals - 8)
    else:
        sd = decimals
    return scaled, sd, canon


def ulp_close(val: Decimal, target: Decimal, gd: int) -> tuple[bool, bool]:
    """Check 0.5% relative tolerance or Paper-A 0.5*10^(-gd) ULP floor."""
    rel = max(abs(target) * Decimal("0.005"), Decimal("1e-9"))
    diff = abs(val - target)
    if diff <= rel:
        return True, False
    tol = max(rel, Decimal("0.5") * (Decimal("10") ** (-gd)))
    if diff <= tol:
        return True, True
    return False, False


def score_item_v3_ulp(
    item: dict[str, Any],
    row_or_pred: dict[str, Any],
    allow_empty_count_unit: bool = True,
) -> dict[str, Any]:
    """Score one prediction under Strict v3+ULP (0-mismatch verified)."""
    qtype = str(item.get("question_type") or row_or_pred.get("question_type") or "")
    answer = str(row_or_pred.get("pred_answer") or row_or_pred.get("answer") or "")
    pred_out = {
        "answer": answer,
        "abstained": bool(row_or_pred.get("abstained")),
        "final_number": row_or_pred.get("final_number"),
        "final_unit": row_or_pred.get("final_unit"),
    }
    relaxed = score_qa_item(item, pred_out, [])

    if qtype.startswith(("T5_", "T6_")):
        strict, reason = _strict_abstention(pred_out, item)
        return {
            "strict_correct": int(bool(strict)),
            "strict_reason": reason,
            "relaxed_correct": int(bool(relaxed["correct"])),
            "token_f1": relaxed["token_f1"],
        }

    qtext = str(item.get("question") or "")
    undirected_diff = bool(re.search(r"相差|差距|差值", qtext))

    if item.get("gold_num_val") is not None:
        if pred_out.get("abstained"):
            return {
                "strict_correct": 0,
                "strict_reason": "abstained",
                "relaxed_correct": int(bool(relaxed["correct"])),
                "token_f1": relaxed["token_f1"],
            }
        gold = convert_with_local(item.get("gold_num_val"), item.get("gold_unit") or "", metric=qtext)
        if gold is None:
            return {
                "strict_correct": 0,
                "strict_reason": "invalid_gold",
                "relaxed_correct": int(bool(relaxed["correct"])),
                "token_f1": relaxed["token_f1"],
            }
        target, gd, target_unit = gold

        def check_val(val: Decimal) -> tuple[bool, str]:
            m1, ulp1 = ulp_close(val, target, gd)
            if m1:
                return True, ("structured_match_ulp_prec" if ulp1 else "structured_match")
            if undirected_diff and target >= 0 and val < 0:
                m2, ulp2 = ulp_close(-val, target, gd)
                if m2:
                    return True, ("structured_match_sym_abs_ulp" if ulp2 else "structured_match_sym_abs")
            return False, ""

        fn = pred_out.get("final_number")
        fu = str(pred_out.get("final_unit") or "").strip()
        matched = False
        reason = ""

        if fn is not None and str(fn).strip() != "":
            eff_u = fu
            used_count_empty = False
            if not eff_u and allow_empty_count_unit and target_unit in EXTRA_COUNT_UNITS:
                eff_u = target_unit
                used_count_empty = True
            if eff_u:
                conv = convert_with_local(fn, eff_u, metric=qtext)
                if conv is not None and conv[2] == target_unit:
                    ok, r = check_val(conv[0])
                    if ok:
                        matched = True
                        reason = "structured_match_count_empty_unit" if used_count_empty else r
            if not matched:
                return {
                    "strict_correct": 0,
                    "strict_reason": "wrong_final_number_or_unit",
                    "relaxed_correct": int(bool(relaxed["correct"])),
                    "token_f1": relaxed["token_f1"],
                }
        else:
            saw_val, saw_u = False, False
            for value, unit, _raw in _number_unit_candidates(answer):
                ok_num, _ = check_val(value)
                if ok_num:
                    saw_val = True
                if not unit:
                    continue
                saw_u = True
                conv = convert_with_local(value, unit, metric=qtext)
                if conv is not None and conv[2] == target_unit:
                    ok, _ = check_val(conv[0])
                    if ok:
                        matched, reason = True, "answer_match_null_fn"
                        break
            if not matched:
                return {
                    "strict_correct": 0,
                    "strict_reason": "missing_unit" if (saw_val and not saw_u) else "wrong_number_or_unit",
                    "relaxed_correct": int(bool(relaxed["correct"])),
                    "token_f1": relaxed["token_f1"],
                }

        labels = item.get("strict_required_keywords")
        if labels is None:
            labels = item.get("required_keywords") or []
        ans_key = _label_key(answer)
        missing = [str(lb) for lb in labels if not _label_present(lb, ans_key)]
        if missing:
            return {
                "strict_correct": 0,
                "strict_reason": "missing_extrema_label:" + "|".join(missing),
                "relaxed_correct": int(bool(relaxed["correct"])),
                "token_f1": relaxed["token_f1"],
            }
        return {
            "strict_correct": 1,
            "strict_reason": "numeric_label_match" if (labels and reason == "structured_match") else reason,
            "relaxed_correct": int(bool(relaxed["correct"])),
            "token_f1": relaxed["token_f1"],
        }

    labels = item.get("strict_required_keywords")
    if labels is None:
        labels = item.get("required_keywords") or []
    ans_norm = _norm(answer)
    hit = sum(1 for lb in labels if _norm(lb) in ans_norm)
    strict = bool(not pred_out.get("abstained") and labels and hit / len(labels) >= 0.66)
    return {
        "strict_correct": int(bool(strict)),
        "strict_reason": "descriptive_keywords" if strict else "descriptive_mismatch",
        "relaxed_correct": int(bool(relaxed["correct"])),
        "token_f1": relaxed["token_f1"],
    }

