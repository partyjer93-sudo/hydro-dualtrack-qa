# -*- coding: utf-8 -*-
"""Strict v2 QA metrics with unit-aware numerics, extrema labels, abstention, and citation EA-F1."""
from __future__ import annotations

import re
import unicodedata
from decimal import Decimal
from typing import Any

from eemv_graph.eval.qa_scorer import ABSTAIN_PHRASES, score_qa_item
from paper_a.norm_eval import convert_numeric, parse_decimal_strict

_UNIT_ALIASES = {
    "亿m3": "亿m³", "亿立方米": "亿m³", "万m3": "万m³", "万立方米": "万m³",
    "立方米每秒": "m³/s", "立方米/秒": "m³/s", "亿千瓦时": "亿kW·h",
    "万千瓦时": "万kW·h", "万吨": "万t", "亿吨": "亿t", "毫米": "mm",
    "厘米": "cm", "千米": "km", "公里": "km", "平方米": "m²", "平方公里": "km²",
    "升/分钟": "L/min", "摄氏度": "℃",
}

_UNIT_PATTERN = (
    r"亿立方米|万立方米|立方米每秒|立方米/秒|立方米/分钟|"
    r"亿千瓦时|万千瓦时|平方公里|平方米|升/分钟|"
    r"亿m³|亿m3|万m³|万m3|亿m²|亿m2|万m²|万m2|m³/s|m3/s|m³/min|m3/min|m²/s|m2/s|亿kW·h|万kW·h|kW·h|kWh|"
    r"亿t|万t|L/min|km²|km2|m³|m3|m²|m2|mm|cm|km|m|米|t|吨|mw|MW|kW|%|℃|"
    r"亿吨|万吨|毫米|厘米|千米|公里|小时|分钟|秒|天|年|月|日|"
    r"万株|万余株|余株|亿株|株|号|孔|厢次|万尾|万条|亿颗|亿粒|闸次|艘次|站次|扇次|台次|"
    r"次|个|座|台|期|条|尾|颗|粒|扇|场|项|处"
)
_NUM_UNIT_RE = re.compile(
    rf"([-+]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)\s*({_UNIT_PATTERN})?",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(r"\[[^\]]*?(WH-[A-Z]+-\d{4}-U\d+-P\d+)[^\]]*?\]", re.IGNORECASE)
_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _norm(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).lower()


def _convert_numeric(value: Any, unit: Any, metric: str = "") -> tuple[Decimal, int, str] | None:
    key = re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(unit or "")).lower())
    local = {
        "号": ("号", "1"), "孔": ("孔", "1"), "厢次": ("厢次", "1"),
        "余株": ("株", "1"), "万株": ("株", "10000"), "万余株": ("株", "10000"), "亿株": ("株", "100000000"),
        "万m2": ("m²", "10000"), "亿m2": ("m²", "100000000"),
    }
    if key not in local:
        return convert_numeric(value, unit, metric=metric)
    parsed = parse_decimal_strict(value)
    if parsed is None:
        return None
    number, decimals = parsed
    canon, multiplier = local[key]
    converted = number * Decimal(multiplier)
    return converted, max(0, decimals - len(multiplier) + 1), canon


def _number_unit_candidates(answer: Any) -> list[tuple[Decimal, str, str]]:
    text = unicodedata.normalize("NFKC", str(answer or "")).replace(",", "")
    out: list[tuple[Decimal, str, str]] = []
    for match in _NUM_UNIT_RE.finditer(text):
        try:
            value = Decimal(match.group(1))
        except Exception:
            continue
        unit = match.group(2) or ""
        if unit in {"年", "月", "日"}:
            continue
        out.append((value, unit, match.group(0)))
    return out


def _close(value: Decimal, target: Decimal) -> bool:
    return abs(value - target) <= max(abs(target) * Decimal("0.005"), Decimal("1e-9"))


def _strict_numeric(pred_out: dict[str, Any], item: dict[str, Any]) -> tuple[bool, str]:
    if pred_out.get("abstained"):
        return False, "abstained"
    metric = str(item.get("question") or "")
    gold = _convert_numeric(item.get("gold_num_val"), item.get("gold_unit") or "", metric=metric)
    if gold is None:
        return False, "invalid_gold"
    target, _, target_unit = gold

    fn = pred_out.get("final_number")
    fu = str(pred_out.get("final_unit") or "").strip()
    if fn is not None and fu:
        converted = _convert_numeric(fn, fu, metric=metric)
        if converted is not None and converted[2] == target_unit and _close(converted[0], target):
            return True, "structured_match"

    saw_value = False
    saw_unit_value = False
    for value, unit, raw in _number_unit_candidates(pred_out.get("answer")):
        if _close(value, target):
            saw_value = True
        if not unit:
            continue
        saw_unit_value = True
        converted = _convert_numeric(value, unit, metric=metric)
        if converted is not None and converted[2] == target_unit and _close(converted[0], target):
            return True, "answer_match"
    if saw_value and not saw_unit_value:
        return False, "missing_unit"
    return False, "wrong_number_or_unit"


def _label_key(text: Any) -> str:
    s = re.sub(r"\s+", "", _norm(text))
    def repl(match: re.Match[str]) -> str:
        digits = match.group(0)
        if "十" in digits:
            parts = digits.split("十")
            tens = _CN_DIGIT.get(parts[0], 1) if parts[0] else 1
            ones = _CN_DIGIT.get(parts[1], 0) if len(parts) > 1 and parts[1] else 0
            return str(tens * 10 + ones)
        return "".join(str(_CN_DIGIT[c]) for c in digits)
    return re.sub(r"[零〇一二两三四五六七八九十]+", repl, s)


def _label_present(label: Any, answer_key: str) -> bool:
    key = _label_key(label)
    if key in answer_key:
        return True
    parts = [part for part in re.split(r"[-—–~～]", key) if part]
    return len(parts) > 1 and all(part in answer_key for part in parts)


def _strict_abstention(pred_out: dict[str, Any], item: dict[str, Any]) -> tuple[bool, str]:
    answer = str(pred_out.get("answer") or "")
    abstained = bool(pred_out.get("abstained")) or any(p in answer for p in ABSTAIN_PHRASES)
    if not abstained:
        return False, "failed_to_abstain"
    if pred_out.get("final_number") is not None:
        return False, "fabricated_final_number"
    question = str(item.get("question") or "")
    evidence = str(item.get("evidence_quote") or "")
    allowed_tokens = set(re.findall(r"\d+(?:\.\d+)?", question + " " + evidence))
    for match in _NUM_UNIT_RE.finditer(unicodedata.normalize("NFKC", answer).replace(",", "")):
        token, unit = match.group(1), match.group(2) or ""
        if token in allowed_tokens:
            continue
        return False, "fabricated_quantity"
    return True, "valid_abstention"


def citation_metrics(answer: Any, gold_pids: list[str]) -> dict[str, Any]:
    predicted = list(dict.fromkeys(m.upper() for m in _CITATION_RE.findall(str(answer or ""))))
    gold = list(dict.fromkeys(str(p).upper() for p in gold_pids))
    if not gold:
        return {"ea_precision": None, "ea_recall": None, "ea_f1": None, "citation_count": len(predicted), "cited_passage_ids": predicted}
    pset, gset = set(predicted), set(gold)
    hits = len(pset & gset)
    precision = hits / len(pset) if pset else 0.0
    recall = hits / len(gset) if gset else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "ea_precision": round(precision, 4),
        "ea_recall": round(recall, 4),
        "ea_f1": round(f1, 4),
        "citation_count": len(predicted),
        "cited_passage_ids": predicted,
    }


def score_item_v2(item: dict[str, Any], pred_out: dict[str, Any]) -> dict[str, Any]:
    qtype = str(item.get("question_type") or "")
    relaxed = score_qa_item(item, pred_out, [])
    answer = str(pred_out.get("answer") or "")
    pred_for_strict = {**pred_out, "answer": answer}
    if qtype.startswith(("T5_", "T6_")):
        strict, reason = _strict_abstention(pred_for_strict, item)
    elif item.get("gold_num_val") is not None:
        strict, reason = _strict_numeric(pred_for_strict, item)
        if strict:
            labels = item.get("strict_required_keywords")
            if labels is None:
                labels = item.get("required_keywords") or []
            ans_key = _label_key(answer)
            missing = [str(label) for label in labels if not _label_present(label, ans_key)]
            if missing:
                strict, reason = False, "missing_extrema_label:" + "|".join(missing)
            else:
                reason = "numeric_label_match" if labels else "numeric_match"
    else:
        labels = item.get("strict_required_keywords")
        if labels is None:
            labels = item.get("required_keywords") or []
        ans_norm = _norm(answer)
        hit = sum(1 for label in labels if _norm(label) in ans_norm)
        strict = bool(not pred_out.get("abstained") and labels and hit / len(labels) >= 0.66)
        reason = "descriptive_keywords" if strict else "descriptive_mismatch"

    return {
        "strict_correct": int(bool(strict)),
        "strict_reason": reason,
        "relaxed_correct": int(bool(relaxed["correct"])),
        "token_f1": relaxed["token_f1"],
        **citation_metrics(answer, item.get("gold_passage_ids") or []),
    }
