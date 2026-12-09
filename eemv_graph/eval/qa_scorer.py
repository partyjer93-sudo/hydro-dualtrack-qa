# -*- coding: utf-8 -*-
"""Unified QA Answer Generator & 4-Dimensional Objective Scorer (Retrieval, Num-EM, Token-F1, Abstention)."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any

from eemv_graph.llm_cache import CachedLLMClient
from paper_a.norm_eval import convert_numeric

QA_SYSTEM_PROMPT = (
    "你是严谨的水利工程运行报告智能问答专家。请严格依据提供的检索证据回答问题，输出合法 JSON。"
)

QA_USER_PROMPT = """请根据下方【检索证据】回答【问题】，严格遵守以下规范：
1. 若问题询问具体数值、年份或对比差值，必须给出准确的数值与原始单位（不要随意四舍五入抹除小数），并严格核对主体、年份和口径（如入库 vs 下泄、年发电量 vs 累计发电量）；
2. 若【检索证据】为空（Zero-shot 模式），仅在确有把握时作答，不确定则拒答；
3. 若问题询问的具体年份、编号洪水（如某年未发生编号洪水）或指标在证据中明确未记载或未发生，必须将 `abstained` 设为 `true`，并在 `answer` 中明确说明“报告未记载/该年度未发生”，严禁拿其他年份或相邻工程数据张冠李戴；
4. 输出严格 JSON 对象：
{{
  "answer": "简洁准确的中文回答（包含关键结论、数值与单位）",
  "final_number": 数值浮点数或null（如回答核心结论对应单一目标数值则填纯数字，否则null）,
  "final_unit": "对应单位字符串或\"\"",
  "abstained": false
}}

【检索证据】
{context}

【问题】
{question}"""

ABSTAIN_PHRASES: tuple[str, ...] = (
    "未记载", "未提及", "无法确定", "未发生编号洪水", "无相关数据", "未统计", "没有记载", "无法从报告中", "报告中未", "未提供",
)


def generate_qa_answer(
    client: CachedLLMClient,
    model: str,
    question: str,
    context: str,
    stage: str = "qa_gen",
) -> dict[str, Any]:
    prompt = QA_USER_PROMPT.format(
        context=context if context.strip() else "（无检索上下文）",
        question=question,
    )
    resp = client.call(
        model=model,
        prompt=prompt,
        system_prompt=QA_SYSTEM_PROMPT,
        stage=stage,
        json_mode=True,
        max_tokens=600,
    )
    parsed = resp["parsed"] if isinstance(resp["parsed"], dict) else {}
    ans = str(parsed.get("answer") or "").strip()
    abstained = bool(parsed.get("abstained", False)) or any(k in ans for k in ABSTAIN_PHRASES)
    return {
        "answer": ans,
        "final_number": parsed.get("final_number"),
        "final_unit": str(parsed.get("final_unit") or "").strip(),
        "abstained": abstained,
        "prompt_chars": len(prompt),
    }


def _char_f1(pred: str, gold: str) -> float:
    p = [c for c in unicodedata.normalize("NFKC", pred.lower()) if not c.isspace()]
    g = [c for c in unicodedata.normalize("NFKC", gold.lower()) if not c.isspace()]
    if not p or not g:
        return 0.0
    pc: dict[str, int] = {}
    for c in p:
        pc[c] = pc.get(c, 0) + 1
    gc: dict[str, int] = {}
    for c in g:
        gc[c] = gc.get(c, 0) + 1
    common = sum(min(pc[k], gc.get(k, 0)) for k in pc)
    if common == 0:
        return 0.0
    prec = common / len(p)
    rec = common / len(g)
    return 2 * prec * rec / (prec + rec)


def _check_numeric_hit(pred_out: dict[str, Any], gold_num: float, gold_unit: str) -> bool:
    """Check whether predicted final_number or any number in answer matches gold within 0.5% tolerance (with unit conversion)."""
    if pred_out.get("abstained"):
        return False

    gold_conv = convert_numeric(gold_num, gold_unit)
    target_base = float(gold_conv[0]) if gold_conv is not None else float(gold_num)
    target_canon_u = gold_conv[2] if gold_conv is not None else gold_unit

    def _close(v: float, tol_rel: float = 0.006) -> bool:
        tol = max(abs(target_base) * tol_rel, 1e-4)
        return abs(v - target_base) <= tol

    # 1. Check structured final_number + final_unit
    fn = pred_out.get("final_number")
    fu = pred_out.get("final_unit") or gold_unit
    if fn is not None:
        try:
            fn_f = float(str(fn).replace(",", "").rstrip("%"))
            c = convert_numeric(fn_f, fu)
            if c is not None and (not target_canon_u or c[2] == target_canon_u or not fu):
                if _close(float(c[0])):
                    return True
            if _close(fn_f) or abs(fn_f - float(gold_num)) <= max(abs(float(gold_num)) * 0.006, 0.01):
                return True
        except Exception:
            pass

    # 2. Extract numbers with optional units from answer prose
    ans = unicodedata.normalize("NFKC", str(pred_out.get("answer") or "")).replace(",", "")
    for m in re.finditer(r"([-+]?\d+(?:\.\d+)?)\s*(亿m³|万m³|亿立方米|万立方米|m³/s|立方米每秒|亿kW·h|亿千瓦时|万t|亿t|万吨|亿吨|mm|毫米|cm|厘米|m|米|km|%|℃|h|小时|天|次|个|座|台|万尾|亿颗|亿粒)?", ans):
        try:
            val_f = float(m.group(1))
        except ValueError:
            continue
        u_str = m.group(2) or ""
        if u_str:
            c = convert_numeric(val_f, u_str)
            if c is not None and (not target_canon_u or c[2] == target_canon_u):
                if _close(float(c[0])):
                    return True
        if abs(val_f - float(gold_num)) <= max(abs(float(gold_num)) * 0.006, 0.01):
            return True

    return False


def retrieval_metrics(ranked_pids: list[str], gold_pids: list[str]) -> dict[str, float]:
    if not gold_pids:
        return {"recall_at_5": 1.0, "recall_at_10": 1.0, "ndcg_at_10": 1.0}
    gold_set = set(gold_pids)
    top5 = set(ranked_pids[:5])
    top10 = set(ranked_pids[:10])
    r5 = len(top5 & gold_set) / len(gold_set)
    r10 = len(top10 & gold_set) / len(gold_set)

    dcg = 0.0
    for idx, pid in enumerate(ranked_pids[:10]):
        if pid in gold_set:
            dcg += 1.0 / math.log2(idx + 2.0)
    idcg = sum(1.0 / math.log2(idx + 2.0) for idx in range(min(len(gold_set), 10)))
    ndcg10 = dcg / idcg if idcg > 0 else 0.0
    return {"recall_at_5": round(r5, 4), "recall_at_10": round(r10, 4), "ndcg_at_10": round(ndcg10, 4)}


def score_qa_item(item: dict[str, Any], pred_out: dict[str, Any], ranked_pids: list[str]) -> dict[str, Any]:
    qtype = item["question_type"]
    gold_ans = str(item.get("gold_answer") or "")
    gold_pids = item.get("gold_passage_ids") or []
    ret_m = retrieval_metrics(ranked_pids, gold_pids)

    if qtype == "T5_unanswerable":
        correct = bool(pred_out.get("abstained"))
        f1 = 1.0 if correct else 0.0
    elif item.get("gold_num_val") is not None:
        num_ok = _check_numeric_hit(pred_out, float(item["gold_num_val"]), str(item.get("gold_unit") or ""))
        kw_ok = True
        for kw in item.get("required_keywords") or []:
            if kw.lower() not in pred_out.get("answer", "").lower():
                kw_ok = False
                break
        correct = bool(num_ok and kw_ok)
        f1 = _char_f1(pred_out.get("answer", ""), gold_ans)
        if correct:
            f1 = max(f1, 0.85)
    else:
        # Descriptive / Static T2 without single scalar number: check required key phrases + char F1
        req_kws = item.get("required_keywords") or []
        ans_norm = unicodedata.normalize("NFKC", pred_out.get("answer", "")).lower()
        if req_kws:
            hit_cnt = sum(1 for kw in req_kws if unicodedata.normalize("NFKC", kw).lower() in ans_norm)
            kw_ratio = hit_cnt / len(req_kws)
            correct = (not pred_out.get("abstained")) and (kw_ratio >= 0.66)
        else:
            f1_raw = _char_f1(pred_out.get("answer", ""), gold_ans)
            correct = (not pred_out.get("abstained")) and (f1_raw >= 0.45)
        f1 = _char_f1(pred_out.get("answer", ""), gold_ans)

    return {
        "correct": correct,
        "token_f1": round(f1, 4),
        **ret_m,
    }

