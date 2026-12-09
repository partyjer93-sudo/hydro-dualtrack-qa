# -*- coding: utf-8 -*-
"""Source-Isolated External Benchmark Builder: HydroExt-Beijing-100 (v1.1 Audited).

STRICT SCIENTIFIC RED LINES:
1. Reads ONLY `eemv_graph/external_beijing/corpus/passages.jsonl` (raw PDF text & tables).
   NEVER reads `nodes.jsonl`, `edges.jsonl`, `eemv_facts.jsonl`, or `openie_index.json`.
2. Uses vendor-disjoint third-party authoring model `glm-5.2` (Zhipu), strictly disjoint
   from both evaluated QA backbones (`deepseek-v4.1-flash` and `qwen3.7-flash`).
3. All multi-hop (T3) and aggregation (T4) numerical answers are computed deterministically
   in Python `Decimal` from verbatim-verified passage numbers (zero LLM mental math).
4. Strict deterministic QC gates:
   - Exact adjacent unit verification in verbatim quote (eliminates unit hallucination e.g. L/d -> m³).
   - Cross-year entity consistency gate in T3 (eliminates cross-river/cross-district mismatches).
   - Anti-shortcut gate in T3 & T4 two-year sums (2024 passage must not restate 2023 value).
   - Disambiguation gate: excludes `北京市全市` summary rows in Table 3-1 (`U09`) to prevent
     gross-vs-net (`含损` vs `不含损失`) collisions with citywide prose (`U06`/`U07`), and
     deduplicates by verbatim quote / entity+metric key.
   - Oracle compatibility gate against 100% FROZEN `Strict v2` (`qa_metrics_v2.py`).
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import hashlib
import json
import pathlib
import random
import re
import sys
from decimal import Decimal
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eemv_graph.eval.qa_metrics_v2 import _UNIT_PATTERN, _convert_numeric, score_item_v2
from eemv_graph.llm_cache import CachedLLMClient
from paper_a.norm_eval import norm_evidence, parse_decimal_strict

EXT_DIR = ROOT / "eemv_graph" / "external_beijing"
PASSAGES_PATH = EXT_DIR / "corpus" / "passages.jsonl"
BENCH_DIR = EXT_DIR / "benchmark"

AUTHOR_MODEL = "glm-5.2"
SEED = 20261202

_FULL_UNIT_RE = re.compile(rf"^(?:{_UNIT_PATTERN})$", re.IGNORECASE)
_ALLOWED_FROZEN_UNITS = {
    "亿m³", "万m³", "m³", "亿立方米", "万立方米", "立方米",
    "mm", "毫米", "cm", "m", "米", "km", "km²", "%",
    "座", "处", "个", "次", "条", "项", "天", "小时",
}

_UNIT_QUOTE_ALIASES: dict[str, tuple[str, ...]] = {
    "亿m³": ("亿m³", "亿m3", "亿立方米"),
    "亿立方米": ("亿m³", "亿m3", "亿立方米"),
    "万m³": ("万m³", "万m3", "万立方米"),
    "万立方米": ("万m³", "万m3", "万立方米"),
    "m³": ("m³", "m3", "立方米"),
    "立方米": ("m³", "m3", "立方米"),
    "mm": ("mm", "毫米"),
    "毫米": ("mm", "毫米"),
    "cm": ("cm", "厘米"),
    "m": ("m", "米"),
    "米": ("m", "米"),
    "km": ("km", "千米", "公里"),
    "km²": ("km²", "km2", "平方公里"),
    "%": ("%",),
    "座": ("座",),
    "处": ("处",),
    "个": ("个",),
    "次": ("次",),
    "条": ("条",),
    "项": ("项",),
    "天": ("天",),
    "小时": ("小时", "h"),
}


def _extract_list(parsed: Any, key: str) -> list[Any]:
    if isinstance(parsed, dict):
        v = parsed.get(key)
        return v if isinstance(v, list) else []
    if isinstance(parsed, list):
        return parsed
    return []


def _quote_and_num_in_passage(quote: str, val_str: str, p_text: str, unit: str | None = None) -> Decimal | None:
    parsed = parse_decimal_strict(str(val_str).strip().replace(",", ""))
    if parsed is None:
        return None
    nq = norm_evidence(quote)
    np_txt = norm_evidence(p_text)
    if len(nq) < 4:
        return None
    if nq not in np_txt and not (len(nq) >= 12 and (nq[:10] in np_txt or nq[-10:] in np_txt)):
        return None
    v_clean = str(val_str).strip().replace(",", "")
    if v_clean not in p_text and str(parsed[0]) not in p_text:
        return None
    # STRICT ADJACENT UNIT VERIFICATION: prevent unit hallucinations like 238L/d -> m³
    if unit:
        aliases = _UNIT_QUOTE_ALIASES.get(unit, (unit,))
        # Build regex verifying val_str immediately followed by an exact alias (NOT e.g. m followed by m or ³)
        matched_u = False
        q_norm = re.sub(r"\s+", "", quote)
        for al in aliases:
            pat = re.escape(v_clean) + re.escape(al)
            for m in re.finditer(pat, q_norm, flags=re.IGNORECASE):
                nxt = q_norm[m.end() : m.end() + 1]
                # Reject 'm' matching 'mm' or 'm³' or 'm²'
                if al == "m" and nxt.lower() in {"m", "³", "²", "3", "2"}:
                    continue
                matched_u = True
                break
            if matched_u:
                break
        if not matched_u:
            return None
    return parsed[0]


def _unit_ok(val: Decimal | float, unit: str, question: str) -> bool:
    u = str(unit or "").strip()
    if not u or u not in _ALLOWED_FROZEN_UNITS:
        return False
    if not _FULL_UNIT_RE.match(u):
        return False
    if _convert_numeric(val, u, metric=question) is None:
        return False
    if u == "km²" and "km²" not in question:
        return False
    return True


def _oracle_passes_strict_v2(item: dict[str, Any]) -> bool:
    qt = item["question_type"]
    if qt == "T5_unanswerable":
        oracle = {"answer": "报告未记载该数据。", "final_number": None, "final_unit": "", "abstained": True}
        return score_item_v2(item, oracle)["strict_correct"] == 1
    if item.get("gold_num_val") is not None:
        oracle = {
            "answer": item["gold_answer"],
            "final_number": item["gold_num_val"],
            "final_unit": item["gold_unit"],
            "abstained": False,
        }
        if score_item_v2(item, oracle)["strict_correct"] != 1:
            return False
        oracle_text = {"answer": item["gold_answer"], "final_number": None, "final_unit": "", "abstained": False}
        if score_item_v2(item, oracle_text)["strict_correct"] != 1:
            return False
        labels = item.get("strict_required_keywords") or []
        if labels:
            no_lbl = {
                "answer": f"数值为{item['gold_num_val']}{item['gold_unit']}。",
                "final_number": item["gold_num_val"],
                "final_unit": item["gold_unit"],
                "abstained": False,
            }
            if score_item_v2(item, no_lbl)["strict_correct"] != 0:
                return False
        return True
    else:
        oracle = {"answer": item["gold_answer"], "final_number": None, "final_unit": "", "abstained": False}
        return score_item_v2(item, oracle)["strict_correct"] == 1


def _find_supporting_passages(
    passages: list[dict[str, Any]],
    primary_pids: list[str],
    val_strs: list[str],
    key_entity: str,
) -> list[str]:
    primary_docs = {pid.rsplit("-U", 1)[0] for pid in primary_pids}
    pids = list(dict.fromkeys(primary_pids))
    if not val_strs or not key_entity or len(key_entity) < 2:
        return pids
    for p in passages:
        pid = p["passage_id"]
        if pid in pids or p["doc_id"] not in primary_docs:
            continue
        if key_entity in p["text"] and all(v in p["text"] for v in val_strs if v):
            pids.append(pid)
    return pids[:4]


# ---------------------------------------------------------------------------
# T1: Single-hop Temporal Numerical (target = 15)
# ---------------------------------------------------------------------------
T1_PROMPT = """请阅读下面《{year}年北京市水资源公报》原文切片（章节：{title}），基于原文明确记载的【{year}年单年度动态定量指标】（严禁选固定面积或多年平均值）编写 2 道互不重复的精确单跳数值问答题。
严格要求：
1. 问题必须明确指明【{year}年】、【具体主体】（如北京市全市、密云水库、官厅水库、某水系或某具体行政区；若为表3-1切片，请选具体区而不要选“北京市全市”汇总行，并注明“不含损失”）和【完整统计口径】；
2. 答案必须是单一确定数值，且单位必须与原文该数字紧邻的单位完全一致，且只能为 `亿m³`、`万m³`、`m³`、`mm`、`m`、`km²`、`%`、`座`、`处`（勿选 `L/d`、`万户`、`万人` 或无单位系数）；若单位为 `km²`，问题中须写“多少km²？”；
3. 输出严格 JSON：
{{"items": [{{"question": "...？", "entity": "核心主体词", "val_str": "727", "unit": "mm", "quote": "原文逐字片段"}}]}}

【原文切片（{passage_id}）】
{text}"""


def build_t1(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    selected = [p for p in passages if "-U01-" not in p["passage_id"]]
    items: list[dict[str, Any]] = []

    def _worker(p: dict[str, Any]) -> list[dict[str, Any]]:
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T1_PROMPT.format(
                year=p["year"], title=p["title"], passage_id=p["passage_id"], text=p["text"]
            ),
            system_prompt="你是严谨的水利领域评测集命题专家，只依据原文出题，只输出合法 JSON。",
            stage="ext_bj_t1_v2",
            json_mode=True,
            max_tokens=1200,
        )
        out: list[dict[str, Any]] = []
        for r in _extract_list(resp["parsed"], "items"):
            if not isinstance(r, dict):
                continue
            q = str(r.get("question") or "").strip()
            vs = str(r.get("val_str") or "").strip()
            u = str(r.get("unit") or "").strip()
            qt = str(r.get("quote") or "").strip()
            ent = str(r.get("entity") or "").strip()
            # Reject static area or multi-year average in T1
            if "面积" in q or "多年平均" in q:
                continue
            # Reject citywide Table 3-1 row to avoid gross/net ambiguity
            if "-U09-" in p["passage_id"] and ("全市" in q or "北京市全市" in qt):
                continue
            dec = _quote_and_num_in_passage(qt, vs, p["text"], unit=u)
            if dec is None or not q.endswith("？") or str(p["year"]) not in q:
                continue
            if any(bad in q for bad in ("本报告", "本公报", "上述", "表中", "切片", "材料", "本市")):
                continue
            if not _unit_ok(dec, u, q):
                continue
            if any(k in q for k in ("相差", "差值", "变化", "之和", "总和", "合计", "最大", "最小", "最高", "最低")):
                continue
            gpids = _find_supporting_passages(passages, [p["passage_id"]], [vs], ent)
            it = {
                "question_type": "T1_single_hop",
                "question": q,
                "gold_answer": f"{vs}{u}",
                "gold_num_val": float(dec),
                "gold_unit": u,
                "required_keywords": [],
                "strict_required_keywords": [],
                "gold_passage_ids": gpids,
                "doc_ids": [p["doc_id"]],
                "evidence_quote": qt,
                "_source_pid": p["passage_id"],
                "_year": p["year"],
            }
            if _oracle_passes_strict_v2(it):
                out.append(it)
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker, selected):
            items.extend(res)
    return items


# ---------------------------------------------------------------------------
# T2: Static Parameters, Definitions, Basin Areas & Multi-Year Baselines (target = 15)
# ---------------------------------------------------------------------------
T2_PROMPT = """请阅读下面《北京市水资源公报》原文切片（章节：{title}），挖掘其中【不随单一报告年份变化的静态知识】，包括：
- 北京市全市或具体某水系（蓟运河/潮白河/北运河/永定河/大清河）的固定面积（单位 `km²`，问题中须写“多少km²？”）
- 多年平均基准值（如多年平均降水量、多年平均汛期/非汛期降水量、多年平均地表水资源量、多年平均出/入境水量、多年平均水资源总量、官厅/密云水库多年平均可利用来水量）
- 水利专业概念定义、统计口径规则、水源组成、再生水用途范围、地下水降落漏斗主要分布区域、汛期/非汛期月份划分等。

请编写 3 道**各自基于不同原文句子、绝不重复考察同一定义**的静态知识问答题。严格要求：
1. 问题必须指明“北京市”或具体水系/水库名称（严禁出现“2023年”“2024年”“本文”“本节”“本报告”）；
2. 若为静态数值题（面积或多年平均值），`is_numeric` 填 `true`，`val_str` 填纯数字，`unit` 须与原文紧邻单位一致且只能从 `亿m³`、`万m³`、`m³`、`mm`、`m`、`km²`、`%` 中选；
3. 若为概念定义/统计口径/分布范围题，`is_numeric` 填 `false`，给出简洁准确的 `gold_answer` 及 2~3 个原文逐字出现的必含核心关键词 `keywords`（每个词 2~8 字）；
4. 输出严格 JSON：
{{"items": [{{"question": "...？", "is_numeric": true, "val_str": "569", "unit": "mm", "gold_answer": "569mm", "keywords": [], "quote": "原文逐字片段"}}]}}

【原文切片（{passage_id}）】
{text}"""


def build_t2(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    selected = [
        p for p in passages
        if p["doc_id"] == "WH-BJ-2023"
        and p["unit_id"] in {
            "WH-BJ-2023-U02", "WH-BJ-2023-U03", "WH-BJ-2023-U04",
            "WH-BJ-2023-U05", "WH-BJ-2023-U06", "WH-BJ-2023-U07",
            "WH-BJ-2023-U08", "WH-BJ-2023-U10",
        }
    ]
    items: list[dict[str, Any]] = []

    def _worker(p: dict[str, Any]) -> list[dict[str, Any]]:
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T2_PROMPT.format(title=p["title"], passage_id=p["passage_id"], text=p["text"]),
            system_prompt="你是严谨的水利静态概念与基准参数命题专家，只依据原文出题，只输出合法 JSON。",
            stage="ext_bj_t2_v2",
            json_mode=True,
            max_tokens=1800,
        )
        out: list[dict[str, Any]] = []
        for r in _extract_list(resp["parsed"], "items"):
            if not isinstance(r, dict):
                continue
            q = str(r.get("question") or "").strip()
            qt = str(r.get("quote") or "").strip()
            if not q.endswith("？") or len(norm_evidence(qt)) < 5 or norm_evidence(qt) not in norm_evidence(p["text"]):
                continue
            if re.search(r"202[234]|本报告|本公报|本节|上述|表中|切片", q):
                continue
            if any(k in q for k in ("相差", "差值", "变化", "之和", "总和", "合计", "最大", "最小")):
                continue
            is_num = bool(r.get("is_numeric"))
            if is_num:
                # Strictly ensure numeric T2 items are genuinely time-invariant (multi-year baseline or fixed area)
                if not any(k in q for k in ("多年平均", "面积")) or not any(k in qt for k in ("多年平均", "面积")):
                    continue
                vs = str(r.get("val_str") or "").strip()
                u = str(r.get("unit") or "").strip()
                dec = _quote_and_num_in_passage(qt, vs, p["text"], unit=u)
                if dec is None or not _unit_ok(dec, u, q):
                    continue
                gpids = [p["passage_id"]]
                for op in passages:
                    if op["passage_id"] != p["passage_id"] and vs in op["text"] and norm_evidence(qt[:8]) in norm_evidence(op["text"]):
                        gpids.append(op["passage_id"])
                it = {
                    "question_type": "T2_static",
                    "question": q,
                    "gold_answer": f"{vs}{u}",
                    "gold_num_val": float(dec),
                    "gold_unit": u,
                    "required_keywords": [],
                    "strict_required_keywords": [],
                    "gold_passage_ids": gpids[:4],
                    "doc_ids": sorted({pid.rsplit("-U", 1)[0] for pid in gpids[:4]}),
                    "evidence_quote": qt,
                    "_source_pid": p["passage_id"],
                    "_quote_key": norm_evidence(qt)[:18],
                    "_is_num": True,
                }
            else:
                kws = [str(k).strip() for k in (r.get("keywords") or []) if 2 <= len(str(k).strip()) <= 12 and str(k).strip() in p["text"]]
                gans = str(r.get("gold_answer") or "").strip()
                if len(kws) < 2 or not gans:
                    continue
                kws = kws[:3]
                gpids = [p["passage_id"]]
                for op in passages:
                    if op["passage_id"] != p["passage_id"] and all(k in op["text"] for k in kws):
                        gpids.append(op["passage_id"])
                it = {
                    "question_type": "T2_static",
                    "question": q,
                    "gold_answer": gans,
                    "gold_num_val": None,
                    "gold_unit": "",
                    "required_keywords": kws,
                    "strict_required_keywords": kws,
                    "gold_passage_ids": gpids[:4],
                    "doc_ids": sorted({pid.rsplit("-U", 1)[0] for pid in gpids[:4]}),
                    "evidence_quote": qt,
                    "_source_pid": p["passage_id"],
                    "_quote_key": norm_evidence(qt)[:18],
                    "_is_num": False,
                }
            if _oracle_passes_strict_v2(it):
                out.append(it)
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker, selected):
            items.extend(res)
    return items


# ---------------------------------------------------------------------------
# T3: Strictly Non-Shortcut Cross-Year Multi-Hop (2023 vs. 2024, target = 30)
# ---------------------------------------------------------------------------
T3_PROMPT = """下面给出《北京市水资源公报》2023年与2024年对应章节的原文切片。
请从中找出 {n_pairs} 组【在 2023年 和 2024年 切片中均有明确数值记载、**主体完全相同**、统计口径与原文单位完全一致、且 2024年切片中未直接写明2023年对应数值或两年差值】的同名指标，用于构造真正的跨文档跨年差值多跳问答题！
严格要求：
1. 【同主体红线】：`quote_1` 和 `quote_2` 必须描述**完全相同的行政区/水系/水库/全市**！严禁拿 2023年大清河 与 2024年北运河 混比！
2. 【防捷径红线】：如果 2024年切片原文中已经写出了“比2023年的XXX多/少YYY”，严禁选择该指标！
3. 【表3-1去歧义红线】：若为表3-1切片，请只选具体行政区（严禁选“北京市全市”汇总行），且问题中须写明“（不含损失）”；
4. 【单位逐字一致红线】：`unit` 必须与 `quote_1` 和 `quote_2` 中数字紧邻的原文单位完全一致，且只能为 `亿m³`、`万m³`、`m³`、`mm`、`m`、`km²`、`%`、`座`、`处`（严禁把 `L/d` 改成 `m³`！严禁选 `L/d`、`万户`、`万人`！）；两年的数值不能完全相等。
5. 问题格式统一为：“2023年与2024年<具体主体><完整指标口径>相差多少<单位>？”。

输出严格 JSON：
{{
  "pairs": [
    {{
      "question": "2023年与2024年北京市南水北调中线工程调入水量相差多少亿m³？",
      "entity": "南水北调中线工程",
      "metric": "调入水量",
      "unit": "亿m³",
      "val_1": "9.80",
      "quote_1": "2023切片逐字片段",
      "val_2": "12.78",
      "quote_2": "2024切片逐字片段"
    }}
  ]
}}

【2023切片：{pid1}（{title1}）】
{text1}

【2024切片：{pid2}（{title2}）】
{text2}"""


def _has_cross_year_shortcut(v1_s: str, diff_str: str, text_2024: str) -> bool:
    for m in re.finditer(r"(?:比|与)\s*2023\s*年[^。；\n]{0,35}", text_2024):
        span = m.group(0)
        if v1_s in span or diff_str in span:
            return True
    return False


def _same_entity_in_both_quotes(entity: str, q1: str, q2: str) -> bool:
    """Verify specific sub-entities (districts, river systems, reservoirs, facilities) appear in BOTH quotes."""
    e = re.sub(r"^北京市|^全市", "", entity).strip()
    if not e or e in {"北京市", "全市", "北京"}:
        return True
    # Strip trailing generic suffix like 水系/流域 for flexible matching ("大清河水系" -> "大清河")
    core = re.sub(r"(?:水系|流域|分区)$", "", e).strip()
    if len(core) < 2:
        return True
    return (core in q1) and (core in q2)


def build_t3(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    by_suffix: dict[str, dict[int, dict[str, Any]]] = collections.defaultdict(dict)
    for p in passages:
        suffix = p["passage_id"].split("-", 3)[-1]
        if suffix == "U01-P01":
            continue
        by_suffix[suffix][int(p["year"])] = p

    pairs: list[tuple[str, dict[str, Any], dict[str, Any], int]] = []
    for suf in sorted(by_suffix):
        if 2023 in by_suffix[suf] and 2024 in by_suffix[suf]:
            n_req = 6 if suf.startswith(("U05", "U09")) else 4
            pairs.append((suf, by_suffix[suf][2023], by_suffix[suf][2024], n_req))

    # Full 2024 corpus text for cross-chapter shortcut guard on citywide prose metrics
    all_2024_text = "\n".join(p["text"] for p in passages if p["year"] == 2024)

    items: list[dict[str, Any]] = []

    def _worker(tup: tuple[str, dict[str, Any], dict[str, Any], int]) -> list[dict[str, Any]]:
        suf, p1, p2, n_req = tup
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T3_PROMPT.format(
                n_pairs=n_req,
                pid1=p1["passage_id"], title1=p1["title"], text1=p1["text"],
                pid2=p2["passage_id"], title2=p2["title"], text2=p2["text"],
            ),
            system_prompt="你是严谨的水利跨年多跳推理命题专家，严格遵守同主体、防捷径和单位一致红线，只输出合法 JSON。",
            stage="ext_bj_t3_v2",
            json_mode=True,
            max_tokens=2400,
        )
        out: list[dict[str, Any]] = []
        for r in _extract_list(resp["parsed"], "pairs"):
            if not isinstance(r, dict):
                continue
            q = str(r.get("question") or "").strip()
            v1_s = str(r.get("val_1") or "").strip()
            v2_s = str(r.get("val_2") or "").strip()
            q1 = str(r.get("quote_1") or "").strip()
            q2 = str(r.get("quote_2") or "").strip()
            u = str(r.get("unit") or "").strip()
            ent = str(r.get("entity") or "").strip()

            if suf.startswith("U09") and ("全市" in q or "北京市全市" in q1 or "北京市全市" in q2):
                continue
            if suf.startswith("U05") and ("全市" in q or "北京市全市" in q1):
                continue  # keep Table 2-1 focused on the 5 distinct river systems
            if not _same_entity_in_both_quotes(ent, q1, q2):
                continue

            d1 = _quote_and_num_in_passage(q1, v1_s, p1["text"], unit=u)
            d2 = _quote_and_num_in_passage(q2, v2_s, p2["text"], unit=u)
            if d1 is None or d2 is None or not q.endswith("？"):
                continue
            if "2023" not in q or "2024" not in q:
                continue
            diff = abs(d2 - d1)
            if diff == Decimal("0"):
                continue
            if not _unit_ok(diff, u, q):
                continue
            # Check shortcut in BOTH p2 AND full 2024 bulletin (e.g. U01 overview!)
            if _has_cross_year_shortcut(v1_s, str(diff), all_2024_text):
                continue
            if "比" in q and ("增加" in q or "高" in q or "多" in q) and d2 < d1:
                q = f"2023年与2024年{ent}{r.get('metric', '')}相差多少{u}？"
            elif "比" in q and ("减少" in q or "低" in q or "少" in q) and d2 > d1:
                q = f"2023年与2024年{ent}{r.get('metric', '')}相差多少{u}？"

            gpids = [p1["passage_id"], p2["passage_id"]]
            it = {
                "question_type": "T3_multihop",
                "question": q,
                "gold_answer": f"{diff}{u}（2023年为{d1}{u}，2024年为{d2}{u}）",
                "gold_num_val": float(diff),
                "gold_unit": u,
                "required_keywords": [],
                "strict_required_keywords": [],
                "gold_passage_ids": gpids,
                "doc_ids": [p1["doc_id"], p2["doc_id"]],
                "evidence_quote": f"[{p1['passage_id']}] {q1} || [{p2['passage_id']}] {q2}",
                "_bucket": "table31" if suf.startswith("U09") else ("table21" if suf.startswith("U05") else "prose"),
                "_suffix": suf,
                "_dedup_key": f"{d1}|{d2}|{u}",
            }
            if _oracle_passes_strict_v2(it):
                out.append(it)
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker, pairs):
            items.extend(res)
    return items


# ---------------------------------------------------------------------------
# T4: Multi-Point Extrema (with Winner Labels) & Multi-Point Sums (target = 30)
# ---------------------------------------------------------------------------
T4_SINGLE_PROMPT = """请阅读下面《{year}年北京市水资源公报》原文切片（章节：{title}），寻找其中由 **3 个及以上同口径、同单位且互不包含的并列数据点**（例如：表2-1中五大水系的某指标、表3-1中某3~4个行政区的某用水指标、水资源配置量四大水源、用水结构四大行业、城乡供水四类设施等），设计 3 道【极值筛选（最大/最小）或互斥分项求和（总和）】聚合计算题。
严格要求：
1. `op` 只能填 `"max"`、`"min"` 或 `"sum"`（严禁把“北京市全市”“合计”混入分项集合中！`max`/`min` 极值必须唯一无并列）；
2. 若 `op` 为 `"max"` 或 `"min"`，问题必须明确列出比较范围，并同时问“最大/最小的是哪个...，数值为多少<单位>？”，`label` 填该水系/行政区/分项规范名称；
3. 若 `op` 为 `"sum"`，问题必须明确列出参与求和的全部 3~4 个分项名称，确保计算范围 100% 封闭无歧义；
4. `unit` 须与原文紧邻单位一致，且只能为 `亿m³`、`万m³`、`m³`、`mm`、`m`、`km²`、`%`、`座`、`处`；极值与总和由 Python 自动计算！
5. 输出严格 JSON：
{{
  "tasks": [
    {{
      "op": "max|min|sum",
      "question": "完整无歧义的聚合问题？",
      "unit": "万m³",
      "points": [
        {{"label": "东城区", "val_str": "3344.0", "quote": "原文逐字片段"}},
        {{"label": "西城区", "val_str": "4075.1", "quote": "原文逐字片段"}},
        {{"label": "朝阳区", "val_str": "11932.0", "quote": "原文逐字片段"}}
      ]
    }}
  ]
}}

【原文切片（{passage_id}）】
{text}"""

T4_CROSS_TABLE_EXTREMA_PROMPT = """下面给出《{year}年北京市水资源公报》表3-1（分区生产生活用水量表，不含损失，单位：万m³）被切分为 3 个独立切片（P01、P02、P03）的完整数据。
请设计 4 道【跨切片多区极值筛选题】（2道 `max`、2道 `min`）：
严格要求：
1. 每道题挑选 **3~4 个具体行政区**（严禁包含“北京市全市”），且这些行政区必须来自 **P01、P02、P03 中的至少 2~3 个不同切片**；
2. 同一道题内所有区比较完全相同的单一指标列，问题须注明“（不含损失）”并问“……最大/最小的是哪个区，数值为多少万m³？”；
3. 每个点填准确的 `passage_id`、`label`（行政区全称）、`val_str`（纯数字）与简短 `quote`（仅截取包含区名与该列数值的一段，不要复制整行以免超长！）。

输出严格 JSON：
{{
  "tasks": [
    {{
      "op": "max|min",
      "question": "在{year}年北京市朝阳区、海淀区和大兴区的生产生活用水量（不含损失）统计中，生产用水-工业用水量最大的是哪个区，数值为多少万m³？",
      "unit": "万m³",
      "points": [
        {{"passage_id": "{pid1}", "label": "朝阳区", "val_str": "...", "quote": "行政区=朝阳区...生产用水-工业=...万m³"}}
      ]
    }}
  ]
}}

【切片 P01：{pid1}】
{t1}
【切片 P02：{pid2}】
{t2}
【切片 P03：{pid3}】
{t3}"""

T4_CROSS_TABLE_SUM_PROMPT = """下面给出《{year}年北京市水资源公报》表3-1（分区生产生活用水量表，不含损失，单位：万m³）被切分为 3 个独立切片（P01、P02、P03）的完整数据。
请设计 4 道【跨切片多区求和计算题】（全部 `op="sum"`）：
严格要求：
1. 每道题挑选 **3 个具体行政区**（分别来自 P01、P02、P03 三个不同切片，严禁包含“北京市全市”）；
2. 同一道题内所有区汇总完全相同的单一指标列（如 `生产用水-工业`、`生活用水-居民家庭`、`生活用水-服务业`、`环卫绿化用水-绿化`、`生产用水-农业` 等），问题须注明“（不含损失）”并问“……的总和是多少万m³？”；
3. 每个点填准确的 `passage_id`、`label`、`val_str`（纯数字）与简短 `quote`（仅截取包含区名或该列数值的逐字片段）。

输出严格 JSON：
{{
  "tasks": [
    {{
      "op": "sum",
      "question": "2023年北京市朝阳区、海淀区与大兴区（不含损失）的环卫绿化用水-绿化用水量总和是多少万m³？",
      "unit": "万m³",
      "points": [
        {{"passage_id": "{pid1}", "label": "朝阳区", "val_str": "...", "quote": "环卫绿化用水-绿化=...万m³"}}
      ]
    }}
  ]
}}

【切片 P01：{pid1}】
{t1}
【切片 P02：{pid2}】
{t2}
【切片 P03：{pid3}】
{t3}"""

T4_TWOYEAR_SUM_PROMPT = """下面给出《北京市水资源公报》2023年与2024年对应章节的原文切片。
请找出 3 个【在 2023年 与 2024年 均有明确数值、主体完全相同、同一口径与同一原文单位、且 2024年公报未直接写明2023年数值】的可累加水量指标（如调入水量、某水源配置量分项、某供水设施供水量、某水系水资源量、某具体行政区某项用水量、污水排放/处理量；严禁选“北京市全市”表3-1汇总行，严禁对百分比/埋深/面积/人均指标求和！），构造“2023年和2024年两年累计总和”多跳聚合题。
严格要求：
1. `quote` 中必须能明确看出同一主体与带单位的数值；表3-1题目须选具体行政区并注明“（不含损失）”；
2. 单位只能为 `亿m³`、`万m³`、`m³`、`mm`；总和由 Python 自动计算！

输出严格 JSON：
{{
  "tasks": [
    {{
      "question": "2023年和2024年两年北京市南水北调中线工程调入水量累计总和是多少亿m³？",
      "entity": "南水北调中线工程",
      "unit": "亿m³",
      "p2023": {{"val_str": "9.80", "quote": "2023逐字片段"}},
      "p2024": {{"val_str": "12.78", "quote": "2024逐字片段"}}
    }}
  ]
}}

【2023切片：{pid1}（{title1}）】
{t1}
【2024切片：{pid2}（{title2}）】
{t2}"""


def build_t4(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    by_pid = {p["passage_id"]: p for p in passages}
    all_2024_text = "\n".join(p["text"] for p in passages if p["year"] == 2024)
    items: list[dict[str, Any]] = []

    single_targets = [
        p for p in passages
        if any(tag in p["passage_id"] for tag in ("-U05-", "-U06-", "-U07-", "-U09-"))
    ]

    def _worker_single(p: dict[str, Any]) -> list[dict[str, Any]]:
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T4_SINGLE_PROMPT.format(
                year=p["year"], title=p["title"], passage_id=p["passage_id"], text=p["text"]
            ),
            system_prompt="你是严谨的水利统计聚合命题专家，只输出合法 JSON。",
            stage="ext_bj_t4_single_v2",
            json_mode=True,
            max_tokens=2200,
        )
        out: list[dict[str, Any]] = []
        for t in _extract_list(resp["parsed"], "tasks"):
            if not isinstance(t, dict):
                continue
            op = str(t.get("op") or "").lower()
            q = str(t.get("question") or "").strip()
            u = str(t.get("unit") or "").strip()
            pts = t.get("points") or []
            if op not in {"max", "min", "sum"} or len(pts) < 3 or not q.endswith("？"):
                continue
            if str(p["year"]) not in q:
                continue
            verified: list[tuple[str, Decimal, str]] = []
            ok = True
            for pt in pts:
                if not isinstance(pt, dict):
                    ok = False
                    break
                lbl = str(pt.get("label") or "").strip()
                vs = str(pt.get("val_str") or "").strip()
                qt = str(pt.get("quote") or "").strip()
                if not lbl or any(bad in lbl for bad in ("全市", "合计", "总计", "总量")):
                    ok = False
                    break
                dec = _quote_and_num_in_passage(qt, vs, p["text"], unit=u)
                if dec is None:
                    ok = False
                    break
                verified.append((lbl, dec, qt))
            if not ok or len({x[0] for x in verified}) < 3:
                continue
            if op in {"max", "min"}:
                vals = [x[1] for x in verified]
                tv = max(vals) if op == "max" else min(vals)
                if vals.count(tv) != 1:
                    continue
                win = max(verified, key=lambda x: x[1]) if op == "max" else min(verified, key=lambda x: x[1])
                ans_num = win[1]
                kw = [win[0]]
                word = "最大" if op == "max" else "最小"
                g_ans = f"{win[0]}{word}，为{ans_num}{u}"
            else:
                ans_num = sum((x[1] for x in verified), Decimal("0"))
                kw = []
                detail = " + ".join(f"{x[0]}{x[1]}" for x in verified)
                g_ans = f"{ans_num}{u}（{detail}）"
            if not _unit_ok(ans_num, u, q):
                continue
            it = {
                "question_type": "T4_aggregation",
                "question": q,
                "gold_answer": g_ans,
                "gold_num_val": float(ans_num),
                "gold_unit": u,
                "required_keywords": kw,
                "strict_required_keywords": kw,
                "gold_passage_ids": [p["passage_id"]],
                "doc_ids": [p["doc_id"]],
                "evidence_quote": " || ".join(x[2] for x in verified[:5]),
                "_submode": f"single_{op}",
                "_source_pid": p["passage_id"],
            }
            if _oracle_passes_strict_v2(it):
                out.append(it)
        return out

    def _worker_cross_table(args: tuple[int, str]) -> list[dict[str, Any]]:
        yr, kind = args
        p1 = by_pid[f"WH-BJ-{yr}-U09-P01"]
        p2 = by_pid[f"WH-BJ-{yr}-U09-P02"]
        p3 = by_pid[f"WH-BJ-{yr}-U09-P03"]
        tmpl = T4_CROSS_TABLE_EXTREMA_PROMPT if kind == "extrema" else T4_CROSS_TABLE_SUM_PROMPT
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=tmpl.format(
                year=yr,
                pid1=p1["passage_id"], t1=p1["text"],
                pid2=p2["passage_id"], t2=p2["text"],
                pid3=p3["passage_id"], t3=p3["text"],
            ),
            system_prompt="你是严谨的水利跨切片表格聚合命题专家，只输出合法 JSON。",
            stage=f"ext_bj_t4_cross_{kind}_v2",
            json_mode=True,
            max_tokens=3000,
        )
        out: list[dict[str, Any]] = []
        valid_pids = {p1["passage_id"], p2["passage_id"], p3["passage_id"]}
        for t in _extract_list(resp["parsed"], "tasks"):
            if not isinstance(t, dict):
                continue
            op = str(t.get("op") or "").lower()
            q = str(t.get("question") or "").strip()
            u = str(t.get("unit") or "").strip()
            pts = t.get("points") or []
            if op not in {"max", "min", "sum"} or len(pts) < 3 or not q.endswith("？") or str(yr) not in q:
                continue
            verified: list[tuple[str, str, Decimal, str]] = []
            ok = True
            for pt in pts:
                if not isinstance(pt, dict):
                    ok = False
                    break
                pid = str(pt.get("passage_id") or "").strip()
                lbl = str(pt.get("label") or "").strip()
                vs = str(pt.get("val_str") or "").strip()
                qt = str(pt.get("quote") or "").strip()
                if pid not in valid_pids or not lbl or "全市" in lbl:
                    ok = False
                    break
                # Verify both label and value+unit exist in that exact passage & row
                if lbl not in by_pid[pid]["text"]:
                    ok = False
                    break
                dec = _quote_and_num_in_passage(qt, vs, by_pid[pid]["text"], unit=u)
                if dec is None:
                    ok = False
                    break
                # Extra row check: verify vs appears on the SAME [TABLE_ROW] line as lbl!
                row_match = any(
                    lbl in line and vs in line
                    for line in by_pid[pid]["text"].splitlines()
                    if line.startswith("[TABLE_ROW]")
                )
                if not row_match:
                    ok = False
                    break
                verified.append((pid, lbl, dec, qt))
            if not ok:
                continue
            distinct_pids = list(dict.fromkeys(x[0] for x in verified))
            if len(distinct_pids) < 2 or len({x[1] for x in verified}) < 3:
                continue
            if op in {"max", "min"}:
                vals = [x[2] for x in verified]
                tv = max(vals) if op == "max" else min(vals)
                if vals.count(tv) != 1:
                    continue
                win = max(verified, key=lambda x: x[2]) if op == "max" else min(verified, key=lambda x: x[2])
                ans_num = win[2]
                kw = [win[1]]
                word = "最大" if op == "max" else "最小"
                g_ans = f"{win[1]}{word}，为{ans_num}{u}"
            else:
                ans_num = sum((x[2] for x in verified), Decimal("0"))
                kw = []
                detail = " + ".join(f"{x[1]}{x[2]}" for x in verified)
                g_ans = f"{ans_num}{u}（{detail}）"
            if not _unit_ok(ans_num, u, q):
                continue
            it = {
                "question_type": "T4_aggregation",
                "question": q,
                "gold_answer": g_ans,
                "gold_num_val": float(ans_num),
                "gold_unit": u,
                "required_keywords": kw,
                "strict_required_keywords": kw,
                "gold_passage_ids": distinct_pids,
                "doc_ids": [f"WH-BJ-{yr}"],
                "evidence_quote": " || ".join(f"[{x[0]}] {x[1]}: {x[3]}" for x in verified[:4]),
                "_submode": f"cross_tbl_{op}",
                "_source_pid": f"{yr}_{kind}_{len(out)}",
            }
            if _oracle_passes_strict_v2(it):
                out.append(it)
        return out

    sum_suffixes = ["U03-P01", "U05-P01", "U06-P01", "U07-P01", "U09-P01", "U09-P02", "U09-P03", "U10-P01"]

    def _worker_twoyr(suf: str) -> list[dict[str, Any]]:
        p1 = by_pid[f"WH-BJ-2023-{suf}"]
        p2 = by_pid[f"WH-BJ-2024-{suf}"]
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T4_TWOYEAR_SUM_PROMPT.format(
                pid1=p1["passage_id"], title1=p1["title"], t1=p1["text"],
                pid2=p2["passage_id"], title2=p2["title"], t2=p2["text"],
            ),
            system_prompt="你是严谨的水利跨年累计求和命题专家，只输出合法 JSON。",
            stage="ext_bj_t4_2yr_sum_v2",
            json_mode=True,
            max_tokens=1800,
        )
        out: list[dict[str, Any]] = []
        for t in _extract_list(resp["parsed"], "tasks"):
            if not isinstance(t, dict):
                continue
            q = str(t.get("question") or "").strip()
            ent = str(t.get("entity") or "").strip()
            u = str(t.get("unit") or "").strip()
            r1, r2 = t.get("p2023") or {}, t.get("p2024") or {}
            v1_s, q1 = str(r1.get("val_str") or "").strip(), str(r1.get("quote") or "").strip()
            v2_s, q2 = str(r2.get("val_str") or "").strip(), str(r2.get("quote") or "").strip()
            if not q.endswith("？") or "2023" not in q or "2024" not in q:
                continue
            if u not in {"亿m³", "万m³", "m³", "mm"}:
                continue
            if suf.startswith("U09") and ("全市" in q or "北京市全市" in q1 or "北京市全市" in q2):
                continue
            if any(bad in q for bad in ("埋深", "漏损率", "处理率", "占比", "面积", "人均", "万元")):
                continue
            if not _same_entity_in_both_quotes(ent, q1, q2):
                continue
            d1 = _quote_and_num_in_passage(q1, v1_s, p1["text"], unit=u)
            d2 = _quote_and_num_in_passage(q2, v2_s, p2["text"], unit=u)
            if d1 is None or d2 is None:
                continue
            if _has_cross_year_shortcut(v1_s, str(abs(d2 - d1)), all_2024_text):
                continue
            tot = d1 + d2
            if not _unit_ok(tot, u, q):
                continue
            it = {
                "question_type": "T4_aggregation",
                "question": q,
                "gold_answer": f"{tot}{u}（2023年{d1}{u} + 2024年{d2}{u}）",
                "gold_num_val": float(tot),
                "gold_unit": u,
                "required_keywords": [],
                "strict_required_keywords": [],
                "gold_passage_ids": [p1["passage_id"], p2["passage_id"]],
                "doc_ids": ["WH-BJ-2023", "WH-BJ-2024"],
                "evidence_quote": f"[{p1['passage_id']}] {q1} || [{p2['passage_id']}] {q2}",
                "_submode": "twoyr_sum",
                "_source_pid": suf,
            }
            if _oracle_passes_strict_v2(it):
                out.append(it)
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker_single, single_targets):
            items.extend(res)
        for res in ex.map(_worker_cross_table, [(2023, "extrema"), (2024, "extrema"), (2023, "sum"), (2024, "sum")]):
            items.extend(res)
        for res in ex.map(_worker_twoyr, sum_suffixes):
            items.extend(res)
    return items


# ---------------------------------------------------------------------------
# T5: Unanswerable / Out-of-Horizon Abstention (target = 10)
# ---------------------------------------------------------------------------
T5_PROMPT = """请阅读下面《{year}年北京市水资源公报》原文切片（章节：{title}），构造 2 道【高迷惑性但整个北京市 2023-2024 年水资源公报语料库中绝对无答案的拒答测试题】：
- 第 1 道必须用方式 A（超界年份陷阱）：针对本切片中的真实具体指标，将年份替换为指定越界年份 **`{oob_year}年`**（严禁提及 2022年/2023年/2024年/1998年/1980年！）；
- 第 2 道必须用方式 C（公报绝不记载的微观财务/价格/能耗/人事指标）：询问北京市当年具体自来水费财政总收入（亿元）、再生水结算单价（元/m³）、污水处理厂电费支出（万元）、水务局在编职工工资总额或设备采购合同金额等。

输出严格 JSON：
{{
  "items": [
    {{
      "subtype": "A_out_of_year|C_unrecorded_metric",
      "question": "...？",
      "reason": "简述为何无答案",
      "must_not_exist_token": "方式A填越界年份如{oob_year}年；方式C填未统计核心词如电费支出"
    }}
  ]
}}

【原文切片（{passage_id}）】
{text}"""


def build_t5(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    full_text = "\n".join(p["text"] for p in passages)
    selected = [p for p in passages if p["unit_id"].endswith(("U02", "U03", "U04", "U05", "U06", "U07", "U08", "U10"))]
    oob_cycle = ["2019", "2020", "2021", "2025"]
    items: list[dict[str, Any]] = []

    def _worker(args: tuple[int, dict[str, Any]]) -> list[dict[str, Any]]:
        idx, p = args
        oob_y = oob_cycle[idx % len(oob_cycle)]
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T5_PROMPT.format(
                year=p["year"], title=p["title"], oob_year=oob_y, passage_id=p["passage_id"], text=p["text"]
            ),
            system_prompt="你是严谨的水利问答防幻觉拒答测试命题专家，只输出合法 JSON。",
            stage="ext_bj_t5_v2",
            json_mode=True,
            max_tokens=1200,
        )
        out: list[dict[str, Any]] = []
        for r in _extract_list(resp["parsed"], "items"):
            if not isinstance(r, dict):
                continue
            q = str(r.get("question") or "").strip()
            sub = str(r.get("subtype") or "")
            reason = str(r.get("reason") or "").strip()
            tok = str(r.get("must_not_exist_token") or "").strip()
            if not q.endswith("？") or not reason:
                continue
            if "A_" in sub:
                if f"{oob_y}年" not in q:
                    continue
                if any(y in q for y in ("2022年", "2023年", "2024年", "1998年", "1980年")):
                    continue
                sub_norm = f"A_out_of_year_{oob_y}"
            elif "C_" in sub:
                if not tok or len(tok) < 2 or tok in full_text:
                    continue
                if any(f"{y}年" in q for y in ("2018", "2019", "2020", "2021", "2025")):
                    continue
                sub_norm = "C_unrecorded_metric"
            else:
                continue
            it = {
                "question_type": "T5_unanswerable",
                "question": q,
                "gold_answer": f"报告未记载：{reason}",
                "gold_num_val": None,
                "gold_unit": "",
                "required_keywords": [],
                "strict_required_keywords": [],
                "gold_passage_ids": [],
                "doc_ids": [p["doc_id"]],
                "evidence_quote": reason,
                "_subtype": sub_norm,
                "_source_pid": p["passage_id"],
            }
            if _oracle_passes_strict_v2(it):
                out.append(it)
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker, enumerate(selected)):
            items.extend(res)
    return items


# ---------------------------------------------------------------------------
# Stratified Deduplication & Balanced Sampling
# ---------------------------------------------------------------------------

def _dedup(cands: list[dict[str, Any]], key_field: str | None = None) -> list[dict[str, Any]]:
    seen_q: set[str] = set()
    seen_k: set[str] = set()
    out: list[dict[str, Any]] = []
    for it in cands:
        qk = re.sub(r"\s+", "", it["question"])
        if qk in seen_q:
            continue
        if key_field and it.get(key_field):
            kv = str(it[key_field])
            if kv in seen_k:
                continue
            seen_k.add(kv)
        seen_q.add(qk)
        out.append(it)
    return out


def _sample_stratified(
    cands: list[dict[str, Any]],
    target_n: int,
    bucket_fn,
    seed: int,
    max_per_source: int = 3,
    quotas: dict[str, int] | None = None,
    dedup_key: str | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cands = list(cands)
    rng.shuffle(cands)
    cands = _dedup(cands, key_field=dedup_key)
    chosen: list[dict[str, Any]] = []
    used_q: set[str] = set()
    src_cnt: collections.Counter[str] = collections.Counter()

    if quotas:
        for bname, qn in quotas.items():
            pool = [c for c in cands if bucket_fn(c) == bname]
            taken = 0
            for c in pool:
                if taken >= qn:
                    break
                qk = re.sub(r"\s+", "", c["question"])
                sp = str(c.get("_source_pid") or c.get("_suffix") or "")
                if qk in used_q or src_cnt[sp] >= max_per_source:
                    continue
                chosen.append(c)
                used_q.add(qk)
                src_cnt[sp] += 1
                taken += 1

    by_b: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for c in cands:
        qk = re.sub(r"\s+", "", c["question"])
        if qk not in used_q:
            by_b[bucket_fn(c)].append(c)

    bkeys = sorted(by_b.keys())
    while len(chosen) < target_n and any(by_b[k] for k in bkeys):
        progressed = False
        for k in bkeys:
            if len(chosen) >= target_n:
                break
            while by_b[k]:
                c = by_b[k].pop(0)
                qk = re.sub(r"\s+", "", c["question"])
                sp = str(c.get("_source_pid") or c.get("_suffix") or "")
                if qk in used_q or src_cnt[sp] >= max_per_source:
                    continue
                chosen.append(c)
                used_q.add(qk)
                src_cnt[sp] += 1
                progressed = True
                break
        if not progressed:
            break

    if len(chosen) < target_n:
        for c in cands:
            if len(chosen) >= target_n:
                break
            qk = re.sub(r"\s+", "", c["question"])
            if qk not in used_q:
                chosen.append(c)
                used_q.add(qk)

    if len(chosen) < target_n:
        raise RuntimeError(f"Insufficient candidates: got {len(chosen)} < target {target_n}")
    return chosen[:target_n]


def _strip_internal(it: dict[str, Any], qid: str) -> dict[str, Any]:
    clean = {k: v for k, v in it.items() if not k.startswith("_")}
    clean["qid"] = qid
    return clean


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    passages = [json.loads(ln) for ln in PASSAGES_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    client = CachedLLMClient()

    print("1) Generating T1 single-hop candidates (v2 strict unit+dynamic QC)...", flush=True)
    c_t1 = build_t1(passages, client)
    print(f"   T1 verified pool: {len(c_t1)}", flush=True)

    print("2) Generating T2 static candidates (v2 unique-quote QC)...", flush=True)
    c_t2 = build_t2(passages, client)
    print(f"   T2 verified pool: {len(c_t2)} (num={sum(1 for x in c_t2 if x['_is_num'])}, desc={sum(1 for x in c_t2 if not x['_is_num'])})", flush=True)

    print("3) Generating T3 non-shortcut cross-year multi-hop candidates (v2 same-entity+unit QC)...", flush=True)
    c_t3 = build_t3(passages, client)
    print(f"   T3 verified pool: {len(c_t3)} {dict(collections.Counter(c['_bucket'] for c in c_t3))}", flush=True)

    print("4) Generating T4 aggregation candidates (v2 single + cross-tbl extrema/sum + 2yr sum)...", flush=True)
    c_t4 = build_t4(passages, client)
    print(f"   T4 verified pool: {len(c_t4)} {dict(collections.Counter(c['_submode'] for c in c_t4))}", flush=True)

    print("5) Generating T5 unanswerable candidates (v2 multi-year OOB + unrecorded metric)...", flush=True)
    c_t5 = build_t5(passages, client)
    print(f"   T5 verified pool: {len(c_t5)} {dict(collections.Counter(c['_subtype'] for c in c_t5))}", flush=True)

    s_t1 = _sample_stratified(c_t1, 15, lambda x: str(x["_year"]), SEED + 11, max_per_source=1, quotas={"2023": 8, "2024": 7})
    s_t2 = _sample_stratified(c_t2, 15, lambda x: "num" if x["_is_num"] else "desc", SEED + 12, max_per_source=3, quotas={"num": 7, "desc": 8}, dedup_key="_quote_key")
    s_t3 = _sample_stratified(
        c_t3, 30, lambda x: x["_bucket"], SEED + 13, max_per_source=4,
        quotas={"prose": 12, "table21": 6, "table31": 12}, dedup_key="_dedup_key",
    )

    def _t4_group(x: dict[str, Any]) -> str:
        sm = x["_submode"]
        if sm.startswith("cross_tbl_sum"):
            return "cross_tbl_sum"
        if sm.startswith("cross_tbl_"):
            return "cross_tbl_ext"
        if sm == "twoyr_sum":
            return "twoyr_sum"
        return "single"

    s_t4 = _sample_stratified(
        c_t4, 30, _t4_group, SEED + 14, max_per_source=3,
        quotas={"cross_tbl_ext": 6, "cross_tbl_sum": 6, "twoyr_sum": 8, "single": 10},
    )
    s_t5 = _sample_stratified(
        c_t5, 10, lambda x: x["_subtype"], SEED + 15, max_per_source=2,
        quotas={"A_out_of_year_2019": 1, "A_out_of_year_2020": 2, "A_out_of_year_2021": 1, "A_out_of_year_2025": 2, "C_unrecorded_metric": 4},
    )

    all_raw = s_t1 + s_t2 + s_t3 + s_t4 + s_t5
    final_items: list[dict[str, Any]] = []
    for idx, it in enumerate(all_raw, 1):
        clean = _strip_internal(it, f"EXT-BJ-{idx:03d}")
        assert _oracle_passes_strict_v2(clean), f"Oracle check failed on {clean['qid']}"
        final_items.append(clean)

    out_path = BENCH_DIR / "hydro_ext_beijing_100.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for it in final_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    manifest = {
        "benchmark_name": "HydroExt-Beijing-100",
        "version": "1.1-audited",
        "author_model": AUTHOR_MODEL,
        "source_isolation": "Built strictly from external_beijing/corpus/passages.jsonl; zero access to EEMV graph/facts/OpenIE",
        "total_count": len(final_items),
        "by_type": dict(collections.Counter(x["question_type"] for x in final_items)),
        "t3_breakdown": dict(collections.Counter(x["_bucket"] for x in s_t3)),
        "t4_breakdown": dict(collections.Counter(x["_submode"] for x in s_t4)),
        "t4_multipassage_count": sum(1 for x in s_t4 if len(x["gold_passage_ids"]) >= 2),
        "t4_extrema_with_label_count": sum(1 for x in s_t4 if len(x["strict_required_keywords"]) > 0),
        "t5_breakdown": dict(collections.Counter(x["_subtype"] for x in s_t5)),
        "raw_verified_pools": {
            "T1": len(c_t1), "T2": len(c_t2), "T3": len(c_t3), "T4": len(c_t4), "T5": len(c_t5),
        },
        "oracle_strict_v2_pass_rate": 1.0,
        "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
    }
    (BENCH_DIR / "benchmark_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== HydroExt-Beijing-100 v1.1 Manifest ===", flush=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
