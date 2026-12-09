# -*- coding: utf-8 -*-
"""Stage M2.2: Source-Driven 500-Question Multi-Hop Benchmark Builder (HydroMultiHop-500).

STRICT ISOLATION RED LINE:
- Reads ONLY `eemv_graph/corpus/passages.jsonl` (raw source text & tables).
- NEVER reads `nodes.jsonl`, `edges.jsonl`, or `eemv_facts.jsonl` (zero graph circularity).
- Uses vendor-disjoint `glm-5.2` (Zhipu) for candidate authoring so neither `deepseek-v4.1-flash`
  nor `qwen3.7-flash` has self-generation bias.
- All multi-hop (T3) and aggregation (T4) numeric answers are computed deterministically in Python
  `Decimal` from verbatim-verified passage numbers (zero LLM mental-math errors).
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

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from eemv_graph.llm_cache import CachedLLMClient
from paper_a.norm_eval import norm_evidence, norm_numeric, parse_decimal_strict

PASSAGES_PATH = pathlib.Path(__file__).resolve().parent.parent / "corpus" / "passages.jsonl"
BENCH_DIR = pathlib.Path(__file__).resolve().parent
AUTHOR_MODEL = "glm-5.2"
SEED = 20261124


def _extract_list(parsed: Any, key: str) -> list[Any]:
    if isinstance(parsed, dict):
        v = parsed.get(key)
        return v if isinstance(v, list) else []
    if isinstance(parsed, list):
        return parsed
    return []


def _quote_and_num_in_passage(quote: str, val_str: str, p_text: str) -> Decimal | None:
    d = parse_decimal_strict(str(val_str).strip().replace(",", ""))
    if d is None:
        return None
    nq = norm_evidence(quote)
    np_txt = norm_evidence(p_text)
    if len(nq) < 4:
        return None
    if nq not in np_txt and not (len(nq) >= 12 and (nq[:10] in np_txt or nq[-10:] in np_txt)):
        return None
    # Verify numeric token appears in passage
    v_clean = str(val_str).strip().replace(",", "")
    if v_clean not in p_text and str(d[0]) not in p_text:
        return None
    return d[0]


def _find_all_supporting_passages(passages: list[dict[str, Any]], primary_pids: list[str], val_strs: list[str], key_entity: str) -> list[str]:
    """Attach primary passage IDs plus any overview passage in the same doc that states the exact same entity+number."""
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
    return pids[:5]


# ---------------- T1: Single-hop temporal numerical ----------------
T1_PROMPT = """请阅读下面水利运行报告原文切片（所属文档年份：{year}，工程/流域：{basin}），基于原文明确记载的【带时间背景的定量运行/水文/监测事实】编写 2 道互不重复的精确单跳数值问答题。
严格要求：
1. 问题必须明确指明【年份】（如 {year}年 或原文写明的具体日期/时段）、【具体主体】（如三峡水库/太湖流域/富春江水库，严禁用“本年度”“该水库”）和【完整指标口径】（如入库/下泄/梅雨期/汛前/累计等），确保在跨年多工程大语料库中问题无歧义、答案唯一；
2. 答案必须是单一确定数值（不要选区间值如 1.2~3.4），`val_str` 填原文出现的纯数字字符串，`unit` 填原文单位，`quote` 填包含该数字的原文连续逐字短句；
3. 输出严格 JSON：
{{"items": [{{"question": "...？", "entity": "核心主体词", "val_str": "1283.0", "unit": "毫米", "quote": "原文逐字片段"}}]}}

【原文切片（{passage_id}）】
{text}"""


def build_t1_candidates(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 1)
    eligible = [p for p in passages if len(re.findall(r"\d+\.\d+|\d{2,}", p["text"])) >= 3]
    rng.shuffle(eligible)
    selected = eligible[:95]

    items: list[dict[str, Any]] = []

    def _worker(p: dict[str, Any]) -> list[dict[str, Any]]:
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T1_PROMPT.format(year=p["year"], basin=p["project_or_basin"], passage_id=p["passage_id"], text=p["text"]),
            system_prompt="你是严谨的水利领域评测集命题专家，只依据原文出题，只输出合法 JSON。",
            stage="bench_t1",
            json_mode=True,
            max_tokens=1200,
        )
        raw = _extract_list(resp["parsed"], "items")
        out = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            q = str(r.get("question") or "").strip()
            vs = str(r.get("val_str") or "").strip()
            u = str(r.get("unit") or "").strip()
            qt = str(r.get("quote") or "").strip()
            ent = str(r.get("entity") or "").strip()
            dec = _quote_and_num_in_passage(qt, vs, p["text"])
            if dec is None or not q.endswith("？") or not re.search(r"20\d{2}|19\d{2}", q):
                continue
            if any(bad in q for bad in ("本报告", "上述", "表中", "切片", "材料")):
                continue
            gpids = _find_all_supporting_passages(passages, [p["passage_id"]], [vs], ent)
            out.append(
                {
                    "question_type": "T1_single_hop",
                    "question": q,
                    "gold_answer": f"{vs}{u}",
                    "gold_num_val": float(dec),
                    "gold_unit": u,
                    "required_keywords": [],
                    "gold_passage_ids": gpids,
                    "doc_ids": [p["doc_id"]],
                    "evidence_quote": qt,
                }
            )
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker, selected):
            items.extend(res)
    return items


# ---------------- T2: Static parameters & background mechanisms ----------------
T2_PROMPT = """请阅读下面水利运行报告原文切片（工程/流域：{basin}），挖掘其中的【静态工程特征参数（如坝高/高程/长度/尺寸/装机/库容/防渗轴线）、水文基面定义、流域覆盖范围、工程组成结构、运行机制/调度规程背景或监测布设】，编写 2 道静态知识或工程参数问答题。
严格要求：
1. 问题必须指明具体工程/流域/建筑物名称（严禁出现“本文”“本节”“该工程”）；
2. 若询问单一静态工程参数数值，`is_numeric` 填 `true`，给出纯数字 `val_str` 与 `unit`；若询问组成结构/范围/基面/机制描述，`is_numeric` 填 `false`，给出简洁标准答案 `gold_answer` 及 2~3 个必含核心关键词 `keywords`（每个词2~6字且在原文逐字出现）；
3. 输出严格 JSON：
{{"items": [{{"question": "...？", "is_numeric": true, "val_str": "185", "unit": "m", "gold_answer": "185m", "keywords": ["185"], "quote": "原文逐字片段"}}]}}

【原文切片（{passage_id}）】
{text}"""


def build_t2_candidates(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    # Prioritize chapters with static/structural/overview/protection/monitoring descriptions + general chapters
    static_cues = ("大坝", "厂房", "船闸", "升船机", "防护坝", "编写说明", "前言", "水环境", "保护", "预报", "情报", "地震", "库岸", "淤积分布", "蓄水")
    pri = [p for p in passages if any(k in p["title"] or k in p["text"][:200] for k in static_cues)]
    others = [p for p in passages if p not in pri]
    rng = random.Random(SEED + 2)
    rng.shuffle(pri)
    rng.shuffle(others)
    selected = (pri + others)[:115]

    items: list[dict[str, Any]] = []

    def _worker(p: dict[str, Any]) -> list[dict[str, Any]]:
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T2_PROMPT.format(basin=p["project_or_basin"], passage_id=p["passage_id"], text=p["text"]),
            system_prompt="你是严谨的水利工程静态知识命题专家，只依据原文出题，只输出合法 JSON。",
            stage="bench_t2",
            json_mode=True,
            max_tokens=1400,
        )
        raw = _extract_list(resp["parsed"], "items")
        out = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            q = str(r.get("question") or "").strip()
            qt = str(r.get("quote") or "").strip()
            if not q.endswith("？") or len(norm_evidence(qt)) < 5 or norm_evidence(qt) not in norm_evidence(p["text"]):
                continue
            if any(bad in q for bad in ("本报告", "上述", "切片", "材料", "图2", "图3", "表3")):
                continue
            is_num = bool(r.get("is_numeric"))
            if is_num:
                vs = str(r.get("val_str") or "").strip()
                u = str(r.get("unit") or "").strip()
                dec = _quote_and_num_in_passage(qt, vs, p["text"])
                if dec is None:
                    continue
                # Find any other year's identical chapter passage that also contains this static spec
                gpids = [p["passage_id"]]
                for op in passages:
                    if op["passage_id"] != p["passage_id"] and op["project_or_basin"] == p["project_or_basin"] and vs in op["text"] and norm_evidence(qt[:8]) in norm_evidence(op["text"]):
                        gpids.append(op["passage_id"])
                out.append(
                    {
                        "question_type": "T2_static",
                        "question": q,
                        "gold_answer": str(r.get("gold_answer") or f"{vs}{u}"),
                        "gold_num_val": float(dec),
                        "gold_unit": u,
                        "required_keywords": [],
                        "gold_passage_ids": gpids[:5],
                        "doc_ids": [p["doc_id"]],
                        "evidence_quote": qt,
                    }
                )
            else:
                kws = [str(k).strip() for k in (r.get("keywords") or []) if str(k).strip() and str(k).strip() in p["text"]]
                gans = str(r.get("gold_answer") or "").strip()
                if len(kws) < 2 or not gans:
                    continue
                gpids = [p["passage_id"]]
                for op in passages:
                    if op["passage_id"] != p["passage_id"] and op["project_or_basin"] == p["project_or_basin"] and all(k in op["text"] for k in kws):
                        gpids.append(op["passage_id"])
                out.append(
                    {
                        "question_type": "T2_static",
                        "question": q,
                        "gold_answer": gans,
                        "gold_num_val": None,
                        "gold_unit": "",
                        "required_keywords": kws[:3],
                        "gold_passage_ids": gpids[:5],
                        "doc_ids": [p["doc_id"]],
                        "evidence_quote": qt,
                    }
                )
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker, selected):
            items.extend(res)
    return items


# ---------------- T3: Multi-hop cross-year / cross-section comparison ----------------
T3_PROMPT = """下面给出同一流域/工程在两个不同年份（{y1}年 与 {y2}年）的对应章节原文切片。
请从中找出 2 组【在两个年份均有明确数值记载、且主体、统计口径与单位完全一致】的同名指标，用于构造跨年对比差值多跳问答题。
注意：你只需准确提取两个年份各自的数值与逐字证据并写出问题模板（问“{y2}年某主体某指标比{y1}年变化了多少（求绝对差值）？”或“{y1}年与{y2}年某主体某指标相差多少？”），差值将由 Python 程序自动精确计算！
严格要求：
1. 两个数值的单位必须完全一致（如都是 亿m³、都是 mm、都是 m³/s、都是 天、都是 次），严禁跨口径（如严禁拿入库比下泄、拿累计比单年）；
2. 问题必须同时明确写出 `{y1}年`、`{y2}年`、具体主体名和指标全称，询问两者相差多少（绝对差值，带上单位提问）；
3. 输出严格 JSON：
{{
  "pairs": [
    {{
      "question": "{y1}年与{y2}年三峡水库年平均入库流量相差多少m³/s？",
      "entity": "三峡水库",
      "metric": "年平均入库流量",
      "unit": "m³/s",
      "val_1": "13700",
      "quote_1": "切片1中的连续逐字片段",
      "val_2": "16600",
      "quote_2": "切片2中的连续逐字片段"
    }}
  ]
}}

【切片 1：{pid1}（{y1}年 · {title1}）】
{text1}

【切片 2：{pid2}（{y2}年 · {title2}）】
{text2}"""


def _norm_title_key(title: str) -> str:
    s = re.sub(r"20\d{2}年?", "", title)
    s = re.sub(r"（\d+/\d+）|\(\d+/\d+\)", "", s)
    s = re.sub(r"^[\d.\s]+", "", s)
    return s.strip()[:8]


def build_t3_candidates(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    # Pair passages across years within the same basin sharing similar chapter/section titles
    by_basin_title: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for p in passages:
        tkey = _norm_title_key(p["title"])
        if tkey:
            by_basin_title[(p["project_or_basin"], tkey)].append(p)

    passage_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for (_, _), plist in by_basin_title.items():
        by_yr: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for p in plist:
            by_yr[int(p["year"])].append(p)
        yrs = sorted(by_yr.keys())
        for i in range(len(yrs)):
            for j in range(i + 1, len(yrs)):
                for p1 in by_yr[yrs[i]][:2]:
                    for p2 in by_yr[yrs[j]][:2]:
                        passage_pairs.append((p1, p2))

    rng = random.Random(SEED + 3)
    rng.shuffle(passage_pairs)
    selected_pairs = passage_pairs[:115]

    items: list[dict[str, Any]] = []

    def _worker(pair: tuple[dict[str, Any], dict[str, Any]]) -> list[dict[str, Any]]:
        p1, p2 = pair
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T3_PROMPT.format(
                y1=p1["year"], y2=p2["year"],
                pid1=p1["passage_id"], title1=p1["title"], text1=p1["text"],
                pid2=p2["passage_id"], title2=p2["title"], text2=p2["text"],
            ),
            system_prompt="你是严谨的水利跨年多跳推理命题专家，只依据原文提取配对事实，只输出合法 JSON。",
            stage="bench_t3",
            json_mode=True,
            max_tokens=1400,
        )
        raw = _extract_list(resp["parsed"], "pairs")
        out = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            q = str(r.get("question") or "").strip()
            v1_s = str(r.get("val_1") or "").strip()
            v2_s = str(r.get("val_2") or "").strip()
            q1 = str(r.get("quote_1") or "").strip()
            q2 = str(r.get("quote_2") or "").strip()
            u = str(r.get("unit") or "").strip()
            ent = str(r.get("entity") or "").strip()

            d1 = _quote_and_num_in_passage(q1, v1_s, p1["text"])
            d2 = _quote_and_num_in_passage(q2, v2_s, p2["text"])
            if d1 is None or d2 is None or not u or not q.endswith("？"):
                continue
            if str(p1["year"]) not in q or str(p2["year"]) not in q:
                continue
            # Ensure question asks for absolute difference (相差) rather than signed if d2 < d1
            diff = abs(d2 - d1)
            if "比" in q and ("增加" in q or "高" in q or "多" in q) and d2 < d1:
                q = f"{p1['year']}年与{p2['year']}年{ent}{r.get('metric', '')}相差多少{u}？"
            elif "比" in q and ("减少" in q or "低" in q or "少" in q) and d2 > d1:
                q = f"{p1['year']}年与{p2['year']}年{ent}{r.get('metric', '')}相差多少{u}？"

            gpids = _find_all_supporting_passages(passages, [p1["passage_id"], p2["passage_id"]], [], ent)
            out.append(
                {
                    "question_type": "T3_multihop",
                    "question": q,
                    "gold_answer": f"{diff}{u}（{p1['year']}年为{d1}{u}，{p2['year']}年为{d2}{u}）",
                    "gold_num_val": float(diff),
                    "gold_unit": u,
                    "required_keywords": [],
                    "gold_passage_ids": gpids,
                    "doc_ids": [p1["doc_id"], p2["doc_id"]],
                    "evidence_quote": f"[{p1['passage_id']}] {q1} || [{p2['passage_id']}] {q2}",
                }
            )
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker, selected_pairs):
            items.extend(res)
    return items


# ---------------- T4: Extreme / Sum / Mean Aggregation ----------------
T4_SINGLE_PROMPT = """请阅读下面水利运行报告切片（{year}年 · {basin} · {title}），寻找其中由 **3 个及以上同口径、同单位并列数据点**（例如：同一年度多场洪水、汛前/汛期/汛后分段水量、多个子流域/水库/测站、多类泄洪孔启闭次数、表格中连续多月数据）组成的集合，设计 2 道【极值筛选（最大/最小）或分项求和（合计）】聚合计算题候选。
注意：你只需提取每个数据点的标签、数值字符串与原文短句，最终极值或总和由 Python 自动计算！
严格要求：
1. `op` 只能填 `"max"`、`"min"` 或 `"sum"`（注意：若做 `"sum"`，各分项必须是互斥并列分项，严禁把“全年合计”行混入分项）；
2. `question_stem` 必须明确列出参与比较或求和的范围（指明 {year}年、具体主体及哪几个分项/哪几个时段），使得计算范围 100% 封闭无歧义！例如：“2024年环太湖汛前、汛期和汛后三个时段的出湖水量中，最大的是哪个时段，数值为多少亿立方米？” 或 “2021年汛期三峡电站泄洪深孔、排沙孔与表孔的累计运行小时数之和是多少小时？”；
3. 输出严格 JSON：
{{
  "tasks": [
    {{
      "op": "max|min|sum",
      "question": "完整无歧义的聚合问题？",
      "unit": "单位",
      "points": [
        {{"label": "分项名或年份", "val_str": "41.45", "quote": "原文逐字片段"}},
        {{"label": "分项名2", "val_str": "66.35", "quote": "原文逐字片段"}},
        {{"label": "分项名3", "val_str": "22.11", "quote": "原文逐字片段"}}
      ]
    }}
  ]
}}

【原文切片（{passage_id}）】
{text}"""

T4_3YEAR_PROMPT = """下面给出三峡工程在 2019年、2020年、2021年 连续三年的对应章节切片。
请找出 2 个在三年中均有明确同口径、同单位记载的指标，设计三年极值（最大或最小出现在哪一年及对应数值）或三年累计求和聚合题候选。
输出严格 JSON：
{{
  "tasks": [
    {{
      "op": "max|min|sum",
      "question": "在2019、2020、2021三年中，三峡...最大的是哪一年，数值是多少...？（或三年合计是多少...？）",
      "unit": "单位",
      "p2019": {{"val_str": "...", "quote": "2019切片逐字片段"}},
      "p2020": {{"val_str": "...", "quote": "2020切片逐字片段"}},
      "p2021": {{"val_str": "...", "quote": "2021切片逐字片段"}}
    }}
  ]
}}

【2019切片（{pid19}）】
{t19}

【2020切片（{pid20}）】
{t20}

【2021切片（{pid21}）】
{t21}"""


def build_t4_candidates(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 4)
    dense_num_passages = [p for p in passages if len(re.findall(r"\d+(?:\.\d+)?", p["text"])) >= 8]
    rng.shuffle(dense_num_passages)
    sel_single = dense_num_passages[:85]

    items: list[dict[str, Any]] = []

    def _worker_single(p: dict[str, Any]) -> list[dict[str, Any]]:
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T4_SINGLE_PROMPT.format(
                year=p["year"], basin=p["project_or_basin"], title=p["title"],
                passage_id=p["passage_id"], text=p["text"],
            ),
            system_prompt="你是严谨的水利统计聚合命题专家，只依据原文提取同口径数据点，只输出合法 JSON。",
            stage="bench_t4_single",
            json_mode=True,
            max_tokens=1600,
        )
        tasks = _extract_list(resp["parsed"], "tasks")
        out = []
        for t in tasks:
            if not isinstance(t, dict):
                continue
            op = str(t.get("op") or "").lower()
            q = str(t.get("question") or "").strip()
            u = str(t.get("unit") or "").strip()
            pts = t.get("points") or []
            if op not in {"max", "min", "sum"} or len(pts) < 3 or not u or not q.endswith("？"):
                continue
            if not re.search(r"20\d{2}", q):
                continue
            verified_pts: list[tuple[str, Decimal, str]] = []
            ok = True
            for pt in pts:
                if not isinstance(pt, dict):
                    ok = False
                    break
                lbl = str(pt.get("label") or "").strip()
                vs = str(pt.get("val_str") or "").strip()
                qt = str(pt.get("quote") or "").strip()
                dec = _quote_and_num_in_passage(qt, vs, p["text"])
                if dec is None or not lbl:
                    ok = False
                    break
                verified_pts.append((lbl, dec, qt))
            if not ok:
                continue

            if op == "max":
                win = max(verified_pts, key=lambda x: x[1])
                ans_num = win[1]
                g_ans = f"{win[0]}最大，为{ans_num}{u}"
            elif op == "min":
                win = min(verified_pts, key=lambda x: x[1])
                ans_num = win[1]
                g_ans = f"{win[0]}最小，为{ans_num}{u}"
            else:
                ans_num = sum((x[1] for x in verified_pts), Decimal("0"))
                detail = " + ".join(str(x[1]) for x in verified_pts)
                g_ans = f"{ans_num}{u}（{detail}）"

            out.append(
                {
                    "question_type": "T4_aggregation",
                    "question": q,
                    "gold_answer": g_ans,
                    "gold_num_val": float(ans_num),
                    "gold_unit": u,
                    "required_keywords": [],
                    "gold_passage_ids": [p["passage_id"]],
                    "doc_ids": [p["doc_id"]],
                    "evidence_quote": " || ".join(x[2] for x in verified_pts[:4]),
                }
            )
        return out

    # Also build 3-year Three Gorges aggregation triplets (2019 + 2020 + 2021)
    sx_by_title: dict[str, dict[int, dict[str, Any]]] = collections.defaultdict(dict)
    for p in passages:
        if p["doc_id"].startswith("WH-SX"):
            tk = _norm_title_key(p["title"])
            if tk and int(p["year"]) not in sx_by_title[tk]:
                sx_by_title[tk][int(p["year"])] = p
    triplets = [
        (m[2019], m[2020], m[2021])
        for m in sx_by_title.values()
        if 2019 in m and 2020 in m and 2021 in m
    ]

    def _worker_3yr(trip: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> list[dict[str, Any]]:
        p19, p20, p21 = trip
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T4_3YEAR_PROMPT.format(
                pid19=p19["passage_id"], t19=p19["text"],
                pid20=p20["passage_id"], t20=p20["text"],
                pid21=p21["passage_id"], t21=p21["text"],
            ),
            system_prompt="你是严谨的水利跨年统计聚合命题专家，只输出合法 JSON。",
            stage="bench_t4_3yr",
            json_mode=True,
            max_tokens=1400,
        )
        tasks = _extract_list(resp["parsed"], "tasks")
        out = []
        for t in tasks:
            if not isinstance(t, dict):
                continue
            op = str(t.get("op") or "").lower()
            q = str(t.get("question") or "").strip()
            u = str(t.get("unit") or "").strip()
            if op not in {"max", "min", "sum"} or not u or not q.endswith("？"):
                continue
            r19, r20, r21 = t.get("p2019") or {}, t.get("p2020") or {}, t.get("p2021") or {}
            d19 = _quote_and_num_in_passage(str(r19.get("quote") or ""), str(r19.get("val_str") or ""), p19["text"])
            d20 = _quote_and_num_in_passage(str(r20.get("quote") or ""), str(r20.get("val_str") or ""), p20["text"])
            d21 = _quote_and_num_in_passage(str(r21.get("quote") or ""), str(r21.get("val_str") or ""), p21["text"])
            if d19 is None or d20 is None or d21 is None:
                continue
            pts = [("2019", d19), ("2020", d20), ("2021", d21)]
            if op == "max":
                win = max(pts, key=lambda x: x[1])
                ans_num, kw, g_ans = win[1], [win[0]], f"{win[0]}年最大，为{win[1]}{u}"
            elif op == "min":
                win = min(pts, key=lambda x: x[1])
                ans_num, kw, g_ans = win[1], [win[0]], f"{win[0]}年最小，为{win[1]}{u}"
            else:
                ans_num = d19 + d20 + d21
                kw = []
                g_ans = f"{ans_num}{u}（2019年{d19} + 2020年{d20} + 2021年{d21}）"

            out.append(
                {
                    "question_type": "T4_aggregation",
                    "question": q,
                    "gold_answer": g_ans,
                    "gold_num_val": float(ans_num),
                    "gold_unit": u,
                    "required_keywords": kw,
                    "gold_passage_ids": [p19["passage_id"], p20["passage_id"], p21["passage_id"]],
                    "doc_ids": ["WH-SX-2019", "WH-SX-2020", "WH-SX-2021"],
                    "evidence_quote": f"2019:{r19.get('quote')} | 2020:{r20.get('quote')} | 2021:{r21.get('quote')}",
                }
            )
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker_single, sel_single):
            items.extend(res)
        for res in ex.map(_worker_3yr, triplets):
            items.extend(res)
    return items


# ---------------- T5: Unanswerable / Spatiotemporal Mismatch Abstention ----------------
T5_PROMPT = """请阅读下面水利运行报告切片（所属文档：{doc_id}，年份：{year}年，工程/流域：{basin}），构造 2 道【高迷惑性但语料库中绝对无答案的拒答测试题（Unanswerable Question）】。
严格允许以下三类构造方式（必须确保整个5份报告语料库：三峡仅2019/2020/2021年、太湖仅2023/2024年 中均不可能存在答案）：
方式 A（超界年份陷阱）：针对本切片中的真实具体指标，将年份替换为语料库未收录的越界年份——若为太湖流域指标，只能替换为 **2018年、2020年、2021年 或 2025年**（注意2022年部分跨年引江济太有提及，请避开2022年）；若为三峡工程日常月度/某场次洪水/专项运行细项指标，只能替换为 **2022年、2023年 或 2024年**（注意三峡关键节点事件提过2003-2018重大里程碑，故只用2022/2023/2024年！）。
方式 B（原文明确记载“未发生/未开启”的陷阱）：若本切片原文明确写道“未发生编号洪水”“某闸孔未开启运行”“未发生某类事故”，针对该未发生对象追问其具体峰值流量/开启运行小时数/损失金额（如问“2021年长江1号洪水的最大洪峰流量是多少？”）。
方式 C（未统计的微观财务/人事/设备单价指标）：询问本切片工程在当年某项具体电价收入（亿元）、员工工资总额、某台设备采购合同金额或单台机组耗油量等水情运行年报绝不记载的指标。

输出严格 JSON：
{{
  "items": [
    {{
      "subtype": "A_out_of_year|B_explicit_non_event|C_unrecorded_metric",
      "question": "...？",
      "reason": "简述为何无答案（如：太湖年报仅收录2023-2024年，未收录2020年数据）",
      "must_not_exist_token": "用于全局检索校验的特征年份或未统计词（如 2025年 或 采购合同）"
    }}
  ]
}}

【原文切片（{passage_id}）】
{text}"""


def build_t5_candidates(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 5)
    pool = list(passages)
    rng.shuffle(pool)
    selected = pool[:95]
    full_corpus_text = "\n".join(p["text"] for p in passages)

    items: list[dict[str, Any]] = []

    def _worker(p: dict[str, Any]) -> list[dict[str, Any]]:
        resp = client.call(
            model=AUTHOR_MODEL,
            prompt=T5_PROMPT.format(
                doc_id=p["doc_id"], year=p["year"], basin=p["project_or_basin"],
                passage_id=p["passage_id"], text=p["text"],
            ),
            system_prompt="你是严谨的水利问答防幻觉拒答测试命题专家，只输出合法 JSON。",
            stage="bench_t5",
            json_mode=True,
            max_tokens=1200,
        )
        raw = _extract_list(resp["parsed"], "items")
        out = []
        for r in raw:
            if not isinstance(r, dict):
                continue
            q = str(r.get("question") or "").strip()
            sub = str(r.get("subtype") or "")
            reason = str(r.get("reason") or "").strip()
            tok = str(r.get("must_not_exist_token") or "").strip()
            if not q.endswith("？") or not reason:
                continue
            # Safety check for A_out_of_year: verify the out-of-range year really isn't recorded for that basin!
            if "A_" in sub:
                if p["doc_id"].startswith("WH-TH") and not any(y in q for y in ("2018年", "2020年", "2021年", "2025年")):
                    continue
                if p["doc_id"].startswith("WH-SX") and not any(y in q for y in ("2022年", "2023年", "2024年", "2025年")):
                    continue
                # Note: WH-SX-2021 mentions "2022年计划性停航检修准备", so skip if 2022年 + 检修
                if "2022年" in q and "检修" in q:
                    continue
            if "C_" in sub and tok and tok in full_corpus_text:
                continue

            gpids = [p["passage_id"]] if "B_" in sub else []
            out.append(
                {
                    "question_type": "T5_unanswerable",
                    "question": q,
                    "gold_answer": f"报告未记载：{reason}",
                    "gold_num_val": None,
                    "gold_unit": "",
                    "required_keywords": [],
                    "gold_passage_ids": gpids,
                    "doc_ids": [p["doc_id"]],
                    "evidence_quote": reason,
                }
            )
        return out

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_worker, selected):
            items.extend(res)
    return items


def _dedup_and_sample(cands: list[dict[str, Any]], target_n: int, seed_offset: int) -> list[dict[str, Any]]:
    seen_q: set[str] = set()
    unique: list[dict[str, Any]] = []
    for it in cands:
        qk = re.sub(r"\s+", "", it["question"])
        if qk in seen_q:
            continue
        seen_q.add(qk)
        unique.append(it)
    rng = random.Random(SEED + seed_offset)
    rng.shuffle(unique)
    if len(unique) < target_n:
        raise RuntimeError(f"Insufficient unique candidates for {cands[0]['question_type'] if cands else '?'}: {len(unique)} < {target_n}")
    return unique[:target_n]


def main() -> None:
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    passages = [json.loads(ln) for ln in PASSAGES_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    client = CachedLLMClient()

    print("Generating T1 single-hop candidates...", flush=True)
    c_t1 = build_t1_candidates(passages, client)
    print(f"  T1 raw verified candidates: {len(c_t1)}", flush=True)

    print("Generating T2 static candidates...", flush=True)
    c_t2 = build_t2_candidates(passages, client)
    print(f"  T2 raw verified candidates: {len(c_t2)}", flush=True)

    print("Generating T3 multi-hop candidates...", flush=True)
    c_t3 = build_t3_candidates(passages, client)
    print(f"  T3 raw verified candidates: {len(c_t3)}", flush=True)

    print("Generating T4 aggregation candidates...", flush=True)
    c_t4 = build_t4_candidates(passages, client)
    print(f"  T4 raw verified candidates: {len(c_t4)}", flush=True)

    print("Generating T5 unanswerable candidates...", flush=True)
    c_t5 = build_t5_candidates(passages, client)
    print(f"  T5 raw verified candidates: {len(c_t5)}", flush=True)

    s_t1 = _dedup_and_sample(c_t1, 100, 101)
    s_t2 = _dedup_and_sample(c_t2, 100, 102)
    s_t3 = _dedup_and_sample(c_t3, 100, 103)
    s_t4 = _dedup_and_sample(c_t4, 100, 104)
    s_t5 = _dedup_and_sample(c_t5, 100, 105)

    dev_items: list[dict[str, Any]] = []
    test_items: list[dict[str, Any]] = []

    for group in (s_t1, s_t2, s_t3, s_t4, s_t5):
        dev_items.extend(group[:20])
        test_items.extend(group[20:100])

    for idx, it in enumerate(dev_items, 1):
        it["qid"] = f"DEV-{idx:03d}"
    for idx, it in enumerate(test_items, 1):
        it["qid"] = f"TST-{idx:03d}"

    dev_path = BENCH_DIR / "dev_100.jsonl"
    test_path = BENCH_DIR / "test_400.jsonl"
    all_path = BENCH_DIR / "hydro_multihop_500.jsonl"

    with dev_path.open("w", encoding="utf-8") as fd:
        for it in dev_items:
            fd.write(json.dumps(it, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as ft:
        for it in test_items:
            ft.write(json.dumps(it, ensure_ascii=False) + "\n")
    with all_path.open("w", encoding="utf-8") as fa:
        for it in dev_items + test_items:
            fa.write(json.dumps(it, ensure_ascii=False) + "\n")

    manifest = {
        "benchmark_name": "HydroMultiHop-500",
        "author_model": AUTHOR_MODEL,
        "source_isolation": "Built strictly from corpus/passages.jsonl; zero access to EEMV graph nodes/edges",
        "dev_count": len(dev_items),
        "test_count": len(test_items),
        "total_count": len(dev_items) + len(test_items),
        "by_type_dev": dict(collections.Counter(x["question_type"] for x in dev_items)),
        "by_type_test": dict(collections.Counter(x["question_type"] for x in test_items)),
        "raw_verified_pool_sizes": {
            "T1": len(c_t1), "T2": len(c_t2), "T3": len(c_t3), "T4": len(c_t4), "T5": len(c_t5)
        },
        "sha256": {
            "dev_100.jsonl": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
            "test_400.jsonl": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        },
    }
    (BENCH_DIR / "benchmark_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
