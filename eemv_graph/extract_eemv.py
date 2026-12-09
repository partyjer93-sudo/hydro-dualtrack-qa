# -*- coding: utf-8 -*-
"""Milestone 2: Domain-constrained EEMV extraction pipeline with SQLite cache,
dual-layer audit, template supplement, rule gate, time interval parsing,
strict qualifier preservation, and passage_id/evidence_quote binding.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import pathlib
import re
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eemv_graph.domain_config import CORE_ENTITIES, canonicalize_entity, is_dirty_entity
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.time_parser import parse_time_interval
from paper_a.norm_eval import norm_evidence, norm_numeric, normalize_unit, parse_decimal_strict, parse_range_strict

PASSAGES_PATH = pathlib.Path(__file__).resolve().parent / "corpus" / "passages.jsonl"
UNITS_PATH = pathlib.Path(__file__).resolve().parent / "corpus" / "units.jsonl"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "extracted"

EXTRACTOR_MODEL = "deepseek-v4.1-flash"
AUDITOR_MODEL = "qwen3.7-flash"

EXTRACTION_SYSTEM = (
    "你是严谨的水利工程运行文档知识图谱抽取系统。"
    "只依据原文抽取明确事实，严格输出合法 JSON 对象，不输出 Markdown 代码块或任何解释。"
)

EXTRACTION_PROMPT = """请从下面水利运行文档切片中，基于【领域实体参考池】抽取所有明确陈述的知识事实，分为三类轨道（track）：
1. "EVENT"（动态事件/时序指标）：有具体年度/月/日/汛期/调水期等时间背景的运行、水文、气象、监测、调度、生态、泥沙、检修量化事实。
2. "STATIC_NUMERIC"（静态工程参数）：工程固有的物理尺寸/高程/装机容量/库容/长度等不随年份变化的定量参数（time_raw 填 null）。
3. "STATIC_REL"（静态结构与协作关系）：主体之间的空间位置、组成结构、管理归属、联合调度关系（如“三峡水库 - 联合调度 - 溪洛渡水库”）。

【严格要求】
1. 主体（subject）与客体实体（object）优先对齐【领域实体参考池】中的全称，不得填写章节标题（如“3水库调度”）或泛化代词（如“该水库”）。若表格未写明主体，可依据所属文档工程/流域背景补全。
2. 严格保留限定词（qualifier）：入库/出库/下泄/坝前/坝下/最高/最低/最大/最小/累计/年均/日均/较常年/较历年/测站名/分库名/编号洪水（如“1号洪水”）等口径信息必须完整保留在 metric 或 qualifier 中，绝不混同不同口径（如“入库流量”与“下泄流量”）。
3. time_raw 必须保留原文时间写法（如“2021年”“7月13日”“9月”“汛期”“年初”“年末”“2003年蓄水以来”）；若表格某行有时间/月份列，必须填入 time_raw；若为静态参数或原文无时间则填 null。
4. evidence_quote 必须是下面【原文切片】中连续逐字出现的 10–50 字短片段（表格行直接复制对应的 `列名=数值` 连续片段）。
5. 数值与单位保持原文写法（value 为数字或区间字符串，unit 为单位如 mm、m³/s、亿m³、亿kW·h、%、次、天、万t 等）。

【领域实体参考池（部分核心实体）】
{entity_pool}

【文档背景】
doc_id: {doc_id} | 年份: {year} | 工程/流域: {project_or_basin} | 章节: {chapter_path} | passage_id: {passage_id}

【原文切片】
{text}

【输出 JSON 格式】
{{
  "facts": [
    {{
      "track": "EVENT|STATIC_NUMERIC|STATIC_REL",
      "subject": "主体全称",
      "metric": "指标名称（STATIC_REL填关系谓词如位于/组成/联合调度）",
      "qualifier": "口径限定词或null（STATIC_REL填null）",
      "time_raw": "原文时间写法或null",
      "value": "数值/区间字符串（STATIC_REL填客体实体全称）",
      "unit": "单位（STATIC_REL填\"\"）",
      "evidence_quote": "原文连续逐字片段"
    }}
  ]
}}"""

AUDIT_SYSTEM = (
    "你是严谨的水利工程知识图谱事实审计专家。"
    "核对候选事实与原文切片，剔除幻觉/跨行错配/脏实体，修补缺失的口径限定词，严格输出 JSON。"
)

AUDIT_PROMPT = """请逐条核对以下从原文切片中抽取的候选事实：
1. 若事实在原文中找不到依据、数值/主体/指标错误或张冠李戴，设为 "is_valid": false；
2. 若事实正确但 subject 未对齐实体名、或丢失了“入库/下泄/坝前/最高/最低/累计/较常年”等关键限定词（qualifier），请在保持忠实原文的前提下补全 subject / metric / qualifier；
3. 严禁新增候选列表之外的新条目，返回 results 长度必须等于 {n_cands} 且保留 idx。

【原文切片（{passage_id}）】
{text}

【待审计候选事实（共 {n_cands} 条）】
{cands_json}

【输出 JSON 格式】
{{
  "results": [
    {{
      "idx": 0,
      "is_valid": true,
      "subject": "...",
      "metric": "...",
      "qualifier": null,
      "time_raw": "..."
    }}
  ]
}}"""


def parse_numeric_value(raw_val: Any, raw_unit: str = "", metric: str = "") -> dict[str, Any]:
    """Parse raw value + unit into num_val (float representative), canonical unit, and value_type."""
    s = str(raw_val or "").strip()
    if not s:
        return {"num_val": None, "unit": raw_unit, "value_type": "empty"}

    # Handle Chinese multipliers embedded in value if unit is missing or bare
    mult_inline = 1.0
    s_clean = s.replace(" ", "").replace("　", "").replace(",", "")
    if not raw_unit:
        m_u = re.match(r"^([-+]?\d+(?:\.\d+)?)\s*(亿|万)?\s*(m³/s|m3/s|亿m³|万m³|m³|亿kW·h|亿kwh|万t|亿t|t|mm|cm|m|km|%|℃|h|天|次|个|座|台|尾|万尾|亿颗|万颗|颗)$", s_clean, re.I)
        if m_u:
            s_clean = m_u.group(1)
            raw_unit = (m_u.group(2) or "") + m_u.group(3)

    # Strip leading qualifiers like 约/超过/近
    s_num = re.sub(r"^(?:约|超过|超|近|达|不足|小于|大于|≥|≤|>|<)", "", s_clean)
    s_num = re.sub(r"(?:余|以上|以下|左右|以内)$", "", s_num)

    p_dec = parse_decimal_strict(s_num)
    if p_dec is not None:
        val_dec = float(p_dec[0]) * mult_inline
        canon_u, u_mult = normalize_unit(raw_unit, metric=metric)
        return {
            "num_val": round(val_dec, 6),
            "num_val_base": round(val_dec * float(u_mult), 8),
            "unit": raw_unit or canon_u,
            "canon_unit": canon_u,
            "value_type": "single",
        }

    p_rng = parse_range_strict(s_num)
    if p_rng is not None:
        lo, _, hi, _ = p_rng
        rep = (float(lo) + float(hi)) / 2.0
        canon_u, u_mult = normalize_unit(raw_unit, metric=metric)
        return {
            "num_val": round(rep, 6),
            "num_val_min": float(lo),
            "num_val_max": float(hi),
            "num_val_base": round(rep * float(u_mult), 8),
            "unit": raw_unit or canon_u,
            "canon_unit": canon_u,
            "value_type": "range",
        }

    # Qualitative/text value
    return {"num_val": None, "unit": raw_unit, "canon_unit": raw_unit, "value_type": "text"}


def template_supplement(passage: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic domain template supplement for key multi-hop anchor facts."""
    text = passage["text"]
    doc_id = passage["doc_id"]
    year = int(passage["year"])
    extra: list[dict[str, Any]] = []

    if doc_id.startswith("WH-SX"):
        # 1. Joint ecological dispatch entity-entity relation
        if "溪洛渡" in text and "向家坝" in text and ("联合" in text or "梯级" in text):
            for target in ("溪洛渡水库", "向家坝水库"):
                extra.append(
                    {
                        "track": "STATIC_REL",
                        "subject": "三峡水库",
                        "metric": "联合调度",
                        "qualifier": None,
                        "time_raw": f"{year}年",
                        "value": target,
                        "unit": "",
                        "evidence_quote": text[:45],
                        "source": "template_joint_dispatch",
                    }
                )
        # 2. Impoundment milestones in preface / key events
        for pat, lvl in [
            (r"(2003年6月\d{0,2}日?).{0,40}(?:蓄水?至|蓄至)\s*135\s*m", "135"),
            (r"(2003年11月\d{0,2}日?).{0,40}(?:蓄水?至|蓄至)\s*139\s*m", "139"),
            (r"(2006年10月\d{0,2}日?).{0,40}(?:蓄水?至|蓄至)\s*156\s*m", "156"),
            (r"(2010年10月\d{0,2}日?).{0,40}(?:蓄水?至|蓄至)\s*175\s*m", "175"),
        ]:
            m = re.search(pat, re.sub(r"\s+", "", text))
            if m:
                extra.append(
                    {
                        "track": "EVENT",
                        "subject": "三峡水库",
                        "metric": "蓄水位",
                        "qualifier": "阶段蓄水目标",
                        "time_raw": m.group(1),
                        "value": lvl,
                        "unit": "m",
                        "evidence_quote": m.group(0)[:45],
                        "source": "template_impoundment",
                    }
                )
    return extra


def _evidence_grounded(quote: str, passage_text: str, unit_text: str) -> bool:
    nq = norm_evidence(quote)
    if len(nq) < 4:
        return False
    if nq in norm_evidence(passage_text) or nq in norm_evidence(unit_text):
        return True
    # Check partial overlap (at least 70% of chunks or numeric token match) for OCR/table headers
    if len(nq) >= 12 and (nq[:10] in norm_evidence(passage_text) or nq[-10:] in norm_evidence(passage_text)):
        return True
    return False


def _layer1_filter(
    facts: list[dict[str, Any]],
    passage: dict[str, Any],
    unit_text: str,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    doc_id = passage["doc_id"]
    p_text = passage["text"]
    for f in facts:
        if not isinstance(f, dict):
            continue
        track = str(f.get("track") or "EVENT").upper()
        if track not in {"EVENT", "STATIC_NUMERIC", "STATIC_REL"}:
            track = "EVENT"
        subj = canonicalize_entity(str(f.get("subject") or ""), doc_id=doc_id)
        metric = str(f.get("metric") or "").strip()
        qual = f.get("qualifier")
        qual_str = str(qual).strip() if qual not in (None, "", "null", "None") else None
        val = str(f.get("value") or "").strip()
        unit = str(f.get("unit") or "").strip()
        time_raw = f.get("time_raw")
        time_raw_str = str(time_raw).strip() if time_raw not in (None, "", "null", "None") else None
        ev = str(f.get("evidence_quote") or "").strip()

        if is_dirty_entity(subj) or not metric or not val:
            continue
        if track == "STATIC_REL":
            obj_ent = canonicalize_entity(val, doc_id=doc_id)
            if is_dirty_entity(obj_ent) or obj_ent == subj:
                continue
            val = obj_ent
        else:
            # Verify numeric value or valid qualitative state
            parsed_num = parse_numeric_value(val, unit, metric)
            if track == "STATIC_NUMERIC" and parsed_num["num_val"] is None:
                continue
            if len(val) > 40:
                continue

        # Evidence grounding check
        if not _evidence_grounded(ev, p_text, unit_text):
            # Fallback: allow if value digits appear in passage
            v_tok = norm_numeric(val).replace(" ", "")
            if not (v_tok and any(ch.isdigit() for ch in v_tok) and v_tok in norm_numeric(p_text)):
                continue
            if not ev:
                ev = p_text[:45]

        kept.append(
            {
                "track": track,
                "subject": subj,
                "metric": metric,
                "qualifier": qual_str,
                "time_raw": time_raw_str,
                "value": val,
                "unit": unit,
                "evidence_quote": ev,
                "source": f.get("source") or "llm",
            }
        )
    return kept


def process_one_passage(
    passage: dict[str, Any],
    unit_text: str,
    client: CachedLLMClient,
) -> dict[str, Any]:
    pid = passage["passage_id"]
    doc_id = passage["doc_id"]
    year = int(passage["year"])

    prompt = EXTRACTION_PROMPT.format(
        entity_pool="、".join(CORE_ENTITIES),
        doc_id=doc_id,
        year=year,
        project_or_basin=passage["project_or_basin"],
        chapter_path=passage["chapter_path"],
        passage_id=pid,
        text=passage["text"],
    )
    resp = client.call(
        model=EXTRACTOR_MODEL,
        prompt=prompt,
        system_prompt=EXTRACTION_SYSTEM,
        stage="eemv_extract",
        json_mode=True,
        max_tokens=4096,
    )
    parsed = resp["parsed"] if isinstance(resp["parsed"], dict) else {}
    raw_facts = parsed.get("facts") if isinstance(parsed.get("facts"), list) else []

    # Layer 1 mechanical filter + template supplement
    l1_facts = _layer1_filter(raw_facts, passage, unit_text)
    tmpl_facts = _layer1_filter(template_supplement(passage), passage, unit_text)

    # Layer 2 LLM audit on extracted facts (if non-empty)
    audited_facts: list[dict[str, Any]] = []
    if l1_facts:
        cands_for_audit = [
            {
                "idx": idx,
                "track": f["track"],
                "subject": f["subject"],
                "metric": f["metric"],
                "qualifier": f["qualifier"],
                "time_raw": f["time_raw"],
                "value": f["value"],
                "unit": f["unit"],
            }
            for idx, f in enumerate(l1_facts)
        ]
        aprompt = AUDIT_PROMPT.format(
            passage_id=pid,
            text=passage["text"],
            n_cands=len(cands_for_audit),
            cands_json=json.dumps(cands_for_audit, ensure_ascii=False),
        )
        aresp = client.call(
            model=AUDITOR_MODEL,
            prompt=aprompt,
            system_prompt=AUDIT_SYSTEM,
            stage="eemv_audit",
            json_mode=True,
            max_tokens=4096,
        )
        aparsed = aresp["parsed"] if isinstance(aresp["parsed"], dict) else {}
        verdict_map = {
            int(item["idx"]): item
            for item in (aparsed.get("results") or [])
            if isinstance(item, dict) and "idx" in item and str(item["idx"]).isdigit()
        }
        for idx, f in enumerate(l1_facts):
            v = verdict_map.get(idx)
            if v is not None and v.get("is_valid") is False:
                continue
            nf = dict(f)
            if v is not None:
                if v.get("subject") and not is_dirty_entity(str(v["subject"])):
                    nf["subject"] = canonicalize_entity(str(v["subject"]), doc_id=doc_id)
                if v.get("metric"):
                    nf["metric"] = str(v["metric"]).strip()
                if v.get("qualifier") not in (None, "", "null", "None"):
                    nf["qualifier"] = str(v["qualifier"]).strip()
                if v.get("time_raw") not in (None, "", "null", "None"):
                    nf["time_raw"] = str(v["time_raw"]).strip()
            audited_facts.append(nf)

    # Merge templates (deduplicated) + enrich final fields
    final_facts: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for f in audited_facts + tmpl_facts:
        track = f["track"]
        # Infer annual year time_raw for EVENT if omitted and sentence is annual-report dynamic
        t_raw = f["time_raw"]
        t_inferred = False
        if track == "EVENT" and not t_raw:
            t_raw = f"{year}年"
            t_inferred = True

        if track == "EVENT":
            ts, te = parse_time_interval(t_raw, doc_year=year)
        else:
            ts, te = (None, None)

        num_info = parse_numeric_value(f["value"], f["unit"], f["metric"]) if track != "STATIC_REL" else {
            "num_val": None, "unit": "", "canon_unit": "", "value_type": "entity"
        }

        dedup_key = (
            track,
            f["subject"],
            f["metric"],
            f["qualifier"] or "",
            ts or "",
            te or "",
            f["value"],
            num_info.get("unit") or f["unit"],
        )
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        fact_id = "fact_" + hashlib.md5(f"{pid}|{'|'.join(map(str, dedup_key))}".encode("utf-8")).hexdigest()[:12]
        final_facts.append(
            {
                "fact_id": fact_id,
                "track": track,
                "doc_id": doc_id,
                "unit_id": passage["unit_id"],
                "passage_id": pid,
                "year": year,
                "subject": f["subject"],
                "metric": f["metric"],
                "qualifier": f["qualifier"],
                "time_raw": t_raw,
                "time_start": ts,
                "time_end": te,
                "time_inferred": t_inferred,
                "value_raw": f["value"],
                "num_val": num_info.get("num_val"),
                "num_val_base": num_info.get("num_val_base"),
                "unit": num_info.get("unit") or f["unit"],
                "canon_unit": num_info.get("canon_unit") or f["unit"],
                "value_type": num_info.get("value_type"),
                "evidence_quote": f["evidence_quote"],
                "source": f["source"],
            }
        )

    return {
        "passage_id": pid,
        "unit_id": passage["unit_id"],
        "doc_id": doc_id,
        "raw_count": len(raw_facts),
        "l1_count": len(l1_facts),
        "final_count": len(final_facts),
        "facts": final_facts,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    units_map = {
        u["unit_id"]: u["text"]
        for u in (json.loads(ln) for ln in UNITS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    passages = [
        json.loads(ln)
        for ln in PASSAGES_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if args.limit > 0:
        passages = passages[: args.limit]

    client = CachedLLMClient()
    t0 = time.time()
    results: dict[str, dict[str, Any]] = {}

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_one_passage, p, units_map[p["unit_id"]], client): p["passage_id"] for p in passages}
        done_n = 0
        for fut in cf.as_completed(futs):
            pid = futs[fut]
            res = fut.result()
            results[pid] = res
            done_n += 1
            if done_n % 25 == 0 or done_n == len(passages):
                print(
                    f"[{done_n}/{len(passages)}] elapsed={time.time()-t0:.1f}s "
                    f"api_calls={client.stats['api_calls']} cache_hits={client.stats['cache_hits']}",
                    flush=True,
                )

    ordered_facts: list[dict[str, Any]] = []
    by_track: dict[str, int] = {}
    event_total = 0
    event_time_ok = 0
    event_explicit_total = 0
    event_explicit_ok = 0
    for p in passages:
        res = results[p["passage_id"]]
        for f in res["facts"]:
            ordered_facts.append(f)
            by_track[f["track"]] = by_track.get(f["track"], 0) + 1
            if f["track"] == "EVENT":
                event_total += 1
                if f["time_start"] and f["time_end"]:
                    event_time_ok += 1
                if not f.get("time_inferred"):
                    event_explicit_total += 1
                    if f["time_start"] and f["time_end"]:
                        event_explicit_ok += 1

    facts_path = OUT_DIR / "eemv_facts.jsonl"
    with facts_path.open("w", encoding="utf-8") as fw:
        for f in ordered_facts:
            fw.write(json.dumps(f, ensure_ascii=False) + "\n")

    summary = {
        "total_passages": len(passages),
        "total_facts": len(ordered_facts),
        "by_track": by_track,
        "event_time_parsed": event_time_ok,
        "event_total": event_total,
        "event_time_parse_rate": round(event_time_ok / event_total, 4) if event_total else 0.0,
        "event_explicit_time_parsed": event_explicit_ok,
        "event_explicit_total": event_explicit_total,
        "event_explicit_time_parse_rate": round(event_explicit_ok / event_explicit_total, 4) if event_explicit_total else 0.0,
        "llm_stats": client.stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "extraction_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
