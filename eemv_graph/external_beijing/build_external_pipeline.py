# -*- coding: utf-8 -*-
"""External Generalization Pipeline (HydroExt-Beijing, 2023-2024):
Strictly isolated under eemv_graph/external_beijing/ — NEVER modifies frozen main corpus/graph/benchmark.

Uses 100% FROZEN schema, prompts, extractor/auditor models, embedding model, synonym rules,
and graph topology from the main v3 pipeline, with ZERO Beijing-specific entity pool or templates.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import hashlib
import json
import pathlib
import re
import sys
import time
import unicodedata
from typing import Any

import numpy as np
import pymupdf

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eemv_graph.build_graph import PHASE_TAGS, _extract_phase_tags, _md5_12
from eemv_graph.domain_config import has_antonym_conflict, is_dirty_entity
from eemv_graph.embed_and_synonyms import EMB_MODEL, SYNONYM_THRESHOLD, _get_cached_embeddings
from eemv_graph.extract_eemv import (
    AUDIT_PROMPT,
    AUDIT_SYSTEM,
    AUDITOR_MODEL,
    EXTRACTION_PROMPT,
    EXTRACTION_SYSTEM,
    EXTRACTOR_MODEL,
    _evidence_grounded,
    parse_numeric_value,
)
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.build_openie_index import OPENIE_PROMPT, OPENIE_SYSTEM
from eemv_graph.time_parser import parse_time_interval
from paper_a.norm_eval import norm_numeric

EXT_DIR = ROOT / "eemv_graph" / "external_beijing"
CORPUS_DIR = EXT_DIR / "corpus"
EXTRACTED_DIR = EXT_DIR / "extracted"
SNAP_DIR = EXT_DIR / "snapshot"
OPENIE_DIR = EXT_DIR / "openie_baseline"

PDF_SOURCES = [
    ("WH-BJ-2023", 2023, pathlib.Path("data/raw/2023beijing.pdf")),
    ("WH-BJ-2024", 2024, pathlib.Path("data/raw/2024beijing.pdf")),
]

# Zero-shot external entity hint (no hardcoded Beijing entity list!)
ZERO_SHOT_ENTITY_POOL = "（外部未见区域零样本迁移：未预设实体池，请严格依据原文中的城市、行政区、水系、水库及工程实体全称抽取）"


def _strip_running_header(text: str) -> str:
    """Remove repeating PDF running headers like '北京市水资源公报 / 二、水资源 / 5'."""
    lines = [ln.strip() for ln in text.splitlines()]
    # Skip first 3 header lines if line 0 is '北京市水资源公报'
    if len(lines) >= 3 and lines[0] == "北京市水资源公报" and re.fullmatch(r"\d+", lines[2]):
        lines = lines[3:]
    # Clean figure-only caption lines while preserving footnote text & prose
    cleaned = []
    for ln in lines:
        if not ln:
            continue
        if re.match(r"^图\s*\d+\s*[-－]\s*\d+", ln):
            continue
        if re.fullmatch(r"[\u25a0-\u25ff\uf0a8\uf06e•]+", ln):
            continue
        cleaned.append(ln)
    return "\n".join(cleaned)


def _join_wrapped_chinese(text: str) -> str:
    """Merge PDF line-breaks inside paragraphs while keeping headings/bullets/footnotes on separate lines."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    paras: list[str] = []
    cur = ""
    for ln in lines:
        is_break = bool(
            re.match(r"^(?:[一二三四五六七八九十]+、|（[一二三四五六七八九十]+）|表\s*\d+|①|②|③|注：)", ln)
            or (cur and cur.endswith(("。", "！", "？", "；", "：", "）")))
        )
        if is_break:
            if cur:
                paras.append(cur)
            cur = ln
        else:
            # Join line wrap smoothly
            cur = (cur + ln) if cur else ln
    if cur:
        paras.append(cur)
    return "\n".join(paras)


def _format_table_2_1(page: pymupdf.Page, year: int) -> list[str]:
    """Parse Page 15 Table 2-1 (River-System Water Resources, unit: 亿m³ & km²)."""
    tbls = page.find_tables().tables
    if not tbls:
        return []
    rows = tbls[0].extract()
    # Headers: 水系分区, 面积(km²), 年降水总量(亿m³), 水资源总量(亿m³), 地表水资源量(亿m³), 地下水与地表水资源不重复量(亿m³)
    out = [f"表2-1 {year}年北京市水系分区水资源量表（面积单位：km²，水量单位：亿m³）"]
    for r in rows[1:]:
        if not r or not r[0]:
            continue
        region = re.sub(r"\s+", "", str(r[0]))
        if region == "全市":
            region = "北京市全市"
        vals = [re.sub(r"\s+", "", str(c or "")) for c in r[1:]]
        if len(vals) >= 5:
            out.append(
                f"[TABLE_ROW] 水系分区={region}；面积={vals[0]}km²；年降水总量={vals[1]}亿m³；"
                f"水资源总量={vals[2]}亿m³；地表水资源量={vals[3]}亿m³；地下水与地表水资源不重复量={vals[4]}亿m³"
            )
    return out


def _format_table_3_1(page: pymupdf.Page, year: int) -> list[str]:
    """Parse Page 20 Table 3-1 (18 districts x 11 water-use columns, 3-level merged header, unit: 万m³)."""
    tbls = page.find_tables().tables
    if not tbls:
        return []
    rows = tbls[0].extract()
    col_names = [
        "生产生活用水量（不含损失）",
        "生产用水合计",
        "生产用水-农业",
        "生产用水-工业",
        "生活用水合计",
        "生活用水-居民家庭",
        "生活用水-建筑业",
        "生活用水-服务业",
        "环卫绿化用水合计",
        "环卫绿化用水-环卫",
        "环卫绿化用水-绿化",
    ]
    out: list[str] = []
    for r in rows[3:]:
        if not r or not r[0]:
            continue
        region = re.sub(r"\s+", "", str(r[0]))
        if region == "全市":
            region = "北京市全市"
        vals = [re.sub(r"\s+", "", str(c or "")) for c in r[1:]]
        if len(vals) < 11:
            continue
        pairs = [f"行政区={region}"] + [f"{cn}={v}万m³" for cn, v in zip(col_names, vals[:11])]
        out.append("[TABLE_ROW] " + "；".join(pairs))
    return out


def build_external_corpus() -> list[dict[str, Any]]:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    passages: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []

    for doc_id, year, pdf_path in PDF_SOURCES:
        doc = pymupdf.open(str(pdf_path))
        raw_pages = {pno: _strip_running_header(doc[pno - 1].get_text("text")) for pno in range(5, len(doc) + 1)}

        # Group cleanly by official Bulletin sections (merging cross-page sentence breaks p9->p10, p17->p18)
        def _p(pno: int) -> str:
            return raw_pages.get(pno, "").strip()

        # Page 15 prose (strip the raw table text which PyMuPDF also outputs in get_text, replace with clean [TABLE_ROW])
        p15_prose = _p(15).split("水系分区")[0].strip() if "水系分区" in _p(15) else _p(15)
        t21_lines = _format_table_2_1(doc[14], year)

        # Page 20 Table 3-1 rows (18 rows -> split cleanly into 3 contiguous 6-row slices with header context)
        t31_rows = _format_table_3_1(doc[19], year)

        # Split p17-p18 cleanly into (三)/(四)/(五) vs (六)
        p17_p18 = _join_wrapped_chinese(_p(17) + "\n" + _p(18))
        if "（六）用水指标" in p17_p18:
            sec3_345, sec3_6 = p17_p18.split("（六）用水指标", 1)
            sec3_6 = "（六）用水指标\n" + sec3_6.strip()
        else:
            sec3_345, sec3_6 = p17_p18, ""

        section_specs: list[tuple[str, str, int, int, list[str]]] = [
            ("一、概述", f"《{year}年北京市水资源公报》/ 一、概述", 5, 5, [_join_wrapped_chinese(_p(5))]),
            ("二、（一）降水量", f"《{year}年北京市水资源公报》/ 二、水资源 / （一）降水量", 6, 7, [_join_wrapped_chinese(_p(6) + "\n" + _p(7))]),
            ("二、（二）地表水资源", f"《{year}年北京市水资源公报》/ 二、水资源 / （二）地表水资源", 9, 10, [_join_wrapped_chinese(_p(9) + "\n" + _p(10))]),
            ("二、（三）地下水资源", f"《{year}年北京市水资源公报》/ 二、水资源 / （三）地下水资源", 12, 12, [_join_wrapped_chinese(_p(12))]),
            ("二、（四）水资源总量及水系分区表", f"《{year}年北京市水资源公报》/ 二、水资源 / （四）水资源总量", 15, 15, [_join_wrapped_chinese(p15_prose) + "\n" + "\n".join(t21_lines)]),
            ("三、（一）（二）水资源配置与利用量", f"《{year}年北京市水资源公报》/ 三、水资源利用 / （一）（二）配置与利用", 16, 16, [_join_wrapped_chinese(_p(16))]),
            ("三、（三）（四）（五）供水、再生水与生产生活用水", f"《{year}年北京市水资源公报》/ 三、水资源利用 / （三）至（五）", 17, 18, [sec3_345.strip()]),
            ("三、（六）用水指标", f"《{year}年北京市水资源公报》/ 三、水资源利用 / （六）用水指标", 18, 18, [sec3_6.strip()]),
            (
                "表3-1 分区生产生活用水量表（不含损失）",
                f"《{year}年北京市水资源公报》/ 三、水资源利用 / 表3-1 生产生活用水量表",
                20,
                20,
                [
                    f"表3-1 {year}年北京市生产生活用水量表（不含损失，单位：万m³；第{ci+1}/3部分）\n"
                    + "\n".join(t31_rows[ci * 6 : (ci + 1) * 6])
                    for ci in range(3)
                    if t31_rows[ci * 6 : (ci + 1) * 6]
                ],
            ),
            ("四、污水排放量", f"《{year}年北京市水资源公报》/ 四、污水排放量", 21, 21, [_join_wrapped_chinese(_p(21))]),
        ]

        for u_idx, (title, ch_path, p_start, p_end, chunks) in enumerate(section_specs, 1):
            uid = f"{doc_id}-U{u_idx:02d}"
            clean_chunks = [c.strip() for c in chunks if c and c.strip()]
            if not clean_chunks:
                continue
            units.append(
                {
                    "unit_id": uid,
                    "doc_id": doc_id,
                    "year": year,
                    "project_or_basin": "北京市",
                    "title": title,
                    "chapter_path": ch_path,
                    "page_start": p_start,
                    "page_end": p_end,
                    "text": "\n\n".join(clean_chunks),
                }
            )
            for p_idx, ch_txt in enumerate(clean_chunks, 1):
                pid = f"{uid}-P{p_idx:02d}"
                # Normalize m3 -> m³ cleanly for consistent readability
                ch_txt = ch_txt.replace("亿m3", "亿m³").replace("万m3", "万m³").replace("m3", "m³").replace("km2", "km²")
                passages.append(
                    {
                        "passage_id": pid,
                        "unit_id": uid,
                        "doc_id": doc_id,
                        "year": year,
                        "project_or_basin": "北京市",
                        "title": title,
                        "chapter_path": ch_path,
                        "page_start": p_start,
                        "page_end": p_end,
                        "passage_index": p_idx,
                        "passage_total": len(clean_chunks),
                        "text": ch_txt,
                    }
                )

    with (CORPUS_DIR / "units.jsonl").open("w", encoding="utf-8") as fu:
        for u in units:
            fu.write(json.dumps(u, ensure_ascii=False) + "\n")
    with (CORPUS_DIR / "passages.jsonl").open("w", encoding="utf-8") as fp:
        for p in passages:
            fp.write(json.dumps(p, ensure_ascii=False) + "\n")

    manifest = {
        "total_docs": len(PDF_SOURCES),
        "total_logical_units": len(units),
        "total_passages": len(passages),
        "total_chars": sum(len(p["text"]) for p in passages),
        "by_doc": {
            doc_id: {
                "year": yr,
                "units": sum(1 for u in units if u["doc_id"] == doc_id),
                "passages": sum(1 for p in passages if p["doc_id"] == doc_id),
                "chars": sum(len(p["text"]) for p in passages if p["doc_id"] == doc_id),
            }
            for doc_id, yr, _ in PDF_SOURCES
        },
    }
    (CORPUS_DIR / "corpus_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("External Beijing Corpus built:", json.dumps(manifest, ensure_ascii=False), flush=True)
    return passages


def _clean_ext_entity(name: str) -> str:
    s = unicodedata.normalize("NFKC", str(name or "")).strip()
    s = re.sub(r"\s+", "", s)
    if s in {"全市", "本市", "北京市全市"}:
        return "北京市"
    return s


def _layer1_filter_ext(raw_facts: list[dict[str, Any]], passage: dict[str, Any]) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    p_text = passage["text"]
    for f in raw_facts:
        if not isinstance(f, dict):
            continue
        track = str(f.get("track") or "EVENT").upper().strip()
        if track not in {"EVENT", "STATIC_NUMERIC", "STATIC_REL"}:
            track = "EVENT"
        subj = _clean_ext_entity(str(f.get("subject") or ""))
        metric = str(f.get("metric") or "").strip()
        qual = f.get("qualifier")
        qual_str = str(qual).strip() if qual not in (None, "", "null", "None") else None
        time_raw = f.get("time_raw")
        time_raw_str = str(time_raw).strip() if time_raw not in (None, "", "null", "None") else None
        val = str(f.get("value") or "").strip()
        unit = str(f.get("unit") or "").strip()
        ev = str(f.get("evidence_quote") or "").strip()

        if is_dirty_entity(subj) or not metric or not val:
            continue
        if track == "STATIC_REL":
            obj_ent = _clean_ext_entity(val)
            if is_dirty_entity(obj_ent) or obj_ent == subj:
                continue
            val = obj_ent
        else:
            parsed_num = parse_numeric_value(val, unit, metric)
            if track == "STATIC_NUMERIC" and parsed_num["num_val"] is None:
                continue
            if len(val) > 40:
                continue

        if not _evidence_grounded(ev, p_text, p_text):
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
                "source": "llm",
            }
        )
    return kept


def extract_external_eemv(passages: list[dict[str, Any]], client: CachedLLMClient) -> list[dict[str, Any]]:
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def _proc(p: dict[str, Any]) -> list[dict[str, Any]]:
        pid, doc_id, year = p["passage_id"], p["doc_id"], int(p["year"])
        prompt = EXTRACTION_PROMPT.format(
            entity_pool=ZERO_SHOT_ENTITY_POOL,
            doc_id=doc_id,
            year=year,
            project_or_basin=p["project_or_basin"],
            chapter_path=p["chapter_path"],
            passage_id=pid,
            text=p["text"],
        )
        resp = client.call(
            model=EXTRACTOR_MODEL,
            prompt=prompt,
            system_prompt=EXTRACTION_SYSTEM,
            stage="ext_bj_eemv_extract",
            json_mode=True,
            max_tokens=4096,
        )
        parsed = resp["parsed"] if isinstance(resp["parsed"], dict) else {}
        raw_facts = parsed.get("facts") if isinstance(parsed.get("facts"), list) else []
        l1_facts = _layer1_filter_ext(raw_facts, p)

        audited: list[dict[str, Any]] = []
        if l1_facts:
            cands = [
                {
                    "idx": idx, "track": f["track"], "subject": f["subject"], "metric": f["metric"],
                    "qualifier": f["qualifier"], "time_raw": f["time_raw"], "value": f["value"], "unit": f["unit"],
                }
                for idx, f in enumerate(l1_facts)
            ]
            aprompt = AUDIT_PROMPT.format(
                passage_id=pid, text=p["text"], n_cands=len(cands), cands_json=json.dumps(cands, ensure_ascii=False)
            )
            aresp = client.call(
                model=AUDITOR_MODEL,
                prompt=aprompt,
                system_prompt=AUDIT_SYSTEM,
                stage="ext_bj_eemv_audit",
                json_mode=True,
                max_tokens=4096,
            )
            aparsed = aresp["parsed"] if isinstance(aresp["parsed"], dict) else {}
            vmap = {
                int(it["idx"]): it
                for it in (aparsed.get("results") or [])
                if isinstance(it, dict) and "idx" in it and str(it["idx"]).isdigit()
            }
            for idx, f in enumerate(l1_facts):
                v = vmap.get(idx)
                if v is not None and v.get("is_valid") is False:
                    continue
                nf = dict(f)
                if v is not None:
                    if v.get("subject") and not is_dirty_entity(str(v["subject"])):
                        nf["subject"] = _clean_ext_entity(str(v["subject"]))
                    if v.get("metric"):
                        nf["metric"] = str(v["metric"]).strip()
                    if v.get("qualifier") not in (None, "", "null", "None"):
                        nf["qualifier"] = str(v["qualifier"]).strip()
                    if v.get("time_raw") not in (None, "", "null", "None"):
                        nf["time_raw"] = str(v["time_raw"]).strip()
                audited.append(nf)

        out: list[dict[str, Any]] = []
        seen = set()
        for f in audited:
            track = f["track"]
            t_raw = f["time_raw"]
            t_inf = False
            if track == "EVENT" and not t_raw:
                t_raw = f"{year}年"
                t_inf = True
            ts, te = parse_time_interval(t_raw, doc_year=year) if track == "EVENT" else (None, None)
            num_info = parse_numeric_value(f["value"], f["unit"], f["metric"]) if track != "STATIC_REL" else {
                "num_val": None, "unit": "", "canon_unit": "", "value_type": "entity"
            }
            dkey = (track, f["subject"], f["metric"], f["qualifier"] or "", ts or "", te or "", f["value"], num_info.get("unit") or f["unit"])
            if dkey in seen:
                continue
            seen.add(dkey)
            fid = "fact_" + hashlib.md5(f"{pid}|{'|'.join(map(str, dkey))}".encode("utf-8")).hexdigest()[:12]
            out.append(
                {
                    "fact_id": fid, "track": track, "doc_id": doc_id, "unit_id": p["unit_id"], "passage_id": pid,
                    "year": year, "subject": f["subject"], "metric": f["metric"], "qualifier": f["qualifier"],
                    "time_raw": t_raw, "time_start": ts, "time_end": te, "time_inferred": t_inf,
                    "value_raw": f["value"], "num_val": num_info.get("num_val"), "num_val_base": num_info.get("num_val_base"),
                    "unit": num_info.get("unit") or f["unit"], "canon_unit": num_info.get("canon_unit") or f["unit"],
                    "value_type": num_info.get("value_type", "single"), "evidence_quote": f["evidence_quote"], "source": "llm",
                }
            )
        return out

    all_facts: list[dict[str, Any]] = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_proc, p): p["passage_id"] for p in passages}
        by_pid: dict[str, list[dict[str, Any]]] = {}
        for fut in cf.as_completed(futs):
            by_pid[futs[fut]] = fut.result()
    for p in passages:
        all_facts.extend(by_pid[p["passage_id"]])

    with (EXTRACTED_DIR / "eemv_facts.jsonl").open("w", encoding="utf-8") as fo:
        for f in all_facts:
            fo.write(json.dumps(f, ensure_ascii=False) + "\n")

    ev_facts = [f for f in all_facts if f["track"] == "EVENT"]
    summary = {
        "total_passages": len(passages),
        "total_facts": len(all_facts),
        "by_track": dict(collections.Counter(f["track"] for f in all_facts)),
        "event_time_parse_rate": round(sum(1 for f in ev_facts if f.get("time_start") and f.get("time_end")) / max(1, len(ev_facts)), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (EXTRACTED_DIR / "extraction_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("External EEMV extracted:", json.dumps(summary, ensure_ascii=False), flush=True)
    return all_facts


def build_external_graph_and_embeddings(passages: list[dict[str, Any]], facts: list[dict[str, Any]], client: CachedLLMClient) -> dict[str, Any]:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str, str]] = set()

    def add_edge(src: str, dst: str, etype: str, extra: dict[str, Any] | None = None, key_suffix: str = "") -> None:
        ekey = (src, dst, etype, key_suffix)
        if ekey in seen_edges:
            return
        seen_edges.add(ekey)
        rec: dict[str, Any] = {"src": src, "dst": dst, "edge_type": etype}
        if extra:
            rec.update(extra)
        edges.append(rec)

    passages_by_unit: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for p in passages:
        pid = p["passage_id"]
        nodes[pid] = {
            "node_id": pid, "node_type": "Passage", "text": p["text"], "doc_id": p["doc_id"],
            "unit_id": p["unit_id"], "year": p["year"], "project_or_basin": p["project_or_basin"],
            "title": p["title"], "chapter_path": p["chapter_path"], "page_start": p["page_start"],
            "page_end": p["page_end"], "passage_index": p["passage_index"], "passage_total": p["passage_total"],
        }
        passages_by_unit[p["unit_id"]].append(p)

    for uid, plist in passages_by_unit.items():
        plist.sort(key=lambda x: x["passage_index"])
        for i in range(len(plist) - 1):
            p1, p2 = plist[i]["passage_id"], plist[i + 1]["passage_id"]
            add_edge(p1, p2, "ADJACENT_PASSAGE", {"unit_id": uid, "direction": "next"})
            add_edge(p2, p1, "ADJACENT_PASSAGE", {"unit_id": uid, "direction": "prev"})

    entity_passages: dict[str, set[str]] = collections.defaultdict(set)
    metric_passages: dict[str, set[str]] = collections.defaultdict(set)
    events_by_entity: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    events_by_entity_metric: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    events_by_phase: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    def ensure_entity(name: str, doc_id: str, unit_id: str) -> str:
        eid = f"entity::{name}"
        if eid not in nodes:
            nodes[eid] = {"node_id": eid, "node_type": "Entity", "text": name, "doc_id": doc_id, "unit_id": unit_id, "doc_ids": [doc_id], "unit_ids": [unit_id]}
        else:
            if doc_id not in nodes[eid]["doc_ids"]:
                nodes[eid]["doc_ids"].append(doc_id)
            if unit_id not in nodes[eid]["unit_ids"]:
                nodes[eid]["unit_ids"].append(unit_id)
        return eid

    def ensure_metric(metric_name: str, doc_id: str, unit_id: str) -> str:
        mid = f"metric::{_md5_12(metric_name)}"
        if mid not in nodes:
            nodes[mid] = {"node_id": mid, "node_type": "Metric", "text": metric_name, "doc_id": doc_id, "unit_id": unit_id, "doc_ids": [doc_id], "unit_ids": [unit_id]}
        else:
            if doc_id not in nodes[mid]["doc_ids"]:
                nodes[mid]["doc_ids"].append(doc_id)
            if unit_id not in nodes[mid]["unit_ids"]:
                nodes[mid]["unit_ids"].append(unit_id)
        return mid

    def ensure_value(f: dict[str, Any]) -> str:
        nv, u, vr, vt = f.get("num_val"), f.get("unit") or "", str(f.get("value_raw") or ""), f.get("value_type") or "single"
        vk = f"{vt}::{nv}::{u}::{vr}" if nv is not None else f"text::{vr}::{u}"
        vid = f"value::{_md5_12(vk)}"
        disp = f"{vr} {u}".strip() if u and u not in vr else vr
        if vid not in nodes:
            nodes[vid] = {
                "node_id": vid, "node_type": "Value", "text": disp, "doc_id": f["doc_id"], "unit_id": f["unit_id"],
                "value_raw": vr, "num_val": nv, "num_val_base": f.get("num_val_base"),
                "unit": u, "canon_unit": f.get("canon_unit") or u, "value_type": vt,
            }
        return vid

    for f in facts:
        track, doc_id, uid, pid, subj = f["track"], f["doc_id"], f["unit_id"], f["passage_id"], f["subject"]
        eid = ensure_entity(subj, doc_id, uid)
        entity_passages[eid].add(pid)
        if track == "STATIC_REL":
            oid = ensure_entity(str(f["value_raw"]), doc_id, uid)
            entity_passages[oid].add(pid)
            add_edge(eid, oid, "STATIC_REL", {"relation": f["metric"], "passage_id": pid, "doc_id": doc_id, "unit_id": uid, "evidence_quote": f["evidence_quote"]}, key_suffix=f"{f['metric']}|{pid}")
            continue
        mid = ensure_metric(f["metric"], doc_id, uid)
        metric_passages[mid].add(pid)
        vid = ensure_value(f)
        if track == "STATIC_NUMERIC":
            add_edge(eid, mid, "HAS_METRIC", {"doc_id": doc_id, "unit_id": uid, "passage_id": pid, "qualifier": f.get("qualifier"), "is_static": True}, key_suffix=f["fact_id"])
            add_edge(mid, vid, "HAS_VALUE", {"doc_id": doc_id, "unit_id": uid, "passage_id": pid, "entity_id": eid, "fact_id": f["fact_id"], "is_static": True}, key_suffix=f["fact_id"])
            add_edge(vid, pid, "EVIDENCED_BY", {"doc_id": doc_id, "unit_id": uid, "entity_id": eid, "metric": f["metric"], "evidence_quote": f["evidence_quote"]}, key_suffix=f["fact_id"])
            continue
        ev_id = f"event::{f['fact_id']}"
        qual = f.get("qualifier")
        qual_part = f" [{qual}]" if qual else ""
        t_part = f["time_raw"] or (f"{f['time_start']}~{f['time_end']}" if f.get("time_start") else "")
        v_part = f"{f['value_raw']}{f['unit']}" if f["unit"] and f["unit"] not in str(f["value_raw"]) else str(f["value_raw"])
        nodes[ev_id] = {
            "node_id": ev_id, "node_type": "Event", "text": f"{subj} | {f['metric']}{qual_part} | {t_part} | {v_part}".strip(),
            "doc_id": doc_id, "unit_id": uid, "passage_id": pid, "year": f["year"], "subject": subj, "metric": f["metric"],
            "time_raw": f.get("time_raw"), "time_start": f.get("time_start"), "time_end": f.get("time_end"),
            "time_inferred": bool(f.get("time_inferred")), "qualifier": qual, "evidence_quote": f["evidence_quote"],
            "value_raw": f["value_raw"], "num_val": f.get("num_val"), "unit": f.get("unit") or "",
        }
        add_edge(eid, ev_id, "HAS_EVENT", {"doc_id": doc_id, "unit_id": uid})
        add_edge(ev_id, mid, "HAS_METRIC", {"doc_id": doc_id, "unit_id": uid, "qualifier": qual})
        add_edge(mid, vid, "HAS_VALUE", {"source_event_id": ev_id, "doc_id": doc_id, "unit_id": uid, "qualifier": qual}, key_suffix=ev_id)
        add_edge(ev_id, pid, "EVIDENCED_BY", {"doc_id": doc_id, "unit_id": uid, "evidence_quote": f["evidence_quote"]})
        events_by_entity[eid].append(nodes[ev_id])
        events_by_entity_metric[(eid, f["metric"])].append(nodes[ev_id])
        for tag in _extract_phase_tags(f):
            events_by_phase[tag].append(nodes[ev_id])

    for eid, pids in entity_passages.items():
        ent_name = nodes[eid]["text"]
        if len(ent_name) >= 3:
            for p in passages:
                if ent_name in p["text"]:
                    pids.add(p["passage_id"])
        for pid in sorted(pids):
            add_edge(eid, pid, "MENTIONED_IN", {"node_type": "Entity"})

    for mid, pids in metric_passages.items():
        m_name = nodes[mid]["text"]
        if len(m_name) >= 3:
            for p in passages:
                if m_name in p["text"]:
                    pids.add(p["passage_id"])
        for pid in sorted(pids):
            add_edge(mid, pid, "MENTIONED_IN", {"node_type": "Metric"})

    for eid, evs in events_by_entity.items():
        dated = sorted([e for e in evs if e.get("time_start")], key=lambda e: (e["time_start"], e.get("time_end") or e["time_start"], e["node_id"]))
        for i in range(len(dated) - 1):
            if (dated[i]["time_start"], dated[i].get("time_end")) != (dated[i + 1]["time_start"], dated[i + 1].get("time_end")):
                add_edge(dated[i]["node_id"], dated[i + 1]["node_id"], "NEXT_EVENT", {"entity_id": eid, "scope": "entity_timeline"}, key_suffix="timeline")

    for (eid, mname), evs in events_by_entity_metric.items():
        dated = sorted([e for e in evs if e.get("time_start")], key=lambda e: (e["time_start"], e.get("time_end") or e["time_start"], e["node_id"]))
        for i in range(len(dated) - 1):
            if (dated[i]["time_start"], dated[i].get("time_end")) != (dated[i + 1]["time_start"], dated[i + 1].get("time_end")):
                add_edge(dated[i]["node_id"], dated[i + 1]["node_id"], "NEXT_EVENT", {"entity_id": eid, "metric": mname, "scope": "entity_metric_timeline"}, key_suffix="metric_timeline")

    for tag, evs in events_by_phase.items():
        by_year: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for e in evs:
            by_year[int(e["year"])].append(e)
        ys = sorted(by_year)
        for yi in range(len(ys) - 1):
            sr, dr = {}, {}
            for e in by_year[ys[yi]]:
                sr.setdefault((e["subject"], e["metric"]), e)
            for e in by_year[ys[yi + 1]]:
                dr.setdefault((e["subject"], e["metric"]), e)
            for key, e1 in sr.items():
                if key in dr:
                    add_edge(e1["node_id"], dr[key]["node_id"], "WEAK_TEMPORAL", {"phase_tag": tag, "year_from": ys[yi], "year_to": ys[yi + 1]}, key_suffix=tag)

    node_list = list(nodes.values())
    texts = [str(n.get("text") or "空") for n in node_list]
    t2v = _get_cached_embeddings(texts, client, model=EMB_MODEL)
    dim = len(next(iter(t2v.values())))
    mat = np.zeros((len(node_list), dim), dtype=np.float32)
    id2idx = {}
    for idx, n in enumerate(node_list):
        id2idx[n["node_id"]] = idx
        mat[idx] = t2v[str(n.get("text") or "空")]

    # Add SYNONYM_OF edges using frozen threshold 0.90 & antonym/caliber lock
    metric_nodes = [(idx, n) for idx, n in enumerate(node_list) if n["node_type"] == "Metric"]
    m_idxs = [idx for idx, _ in metric_nodes]
    m_mat = mat[m_idxs].astype(np.float64)
    norms = np.linalg.norm(m_mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    sim_m = (m_mat / norms) @ (m_mat / norms).T
    syn_cnt = 0
    for i in range(len(metric_nodes)):
        _, ni = metric_nodes[i]
        for j in range(i + 1, len(metric_nodes)):
            sim = float(sim_m[i, j])
            if sim < SYNONYM_THRESHOLD:
                continue
            _, nj = metric_nodes[j]
            if ni["text"].strip() == nj["text"].strip() or has_antonym_conflict(ni["text"], nj["text"]):
                continue
            w = round(sim, 4)
            edges.append({"src": ni["node_id"], "dst": nj["node_id"], "edge_type": "SYNONYM_OF", "weight": w})
            edges.append({"src": nj["node_id"], "dst": ni["node_id"], "edge_type": "SYNONYM_OF", "weight": w})
            syn_cnt += 1

    with (SNAP_DIR / "nodes.jsonl").open("w", encoding="utf-8") as fn:
        for n in node_list:
            fn.write(json.dumps(n, ensure_ascii=False) + "\n")
    with (SNAP_DIR / "edges.jsonl").open("w", encoding="utf-8") as fe:
        for e in edges:
            fe.write(json.dumps(e, ensure_ascii=False) + "\n")
    np.savez_compressed(SNAP_DIR / "embeddings_cache.npz", embeddings=mat, model=np.array([EMB_MODEL]))
    (SNAP_DIR / "node_id_to_idx.json").write_text(json.dumps(id2idx, ensure_ascii=False, indent=2), encoding="utf-8")

    # Health check
    dangling = sum(1 for e in edges if e["src"] not in id2idx or e["dst"] not in id2idx)
    ev_nodes = [n for n in node_list if n["node_type"] == "Event"]
    time_ok = sum(1 for n in ev_nodes if n.get("time_start") and n.get("time_end"))
    health = {
        "total_nodes": len(node_list),
        "node_counts": dict(collections.Counter(n["node_type"] for n in node_list)),
        "total_edges": len(edges),
        "edge_counts": dict(collections.Counter(e["edge_type"] for e in edges)),
        "synonym_pairs": syn_cnt,
        "dangling_edges": dangling,
        "event_time_parse_rate": round(time_ok / max(1, len(ev_nodes)), 4),
        "emb_shape": list(mat.shape),
        "ALL_GATES_PASSED": dangling == 0 and mat.shape[0] == len(node_list),
    }
    (SNAP_DIR / "health_report.json").write_text(json.dumps(health, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("External EEMV-Passage Graph built:", json.dumps(health, ensure_ascii=False), flush=True)
    return health


def build_external_openie(passages: list[dict[str, Any]], client: CachedLLMClient) -> dict[str, Any]:
    OPENIE_DIR.mkdir(parents=True, exist_ok=True)

    def _ext_oie(p: dict[str, Any]) -> list[dict[str, str]]:
        pid = p["passage_id"]
        resp = client.call(
            model="deepseek-v4.1-flash",
            prompt=OPENIE_PROMPT.format(passage_id=pid, text=p["text"]),
            system_prompt=OPENIE_SYSTEM,
            stage="ext_bj_openie",
            json_mode=True,
            max_tokens=3072,
        )
        parsed = resp["parsed"] if isinstance(resp["parsed"], dict) else {}
        raw_list = parsed.get("triples") if isinstance(parsed.get("triples"), list) else []
        out = []
        for it in raw_list:
            if isinstance(it, list) and len(it) >= 3:
                s, pr, o = str(it[0]).strip(), str(it[1]).strip(), str(it[2]).strip()
            elif isinstance(it, dict):
                s, pr, o = str(it.get("subject") or "").strip(), str(it.get("predicate") or "").strip(), str(it.get("object") or "").strip()
            else:
                continue
            if s and pr and o and len(s) <= 50 and len(o) <= 60:
                out.append({"subj": s, "pred": pr, "obj": o, "passage_id": pid})
        return out

    by_pid: dict[str, list[dict[str, str]]] = {}
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_ext_oie, p): p["passage_id"] for p in passages}
        for fut in cf.as_completed(futs):
            by_pid[futs[fut]] = fut.result()

    phrases: list[str] = []
    p2i: dict[str, int] = {}
    triples: list[dict[str, Any]] = []
    for p in passages:
        for tr in by_pid[p["passage_id"]]:
            for ph in (tr["subj"], tr["obj"]):
                if ph not in p2i:
                    p2i[ph] = len(phrases)
                    phrases.append(ph)
            triples.append(
                {
                    "subj": tr["subj"], "pred": tr["pred"], "obj": tr["obj"],
                    "subj_idx": p2i[tr["subj"]], "obj_idx": p2i[tr["obj"]],
                    "passage_id": tr["passage_id"], "text": f"{tr['subj']} {tr['pred']} {tr['obj']}",
                }
            )

    all_texts = phrases + [t["text"] for t in triples]
    t2v = _get_cached_embeddings(all_texts, client, model=EMB_MODEL)
    dim = len(next(iter(t2v.values())))
    phr_mat = np.vstack([t2v[ph] for ph in phrases]).astype(np.float32) if phrases else np.zeros((0, dim), dtype=np.float32)
    tri_mat = np.vstack([t2v[t["text"]] for t in triples]).astype(np.float32) if triples else np.zeros((0, dim), dtype=np.float32)
    pn = np.linalg.norm(phr_mat, axis=1, keepdims=True); pn[pn == 0] = 1.0
    phr_norm = phr_mat / pn
    tn = np.linalg.norm(tri_mat, axis=1, keepdims=True); tn[tn == 0] = 1.0
    tri_norm = tri_mat / tn

    sim_p = phr_norm @ phr_norm.T
    syn_edges = []
    for i in range(len(phrases)):
        js = np.where(sim_p[i, i + 1 :] >= 0.85)[0]
        for off in js:
            j = i + 1 + int(off)
            syn_edges.append({"i": i, "j": j, "sim": round(float(sim_p[i, j]), 4)})

    (OPENIE_DIR / "openie_index.json").write_text(
        json.dumps({"phrases": phrases, "triples": triples, "synonym_edges": syn_edges}, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez_compressed(OPENIE_DIR / "openie_embeddings.npz", phrase_emb=phr_norm, triple_emb=tri_norm)
    stats = {"n_phrases": len(phrases), "n_triples": len(triples), "n_synonym_edges": len(syn_edges)}
    print("External OpenIE index built:", json.dumps(stats), flush=True)
    return stats


def main() -> None:
    client = CachedLLMClient()
    passages = build_external_corpus()
    facts = extract_external_eemv(passages, client)
    build_external_graph_and_embeddings(passages, facts, client)
    build_external_openie(passages, client)


if __name__ == "__main__":
    main()

