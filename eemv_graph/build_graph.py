# -*- coding: utf-8 -*-
"""Milestone 3: Assemble EEMV-Passage heterogeneous graph snapshot (nodes.jsonl + edges.jsonl)."""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import re
from typing import Any

PASSAGES_PATH = pathlib.Path(__file__).resolve().parent / "corpus" / "passages.jsonl"
FACTS_PATH = pathlib.Path(__file__).resolve().parent / "extracted" / "eemv_facts.jsonl"
SNAP_DIR = pathlib.Path(__file__).resolve().parent / "snapshot"

PHASE_TAGS: tuple[str, ...] = (
    "1号洪水", "2号洪水", "3号洪水", "4号洪水", "5号洪水",
    "汛期", "主汛期", "汛前", "汛后", "汛初", "汛末",
    "枯水期", "消落期", "蓄水期", "梅雨", "秋汛",
    "生态调度", "沙峰调度", "补水调度", "防洪调度", "岁修", "检修",
)


def _md5_12(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:12]


def _extract_phase_tags(fact: dict[str, Any]) -> list[str]:
    blob = " ".join(
        str(fact.get(k) or "")
        for k in ("time_raw", "qualifier", "metric", "evidence_quote")
    )
    return [tag for tag in PHASE_TAGS if tag in blob]


def build_graph() -> dict[str, Any]:
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    passages = [
        json.loads(ln)
        for ln in PASSAGES_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    facts = [
        json.loads(ln)
        for ln in FACTS_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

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

    # 1. Add Passage nodes & ADJACENT_PASSAGE edges
    passages_by_unit: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for p in passages:
        pid = p["passage_id"]
        nodes[pid] = {
            "node_id": pid,
            "node_type": "Passage",
            "text": p["text"],
            "doc_id": p["doc_id"],
            "unit_id": p["unit_id"],
            "year": p["year"],
            "project_or_basin": p["project_or_basin"],
            "title": p["title"],
            "chapter_path": p["chapter_path"],
            "page_start": p["page_start"],
            "page_end": p["page_end"],
            "passage_index": p["passage_index"],
            "passage_total": p["passage_total"],
        }
        passages_by_unit[p["unit_id"]].append(p)

    for uid, plist in passages_by_unit.items():
        plist.sort(key=lambda x: x["passage_index"])
        for i in range(len(plist) - 1):
            p1, p2 = plist[i]["passage_id"], plist[i + 1]["passage_id"]
            add_edge(p1, p2, "ADJACENT_PASSAGE", {"unit_id": uid, "direction": "next"})
            add_edge(p2, p1, "ADJACENT_PASSAGE", {"unit_id": uid, "direction": "prev"})

    # Track entity/metric appearances across passages for MENTIONED_IN
    entity_passages: dict[str, set[str]] = collections.defaultdict(set)
    metric_passages: dict[str, set[str]] = collections.defaultdict(set)
    events_by_entity: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    events_by_entity_metric: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    events_by_phase: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    def ensure_entity(name: str, doc_id: str, unit_id: str) -> str:
        eid = f"entity::{name}"
        if eid not in nodes:
            nodes[eid] = {
                "node_id": eid,
                "node_type": "Entity",
                "text": name,
                "doc_id": doc_id,
                "unit_id": unit_id,
                "doc_ids": [doc_id],
                "unit_ids": [unit_id],
            }
        else:
            if doc_id not in nodes[eid]["doc_ids"]:
                nodes[eid]["doc_ids"].append(doc_id)
            if unit_id not in nodes[eid]["unit_ids"]:
                nodes[eid]["unit_ids"].append(unit_id)
        return eid

    def ensure_metric(metric_name: str, doc_id: str, unit_id: str) -> str:
        mid = f"metric::{_md5_12(metric_name)}"
        if mid not in nodes:
            nodes[mid] = {
                "node_id": mid,
                "node_type": "Metric",
                "text": metric_name,
                "doc_id": doc_id,
                "unit_id": unit_id,
                "doc_ids": [doc_id],
                "unit_ids": [unit_id],
            }
        else:
            if doc_id not in nodes[mid]["doc_ids"]:
                nodes[mid]["doc_ids"].append(doc_id)
            if unit_id not in nodes[mid]["unit_ids"]:
                nodes[mid]["unit_ids"].append(unit_id)
        return mid

    def ensure_value(fact: dict[str, Any]) -> str:
        num_val = fact.get("num_val")
        unit = fact.get("unit") or ""
        v_raw = str(fact.get("value_raw") or "")
        v_type = fact.get("value_type") or "single"
        v_key = f"{v_type}::{num_val}::{unit}::{v_raw}" if num_val is not None else f"text::{v_raw}::{unit}"
        vid = f"value::{_md5_12(v_key)}"
        disp_text = f"{v_raw} {unit}".strip() if unit and unit not in v_raw else v_raw
        if vid not in nodes:
            nodes[vid] = {
                "node_id": vid,
                "node_type": "Value",
                "text": disp_text,
                "doc_id": fact["doc_id"],
                "unit_id": fact["unit_id"],
                "value_raw": v_raw,
                "num_val": num_val,
                "num_val_base": fact.get("num_val_base"),
                "unit": unit,
                "canon_unit": fact.get("canon_unit") or unit,
                "value_type": v_type,
            }
        return vid

    # 2. Materialize facts into Entity / Event / Metric / Value & structural/evidence edges
    for f in facts:
        track = f["track"]
        doc_id = f["doc_id"]
        uid = f["unit_id"]
        pid = f["passage_id"]
        subj = f["subject"]
        eid = ensure_entity(subj, doc_id, uid)
        entity_passages[eid].add(pid)

        if track == "STATIC_REL":
            obj = str(f["value_raw"])
            oid = ensure_entity(obj, doc_id, uid)
            entity_passages[oid].add(pid)
            add_edge(
                eid,
                oid,
                "STATIC_REL",
                {
                    "relation": f["metric"],
                    "passage_id": pid,
                    "doc_id": doc_id,
                    "unit_id": uid,
                    "evidence_quote": f["evidence_quote"],
                },
                key_suffix=f"{f['metric']}|{pid}",
            )
            continue

        mid = ensure_metric(f["metric"], doc_id, uid)
        metric_passages[mid].add(pid)
        vid = ensure_value(f)

        if track == "STATIC_NUMERIC":
            add_edge(
                eid,
                mid,
                "HAS_METRIC",
                {"doc_id": doc_id, "unit_id": uid, "passage_id": pid, "qualifier": f.get("qualifier"), "is_static": True},
                key_suffix=f["fact_id"],
            )
            add_edge(
                mid,
                vid,
                "HAS_VALUE",
                {"doc_id": doc_id, "unit_id": uid, "passage_id": pid, "entity_id": eid, "fact_id": f["fact_id"], "is_static": True},
                key_suffix=f["fact_id"],
            )
            add_edge(
                vid,
                pid,
                "EVIDENCED_BY",
                {"doc_id": doc_id, "unit_id": uid, "entity_id": eid, "metric": f["metric"], "evidence_quote": f["evidence_quote"]},
                key_suffix=f["fact_id"],
            )
            continue

        # Dynamic EVENT track: Entity -> Event -> Metric -> Value, Event -> Passage
        ev_id = f"event::{f['fact_id']}"
        qual = f.get("qualifier")
        qual_part = f" [{qual}]" if qual else ""
        t_part = f["time_raw"] or (f"{f['time_start']}~{f['time_end']}" if f.get("time_start") else "")
        v_part = f"{f['value_raw']}{f['unit']}" if f["unit"] and f["unit"] not in str(f["value_raw"]) else str(f["value_raw"])
        ev_text = f"{subj} | {f['metric']}{qual_part} | {t_part} | {v_part}".strip()

        nodes[ev_id] = {
            "node_id": ev_id,
            "node_type": "Event",
            "text": ev_text,
            "doc_id": doc_id,
            "unit_id": uid,
            "passage_id": pid,
            "year": f["year"],
            "subject": subj,
            "metric": f["metric"],
            "time_raw": f.get("time_raw"),
            "time_start": f.get("time_start"),
            "time_end": f.get("time_end"),
            "time_inferred": bool(f.get("time_inferred")),
            "qualifier": qual,
            "evidence_quote": f["evidence_quote"],
            "value_raw": f["value_raw"],
            "num_val": f.get("num_val"),
            "unit": f.get("unit") or "",
        }
        add_edge(eid, ev_id, "HAS_EVENT", {"doc_id": doc_id, "unit_id": uid})
        add_edge(ev_id, mid, "HAS_METRIC", {"doc_id": doc_id, "unit_id": uid, "qualifier": qual})
        add_edge(
            mid,
            vid,
            "HAS_VALUE",
            {"source_event_id": ev_id, "doc_id": doc_id, "unit_id": uid, "qualifier": qual},
            key_suffix=ev_id,
        )
        add_edge(
            ev_id,
            pid,
            "EVIDENCED_BY",
            {"doc_id": doc_id, "unit_id": uid, "evidence_quote": f["evidence_quote"]},
        )

        events_by_entity[eid].append(nodes[ev_id])
        events_by_entity_metric[(eid, f["metric"])].append(nodes[ev_id])
        for tag in _extract_phase_tags(f):
            events_by_phase[tag].append(nodes[ev_id])

    # 3. MENTIONED_IN edges (Entity -> Passage, Metric -> Passage)
    # Also scan passage text for direct lexical mentions of Entities/Metrics across passages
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

    # 4. NEXT_EVENT edges within same Entity (chronological) & same (Entity, Metric)
    for eid, evs in events_by_entity.items():
        dated = [e for e in evs if e.get("time_start")]
        dated.sort(key=lambda e: (e["time_start"], e.get("time_end") or e["time_start"], e["node_id"]))
        for i in range(len(dated) - 1):
            a, b = dated[i], dated[i + 1]
            if (a["time_start"], a.get("time_end")) != (b["time_start"], b.get("time_end")):
                add_edge(
                    a["node_id"],
                    b["node_id"],
                    "NEXT_EVENT",
                    {"entity_id": eid, "scope": "entity_timeline"},
                    key_suffix="timeline",
                )

    for (eid, mname), evs in events_by_entity_metric.items():
        dated = [e for e in evs if e.get("time_start")]
        dated.sort(key=lambda e: (e["time_start"], e.get("time_end") or e["time_start"], e["node_id"]))
        for i in range(len(dated) - 1):
            a, b = dated[i], dated[i + 1]
            if (a["time_start"], a.get("time_end")) != (b["time_start"], b.get("time_end")):
                add_edge(
                    a["node_id"],
                    b["node_id"],
                    "NEXT_EVENT",
                    {"entity_id": eid, "metric": mname, "scope": "entity_metric_timeline"},
                    key_suffix="metric_timeline",
                )

    # 5. WEAK_TEMPORAL edges: cross-year same-phase/stage events (e.g., 1号洪水, 汛期, 蓄水期, 生态调度)
    for tag, evs in events_by_phase.items():
        by_year: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for e in evs:
            by_year[int(e["year"])].append(e)
        years_sorted = sorted(by_year.keys())
        for yi in range(len(years_sorted) - 1):
            y1, y2 = years_sorted[yi], years_sorted[yi + 1]
            # Link representative events per (subject, metric) across consecutive years for the same phase tag
            src_rep: dict[tuple[str, str], dict[str, Any]] = {}
            dst_rep: dict[tuple[str, str], dict[str, Any]] = {}
            for e in by_year[y1]:
                src_rep.setdefault((e["subject"], e["metric"]), e)
            for e in by_year[y2]:
                dst_rep.setdefault((e["subject"], e["metric"]), e)
            for key, e1 in src_rep.items():
                if key in dst_rep:
                    e2 = dst_rep[key]
                    add_edge(
                        e1["node_id"],
                        e2["node_id"],
                        "WEAK_TEMPORAL",
                        {"phase_tag": tag, "year_from": y1, "year_to": y2},
                        key_suffix=tag,
                    )

    # Write nodes.jsonl & edges.jsonl
    with (SNAP_DIR / "nodes.jsonl").open("w", encoding="utf-8") as fn:
        for n in nodes.values():
            fn.write(json.dumps(n, ensure_ascii=False) + "\n")

    with (SNAP_DIR / "edges.jsonl").open("w", encoding="utf-8") as fe:
        for e in edges:
            fe.write(json.dumps(e, ensure_ascii=False) + "\n")

    node_counts = collections.Counter(n["node_type"] for n in nodes.values())
    edge_counts = collections.Counter(e["edge_type"] for e in edges)
    stats = {
        "total_nodes": len(nodes),
        "node_counts": dict(node_counts),
        "total_edges": len(edges),
        "edge_counts": dict(edge_counts),
    }
    (SNAP_DIR / "graph_stats_pre_synonym.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


if __name__ == "__main__":
    build_graph()
