# -*- coding: utf-8 -*-
"""Downstream Evidence-Chain Closure & Caliber-Safe Aggregation Guard for EEMV-HippoRAG."""
from __future__ import annotations

import collections
import re
from typing import Any

import numpy as np

from eemv_graph.retrieval.tm_ppr import TMPPREngine


def _caliber_bucket(metric: str, qualifier: str | None) -> str:
    blob = f"{metric} {qualifier or ''}"
    if any(k in blob for k in ("较", "同比", "环比", "距平", "偏多", "偏少", "增幅", "降幅")):
        return "comparative_delta"
    if any(k in blob for k in ("建库以来", "蓄水以来", "投运以来")):
        return "historical_cumulative"
    if any(k in blob for k in ("累计", "总计", "合计")):
        return "cumulative"
    if any(k in blob for k in ("平均", "年均", "日均", "均值")):
        return "average"
    if any(k in blob for k in ("最高", "最大", "峰值", "洪峰")):
        return "max_extreme"
    if any(k in blob for k in ("最低", "最小")):
        return "min_extreme"
    if "入库" in blob:
        return "inflow"
    if "下泄" in blob or "出库" in blob:
        return "outflow"
    return "standard"


def _metric_group_root(metric: str) -> str:
    s = re.sub(r"^(?:全年|年度|年|本月|当月|累计|最大|最小|最高|最低|平均|年均|日均)", "", metric.strip())
    return s or metric.strip()


def build_aggregation_guard_notes(
    atomic_events: list[dict[str, Any]],
    retrieved_passages: list[dict[str, Any]],
    q_info: dict[str, Any],
) -> list[str]:
    """Generate deterministic pre-computed aggregation & temporal-abstention guardrails."""
    notes: list[str] = []

    # 1. Temporal / Numbered-Flood Abstention Pre-check
    req_years = q_info.get("explicit_years") or []
    if req_years:
        ev_years = set()
        for ev in atomic_events:
            if ev.get("time_start") and ev.get("time_end"):
                y1, y2 = int(ev["time_start"][:4]), int(ev["time_end"][:4])
                for y in range(y1, y2 + 1):
                    ev_years.add(y)
            if ev.get("year"):
                ev_years.add(int(ev["year"]))
        pas_blob = "\n".join(p["text"] for p in retrieved_passages)
        missing_years = [y for y in req_years if (y not in ev_years and f"{y}年" not in pas_blob and str(y) not in pas_blob)]
        if missing_years:
            notes.append(
                f"[时空一致性护栏告警] 问句请求年份 {missing_years} 在当前召回的结构化事件与原文切片中均未检索到记载！"
                "请严格核对原文：若原文明确说明未发生或确无该年份数据，必须如实拒答（如回答“报告未记载”），严禁使用其他年份数值替代。"
            )

    for yr_str, flood_tag in q_info.get("numbered_floods") or []:
        pas_blob = "\n".join(p["text"] for p in retrieved_passages)
        if "未发生编号洪水" in pas_blob and ("号洪水" in flood_tag):
            notes.append(
                f"[编号洪水护栏提示] 原文明确记载该年度“未发生编号洪水”，针对“{yr_str + '年' if yr_str else ''}{flood_tag}”的查询请据实说明未发生，切勿将普通洪水场次冒充编号洪水。"
            )

    if not q_info.get("is_aggregation_or_compare"):
        return notes

    # 2. Caliber-Isolated Numeric Grouping (Subject, MetricRoot, CaliberBucket, CanonUnit)
    buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for ev in atomic_events:
        v_node = ev.get("value_node") or {}
        num_base = v_node.get("num_val_base")
        if num_base is None:
            num_base = ev.get("num_val")
        canon_u = v_node.get("canon_unit") or ev.get("unit") or ""
        if num_base is None or not canon_u:
            continue
        subj = ev.get("subject") or ""
        m_root = _metric_group_root(ev.get("metric") or "")
        cal = _caliber_bucket(ev.get("metric") or "", ev.get("qualifier"))
        buckets[(subj, m_root, cal, canon_u)].append({**ev, "_num_base": float(num_base), "_canon_unit": canon_u})

    # Rank buckets by size and relevance, emit up to 4 cleanest multi-point groups
    ranked_groups = sorted(
        [(k, v) for k, v in buckets.items() if len(v) >= 2],
        key=lambda kv: -len(kv[1]),
    )[:4]

    for (subj, m_root, cal, canon_u), items in ranked_groups:
        # Deduplicate by (time_raw, _num_base)
        dedup_items: list[dict[str, Any]] = []
        seen_tv = set()
        for it in sorted(items, key=lambda x: (x.get("time_start") or "9999", x["node_id"])):
            tk = (it.get("time_raw") or "", round(it["_num_base"], 6))
            if tk not in seen_tv:
                seen_tv.add(tk)
                dedup_items.append(it)
        if len(dedup_items) < 2:
            continue

        max_it = max(dedup_items, key=lambda x: x["_num_base"])
        min_it = min(dedup_items, key=lambda x: x["_num_base"])
        first_it, last_it = dedup_items[0], dedup_items[-1]
        diff_val = last_it["_num_base"] - first_it["_num_base"]

        seq_str = "；".join(
            f"{it.get('time_raw') or it.get('year')}={it['value_raw']}{it['unit']}"
            + (f"({it['qualifier']})" if it.get("qualifier") else "")
            for it in dedup_items[:8]
        )
        summary = (
            f"[同口径结构化验算 | 主体={subj} | 指标族={m_root} | 口径={cal} | 基准单位={canon_u}] "
            f"序列: [{seq_str}] -> "
            f"最大值: {max_it.get('time_raw')} ({max_it['value_raw']}{max_it['unit']})；"
            f"最小值: {min_it.get('time_raw')} ({min_it['value_raw']}{min_it['unit']})"
        )
        if first_it is not last_it and first_it.get("time_start") != last_it.get("time_start"):
            summary += f"；首尾差值({last_it.get('time_raw')} - {first_it.get('time_raw')}): {diff_val:+.4g} {canon_u}"
        notes.append(summary)

    return notes


def retrieve_eemv_hipporag(
    engine: TMPPREngine,
    query: str,
    *,
    alpha: float = 0.5,
    beta: float = 1.5,
    top_k_events: int = 8,
    top_k_passages: int = 4,
    max_context_chars: int = 4500,
    use_passage_nodes: bool = True,
    use_atomic_closure: bool = True,
    use_aggregation_guard: bool = True,
    use_synonym_and_weak: bool = True,
    uniform_transition: bool = False,
) -> dict[str, Any]:
    """Full EEMV-HippoRAG retrieval with configurable ablation switches."""
    ppr_out = engine.run_ppr(
        query,
        alpha=alpha,
        beta=beta,
        use_passage_nodes=use_passage_nodes,
        use_synonym_and_weak=use_synonym_and_weak,
        uniform_transition=uniform_transition,
    )
    p = ppr_out["ppr_scores"]
    cos_sim = ppr_out["cos_sim"]
    q_info = ppr_out["query_info"]

    # Passage subgraph readout: min-max normalized PPR subgraph mass + dense passage anchor (HippoRAG 2 readout)
    pas_indices = np.where(engine.mask_passage)[0]
    raw_sub = np.array([float(p[idx]) if use_passage_nodes else 0.0 for idx in pas_indices], dtype=np.float32)
    pid_to_pos = {engine.nodes[idx]["node_id"]: pos for pos, idx in enumerate(pas_indices)}
    for ev_idx in np.where(engine.mask_event)[0]:
        ev_id = engine.nodes[ev_idx]["node_id"]
        pid = engine.event_to_passage.get(ev_id)
        if pid in pid_to_pos:
            raw_sub[pid_to_pos[pid]] += 0.5 * float(p[ev_idx])

    sub_ptp = float(raw_sub.max() - raw_sub.min())
    norm_sub = (raw_sub - raw_sub.min()) / sub_ptp if sub_ptp > 1e-12 else np.zeros_like(raw_sub)

    if use_passage_nodes:
        pas_dense = cos_sim[pas_indices]
        d_ptp = float(pas_dense.max() - pas_dense.min())
        norm_dense = (pas_dense - pas_dense.min()) / d_ptp if d_ptp > 1e-12 else np.zeros_like(pas_dense)
        combined_pas = 0.60 * norm_sub + 0.40 * norm_dense
    else:
        combined_pas = norm_sub

    pas_sub_mass = {engine.nodes[idx]["node_id"]: float(combined_pas[pos]) for pos, idx in enumerate(pas_indices)}
    pas_ranked_idx = [pas_indices[int(pos)] for pos in np.argsort(-combined_pas)]
    ranked_passage_ids = [engine.nodes[idx]["node_id"] for idx in pas_ranked_idx[:20]]

    # Standard Atomic Evidence-Chain Closure
    ev_indices = np.where(engine.mask_event)[0]
    top_ev_idx = ev_indices[np.argsort(-p[ev_indices])[:top_k_events]]

    atomic_events: list[dict[str, Any]] = []
    closure_passage_scores: dict[str, float] = {}
    if use_passage_nodes:
        for idx in pas_ranked_idx[:top_k_passages]:
            pid = engine.nodes[idx]["node_id"]
            closure_passage_scores[pid] = pas_sub_mass[pid]

    atomic_lines: list[str] = []
    for idx in top_ev_idx:
        ev = engine.nodes[idx]
        ev_id = ev["node_id"]
        vid = engine.event_to_value.get(ev_id)
        v_node = engine.nodes[engine.id2idx[vid]] if vid else {}
        pid = engine.event_to_passage.get(ev_id, ev.get("passage_id", ""))
        atomic_events.append({**ev, "value_node": v_node})
        if use_passage_nodes and pid:
            closure_passage_scores[pid] = max(closure_passage_scores.get(pid, 0.0), pas_sub_mass.get(pid, 0.0))

        qual_str = f"[{ev['qualifier']}]" if ev.get("qualifier") else ""
        atomic_lines.append(
            f"- [{pid}] {ev['subject']} | {ev['metric']}{qual_str} | {ev.get('time_raw')} | {ev['value_raw']}{ev['unit']}"
        )

    # Static facts & relations scored by sum of incident Entity + Metric + Value PPR scores
    scored_static: list[tuple[float, str, str]] = []
    for sf in engine.static_facts:
        sc = (
            float(p[engine.id2idx[sf["entity_id"]]])
            + float(p[engine.id2idx[sf["metric_id"]]])
            + float(p[engine.id2idx[sf["value_id"]]])
        )
        ent_t = engine.nodes[engine.id2idx[sf["entity_id"]]]["text"]
        met_t = engine.nodes[engine.id2idx[sf["metric_id"]]]["text"]
        val_t = engine.nodes[engine.id2idx[sf["value_id"]]]["text"]
        pid = sf["passage_id"]
        scored_static.append((sc, pid, f"- [静态|{pid}] {ent_t} | {met_t} = {val_t}"))

    for sr in engine.static_rels:
        sc = float(p[engine.id2idx[sr["src"]]]) + float(p[engine.id2idx[sr["dst"]]])
        s_t = engine.nodes[engine.id2idx[sr["src"]]]["text"]
        o_t = engine.nodes[engine.id2idx[sr["dst"]]]["text"]
        pid = sr.get("passage_id", "")
        scored_static.append((sc, pid, f"- [关系|{pid}] {s_t}—{sr['relation']}→{o_t}"))

    scored_static.sort(key=lambda x: -x[0])
    static_lines = []
    for sc, pid, sline in scored_static[:4]:
        if sc > 0:
            static_lines.append(sline)

    # Select final passages under character budget (reserve >= 2800 chars for passages)
    selected_passages: list[dict[str, Any]] = []
    if use_passage_nodes:
        ordered_pids = [pid for pid, _ in sorted(closure_passage_scores.items(), key=lambda kv: -kv[1])][:top_k_passages]
        for pid in ordered_pids:
            selected_passages.append(engine.nodes[engine.id2idx[pid]])
    else:
        ordered_pids = []

    guard_notes = (
        build_aggregation_guard_notes(atomic_events, selected_passages, q_info)
        if use_aggregation_guard
        else []
    )

    sections: list[str] = []
    if guard_notes:
        sections.append("【聚合与时空护栏提示】\n" + "\n".join(guard_notes[:3]))
    if static_lines:
        sections.append("【静态参数与关系】\n" + "\n".join(static_lines))
    if use_atomic_closure:
        if atomic_lines:
            sections.append("【EEMV 原子事件链】\n" + "\n".join(atomic_lines))
    else:
        valid_idx = np.where(~engine.mask_passage)[0]
        top_raw = valid_idx[np.argsort(-p[valid_idx])[: (top_k_events + top_k_passages * 2)]]
        raw_lines: list[str] = []
        used_chars = 0
        raw_budget = max(1200, max_context_chars - 2700)
        for idx in top_raw:
            n = engine.nodes[idx]
            line = f"[{n['node_type']} | {n['doc_id']}] {n['text']}"
            if used_chars + len(line) > raw_budget:
                break
            raw_lines.append(line)
            used_chars += len(line) + 1
        if raw_lines:
            sections.append("【碎片化节点文本】\n" + "\n".join(raw_lines))

    cur_ctx = "\n\n".join(sections)
    if selected_passages:
        pas_blocks: list[str] = []
        rem_budget = max(1800, max_context_chars - len(cur_ctx) - 30)
        used = 0
        for pnode in selected_passages:
            blk = f"[{pnode['node_id']} | {pnode['doc_id']} | {pnode['title']}]\n{pnode['text']}"
            if used + len(blk) > rem_budget and len(pas_blocks) >= 2:
                avail = rem_budget - used
                if avail >= 350:
                    pas_blocks.append(blk[:avail])
                break
            pas_blocks.append(blk[:rem_budget])
            used += len(blk) + 2
        if pas_blocks:
            sections.append("【关联原文切片（Passage）】\n" + "\n\n".join(pas_blocks))

    final_context = "\n\n".join(sections)[:max_context_chars]
    merged_rank = list(dict.fromkeys(ordered_pids + ranked_passage_ids))

    return {
        "context": final_context,
        "ranked_passage_ids": merged_rank[:20],
        "selected_passage_ids": ordered_pids,
        "guard_notes": guard_notes,
        "cpu_ms": ppr_out["cpu_ms"],
        "iterations": ppr_out["iterations"],
    }
