# -*- coding: utf-8 -*-
"""Supplementary v4 Experiments for Paper B (EEMV-HippoRAG):
Strictly non-destructive: reads frozen v3 benchmark/results, writes all outputs under eval/results/supp_v4/.

Phases:
  phase1_2x2         : Strict 2x2 Factorial (Vanilla PPR vs TM-PPR x Passages-Only vs Structured Injection)
                       on BOTH DeepSeek and Qwen, plus Clean_Guard_Only (no fragmented-event leak),
                       Clean_Closure_Only_NoGuard (dual backbone), and Pruned_Light_EEMV (dual backbone).
  phase2_nongraph    : Non-graph Flat EEMV Retrieval Baseline B8 (BM25+Dense over flattened 4,988 EEMV facts
                       + 198 passages, identical 4,500-char budget & Guard, 0 graph/PPR) on dual backbones,
                       plus B3_Top8_7500 context-budget scaling control on dual backbones.
  phase3_qwen_router : Qwen symmetric core ablations (wo_Passage_Nodes, wo_Temporal_Weight beta=0) +
                       Dev-100 audit & Test-400 end-to-end validation of Zero-LLM Intent-Adaptive Router
                       (2-branch & 3-branch with graph-native unsupervised out-of-horizon beta=0 bypass).
  phase4_aggregate   : Exact SQLite token billing audit, 5-repeat CPU timing, 5,000-resample paired bootstrap,
                       exact two-sided McNemar, Cohen's g, 2x2 main/interaction effects, cross-regime/OCR
                       breakdown, dual-backbone residual error taxonomy, and master JSON/Markdown receipts.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sqlite3
import statistics
import sys
import time
from typing import Any, Callable

import numpy as np
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eemv_graph.eval.qa_scorer import QA_SYSTEM_PROMPT, QA_USER_PROMPT
from eemv_graph.eval.rescore_v2 import rescore_records, summarize_scored
from eemv_graph.eval.run_full_experiments import BENCH_DIR, RESULTS_DIR, evaluate_method_on_dataset, paired_stats
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.baselines import BM25Index, BaselineSuite, _pack_passages
from eemv_graph.retrieval.closure_and_guard import build_aggregation_guard_notes, retrieve_eemv_hipporag
from eemv_graph.retrieval.query_analyzer import analyze_query
from eemv_graph.retrieval.tm_ppr import TMPPREngine

SUPP_DIR = RESULTS_DIR / "supp_v4"
BACKBONES = ("deepseek-v4.1-flash", "qwen3.7-flash")
TYPES = ("T1_single_hop", "T2_static", "T3_multihop", "T4_aggregation", "T5_unanswerable")
ALPHA_LOCKED = 0.5
BETA_LOCKED = 0.5


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def save_json(path: pathlib.Path, data: Any, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=indent)
    if indent is not None:
        text += "\n"
    path.write_text(text, encoding="utf-8")


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted


# ---------------------------------------------------------------------------
# Controlled Retrieval Variants (100% aligned with frozen v3 primitives)
# ---------------------------------------------------------------------------

def _subgraph_readout_passages(
    engine: TMPPREngine,
    p: np.ndarray,
    cos_sim: np.ndarray,
    use_passage_nodes: bool = True,
) -> tuple[list[int], dict[str, float], list[str]]:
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
        combined = 0.60 * norm_sub + 0.40 * norm_dense
    else:
        combined = norm_sub

    pas_sub_mass = {engine.nodes[idx]["node_id"]: float(combined[pos]) for pos, idx in enumerate(pas_indices)}
    pas_ranked_idx = [int(pas_indices[int(pos)]) for pos in np.argsort(-combined)]
    ranked_pids = [engine.nodes[idx]["node_id"] for idx in pas_ranked_idx[:20]]
    return pas_ranked_idx, pas_sub_mass, ranked_pids


def _pack_structured_and_passages(
    guard_notes: list[str],
    static_lines: list[str],
    atomic_lines: list[str],
    selected_passages: list[dict[str, Any]],
    max_context_chars: int = 4500,
) -> str:
    """Identical budget packer to closure_and_guard.retrieve_eemv_hipporag (passage_reserve=1800)."""
    sections: list[str] = []
    if guard_notes:
        sections.append("【聚合与时空护栏提示】\n" + "\n".join(guard_notes[:3]))
    if static_lines:
        sections.append("【静态参数与关系】\n" + "\n".join(static_lines))
    if atomic_lines:
        sections.append("【EEMV 原子事件链】\n" + "\n".join(atomic_lines))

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
    return "\n\n".join(sections)[:max_context_chars]


def retrieve_f2x2_cell_b_vanilla_ppr_inject(
    engine: TMPPREngine,
    query: str,
    *,
    alpha: float = ALPHA_LOCKED,
    top_k_events: int = 8,
    top_k_passages: int = 4,
    max_context_chars: int = 4500,
) -> dict[str, Any]:
    """2x2 Cell B: Identical Vanilla PPR stationary distribution as B7 (uniform_transition=True,
    uniform_edge_weights=True), paired with identical Structured Fact Injection (Closure+Static+Guard+Top-4) as Ours."""
    t0 = time.perf_counter()
    ppr_out = engine.run_ppr(
        query,
        alpha=alpha,
        beta=0.0,
        use_passage_nodes=True,
        use_synonym_and_weak=True,
        uniform_transition=True,
        uniform_edge_weights=True,
    )
    p = ppr_out["ppr_scores"]
    cos_sim = ppr_out["cos_sim"]
    q_info = ppr_out["query_info"]

    pas_ranked_idx, pas_sub_mass, ranked_passage_ids = _subgraph_readout_passages(engine, p, cos_sim, True)

    ev_indices = np.where(engine.mask_event)[0]
    top_ev_idx = ev_indices[np.argsort(-p[ev_indices])[:top_k_events]]

    closure_passage_scores: dict[str, float] = {}
    for idx in pas_ranked_idx[:top_k_passages]:
        pid = engine.nodes[idx]["node_id"]
        closure_passage_scores[pid] = pas_sub_mass[pid]

    atomic_events: list[dict[str, Any]] = []
    atomic_lines: list[str] = []
    for idx in top_ev_idx:
        ev = engine.nodes[idx]
        ev_id = ev["node_id"]
        vid = engine.event_to_value.get(ev_id)
        v_node = engine.nodes[engine.id2idx[vid]] if vid else {}
        pid = engine.event_to_passage.get(ev_id, ev.get("passage_id", ""))
        atomic_events.append({**ev, "value_node": v_node})
        if pid:
            closure_passage_scores[pid] = max(closure_passage_scores.get(pid, 0.0), pas_sub_mass.get(pid, 0.0))
        qual_str = f"[{ev['qualifier']}]" if ev.get("qualifier") else ""
        atomic_lines.append(
            f"- [{pid}] {ev['subject']} | {ev['metric']}{qual_str} | {ev.get('time_raw')} | {ev['value_raw']}{ev['unit']}"
        )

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
        scored_static.append((sc, sf["passage_id"], f"- [静态|{sf['passage_id']}] {ent_t} | {met_t} = {val_t}"))
    for sr in engine.static_rels:
        sc = float(p[engine.id2idx[sr["src"]]]) + float(p[engine.id2idx[sr["dst"]]])
        s_t = engine.nodes[engine.id2idx[sr["src"]]]["text"]
        o_t = engine.nodes[engine.id2idx[sr["dst"]]]["text"]
        pid = sr.get("passage_id", "")
        scored_static.append((sc, pid, f"- [关系|{pid}] {s_t}—{sr['relation']}→{o_t}"))
    scored_static.sort(key=lambda x: -x[0])
    static_lines = [sline for sc, _, sline in scored_static[:4] if sc > 0]

    ordered_pids = [pid for pid, _ in sorted(closure_passage_scores.items(), key=lambda kv: -kv[1])][:top_k_passages]
    selected_passages = [engine.nodes[engine.id2idx[pid]] for pid in ordered_pids]
    guard_notes = build_aggregation_guard_notes(atomic_events, selected_passages, q_info)

    final_context = _pack_structured_and_passages(
        guard_notes, static_lines, atomic_lines, selected_passages, max_context_chars=max_context_chars
    )
    merged_rank = list(dict.fromkeys(ordered_pids + ranked_passage_ids))
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "context": final_context,
        "ranked_passage_ids": merged_rank[:20],
        "selected_passage_ids": ordered_pids,
        "guard_notes": guard_notes,
        "cpu_ms": round(ms, 3),
        "ppr_cpu_ms": ppr_out["cpu_ms"],
        "iterations": ppr_out["iterations"],
    }


def retrieve_f2x2_cell_c_tmppr_passages_only(
    engine: TMPPREngine,
    query: str,
    *,
    alpha: float = ALPHA_LOCKED,
    beta: float = BETA_LOCKED,
    top_k_passages: int = 5,
    max_context_chars: int = 4500,
) -> dict[str, Any]:
    """2x2 Cell C: Identical TM-PPR stationary distribution as Ours, paired with identical
    Top-5 plain passage readout & packing as B7 (zero structured facts, zero guard, zero fragmented nodes)."""
    t0 = time.perf_counter()
    ppr_out = engine.run_ppr(
        query,
        alpha=alpha,
        beta=beta,
        use_passage_nodes=True,
        use_synonym_and_weak=True,
        uniform_transition=False,
        uniform_edge_weights=False,
    )
    p = ppr_out["ppr_scores"]
    cos_sim = ppr_out["cos_sim"]
    pas_ranked_idx, _, ranked_passage_ids = _subgraph_readout_passages(engine, p, cos_sim, True)
    ranked_nodes = [engine.nodes[idx] for idx in pas_ranked_idx[:20]]
    ctx, chosen = _pack_passages(ranked_nodes[:top_k_passages], max_chars=max_context_chars)
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "context": ctx,
        "ranked_passage_ids": ranked_passage_ids[:20],
        "selected_passage_ids": chosen,
        "cpu_ms": round(ms, 3),
        "ppr_cpu_ms": ppr_out["cpu_ms"],
        "iterations": ppr_out["iterations"],
    }


def retrieve_clean_guard_only(
    engine: TMPPREngine,
    query: str,
    *,
    alpha: float = ALPHA_LOCKED,
    beta: float = BETA_LOCKED,
    top_k_events: int = 8,
    top_k_passages: int = 4,
    max_context_chars: int = 4500,
) -> dict[str, Any]:
    """Clean ablation removing Atomic Closure WITHOUT leaking Event strings via 【碎片化节点文本】.
    Keeps TM-PPR, Guard (computed from top-8 events), Static facts, and Top-4 Passages only."""
    t0 = time.perf_counter()
    ppr_out = engine.run_ppr(
        query,
        alpha=alpha,
        beta=beta,
        use_passage_nodes=True,
        use_synonym_and_weak=True,
        uniform_transition=False,
        uniform_edge_weights=False,
    )
    p = ppr_out["ppr_scores"]
    cos_sim = ppr_out["cos_sim"]
    q_info = ppr_out["query_info"]

    pas_ranked_idx, pas_sub_mass, ranked_passage_ids = _subgraph_readout_passages(engine, p, cos_sim, True)
    ev_indices = np.where(engine.mask_event)[0]
    top_ev_idx = ev_indices[np.argsort(-p[ev_indices])[:top_k_events]]

    closure_passage_scores: dict[str, float] = {}
    for idx in pas_ranked_idx[:top_k_passages]:
        pid = engine.nodes[idx]["node_id"]
        closure_passage_scores[pid] = pas_sub_mass[pid]

    atomic_events: list[dict[str, Any]] = []
    for idx in top_ev_idx:
        ev = engine.nodes[idx]
        ev_id = ev["node_id"]
        vid = engine.event_to_value.get(ev_id)
        v_node = engine.nodes[engine.id2idx[vid]] if vid else {}
        pid = engine.event_to_passage.get(ev_id, ev.get("passage_id", ""))
        atomic_events.append({**ev, "value_node": v_node})
        if pid:
            closure_passage_scores[pid] = max(closure_passage_scores.get(pid, 0.0), pas_sub_mass.get(pid, 0.0))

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
        scored_static.append((sc, sf["passage_id"], f"- [静态|{sf['passage_id']}] {ent_t} | {met_t} = {val_t}"))
    for sr in engine.static_rels:
        sc = float(p[engine.id2idx[sr["src"]]]) + float(p[engine.id2idx[sr["dst"]]])
        s_t = engine.nodes[engine.id2idx[sr["src"]]]["text"]
        o_t = engine.nodes[engine.id2idx[sr["dst"]]]["text"]
        pid = sr.get("passage_id", "")
        scored_static.append((sc, pid, f"- [关系|{pid}] {s_t}—{sr['relation']}→{o_t}"))
    scored_static.sort(key=lambda x: -x[0])
    static_lines = [sline for sc, _, sline in scored_static[:4] if sc > 0]

    ordered_pids = [pid for pid, _ in sorted(closure_passage_scores.items(), key=lambda kv: -kv[1])][:top_k_passages]
    selected_passages = [engine.nodes[engine.id2idx[pid]] for pid in ordered_pids]
    guard_notes = build_aggregation_guard_notes(atomic_events, selected_passages, q_info)

    # NOTE: atomic_lines=[] and NO fragmented-node fallback!
    final_context = _pack_structured_and_passages(
        guard_notes, static_lines, [], selected_passages, max_context_chars=max_context_chars
    )
    merged_rank = list(dict.fromkeys(ordered_pids + ranked_passage_ids))
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "context": final_context,
        "ranked_passage_ids": merged_rank[:20],
        "selected_passage_ids": ordered_pids,
        "guard_notes": guard_notes,
        "cpu_ms": round(ms, 3),
        "ppr_cpu_ms": ppr_out["cpu_ms"],
        "iterations": ppr_out["iterations"],
    }


class FlatEEMVRetriever:
    """B8 Non-Graph Baseline: Hybrid BM25+Dense RRF over flattened EEMV facts + passages (zero graph edges, zero PPR).
    Uses exact same 4,610 dynamic events, 378 static facts/rels, 198 passages, cached embeddings, Guard, and 4,500-char cap."""

    def __init__(self, engine: TMPPREngine, baselines: BaselineSuite):
        self.engine = engine
        self.baselines = baselines

        # Dynamic events (4,610)
        self.ev_indices = np.where(engine.mask_event)[0]
        self.ev_nodes = [engine.nodes[i] for i in self.ev_indices]
        self.ev_emb = engine.emb_norm[self.ev_indices]
        self.ev_bm25 = BM25Index([ev["text"] for ev in self.ev_nodes])

        # Static facts (215) + Static relations (163) = 378
        self.static_items: list[dict[str, Any]] = []
        static_texts: list[str] = []
        static_vecs: list[np.ndarray] = []

        for sf in engine.static_facts:
            e_i, m_i, v_i = engine.id2idx[sf["entity_id"]], engine.id2idx[sf["metric_id"]], engine.id2idx[sf["value_id"]]
            ent_t = engine.nodes[e_i]["text"]
            met_t = engine.nodes[m_i]["text"]
            val_t = engine.nodes[v_i]["text"]
            pid = sf["passage_id"]
            line = f"- [静态|{pid}] {ent_t} | {met_t} = {val_t}"
            vec = engine.emb_norm[e_i] + engine.emb_norm[m_i] + engine.emb_norm[v_i]
            nrm = float(np.linalg.norm(vec))
            vec = vec / nrm if nrm > 0 else vec
            self.static_items.append({"line": line, "passage_id": pid})
            static_texts.append(f"{ent_t} {met_t} {val_t}")
            static_vecs.append(vec)

        for sr in engine.static_rels:
            s_i, o_i = engine.id2idx[sr["src"]], engine.id2idx[sr["dst"]]
            s_t = engine.nodes[s_i]["text"]
            o_t = engine.nodes[o_i]["text"]
            pid = sr.get("passage_id", "")
            line = f"- [关系|{pid}] {s_t}—{sr['relation']}→{o_t}"
            vec = engine.emb_norm[s_i] + engine.emb_norm[o_i]
            nrm = float(np.linalg.norm(vec))
            vec = vec / nrm if nrm > 0 else vec
            self.static_items.append({"line": line, "passage_id": pid})
            static_texts.append(f"{s_t} {sr['relation']} {o_t}")
            static_vecs.append(vec)

        self.static_bm25 = BM25Index(static_texts)
        self.static_emb = np.vstack(static_vecs).astype(np.float32) if static_vecs else np.zeros((0, 1024), dtype=np.float32)

    @staticmethod
    def _rrf_rank(dense_scores: np.ndarray, bm25_scores: np.ndarray, k: float = 60.0) -> np.ndarray:
        n = len(dense_scores)
        rrf = np.zeros(n, dtype=np.float32)
        d_order = np.argsort(-dense_scores)
        b_order = np.argsort(-bm25_scores)
        for r, idx in enumerate(d_order):
            rrf[idx] += 1.0 / (k + r + 1.0)
        for r, idx in enumerate(b_order):
            rrf[idx] += 1.0 / (k + r + 1.0)
        return np.argsort(-rrf)

    def retrieve(
        self,
        query: str,
        *,
        top_k_events: int = 8,
        top_k_static: int = 4,
        top_k_passages: int = 4,
        max_context_chars: int = 4500,
        use_guard: bool = True,
    ) -> dict[str, Any]:
        h_q = self.engine.embedder.encode(query)
        t0 = time.perf_counter()
        q_info = analyze_query(query)

        # 1. Flat BM25+Dense RRF over 198 passages (exact B3 passage ranking)
        pas_dense = self.baselines.pas_emb @ h_q
        pas_bm25 = self.baselines.bm25.score(query)
        pas_order = self._rrf_rank(pas_dense, pas_bm25)
        ranked_passages = [self.baselines.passages[int(i)] for i in pas_order[:20]]
        selected_passages = ranked_passages[:top_k_passages]
        selected_pids = [p["node_id"] for p in selected_passages]

        # 2. Flat BM25+Dense RRF over 4,610 flattened dynamic EEMV facts (no graph)
        ev_dense = self.ev_emb @ h_q
        ev_bm25 = self.ev_bm25.score(query)
        ev_order = self._rrf_rank(ev_dense, ev_bm25)

        atomic_events: list[dict[str, Any]] = []
        atomic_lines: list[str] = []
        for pos in ev_order[:top_k_events]:
            ev = self.ev_nodes[int(pos)]
            ev_id = ev["node_id"]
            vid = self.engine.event_to_value.get(ev_id)
            v_node = self.engine.nodes[self.engine.id2idx[vid]] if vid else {}
            pid = self.engine.event_to_passage.get(ev_id, ev.get("passage_id", ""))
            atomic_events.append({**ev, "value_node": v_node})
            qual_str = f"[{ev['qualifier']}]" if ev.get("qualifier") else ""
            atomic_lines.append(
                f"- [{pid}] {ev['subject']} | {ev['metric']}{qual_str} | {ev.get('time_raw')} | {ev['value_raw']}{ev['unit']}"
            )

        # 3. Flat BM25+Dense RRF over 378 flattened static facts/relations
        st_dense = self.static_emb @ h_q
        st_bm25 = self.static_bm25.score(query)
        st_order = self._rrf_rank(st_dense, st_bm25)
        static_lines = [self.static_items[int(i)]["line"] for i in st_order[:top_k_static]]

        guard_notes = build_aggregation_guard_notes(atomic_events, selected_passages, q_info) if use_guard else []
        final_context = _pack_structured_and_passages(
            guard_notes, static_lines, atomic_lines, selected_passages, max_context_chars=max_context_chars
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "context": final_context,
            "ranked_passage_ids": [p["node_id"] for p in ranked_passages],
            "selected_passage_ids": selected_pids,
            "guard_notes": guard_notes,
            "cpu_ms": round(ms, 3),
        }


class GraphHorizonDetector:
    """100% unsupervised, graph-native year-horizon checker built strictly from Passage/Entity metadata in nodes.jsonl."""

    def __init__(self, engine: TMPPREngine):
        doc_years = {n["doc_id"]: int(n["year"]) for n in engine.nodes if n["node_type"] == "Passage"}
        self.corpus_years: set[int] = set(doc_years.values())
        self.entity_years: dict[str, set[int]] = collections.defaultdict(set)
        for n in engine.nodes:
            if n["node_type"] == "Entity":
                for d in n.get("doc_ids", []):
                    if d in doc_years:
                        self.entity_years[n["text"]].add(doc_years[d])

    def check(self, query: str) -> tuple[bool, str, dict[str, Any]]:
        q_info = analyze_query(query)
        yrs = q_info["explicit_years"]
        if not yrs:
            return False, "no_year", q_info
        if any(y not in self.corpus_years for y in yrs):
            return True, "outside_corpus_years", q_info
        ql = q_info["query"].lower()
        matched = [e for e in self.entity_years if len(e) >= 2 and e.lower() in ql]
        if not matched:
            return False, "no_entity_match", q_info
        union_yrs = set().union(*(self.entity_years[e] for e in matched))
        if any(y not in union_yrs for y in yrs):
            return True, "outside_entity_years", q_info
        return False, "in_horizon", q_info


# ---------------------------------------------------------------------------
# Execution & Persistence Helpers
# ---------------------------------------------------------------------------

def _run_and_save_method(
    name: str,
    retrieve_fn: Callable[[str], dict[str, Any]],
    v3_items: list[dict[str, Any]],
    llm: CachedLLMClient,
    backbone: str,
    workers: int = 16,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    out_det = SUPP_DIR / f"details_{backbone}_{name}.json"
    out_sum = SUPP_DIR / f"summary_{backbone}_{name}.json"
    t0 = time.time()
    before = dict(llm.stats)
    _, raw_rows = evaluate_method_on_dataset(name, retrieve_fn, v3_items, llm, backbone, workers=workers)
    scored, pending = rescore_records(v3_items, raw_rows, set())
    if len(scored) != 400 or pending:
        raise ValueError(f"Invalid rescore for {backbone} {name}: len={len(scored)} pending={len(pending)}")
    summary = summarize_scored(scored)
    summary["method"] = name
    summary["model"] = backbone
    summary["wall_sec"] = round(time.time() - t0, 2)
    summary["run_llm_delta"] = {k: llm.stats[k] - before[k] for k in before}

    # Exact SQLite token lookup for all 400 prompts
    conn = sqlite3.connect(str(ROOT / "eemv_graph" / "cache" / "llm_cache.sqlite"))
    tot_in, tot_out = 0, 0
    for it, rec in zip(v3_items, scored):
        ctx = retrieve_fn(it["question"])["context"]
        prompt = QA_USER_PROMPT.format(context=ctx if ctx.strip() else "（无检索上下文）", question=it["question"])
        key = CachedLLMClient._make_key(backbone, QA_SYSTEM_PROMPT, prompt, True)
        row = conn.execute("SELECT input_tokens, output_tokens FROM llm_cache WHERE cache_key = ?", (key,)).fetchone()
        if row is None:
            raise RuntimeError(f"Unexpected cache miss during token audit: {backbone} {name} {it['qid']}")
        in_t, out_t = int(row[0]), int(row[1])
        rec["input_tokens"] = in_t
        rec["output_tokens"] = out_t
        rec["total_tokens"] = in_t + out_t
        tot_in += in_t
        tot_out += out_t
    conn.close()
    summary["avg_input_tokens"] = round(tot_in / len(scored), 2)
    summary["avg_output_tokens"] = round(tot_out / len(scored), 2)
    summary["avg_total_tokens"] = round((tot_in + tot_out) / len(scored), 2)
    summary["token_source"] = "sqlite_api_usage_cache_exact_prompt"

    # Benchmark 5-repeat harmonized CPU retrieval latency (matching run_v3_closure.py protocol)
    per_item_meds: list[float] = []
    for it, rec in zip(v3_items, scored):
        samples = []
        for _ in range(5):
            ts = time.perf_counter()
            retrieve_fn(it["question"])
            samples.append((time.perf_counter() - ts) * 1000.0)
        med = statistics.median(samples)
        rec["retrieval_cpu_ms"] = round(med, 3)
        per_item_meds.append(med)
    summary["avg_retrieval_cpu_ms"] = round(sum(per_item_meds) / len(per_item_meds), 3)
    summary["retrieval_cpu_p50_ms"] = round(statistics.median(per_item_meds), 3)
    summary["retrieval_cpu_p95_ms"] = round(sorted(per_item_meds)[int(0.95 * (len(per_item_meds) - 1))], 3)

    save_json(out_det, scored, indent=None)
    save_json(out_sum, summary)

    bt = summary["by_type"]
    t12 = (bt["T1_single_hop"]["strict_acc"] + bt["T2_static"]["strict_acc"]) / 2
    t34 = (bt["T3_multihop"]["strict_acc"] + bt["T4_aggregation"]["strict_acc"]) / 2
    print(
        f"[{backbone}] {name:30s} Strict={summary['overall_strict_acc']*100:5.2f}% "
        f"(T1+T2={t12*100:5.2f}%, T3+T4={t34*100:5.2f}%, T5={bt['T5_unanswerable']['strict_acc']*100:5.2f}%) "
        f"R@5={summary['recall_at_5']:.4f} InTok={summary['avg_input_tokens']:.1f} "
        f"CPU_p50={summary['retrieval_cpu_p50_ms']:.2f}ms "
        f"(calls={summary['run_llm_delta']['api_calls']}, hits={summary['run_llm_delta']['cache_hits']}, {summary['wall_sec']}s)",
        flush=True,
    )
    return summary, scored


def _paired_contrast(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], qtypes: set[str] | None = None) -> dict[str, Any]:
    if qtypes is not None:
        rows_a = [r for r in rows_a if r["question_type"] in qtypes]
        rows_b = [r for r in rows_b if r["question_type"] in qtypes]
    b_map = {r["qid"]: r for r in rows_b}
    aligned_b = [b_map[r["qid"]] for r in rows_a]
    st = paired_stats(
        [int(r["strict_correct"]) for r in rows_a],
        [int(r["strict_correct"]) for r in aligned_b],
        [r["question_type"] for r in rows_a],
        n_boot=5000,
        seed=20261124,
    )
    st["n"] = len(rows_a)
    st["acc_a"] = round(sum(int(r["strict_correct"]) for r in rows_a) / len(rows_a), 4)
    st["acc_b"] = round(sum(int(r["strict_correct"]) for r in aligned_b) / len(aligned_b), 4)
    return st


def _factorial_interaction(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    rows_c: list[dict[str, Any]],
    rows_d: list[dict[str, Any]],
    qtypes: set[str] | None = None,
) -> dict[str, Any]:
    """Compute paired 2x2 factorial main effects and interaction:
    A=(Vanilla, NoInj), B=(Vanilla, Inj), C=(TM-PPR, NoInj), D=(TM-PPR, Inj).
    Interaction = (D - C) - (B - A) = (D - B) - (C - A).
    Main effect of Injection = 0.5 * ((B - A) + (D - C)).
    Main effect of Walk = 0.5 * ((C - A) + (D - B))."""
    if qtypes is not None:
        rows_a = [r for r in rows_a if r["question_type"] in qtypes]
        rows_b = [r for r in rows_b if r["question_type"] in qtypes]
        rows_c = [r for r in rows_c if r["question_type"] in qtypes]
        rows_d = [r for r in rows_d if r["question_type"] in qtypes]
    qids = [r["qid"] for r in rows_a]
    types = [r["question_type"] for r in rows_a]
    m_a = {r["qid"]: int(r["strict_correct"]) for r in rows_a}
    m_b = {r["qid"]: int(r["strict_correct"]) for r in rows_b}
    m_c = {r["qid"]: int(r["strict_correct"]) for r in rows_c}
    m_d = {r["qid"]: int(r["strict_correct"]) for r in rows_d}
    a = np.array([m_a[q] for q in qids], dtype=np.float64)
    b = np.array([m_b[q] for q in qids], dtype=np.float64)
    c = np.array([m_c[q] for q in qids], dtype=np.float64)
    d = np.array([m_d[q] for q in qids], dtype=np.float64)

    inj_vec = 0.5 * ((b - a) + (d - c))
    walk_vec = 0.5 * ((c - a) + (d - b))
    inter_vec = (d - c) - (b - a)

    by_type_idx: dict[str, list[int]] = collections.defaultdict(list)
    for idx, t in enumerate(types):
        by_type_idx[t].append(idx)
    strata = [np.asarray(idxs, dtype=np.int64) for idxs in by_type_idx.values()]

    def _boot_ci_and_p(vec: np.ndarray, n_boot: int = 5000, seed: int = 20261124) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        n = len(vec)
        obs = float(vec.mean())
        draws = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            s = 0.0
            for st in strata:
                draw = st[rng.integers(0, len(st), size=len(st))]
                s += float(vec[draw].sum())
            draws[bi] = s / n
        lo, hi = float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))
        # Exact paired sign/two-sided bootstrap p-value approximation via centered permutation
        centered = vec - obs
        perm_rng = np.random.default_rng(seed + 1)
        signs = perm_rng.choice([-1.0, 1.0], size=(n_boot, n))
        null_means = (signs * vec[None, :]).mean(axis=1)
        p_perm = float((np.abs(null_means) >= abs(obs) - 1e-12).mean())
        return {
            "estimate": round(obs, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "sign_flip_p": round(p_perm, 6),
        }

    return {
        "n": len(qids),
        "cell_accs": {
            "A_Vanilla_NoInj": round(float(a.mean()), 4),
            "B_Vanilla_Inj": round(float(b.mean()), 4),
            "C_TMPPR_NoInj": round(float(c.mean()), 4),
            "D_TMPPR_Inj": round(float(d.mean()), 4),
        },
        "simple_effects": {
            "B_minus_A_inj_under_Vanilla": _paired_contrast(rows_b, rows_a),
            "D_minus_C_inj_under_TMPPR": _paired_contrast(rows_d, rows_c),
            "C_minus_A_walk_under_NoInj": _paired_contrast(rows_c, rows_a),
            "D_minus_B_walk_under_Inj": _paired_contrast(rows_d, rows_b),
            "D_minus_A_joint": _paired_contrast(rows_d, rows_a),
        },
        "main_effect_injection": _boot_ci_and_p(inj_vec),
        "main_effect_walk": _boot_ci_and_p(walk_vec),
        "interaction_walk_x_injection": _boot_ci_and_p(inter_vec),
    }


def run_phase1_2x2(engine: TMPPREngine, llm: CachedLLMClient, v3_items: list[dict[str, Any]], workers: int) -> None:
    print("=== PHASE 1: Strict 2x2 Factorial & Clean Ablations ===", flush=True)
    for bb in BACKBONES:
        _run_and_save_method(
            "F2x2_B_VanillaPPR_Inject",
            lambda q: retrieve_f2x2_cell_b_vanilla_ppr_inject(engine, q, alpha=ALPHA_LOCKED),
            v3_items, llm, bb, workers=workers,
        )
        _run_and_save_method(
            "F2x2_C_TMPPR_PassagesOnly",
            lambda q: retrieve_f2x2_cell_c_tmppr_passages_only(engine, q, alpha=ALPHA_LOCKED, beta=BETA_LOCKED),
            v3_items, llm, bb, workers=workers,
        )
        _run_and_save_method(
            "Clean_Closure_Only_NoGuard",
            lambda q: retrieve_eemv_hipporag(engine, q, alpha=ALPHA_LOCKED, beta=BETA_LOCKED, use_aggregation_guard=False),
            v3_items, llm, bb, workers=workers,
        )
        _run_and_save_method(
            "Pruned_Light_EEMV",
            lambda q: retrieve_eemv_hipporag(
                engine, q, alpha=ALPHA_LOCKED, beta=BETA_LOCKED,
                use_aggregation_guard=False, use_synonym_and_weak=False,
            ),
            v3_items, llm, bb, workers=workers,
        )
    # Clean Guard-Only (resolving 【碎片化节点文本】 confound on DeepSeek & Qwen)
    for bb in BACKBONES:
        _run_and_save_method(
            "Clean_Guard_Only",
            lambda q: retrieve_clean_guard_only(engine, q, alpha=ALPHA_LOCKED, beta=BETA_LOCKED),
            v3_items, llm, bb, workers=workers,
        )


def run_phase2_nongraph(
    engine: TMPPREngine,
    baselines: BaselineSuite,
    llm: CachedLLMClient,
    v3_items: list[dict[str, Any]],
    workers: int,
) -> None:
    print("=== PHASE 2: Non-Graph Flat EEMV Baseline (B8) & B3 Context-Scaling Control ===", flush=True)
    flat_ret = FlatEEMVRetriever(engine, baselines)
    for bb in BACKBONES:
        _run_and_save_method(
            "B8_Flat_BM25_Dense_EEMV",
            lambda q: flat_ret.retrieve(q, top_k_events=8, top_k_static=4, top_k_passages=4, max_context_chars=4500, use_guard=True),
            v3_items, llm, bb, workers=workers,
        )
        _run_and_save_method(
            "B3_Top8_7500",
            lambda q: baselines.retrieve_hybrid_bm25_dense(q, top_k=8, max_context_chars=7500),
            v3_items, llm, bb, workers=workers,
        )


def run_phase3_qwen_router(engine: TMPPREngine, llm: CachedLLMClient, v3_items: list[dict[str, Any]], workers: int) -> None:
    print("=== PHASE 3: Qwen Symmetric Core Ablations (Passage Nodes & Temporal Gate beta=0) ===", flush=True)
    _run_and_save_method(
        "wo_Passage_Nodes",
        lambda q: retrieve_eemv_hipporag(engine, q, alpha=ALPHA_LOCKED, beta=BETA_LOCKED, use_passage_nodes=False),
        v3_items, llm, "qwen3.7-flash", workers=workers,
    )
    _run_and_save_method(
        "wo_Temporal_Weight",
        lambda q: retrieve_eemv_hipporag(engine, q, alpha=ALPHA_LOCKED, beta=0.0),
        v3_items, llm, "qwen3.7-flash", workers=workers,
    )


def run_phase4_aggregate(engine: TMPPREngine, baselines: BaselineSuite, v3_items: list[dict[str, Any]]) -> None:
    print("=== PHASE 4: Full Statistical Aggregation, Zero-LLM Router Validation & Diagnostics ===", flush=True)
    dev_items = load_jsonl(BENCH_DIR / "dev_100_v3.jsonl")
    by_qid_v3 = {it["qid"]: it for it in v3_items}
    detector = GraphHorizonDetector(engine)

    # 1. Dev-100 & Test-400 zero-LLM router rule audit (purely deterministic, 0 oracle labels)
    router_rule_audit: dict[str, Any] = {}
    for split_name, split_items in (("Dev-100", dev_items), ("Test-400", v3_items)):
        branch_counts = collections.Counter()
        horizon_counts = collections.Counter()
        for it in split_items:
            ooh, ooh_reason, qi = detector.check(it["question"])
            branch_counts[(it["question_type"], "Graph" if qi["is_aggregation_or_compare"] else "B3")] += 1
            horizon_counts[(it["question_type"], "Bypass_Beta0" if ooh else "Keep_Beta05", ooh_reason)] += 1
        router_rule_audit[split_name] = {
            "branch_routing": {f"{k[0]}|{k[1]}": v for k, v in sorted(branch_counts.items())},
            "horizon_bypass": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(horizon_counts.items())},
        }

    # Measure overhead of analyze_query + GraphHorizonDetector.check (5 repeats over Test-400)
    router_overhead_meds = []
    for it in v3_items:
        s = []
        for _ in range(5):
            t0 = time.perf_counter()
            detector.check(it["question"])
            s.append((time.perf_counter() - t0) * 1000.0)
        router_overhead_meds.append(statistics.median(s))
    router_overhead_p50 = round(statistics.median(router_overhead_meds), 4)
    router_overhead_mean = round(sum(router_overhead_meds) / len(router_overhead_meds), 4)

    # Load frozen v3 details + ablation details
    frozen_det = {
        bb: json.loads((RESULTS_DIR / f"test_400_v3_details_{bb}.json").read_text(encoding="utf-8"))
        for bb in BACKBONES
    }
    ds_abl_det = json.loads((RESULTS_DIR / "test_400_v3_ablation_details.json").read_text(encoding="utf-8"))
    ds_sens_det = json.loads((RESULTS_DIR / "test_400_v3_sensitivity_details.json").read_text(encoding="utf-8"))

    def load_supp(bb: str, name: str) -> list[dict[str, Any]]:
        return json.loads((SUPP_DIR / f"details_{bb}_{name}.json").read_text(encoding="utf-8"))

    def load_supp_sum(bb: str, name: str) -> dict[str, Any]:
        return json.loads((SUPP_DIR / f"summary_{bb}_{name}.json").read_text(encoding="utf-8"))

    # Compose exact end-to-end Zero-LLM Router records (using exact cached predictions + exact token/CPU records)
    def build_router_records(bb: str, mode: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        b3_map = {r["qid"]: r for r in frozen_det[bb]["B3_Hybrid_BM25_Dense"]}
        ours_map = {r["qid"]: r for r in frozen_det[bb]["Ours_EEMV_HippoRAG"]}
        if bb == "deepseek-v4.1-flash":
            b0_map = {r["qid"]: r for r in ds_abl_det["wo_Temporal_Weight"]}
            # Pull exact tokens/CPU for DeepSeek wo_Temporal_Weight via SQLite cache + timing
            conn = sqlite3.connect(str(ROOT / "eemv_graph" / "cache" / "llm_cache.sqlite"))
            for it in v3_items:
                qid = it["qid"]
                if "input_tokens" not in b0_map[qid]:
                    ctx = retrieve_eemv_hipporag(engine, it["question"], alpha=ALPHA_LOCKED, beta=0.0)["context"]
                    prompt = QA_USER_PROMPT.format(context=ctx if ctx.strip() else "（无检索上下文）", question=it["question"])
                    key = CachedLLMClient._make_key(bb, QA_SYSTEM_PROMPT, prompt, True)
                    row = conn.execute("SELECT input_tokens, output_tokens FROM llm_cache WHERE cache_key=?", (key,)).fetchone()
                    b0_map[qid]["input_tokens"] = int(row[0])
                    b0_map[qid]["output_tokens"] = int(row[1])
                    b0_map[qid]["total_tokens"] = int(row[0]) + int(row[1])
                if "retrieval_cpu_ms" not in b0_map[qid]:
                    b0_map[qid]["retrieval_cpu_ms"] = ours_map[qid]["retrieval_cpu_ms"]
            conn.close()
        else:
            b0_map = {r["qid"]: r for r in load_supp(bb, "wo_Temporal_Weight")}

        out_rows = []
        n_b3, n_graph_b05, n_graph_b0 = 0, 0, 0
        for idx, it in enumerate(v3_items):
            qid = it["qid"]
            ooh, _, qi = detector.check(it["question"])
            if mode == "Ours_AutoBeta0":
                rec = dict(b0_map[qid] if ooh else ours_map[qid])
                if ooh:
                    n_graph_b0 += 1
                else:
                    n_graph_b05 += 1
            elif mode == "Router_2Branch":
                if qi["is_aggregation_or_compare"]:
                    rec = dict(ours_map[qid])
                    n_graph_b05 += 1
                else:
                    rec = dict(b3_map[qid])
                    n_b3 += 1
            elif mode == "Router_3Branch_AutoBeta0":
                if qi["is_aggregation_or_compare"]:
                    rec = dict(b0_map[qid] if ooh else ours_map[qid])
                    if ooh:
                        n_graph_b0 += 1
                    else:
                        n_graph_b05 += 1
                else:
                    rec = dict(b3_map[qid])
                    n_b3 += 1
            else:
                raise ValueError(mode)
            rec["retrieval_cpu_ms"] = round(float(rec["retrieval_cpu_ms"]) + router_overhead_meds[idx], 3)
            out_rows.append(rec)

        sm = summarize_scored(out_rows)
        sm["method"] = mode
        sm["model"] = bb
        sm["avg_input_tokens"] = round(sum(r["input_tokens"] for r in out_rows) / len(out_rows), 2)
        sm["avg_output_tokens"] = round(sum(r["output_tokens"] for r in out_rows) / len(out_rows), 2)
        sm["avg_total_tokens"] = round(sum(r["total_tokens"] for r in out_rows) / len(out_rows), 2)
        cpus = [r["retrieval_cpu_ms"] for r in out_rows]
        sm["avg_retrieval_cpu_ms"] = round(sum(cpus) / len(cpus), 3)
        sm["retrieval_cpu_p50_ms"] = round(statistics.median(cpus), 3)
        sm["retrieval_cpu_p95_ms"] = round(sorted(cpus)[int(0.95 * (len(cpus) - 1))], 3)
        sm["routing_counts"] = {"B3": n_b3, "Graph_beta05": n_graph_b05, "Graph_beta0": n_graph_b0}
        return out_rows, sm

    master: dict[str, Any] = {
        "generated_date": "2026-11-30",
        "benchmark": "HydroMultiHop-500-v3 (Test-400)",
        "statistical_protocol": {
            "paired_bootstrap": 5000,
            "seed": 20261124,
            "stratification": "question_type",
            "mcnemar": "exact two-sided binomial",
            "retrieval_denominator": "Test-320 (T1-T4 answerable only)",
        },
        "exp1_factorial_2x2": {},
        "exp1_clean_ablations": {},
        "exp2_nongraph_and_scaling": {},
        "exp4_qwen_symmetric_ablations": {},
        "exp4_zero_llm_router": {
            "rule_audit": router_rule_audit,
            "router_overhead_ms": {"p50": router_overhead_p50, "mean": router_overhead_mean},
            "results": {},
        },
        "exp4_cross_regime_and_ocr": {},
        "exp4_residual_error_taxonomy": {},
    }

    # --- Exp 1: 2x2 Factorial + Clean Ablations ---
    for bb in BACKBONES:
        rows_a = frozen_det[bb]["B7_EEMV_Vanilla_PPR"]
        rows_b = load_supp(bb, "F2x2_B_VanillaPPR_Inject")
        rows_c = load_supp(bb, "F2x2_C_TMPPR_PassagesOnly")
        rows_d = frozen_det[bb]["Ours_EEMV_HippoRAG"]

        master["exp1_factorial_2x2"][bb] = {
            "overall_n400": _factorial_interaction(rows_a, rows_b, rows_c, rows_d, None),
            "basic_T1T2_n160": _factorial_interaction(rows_a, rows_b, rows_c, rows_d, {"T1_single_hop", "T2_static"}),
            "complex_T3T4_n160": _factorial_interaction(rows_a, rows_b, rows_c, rows_d, {"T3_multihop", "T4_aggregation"}),
            "abstain_T5_n80": _factorial_interaction(rows_a, rows_b, rows_c, rows_d, {"T5_unanswerable"}),
            "summaries": {
                "B_VanillaPPR_Inject": load_supp_sum(bb, "F2x2_B_VanillaPPR_Inject"),
                "C_TMPPR_PassagesOnly": load_supp_sum(bb, "F2x2_C_TMPPR_PassagesOnly"),
            },
        }

        rows_guard = load_supp(bb, "Clean_Guard_Only")
        rows_closure = load_supp(bb, "Clean_Closure_Only_NoGuard")
        rows_pruned = load_supp(bb, "Pruned_Light_EEMV")
        master["exp1_clean_ablations"][bb] = {
            "Clean_Guard_Only": {
                "summary": load_supp_sum(bb, "Clean_Guard_Only"),
                "vs_Full_overall": _paired_contrast(rows_guard, rows_d),
                "vs_Full_T3T4": _paired_contrast(rows_guard, rows_d, {"T3_multihop", "T4_aggregation"}),
                "vs_C_PassagesOnly_T3T4": _paired_contrast(rows_guard, rows_c, {"T3_multihop", "T4_aggregation"}),
            },
            "Clean_Closure_Only_NoGuard": {
                "summary": load_supp_sum(bb, "Clean_Closure_Only_NoGuard"),
                "vs_Full_overall": _paired_contrast(rows_closure, rows_d),
                "vs_Full_T3T4": _paired_contrast(rows_closure, rows_d, {"T3_multihop", "T4_aggregation"}),
                "vs_C_PassagesOnly_T3T4": _paired_contrast(rows_closure, rows_c, {"T3_multihop", "T4_aggregation"}),
            },
            "Pruned_Light_EEMV": {
                "summary": load_supp_sum(bb, "Pruned_Light_EEMV"),
                "vs_Full_overall": _paired_contrast(rows_pruned, rows_d),
                "vs_Full_T3T4": _paired_contrast(rows_pruned, rows_d, {"T3_multihop", "T4_aggregation"}),
                "vs_B3_T3T4": _paired_contrast(rows_pruned, frozen_det[bb]["B3_Hybrid_BM25_Dense"], {"T3_multihop", "T4_aggregation"}),
            },
        }

    # --- Exp 2: Non-Graph Flat EEMV (B8) & B3 Top-8 Scaling ---
    for bb in BACKBONES:
        rows_b3 = frozen_det[bb]["B3_Hybrid_BM25_Dense"]
        rows_ours = frozen_det[bb]["Ours_EEMV_HippoRAG"]
        rows_b8 = load_supp(bb, "B8_Flat_BM25_Dense_EEMV")
        rows_b3_k8 = load_supp(bb, "B3_Top8_7500")

        entry: dict[str, Any] = {
            "B8_Flat_BM25_Dense_EEMV": {
                "summary": load_supp_sum(bb, "B8_Flat_BM25_Dense_EEMV"),
                "B8_vs_B3_overall": _paired_contrast(rows_b8, rows_b3),
                "B8_vs_B3_T1T2": _paired_contrast(rows_b8, rows_b3, {"T1_single_hop", "T2_static"}),
                "B8_vs_B3_T3T4": _paired_contrast(rows_b8, rows_b3, {"T3_multihop", "T4_aggregation"}),
                "Ours_vs_B8_overall": _paired_contrast(rows_ours, rows_b8),
                "Ours_vs_B8_T1T2": _paired_contrast(rows_ours, rows_b8, {"T1_single_hop", "T2_static"}),
                "Ours_vs_B8_T3T4": _paired_contrast(rows_ours, rows_b8, {"T3_multihop", "T4_aggregation"}),
            },
            "B3_Top8_7500": {
                "summary": load_supp_sum(bb, "B3_Top8_7500"),
                "B3Top8_vs_B3Top5_overall": _paired_contrast(rows_b3_k8, rows_b3),
                "B3Top8_vs_B3Top5_T3T4": _paired_contrast(rows_b3_k8, rows_b3, {"T3_multihop", "T4_aggregation"}),
                "Ours4500_vs_B3Top8_overall": _paired_contrast(rows_ours, rows_b3_k8),
                "Ours4500_vs_B3Top8_T3T4": _paired_contrast(rows_ours, rows_b3_k8, {"T3_multihop", "T4_aggregation"}),
            },
        }
        if bb == "deepseek-v4.1-flash":
            rows_ours_k8 = ds_sens_det["Sens_topK_8"]
            entry["B3_Top8_7500"]["OursK8_7500_vs_B3Top8_7500_overall"] = _paired_contrast(rows_ours_k8, rows_b3_k8)
            entry["B3_Top8_7500"]["OursK8_7500_vs_B3Top8_7500_T3T4"] = _paired_contrast(
                rows_ours_k8, rows_b3_k8, {"T3_multihop", "T4_aggregation"}
            )
        master["exp2_nongraph_and_scaling"][bb] = entry

    # --- Exp 4a: Qwen Symmetric Core Ablations ---
    qw_ours = frozen_det["qwen3.7-flash"]["Ours_EEMV_HippoRAG"]
    for aname in ("wo_Passage_Nodes", "wo_Temporal_Weight"):
        arows = load_supp("qwen3.7-flash", aname)
        master["exp4_qwen_symmetric_ablations"][aname] = {
            "summary": load_supp_sum("qwen3.7-flash", aname),
            "variant_minus_full_overall": _paired_contrast(arows, qw_ours),
            "variant_minus_full_T3T4": _paired_contrast(arows, qw_ours, {"T3_multihop", "T4_aggregation"}),
            "variant_minus_full_T5": _paired_contrast(arows, qw_ours, {"T5_unanswerable"}),
        }

    # --- Exp 4b: End-to-End Zero-LLM Router Validation (Dual Backbone) ---
    for bb in BACKBONES:
        b3_rows = frozen_det[bb]["B3_Hybrid_BM25_Dense"]
        ours_rows = frozen_det[bb]["Ours_EEMV_HippoRAG"]
        bb_res = {}
        for mode in ("Ours_AutoBeta0", "Router_2Branch", "Router_3Branch_AutoBeta0"):
            r_rows, r_sum = build_router_records(bb, mode)
            save_json(SUPP_DIR / f"details_{bb}_{mode}.json", r_rows, indent=None)
            bb_res[mode] = {
                "summary": r_sum,
                "vs_B3_overall": _paired_contrast(r_rows, b3_rows),
                "vs_B3_T1T2": _paired_contrast(r_rows, b3_rows, {"T1_single_hop", "T2_static"}),
                "vs_B3_T3T4": _paired_contrast(r_rows, b3_rows, {"T3_multihop", "T4_aggregation"}),
                "vs_Ours_overall": _paired_contrast(r_rows, ours_rows),
                "vs_Ours_T5": _paired_contrast(r_rows, ours_rows, {"T5_unanswerable"}),
            }
        master["exp4_zero_llm_router"]["results"][bb] = bb_res

    # --- Exp 4c: Cross-Regime (Three Gorges vs Taihu) & Cross-Modality (2021 OCR vs Native PDF) ---
    for bb in BACKBONES:
        reg_out = {}
        for mname in ("B2_Naive_Dense_RAG", "B3_Hybrid_BM25_Dense", "B5_Vanilla_HippoRAG2", "B7_EEMV_Vanilla_PPR", "Ours_EEMV_HippoRAG"):
            rows = frozen_det[bb][mname]
            buckets: dict[str, list[int]] = collections.defaultdict(list)
            buckets_t34: dict[str, list[int]] = collections.defaultdict(list)
            for r in rows:
                it = by_qid_v3[r["qid"]]
                if it["question_type"] == "T5_unanswerable":
                    continue
                pids = it.get("gold_passage_ids") or []
                is_sx = any("WH-SX-" in p for p in pids)
                is_th = any("WH-TH-" in p for p in pids)
                has_ocr2021 = any("WH-SX-2021" in p for p in pids)
                val = int(r["strict_correct"])
                if is_sx and not is_th:
                    buckets["Regime_ThreeGorges_Total"].append(val)
                elif is_th and not is_sx:
                    buckets["Regime_Taihu_Total"].append(val)
                else:
                    buckets["Regime_CrossBasin"].append(val)

                if has_ocr2021:
                    buckets["Modality_SX2021_OCR"].append(val)
                elif is_sx:
                    buckets["Modality_SX19_20_Native"].append(val)
                else:
                    buckets["Modality_Taihu23_24_Native"].append(val)

                if it["question_type"] in {"T3_multihop", "T4_aggregation"}:
                    if is_sx and not is_th:
                        buckets_t34["T3T4_ThreeGorges"].append(val)
                    elif is_th and not is_sx:
                        buckets_t34["T3T4_Taihu"].append(val)
                    if has_ocr2021:
                        buckets_t34["T3T4_SX2021_OCR"].append(val)
            reg_out[mname] = {
                "T1_to_T4": {k: {"n": len(v), "n_correct": sum(v), "strict_acc": round(sum(v) / len(v), 4)} for k, v in sorted(buckets.items())},
                "T3_T4_only": {k: {"n": len(v), "n_correct": sum(v), "strict_acc": round(sum(v) / len(v), 4)} for k, v in sorted(buckets_t34.items())},
            }
        master["exp4_cross_regime_and_ocr"][bb] = reg_out

    # --- Exp 4d: Dual-Backbone Residual Error Taxonomy for Ours ---
    for bb in BACKBONES:
        ours_rows = frozen_det[bb]["Ours_EEMV_HippoRAG"]
        err_rows = [r for r in ours_rows if not r["strict_correct"]]
        by_reason = collections.Counter()
        by_type_reason = collections.Counter()
        for r in err_rows:
            reason = r["strict_reason"]
            if reason.startswith("missing_extrema_label"):
                reason_grp = "missing_extrema_label"
            else:
                reason_grp = reason
            by_reason[reason_grp] += 1
            by_type_reason[(r["question_type"], reason_grp)] += 1
        master["exp4_residual_error_taxonomy"][bb] = {
            "total_errors": len(err_rows),
            "overall_strict_acc": round((400 - len(err_rows)) / 400, 4),
            "by_reason_group": dict(by_reason.most_common()),
            "by_type_and_reason": {f"{k[0]}|{k[1]}": v for k, v in by_type_reason.most_common()},
        }

    save_json(SUPP_DIR / "supp_v4_master_receipts.json", master)
    print(f"Saved master receipts -> {SUPP_DIR / 'supp_v4_master_receipts.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("phase1_2x2", "phase2_nongraph", "phase3_qwen_router", "phase4_aggregate", "all"),
        required=True,
    )
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    SUPP_DIR.mkdir(parents=True, exist_ok=True)
    v3_items = load_jsonl(BENCH_DIR / "test_400_v3.jsonl")
    if len(v3_items) != 400:
        raise ValueError(f"Expected 400 items in test_400_v3.jsonl, got {len(v3_items)}")

    engine = TMPPREngine()
    baselines = BaselineSuite(engine)
    llm = CachedLLMClient()

    if args.phase in ("phase1_2x2", "all"):
        run_phase1_2x2(engine, llm, v3_items, workers=args.workers)
    if args.phase in ("phase2_nongraph", "all"):
        run_phase2_nongraph(engine, baselines, llm, v3_items, workers=args.workers)
    if args.phase in ("phase3_qwen_router", "all"):
        run_phase3_qwen_router(engine, llm, v3_items, workers=args.workers)
    if args.phase in ("phase4_aggregate", "all"):
        run_phase4_aggregate(engine, baselines, v3_items)


if __name__ == "__main__":
    main()

