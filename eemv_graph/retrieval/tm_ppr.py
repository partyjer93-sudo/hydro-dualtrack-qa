# -*- coding: utf-8 -*-
"""TM-PPR: Temporal- and Metric-aware Personalized PageRank over EEMV-Passage heterogeneous graph."""
from __future__ import annotations

import json
import pathlib
import sqlite3
import threading
import time
from typing import Any

import numpy as np
import scipy.sparse as sp

from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.query_analyzer import analyze_query, date_str_to_year_float

SNAP_DIR = pathlib.Path(__file__).resolve().parent.parent / "snapshot"
EMB_CACHE_DB = pathlib.Path(__file__).resolve().parent.parent / "cache" / "emb_cache.sqlite"
EMB_MODEL = "qwen3.7-text-embedding"

# Edge-type prior weights (forward, reverse) for heterogeneous random walk
EDGE_PRIORS: dict[str, tuple[float, float]] = {
    "HAS_EVENT": (1.2, 1.0),
    "HAS_METRIC": (1.2, 1.2),
    "HAS_VALUE": (1.1, 0.9),
    "STATIC_REL": (1.0, 1.0),
    "EVIDENCED_BY": (1.5, 1.1),
    "MENTIONED_IN": (0.20, 0.15),
    "NEXT_EVENT": (0.40, 0.40),
    "WEAK_TEMPORAL": (0.35, 0.35),
    "ADJACENT_PASSAGE": (0.30, 0.0),  # already stored bidirectionally in edges.jsonl
    "SYNONYM_OF": (0.85, 0.0),        # already stored bidirectionally with cosine weight
}


class QueryEmbedder:
    """Thread-safe SQLite-cached query embedder sharing emb_cache.sqlite."""

    def __init__(self, db_path: pathlib.Path = EMB_CACHE_DB, model: str = EMB_MODEL):
        self.db_path = db_path
        self.model = model
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("CREATE TABLE IF NOT EXISTS emb_cache (text_key TEXT PRIMARY KEY, model TEXT, vec BLOB)")
        self._lock = threading.Lock()
        self._llm: CachedLLMClient | None = None
        self._mem: dict[str, np.ndarray] = {}

    def encode(self, text: str) -> np.ndarray:
        t = text.strip() or "空"
        if t in self._mem:
            return self._mem[t]
        with self._lock:
            row = self.conn.execute(
                "SELECT vec FROM emb_cache WHERE text_key = ? AND model = ?", (t, self.model)
            ).fetchone()
            if row is not None:
                vec = np.frombuffer(row[0], dtype=np.float32).copy()
                nrm = float(np.linalg.norm(vec))
                if nrm > 0:
                    vec /= nrm
                self._mem[t] = vec
                return vec

        if self._llm is None:
            self._llm = CachedLLMClient()
        raw_vec = self._llm.embed_texts([t], model=self.model, batch_size=1)[0]
        arr = np.asarray(raw_vec, dtype=np.float32)
        with self._lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO emb_cache (text_key, model, vec) VALUES (?, ?, ?)",
                (t, self.model, arr.tobytes()),
            )
            self.conn.commit()
        vec = arr.copy()
        nrm = float(np.linalg.norm(vec))
        if nrm > 0:
            vec /= nrm
        self._mem[t] = vec
        return vec


class TMPPREngine:
    """In-memory sparse heterogeneous graph & TM-PPR solver (< 10 ms CPU per query)."""

    def __init__(self, snap_dir: pathlib.Path = SNAP_DIR, embedder: QueryEmbedder | None = None):
        self.snap_dir = snap_dir
        self.nodes: list[dict[str, Any]] = [
            json.loads(ln)
            for ln in (snap_dir / "nodes.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.edges: list[dict[str, Any]] = [
            json.loads(ln)
            for ln in (snap_dir / "edges.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.n_nodes = len(self.nodes)
        self.id2idx = {n["node_id"]: i for i, n in enumerate(self.nodes)}

        npz = np.load(snap_dir / "embeddings_cache.npz")
        emb = npz["embeddings"].astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.emb_norm = emb / norms

        self.embedder = embedder or QueryEmbedder()

        # Precompute node-type boolean masks & Event time intervals
        self.node_types = np.array([n["node_type"] for n in self.nodes])
        self.mask_entity = self.node_types == "Entity"
        self.mask_event = self.node_types == "Event"
        self.mask_metric = self.node_types == "Metric"
        self.mask_value = self.node_types == "Value"
        self.mask_passage = self.node_types == "Passage"

        self.ev_t_start = np.full(self.n_nodes, np.nan, dtype=np.float32)
        self.ev_t_end = np.full(self.n_nodes, np.nan, dtype=np.float32)
        self.node_texts_lower = [str(n.get("text") or "").lower() for n in self.nodes]

        for i, n in enumerate(self.nodes):
            if n["node_type"] == "Event" and n.get("time_start") and n.get("time_end"):
                self.ev_t_start[i] = date_str_to_year_float(n["time_start"])
                self.ev_t_end[i] = date_str_to_year_float(n["time_end"])

        # Precompute closure lookup structures for O(1) atomic closure
        self.event_to_entity: dict[str, str] = {}
        self.event_to_metric: dict[str, str] = {}
        self.event_to_value: dict[str, str] = {}
        self.event_to_passage: dict[str, str] = {}
        self.static_facts: list[dict[str, Any]] = []
        self.static_rels: list[dict[str, Any]] = []

        self._build_lookup_tables()
        self._adj_cache: dict[tuple[bool, bool], sp.csr_matrix] = {}

    def _build_lookup_tables(self) -> None:
        static_m_map: dict[str, tuple[str, str, str]] = {}  # fact_id -> (eid, mid, pid)
        static_v_map: dict[str, str] = {}                   # fact_id -> vid
        static_ev_quote: dict[str, str] = {}                # fact_id -> quote

        for e in self.edges:
            et = e["edge_type"]
            u, v = e["src"], e["dst"]
            if et == "HAS_EVENT":
                self.event_to_entity[v] = u
            elif et == "HAS_METRIC":
                if e.get("is_static"):
                    # recover fact_id from HAS_VALUE below
                    pass
                else:
                    self.event_to_metric[u] = v
            elif et == "HAS_VALUE":
                if e.get("source_event_id"):
                    self.event_to_value[e["source_event_id"]] = v
                elif e.get("is_static") and e.get("fact_id"):
                    fid = e["fact_id"]
                    static_m_map[fid] = (e["entity_id"], u, e["passage_id"])
                    static_v_map[fid] = v
            elif et == "EVIDENCED_BY":
                if self.nodes[self.id2idx[u]]["node_type"] == "Event":
                    self.event_to_passage[u] = v
                elif e.get("entity_id"):
                    # match static numeric quote
                    key = (e["entity_id"], v, e.get("metric", ""))
                    static_ev_quote[str(key)] = e.get("evidence_quote", "")
            elif et == "STATIC_REL":
                self.static_rels.append(e)

        for fid, (eid, mid, pid) in static_m_map.items():
            vid = static_v_map.get(fid)
            if not vid:
                continue
            m_name = self.nodes[self.id2idx[mid]]["text"]
            q = static_ev_quote.get(str((eid, pid, m_name)), "")
            self.static_facts.append(
                {
                    "fact_id": fid,
                    "entity_id": eid,
                    "metric_id": mid,
                    "value_id": vid,
                    "passage_id": pid,
                    "evidence_quote": q,
                }
            )

    def _get_base_adjacency(self, use_passage_nodes: bool = True, use_synonym_and_weak: bool = True) -> sp.csr_matrix:
        """Return sparse base matrix A_base where entry (dst, src) represents transition weight src -> dst."""
        ckey = (use_passage_nodes, use_synonym_and_weak)
        if ckey in self._adj_cache:
            return self._adj_cache[ckey]

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        for e in self.edges:
            et = e["edge_type"]
            if not use_synonym_and_weak and et in {"SYNONYM_OF", "WEAK_TEMPORAL"}:
                continue
            u = self.id2idx[e["src"]]
            v = self.id2idx[e["dst"]]
            if not use_passage_nodes and (self.mask_passage[u] or self.mask_passage[v]):
                continue

            w_fwd, w_rev = EDGE_PRIORS.get(et, (0.5, 0.5))
            if et == "SYNONYM_OF":
                w_fwd = w_fwd * float(e.get("weight", 0.9))

            if w_fwd > 0:
                rows.append(v)
                cols.append(u)
                vals.append(w_fwd)
            if w_rev > 0:
                rows.append(u)
                cols.append(v)
                vals.append(w_rev)

        mat = sp.coo_matrix((vals, (rows, cols)), shape=(self.n_nodes, self.n_nodes), dtype=np.float32).tocsr()
        self._adj_cache[ckey] = mat
        return mat

    def _compute_temporal_gate(self, q_info: dict[str, Any], beta: float) -> np.ndarray:
        gate = np.ones(self.n_nodes, dtype=np.float32)
        ivs = q_info["time_intervals_float"]
        if beta <= 0.0 or not ivs:
            return gate

        ev_idx = np.where(~np.isnan(self.ev_t_start))[0]
        if len(ev_idx) == 0:
            return gate

        ts = self.ev_t_start[ev_idx]
        te = self.ev_t_end[ev_idx]
        min_dt = np.full(len(ev_idx), np.inf, dtype=np.float32)
        for q_s, q_e in ivs:
            dt = np.maximum(0.0, np.maximum(q_s - te, ts - q_e))
            min_dt = np.minimum(min_dt, dt)

        gate[ev_idx] = np.exp(-beta * min_dt).astype(np.float32)
        return gate

    def _build_seed_vector(
        self,
        q_info: dict[str, Any],
        cos_sim: np.ndarray,
        temporal_gate: np.ndarray,
        use_passage_nodes: bool = True,
    ) -> np.ndarray:
        """Multi-dimensional seed reset vector s combining Entity, Metric, temporal Event, and Passage anchors."""
        s = np.zeros(self.n_nodes, dtype=np.float32)
        q_lower = q_info["query"].lower()

        # 1. Entity seeds: lexical hit boost + top-8 cosine entities
        ent_idx = np.where(self.mask_entity)[0]
        ent_scores = np.maximum(0.0, cos_sim[ent_idx]).copy()
        for k, idx in enumerate(ent_idx):
            ename = self.node_texts_lower[idx]
            if len(ename) >= 2 and ename in q_lower:
                ent_scores[k] += 0.60
        top_ent = ent_idx[np.argsort(-ent_scores)[:8]]
        for idx in top_ent:
            sc = float(cos_sim[idx]) + (0.60 if self.node_texts_lower[idx] in q_lower else 0.0)
            if sc > 0.35:
                s[idx] += sc * 1.5

        # 2. Metric seeds: top-10 cosine metrics
        met_idx = np.where(self.mask_metric)[0]
        met_scores = np.maximum(0.0, cos_sim[met_idx]).copy()
        for k, idx in enumerate(met_idx):
            mname = self.node_texts_lower[idx]
            if len(mname) >= 2 and mname in q_lower:
                met_scores[k] += 0.50
        top_met = met_idx[np.argsort(-met_scores)[:10]]
        for idx in top_met:
            sc = float(cos_sim[idx]) + (0.50 if self.node_texts_lower[idx] in q_lower else 0.0)
            if sc > 0.35:
                s[idx] += sc * 1.3

        # 3. Event seeds: top-15 time-modulated cosine events
        ev_idx = np.where(self.mask_event)[0]
        ev_scores = np.maximum(0.0, cos_sim[ev_idx]) * temporal_gate[ev_idx]
        # Boost numbered flood or phase exact matches
        for tag in q_info["phase_tags"]:
            for k, idx in enumerate(ev_idx):
                if tag in self.node_texts_lower[idx]:
                    ev_scores[k] *= 1.35
        top_ev = ev_idx[np.argsort(-ev_scores)[:15]]
        for idx in top_ev:
            val = float(np.maximum(0.0, cos_sim[idx]) * temporal_gate[idx])
            if val > 0.25:
                s[idx] += val * 1.2

        # 4. Passage seeds (if enabled): top-10 dense passages with mild doc-year alignment boost
        if use_passage_nodes:
            pas_idx = np.where(self.mask_passage)[0]
            pas_scores = np.maximum(0.0, cos_sim[pas_idx]).copy()
            req_years = set(q_info["explicit_years"])
            if req_years:
                for k, idx in enumerate(pas_idx):
                    if int(self.nodes[idx].get("year", 0)) in req_years:
                        pas_scores[k] *= 1.20
            top_pas = pas_idx[np.argsort(-pas_scores)[:10]]
            for idx in top_pas:
                if cos_sim[idx] > 0.25:
                    mult = 1.20 if (req_years and int(self.nodes[idx].get("year", 0)) in req_years) else 1.0
                    s[idx] += float(cos_sim[idx]) * 2.2 * mult

        total = float(s.sum())
        if total <= 0:
            # Fallback to global top-10 cosine
            valid_mask = ~self.mask_passage if not use_passage_nodes else np.ones(self.n_nodes, dtype=bool)
            cand_idx = np.where(valid_mask)[0]
            top_k = cand_idx[np.argsort(-cos_sim[cand_idx])[:10]]
            s[top_k] = np.maximum(1e-4, cos_sim[top_k])
            total = float(s.sum())
        return s / total

    def run_ppr(
        self,
        query: str,
        *,
        alpha: float = 0.5,
        beta: float = 1.5,
        epsilon: float = 0.05,
        max_iter: int = 30,
        tol: float = 1e-6,
        use_passage_nodes: bool = True,
        use_synonym_and_weak: bool = True,
        uniform_transition: bool = False,
        uniform_edge_weights: bool = False,
    ) -> dict[str, Any]:
        """Execute TM-PPR and return stationary distribution p, query analysis, and CPU time (ms)."""
        h_q = self.embedder.encode(query)
        t0 = time.perf_counter()

        q_info = analyze_query(query)
        cos_sim = self.emb_norm @ h_q
        temporal_gate = self._compute_temporal_gate(q_info, beta=0.0 if uniform_transition else beta)
        seed = self._build_seed_vector(q_info, cos_sim, temporal_gate, use_passage_nodes=use_passage_nodes)

        A_base = self._get_base_adjacency(
            use_passage_nodes=use_passage_nodes,
            use_synonym_and_weak=use_synonym_and_weak,
        )

        if uniform_transition:
            # Vanilla PPR transition (no query-dependent semantic or temporal edge modulation)
            M_raw = A_base.copy() if uniform_edge_weights else A_base
            if uniform_edge_weights:
                M_raw.data[:] = 1.0
        else:
            # Target-node bias g_q(v) = temporal_gate(v) * (epsilon + max(0, cos(h_q, h_v)))
            g_q = temporal_gate * (epsilon + np.maximum(0.0, cos_sim))
            if not use_passage_nodes:
                g_q[self.mask_passage] = 0.0
            # Left-multiply rows of A_base (rows = destination nodes v)
            M_raw = sp.diags(g_q, format="csr") @ A_base

        col_sums = np.asarray(M_raw.sum(axis=0)).ravel()
        dangling_mask = col_sums <= 1e-12
        inv_col = np.zeros_like(col_sums, dtype=np.float32)
        inv_col[~dangling_mask] = 1.0 / col_sums[~dangling_mask]
        M_norm = M_raw @ sp.diags(inv_col, format="csr")

        p = seed.copy()
        n_iter = 0
        for it in range(1, max_iter + 1):
            dangling_mass = float(p[dangling_mask].sum())
            p_next = (1.0 - alpha) * (M_norm @ p + seed * dangling_mass) + alpha * seed
            err = float(np.abs(p_next - p).sum())
            p = p_next
            n_iter = it
            if err < tol:
                break

        cpu_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ppr_scores": p,
            "cos_sim": cos_sim,
            "seed": seed,
            "query_info": q_info,
            "iterations": n_iter,
            "cpu_ms": round(cpu_ms, 3),
        }
