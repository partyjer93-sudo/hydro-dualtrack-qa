# -*- coding: utf-8 -*-
"""Baseline retrievers (B1 Zero-shot, B2 Naive Dense, B3 BM25+Dense, B4/B5 API-compatible reimplementations, B6 EEMV-Baseline)."""
from __future__ import annotations

import collections
import json
import math
import pathlib
import re
import time
from typing import Any

import numpy as np
import scipy.sparse as sp

from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.query_analyzer import analyze_query
from eemv_graph.retrieval.tm_ppr import TMPPREngine


def _tokenize_zh(text: str) -> list[str]:
    """Character bigrams + alphanumeric/number tokens for fast Chinese BM25."""
    s = re.sub(r"\s+", "", text.lower())
    alnum = re.findall(r"[a-z0-9.]+", s)
    cjk = re.findall(r"[\u4e00-\u9fff]", s)
    bigrams = [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
    return alnum + cjk + bigrams


class BM25Index:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.doc_lens: list[int] = []
        self.tfs: list[collections.Counter[str]] = []
        df: collections.Counter[str] = collections.Counter()
        for d in docs:
            toks = _tokenize_zh(d)
            self.doc_lens.append(len(toks))
            cnt = collections.Counter(toks)
            self.tfs.append(cnt)
            for term in cnt:
                df[term] += 1
        self.avgdl = sum(self.doc_lens) / max(1, self.n_docs)
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query: str) -> np.ndarray:
        q_toks = _tokenize_zh(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for i in range(self.n_docs):
            dl = self.doc_lens[i]
            tf_map = self.tfs[i]
            denom_const = self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl))
            s = 0.0
            for t in q_toks:
                tf = tf_map.get(t, 0)
                if tf > 0:
                    s += self.idf.get(t, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_const)
            scores[i] = s
        return scores


def _pack_passages(passages: list[dict[str, Any]], max_chars: int = 4500) -> tuple[str, list[str]]:
    blocks: list[str] = []
    chosen_ids: list[str] = []
    used = 0
    for p in passages:
        blk = f"[{p['node_id']} | {p['doc_id']} | {p['title']}]\n{p['text']}"
        if used + len(blk) > max_chars and blocks:
            break
        blocks.append(blk[:max_chars])
        chosen_ids.append(p["node_id"])
        used += len(blk) + 2
    return "\n\n".join(blocks)[:max_chars], chosen_ids


class BaselineSuite:
    """Unified baseline retrieval runner sharing the exact same corpus, embeddings, and context budget."""

    def __init__(self, engine: TMPPREngine, openie_dir: pathlib.Path | None = None):
        self.engine = engine
        self.pas_indices = np.where(engine.mask_passage)[0]
        self.passages = [engine.nodes[idx] for idx in self.pas_indices]
        self.pas_emb = engine.emb_norm[self.pas_indices]
        self.bm25 = BM25Index([p["text"] for p in self.passages])

        self.openie_dir = openie_dir or (engine.snap_dir.parent / "openie_baseline")
        self._openie_loaded = False
        self._llm: CachedLLMClient | None = None

    def retrieve_zero_shot(self, query: str) -> dict[str, Any]:
        return {"context": "", "ranked_passage_ids": [], "selected_passage_ids": [], "cpu_ms": 0.0}

    def retrieve_naive_dense(self, query: str, top_k: int = 5, max_context_chars: int = 4500) -> dict[str, Any]:
        h_q = self.engine.embedder.encode(query)
        t0 = time.perf_counter()
        sims = self.pas_emb @ h_q
        order = np.argsort(-sims)
        ranked = [self.passages[i] for i in order[:20]]
        ctx, chosen = _pack_passages(ranked[:top_k], max_chars=max_context_chars)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "context": ctx,
            "ranked_passage_ids": [p["node_id"] for p in ranked],
            "selected_passage_ids": chosen,
            "cpu_ms": round(ms, 3),
        }

    def retrieve_hybrid_bm25_dense(self, query: str, top_k: int = 5, max_context_chars: int = 4500) -> dict[str, Any]:
        h_q = self.engine.embedder.encode(query)
        t0 = time.perf_counter()
        dense_sims = self.pas_emb @ h_q
        bm25_scores = self.bm25.score(query)

        dense_rank = np.argsort(-dense_sims)
        bm25_rank = np.argsort(-bm25_scores)
        rrf = np.zeros(len(self.passages), dtype=np.float32)
        for r, idx in enumerate(dense_rank):
            rrf[idx] += 1.0 / (60.0 + r + 1.0)
        for r, idx in enumerate(bm25_rank):
            rrf[idx] += 1.0 / (60.0 + r + 1.0)

        order = np.argsort(-rrf)
        ranked = [self.passages[i] for i in order[:20]]
        ctx, chosen = _pack_passages(ranked[:top_k], max_chars=max_context_chars)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "context": ctx,
            "ranked_passage_ids": [p["node_id"] for p in ranked],
            "selected_passage_ids": chosen,
            "cpu_ms": round(ms, 3),
        }

    def retrieve_eemv_vanilla_ppr(self, query: str, top_k_passages: int = 5, max_context_chars: int = 4500) -> dict[str, Any]:
        """B7: same EEMV-Passage graph and seed as Ours, uniform all-edge PPR, plain passage readout."""
        t0 = time.perf_counter()
        ppr_out = self.engine.run_ppr(
            query,
            alpha=0.5,
            use_passage_nodes=True,
            use_synonym_and_weak=True,
            uniform_transition=True,
            uniform_edge_weights=True,
        )
        p = ppr_out["ppr_scores"]
        cos_sim = ppr_out["cos_sim"]
        pas_indices = np.where(self.engine.mask_passage)[0]
        raw_sub = np.array([float(p[idx]) for idx in pas_indices], dtype=np.float32)
        pid_to_pos = {self.engine.nodes[idx]["node_id"]: pos for pos, idx in enumerate(pas_indices)}
        for ev_idx in np.where(self.engine.mask_event)[0]:
            pid = self.engine.event_to_passage.get(self.engine.nodes[ev_idx]["node_id"])
            if pid in pid_to_pos:
                raw_sub[pid_to_pos[pid]] += 0.5 * float(p[ev_idx])
        sub_ptp = float(raw_sub.max() - raw_sub.min())
        norm_sub = (raw_sub - raw_sub.min()) / sub_ptp if sub_ptp > 1e-12 else np.zeros_like(raw_sub)
        pas_dense = cos_sim[pas_indices]
        d_ptp = float(pas_dense.max() - pas_dense.min())
        norm_dense = (pas_dense - pas_dense.min()) / d_ptp if d_ptp > 1e-12 else np.zeros_like(pas_dense)
        combined = 0.60 * norm_sub + 0.40 * norm_dense
        order = np.argsort(-combined)
        ranked = [self.passages[int(i)] for i in order[:20]]
        ctx, chosen = _pack_passages(ranked[:top_k_passages], max_chars=max_context_chars)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "context": ctx,
            "ranked_passage_ids": [p["node_id"] for p in ranked],
            "selected_passage_ids": chosen,
            "cpu_ms": round(ms, 3),
            "ppr_cpu_ms": ppr_out["cpu_ms"],
            "iterations": ppr_out["iterations"],
        }

    def retrieve_eemv_legacy(self, query: str, top_k_events: int = 15, max_context_chars: int = 4500) -> dict[str, Any]:
        """B6 EEMV-Baseline: Legacy structured EEMV slot/lexical+cosine lookup WITHOUT Passage nodes, WITHOUT PPR, WITHOUT Guard."""
        h_q = self.engine.embedder.encode(query)
        t0 = time.perf_counter()
        q_info = analyze_query(query)
        q_lower = q_info["query"].lower()
        cos_sim = self.engine.emb_norm @ h_q

        # Score Events by direct slot lexical overlap + embedding similarity (no graph walk, no Passage fallback)
        ev_idx = np.where(self.engine.mask_event)[0]
        scores = cos_sim[ev_idx].copy()
        req_years = set(q_info["explicit_years"])
        for k, idx in enumerate(ev_idx):
            ev = self.engine.nodes[idx]
            if ev["subject"].lower() in q_lower:
                scores[k] += 0.35
            if ev["metric"].lower() in q_lower:
                scores[k] += 0.35
            if req_years and int(ev.get("year", 0)) in req_years:
                scores[k] += 0.25

        top_ev = ev_idx[np.argsort(-scores)[:top_k_events]]
        lines: list[str] = []
        inferred_pids: list[str] = []
        for idx in top_ev:
            ev = self.engine.nodes[idx]
            lines.append(
                f"- [事件记录] 主体={ev['subject']} | 指标={ev['metric']} | 时间={ev.get('time_raw')} | 数值={ev['value_raw']}{ev['unit']}"
            )
            if ev.get("passage_id"):
                inferred_pids.append(ev["passage_id"])

        # Also check static relations / static numeric by entity match
        for sf in self.engine.static_facts:
            ent_t = self.engine.nodes[self.engine.id2idx[sf["entity_id"]]]["text"]
            met_t = self.engine.nodes[self.engine.id2idx[sf["metric_id"]]]["text"]
            val_t = self.engine.nodes[self.engine.id2idx[sf["value_id"]]]["text"]
            if ent_t.lower() in q_lower and (met_t.lower() in q_lower or cos_sim[self.engine.id2idx[sf["metric_id"]]] > 0.65):
                lines.append(f"- [静态参数] {ent_t} | {met_t} = {val_t}")
                inferred_pids.append(sf["passage_id"])

        for sr in self.engine.static_rels:
            s_t = self.engine.nodes[self.engine.id2idx[sr["src"]]]["text"]
            o_t = self.engine.nodes[self.engine.id2idx[sr["dst"]]]["text"]
            if s_t.lower() in q_lower or o_t.lower() in q_lower:
                lines.append(f"- [静态关系] {s_t} —({sr['relation']})→ {o_t}")
                if sr.get("passage_id"):
                    inferred_pids.append(sr["passage_id"])

        ms = (time.perf_counter() - t0) * 1000.0
        dedup_pids = list(dict.fromkeys(inferred_pids))
        return {
            "context": "\n".join(lines)[:max_context_chars],
            "ranked_passage_ids": dedup_pids[:20],
            "selected_passage_ids": [],
            "cpu_ms": round(ms, 3),
        }

    def _ensure_openie_loaded(self) -> None:
        if self._openie_loaded:
            return
        meta = json.loads((self.openie_dir / "openie_index.json").read_text(encoding="utf-8"))
        npz = np.load(self.openie_dir / "openie_embeddings.npz")
        self.oie_phrases: list[str] = meta["phrases"]
        self.oie_triples: list[dict[str, Any]] = meta["triples"]
        self.oie_phrase_emb = npz["phrase_emb"].astype(np.float32)
        self.oie_triple_emb = npz["triple_emb"].astype(np.float32)

        # Build HippoRAG 2 bipartite + phrase-graph CSR adjacency:
        # Nodes = [0..P-1: phrases] + [P..P+M-1: passages]
        n_phr = len(self.oie_phrases)
        n_pas = len(self.passages)
        pas_id_to_local = {p["node_id"]: i for i, p in enumerate(self.passages)}
        total_v = n_phr + n_pas
        rows, cols, vals = [], [], []

        for tr in self.oie_triples:
            si, oi = tr["subj_idx"], tr["obj_idx"]
            if si != oi:
                rows.extend([oi, si])
                cols.extend([si, oi])
                vals.extend([1.0, 1.0])
            pi = pas_id_to_local.get(tr["passage_id"])
            if pi is not None:
                p_node = n_phr + pi
                for ph_i in (si, oi):
                    rows.extend([p_node, ph_i])
                    cols.extend([ph_i, p_node])
                    vals.extend([1.0, 0.5])

        for sp_edge in meta.get("synonym_edges", []):
            i, j, w = sp_edge["i"], sp_edge["j"], float(sp_edge["sim"])
            rows.extend([j, i])
            cols.extend([i, j])
            vals.extend([w, w])

        mat = sp.coo_matrix((vals, (rows, cols)), shape=(total_v, total_v), dtype=np.float32).tocsr()
        csum = np.asarray(mat.sum(axis=0)).ravel()
        self.oie_dangling = csum <= 1e-12
        inv = np.zeros_like(csum, dtype=np.float32)
        inv[~self.oie_dangling] = 1.0 / csum[~self.oie_dangling]
        self.oie_M = mat @ sp.diags(inv, format="csr")
        self._openie_loaded = True

    def retrieve_vanilla_hipporag2(self, query: str, top_k_passages: int = 5, max_context_chars: int = 4500) -> dict[str, Any]:
        """B5 HippoRAG 2-style reimplementation: Open-IE Phrase+Passage graph + dense triple/passage seed linking + uniform PPR."""
        self._ensure_openie_loaded()
        h_q = self.engine.embedder.encode(query)
        t0 = time.perf_counter()

        n_phr = len(self.oie_phrases)
        n_pas = len(self.passages)
        seed = np.zeros(n_phr + n_pas, dtype=np.float32)

        # HippoRAG 2 dense triple linking (top-10 triples seed their subject & object phrase nodes)
        t_sims = self.oie_triple_emb @ h_q
        top_t = np.argsort(-t_sims)[:10]
        for ti in top_t:
            sc = max(0.0, float(t_sims[ti]))
            tr = self.oie_triples[int(ti)]
            seed[tr["subj_idx"]] += sc
            seed[tr["obj_idx"]] += sc

        # Passage seed weight is 0.25x relative to phrase nodes in this reimplementation.
        p_sims = self.pas_emb @ h_q
        top_p = np.argsort(-p_sims)[:5]
        for pi in top_p:
            seed[n_phr + int(pi)] += max(0.0, float(p_sims[pi])) * 0.25

        if seed.sum() <= 0:
            seed[n_phr + int(top_p[0])] = 1.0
        seed /= seed.sum()

        alpha = 0.5
        p = seed.copy()
        for _ in range(25):
            dm = float(p[self.oie_dangling].sum())
            p_next = (1.0 - alpha) * (self.oie_M @ p + seed * dm) + alpha * seed
            if float(np.abs(p_next - p).sum()) < 1e-6:
                p = p_next
                break
            p = p_next

        pas_scores = p[n_phr:]
        order = np.argsort(-pas_scores)
        ranked = [self.passages[int(i)] for i in order[:20]]
        ctx, chosen = _pack_passages(ranked[:top_k_passages], max_chars=max_context_chars)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "context": ctx,
            "ranked_passage_ids": [x["node_id"] for x in ranked],
            "selected_passage_ids": chosen,
            "cpu_ms": round(ms, 3),
        }

    def retrieve_lightrag(self, query: str, top_k_passages: int = 4, max_context_chars: int = 4500) -> dict[str, Any]:
        """B4 LightRAG-style reimplementation: LLM dual-level keyword extraction (local entities + global themes) -> Open-IE KG + chunk fusion."""
        self._ensure_openie_loaded()
        if self._llm is None:
            self._llm = CachedLLMClient()

        kw_prompt = (
            "请从用户问题中提取用于双层知识图谱检索的关键词，输出严格 JSON：\n"
            '{"low_level_keywords": ["具体实体/指标/年份"], "high_level_keywords": ["宏观主题/流域过程/调度类别"]}\n\n'
            f"问题：{query}"
        )
        kw_resp = self._llm.call(
            model="qwen3.7-flash",
            prompt=kw_prompt,
            system_prompt="你是 LightRAG 关键词提取器，只输出合法 JSON。",
            stage="lightrag_kw",
            json_mode=True,
            max_tokens=300,
        )
        parsed = kw_resp["parsed"] if isinstance(kw_resp["parsed"], dict) else {}
        low_kws = [str(x) for x in (parsed.get("low_level_keywords") or []) if str(x).strip()]
        high_kws = [str(x) for x in (parsed.get("high_level_keywords") or []) if str(x).strip()]
        return self.retrieve_lightrag_with_keywords(
            query, low_kws, high_kws, top_k_passages=top_k_passages, max_context_chars=max_context_chars
        )

    def retrieve_lightrag_with_keywords(
        self,
        query: str,
        low_kws: list[str],
        high_kws: list[str],
        top_k_passages: int = 4,
        max_context_chars: int = 4500,
    ) -> dict[str, Any]:
        self._ensure_openie_loaded()
        low_text = " ".join(low_kws) if low_kws else query
        high_text = " ".join(high_kws) if high_kws else query
        t0 = time.perf_counter()
        h_low = self.engine.embedder.encode(low_text)
        h_high = self.engine.embedder.encode(high_text)

        # Local: match phrases -> incident triples & passages
        phr_sims = self.oie_phrase_emb @ h_low
        top_phr = set(int(i) for i in np.argsort(-phr_sims)[:8])

        # Global: match relation triples directly
        tr_sims = self.oie_triple_emb @ h_high
        top_tr_idx = [int(i) for i in np.argsort(-tr_sims)[:12]]

        local_candidates: list[tuple[float, dict[str, Any]]] = []
        for tr in self.oie_triples:
            if tr["subj_idx"] in top_phr or tr["obj_idx"] in top_phr:
                relevance = max(float(phr_sims[tr["subj_idx"]]), float(phr_sims[tr["obj_idx"]]))
                local_candidates.append((relevance, tr))
        local_candidates.sort(key=lambda x: -x[0])
        local_triples = [tr for _, tr in local_candidates[:12]]

        global_triples = [self.oie_triples[i] for i in top_tr_idx]
        merged_triples: list[dict[str, Any]] = []
        seen_t = set()
        for tr in local_triples + global_triples:
            tk = (tr["subj"], tr["pred"], tr["obj"], tr["passage_id"])
            if tk not in seen_t:
                seen_t.add(tk)
                merged_triples.append(tr)

        pas_votes: collections.Counter[str] = collections.Counter()
        for rank, tr in enumerate(merged_triples):
            pas_votes[tr["passage_id"]] += 1.0 / (rank + 1.0)

        # Fallback dense similarity tie-breaker
        pas_map = {p["node_id"]: p for p in self.passages}
        dense_sims = self.pas_emb @ self.engine.embedder.encode(query)
        for i, p in enumerate(self.passages):
            pas_votes[p["node_id"]] += 0.15 * float(dense_sims[i])

        ranked_pids = [pid for pid, _ in pas_votes.most_common(20) if pid in pas_map]
        kg_lines = [f"- ({tr['subj']}, {tr['pred']}, {tr['obj']}) [出处: {tr['passage_id']}]" for tr in merged_triples[:18]]
        kg_block = "【知识图谱关联三元组】\n" + "\n".join(kg_lines)

        rem_budget = max(800, max_context_chars - len(kg_block) - 30)
        pas_ctx, chosen = _pack_passages([pas_map[pid] for pid in ranked_pids[:top_k_passages]], max_chars=rem_budget)
        full_ctx = (kg_block + "\n\n【关联原文片段】\n" + pas_ctx)[:max_context_chars]
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "context": full_ctx,
            "ranked_passage_ids": ranked_pids,
            "selected_passage_ids": chosen,
            "cpu_ms": round(ms, 3),
        }

