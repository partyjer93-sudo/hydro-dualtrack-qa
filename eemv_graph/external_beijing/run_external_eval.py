# -*- coding: utf-8 -*-
"""Independent External Generalization Evaluation on HydroExt-Beijing-100.

100% FROZEN PROTOCOL:
- Zero hyperparameter tuning, zero prompt edits, zero Beijing-specific entity/template rules.
- Reuses exact frozen primitives:
  - TMPPREngine(snap_dir=EXT_SNAP_DIR), alpha=0.5, beta=0.5
  - BaselineSuite(engine, openie_dir=EXT_OPENIE_DIR)
  - retrieve_eemv_hipporag (max_context_chars=4500)
  - FlatEEMVRetriever, GraphHorizonDetector, F2x2 Cells B & C from run_supp_v4_experiments.py
  - Frozen QA_SYSTEM_PROMPT / QA_USER_PROMPT and Strict v2 scorer (qa_metrics_v2.py)
- Evaluates BOTH `deepseek-v4.1-flash` and `qwen3.7-flash` (`T=0.0`).
- Also runs zero-API deterministic external representation integrity check (OpenIE vs. EEMV).
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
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
from eemv_graph.eval.run_full_experiments import evaluate_method_on_dataset, paired_stats
from eemv_graph.eval.run_supp_v4_experiments import (
    ALPHA_LOCKED,
    BACKBONES,
    BETA_LOCKED,
    FlatEEMVRetriever,
    GraphHorizonDetector,
    TYPES,
    _factorial_interaction,
    _paired_contrast,
    holm,
    retrieve_f2x2_cell_b_vanilla_ppr_inject,
    retrieve_f2x2_cell_c_tmppr_passages_only,
)
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.baselines import BaselineSuite
from eemv_graph.retrieval.closure_and_guard import retrieve_eemv_hipporag
from eemv_graph.retrieval.query_analyzer import analyze_query
from eemv_graph.retrieval.tm_ppr import TMPPREngine
from paper_a.norm_eval import norm_evidence

EXT_DIR = ROOT / "eemv_graph" / "external_beijing"
EXT_SNAP_DIR = EXT_DIR / "snapshot"
EXT_OPENIE_DIR = EXT_DIR / "openie_baseline"
EXT_BENCH_PATH = EXT_DIR / "benchmark" / "hydro_ext_beijing_100.jsonl"
EXT_RESULTS_DIR = EXT_DIR / "results"


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def save_json(path: pathlib.Path, data: Any, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=indent)
    if indent is not None:
        text += "\n"
    path.write_text(text, encoding="utf-8")


def _measure_cpu_latency(
    retrieve_fn: Callable[[str], dict[str, Any]],
    items: list[dict[str, Any]],
    repeats: int = 5,
) -> dict[str, float]:
    per_item_meds: list[float] = []
    for it in items:
        samples = []
        for _ in range(repeats):
            ts = time.perf_counter()
            retrieve_fn(it["question"])
            samples.append((time.perf_counter() - ts) * 1000.0)
        per_item_meds.append(statistics.median(samples))
    per_item_meds.sort()
    return {
        "mean_ms": round(sum(per_item_meds) / len(per_item_meds), 3),
        "p50_ms": round(statistics.median(per_item_meds), 3),
        "p95_ms": round(per_item_meds[int(0.95 * (len(per_item_meds) - 1))], 3),
    }


def _compose_routed_records(
    name: str,
    items: list[dict[str, Any]],
    details_by_method: dict[str, list[dict[str, Any]]],
    selector_fn: Callable[[str], str],
    router_overhead_ms: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    maps = {m: {r["qid"]: r for r in rows} for m, rows in details_by_method.items()}
    routed_rows: list[dict[str, Any]] = []
    for it in items:
        chosen = selector_fn(it["question"])
        rec = dict(maps[chosen][it["qid"]])
        rec["routed_to"] = chosen
        rec["cpu_ms"] = round(float(rec.get("cpu_ms", 0.0)) + router_overhead_ms, 3)
        routed_rows.append(rec)
    summary = summarize_scored(routed_rows)
    summary["method"] = name
    summary["avg_input_tokens"] = round(sum(int(r["input_tokens"]) for r in routed_rows) / len(routed_rows), 2)
    summary["avg_output_tokens"] = round(sum(int(r["output_tokens"]) for r in routed_rows) / len(routed_rows), 2)
    summary["avg_total_tokens"] = round(sum(int(r["total_tokens"]) for r in routed_rows) / len(routed_rows), 2)
    summary["avg_cpu_ms"] = round(sum(float(r["cpu_ms"]) for r in routed_rows) / len(routed_rows), 3)
    return summary, routed_rows


def _run_and_save_ext(
    name: str,
    retrieve_fn: Callable[[str], dict[str, Any]],
    items: list[dict[str, Any]],
    llm: CachedLLMClient,
    backbone: str,
    workers: int = 16,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    out_det = EXT_RESULTS_DIR / f"details_{backbone}_{name}.json"
    out_sum = EXT_RESULTS_DIR / f"summary_{backbone}_{name}.json"
    t0 = time.time()
    before = dict(llm.stats)
    _, raw_rows = evaluate_method_on_dataset(name, retrieve_fn, items, llm, backbone, workers=workers)
    scored, pending = rescore_records(items, raw_rows, set())
    if len(scored) != len(items) or pending:
        raise ValueError(f"Invalid rescore for {backbone} {name}: len={len(scored)} pending={len(pending)}")
    summary = summarize_scored(scored)
    summary["method"] = name
    summary["model"] = backbone
    summary["wall_sec"] = round(time.time() - t0, 2)
    summary["run_llm_delta"] = {k: llm.stats[k] - before[k] for k in before}

    # Exact SQLite token lookup for all 100 prompts
    conn = sqlite3.connect(str(ROOT / "eemv_graph" / "cache" / "llm_cache.sqlite"))
    tot_in, tot_out = 0, 0
    for it, rec in zip(items, scored):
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

    save_json(out_det, scored, indent=None)
    save_json(out_sum, summary, indent=2)
    bt = summary["by_type"]
    basic = (bt["T1_single_hop"]["strict_acc"] * bt["T1_single_hop"]["n"] + bt["T2_static"]["strict_acc"] * bt["T2_static"]["n"]) / (bt["T1_single_hop"]["n"] + bt["T2_static"]["n"])
    cplx = (bt["T3_multihop"]["strict_acc"] * bt["T3_multihop"]["n"] + bt["T4_aggregation"]["strict_acc"] * bt["T4_aggregation"]["n"]) / (bt["T3_multihop"]["n"] + bt["T4_aggregation"]["n"])
    print(
        f"  [{backbone}] {name:28s} | All={summary['overall_strict_acc']*100:5.2f}% "
        f"| Basic(T1+T2)={basic*100:5.2f}% | Cplx(T3+T4)={cplx*100:5.2f}% "
        f"| T3={bt['T3_multihop']['strict_acc']*100:5.2f}% T4={bt['T4_aggregation']['strict_acc']*100:5.2f}% "
        f"T5={bt['T5_unanswerable']['strict_acc']*100:5.2f}% | Tok={summary['avg_total_tokens']:.0f} | {summary['wall_sec']}s",
        flush=True,
    )
    return summary, scored


def _cluster_paired_diff_ci(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    cluster_fn: Callable[[dict[str, Any]], str],
    n_boot: int = 5000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Cluster bootstrap over source passage/chapter clusters for paired strict accuracy difference (A - B)."""
    by_qid_b = {r["qid"]: r for r in rows_b}
    clusters: dict[str, list[float]] = collections.defaultdict(list)
    for ra in rows_a:
        rb = by_qid_b[ra["qid"]]
        cid = cluster_fn(ra)
        clusters[cid].append(float(int(ra["strict_correct"]) - int(rb["strict_correct"])))
    c_keys = sorted(clusters.keys())
    c_arrays = [np.asarray(clusters[k], dtype=np.float64) for k in c_keys]
    n_c = len(c_keys)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        tot_s = sum(float(c_arrays[i].sum()) for i in idx)
        tot_n = sum(len(c_arrays[i]) for i in idx)
        diffs[b] = tot_s / max(1, tot_n)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_clusters": n_c,
        "cluster_ci95_pp": [round(float(lo * 100.0), 2), round(float(hi * 100.0), 2)],
    }


def _run_external_representation_audit(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Zero-API deterministic representation integrity comparison on external Beijing corpus (EEMV vs. OpenIE)."""
    passages = {p["passage_id"]: p for p in load_jsonl(EXT_DIR / "corpus" / "passages.jsonl")}
    eemv_facts = load_jsonl(EXT_DIR / "extracted" / "eemv_facts.jsonl")
    openie_idx = json.loads((EXT_OPENIE_DIR / "openie_index.json").read_text(encoding="utf-8"))
    triples = openie_idx.get("triples", [])

    # 1. Corpus-wide structural integrity (Layer 3A)
    eemv_total = len(eemv_facts)
    eemv_events = [f for f in eemv_facts if f.get("track") == "EVENT"]
    eemv_time_bound = sum(1 for f in eemv_events if bool(f.get("time_start")) and bool(f.get("time_raw")))
    eemv_has_num_unit = sum(
        1 for f in eemv_facts
        if re.search(r"\d", str(f.get("value_raw") or "")) and bool(str(f.get("unit") or "").strip())
    )
    eemv_quote_grounded = 0
    for f in eemv_facts:
        pid = f.get("passage_id", "")
        qt = norm_evidence(str(f.get("evidence_quote") or ""))
        pt = norm_evidence(passages.get(pid, {}).get("text", ""))
        if len(qt) >= 4 and (qt in pt or (len(qt) >= 12 and (qt[:10] in pt or qt[-10:] in pt))):
            eemv_quote_grounded += 1

    oie_total = len(triples)
    oie_year_explicit = sum(
        1 for t in triples
        if re.search(r"(?:19|20)\d{2}", f"{t.get('subj', '')} {t.get('pred', '')} {t.get('obj', '')}")
    )
    oie_has_num = sum(
        1 for t in triples
        if re.search(r"\d", f"{t.get('subj', '')} {t.get('pred', '')} {t.get('obj', '')}")
    )
    oie_num_and_year = sum(
        1 for t in triples
        if re.search(r"\d", f"{t.get('subj', '')} {t.get('pred', '')} {t.get('obj', '')}")
        and re.search(r"(?:19|20)\d{2}", f"{t.get('subj', '')} {t.get('pred', '')} {t.get('obj', '')}")
    )

    # 2. Benchmark-grounded quantitative slot check (Layer 3B on answerable numeric T1/T3/T4 passages)
    # Check for each T1 single-hop temporal numeric item whether gold passage has a matching complete record
    eemv_by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for f in eemv_facts:
        eemv_by_pid[f.get("passage_id", "")].append(f)
    oie_by_pid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for t in triples:
        oie_by_pid[t.get("passage_id", "")].append(t)

    # Extract all (passage_id, year, num_token) targets from T1 & T3 items
    targets: list[tuple[str, str, str, str]] = []
    for it in items:
        qt = it["question_type"]
        if qt == "T1_single_hop":
            yr_m = re.search(r"(202[34])", it["question"])
            val_tok = str(it["gold_answer"]).replace(it["gold_unit"], "").strip()
            if yr_m and it["gold_passage_ids"]:
                targets.append((it["qid"], it["gold_passage_ids"][0], yr_m.group(1), val_tok))
        elif qt == "T3_multihop":
            # Parse gold_answer: "X（2023年为V1，2024年为V2）"
            m23 = re.search(r"2023年为([\d.]+)", it["gold_answer"])
            m24 = re.search(r"2024年为([\d.]+)", it["gold_answer"])
            gpids = it["gold_passage_ids"]
            if m23 and m24 and len(gpids) >= 2:
                targets.append((f"{it['qid']}@2023", gpids[0], "2023", m23.group(1)))
                targets.append((f"{it['qid']}@2024", gpids[1], "2024", m24.group(1)))

    def _num_match(tok: str, text: str) -> bool:
        if tok in text:
            return True
        try:
            fv = float(tok)
            for m in re.findall(r"\d+(?:\.\d+)?", text):
                if abs(float(m) - fv) <= max(abs(fv) * 0.001, 1e-6):
                    return True
        except Exception:
            pass
        return False

    eemv_val_hit = 0
    eemv_val_time_hit = 0
    oie_val_hit = 0
    oie_val_time_hit = 0
    for _, pid, yr, val_tok in targets:
        ef_list = eemv_by_pid.get(pid, [])
        if any(_num_match(val_tok, str(f.get("value_raw") or "")) for f in ef_list):
            eemv_val_hit += 1
        if any(
            _num_match(val_tok, str(f.get("value_raw") or ""))
            and (yr in str(f.get("time_start") or "") or yr in str(f.get("time_raw") or ""))
            for f in ef_list
        ):
            eemv_val_time_hit += 1

        ot_list = oie_by_pid.get(pid, [])
        if any(_num_match(val_tok, f"{t.get('subj', '')} {t.get('pred', '')} {t.get('obj', '')}") for t in ot_list):
            oie_val_hit += 1
        if any(
            _num_match(val_tok, f"{t.get('subj', '')} {t.get('pred', '')} {t.get('obj', '')}")
            and yr in f"{t.get('subj', '')} {t.get('pred', '')} {t.get('obj', '')}"
            for t in ot_list
        ):
            oie_val_time_hit += 1

    n_t = max(1, len(targets))
    return {
        "corpus_level_layer3a": {
            "eemv_total_facts": eemv_total,
            "eemv_event_facts": len(eemv_events),
            "eemv_event_time_bound_rate": round(eemv_time_bound / max(1, len(eemv_events)), 4),
            "eemv_num_and_unit_rate": round(eemv_has_num_unit / max(1, eemv_total), 4),
            "eemv_verbatim_quote_grounded_count": eemv_quote_grounded,
            "eemv_verbatim_quote_grounded_rate": round(eemv_quote_grounded / max(1, eemv_total), 4),
            "openie_total_triples": oie_total,
            "openie_explicit_year_rate": round(oie_year_explicit / max(1, oie_total), 4),
            "openie_numeric_triple_count": oie_has_num,
            "openie_numeric_with_explicit_year_rate": round(oie_num_and_year / max(1, oie_has_num), 4),
        },
        "benchmark_target_layer3b": {
            "n_fact_targets_t1_t3": len(targets),
            "eemv_val_recall": round(eemv_val_hit / n_t, 4),
            "eemv_val_plus_year_binding_rate": round(eemv_val_time_hit / n_t, 4),
            "openie_val_recall": round(oie_val_hit / n_t, 4),
            "openie_val_plus_year_binding_rate": round(oie_val_time_hit / n_t, 4),
            "binding_delta_pp": round((eemv_val_time_hit - oie_val_time_hit) / n_t * 100.0, 2),
        },
    }


def main() -> None:
    EXT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    items = load_jsonl(EXT_BENCH_PATH)
    print(f"Loaded HydroExt-Beijing-100: {len(items)} items", flush=True)

    engine = TMPPREngine(snap_dir=EXT_SNAP_DIR)
    baselines = BaselineSuite(engine, openie_dir=EXT_OPENIE_DIR)
    flat_eemv = FlatEEMVRetriever(engine, baselines)
    horizon = GraphHorizonDetector(engine)
    llm = CachedLLMClient()

    print(f"External GraphHorizonDetector unsupervised corpus_years: {sorted(horizon.corpus_years)}", flush=True)

    # Pre-warm query embeddings (populates both SQLite and in-memory QueryEmbedder cache)
    print("Pre-warming embeddings for 100 external queries...", flush=True)
    for it in items:
        engine.embedder.encode(it["question"])

    # Frozen method suite (8 base retrievers + 3 zero-LLM routed compositions)
    retrievers: dict[str, Callable[[str], dict[str, Any]]] = {
        "B3_Hybrid_BM25_Dense": lambda q: baselines.retrieve_hybrid_bm25_dense(q, top_k=5),
        "B5_Vanilla_HippoRAG2": lambda q: baselines.retrieve_vanilla_hipporag2(q, top_k_passages=5),
        "B7_EEMV_Vanilla_PPR": lambda q: baselines.retrieve_eemv_vanilla_ppr(q, top_k_passages=5),
        "F2x2_B_VanillaPPR_Inject": lambda q: retrieve_f2x2_cell_b_vanilla_ppr_inject(
            engine, q, alpha=ALPHA_LOCKED, max_context_chars=4500
        ),
        "F2x2_C_TMPPR_PassagesOnly": lambda q: retrieve_f2x2_cell_c_tmppr_passages_only(
            engine, q, alpha=ALPHA_LOCKED, beta=BETA_LOCKED, max_context_chars=4500
        ),
        "B8_Flat_BM25_Dense_EEMV": lambda q: flat_eemv.retrieve(
            q, top_k_events=8, top_k_static=4, top_k_passages=4, max_context_chars=4500, use_guard=True
        ),
        "Ours_EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(
            engine, q, alpha=ALPHA_LOCKED, beta=BETA_LOCKED, max_context_chars=4500
        ),
        "wo_Temporal_Weight": lambda q: retrieve_eemv_hipporag(
            engine, q, alpha=ALPHA_LOCKED, beta=0.0, max_context_chars=4500
        ),
    }

    # Measure 5-repeat CPU retrieval latency (strictly post-embedding-warm)
    print("\n--- Measuring 5-repeat CPU Retrieval Latencies (N=100) ---", flush=True)
    cpu_timing: dict[str, dict[str, float]] = {}
    for mname, fn in retrievers.items():
        cpu_timing[mname] = _measure_cpu_latency(fn, items, repeats=5)
        print(f"  CPU {mname:28s}: p50={cpu_timing[mname]['p50_ms']:6.2f} ms | p95={cpu_timing[mname]['p95_ms']:6.2f} ms | mean={cpu_timing[mname]['mean_ms']:6.2f} ms", flush=True)

    # Measure zero-LLM router overhead
    r_ms: list[float] = []
    for _ in range(5):
        for it in items:
            t0 = time.perf_counter()
            horizon.check(it["question"])
            r_ms.append((time.perf_counter() - t0) * 1000.0)
    router_overhead_ms = round(float(statistics.mean(r_ms)), 4)
    print(f"  Zero-LLM 3-Branch Router overhead: {router_overhead_ms} ms/query", flush=True)

    # Audit frozen router routing decisions on HydroExt-Beijing-100
    route_dist: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for it in items:
        oob, reason, q_info = horizon.check(it["question"])
        if oob:
            br = f"Branch3_AutoBeta0({reason})"
        elif q_info["is_aggregation_or_compare"]:
            br = "Branch2_Ours_EEMV_Graph"
        else:
            br = "Branch1_B3_Hybrid"
        route_dist[it["question_type"]][br] += 1
    print("\n--- Frozen Zero-LLM 3-Branch Routing Distribution on HydroExt-Beijing-100 ---", flush=True)
    for qt in TYPES:
        print(f"  {qt:18s}: {dict(route_dist[qt])}", flush=True)

    # Run all 8 base methods on BOTH frozen backbones
    all_summaries: dict[str, dict[str, dict[str, Any]]] = {}
    all_details: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for bb in BACKBONES:
        print(f"\n=== Running Frozen External Eval on Backbone: {bb} ===", flush=True)
        all_summaries[bb] = {}
        all_details[bb] = {}
        for mname, fn in retrievers.items():
            s, det = _run_and_save_ext(mname, fn, items, llm, bb, workers=16)
            all_summaries[bb][mname] = s
            all_details[bb][mname] = det

        # Exact cached compositions for frozen Zero-LLM Routers
        def _sel_2branch(q: str) -> str:
            return "Ours_EEMV_HippoRAG" if analyze_query(q)["is_aggregation_or_compare"] else "B3_Hybrid_BM25_Dense"

        def _sel_3branch(q: str) -> str:
            oob, _, q_info = horizon.check(q)
            if oob:
                return "wo_Temporal_Weight"
            return "Ours_EEMV_HippoRAG" if q_info["is_aggregation_or_compare"] else "B3_Hybrid_BM25_Dense"

        def _sel_autobeta0(q: str) -> str:
            oob, _, _ = horizon.check(q)
            return "wo_Temporal_Weight" if oob else "Ours_EEMV_HippoRAG"

        for rname, sfn in (
            ("Router_2Branch", _sel_2branch),
            ("Router_3Branch_AutoBeta0", _sel_3branch),
            ("Ours_AutoBeta0", _sel_autobeta0),
        ):
            r_sum, r_det = _compose_routed_records(rname, items, all_details[bb], sfn, router_overhead_ms)
            r_sum["model"] = bb
            all_summaries[bb][rname] = r_sum
            all_details[bb][rname] = r_det
            save_json(EXT_RESULTS_DIR / f"summary_{bb}_{rname}.json", r_sum, indent=2)
            save_json(EXT_RESULTS_DIR / f"details_{bb}_{rname}.json", r_det, indent=None)
            bt = r_sum["by_type"]
            basic = (bt["T1_single_hop"]["strict_acc"] * bt["T1_single_hop"]["n"] + bt["T2_static"]["strict_acc"] * bt["T2_static"]["n"]) / (bt["T1_single_hop"]["n"] + bt["T2_static"]["n"])
            cplx = (bt["T3_multihop"]["strict_acc"] * bt["T3_multihop"]["n"] + bt["T4_aggregation"]["strict_acc"] * bt["T4_aggregation"]["n"]) / (bt["T3_multihop"]["n"] + bt["T4_aggregation"]["n"])
            print(
                f"  [{bb}] {rname:28s} | All={r_sum['overall_strict_acc']*100:5.2f}% "
                f"| Basic(T1+T2)={basic*100:5.2f}% | Cplx(T3+T4)={cplx*100:5.2f}% "
                f"| T3={bt['T3_multihop']['strict_acc']*100:5.2f}% T4={bt['T4_aggregation']['strict_acc']*100:5.2f}% "
                f"T5={bt['T5_unanswerable']['strict_acc']*100:5.2f}% | Tok={r_sum['avg_total_tokens']:.0f}",
                flush=True,
            )

    # Build statistical contrasts & 2x2 factorial receipts
    subsets = {
        "Overall_100": set(TYPES),
        "Basic_T1T2_30": {"T1_single_hop", "T2_static"},
        "Complex_T3T4_60": {"T3_multihop", "T4_aggregation"},
        "T3_multihop_30": {"T3_multihop"},
        "T4_aggregation_30": {"T4_aggregation"},
        "T5_unanswerable_10": {"T5_unanswerable"},
    }

    def _filter_sub(rows: list[dict[str, Any]], qtypes: set[str]) -> list[dict[str, Any]]:
        return [r for r in rows if r["question_type"] in qtypes]

    def _cluster_key(rec: dict[str, Any]) -> str:
        gpids = rec.get("gold_passage_ids") or []
        if gpids:
            # Group by chapter suffix (e.g., U05-P01 or U09-P02) so cross-year pairs share chapter cluster
            return gpids[0].split("-", 3)[-1]
        return f"T5_{rec['qid']}"

    contrast_pairs = [
        ("Ours_vs_B3", "Ours_EEMV_HippoRAG", "B3_Hybrid_BM25_Dense"),
        ("Ours_vs_B5_OpenIE", "Ours_EEMV_HippoRAG", "B5_Vanilla_HippoRAG2"),
        ("Ours_vs_B7_VanillaPPR", "Ours_EEMV_HippoRAG", "B7_EEMV_Vanilla_PPR"),
        ("Ours_vs_B8_FlatEEMV", "Ours_EEMV_HippoRAG", "B8_Flat_BM25_Dense_EEMV"),
        ("B8_FlatEEMV_vs_B3", "B8_Flat_BM25_Dense_EEMV", "B3_Hybrid_BM25_Dense"),
        ("Router3_vs_B3", "Router_3Branch_AutoBeta0", "B3_Hybrid_BM25_Dense"),
        ("Router3_vs_Ours", "Router_3Branch_AutoBeta0", "Ours_EEMV_HippoRAG"),
        ("Router3_vs_B8", "Router_3Branch_AutoBeta0", "B8_Flat_BM25_Dense_EEMV"),
        ("F2x2_D_vs_C_Inject", "Ours_EEMV_HippoRAG", "F2x2_C_TMPPR_PassagesOnly"),
        ("F2x2_B_vs_A_Inject", "F2x2_B_VanillaPPR_Inject", "B7_EEMV_Vanilla_PPR"),
        ("F2x2_C_vs_A_Walk", "F2x2_C_TMPPR_PassagesOnly", "B7_EEMV_Vanilla_PPR"),
    ]

    contrasts: dict[str, dict[str, dict[str, Any]]] = {}
    factorial_2x2: dict[str, dict[str, Any]] = {}

    for bb in BACKBONES:
        contrasts[bb] = {}
        factorial_2x2[bb] = {}
        for sname, qtypes in subsets.items():
            contrasts[bb][sname] = {}
            for cname, ma, mb in contrast_pairs:
                ra = _filter_sub(all_details[bb][ma], qtypes)
                rb = _filter_sub(all_details[bb][mb], qtypes)
                st = _paired_contrast(ra, rb)
                if sname in {"Overall_100", "Complex_T3T4_60"}:
                    st["cluster_boot"] = _cluster_paired_diff_ci(ra, rb, _cluster_key)
                contrasts[bb][sname][cname] = st

            factorial_2x2[bb][sname] = _factorial_interaction(
                _filter_sub(all_details[bb]["B7_EEMV_Vanilla_PPR"], qtypes),
                _filter_sub(all_details[bb]["F2x2_B_VanillaPPR_Inject"], qtypes),
                _filter_sub(all_details[bb]["F2x2_C_TMPPR_PassagesOnly"], qtypes),
                _filter_sub(all_details[bb]["Ours_EEMV_HippoRAG"], qtypes),
            )

    # T4 sub-breakdown (Cross-passage Table 3-1 vs 2-year sum vs Single-passage)
    t4_multi_qids = {it["qid"] for it in items if it["question_type"] == "T4_aggregation" and len(it["gold_passage_ids"]) >= 2}
    t4_single_qids = {it["qid"] for it in items if it["question_type"] == "T4_aggregation" and len(it["gold_passage_ids"]) == 1}
    t4_split: dict[str, dict[str, dict[str, float]]] = {}
    for bb in BACKBONES:
        t4_split[bb] = {}
        for mname, rows in all_details[bb].items():
            rm = [r for r in rows if r["qid"] in t4_multi_qids]
            rs = [r for r in rows if r["qid"] in t4_single_qids]
            t4_split[bb][mname] = {
                "t4_multipassage_n": len(rm),
                "t4_multipassage_acc": round(sum(int(r["strict_correct"]) for r in rm) / max(1, len(rm)), 4),
                "t4_singlepassage_n": len(rs),
                "t4_singlepassage_acc": round(sum(int(r["strict_correct"]) for r in rs) / max(1, len(rs)), 4),
            }

    # Zero-API deterministic representation audit on external corpus
    ext_rep_audit = _run_external_representation_audit(items)

    # Compact method table
    method_table: dict[str, dict[str, Any]] = {}
    for bb in BACKBONES:
        method_table[bb] = {}
        for mname, s in all_summaries[bb].items():
            bt = s["by_type"]
            n_b = bt["T1_single_hop"]["n"] + bt["T2_static"]["n"]
            n_c = bt["T3_multihop"]["n"] + bt["T4_aggregation"]["n"]
            acc_b = (bt["T1_single_hop"]["strict_acc"] * bt["T1_single_hop"]["n"] + bt["T2_static"]["strict_acc"] * bt["T2_static"]["n"]) / n_b
            acc_c = (bt["T3_multihop"]["strict_acc"] * bt["T3_multihop"]["n"] + bt["T4_aggregation"]["strict_acc"] * bt["T4_aggregation"]["n"]) / n_c
            method_table[bb][mname] = {
                "overall_strict_acc": s["overall_strict_acc"],
                "overall_strict_ci95": s["overall_strict_ci95"],
                "overall_relaxed_acc": s["overall_relaxed_acc"],
                "basic_t1t2_acc": round(acc_b, 4),
                "complex_t3t4_acc": round(acc_c, 4),
                "T1": bt["T1_single_hop"]["strict_acc"],
                "T2": bt["T2_static"]["strict_acc"],
                "T3": bt["T3_multihop"]["strict_acc"],
                "T4": bt["T4_aggregation"]["strict_acc"],
                "T5": bt["T5_unanswerable"]["strict_acc"],
                "recall_at_5": s["recall_at_5"],
                "recall_at_10": s["recall_at_10"],
                "ndcg_at_10": s["ndcg_at_10"],
                "avg_input_tokens": s["avg_input_tokens"],
                "avg_output_tokens": s["avg_output_tokens"],
                "avg_total_tokens": s["avg_total_tokens"],
                "cpu_timing_ms": cpu_timing.get(mname, {"mean_ms": s.get("avg_cpu_ms")}),
            }

    master = {
        "benchmark": "HydroExt-Beijing-100",
        "protocol": "100% Frozen Zero-Shot External Transfer (zero prompt/hyperparameter/router edits)",
        "router_overhead_ms": router_overhead_ms,
        "router_distribution": {k: dict(v) for k, v in route_dist.items()},
        "method_table": method_table,
        "contrasts": contrasts,
        "factorial_2x2": factorial_2x2,
        "t4_multipassage_split": t4_split,
        "external_representation_audit": ext_rep_audit,
    }
    save_json(EXT_RESULTS_DIR / "ext_beijing_master_receipts.json", master, indent=2)
    print("\n=== SAVED ext_beijing_master_receipts.json ===", flush=True)
    print(json.dumps(ext_rep_audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
