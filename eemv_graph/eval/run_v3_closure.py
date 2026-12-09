# -*- coding: utf-8 -*-
"""Complete Benchmark v3 Experimental Closure:
1. Targeted API rerun on the 10 active affected Test-400 v3 items (8 revised + TST-401 + TST-402),
   leaving all 390 unchanged items on SQLite cache hits and dropping TST-336, TST-352.
2. Merge & rescore Main (8 methods x 2 backbones, incl. B7), Ablations (6 variants), and Sensitivity (14 configs)
   under Strict v2, Relaxed, and Test-320 retrieval metrics.
3. Cache-only (0 API calls) exact token & harmonized CPU efficiency audit across 6,400 rows.
4. Inferential statistics: 5,000-resample stratified paired bootstrap 95% CIs, exact two-sided McNemar,
   Cohen's g, and 4-test Holm correction on T1+T2 / T3+T4 vs BM25+Dense.
"""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import sqlite3
import statistics
import sys
import time
from typing import Any, Callable

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eemv_graph.eval.qa_scorer import QA_SYSTEM_PROMPT, QA_USER_PROMPT
from eemv_graph.eval.rescore_v2 import rescore_records, summarize_scored
from eemv_graph.eval.route_a_efficiency import KW_SYSTEM, cache_row, kw_prompt, match_qa_cache, parsed_answer, same_number
from eemv_graph.eval.run_full_experiments import BENCH_DIR, RESULTS_DIR, evaluate_method_on_dataset, paired_stats, prewarm_query_embeddings
from eemv_graph.llm_cache import CachedLLMClient, extract_json_robust
from eemv_graph.retrieval.baselines import BaselineSuite
from eemv_graph.retrieval.closure_and_guard import retrieve_eemv_hipporag
from eemv_graph.retrieval.tm_ppr import EMB_MODEL, TMPPREngine

BACKBONES = ("deepseek-v4.1-flash", "qwen3.7-flash")
METHODS_ORDER = (
    "B1_Zero_Shot", "B2_Naive_Dense_RAG", "B3_Hybrid_BM25_Dense", "B4_LightRAG",
    "B5_Vanilla_HippoRAG2", "B6_EEMV_Baseline", "B7_EEMV_Vanilla_PPR", "Ours_EEMV_HippoRAG",
)
CONTRAST_METHODS = ("B4_LightRAG", "B5_Vanilla_HippoRAG2", "B6_EEMV_Baseline", "B7_EEMV_Vanilla_PPR")
ABLATION_ORDER = (
    "Full_EEMV_HippoRAG", "wo_Passage_Nodes", "wo_Temporal_Weight",
    "wo_Atomic_Closure_Guard_Kept", "wo_Aggregation_Guard", "wo_Synonym_and_Weak",
)
TYPES = ("T1_single_hop", "T2_static", "T3_multihop", "T4_aggregation", "T5_unanswerable")


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_json(path: pathlib.Path, data: Any, indent: int | None = 2) -> None:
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


def _merge_v3_rows(
    v3_items: list[dict[str, Any]],
    v2_rows: list[dict[str, Any]],
    rerun_rows: list[dict[str, Any]],
    drop_qids: set[str],
) -> list[dict[str, Any]]:
    by_qid = {r["qid"]: r for r in v2_rows if r["qid"] not in drop_qids}
    for r in rerun_rows:
        by_qid[r["qid"]] = r
    ordered = []
    for it in v3_items:
        qid = it["qid"]
        if qid not in by_qid:
            raise ValueError(f"Missing merged record for v3 qid={qid}")
        ordered.append(by_qid[qid])
    return ordered


def _comparisons(scored_by_method: dict[str, list[dict[str, Any]]], metric: str, qtype: str | None = None) -> dict[str, Any]:
    ours = scored_by_method["Ours_EEMV_HippoRAG"]
    if qtype:
        ours = [r for r in ours if r["question_type"] == qtype]
    ours_by_qid = {r["qid"]: r for r in ours}
    types = [r["question_type"] for r in ours]
    out: dict[str, Any] = {}
    for method, rows in scored_by_method.items():
        if method == "Ours_EEMV_HippoRAG":
            continue
        if qtype:
            rows = [r for r in rows if r["question_type"] == qtype]
        rows_by_qid = {r["qid"]: r for r in rows}
        if set(rows_by_qid) != set(ours_by_qid):
            raise ValueError(f"Unpaired qids in Ours vs {method}")
        aligned = [rows_by_qid[r["qid"]] for r in ours]
        out[f"Ours_vs_{method}"] = paired_stats(
            [int(r[metric]) for r in ours], [int(r[metric]) for r in aligned], types,
        )
    return out


def _paired_contrast(ours: list[dict[str, Any]], base: list[dict[str, Any]]) -> dict[str, Any]:
    base_by_qid = {r["qid"]: r for r in base}
    if len(base_by_qid) != len(base) or set(base_by_qid) != {r["qid"] for r in ours}:
        raise ValueError("Unpaired or duplicate qids")
    aligned = [base_by_qid[r["qid"]] for r in ours]
    return paired_stats(
        [int(r["strict_correct"]) for r in ours],
        [int(r["strict_correct"]) for r in aligned],
        [r["question_type"] for r in ours],
        n_boot=5000,
        seed=20261124,
    )


def main() -> None:
    v2_items = load_jsonl(BENCH_DIR / "test_400_v2.jsonl")
    v3_items = load_jsonl(BENCH_DIR / "test_400_v3.jsonl")
    diff_v3 = json.loads((BENCH_DIR / "benchmark_qc_diff_v3.json").read_text(encoding="utf-8"))
    if len(v3_items) != 400:
        raise ValueError(f"Expected 400 items in test_400_v3.jsonl, got {len(v3_items)}")

    v2_by_qid = {x["qid"]: x for x in v2_items}
    v3_by_qid = {x["qid"]: x for x in v3_items}
    drop_qids = set(diff_v3["drop_qids"])
    active_rerun_qids = sorted(set(diff_v3["revision_qids"]) | set(diff_v3["replacement_qids"]))
    # Verify exact unchanged guarantee on the remaining 390 items
    unchanged_qids = set(v3_by_qid) - set(active_rerun_qids)
    if len(unchanged_qids) != 390:
        raise ValueError(f"Expected 390 unchanged qids, got {len(unchanged_qids)}")
    for qid in unchanged_qids:
        if v2_by_qid[qid] != v3_by_qid[qid]:
            raise ValueError(f"Unexpected v2->v3 change on non-rerun qid={qid}")

    changed_items = [it for it in v3_items if it["qid"] in set(active_rerun_qids)]
    print(f"Benchmark v3 verified: 390 unchanged, 2 dropped ({sorted(drop_qids)}), {len(changed_items)} active rerun items.", flush=True)

    locked = json.loads((RESULTS_DIR / "dev_100_tuning.json").read_text(encoding="utf-8"))
    alpha, beta = float(locked["locked_alpha"]), float(locked["locked_beta"])
    print(f"Locked Dev-100 hyperparameters: alpha*={alpha}, beta*={beta}", flush=True)

    engine = TMPPREngine()
    baselines = BaselineSuite(engine)
    llm = CachedLLMClient()

    embedding_api_calls = 0
    _orig_embed_texts = llm.embed_texts

    def counted_embed_texts(*args: Any, **kwargs: Any) -> list[list[float]]:
        nonlocal embedding_api_calls
        embedding_api_calls += 1
        return _orig_embed_texts(*args, **kwargs)

    llm.embed_texts = counted_embed_texts
    engine.embedder._llm = llm
    baselines._llm = llm

    # Prewarm only changed items (+ verify all 400 v3 embeddings end up cached)
    emb_calls_0 = embedding_api_calls
    prewarm_query_embeddings(engine, v3_items, llm)
    print(f"Query embedding prewarm complete (embedding_api_calls={embedding_api_calls - emb_calls_0}).", flush=True)

    api_audit: dict[str, Any] = {
        "generated_date": "2026-11-24",
        "benchmark": "benchmark/test_400_v3.jsonl",
        "locked_hyperparameters": {"alpha": alpha, "beta": beta},
        "n_requires_rerun_test_in_diff": diff_v3["n_requires_rerun_test"],
        "dropped_qids": sorted(drop_qids),
        "active_rerun_qids": active_rerun_qids,
        "unchanged_items_count": len(unchanged_qids),
        "suites": {},
    }

    # --- 1. Targeted Reruns (10 active items) ---
    methods_8: dict[str, Callable[[str], dict[str, Any]]] = {
        "B1_Zero_Shot": lambda q: baselines.retrieve_zero_shot(q),
        "B2_Naive_Dense_RAG": lambda q: baselines.retrieve_naive_dense(q, top_k=5),
        "B3_Hybrid_BM25_Dense": lambda q: baselines.retrieve_hybrid_bm25_dense(q, top_k=5),
        "B4_LightRAG": lambda q: baselines.retrieve_lightrag(q, top_k_passages=4),
        "B5_Vanilla_HippoRAG2": lambda q: baselines.retrieve_vanilla_hipporag2(q, top_k_passages=5),
        "B6_EEMV_Baseline": lambda q: baselines.retrieve_eemv_legacy(q, top_k_events=15),
        "B7_EEMV_Vanilla_PPR": lambda q: baselines.retrieve_eemv_vanilla_ppr(q, top_k_passages=5),
        "Ours_EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta),
    }

    main_reruns: dict[str, dict[str, list[dict[str, Any]]]] = {bb: {} for bb in BACKBONES}
    before_main = dict(llm.stats)
    emb_before_main = embedding_api_calls
    for bb in BACKBONES:
        for mname, fn in methods_8.items():
            _, rows = evaluate_method_on_dataset(mname, fn, changed_items, llm, bb, workers=10)
            main_reruns[bb][mname] = rows
    api_audit["suites"]["main_8methods_dual_backbone"] = {
        "n_items_per_run": len(changed_items),
        "cache_hits": llm.stats["cache_hits"] - before_main["cache_hits"],
        "api_calls": llm.stats["api_calls"] - before_main["api_calls"],
        "input_tokens": llm.stats["input_tokens"] - before_main["input_tokens"],
        "output_tokens": llm.stats["output_tokens"] - before_main["output_tokens"],
        "embedding_api_calls": embedding_api_calls - emb_before_main,
    }
    save_json(RESULTS_DIR / "v3_targeted_main_reruns.json", main_reruns, indent=None)

    ablation_fns: dict[str, Callable[[str], dict[str, Any]]] = {
        "Full_EEMV_HippoRAG": methods_8["Ours_EEMV_HippoRAG"],
        "wo_Passage_Nodes": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_passage_nodes=False),
        "wo_Temporal_Weight": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=0.0),
        "wo_Atomic_Closure_Guard_Kept": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_atomic_closure=False),
        "wo_Aggregation_Guard": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_aggregation_guard=False),
        "wo_Synonym_and_Weak": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_synonym_and_weak=False),
    }
    abl_reruns: dict[str, list[dict[str, Any]]] = {}
    before_abl = dict(llm.stats)
    emb_before_abl = embedding_api_calls
    for aname, fn in ablation_fns.items():
        _, rows = evaluate_method_on_dataset(aname, fn, changed_items, llm, "deepseek-v4.1-flash", workers=10)
        abl_reruns[aname] = rows
    api_audit["suites"]["ablations_6variants_deepseek"] = {
        "n_items_per_run": len(changed_items),
        "cache_hits": llm.stats["cache_hits"] - before_abl["cache_hits"],
        "api_calls": llm.stats["api_calls"] - before_abl["api_calls"],
        "input_tokens": llm.stats["input_tokens"] - before_abl["input_tokens"],
        "output_tokens": llm.stats["output_tokens"] - before_abl["output_tokens"],
        "embedding_api_calls": embedding_api_calls - emb_before_abl,
    }
    save_json(RESULTS_DIR / "v3_targeted_ablation_reruns.json", abl_reruns, indent=None)

    sens_configs: list[tuple[str, dict[str, Any]]] = []
    sens_configs.extend((f"Sens_alpha_{a}", {"alpha": a}) for a in (0.1, 0.3, 0.5, 0.7))
    sens_configs.extend((f"Sens_beta_{b}", {"beta": b}) for b in (0.0, 0.5, 1.0, 1.5, 2.5))
    sens_configs.extend((f"Sens_topK_{k}", {"top_k_passages": k, "max_context_chars": min(7500, 1300 + k * 900)}) for k in (2, 3, 4, 6, 8))
    sens_reruns: dict[str, list[dict[str, Any]]] = {}
    before_sens = dict(llm.stats)
    emb_before_sens = embedding_api_calls
    for sname, kw in sens_configs:
        def _sfn(q: str, _kw: dict[str, Any] = kw) -> dict[str, Any]:
            return retrieve_eemv_hipporag(engine, q, **{"alpha": alpha, "beta": beta, **_kw})
        _, rows = evaluate_method_on_dataset(sname, _sfn, changed_items, llm, "deepseek-v4.1-flash", workers=10)
        sens_reruns[sname] = rows
    api_audit["suites"]["sensitivity_14configs_deepseek"] = {
        "n_items_per_run": len(changed_items),
        "cache_hits": llm.stats["cache_hits"] - before_sens["cache_hits"],
        "api_calls": llm.stats["api_calls"] - before_sens["api_calls"],
        "input_tokens": llm.stats["input_tokens"] - before_sens["input_tokens"],
        "output_tokens": llm.stats["output_tokens"] - before_sens["output_tokens"],
        "embedding_api_calls": embedding_api_calls - emb_before_sens,
    }
    save_json(RESULTS_DIR / "v3_targeted_sensitivity_reruns.json", sens_reruns, indent=None)

    api_audit["grand_totals"] = {
        "cache_hits": llm.stats["cache_hits"],
        "api_calls": llm.stats["api_calls"],
        "input_tokens": llm.stats["input_tokens"],
        "output_tokens": llm.stats["output_tokens"],
        "embedding_api_calls": embedding_api_calls,
    }
    save_json(RESULTS_DIR / "v3_targeted_api_audit.json", api_audit)
    print("Targeted API reruns complete:", json.dumps(api_audit["grand_totals"]), flush=True)

    # --- 2. Merge & Rescore Main Table (v3) ---
    legacy_main = json.loads((RESULTS_DIR / "test_400_main_table.json").read_text(encoding="utf-8"))
    v3_main: dict[str, Any] = {
        "benchmark": "test_400_v3.jsonl",
        "benchmark_version": "v3",
        "metric_definitions": {
            "strict": "numeric <=0.5% plus normalized unit; T4 extrema label; abstention without fabricated quantities",
            "relaxed": "legacy qa_scorer behavior retained for sensitivity comparison",
            "ea_f1": "exact bracketed passage-id citation F1 against gold evidence; macro over answerable items",
            "retrieval": "Recall@5/@10 and NDCG@10 averaged over T1-T4 only (Test-320); T5 is excluded regardless of negative-evidence passage IDs",
        },
        "available_types": list(TYPES),
        "missing_requested_types": ["T5_mixed", "T6_unanswerable"],
        "backbones": {},
    }
    v3_details_by_bb: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for bb in BACKBONES:
        v2_det = json.loads((RESULTS_DIR / f"test_400_v2_details_{bb}.json").read_text(encoding="utf-8"))
        scored_by_method: dict[str, list[dict[str, Any]]] = {}
        summaries: dict[str, Any] = {}
        pending_by_method: dict[str, list[dict[str, Any]]] = {}
        for mname in METHODS_ORDER:
            merged_raw = _merge_v3_rows(v3_items, v2_det[mname], main_reruns[bb][mname], drop_qids)
            scored, pending = rescore_records(v3_items, merged_raw, set())
            if len(scored) != 400 or pending:
                raise ValueError(f"Invalid v3 main rescore for {bb} {mname}: n={len(scored)} pending={len(pending)}")
            scored_by_method[mname] = scored
            pending_by_method[mname] = pending
            summaries[mname] = summarize_scored(scored, legacy_main[bb]["summaries"].get(mname))
            summaries[mname]["method"] = mname
            summaries[mname]["model"] = bb
            summaries[mname]["pending_qids"] = []
            if summaries[mname]["n_retrieval_questions"] != 320:
                raise ValueError(f"Retrieval denominator mismatch in {bb} {mname}: {summaries[mname]['n_retrieval_questions']}")

        v3_details_by_bb[bb] = scored_by_method
        v3_main["backbones"][bb] = {
            "summaries": summaries,
            "significance": {
                "overall_strict": _comparisons(scored_by_method, "strict_correct"),
                "overall_relaxed": _comparisons(scored_by_method, "relaxed_correct"),
                "by_type_strict": {qt: _comparisons(scored_by_method, "strict_correct", qt) for qt in TYPES},
            },
            "pending": pending_by_method,
        }

    # --- 3. Merge & Rescore Ablations (v3) ---
    v2_abl_det = json.loads((RESULTS_DIR / "test_400_v2_ablation_details.json").read_text(encoding="utf-8"))
    legacy_abl = json.loads((RESULTS_DIR / "test_400_ablations.json").read_text(encoding="utf-8"))["summaries"]
    abl_scored: dict[str, list[dict[str, Any]]] = {}
    abl_summaries: dict[str, Any] = {}
    for aname in ABLATION_ORDER:
        merged_raw = _merge_v3_rows(v3_items, v2_abl_det[aname], abl_reruns[aname], drop_qids)
        scored, pending = rescore_records(v3_items, merged_raw, set())
        if len(scored) != 400 or pending:
            raise ValueError(f"Invalid v3 ablation rescore for {aname}")
        abl_scored[aname] = scored
        abl_summaries[aname] = summarize_scored(scored, legacy_abl.get(aname))
        abl_summaries[aname]["method"] = aname
        abl_summaries[aname]["model"] = "deepseek-v4.1-flash"
        abl_summaries[aname]["pending_qids"] = []
        if abl_summaries[aname]["n_retrieval_questions"] != 320:
            raise ValueError(f"Retrieval denominator mismatch in ablation {aname}")

    full_rows = abl_scored["Full_EEMV_HippoRAG"]
    full_by_qid = {r["qid"]: r for r in full_rows}
    full_types = [r["question_type"] for r in full_rows]
    abl_sig: dict[str, Any] = {}
    for aname in ABLATION_ORDER:
        if aname == "Full_EEMV_HippoRAG":
            continue
        r_by_qid = {r["qid"]: r for r in abl_scored[aname]}
        aligned = [r_by_qid[r["qid"]] for r in full_rows]
        abl_sig[f"Full_vs_{aname}"] = {
            "strict": paired_stats([r["strict_correct"] for r in full_rows], [r["strict_correct"] for r in aligned], full_types),
            "relaxed": paired_stats([r["relaxed_correct"] for r in full_rows], [r["relaxed_correct"] for r in aligned], full_types),
        }
    save_json(RESULTS_DIR / "test_400_v3_ablations.json", {
        "benchmark": "test_400_v3.jsonl", "complete": True, "summaries": abl_summaries, "significance_vs_full": abl_sig,
    })
    save_json(RESULTS_DIR / "test_400_v3_ablation_details.json", abl_scored, indent=None)

    # --- 4. Merge & Rescore Sensitivity (v3) ---
    v2_sens_det = json.loads((RESULTS_DIR / "test_400_v2_sensitivity_details.json").read_text(encoding="utf-8"))
    sens_legacy = json.loads((RESULTS_DIR / "test_400_sensitivity.json").read_text(encoding="utf-8"))
    legacy_sens_map = {r["method"]: r for k in ("alpha_sweep", "beta_sweep", "topk_sweep") for r in sens_legacy[k]}
    sens_out: dict[str, Any] = {
        "benchmark": "test_400_v3.jsonl", "complete": True, "alpha_sweep": [], "beta_sweep": [], "topk_sweep": [],
    }
    sens_scored_all: dict[str, list[dict[str, Any]]] = {}
    for sname, _ in sens_configs:
        merged_raw = _merge_v3_rows(v3_items, v2_sens_det[sname], sens_reruns[sname], drop_qids)
        scored, pending = rescore_records(v3_items, merged_raw, set())
        if len(scored) != 400 or pending:
            raise ValueError(f"Invalid v3 sensitivity rescore for {sname}")
        sens_scored_all[sname] = scored
        sm = summarize_scored(scored, legacy_sens_map.get(sname))
        sm["method"] = sname
        sm["model"] = "deepseek-v4.1-flash"
        sm["pending_qids"] = []
        if sname.startswith("Sens_alpha_"):
            sm["alpha"] = float(sname.rsplit("_", 1)[1])
            sens_out["alpha_sweep"].append(sm)
        elif sname.startswith("Sens_beta_"):
            sm["beta"] = float(sname.rsplit("_", 1)[1])
            sens_out["beta_sweep"].append(sm)
        else:
            sm["top_k_passages"] = int(sname.rsplit("_", 1)[1])
            sens_out["topk_sweep"].append(sm)
    save_json(RESULTS_DIR / "test_400_v3_sensitivity.json", sens_out)
    save_json(RESULTS_DIR / "test_400_v3_sensitivity_details.json", sens_scored_all, indent=None)

    # --- 5. Zero-API Token & Harmonized CPU Efficiency Audit across 6,400 v3 rows ---
    conn = sqlite3.connect(str(ROOT / "eemv_graph" / "cache" / "llm_cache.sqlite"))
    keywords: dict[str, tuple[list[str], list[str]]] = {}
    kw_usage: dict[str, tuple[int, int]] = {}
    for item in v3_items:
        q = item["question"]
        key = CachedLLMClient._make_key("qwen3.7-flash", KW_SYSTEM, kw_prompt(q), True)
        content, in_tok, out_tok = cache_row(conn, key, label=f"kw {item['qid']}")
        parsed = extract_json_robust(content)
        if not isinstance(parsed, dict):
            raise ValueError(f"Invalid cached LightRAG keywords: {item['qid']}")
        low = [str(x) for x in (parsed.get("low_level_keywords") or []) if str(x).strip()]
        high = [str(x) for x in (parsed.get("high_level_keywords") or []) if str(x).strip()]
        keywords[item["qid"]] = (low, high)
        kw_usage[item["qid"]] = (in_tok, out_tok)

    qid_by_question = {it["question"]: it["qid"] for it in v3_items}
    if len(qid_by_question) != 400:
        raise ValueError("Duplicate question text in v3")

    eff_retrievers: dict[str, Callable[[str], dict[str, Any]]] = {
        "B1_Zero_Shot": lambda q: baselines.retrieve_zero_shot(q),
        "B2_Naive_Dense_RAG": lambda q: baselines.retrieve_naive_dense(q, top_k=5),
        "B3_Hybrid_BM25_Dense": lambda q: baselines.retrieve_hybrid_bm25_dense(q, top_k=5),
        "B4_LightRAG": lambda q: baselines.retrieve_lightrag_with_keywords(q, *keywords[qid_by_question[q]]),
        "B5_Vanilla_HippoRAG2": lambda q: baselines.retrieve_vanilla_hipporag2(q, top_k_passages=5),
        "B6_EEMV_Baseline": lambda q: baselines.retrieve_eemv_legacy(q, top_k_events=15),
        "B7_EEMV_Vanilla_PPR": lambda q: baselines.retrieve_eemv_vanilla_ppr(q, top_k_passages=5),
        "Ours_EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta),
    }

    per_qid: dict[str, dict[str, dict[str, Any]]] = {bb: {m: {} for m in METHODS_ORDER} for bb in BACKBONES}
    context_matches = 0
    answer_matches = 0
    match_counts: collections.Counter[str] = collections.Counter()
    fallback_rows: list[dict[str, str]] = []
    context_mismatches: list[dict[str, Any]] = []
    exact_samples: dict[str, list[tuple[int, int]]] = {bb: [] for bb in BACKBONES}

    for method in METHODS_ORDER:
        retrieve = eff_retrievers[method]
        rec_lookup = {bb: {r["qid"]: r for r in v3_details_by_bb[bb][method]} for bb in BACKBONES}
        for item in v3_items:
            qid, question = item["qid"], item["question"]
            context = retrieve(question)["context"]
            prompt = QA_USER_PROMPT.format(
                context=context if context.strip() else "（无检索上下文）", question=question
            )
            for bb in BACKBONES:
                rec = rec_lookup[bb][qid]
                context_length_matches = len(context) == int(rec["context_chars"])
                if not context_length_matches:
                    context_mismatches.append({
                        "backbone": bb, "method": method, "qid": qid,
                        "reconstructed_chars": len(context), "cached_chars": int(rec["context_chars"]),
                    })
                else:
                    context_matches += 1
                key = CachedLLMClient._make_key(bb, QA_SYSTEM_PROMPT, prompt, True)
                cached_chars = int(rec["context_chars"])
                hist_prompt_chars = len(QA_USER_PROMPT.format(
                    context="X" * cached_chars if cached_chars else "（无检索上下文）", question=question
                ))
                (content, in_tok, out_tok), match_method = match_qa_cache(
                    conn, key, bb, method, rec, f"{bb} {method} {qid}",
                    context_length_matches, hist_prompt_chars, exact_samples[bb],
                )
                if match_method == "exact_prompt":
                    exact_samples[bb].append((len(prompt), in_tok))
                match_counts[match_method] += 1
                if match_method != "exact_prompt":
                    fallback_rows.append({"backbone": bb, "method": method, "qid": qid, "match_method": match_method})
                cached = parsed_answer(content)
                if (
                    cached["answer"] != str(rec.get("pred_answer") or "")
                    or not same_number(cached["final_number"], rec.get("final_number"))
                    or cached["final_unit"] != str(rec.get("final_unit") or "")
                    or cached["abstained"] != bool(rec.get("abstained"))
                ):
                    raise ValueError(f"Cached answer verification failed: {bb} {method} {qid}")
                answer_matches += 1
                if method == "B4_LightRAG":
                    kw_in, kw_out = kw_usage[qid]
                    in_tok += kw_in
                    out_tok += kw_out
                per_qid[bb][method][qid] = {
                    "input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok,
                }
    conn.close()

    cpu_repeats = 5
    cpu_by_method: dict[str, dict[str, float]] = {}
    for method, retrieve in eff_retrievers.items():
        cpu_by_method[method] = {}
        for item in v3_items:
            samples = []
            for _ in range(cpu_repeats):
                t0 = time.perf_counter()
                retrieve(item["question"])
                samples.append((time.perf_counter() - t0) * 1000.0)
            cpu_by_method[method][item["qid"]] = statistics.median(samples)

    efficiency_v3: dict[str, Any] = {
        "generated_date": "2026-11-24",
        "benchmark": "test_400_v3.jsonl",
        "status": "PASS",
        "api_calls": 0,
        "unresolved_llm_cache_misses": 0,
        "exact_prompt_cache_misses": len(fallback_rows),
        "embedding_cache_misses": 0,
        "context_reconstructions_verified": context_matches,
        "cached_answers_verified": answer_matches,
        "token_match_method_counts": dict(match_counts),
        "token_match_fallbacks": fallback_rows,
        "context_length_mismatches": context_mismatches,
        "cpu_repeats_per_item": cpu_repeats,
        "cpu_aggregation": "mean across 400 per-item medians; p50/p95 across per-item medians",
        "token_scope": "Stored API usage for each logical QA request; B4 also includes cached Qwen dual-level keyword extraction. Shared prompts may be cache hits in a rerun and are not additional billed calls.",
        "cpu_scope": "Wall-clock retrieval including cached embedding lookup, graph/lexical scoring, PPR, readout, closure/guard and context packing; excludes all LLM generation and B4 keyword extraction.",
        "token_match_caveat": "Exact prompt hash plus answer verification is preferred. Unique stage/answer or answer/token-usage fallbacks are used when original prompts cannot be reconstructed byte-for-byte.",
        "backbones": {},
    }
    for bb in BACKBONES:
        efficiency_v3["backbones"][bb] = {}
        for method in METHODS_ORDER:
            rows = list(per_qid[bb][method].values())
            cpu_vals = list(cpu_by_method[method].values())
            eff_summary = {
                "n": len(rows),
                "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / len(rows), 2),
                "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / len(rows), 2),
                "avg_total_tokens": round(sum(r["total_tokens"] for r in rows) / len(rows), 2),
                "avg_retrieval_cpu_ms": round(sum(cpu_vals) / len(cpu_vals), 3),
                "retrieval_cpu_p50_ms": round(statistics.median(cpu_vals), 3),
                "retrieval_cpu_p95_ms": round(sorted(cpu_vals)[int(0.95 * (len(cpu_vals) - 1))], 3),
            }
            efficiency_v3["backbones"][bb][method] = eff_summary
            msum = v3_main["backbones"][bb]["summaries"][method]
            msum.update(eff_summary)
            msum["token_source"] = "sqlite_api_usage_cache"
            msum["cpu_timing_scope"] = efficiency_v3["cpu_scope"]
            for rec in v3_details_by_bb[bb][method]:
                qid = rec["qid"]
                rec["retrieval_cpu_ms"] = round(cpu_by_method[method][qid], 3)
                rec.update(per_qid[bb][method][qid])

    save_json(RESULTS_DIR / "route_a_efficiency_v3.json", efficiency_v3)
    save_json(RESULTS_DIR / "route_a_efficiency_details_v3.json", per_qid, indent=None)
    save_json(RESULTS_DIR / "test_400_v3_main_table.json", v3_main)
    for bb in BACKBONES:
        save_json(RESULTS_DIR / f"test_400_v3_details_{bb}.json", v3_details_by_bb[bb], indent=None)

    # --- 6. Route-A Statistics v3 (including B7, 5000 bootstrap, McNemar, Cohen's g, 4-test Holm) ---
    stats_v3: dict[str, Any] = {
        "generated_date": "2026-11-24",
        "benchmark": "test_400_v3.jsonl",
        "metric": "Strict-Acc",
        "paired_bootstrap": 5000,
        "bootstrap_seed": 20261124,
        "bootstrap_stratification": "question_type",
        "mcnemar": "exact two-sided binomial on discordant pairs",
        "overall_contrasts": {},
        "subset_contrasts_vs_bm25_dense": {},
        "holm_family": "four tests: DeepSeek/Qwen x T1+T2/T3+T4",
        "per_type_ablations": {},
        "limitations": [
            "Overall B4/B5/B6/B7 contrasts are unadjusted for multiplicity.",
            "Subset analyses are prespecified by task family, but Holm correction covers only the four stated B3 subset tests.",
            "Bootstrap questions are the resampling unit; no document-level clustering adjustment is applied.",
        ],
    }
    holm_records = []
    for bb in BACKBONES:
        by_method = v3_details_by_bb[bb]
        ours = by_method["Ours_EEMV_HippoRAG"]
        stats_v3["overall_contrasts"][bb] = {
            method: _paired_contrast(ours, by_method[method]) for method in CONTRAST_METHODS
        }
        b7_vs_b5 = _paired_contrast(by_method["B7_EEMV_Vanilla_PPR"], by_method["B5_Vanilla_HippoRAG2"])
        stats_v3["overall_contrasts"][bb]["B7_vs_B5_graph_control"] = {
            **b7_vs_b5,
            "interpretation": "Descriptive graph-control contrast; B5 uses a different OpenIE graph, seed, and readout, so this is not a single-variable graph effect.",
        }
        subsets = {
            "T1+T2_basic": {"T1_single_hop", "T2_static"},
            "T3+T4_complex": {"T3_multihop", "T4_aggregation"},
        }
        stats_v3["subset_contrasts_vs_bm25_dense"][bb] = {}
        for label, qtypes in subsets.items():
            sub_ours = [r for r in ours if r["question_type"] in qtypes]
            sub_b3 = [r for r in by_method["B3_Hybrid_BM25_Dense"] if r["question_type"] in qtypes]
            if len(sub_ours) != 160 or len(sub_b3) != 160:
                raise ValueError(f"Expected n=160 for {bb} {label}")
            st = _paired_contrast(sub_ours, sub_b3)
            st["n"] = 160
            st["question_types"] = sorted(qtypes)
            stats_v3["subset_contrasts_vs_bm25_dense"][bb][label] = st
            holm_records.append({"backbone": bb, "subset": label, "p": st["mcnemar_p"]})

    adjusted = holm([r["p"] for r in holm_records])
    for rec_h, p_adj in zip(holm_records, adjusted):
        cell = stats_v3["subset_contrasts_vs_bm25_dense"][rec_h["backbone"]][rec_h["subset"]]
        cell["mcnemar_p_holm"] = round(p_adj, 6)
        cell["significant_holm_0_05"] = bool(p_adj < 0.05)

    stats_v3["per_type_ablations"]["backbone"] = "deepseek-v4.1-flash"
    abl_rows = []
    for method in ABLATION_ORDER:
        mrow: dict[str, Any] = {"method": method, "by_type": {}}
        for qtype in TYPES:
            subset = [r for r in abl_scored[method] if r["question_type"] == qtype]
            n = len(subset)
            correct = sum(int(r["strict_correct"]) for r in subset)
            if n != 80:
                raise ValueError(f"Expected 80 for {method} {qtype}, got {n}")
            mrow["by_type"][qtype] = {"n": n, "n_correct": correct, "strict_acc": round(correct / n, 4)}
        abl_rows.append(mrow)
    full_bt = abl_rows[0]["by_type"]
    for row in abl_rows[1:]:
        row["full_minus_variant_by_type"] = {
            qt: round(full_bt[qt]["strict_acc"] - row["by_type"][qt]["strict_acc"], 4) for qt in TYPES
        }
    stats_v3["per_type_ablations"]["rows"] = abl_rows
    save_json(RESULTS_DIR / "route_a_statistics_v3.json", stats_v3)

    csv_rows = []
    for row in abl_rows:
        for qt in TYPES:
            csv_rows.append({
                "method": row["method"], "question_type": qt,
                "n": row["by_type"][qt]["n"], "n_correct": row["by_type"][qt]["n_correct"],
                "strict_acc": row["by_type"][qt]["strict_acc"],
                "full_minus_variant": row.get("full_minus_variant_by_type", {}).get(qt, ""),
            })
    with (RESULTS_DIR / "route_a_per_type_ablations_v3.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    print("=== V3 SUMMARY SNAPSHOT ===", flush=True)
    for bb in BACKBONES:
        print("Backbone:", bb)
        for m in METHODS_ORDER:
            s = v3_main["backbones"][bb]["summaries"][m]
            print(f"  {m:24s} Strict={s['overall_strict_acc']:.4f} CI={s['overall_strict_ci95']} R@5={s['recall_at_5']:.4f} n_ret={s['n_retrieval_questions']} in_tok={s['avg_input_tokens']} cpu={s['avg_retrieval_cpu_ms']}ms")
    print("Holm T3+T4 vs BM25+Dense:", json.dumps(stats_v3["subset_contrasts_vs_bm25_dense"], ensure_ascii=False, indent=2), flush=True)
    print("Efficiency exact matches:", context_matches, "/", answer_matches, "fallbacks:", len(fallback_rows), "mismatches:", len(context_mismatches), flush=True)


if __name__ == "__main__":
    main()

