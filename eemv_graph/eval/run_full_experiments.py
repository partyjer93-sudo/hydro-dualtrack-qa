# -*- coding: utf-8 -*-
"""Stages M2.3 & M2.4 Master Runner:
1. Dev-100 hyperparameter verification (lock alpha*, beta*)
2. Test-400 7-system comparison across dual backbones (deepseek-v4.1-flash + qwen3.7-flash; B4/B5 are API-compatible reimplementations)
3. Test-400 5-variant ablation study
4. Test-400 alpha / beta / Top-K sensitivity & token-latency efficiency sweeps
5. Paired 5,000-bootstrap 95% CIs + exact McNemar test + Cohen's g effect sizes
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import math
import pathlib
import random
import sys
import time
from typing import Any, Callable

import numpy as np
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from eemv_graph.eval.qa_scorer import generate_qa_answer, retrieval_metrics, score_qa_item
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.baselines import BaselineSuite
from eemv_graph.retrieval.closure_and_guard import retrieve_eemv_hipporag
from eemv_graph.retrieval.tm_ppr import TMPPREngine

BENCH_DIR = pathlib.Path(__file__).resolve().parent.parent / "benchmark"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"


def paired_stats(acc_ours: list[int], acc_base: list[int], types: list[str], n_boot: int = 5000, seed: int = 20261124) -> dict[str, Any]:
    """Compute stratified paired bootstrap 95% CI, exact McNemar p-value, and Cohen's g on discordant pairs."""
    n = len(acc_ours)
    a = np.asarray(acc_ours, dtype=np.float64)
    b = np.asarray(acc_base, dtype=np.float64)
    diff_obs = float((a - b).mean())

    # Stratified by question_type
    by_type_idx: dict[str, list[int]] = collections.defaultdict(list)
    for idx, t in enumerate(types):
        by_type_idx[t].append(idx)

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    diffs = a - b
    strata = [np.asarray(idxs, dtype=np.int64) for idxs in by_type_idx.values()]
    for bi in range(n_boot):
        s_sum = 0.0
        for st in strata:
            draw = st[rng.integers(0, len(st), size=len(st))]
            s_sum += float(diffs[draw].sum())
        boot_diffs[bi] = s_sum / n

    ci_lo, ci_hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))

    # Discordant counts: n10 = ours right & base wrong; n01 = ours wrong & base right
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    disc = n10 + n01
    if disc > 0:
        mcnemar_p = float(binomtest(n10, n=disc, p=0.5, alternative="two-sided").pvalue)
        cohens_g = round((n10 / disc) - 0.5, 4)
    else:
        mcnemar_p = 1.0
        cohens_g = 0.0

    return {
        "delta_acc": round(diff_obs, 4),
        "ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "n10_ours_only": n10,
        "n01_base_only": n01,
        "mcnemar_p": round(mcnemar_p, 6),
        "cohens_g": cohens_g,
    }


def evaluate_method_on_dataset(
    method_name: str,
    retrieve_fn: Callable[[str], dict[str, Any]],
    dataset: list[dict[str, Any]],
    llm: CachedLLMClient,
    gen_model: str,
    workers: int = 16,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.time()
    ret_map: dict[str, dict[str, Any]] = {}

    # For LightRAG (which uses cached LLM keyword extraction), parallelize retrieval too
    if "LightRAG" in method_name:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(retrieve_fn, it["question"]): it["qid"] for it in dataset}
            for fut in cf.as_completed(futs):
                ret_map[futs[fut]] = fut.result()
    else:
        for it in dataset:
            ret_map[it["qid"]] = retrieve_fn(it["question"])

    gen_map: dict[str, dict[str, Any]] = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                generate_qa_answer,
                llm,
                gen_model,
                it["question"],
                ret_map[it["qid"]]["context"],
                f"exp_{gen_model}_{method_name}",
            ): it["qid"]
            for it in dataset
        }
        for fut in cf.as_completed(futs):
            gen_map[futs[fut]] = fut.result()

    by_type_acc: dict[str, list[int]] = collections.defaultdict(list)
    by_type_f1: dict[str, list[float]] = collections.defaultdict(list)
    acc_vec: list[int] = []
    f1_vec: list[float] = []
    r5_vec: list[float] = []
    r10_vec: list[float] = []
    ndcg_vec: list[float] = []
    ms_vec: list[float] = []
    ctx_chars_vec: list[int] = []
    item_records: list[dict[str, Any]] = []

    for it in dataset:
        qid = it["qid"]
        ro = ret_map[qid]
        go = gen_map[qid]
        sc = score_qa_item(it, go, ro["ranked_passage_ids"])
        c_int = 1 if sc["correct"] else 0
        acc_vec.append(c_int)
        f1_vec.append(sc["token_f1"])
        by_type_acc[it["question_type"]].append(c_int)
        by_type_f1[it["question_type"]].append(sc["token_f1"])
        if it.get("gold_passage_ids"):
            r5_vec.append(sc["recall_at_5"])
            r10_vec.append(sc["recall_at_10"])
            ndcg_vec.append(sc["ndcg_at_10"])
        ms_vec.append(float(ro.get("cpu_ms", 0.0)))
        ctx_chars_vec.append(len(ro.get("context", "")))

        item_records.append(
            {
                "qid": qid,
                "question_type": it["question_type"],
                "correct": c_int,
                "token_f1": sc["token_f1"],
                "recall_at_5": sc["recall_at_5"],
                "ndcg_at_10": sc["ndcg_at_10"],
                "cpu_ms": ro.get("cpu_ms", 0.0),
                "context_chars": len(ro.get("context", "")),
                "pred_answer": go["answer"],
                "abstained": go["abstained"],
                "final_number": go.get("final_number"),
                "final_unit": go.get("final_unit", ""),
                "ranked_passage_ids": ro.get("ranked_passage_ids", []),
                "selected_passage_ids": ro.get("selected_passage_ids", []),
            }
        )

    avg_ctx_chars = sum(ctx_chars_vec) / max(1, len(ctx_chars_vec))
    summary = {
        "method": method_name,
        "model": gen_model,
        "n_questions": len(dataset),
        "overall_acc": round(sum(acc_vec) / len(acc_vec), 4),
        "overall_f1": round(sum(f1_vec) / len(f1_vec), 4),
        "recall_at_5": round(sum(r5_vec) / max(1, len(r5_vec)), 4),
        "recall_at_10": round(sum(r10_vec) / max(1, len(r10_vec)), 4),
        "ndcg_at_10": round(sum(ndcg_vec) / max(1, len(ndcg_vec)), 4),
        "avg_cpu_ms": round(sum(ms_vec) / len(ms_vec), 3),
        "avg_context_chars": round(avg_ctx_chars, 1),
        "est_prompt_tokens": round(avg_ctx_chars * 0.68 + 260, 1),
        "by_type_acc": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type_acc.items())},
        "by_type_f1": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type_f1.items())},
        "wall_sec": round(time.time() - t0, 1),
    }
    print(
        f"[{gen_model} | {method_name}] Acc={summary['overall_acc']:.4f} "
        f"R@5={summary['recall_at_5']:.4f} CPU={summary['avg_cpu_ms']:.2f}ms "
        f"by_type={summary['by_type_acc']} ({summary['wall_sec']}s)",
        flush=True,
    )
    return summary, item_records


def prewarm_query_embeddings(engine: TMPPREngine, items: list[dict[str, Any]], llm: CachedLLMClient) -> None:
    from eemv_graph.embed_and_synonyms import _get_cached_embeddings
    qs = [it["question"] for it in items]
    _get_cached_embeddings(qs, llm)
    for q in qs:
        engine.embedder.encode(q)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "dev", "main", "ablation", "sensitivity"], default="all")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dev_data = [json.loads(ln) for ln in (BENCH_DIR / "dev_100.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    test_data = [json.loads(ln) for ln in (BENCH_DIR / "test_400.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    engine = TMPPREngine()
    baselines = BaselineSuite(engine)
    llm = CachedLLMClient()

    print("Prewarming all 500 benchmark query embeddings...", flush=True)
    prewarm_query_embeddings(engine, dev_data + test_data, llm)

    # 1. Dev-100 Hyperparameter Selection (Retrieval + QA verification)
    best_alpha, best_beta = 0.5, 1.5
    dev_grid_path = RESULTS_DIR / "dev_100_tuning.json"
    if args.phase in ("all", "dev") or not dev_grid_path.exists():
        print("=== Running Dev-100 Hyperparameter Grid ===", flush=True)
        dev_grid: list[dict[str, Any]] = []
        best_score = -1.0
        for a_val in (0.3, 0.5, 0.7):
            for b_val in (0.5, 1.5, 2.5):
                r5s, ndcgs, ms_list = [], [], []
                for it in dev_data:
                    ro = retrieve_eemv_hipporag(engine, it["question"], alpha=a_val, beta=b_val)
                    ms_list.append(ro["cpu_ms"])
                    if it.get("gold_passage_ids"):
                        rm = retrieval_metrics(ro["ranked_passage_ids"], it["gold_passage_ids"])
                        r5s.append(rm["recall_at_5"])
                        ndcgs.append(rm["ndcg_at_10"])
                mr5 = sum(r5s) / len(r5s)
                mndcg = sum(ndcgs) / len(ndcgs)
                comb = 0.6 * mr5 + 0.4 * mndcg
                dev_grid.append({
                    "alpha": a_val, "beta": b_val,
                    "dev_recall_at_5": round(mr5, 4), "dev_ndcg_at_10": round(mndcg, 4),
                    "combined_score": round(comb, 4), "avg_cpu_ms": round(sum(ms_list) / len(ms_list), 3),
                })
                if comb > best_score:
                    best_score = comb
                    best_alpha, best_beta = a_val, b_val
        dev_out = {"locked_alpha": best_alpha, "locked_beta": best_beta, "grid": dev_grid}
        dev_grid_path.write_text(json.dumps(dev_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Locked on Dev-100: alpha*={best_alpha}, beta*={best_beta}", flush=True)
    else:
        locked = json.loads(dev_grid_path.read_text(encoding="utf-8"))
        best_alpha, best_beta = locked["locked_alpha"], locked["locked_beta"]

    # 2. Test-400 Main 7-System Comparison across Dual Backbones
    if args.phase in ("all", "main"):
        print(f"=== Running Test-400 Main 7-System Comparison (alpha={best_alpha}, beta={best_beta}) ===", flush=True)
        methods_7: dict[str, Callable[[str], dict[str, Any]]] = {
            "B1_Zero_Shot": lambda q: baselines.retrieve_zero_shot(q),
            "B2_Naive_Dense_RAG": lambda q: baselines.retrieve_naive_dense(q, top_k=5),
            "B3_Hybrid_BM25_Dense": lambda q: baselines.retrieve_hybrid_bm25_dense(q, top_k=5),
            "B4_LightRAG": lambda q: baselines.retrieve_lightrag(q, top_k_passages=4),
            "B5_Vanilla_HippoRAG2": lambda q: baselines.retrieve_vanilla_hipporag2(q, top_k_passages=5),
            "B6_EEMV_Baseline": lambda q: baselines.retrieve_eemv_legacy(q, top_k_events=15),
            "Ours_EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(engine, q, alpha=best_alpha, beta=best_beta),
        }

        main_results: dict[str, Any] = {}
        types_vec = [it["question_type"] for it in test_data]

        for backbone in ("deepseek-v4.1-flash", "qwen3.7-flash"):
            bb_summaries: dict[str, Any] = {}
            bb_records: dict[str, list[dict[str, Any]]] = {}
            for mname, fn in methods_7.items():
                s, recs = evaluate_method_on_dataset(mname, fn, test_data, llm, backbone)
                bb_summaries[mname] = s
                bb_records[mname] = recs

            ours_acc = [r["correct"] for r in bb_records["Ours_EEMV_HippoRAG"]]
            comparisons: dict[str, Any] = {}
            for mname in methods_7:
                if mname == "Ours_EEMV_HippoRAG":
                    continue
                base_acc = [r["correct"] for r in bb_records[mname]]
                comparisons[f"Ours_vs_{mname}"] = paired_stats(ours_acc, base_acc, types_vec)

            main_results[backbone] = {
                "summaries": bb_summaries,
                "significance_vs_ours": comparisons,
            }
            (RESULTS_DIR / f"test_400_details_{backbone}.json").write_text(
                json.dumps(bb_records, ensure_ascii=False), encoding="utf-8"
            )

        (RESULTS_DIR / "test_400_main_table.json").write_text(
            json.dumps(main_results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # 3. Test-400 Ablation Study (deepseek-v4.1-flash)
    if args.phase in ("all", "ablation"):
        print("=== Running Test-400 Ablation Study ===", flush=True)
        ablations: dict[str, Callable[[str], dict[str, Any]]] = {
            "Full_EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(engine, q, alpha=best_alpha, beta=best_beta),
            "wo_Passage_Nodes": lambda q: retrieve_eemv_hipporag(engine, q, alpha=best_alpha, beta=best_beta, use_passage_nodes=False),
            "wo_Temporal_Weight": lambda q: retrieve_eemv_hipporag(engine, q, alpha=best_alpha, beta=0.0),
            "wo_Atomic_Closure": lambda q: retrieve_eemv_hipporag(engine, q, alpha=best_alpha, beta=best_beta, use_atomic_closure=False),
            "wo_Aggregation_Guard": lambda q: retrieve_eemv_hipporag(engine, q, alpha=best_alpha, beta=best_beta, use_aggregation_guard=False),
            "wo_Synonym_and_Weak": lambda q: retrieve_eemv_hipporag(engine, q, alpha=best_alpha, beta=best_beta, use_synonym_and_weak=False),
        }
        abl_summaries: dict[str, Any] = {}
        abl_records: dict[str, list[dict[str, Any]]] = {}
        types_vec = [it["question_type"] for it in test_data]
        for aname, fn in ablations.items():
            s, recs = evaluate_method_on_dataset(aname, fn, test_data, llm, "deepseek-v4.1-flash")
            abl_summaries[aname] = s
            abl_records[aname] = recs

        full_acc = [r["correct"] for r in abl_records["Full_EEMV_HippoRAG"]]
        abl_sig: dict[str, Any] = {}
        for aname in ablations:
            if aname == "Full_EEMV_HippoRAG":
                continue
            sub_acc = [r["correct"] for r in abl_records[aname]]
            abl_sig[f"Full_vs_{aname}"] = paired_stats(full_acc, sub_acc, types_vec)

        (RESULTS_DIR / "test_400_ablations.json").write_text(
            json.dumps({"summaries": abl_summaries, "significance_vs_full": abl_sig}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # 4. Sensitivity Sweeps (alpha, beta, Top-K)
    if args.phase in ("all", "sensitivity"):
        print("=== Running Parameter Sensitivity Sweeps ===", flush=True)
        sens_alpha = []
        for a_val in (0.1, 0.3, 0.5, 0.7):
            s, _ = evaluate_method_on_dataset(
                f"Sens_alpha_{a_val}",
                lambda q, av=a_val: retrieve_eemv_hipporag(engine, q, alpha=av, beta=best_beta),
                test_data, llm, "deepseek-v4.1-flash",
            )
            sens_alpha.append({"alpha": a_val, **s})

        sens_beta = []
        for b_val in (0.0, 0.5, 1.0, 1.5, 2.5):
            s, _ = evaluate_method_on_dataset(
                f"Sens_beta_{b_val}",
                lambda q, bv=b_val: retrieve_eemv_hipporag(engine, q, alpha=best_alpha, beta=bv),
                test_data, llm, "deepseek-v4.1-flash",
            )
            sens_beta.append({"beta": b_val, **s})

        sens_topk = []
        for kp in (2, 3, 4, 6, 8):
            ctx_cap = min(7500, 1300 + kp * 900)
            s, _ = evaluate_method_on_dataset(
                f"Sens_topK_{kp}",
                lambda q, k=kp, cap=ctx_cap: retrieve_eemv_hipporag(
                    engine, q, alpha=best_alpha, beta=best_beta, top_k_passages=k, max_context_chars=cap
                ),
                test_data, llm, "deepseek-v4.1-flash",
            )
            sens_topk.append({"top_k_passages": kp, "max_context_chars": ctx_cap, **s})

        (RESULTS_DIR / "test_400_sensitivity.json").write_text(
            json.dumps({"alpha_sweep": sens_alpha, "beta_sweep": sens_beta, "topk_sweep": sens_topk}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print("ALL EXPERIMENTS COMPLETED! LLM stats:", llm.stats, flush=True)


if __name__ == "__main__":
    main()
