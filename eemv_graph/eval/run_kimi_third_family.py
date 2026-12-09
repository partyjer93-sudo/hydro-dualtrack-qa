# -*- coding: utf-8 -*-
"""Experiment B: Third Independent Reader Family (`kimi-k3.1-pro`) Evaluation.

Reuses 100% deterministic frozen truncated retrieval contexts for B3, B8, and Ours
(0 retrieval variance, 0 embedding API calls; verified against frozen context_chars)
and scores outputs under canonical Strict v3+ULP.

Usage:
  Smoke test (first 5 Main-400 items on Ours contexts only = 5 API calls):
    python eemv_graph/eval/run_kimi_third_family.py --smoke
  Complex+Beijing scope (260 items x 3 configs = 780 calls):
    python eemv_graph/eval/run_kimi_third_family.py --scope complex_beijing
  Full scope (500 items x 3 configs = 1,500 calls):
    python eemv_graph/eval/run_kimi_third_family.py --scope full
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import pathlib
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eemv_graph.eval.route1_llm_client import Route1CachedLLMClient, generate_qa_answer_tracked
from eemv_graph.eval.run_full_experiments import paired_stats
from eemv_graph.eval.run_supp_v4_experiments import FlatEEMVRetriever
from eemv_graph.eval.strict_v3_ulp_scorer import score_item_v3_ulp
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.baselines import BaselineSuite
from eemv_graph.retrieval.closure_and_guard import retrieve_eemv_hipporag
from eemv_graph.retrieval.tm_ppr import TMPPREngine

EEMV_DIR = ROOT / "eemv_graph"
AUDIT_DIR = EEMV_DIR / "eval" / "results" / "v4_3_audit"
BJ_DIR = EEMV_DIR / "external_beijing"
MODEL = "kimi-k3.1-pro"


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted


def _offline_legacy_llm() -> CachedLLMClient:
    llm = CachedLLMClient()

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Unexpected embedding/LLM API call during frozen context reconstruction!")

    llm.embed_texts = _forbid  # type: ignore[assignment]
    return llm


def build_frozen_contexts(
    bench: str,
    items: list[dict[str, Any]],
    configs: list[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Deterministically reconstruct frozen contexts and assert exact context_chars parity."""
    llm_ro = _offline_legacy_llm()
    if bench == "main":
        eng = TMPPREngine()
        eng.embedder._llm = llm_ro
        base = BaselineSuite(eng)
        base._llm = llm_ro
        flat = FlatEEMVRetriever(eng, base)
        d_core = json.loads((EEMV_DIR / "eval" / "results" / "test_400_v3_details_deepseek-v4.1-flash.json").read_text(encoding="utf-8"))
        d_b8 = json.loads((EEMV_DIR / "eval" / "results" / "supp_v4" / "details_deepseek-v4.1-flash_B8_Flat_BM25_Dense_EEMV.json").read_text(encoding="utf-8"))
        ref = {
            "B3_Hybrid_BM25_Dense": {r["qid"]: r["context_chars"] for r in d_core["B3_Hybrid_BM25_Dense"]},
            "B8_Flat_BM25_Dense_EEMV": {r["qid"]: r["context_chars"] for r in d_b8},
            "Ours_EEMV_HippoRAG": {r["qid"]: r["context_chars"] for r in d_core["Ours_EEMV_HippoRAG"]},
        }
    else:
        eng = TMPPREngine(snap_dir=BJ_DIR / "snapshot")
        eng.embedder._llm = llm_ro
        base = BaselineSuite(eng, openie_dir=BJ_DIR / "openie_baseline")
        base._llm = llm_ro
        flat = FlatEEMVRetriever(eng, base)
        ref = {
            "B3_Hybrid_BM25_Dense": {r["qid"]: r["context_chars"] for r in json.loads((BJ_DIR / "results" / "details_deepseek-v4.1-flash_B3_Hybrid_BM25_Dense.json").read_text(encoding="utf-8"))},
            "B8_Flat_BM25_Dense_EEMV": {r["qid"]: r["context_chars"] for r in json.loads((BJ_DIR / "results" / "details_deepseek-v4.1-flash_B8_Flat_BM25_Dense_EEMV.json").read_text(encoding="utf-8"))},
            "Ours_EEMV_HippoRAG": {r["qid"]: r["context_chars"] for r in json.loads((BJ_DIR / "results" / "details_deepseek-v4.1-flash_Ours_EEMV_HippoRAG.json").read_text(encoding="utf-8"))},
        }

    out: dict[str, dict[str, dict[str, Any]]] = {cfg: {} for cfg in configs}
    for it in items:
        q, qid = it["question"], it["qid"]
        for cfg in configs:
            if cfg == "B3_Hybrid_BM25_Dense":
                res = base.retrieve_hybrid_bm25_dense(q, top_k=5)
            elif cfg == "B8_Flat_BM25_Dense_EEMV":
                res = flat.retrieve(q)
            elif cfg == "Ours_EEMV_HippoRAG":
                res = retrieve_eemv_hipporag(eng, q, alpha=0.5, beta=0.5)
            else:
                raise ValueError(f"Unsupported config {cfg}")
            exp_chars = ref[cfg][qid]
            if len(res["context"]) != exp_chars:
                raise AssertionError(f"Frozen context mismatch {bench} {cfg} {qid}: got {len(res['context'])} vs {exp_chars}")
            out[cfg][qid] = res
    return out


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    by_type: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_type[r["question_type"]].append(r)
    t1t2 = by_type["T1_single_hop"] + by_type["T2_static"]
    t3t4 = by_type["T3_multihop"] + by_type["T4_aggregation"]
    return {
        "n": n,
        "overall": round(sum(r["strict_correct"] for r in records) / n, 4),
        "basic_T1T2": round(sum(r["strict_correct"] for r in t1t2) / len(t1t2), 4) if t1t2 else None,
        "complex_T3T4": round(sum(r["strict_correct"] for r in t3t4) / len(t3t4), 4) if t3t4 else None,
        "T1_single_hop": round(sum(r["strict_correct"] for r in by_type["T1_single_hop"]) / len(by_type["T1_single_hop"]), 4) if by_type["T1_single_hop"] else None,
        "T2_static": round(sum(r["strict_correct"] for r in by_type["T2_static"]) / len(by_type["T2_static"]), 4) if by_type["T2_static"] else None,
        "T3_multihop": round(sum(r["strict_correct"] for r in by_type["T3_multihop"]) / len(by_type["T3_multihop"]), 4) if by_type["T3_multihop"] else None,
        "T4_aggregation": round(sum(r["strict_correct"] for r in by_type["T4_aggregation"]) / len(by_type["T4_aggregation"]), 4) if by_type["T4_aggregation"] else None,
        "T5_unanswerable": round(sum(r["strict_correct"] for r in by_type["T5_unanswerable"]) / len(by_type["T5_unanswerable"]), 4) if by_type["T5_unanswerable"] else None,
        "json_parsed_rate": round(sum(1 for r in records if r["json_parsed_ok"]) / n, 4),
        "mean_input_tokens": round(sum(r["input_tokens"] for r in records) / n, 1),
        "mean_output_tokens": round(sum(r["output_tokens"] for r in records) / n, 1),
        "total_input_tokens": sum(r["input_tokens"] for r in records),
        "total_output_tokens": sum(r["output_tokens"] for r in records),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in records) / n, 1),
        "response_models_observed": sorted({str(r.get("response_model")) for r in records}),
        "system_fingerprints_observed": sorted({str(r.get("system_fingerprint")) for r in records}),
    }


def eval_config(
    client: Route1CachedLLMClient,
    bench: str,
    cfg: str,
    items: list[dict[str, Any]],
    ctx_map: dict[str, dict[str, Any]],
    workers: int = 8,
) -> list[dict[str, Any]]:
    def _one(it: dict[str, Any]) -> dict[str, Any]:
        qid = it["qid"]
        ctx = ctx_map[qid]["context"]
        pred = generate_qa_answer_tracked(
            client=client,
            model=MODEL,
            question=it["question"],
            context=ctx,
            stage=f"kimi_{bench}_{cfg}",
        )
        sc = score_item_v3_ulp(it, pred)
        return {
            "qid": qid,
            "question_type": it["question_type"],
            "context_chars": len(ctx),
            "selected_passage_ids": ctx_map[qid].get("selected_passage_ids", []),
            "pred_answer": pred["answer"],
            "final_number": pred["final_number"],
            "final_unit": pred["final_unit"],
            "abstained": pred["abstained"],
            **sc,
            "json_parsed_ok": pred["json_parsed_ok"],
            "request_model": pred["request_model"],
            "response_model": pred["response_model"],
            "system_fingerprint": pred["system_fingerprint"],
            "input_tokens": pred["input_tokens"],
            "output_tokens": pred["output_tokens"],
            "total_tokens": pred["total_tokens"],
            "latency_ms": pred["latency_ms"],
            "cached": pred["cached"],
            "created_iso": pred["created_iso"],
        }

    by_qid: dict[str, dict[str, Any]] = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as ex:
        futs = {ex.submit(_one, it): it["qid"] for it in items}
        for fut in cf.as_completed(futs):
            rec = fut.result()
            by_qid[rec["qid"]] = rec
    return [by_qid[it["qid"]] for it in items]


def compute_paired_contrasts(bench_recs: dict[str, list[dict[str, Any]]], items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "Ours_EEMV_HippoRAG" not in bench_recs:
        return out
    qtypes_all = [it["question_type"] for it in items]
    slices = [
        ("overall", set(qtypes_all)),
        ("T1+T2", {"T1_single_hop", "T2_static"}),
        ("T3+T4", {"T3_multihop", "T4_aggregation"}),
        ("T4", {"T4_aggregation"}),
    ]
    for other in ("B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV"):
        if other not in bench_recs:
            continue
        o_map = {r["qid"]: r for r in bench_recs["Ours_EEMV_HippoRAG"]}
        b_map = {r["qid"]: r for r in bench_recs[other]}
        for sl_name, qset in slices:
            sub_items = [it for it in items if it["question_type"] in qset]
            if not sub_items:
                continue
            a = [o_map[it["qid"]]["strict_correct"] for it in sub_items]
            b = [b_map[it["qid"]]["strict_correct"] for it in sub_items]
            qt = [it["question_type"] for it in sub_items]
            out[f"Ours_vs_{other}_{sl_name}"] = paired_stats(a, b, qt, n_boot=5000, seed=20261124)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment B: Kimi-k3.1-pro Third-Family Evaluation")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Run 5-item smoke test on Main-400 Ours contexts ONLY")
    mode.add_argument("--scope", choices=["full", "complex_beijing"], help="Full 500x3 or Complex+Beijing 260x3")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    main_all = [json.loads(ln) for ln in (EEMV_DIR / "benchmark" / "test_400_v3.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    bj_all = [json.loads(ln) for ln in (BJ_DIR / "benchmark" / "hydro_ext_beijing_100.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    t0 = time.time()
    if args.smoke:
        smoke_items = main_all[:5]
        ctx_main = build_frozen_contexts("main", smoke_items, ["Ours_EEMV_HippoRAG"])
        client = Route1CachedLLMClient(max_new_calls=5)
        recs = eval_config(client, "main", "Ours_EEMV_HippoRAG", smoke_items, ctx_main["Ours_EEMV_HippoRAG"], workers=min(5, args.workers))
        summ = summarize_records(recs)
        payload = {
            "mode": "smoke_5",
            "model": MODEL,
            "summary": summ,
            "client_stats": client.stats,
            "elapsed_sec": round(time.time() - t0, 2),
            "records": recs,
        }
        out_path = AUDIT_DIR / "kimi_smoke_5.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[Kimi Smoke-5] summary={summ} | client_stats={client.stats}")
        return

    configs = ["B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG"]
    if args.scope == "complex_beijing":
        main_items = [it for it in main_all if it["question_type"] in ("T3_multihop", "T4_aggregation")]
    else:
        main_items = main_all
    bj_items = bj_all

    ctx_main = build_frozen_contexts("main", main_items, configs)
    ctx_bj = build_frozen_contexts("beijing", bj_items, configs)

    max_calls = (len(main_items) + len(bj_items)) * len(configs)
    client = Route1CachedLLMClient(max_new_calls=max_calls)

    out_data: dict[str, Any] = {
        "mode": args.scope,
        "model": MODEL,
        "main": {"summaries": {}, "details": {}, "paired_contrasts": {}},
        "beijing": {"summaries": {}, "details": {}, "paired_contrasts": {}},
    }

    for bench_key, items_list, ctx_bundle in [("main", main_items, ctx_main), ("beijing", bj_items, ctx_bj)]:
        for cfg in configs:
            recs = eval_config(client, bench_key, cfg, items_list, ctx_bundle[cfg], workers=args.workers)
            out_data[bench_key]["details"][cfg] = recs
            out_data[bench_key]["summaries"][cfg] = summarize_records(recs)
            s = out_data[bench_key]["summaries"][cfg]
            print(f"[Kimi {bench_key} {cfg}] n={s['n']} overall={s['overall']:.4f} T3+T4={s['complex_T3T4']} json_ok={s['json_parsed_rate']:.4f}")
        out_data[bench_key]["paired_contrasts"] = compute_paired_contrasts(out_data[bench_key]["details"], items_list)

    out_data["client_stats"] = client.stats
    out_data["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = AUDIT_DIR / f"kimi_third_family_{args.scope}.json"
    out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out_path} | client_stats={client.stats}")


if __name__ == "__main__":
    main()

