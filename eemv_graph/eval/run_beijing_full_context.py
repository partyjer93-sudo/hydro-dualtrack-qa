# -*- coding: utf-8 -*-
"""Experiment A: Full-Context Baseline over all 24 Beijing bulletin chunks (~20k chars).

Evaluates HydroExt-Beijing-100 on:
  - deepseek-v4.1-flash
  - qwen3.7-flash
  - kimi-k3.1-pro
at T=0.0 with isolated cache (llm_cache_v4_4_route1.sqlite) and Strict v3+ULP scoring.

Usage:
  Smoke test (1 item x deepseek + qwen = 2 API calls):
    python eemv_graph/eval/run_beijing_full_context.py --smoke
  Full run (all 100 items x 3 models = 300 API calls):
    python eemv_graph/eval/run_beijing_full_context.py --full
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
from eemv_graph.eval.strict_v3_ulp_scorer import score_item_v3_ulp

BJ_DIR = ROOT / "eemv_graph" / "external_beijing"
BJ_PASSAGES_PATH = BJ_DIR / "corpus" / "passages.jsonl"
BJ_BENCH_PATH = BJ_DIR / "benchmark" / "hydro_ext_beijing_100.jsonl"
BJ_RESULTS_DIR = BJ_DIR / "results"


def build_beijing_full_context() -> tuple[str, dict[str, Any]]:
    """Concatenate all 24 Beijing chunks in natural report/section/table order."""
    chunks = [json.loads(ln) for ln in BJ_PASSAGES_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    blocks = [f"[{p['passage_id']} | {p['doc_id']} | {p['title']}]\n{p['text']}" for p in chunks]
    ctx = "\n\n".join(blocks)
    raw_chars = sum(len(p["text"]) for p in chunks)
    meta = {
        "n_chunks": len(chunks),
        "raw_text_chars_sum": raw_chars,
        "formatted_context_chars": len(ctx),
        "passage_ids": [p["passage_id"] for p in chunks],
    }
    return ctx, meta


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


def evaluate_model(
    client: Route1CachedLLMClient,
    model: str,
    items: list[dict[str, Any]],
    full_ctx: str,
    workers: int = 8,
) -> list[dict[str, Any]]:
    def _one(it: dict[str, Any]) -> dict[str, Any]:
        pred = generate_qa_answer_tracked(
            client=client,
            model=model,
            question=it["question"],
            context=full_ctx,
            stage="beijing_full_context",
        )
        sc = score_item_v3_ulp(it, pred)
        return {
            "qid": it["qid"],
            "question_type": it["question_type"],
            "context_chars": len(full_ctx),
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

    records_by_qid: dict[str, dict[str, Any]] = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as ex:
        futs = {ex.submit(_one, it): it["qid"] for it in items}
        for fut in cf.as_completed(futs):
            rec = fut.result()
            records_by_qid[rec["qid"]] = rec
    return [records_by_qid[it["qid"]] for it in items]


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment A: Beijing 24-Chunk Full-Context Baseline")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Run 1-item smoke test on deepseek + qwen (2 calls max)")
    mode.add_argument("--full", action="store_true", help="Run full Beijing-100 across deepseek, qwen, kimi (300 calls)")
    parser.add_argument("--models", type=str, default="", help="Optional comma-separated model override")
    parser.add_argument("--limit", type=int, default=0, help="Optional item cap")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    items = [json.loads(ln) for ln in BJ_BENCH_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    full_ctx, ctx_meta = build_beijing_full_context()

    if args.smoke:
        models = [m.strip() for m in args.models.split(",") if m.strip()] or ["deepseek-v4.1-flash", "qwen3.7-flash"]
        limit = args.limit or 1
        max_new = limit * len(models)
        items = items[:limit]
        out_path = BJ_RESULTS_DIR / "beijing_full_context_smoke.json"
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()] or [
            "deepseek-v4.1-flash",
            "qwen3.7-flash",
            "kimi-k3.1-pro",
        ]
        if args.limit > 0:
            items = items[: args.limit]
        max_new = len(items) * len(models)
        out_path = BJ_RESULTS_DIR / "beijing_full_context_results.json"

    client = Route1CachedLLMClient(max_new_calls=max_new)
    results_by_model: dict[str, Any] = {}
    t0 = time.time()
    for m in models:
        recs = evaluate_model(client, m, items, full_ctx, workers=args.workers)
        results_by_model[m] = {
            "summary": summarize_records(recs),
            "records": recs,
        }
        s = results_by_model[m]["summary"]
        print(
            f"[FullCtx {m}] n={s['n']} overall={s['overall']:.4f} json_ok={s['json_parsed_rate']:.4f} "
            f"in_tok={s['mean_input_tokens']} out_tok={s['mean_output_tokens']} lat={s['mean_latency_ms']}ms "
            f"resp_model={s['response_models_observed']} fp={s['system_fingerprints_observed']}"
        )

    payload = {
        "mode": "smoke" if args.smoke else "full",
        "context_metadata": ctx_meta,
        "client_stats": client.stats,
        "elapsed_sec": round(time.time() - t0, 2),
        "models": results_by_model,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out_path} | client_stats={client.stats}")


if __name__ == "__main__":
    main()

