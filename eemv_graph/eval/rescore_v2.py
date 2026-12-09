# -*- coding: utf-8 -*-
"""Offline rescoring of cached Test-400 outputs under strict and relaxed v2 metrics."""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
from typing import Any

import numpy as np

from eemv_graph.eval.qa_metrics_v2 import score_item_v2
from eemv_graph.eval.qa_scorer import retrieval_metrics
from eemv_graph.eval.run_full_experiments import paired_stats

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
BENCH_DIR = ROOT / "eemv_graph" / "benchmark"
RESULTS_DIR = ROOT / "eemv_graph" / "eval" / "results"
BACKBONES = ("deepseek-v4.1-flash", "qwen3.7-flash")


def _mean_ci(values: list[float], n_boot: int = 5000, seed: int = 20261124) -> list[float]:
    if not values:
        return [0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return [round(float(x), 4) for x in np.percentile(draws, [2.5, 97.5])]


def _avg(items: list[dict[str, Any]], key: str) -> float | None:
    vals = [float(it[key]) for it in items if it.get(key) is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def rescore_records(
    items: list[dict[str, Any]],
    records: list[dict[str, Any]],
    pending_qids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_qid = {it["qid"]: it for it in items}
    pending_qids = pending_qids or set()
    scored: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for rec in records:
        qid = rec["qid"]
        if qid in pending_qids:
            pending.append({"qid": qid, "reason": "benchmark_semantics_changed_requires_targeted_rerun"})
            continue
        item = by_qid[qid]
        pred = {
            "answer": rec.get("pred_answer", ""),
            "abstained": bool(rec.get("abstained")),
            "final_number": rec.get("final_number"),
            "final_unit": rec.get("final_unit", ""),
        }
        out = {**rec, **score_item_v2(item, pred)}
        out.update(retrieval_metrics(rec.get("ranked_passage_ids", []), item.get("gold_passage_ids") or []))
        out["gold_passage_ids"] = item.get("gold_passage_ids") or []
        scored.append(out)
    return scored, pending


def summarize_scored(scored: list[dict[str, Any]], legacy: dict[str, Any] | None = None) -> dict[str, Any]:
    strict = [int(r["strict_correct"]) for r in scored]
    relaxed = [int(r["relaxed_correct"]) for r in scored]
    by_type: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for rec in scored:
        by_type[rec["question_type"]].append(rec)
    type_out: dict[str, Any] = {}
    for qtype in sorted(by_type):
        rows = by_type[qtype]
        type_out[qtype] = {
            "n": len(rows),
            "strict_acc": round(sum(int(r["strict_correct"]) for r in rows) / len(rows), 4),
            "strict_ci95": _mean_ci([int(r["strict_correct"]) for r in rows]),
            "relaxed_acc": round(sum(int(r["relaxed_correct"]) for r in rows) / len(rows), 4),
            "token_f1": round(sum(float(r["token_f1"]) for r in rows) / len(rows), 4),
        }
    answerable = [r for r in scored if r.get("question_type") in {"T1_single_hop", "T2_static", "T3_multihop", "T4_aggregation"}]
    summary = {
        "n_questions": len(scored),
        "n_retrieval_questions": len(answerable),
        "retrieval_denominator": "T1-T4 answerable Test items only; T5 excluded",
        "overall_strict_acc": round(sum(strict) / len(strict), 4) if strict else 0.0,
        "overall_strict_ci95": _mean_ci(strict),
        "overall_relaxed_acc": round(sum(relaxed) / len(relaxed), 4) if relaxed else 0.0,
        "overall_token_f1": round(sum(float(r["token_f1"]) for r in scored) / len(scored), 4) if scored else 0.0,
        "ea_precision": _avg(scored, "ea_precision"),
        "ea_recall": _avg(scored, "ea_recall"),
        "ea_f1": _avg(scored, "ea_f1"),
        "citation_coverage": round(sum(1 for r in scored if int(r.get("citation_count", 0)) > 0) / len(scored), 4) if scored else 0.0,
        "recall_at_5": round(sum(float(r.get("recall_at_5", 0.0)) for r in answerable) / len(answerable), 4) if answerable else 0.0,
        "recall_at_10": round(sum(float(r.get("recall_at_10", 0.0)) for r in answerable) / len(answerable), 4) if answerable else 0.0,
        "ndcg_at_10": round(sum(float(r.get("ndcg_at_10", 0.0)) for r in answerable) / len(answerable), 4) if answerable else 0.0,
        "avg_cpu_ms": round(sum(float(r.get("cpu_ms", 0.0)) for r in scored) / len(scored), 3) if scored else 0.0,
        "avg_context_chars": round(sum(int(r.get("context_chars", 0)) for r in scored) / len(scored), 1) if scored else 0.0,
        "by_type": type_out,
        "strict_reason_counts": dict(collections.Counter(r["strict_reason"] for r in scored)),
    }
    summary["est_prompt_tokens"] = round(summary["avg_context_chars"] * 0.68 + 260, 1)
    if legacy:
        summary["model"] = legacy.get("model", "")
    return summary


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
            raise ValueError(f"Unpaired qids in Ours vs {method}: {len(ours_by_qid)} vs {len(rows_by_qid)}")
        aligned = [rows_by_qid[r["qid"]] for r in ours]
        out[f"Ours_vs_{method}"] = paired_stats(
            [int(r[metric]) for r in ours], [int(r[metric]) for r in aligned], types,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="test_400_v2.jsonl")
    ap.add_argument("--legacy-main", default="test_400_main_table.json")
    ap.add_argument("--details-prefix", default="test_400_cached_v1_details")
    ap.add_argument("--output-prefix", default="test_400_v2")
    args = ap.parse_args()

    items = [json.loads(line) for line in (BENCH_DIR / args.benchmark).read_text(encoding="utf-8").splitlines() if line.strip()]
    legacy = json.loads((RESULTS_DIR / args.legacy_main).read_text(encoding="utf-8"))
    qc_path = BENCH_DIR / "benchmark_qc_diff.json"
    pending_qids = set(json.loads(qc_path.read_text(encoding="utf-8")).get("requires_rerun_qids", [])) if qc_path.exists() else set()

    result: dict[str, Any] = {
        "benchmark": args.benchmark,
        "metric_definitions": {
            "strict": "numeric <=0.5% plus normalized unit; T4 extrema label; abstention without fabricated quantities",
            "relaxed": "legacy qa_scorer behavior retained for sensitivity comparison",
            "ea_f1": "exact bracketed passage-id citation F1 against gold evidence; macro over answerable items",
            "retrieval": "Recall@5/@10 and NDCG@10 averaged over T1-T4 only (Test-320); T5 is excluded regardless of negative-evidence passage IDs",
        },
        "available_types": sorted({it["question_type"] for it in items}),
        "missing_requested_types": ["T5_mixed", "T6_unanswerable"],
        "backbones": {},
    }
    for backbone in BACKBONES:
        raw = json.loads((RESULTS_DIR / f"{args.details_prefix}_{backbone}.json").read_text(encoding="utf-8"))
        targeted_path = RESULTS_DIR / f"targeted_main_fixes_{backbone}.json"
        b4_path = RESULTS_DIR / f"test_400_v2_b4_details_{backbone}.json"
        if targeted_path.exists():
            targeted = json.loads(targeted_path.read_text(encoding="utf-8"))
            for method, rows in targeted.items():
                replacements = {r["qid"]: r for r in rows}
                raw[method] = [replacements.get(r["qid"], r) for r in raw[method]]
        if b4_path.exists():
            raw["B4_LightRAG"] = json.loads(b4_path.read_text(encoding="utf-8"))
        b7_path = RESULTS_DIR / f"test_400_v2_b7_details_{backbone}.json"
        if b7_path.exists():
            raw["B7_EEMV_Vanilla_PPR"] = json.loads(b7_path.read_text(encoding="utf-8"))
        complete_v2_details = targeted_path.exists() and b4_path.exists()
        scored_by_method: dict[str, list[dict[str, Any]]] = {}
        summaries: dict[str, Any] = {}
        pending_by_method: dict[str, list[dict[str, Any]]] = {}
        for method, records in raw.items():
            scored, pending = rescore_records(items, records, set() if complete_v2_details else pending_qids)
            scored_by_method[method] = scored
            pending_by_method[method] = pending
            summaries[method] = summarize_scored(scored, legacy[backbone]["summaries"].get(method))
            summaries[method]["method"] = method
            summaries[method]["pending_qids"] = [p["qid"] for p in pending]
        types = sorted({it["question_type"] for it in items})
        bb_out = {
            "summaries": summaries,
            "significance": {
                "overall_strict": _comparisons(scored_by_method, "strict_correct"),
                "overall_relaxed": _comparisons(scored_by_method, "relaxed_correct"),
                "by_type_strict": {qtype: _comparisons(scored_by_method, "strict_correct", qtype) for qtype in types},
            },
            "pending": pending_by_method,
        }
        result["backbones"][backbone] = bb_out
        v2_details_path = RESULTS_DIR / f"{args.output_prefix}_details_{backbone}.json"
        v2_details_path.write_text(json.dumps(scored_by_method, ensure_ascii=False), encoding="utf-8")
        print(backbone, {m: s["overall_strict_acc"] for m, s in summaries.items()}, "EA-F1", summaries["Ours_EEMV_HippoRAG"]["ea_f1"])
    (RESULTS_DIR / f"{args.output_prefix}_main_table.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
