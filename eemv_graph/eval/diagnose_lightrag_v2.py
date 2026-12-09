# -*- coding: utf-8 -*-
"""Offline, stratified diagnosis of LightRAG-style failures against Naive Dense."""
from __future__ import annotations

import collections
import json
import pathlib
from typing import Any

from eemv_graph.eval.rescore_v2 import rescore_records, summarize_scored
from eemv_graph.eval.run_full_experiments import BENCH_DIR, RESULTS_DIR


def _overlap(a: list[str], b: list[str]) -> list[str]:
    aset = set(a)
    return [pid for pid in b if pid in aset]


def _diagnosis(row: dict[str, Any]) -> tuple[str, str]:
    reason = str(row.get("strict_reason") or "")
    if not row.get("recall_at_5"):
        return "retrieval_miss_top5", "Gold evidence is absent from the top-5 ranked passages."
    if reason.startswith("missing_extrema_label"):
        return "extrema_label_omission", "Gold evidence was retrieved, but the winning entity/period/category was omitted."
    if reason in {"fabricated_quantity", "fabricated_final_number", "failed_to_abstain"}:
        return "abstention_failure", "The model answered an unanswerable item or introduced an unsupported quantity."
    if reason == "wrong_number_or_unit":
        return "reader_caliber_or_reasoning", "Gold evidence is in the top-5, but the selected value/unit or comparison is wrong."
    if reason == "descriptive_mismatch":
        return "reader_descriptive_mismatch", "Gold evidence is in the top-5, but required descriptive content is missing."
    return "other_reader_failure", "Gold evidence is in the top-5, but the strict answer check failed."


def main() -> None:
    items = [json.loads(line) for line in (BENCH_DIR / "test_400_v2.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    item_map = {it["qid"]: it for it in items}
    details = json.loads((RESULTS_DIR / "test_400_v2_details_deepseek-v4.1-flash.json").read_text(encoding="utf-8"))
    main_data = json.loads((RESULTS_DIR / "test_400_v2_main_table.json").read_text(encoding="utf-8"))
    if any(rows for rows in main_data["backbones"]["deepseek-v4.1-flash"]["pending"].values()):
        raise ValueError("Diagnosis requires complete v2 main results")
    b4 = {r["qid"]: r for r in details["B4_LightRAG"]}
    b2 = {r["qid"]: r for r in details["B2_Naive_Dense_RAG"]}
    candidates: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for qid, row in b4.items():
        if row["strict_correct"] or not b2[qid]["strict_correct"]:
            continue
        item = item_map[qid]
        category, explanation = _diagnosis(row)
        selected_gold = _overlap(row.get("selected_passage_ids", []), row.get("gold_passage_ids", []))
        candidates[item["question_type"]].append({
            "qid": qid,
            "question_type": item["question_type"],
            "question": item["question"],
            "gold_answer": item["gold_answer"],
            "gold_passage_ids": item.get("gold_passage_ids", []),
            "b4_pred_answer": row.get("pred_answer"),
            "b4_strict_reason": row.get("strict_reason"),
            "b2_pred_answer": b2[qid].get("pred_answer"),
            "b4_recall_at_5": row.get("recall_at_5"),
            "b4_recall_at_10": row.get("recall_at_10"),
            "b2_recall_at_5": b2[qid].get("recall_at_5"),
            "b4_ranked_passage_ids": row.get("ranked_passage_ids", []),
            "b4_selected_passage_ids": row.get("selected_passage_ids", []),
            "gold_in_selected_passages": selected_gold,
            "failure_category": category,
            "explanation": explanation,
        })
    selected = []
    quota = 4
    for qtype in sorted(candidates):
        selected.extend(sorted(candidates[qtype], key=lambda r: r["qid"])[:quota])
    if len(selected) < 15:
        raise ValueError(f"Insufficient stratified error cases: {len(selected)}")
    selected = selected[:20]
    before_after = {}
    metric_keys = ("overall_strict_acc", "overall_relaxed_acc", "recall_at_5", "recall_at_10", "ndcg_at_10")
    for backbone in ("deepseek-v4.1-flash", "qwen3.7-flash"):
        old_raw = json.loads((RESULTS_DIR / f"test_400_cached_v1_details_{backbone}.json").read_text(encoding="utf-8"))["B4_LightRAG"]
        old_scored, _ = rescore_records(items, old_raw, set())
        old = summarize_scored(old_scored)
        new = main_data["backbones"][backbone]["summaries"]["B4_LightRAG"]
        before_after[backbone] = {
            "before_fix_same_v2_scorer": {k: old[k] for k in metric_keys},
            "after_fix": {k: new[k] for k in metric_keys},
            "delta_strict_acc": round(new["overall_strict_acc"] - old["overall_strict_acc"], 4),
            "delta_recall_at_5": round(new["recall_at_5"] - old["recall_at_5"], 4),
        }
    out = {
        "scope": "DeepSeek Test-400 v2; B4 strict-wrong and B2 strict-correct; offline cached outputs only",
        "selection": "Up to 4 deterministic qid-sorted cases per question type; 20 cases total when available",
        "n": len(selected),
        "failure_categories": dict(collections.Counter(r["failure_category"] for r in selected)),
        "by_type": dict(collections.Counter(r["question_type"] for r in selected)),
        "implementation_fix": {
            "file": "eemv_graph/retrieval/baselines.py",
            "function": "BaselineSuite.retrieve_lightrag",
            "verified_fix": "Local OpenIE candidates are sorted by descending numeric subject/object phrase relevance before truncation.",
            "rerun_scope": "Full Test-400 for both backbones after the fix",
            "causal_limit": "This audit diagnoses remaining errors; it does not claim every residual error was caused by the sorting defect.",
        },
        "before_after_fix_same_v2_scorer": before_after,
        "before_after_caveat": "Both runs are rescored with the same v2 benchmark/scorer. TST-285 also received a question-text correction; therefore the difference is not a perfectly isolated causal estimate of the sorting fix alone.",
        "cases": selected,
    }
    (RESULTS_DIR / "lightrag_v2_error_diagnosis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("LIGHTRAG_DIAGNOSIS", out["n"], out["failure_categories"], out["by_type"])


if __name__ == "__main__":
    main()
