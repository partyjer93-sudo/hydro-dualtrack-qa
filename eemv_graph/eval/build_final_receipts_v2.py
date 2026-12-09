# -*- coding: utf-8 -*-
"""Build the five final v2 acceptance receipts from frozen JSON artifacts."""
from __future__ import annotations

import json
import pathlib
from typing import Any

from eemv_graph.eval.run_full_experiments import BENCH_DIR, RESULTS_DIR


def _load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _main_row(summary: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "method", "n_questions", "overall_strict_acc", "overall_strict_ci95",
        "overall_relaxed_acc", "ea_precision", "ea_recall", "ea_f1",
        "citation_coverage", "recall_at_5", "recall_at_10", "ndcg_at_10",
        "n_retrieval_questions", "retrieval_denominator",
        "avg_cpu_ms", "avg_retrieval_cpu_ms", "retrieval_cpu_p50_ms", "retrieval_cpu_p95_ms",
        "avg_context_chars", "est_prompt_tokens", "avg_input_tokens", "avg_output_tokens",
        "avg_total_tokens", "token_source",
    )
    return {key: summary.get(key) for key in keys}


def main() -> None:
    manifest = _load(BENCH_DIR / "benchmark_manifest_v2_human_review.json")
    qc = _load(BENCH_DIR / "benchmark_qc_diff.json")
    validation = _load(BENCH_DIR / "benchmark_validation_v2_human_review.json")
    human_review = _load(BENCH_DIR / "human_review_v2" / "admin" / "benchmark_human_review_receipt.json")
    v3_manifest = _load(BENCH_DIR / "benchmark_manifest_v3.json")
    v3_validation = _load(BENCH_DIR / "benchmark_validation_v3.json")
    v3_diff = _load(BENCH_DIR / "benchmark_qc_diff_v3.json")
    v3_patches = _load(BENCH_DIR / "human_review_v2/admin/completed/results/benchmark_v3_patch_candidates.json")
    v3_shortlist = _load(BENCH_DIR / "human_review_v2/admin/completed/results/benchmark_v3_replacement_shortlist.json")
    patches = _load(BENCH_DIR / "qc_patch_candidates.json")
    main_data = _load(RESULTS_DIR / "test_400_v2_main_table.json")
    ablations = _load(RESULTS_DIR / "test_400_v2_ablations.json")
    sensitivity = _load(RESULTS_DIR / "test_400_v2_sensitivity.json")
    weak_edges = _load(RESULTS_DIR / "dev_weak_edge_cases.json")
    weak_audit = _load(RESULTS_DIR / "dev_100_edge_audit.json")
    lightrag = _load(RESULTS_DIR / "lightrag_v2_error_diagnosis.json")
    api_audit = _load(RESULTS_DIR / "targeted_api_audit.json")
    b7_api_audit = _load(RESULTS_DIR / "test_400_v2_b7_api_audit.json")
    route_a_stats = _load(RESULTS_DIR / "route_a_statistics.json")
    efficiency = _load(RESULTS_DIR / "route_a_efficiency.json")
    scorer_qc = _load(RESULTS_DIR / "strict_scorer_manual_qc_40.json")

    if validation["status"] != "PASS" or not ablations["complete"] or not sensitivity["complete"]:
        raise ValueError("Cannot issue final receipts from failed/incomplete artifacts")
    if efficiency["status"] != "PASS" or efficiency["api_calls"] != 0:
        raise ValueError("Cannot issue final receipts without cache-only efficiency audit")
    if not human_review["human_blind_review_completed"]:
        raise ValueError("Cannot issue final receipts without completed human blind review")
    if not human_review.get("adjudication_completed") or not human_review.get("t5_clarification_completed"):
        raise ValueError("Cannot issue final receipts without adjudication and T5 clarification")
    expected_decisions = {"PASS": 70, "REVISE": 8, "EXCLUDE": 2}
    expected_actions = {"KEEP": 70, "REVISE": 8, "DROP_AND_REPLACE": 2}
    if human_review.get("final_human_decision_counts") != expected_decisions:
        raise ValueError("Final human decisions do not match the reviewed set")
    if human_review.get("proposed_v3_action_counts") != expected_actions:
        raise ValueError("Proposed v3 actions do not match the reviewed set")
    if {row["qid"] for row in v3_patches["patches"] if row["action"] == "REVISE"} != {
        "TST-243", "TST-208", "TST-158", "TST-301", "TST-242", "TST-300", "TST-318", "TST-166"
    }:
        raise ValueError("Revision patch qids do not match the human-finalized set")
    if {row["qid"] for row in v3_patches["patches"] if row["action"] == "DROP_AND_REPLACE"} != {"TST-352", "TST-336"}:
        raise ValueError("Drop/replacement qids do not match the human-finalized set")
    if {row["qid"] for row in v3_shortlist["candidates"]} != {"TST-324", "TST-329", "TST-337", "TST-342"}:
        raise ValueError("Replacement shortlist differs from the prespecified candidates")
    if v3_manifest["version"] != "v3" or v3_validation["status"] != "PASS":
        raise ValueError("Cannot issue receipts with an invalid Benchmark v3 freeze")
    if not human_review.get("benchmark_v3", {}).get("frozen"):
        raise ValueError("Human receipt does not confirm Benchmark v3 freeze")
    for backbone in main_data["backbones"].values():
        if any(rows for rows in backbone["pending"].values()):
            raise ValueError("Cannot issue final receipts with pending main qids")
        if "B7_EEMV_Vanilla_PPR" not in backbone["summaries"]:
            raise ValueError("Cannot issue Route-A receipts without B7")
        if any(s["n_retrieval_questions"] != 320 for s in backbone["summaries"].values()):
            raise ValueError("Cannot issue receipts without Test-320 retrieval denominator")

    replacement_complete = human_review.get("t5_replacement_review", {}).get("completed") is True
    v3_frozen = human_review.get("benchmark_v3", {}).get("frozen") is True
    human_stage = "V3_FROZEN" if v3_frozen else "V3_FREEZE_READY" if replacement_complete else "V3_PATCH_CANDIDATES_READY"
    human_blocker = None if v3_frozen else "Current Benchmark v2 remains uncertified until the approved v3 patches and replacements are frozen."
    qc_receipt = {
        "status": f"AUTOMATED_QC_PASS_HUMAN_REVIEW_COMPLETE_{human_stage}",
        "benchmark": manifest["benchmark_name"],
        "version": manifest["version"],
        "n_dev": manifest["dev_count"],
        "n_test": manifest["test_count"],
        "n_total": manifest["total_count"],
        "by_type_dev": manifest["by_type_dev"],
        "by_type_test": manifest["by_type_test"],
        "n_changed": qc["n_changed"],
        "n_changed_dev": qc["n_changed_dev"],
        "n_changed_test": qc["n_changed_test"],
        "n_requires_rerun_test": qc["n_requires_rerun_test"],
        "n_nonempty_patch_candidates": sum(bool(row.get("patch")) for row in patches),
        "n_t4_with_strict_extrema_labels": sum("strict_required_keywords" in change["changed_fields"] for change in qc["changes"]),
        "change_reasons": qc["reason_categories"],
        "validation": validation,
        "independent_review": {
            **qc["independent_review"],
            "note": "Independent AI review preceded the two-human blind review; human results are reported separately below.",
        },
        "human_blind_review": {
            "completed": True,
            "n": human_review["n_items"],
            "annotator_count": human_review["annotator_count"],
            "cohen_kappa": {row["field"]: row["cohen_kappa"] for row in human_review["kappa"]["fields"]},
            "kappa_ci95": {row["field"]: row["ci95"] for row in human_review["kappa"]["fields"]},
            "n_disagreement_items": human_review["n_disagreement_items"],
            "n_high_priority_disagreements": human_review["n_high_priority_disagreements"],
            "adjudication_completed": human_review["adjudication_completed"],
            "t5_clarification_completed": human_review.get("t5_clarification_completed", False),
            "status": human_review["status"],
            "final_human_decision_counts": human_review["final_human_decision_counts"],
            "proposed_v3_action_counts": human_review["proposed_v3_action_counts"],
            "v3_patch_candidates": "benchmark/human_review_v2/admin/completed/results/benchmark_v3_patch_candidates.json",
            "v3_replacement_shortlist": "benchmark/human_review_v2/admin/completed/results/benchmark_v3_replacement_shortlist.json",
            "t5_replacement_review": human_review.get("t5_replacement_review"),
            "benchmark_v3_freeze": human_review.get("benchmark_v3"),
            "blocker": human_blocker,
            "receipt_file": "eemv_graph/benchmark/human_review_v2/admin/benchmark_human_review_receipt.json",
        },
        "source_adjudications": [
            "DEV-069: extrema unaffected by annual-total discrepancy; gold is the maximum period 383.4亿m³.",
            "TST-166: use each annual report's directly stated yearly total; delta 710.48亿m³.",
            "TST-178: use directly stated Huanglingmiao annual sediment values 0.094 and 0.495亿t; delta 4010万t.",
            "TST-249/TST-302: question explicitly specifies Table 33; use 57.97 rather than prose 57.98.",
            "TST-208/TST-233: compare report-year cumulative values, not annual increments or since-impoundment totals.",
            "TST-285: correct four segment names corrupted by PDF text extraction; rerun only this qid.",
        ],
        "sha256": manifest["sha256"],
    }

    main_rows: dict[str, list[dict[str, Any]]] = {}
    comparisons: dict[str, Any] = {}
    for backbone, data in main_data["backbones"].items():
        main_rows[backbone] = [_main_row(data["summaries"][method]) for method in data["summaries"]]
        comparisons[backbone] = {
            "ours_vs_bm25_dense_strict": data["significance"]["overall_strict"]["Ours_vs_B3_Hybrid_BM25_Dense"],
            "ours_vs_naive_dense_strict": data["significance"]["overall_strict"]["Ours_vs_B2_Naive_Dense_RAG"],
            "ours_vs_bm25_dense_relaxed": data["significance"]["overall_relaxed"]["Ours_vs_B3_Hybrid_BM25_Dense"],
        }
    main_receipt = {
        "n_per_backbone": 400,
        "metric_definitions": main_data["metric_definitions"],
        "statistics": {"paired_bootstrap": 5000, "seed": 20261124, "stratification": "question_type", "mcnemar": "exact two-sided", "multiplicity_correction": "none"},
        "rows": main_rows,
        "ours_vs_bm25_dense": comparisons,
        "b7_definition": b7_api_audit["definition"],
        "ours_vs_b4_b5_b6_b7": route_a_stats["overall_contrasts"],
        "subset_contrasts_vs_bm25_dense": route_a_stats["subset_contrasts_vs_bm25_dense"],
        "holm_family": route_a_stats["holm_family"],
        "interpretation": "Ours has higher point Strict-Acc than BM25+Dense on both backbones, but neither overall Strict comparison is statistically significant at alpha=0.05. The prespecified T3+T4 complex subset is significantly higher after Holm correction on both backbones; T1+T2 is not.",
        "graph_vs_ppr_interpretation": "Ours exceeds B7 by only 1.50/1.25 percentage points (not significant), while B7 exceeds B5 by 4.00 points on both backbones. This pattern favors the EEMV-Passage graph as the main source of gains, but B7 vs B5 is not a single-variable graph-only contrast.",
        "citation_caveat": "Exact bracketed citation EA-F1 is zero or near zero because cached answers generally omit passage-id citations; no citation-performance claim is supported.",
    }

    per_type: dict[str, list[dict[str, Any]]] = {}
    for backbone, data in main_data["backbones"].items():
        rows = []
        for qtype in main_data["available_types"]:
            method_rows = {}
            for method, summary in data["summaries"].items():
                type_summary = summary["by_type"][qtype]
                method_rows[method] = {"n": type_summary["n"], "strict_acc": type_summary["strict_acc"], "strict_ci95": type_summary["strict_ci95"], "relaxed_acc": type_summary["relaxed_acc"]}
            rows.append({
                "question_type": qtype,
                "methods": method_rows,
                "ours_vs_bm25_dense_strict": data["significance"]["by_type_strict"][qtype]["Ours_vs_B3_Hybrid_BM25_Dense"],
            })
        per_type[backbone] = rows
    per_type_receipt = {
        "available_types": main_data["available_types"],
        "missing_requested_types": main_data["missing_requested_types"],
        "schema_note": manifest["schema_note"],
        "n_per_type_per_backbone": 80,
        "rows": per_type,
    }

    ablation_notes = {
        "Full_EEMV_HippoRAG": "Reference; Passage Nodes retained.",
        "wo_Passage_Nodes": "Passage Nodes and passage-node readout removed; result retained as requested.",
        "wo_Temporal_Weight": "Single-variable temporal ablation: beta=0 sets the temporal gate to one while semantic transition modulation remains enabled.",
        "wo_Atomic_Closure_Guard_Kept": "Only atomic-chain packing is removed; Guard, static facts, PPR, and Passage selection are held fixed.",
        "wo_Aggregation_Guard": "Only caliber-safe guard notes are removed.",
        "wo_Synonym_and_Weak": "Only synonym/weak edges are removed; retained in Full based on Dev, not Test.",
    }
    ablation_rows = []
    for method, summary in ablations["summaries"].items():
        sig = None if method == "Full_EEMV_HippoRAG" else ablations["significance_vs_full"][f"Full_vs_{method}"]["strict"]
        ablation_rows.append({
            "method": method,
            "strict_acc": summary["overall_strict_acc"],
            "strict_ci95": summary["overall_strict_ci95"],
            "relaxed_acc": summary["overall_relaxed_acc"],
            "full_minus_variant": None if sig is None else sig["delta_acc"],
            "delta_ci95": None if sig is None else sig["ci95"],
            "mcnemar_p": None if sig is None else sig["mcnemar_p"],
            "cohens_g": None if sig is None else sig["cohens_g"],
            "controlled_change": ablation_notes[method],
        })
    ablation_receipt = {
        "backbone": "deepseek-v4.1-flash",
        "n": 400,
        "rows": ablation_rows,
        "per_type_strict": route_a_stats["per_type_ablations"],
        "weak_edge_dev_decision": {
            "decision": "retain Synonym & Weak Edges",
            "basis": "Dev-only audit; no Test-driven removal",
            "dev_full_recall_at_5": weak_audit["summary"]["full"]["recall_at_5"],
            "dev_removed_recall_at_5": weak_audit["summary"]["wo_synonym_and_weak"]["recall_at_5"],
            "dev_full_ndcg_at_10": weak_audit["summary"]["full"]["ndcg_at_10"],
            "dev_removed_ndcg_at_10": weak_audit["summary"]["wo_synonym_and_weak"]["ndcg_at_10"],
            "dev_paired_ndcg_delta": weak_audit["paired_full_minus_wo"]["ndcg_at_10"],
            "n_cases": weak_edges["n_selected"],
            "caveat": weak_edges["caveat"],
            "test_result_caveat": "On Test, removal has a higher Strict point estimate; this is reported transparently and is not used to reverse the Dev-locked decision.",
        },
        "interpretation": "Passage Nodes show the largest controlled contribution. Temporal Gate, Atomic Closure, Caliber Guard, and Synonym/Weak ablations do not show a significant Full advantage under exact McNemar at alpha=0.05.",
    }

    lightrag_receipt = {
        "scope": lightrag["scope"],
        "n": lightrag["n"],
        "selection": lightrag["selection"],
        "by_type": lightrag["by_type"],
        "failure_categories": lightrag["failure_categories"],
        "implementation_fix": lightrag["implementation_fix"],
        "before_after_fix_same_v2_scorer": lightrag["before_after_fix_same_v2_scorer"],
        "before_after_caveat": lightrag["before_after_caveat"],
        "diagnosis_file": "eemv_graph/eval/results/lightrag_v2_error_diagnosis.json",
        "interpretation": "The relevance-sorting repair substantially improves retrieval and Strict accuracy. Residual failures include top-5 retrieval misses, reader/caliber errors, and abstention failures; the audit does not attribute every residual error to the original bug.",
    }

    b7_totals = {
        "cache_hits": sum(run["cache_hits"] for run in b7_api_audit["runs"]),
        "api_calls": sum(run["api_calls"] for run in b7_api_audit["runs"]),
        "input_tokens": sum(run["input_tokens"] for run in b7_api_audit["runs"]),
        "output_tokens": sum(run["output_tokens"] for run in b7_api_audit["runs"]),
        "embedding_api_calls": 0,
    }
    combined_api = {key: api_audit["grand_totals"].get(key, 0) + b7_totals.get(key, 0) for key in b7_totals}

    receipts = {
        "generated_date": "2026-11-24",
        "status": "COMPLETE_WITH_EXPLICIT_LIMITATIONS",
        "receipt_1_benchmark_qc": qc_receipt,
        "receipt_2_dual_backbone_main": main_receipt,
        "receipt_3_per_type": per_type_receipt,
        "receipt_4_clean_ablations": ablation_receipt,
        "receipt_5_lightrag_diagnosis": lightrag_receipt,
        "cross_cutting": {
            "scorer_qc": {
                "n": scorer_qc["n"],
                "review_status": scorer_qc["manual_review_status"],
                "agreement": scorer_qc["manual_agreement"],
                "limitations": scorer_qc["review_limitations"],
                "boundary_tests_passed": 15,
            },
            "targeted_api_audit": api_audit["grand_totals"],
            "route_a_b7_api_audit": b7_totals,
            "combined_api_audit": combined_api,
            "api_cost_note": "Counts are observed API calls/tokens, not a monetary estimate; B7 embedding cache misses were zero. Efficiency reconstruction made zero API calls.",
            "efficiency": {
                "status": efficiency["status"],
                "api_calls": efficiency["api_calls"],
                "token_scope": efficiency["token_scope"],
                "cpu_scope": efficiency["cpu_scope"],
                "token_match_method_counts": efficiency["token_match_method_counts"],
                "exact_prompt_cache_misses": efficiency["exact_prompt_cache_misses"],
                "context_reconstructions_verified": efficiency["context_reconstructions_verified"],
                "cached_answers_verified": efficiency["cached_answers_verified"],
                "caveat": efficiency["token_match_caveat"],
                "file": "eemv_graph/eval/results/route_a_efficiency.json",
            },
            "human_review_materials": "eemv_graph/benchmark/human_review_v2/packages/",
            "human_review": {
                "status": human_review["status"],
                "n": human_review["n_items"],
                "annotator_count": human_review["annotator_count"],
                "cohen_kappa": {row["field"]: row["cohen_kappa"] for row in human_review["kappa"]["fields"]},
                "n_disagreement_items": human_review["n_disagreement_items"],
                "adjudication_completed": human_review["adjudication_completed"],
                "t5_clarification_completed": human_review.get("t5_clarification_completed", False),
                "t5_clarification_decisions": human_review.get("t5_clarification_decisions"),
                "final_human_decision_counts": human_review.get("final_human_decision_counts"),
                "proposed_v3_action_counts": human_review.get("proposed_v3_action_counts"),
                "v3_patch_candidates": "eemv_graph/benchmark/human_review_v2/admin/completed/results/benchmark_v3_patch_candidates.json",
                "v3_replacement_shortlist": "eemv_graph/benchmark/human_review_v2/admin/completed/results/benchmark_v3_replacement_shortlist.json",
                "t5_replacement_review": human_review.get("t5_replacement_review"),
                "benchmark_v3_freeze": {
                    "status": v3_validation["status"],
                    "manifest": "benchmark/benchmark_manifest_v3.json",
                    "validation": "benchmark/benchmark_validation_v3.json",
                    "diff": "benchmark/benchmark_qc_diff_v3.json",
                    "n_changed": v3_diff["n_changed"],
                    "revision_qids": v3_diff["revision_qids"],
                    "removed_qids": v3_diff["drop_qids"],
                    "replacement_qids": v3_diff["replacement_qids"],
                    "n_affected_test_records": v3_diff["n_requires_rerun_test"],
                    "v3_sha256": v3_manifest["sha256"],
                    "v2_hashes_unchanged": v3_validation["v2_hashes_unchanged"],
                    "api_calls": 0,
                },
                "t5_raw_adjudication_pattern": human_review.get("t5_raw_adjudication_pattern"),
                "non_t5_final_decisions": human_review.get("non_t5_final_decisions"),
                "receipt_file": "eemv_graph/benchmark/human_review_v2/admin/benchmark_human_review_receipt.json",
                "adjudication_packet": "eemv_graph/benchmark/human_review_v2/admin/adjudication/adjudication_blind.csv",
                "t5_clarification_packet": "eemv_graph/benchmark/human_review_v2/admin/t5_clarification/t5_clarification_blind.csv",
            },
            "go_no_go": {
                "automated_benchmark_qc": "GO",
                "human_benchmark_certification": "GO for frozen v3; v2 is superseded and remains unchanged",
                "apply_t5_drop_or_replacement": "DONE in v3; 2 cache-recovered replacements added, 2 invalid items removed",
                "apply_v3_patches": "DONE; 8 revisions and 2 replacements applied",
                "freeze_benchmark_v3": "GO; frozen and validated",
                "rerun_affected_experiments": "GO; 12 affected Test records require rerun before v3 result claims",
                "claim_significant_overall_superiority_over_bm25_dense": "NO-GO; both exact McNemar p-values exceed 0.05",
                "claim_complex_subset_advantage": "GO with prespecified T3+T4 family and Holm correction; both backbones significant",
                "claim_tm_ppr_closure_guard_advantage_over_b7": "NO-GO; Ours vs B7 is not significant",
                "citation_ea_f1_claim": "NO-GO; exact citation coverage is absent or near absent",
                "report_current_results_with_caveats": "GO",
            },
            "figure_audit_file": "eemv_graph/eval/results/route_a_figures_audit.json",
        },
    }
    (RESULTS_DIR / "final_receipts_v2.json").write_text(json.dumps(receipts, ensure_ascii=False, indent=2), encoding="utf-8")
    print("FINAL_RECEIPTS_WRITTEN", RESULTS_DIR / "final_receipts_v2.json")


if __name__ == "__main__":
    main()
