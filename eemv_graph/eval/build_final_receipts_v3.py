# -*- coding: utf-8 -*-
"""Build the frozen Benchmark v3 acceptance receipts and final v3 hash manifest."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eemv_graph.eval.run_full_experiments import BENCH_DIR, RESULTS_DIR


def _load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    v3_manifest = _load(BENCH_DIR / "benchmark_manifest_v3.json")
    v3_validation = _load(BENCH_DIR / "benchmark_validation_v3.json")
    v3_diff = _load(BENCH_DIR / "benchmark_qc_diff_v3.json")
    v2_manifest = _load(BENCH_DIR / "benchmark_manifest_v2.json")
    human_review = _load(BENCH_DIR / "human_review_v2" / "admin" / "benchmark_human_review_receipt.json")
    agreement = _load(BENCH_DIR / "human_review_v2" / "admin" / "completed" / "results" / "agreement_contingency_tables.json")

    main_data = _load(RESULTS_DIR / "test_400_v3_main_table.json")
    ablations = _load(RESULTS_DIR / "test_400_v3_ablations.json")
    sensitivity = _load(RESULTS_DIR / "test_400_v3_sensitivity.json")
    stats_v3 = _load(RESULTS_DIR / "route_a_statistics_v3.json")
    efficiency_v3 = _load(RESULTS_DIR / "route_a_efficiency_v3.json")
    api_audit_v3 = _load(RESULTS_DIR / "v3_targeted_api_audit.json")
    fig_audit_v3 = _load(RESULTS_DIR / "route_a_figures_audit_v3.json")

    weak_edges = _load(RESULTS_DIR / "dev_weak_edge_cases.json")
    weak_audit = _load(RESULTS_DIR / "dev_100_edge_audit.json")
    lightrag = _load(RESULTS_DIR / "lightrag_v2_error_diagnosis.json")
    scorer_qc = _load(RESULTS_DIR / "strict_scorer_manual_qc_40.json")

    if v3_validation["status"] != "PASS" or not v3_validation["v2_hashes_unchanged"]:
        raise ValueError("Benchmark v3 validation failed or v2 hashes changed")
    if not ablations["complete"] or not sensitivity["complete"]:
        raise ValueError("v3 ablations or sensitivity incomplete")
    if efficiency_v3["status"] != "PASS" or efficiency_v3["api_calls"] != 0:
        raise ValueError("v3 efficiency audit is not cache-only PASS")
    if fig_audit_v3["status"] != "PASS":
        raise ValueError("v3 figure audit is not PASS")
    for bb, data in main_data["backbones"].items():
        if any(rows for rows in data["pending"].values()):
            raise ValueError(f"Pending qids in {bb}")
        if "B7_EEMV_Vanilla_PPR" not in data["summaries"]:
            raise ValueError(f"B7 missing in {bb}")
        if any(s["n_retrieval_questions"] != 320 for s in data["summaries"].values()):
            raise ValueError(f"Retrieval denominator not Test-320 in {bb}")

    # Verify v2 and v3 frozen file hashes directly on disk
    v2_hash_checks = {
        name: {"expected": exp, "actual": _sha256(BENCH_DIR / name), "match": _sha256(BENCH_DIR / name) == exp}
        for name, exp in v2_manifest["sha256"].items()
    }
    v3_hash_checks = {
        name: {"expected": exp, "actual": _sha256(BENCH_DIR / name), "match": _sha256(BENCH_DIR / name) == exp}
        for name, exp in v3_manifest["sha256"].items()
    }
    if not all(c["match"] for c in v2_hash_checks.values()) or not all(c["match"] for c in v3_hash_checks.values()):
        raise ValueError("Benchmark v2/v3 SHA-256 verification failed")

    qc_receipt = {
        "status": "HUMAN_REVIEW_COMPLETE_V3_EXPERIMENTS_FROZEN",
        "benchmark": v3_manifest["benchmark_name"],
        "version": v3_manifest["version"],
        "n_dev": v3_manifest["dev_count"],
        "n_test": v3_manifest["test_count"],
        "n_total": v3_manifest["total_count"],
        "by_type_dev": v3_manifest["by_type_dev"],
        "by_type_test": v3_manifest["by_type_test"],
        "v3_diff": {
            "n_changed": v3_diff["n_changed"],
            "n_changed_test": v3_diff["n_changed_test"],
            "n_changed_dev": v3_diff["n_changed_dev"],
            "n_requires_rerun_test": v3_diff["n_requires_rerun_test"],
            "revision_qids": v3_diff["revision_qids"],
            "drop_qids": v3_diff["drop_qids"],
            "replacement_qids": v3_diff["replacement_qids"],
            "active_rerun_qids": api_audit_v3["active_rerun_qids"],
        },
        "validation": v3_validation,
        "v2_frozen_hash_checks": v2_hash_checks,
        "v3_frozen_hash_checks": v3_hash_checks,
        "human_blind_review": {
            "completed": True,
            "n": human_review["n_items"],
            "annotator_count": human_review["annotator_count"],
            "observed_agreement_po": {f["field"]: f["observed_agreement_po"] for f in agreement["fields"]},
            "expected_agreement_pe": {f["field"]: f["expected_agreement_pe"] for f in agreement["fields"]},
            "cohen_kappa": {f["field"]: f["cohen_kappa"] for f in agreement["fields"]},
            "kappa_ci95": {f["field"]: f["kappa_ci95"] for f in agreement["fields"]},
            "headline_four_dimensions": agreement["headline_four_dimensions"],
            "agreement_contingency_json": "eemv_graph/benchmark/human_review_v2/admin/completed/results/agreement_contingency_tables.json",
            "agreement_contingency_csv": "eemv_graph/benchmark/human_review_v2/admin/completed/results/agreement_contingency_tables.csv",
            "n_disagreement_items": human_review["n_disagreement_items"],
            "adjudication_completed": human_review["adjudication_completed"],
            "t5_clarification_completed": human_review["t5_clarification_completed"],
            "final_human_decision_counts": human_review["final_human_decision_counts"],
            "proposed_v3_action_counts": human_review["proposed_v3_action_counts"],
        },
    }

    main_rows: dict[str, list[dict[str, Any]]] = {}
    comparisons: dict[str, Any] = {}
    for bb, data in main_data["backbones"].items():
        main_rows[bb] = [_main_row(data["summaries"][m]) for m in data["summaries"]]
        comparisons[bb] = {
            "ours_vs_bm25_dense_strict": data["significance"]["overall_strict"]["Ours_vs_B3_Hybrid_BM25_Dense"],
            "ours_vs_naive_dense_strict": data["significance"]["overall_strict"]["Ours_vs_B2_Naive_Dense_RAG"],
            "ours_vs_bm25_dense_relaxed": data["significance"]["overall_relaxed"]["Ours_vs_B3_Hybrid_BM25_Dense"],
        }
    main_receipt = {
        "benchmark": "test_400_v3.jsonl",
        "n_per_backbone": 400,
        "metric_definitions": main_data["metric_definitions"],
        "statistics": {
            "paired_bootstrap": 5000,
            "seed": 20261124,
            "stratification": "question_type",
            "mcnemar": "exact two-sided",
            "holm_family": stats_v3["holm_family"],
        },
        "rows": main_rows,
        "ours_vs_bm25_dense": comparisons,
        "ours_vs_b4_b5_b6_b7": stats_v3["overall_contrasts"],
        "subset_contrasts_vs_bm25_dense": stats_v3["subset_contrasts_vs_bm25_dense"],
        "interpretation": (
            "On HydroMultiHop-500 v3, Ours achieves higher point Strict-Acc than BM25+Dense on both backbones "
            "(90.50% vs 88.00% DeepSeek; 89.25% vs 87.00% Qwen), though overall Strict contrasts vs BM25+Dense "
            "are not statistically significant at alpha=0.05. On the prespecified T3+T4 complex subset (n=160), "
            "Ours outperforms BM25+Dense by +9.38 pp on both backbones and remains significant after 4-test "
            "Holm correction (p_holm=0.00596 DeepSeek, p_holm=0.02439 Qwen); T1+T2 basic is non-significant."
        ),
        "graph_vs_ppr_interpretation": (
            "Ours outperforms B7 (EEMV+Vanilla PPR) by +2.00 pp (p=0.185) / +2.25 pp (p=0.200), neither significant, "
            "and outperforms OpenIE HippoRAG 2 (B5) by +5.50 pp (p=0.0062) / +6.00 pp (p=0.0037). Together with the "
            "-17.25 pp Passage-Node ablation drop, gains are driven primarily by the domain-constrained EEMV-Passage "
            "joint graph representation rather than individual heuristic walk or guardrail refinements."
        ),
        "citation_caveat": "Exact bracketed citation EA-F1 is near zero because cached answers generally omit passage-id citations; no citation-performance claim is supported.",
    }

    per_type: dict[str, list[dict[str, Any]]] = {}
    for bb, data in main_data["backbones"].items():
        rows = []
        for qt in main_data["available_types"]:
            method_rows = {
                m: {
                    "n": data["summaries"][m]["by_type"][qt]["n"],
                    "strict_acc": data["summaries"][m]["by_type"][qt]["strict_acc"],
                    "strict_ci95": data["summaries"][m]["by_type"][qt]["strict_ci95"],
                    "relaxed_acc": data["summaries"][m]["by_type"][qt]["relaxed_acc"],
                }
                for m in data["summaries"]
            }
            rows.append({
                "question_type": qt,
                "methods": method_rows,
                "ours_vs_bm25_dense_strict": data["significance"]["by_type_strict"][qt]["Ours_vs_B3_Hybrid_BM25_Dense"],
            })
        per_type[bb] = rows
    per_type_receipt = {
        "benchmark": "test_400_v3.jsonl",
        "available_types": main_data["available_types"],
        "missing_requested_types": main_data["missing_requested_types"],
        "schema_note": v3_manifest["schema_note"],
        "n_per_type_per_backbone": 80,
        "rows": per_type,
    }

    ablation_notes = {
        "Full_EEMV_HippoRAG": "Reference (alpha=0.5, beta=0.5); Passage Nodes retained.",
        "wo_Passage_Nodes": "Passage Nodes and passage-node readout removed.",
        "wo_Temporal_Weight": "Single-variable temporal ablation: beta=0 sets the temporal gate to 1 while semantic transition modulation remains enabled.",
        "wo_Atomic_Closure_Guard_Kept": "Only atomic-chain packing removed; Guard, static facts, PPR, and Passage selection held fixed.",
        "wo_Aggregation_Guard": "Only caliber-safe guard notes removed.",
        "wo_Synonym_and_Weak": "Only synonym/weak edges removed; retained in Full based on Dev, not Test.",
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
        "benchmark": "test_400_v3.jsonl",
        "backbone": "deepseek-v4.1-flash",
        "n": 400,
        "rows": ablation_rows,
        "per_type_strict": stats_v3["per_type_ablations"],
        "weak_edge_dev_decision": {
            "decision": "retain Synonym & Weak Edges",
            "basis": "Dev-only audit; no Test-driven removal",
            "dev_full_recall_at_5": weak_audit["summary"]["full"]["recall_at_5"],
            "dev_removed_recall_at_5": weak_audit["summary"]["wo_synonym_and_weak"]["recall_at_5"],
            "dev_full_ndcg_at_10": weak_audit["summary"]["full"]["ndcg_at_10"],
            "dev_removed_ndcg_at_10": weak_audit["summary"]["wo_synonym_and_weak"]["ndcg_at_10"],
            "dev_paired_ndcg_delta": weak_audit["paired_full_minus_wo"]["ndcg_at_10"],
            "n_cases": weak_edges["n_selected"],
        },
        "interpretation": "Passage Nodes produce the sole statistically significant controlled drop (-17.25 pp, p<1e-6). Temporal Gate, Atomic Closure, Caliber Guard, and Synonym/Weak ablations are non-significant under exact McNemar at alpha=0.05.",
    }

    receipts_v3 = {
        "generated_date": "2026-11-24",
        "benchmark_version": "v3",
        "status": "V3_COMPLETE_AND_FROZEN",
        "receipt_1_benchmark_qc": qc_receipt,
        "receipt_2_dual_backbone_main": main_receipt,
        "receipt_3_per_type": per_type_receipt,
        "receipt_4_clean_ablations": ablation_receipt,
        "receipt_5_lightrag_diagnosis": {
            "scope": lightrag["scope"], "n": lightrag["n"], "selection": lightrag["selection"],
            "by_type": lightrag["by_type"], "failure_categories": lightrag["failure_categories"],
            "implementation_fix": lightrag["implementation_fix"],
            "before_after_fix_same_v2_scorer": lightrag["before_after_fix_same_v2_scorer"],
            "diagnosis_file": "eemv_graph/eval/results/lightrag_v2_error_diagnosis.json",
        },
        "cross_cutting": {
            "scorer_qc": {
                "n": scorer_qc["n"], "review_status": scorer_qc["manual_review_status"],
                "agreement": scorer_qc["manual_agreement"], "boundary_tests_passed": 15,
            },
            "v3_targeted_api_audit": api_audit_v3,
            "efficiency": {
                "status": efficiency_v3["status"], "api_calls": efficiency_v3["api_calls"],
                "context_reconstructions_verified": efficiency_v3["context_reconstructions_verified"],
                "cached_answers_verified": efficiency_v3["cached_answers_verified"],
                "exact_prompt_cache_misses": efficiency_v3["exact_prompt_cache_misses"],
                "token_match_method_counts": efficiency_v3["token_match_method_counts"],
                "file": "eemv_graph/eval/results/route_a_efficiency_v3.json",
            },
            "figure_audit": fig_audit_v3,
            "go_no_go": {
                "benchmark_v3_frozen_and_validated": "GO (500 items, Test-400, 10 active reruns complete)",
                "v3_results_synchronized_across_main_ablations_sensitivity": "GO (0 v2 residue; 390 unchanged items cache-hit)",
                "retrieval_denominator_locked_test_320": "GO (TST-401/402 are T5_unanswerable)",
                "b7_vanilla_ppr_in_main_and_figures": "GO",
                "t3_t4_holm_advantage_over_bm25_dense": "GO (+9.38 pp, Holm p=0.00596 DeepSeek / p=0.02439 Qwen)",
                "claim_significant_overall_superiority_over_bm25_dense": "NO-GO (p=0.164 / 0.281)",
                "claim_tm_ppr_closure_guard_advantage_over_b7": "NO-GO (p=0.185 / 0.200)",
                "citation_ea_f1_claim": "NO-GO (EA-F1 near zero)",
                "human_agreement_prevalence_paradox_documented": "GO (Po & contingency tables exported)",
            },
        },
    }
    receipts_v3_path = RESULTS_DIR / "final_receipts_v3.json"
    receipts_v3_path.write_text(json.dumps(receipts_v3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Compute final frozen SHA-256 audit file
    tracked = {
        "benchmark/dev_100_v3.jsonl": BENCH_DIR / "dev_100_v3.jsonl",
        "benchmark/test_400_v3.jsonl": BENCH_DIR / "test_400_v3.jsonl",
        "benchmark/hydro_multihop_500_v3.jsonl": BENCH_DIR / "hydro_multihop_500_v3.jsonl",
        "benchmark/benchmark_manifest_v3.json": BENCH_DIR / "benchmark_manifest_v3.json",
        "benchmark/benchmark_validation_v3.json": BENCH_DIR / "benchmark_validation_v3.json",
        "benchmark/benchmark_qc_diff_v3.json": BENCH_DIR / "benchmark_qc_diff_v3.json",
        "human_review/agreement_contingency_tables.json": BENCH_DIR / "human_review_v2/admin/completed/results/agreement_contingency_tables.json",
        "human_review/agreement_contingency_tables.csv": BENCH_DIR / "human_review_v2/admin/completed/results/agreement_contingency_tables.csv",
        "eval/test_400_v3_main_table.json": RESULTS_DIR / "test_400_v3_main_table.json",
        "eval/test_400_v3_ablations.json": RESULTS_DIR / "test_400_v3_ablations.json",
        "eval/test_400_v3_sensitivity.json": RESULTS_DIR / "test_400_v3_sensitivity.json",
        "eval/route_a_statistics_v3.json": RESULTS_DIR / "route_a_statistics_v3.json",
        "eval/route_a_per_type_ablations_v3.csv": RESULTS_DIR / "route_a_per_type_ablations_v3.csv",
        "eval/route_a_efficiency_v3.json": RESULTS_DIR / "route_a_efficiency_v3.json",
        "eval/v3_targeted_api_audit.json": RESULTS_DIR / "v3_targeted_api_audit.json",
        "eval/route_a_figures_audit_v3.json": RESULTS_DIR / "route_a_figures_audit_v3.json",
        "eval/final_receipts_v3.json": receipts_v3_path,
    }
    sha_map = {k: _sha256(p) for k, p in tracked.items()}
    sha_map.update({f"figures/{k}": v for k, v in fig_audit_v3["sha256"].items()})

    final_audit_v3 = {
        "generated_date": "2026-11-24",
        "status": "PASS",
        "benchmark_version": "v3",
        "n_main_methods_per_backbone": 8,
        "n_retrieval_questions": 320,
        "n_per_type_ablation_cells": 30,
        "token_rows_verified": efficiency_v3["cached_answers_verified"],
        "exact_prompt_matches": efficiency_v3["token_match_method_counts"].get("exact_prompt", 0),
        "efficiency_api_calls": efficiency_v3["api_calls"],
        "targeted_rerun_api_calls": api_audit_v3["grand_totals"]["api_calls"],
        "targeted_rerun_cache_hits": api_audit_v3["grand_totals"]["cache_hits"],
        "human_review_agreement_headline": agreement["headline_four_dimensions"],
        "sha256": sha_map,
    }
    (RESULTS_DIR / "route_a_final_audit_v3.json").write_text(
        json.dumps(final_audit_v3, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("V3_FINAL_RECEIPTS_WRITTEN", receipts_v3_path)
    print("V3_FINAL_AUDIT_WRITTEN", RESULTS_DIR / "route_a_final_audit_v3.json")


if __name__ == "__main__":
    main()

