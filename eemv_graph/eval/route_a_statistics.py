# -*- coding: utf-8 -*-
"""Route-A inferential receipts: baseline contrasts, subset tests, and per-type ablations."""
from __future__ import annotations

import collections
import csv
import json
import pathlib
from typing import Any

from eemv_graph.eval.run_full_experiments import paired_stats

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
BACKBONES = ("deepseek-v4.1-flash", "qwen3.7-flash")
CONTRAST_METHODS = ("B4_LightRAG", "B5_Vanilla_HippoRAG2", "B6_EEMV_Baseline", "B7_EEMV_Vanilla_PPR")
ABLATION_METHODS = (
    "Full_EEMV_HippoRAG", "wo_Passage_Nodes", "wo_Temporal_Weight",
    "wo_Atomic_Closure_Guard_Kept", "wo_Aggregation_Guard", "wo_Synonym_and_Weak",
)
TYPES = ("T1_single_hop", "T2_static", "T3_multihop", "T4_aggregation", "T5_unanswerable")


def load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def save(name: str, data: Any) -> None:
    (RESULTS / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def aligned(ours: list[dict[str, Any]], base: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base_by_qid = {r["qid"]: r for r in base}
    if len(base_by_qid) != len(base) or set(base_by_qid) != {r["qid"] for r in ours}:
        raise ValueError("Unpaired or duplicate qids")
    return ours, [base_by_qid[r["qid"]] for r in ours]


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted


def contrast(ours: list[dict[str, Any]], base: list[dict[str, Any]]) -> dict[str, Any]:
    ours, base = aligned(ours, base)
    return paired_stats(
        [int(r["strict_correct"]) for r in ours],
        [int(r["strict_correct"]) for r in base],
        [r["question_type"] for r in ours],
        n_boot=5000,
        seed=20261124,
    )


def main() -> None:
    main_data = load("test_400_v2_main_table.json")
    details = {bb: load(f"test_400_v2_details_{bb}.json") for bb in BACKBONES}
    abl_details = load("test_400_v2_ablation_details.json")
    out: dict[str, Any] = {
        "generated_date": "2026-11-24",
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
        by_method = details[bb]
        if "B7_EEMV_Vanilla_PPR" not in by_method:
            raise ValueError(f"B7 missing for {bb}")
        ours = by_method["Ours_EEMV_HippoRAG"]
        out["overall_contrasts"][bb] = {
            method: contrast(ours, by_method[method]) for method in CONTRAST_METHODS
        }
        b7_vs_b5 = contrast(by_method["B7_EEMV_Vanilla_PPR"], by_method["B5_Vanilla_HippoRAG2"])
        out["overall_contrasts"][bb]["B7_vs_B5_graph_control"] = {
            **b7_vs_b5,
            "interpretation": "Descriptive graph-control contrast; B5 uses a different OpenIE graph, seed, and readout, so this is not a single-variable graph effect.",
        }
        subsets = {
            "T1+T2_basic": {"T1_single_hop", "T2_static"},
            "T3+T4_complex": {"T3_multihop", "T4_aggregation"},
        }
        out["subset_contrasts_vs_bm25_dense"][bb] = {}
        for label, qtypes in subsets.items():
            sub_ours = [r for r in ours if r["question_type"] in qtypes]
            sub_b3 = [r for r in by_method["B3_Hybrid_BM25_Dense"] if r["question_type"] in qtypes]
            if len(sub_ours) != 160 or len(sub_b3) != 160:
                raise ValueError(f"Expected n=160 for {bb} {label}")
            stat = contrast(sub_ours, sub_b3)
            stat["n"] = 160
            stat["question_types"] = sorted(qtypes)
            out["subset_contrasts_vs_bm25_dense"][bb][label] = stat
            holm_records.append({"backbone": bb, "subset": label, "p": stat["mcnemar_p"]})
    adjusted = holm([r["p"] for r in holm_records])
    for record, p_adj in zip(holm_records, adjusted):
        out["subset_contrasts_vs_bm25_dense"][record["backbone"]][record["subset"]]["mcnemar_p_holm"] = round(p_adj, 6)
        out["subset_contrasts_vs_bm25_dense"][record["backbone"]][record["subset"]]["significant_holm_0_05"] = bool(p_adj < 0.05)
    out["per_type_ablations"]["backbone"] = "deepseek-v4.1-flash"
    rows = []
    for method in ABLATION_METHODS:
        if method not in abl_details:
            raise ValueError(f"Missing ablation: {method}")
        method_row: dict[str, Any] = {"method": method, "by_type": {}}
        for qtype in TYPES:
            subset = [r for r in abl_details[method] if r["question_type"] == qtype]
            n = len(subset)
            correct = sum(int(r["strict_correct"]) for r in subset)
            if n != 80:
                raise ValueError(f"Expected 80 items for {method} {qtype}, got {n}")
            method_row["by_type"][qtype] = {
                "n": n, "n_correct": correct, "strict_acc": round(correct / n, 4),
            }
        rows.append(method_row)
    out["per_type_ablations"]["rows"] = rows
    full_by_type = rows[0]["by_type"]
    for row in rows[1:]:
        row["full_minus_variant_by_type"] = {
            qtype: round(full_by_type[qtype]["strict_acc"] - row["by_type"][qtype]["strict_acc"], 4)
            for qtype in TYPES
        }
    save("route_a_statistics.json", out)
    csv_rows = []
    for row in rows:
        for qtype in TYPES:
            csv_rows.append({
                "method": row["method"], "question_type": qtype,
                "n": row["by_type"][qtype]["n"], "n_correct": row["by_type"][qtype]["n_correct"],
                "strict_acc": row["by_type"][qtype]["strict_acc"],
                "full_minus_variant": row.get("full_minus_variant_by_type", {}).get(qtype, ""),
            })
    with (RESULTS / "route_a_per_type_ablations.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps({
        "status": "COMPLETE",
        "overall": {bb: {m: out["overall_contrasts"][bb][m]["delta_acc"] for m in CONTRAST_METHODS} for bb in BACKBONES},
        "subset_holm": [
            {"backbone": r["backbone"], "subset": r["subset"],
             "delta": out["subset_contrasts_vs_bm25_dense"][r["backbone"]][r["subset"]]["delta_acc"],
             "p_holm": out["subset_contrasts_vs_bm25_dense"][r["backbone"]][r["subset"]]["mcnemar_p_holm"]}
            for r in holm_records
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
