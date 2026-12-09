# -*- coding: utf-8 -*-
"""Offline scorer sensitivity audit (zero API calls):
(a) Strict-Final-Only: disable body-text fallback scan for numerical questions.
(b) Sign-convention equivalence on Beijing T3 (signed difference vs absolute magnitude).
"""
from __future__ import annotations

import json
import pathlib
import sys
from decimal import Decimal
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from eemv_graph.eval.qa_metrics_v2 import (
    _close,
    _convert_numeric,
    _label_key,
    _label_present,
    _norm,
    _number_unit_candidates,
    _strict_abstention,
)
from eemv_graph.eval.run_full_experiments import paired_stats

EEMV_DIR = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = EEMV_DIR / "eval" / "results"
SUPP_V4_DIR = RESULTS_DIR / "supp_v4"
BJ_DIR = EEMV_DIR / "external_beijing"
BJ_RESULTS_DIR = BJ_DIR / "results"

BACKBONES = ("deepseek-v4.1-flash", "qwen3.7-flash")


def load_jsonl(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    items = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            items[obj["qid"]] = obj
    return items


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted


def strict_numeric_variant(
    pred_out: dict[str, Any],
    item: dict[str, Any],
    allow_body_fallback: bool,
    allow_sign_equiv: bool,
) -> tuple[bool, str]:
    if pred_out.get("abstained"):
        return False, "abstained"
    metric = str(item.get("question") or "")
    gold = _convert_numeric(item.get("gold_num_val"), item.get("gold_unit") or "", metric=metric)
    if gold is None:
        return False, "invalid_gold"
    target, _, target_unit = gold

    def _matches(val: Decimal) -> bool:
        if _close(val, target):
            return True
        if allow_sign_equiv and _close(-val, target):
            return True
        return False

    fn = pred_out.get("final_number")
    fu = str(pred_out.get("final_unit") or "").strip()
    if fn is not None and fu:
        converted = _convert_numeric(fn, fu, metric=metric)
        if converted is not None and converted[2] == target_unit and _matches(converted[0]):
            return True, "structured_match"

    if not allow_body_fallback:
        if fn is None or not fu:
            return False, "missing_final_num_or_unit"
        return False, "final_wrong_number_or_unit"

    saw_value = False
    saw_unit_value = False
    for value, unit, _raw in _number_unit_candidates(pred_out.get("answer")):
        if _matches(value):
            saw_value = True
        if not unit:
            continue
        saw_unit_value = True
        converted = _convert_numeric(value, unit, metric=metric)
        if converted is not None and converted[2] == target_unit and _matches(converted[0]):
            return True, "answer_match"
    if saw_value and not saw_unit_value:
        return False, "missing_unit"
    return False, "wrong_number_or_unit"


def rescore_item(
    item: dict[str, Any],
    row: dict[str, Any],
    allow_body_fallback: bool,
    allow_sign_equiv_t3: bool,
) -> tuple[int, str]:
    qtype = str(item.get("question_type") or row.get("question_type") or "")
    answer = str(row.get("pred_answer") or row.get("answer") or "")
    pred_out = {
        "answer": answer,
        "abstained": bool(row.get("abstained")),
        "final_number": row.get("final_number"),
        "final_unit": row.get("final_unit"),
    }
    if qtype.startswith(("T5_", "T6_")):
        strict, reason = _strict_abstention(pred_out, item)
        return int(bool(strict)), reason

    if item.get("gold_num_val") is not None:
        allow_sign = allow_sign_equiv_t3 and qtype.startswith("T3_")
        strict, reason = strict_numeric_variant(
            pred_out, item, allow_body_fallback=allow_body_fallback, allow_sign_equiv=allow_sign
        )
        if strict:
            labels = item.get("strict_required_keywords")
            if labels is None:
                labels = item.get("required_keywords") or []
            ans_key = _label_key(answer)
            missing = [str(label) for label in labels if not _label_present(label, ans_key)]
            if missing:
                return 0, "missing_extrema_label:" + "|".join(missing)
            return 1, reason
        return 0, reason

    labels = item.get("strict_required_keywords")
    if labels is None:
        labels = item.get("required_keywords") or []
    ans_norm = _norm(answer)
    hit = sum(1 for label in labels if _norm(label) in ans_norm)
    strict = bool(not pred_out.get("abstained") and labels and hit / len(labels) >= 0.66)
    return int(bool(strict)), ("descriptive_keywords" if strict else "descriptive_mismatch")


def eval_rows(
    items: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    allow_body_fallback: bool,
    allow_sign_equiv_t3: bool,
) -> dict[str, Any]:
    scored = []
    flipped_qids = []
    for r in rows:
        qid = r["qid"]
        it = items[qid]
        sc, reason = rescore_item(it, r, allow_body_fallback, allow_sign_equiv_t3)
        scored.append({"qid": qid, "question_type": r["question_type"], "strict_correct": sc, "reason": reason})
        if sc != int(r["strict_correct"]):
            flipped_qids.append((qid, int(r["strict_correct"]), sc, reason))
    n = len(scored)
    overall = sum(x["strict_correct"] for x in scored) / n * 100.0
    comp = [x for x in scored if x["question_type"] in ("T3_multihop", "T4_aggregation")]
    comp_acc = sum(x["strict_correct"] for x in comp) / len(comp) * 100.0 if comp else 0.0
    t3 = [x for x in scored if x["question_type"] == "T3_multihop"]
    t3_acc = sum(x["strict_correct"] for x in t3) / len(t3) * 100.0 if t3 else 0.0
    t4 = [x for x in scored if x["question_type"] == "T4_aggregation"]
    t4_acc = sum(x["strict_correct"] for x in t4) / len(t4) * 100.0 if t4 else 0.0
    return {
        "n": n,
        "overall_acc": round(overall, 2),
        "overall_hits": sum(x["strict_correct"] for x in scored),
        "complex_acc": round(comp_acc, 2),
        "complex_hits": sum(x["strict_correct"] for x in comp),
        "t3_acc": round(t3_acc, 2),
        "t3_hits": sum(x["strict_correct"] for x in t3),
        "t4_acc": round(t4_acc, 2),
        "t4_hits": sum(x["strict_correct"] for x in t4),
        "flipped_qids": flipped_qids,
        "rows": scored,
    }


def main() -> None:
    main_items_all = load_jsonl(EEMV_DIR / "benchmark" / "hydro_multihop_500_v3.jsonl")
    bj_items = load_jsonl(BJ_DIR / "benchmark" / "hydro_ext_beijing_100.jsonl")

    main_methods_core = [
        "B1_Zero_Shot",
        "B2_Naive_Dense_RAG",
        "B3_Hybrid_BM25_Dense",
        "B4_LightRAG",
        "B5_Vanilla_HippoRAG2",
        "B6_EEMV_Baseline",
        "B7_EEMV_Vanilla_PPR",
        "Ours_EEMV_HippoRAG",
    ]
    main_methods_supp = [
        "B8_Flat_BM25_Dense_EEMV",
        "B3_Top8_7500",
        "Router_3Branch_AutoBeta0",
        "F2x2_B_VanillaPPR_Inject",
        "F2x2_C_TMPPR_PassagesOnly",
    ]

    report: dict[str, Any] = {"main": {}, "beijing": {}, "holm_tests": {}}

    # Load main cached rows
    main_scored: dict[str, dict[str, dict[str, Any]]] = {bb: {} for bb in BACKBONES}
    for bb in BACKBONES:
        d_core = json.loads((RESULTS_DIR / f"test_400_v3_details_{bb}.json").read_text(encoding="utf-8"))
        d_abl = json.loads((RESULTS_DIR / "test_400_v3_ablation_details.json").read_text(encoding="utf-8"))
        # wo_Passage_Nodes in d_abl? Let's check
        for m in main_methods_core:
            rows = d_core[m]
            v2_check = eval_rows(main_items_all, rows, allow_body_fallback=True, allow_sign_equiv_t3=False)
            assert len(v2_check["flipped_qids"]) == 0, f"Mismatch in v2 reproduction {bb} {m}: {v2_check['flipped_qids'][:3]}"
            sfo = eval_rows(main_items_all, rows, allow_body_fallback=False, allow_sign_equiv_t3=False)
            main_scored[bb][m] = {"v2": v2_check, "sfo": sfo}

        for m in main_methods_supp:
            p = SUPP_V4_DIR / f"details_{bb}_{m}.json"
            if not p.exists():
                continue
            rows = json.loads(p.read_text(encoding="utf-8"))
            v2_check = eval_rows(main_items_all, rows, allow_body_fallback=True, allow_sign_equiv_t3=False)
            sfo = eval_rows(main_items_all, rows, allow_body_fallback=False, allow_sign_equiv_t3=False)
            main_scored[bb][m] = {"v2": v2_check, "sfo": sfo}

        # Check wo_Passage_Nodes
        if bb in d_abl and "wo_Passage_Nodes" in d_abl[bb]:
            rows = d_abl[bb]["wo_Passage_Nodes"]
            v2_check = eval_rows(main_items_all, rows, allow_body_fallback=True, allow_sign_equiv_t3=False)
            sfo = eval_rows(main_items_all, rows, allow_body_fallback=False, allow_sign_equiv_t3=False)
            main_scored[bb]["wo_Passage_Nodes"] = {"v2": v2_check, "sfo": sfo}
        elif (SUPP_V4_DIR / f"details_{bb}_wo_Passage_Nodes.json").exists():
            rows = json.loads((SUPP_V4_DIR / f"details_{bb}_wo_Passage_Nodes.json").read_text(encoding="utf-8"))
            v2_check = eval_rows(main_items_all, rows, allow_body_fallback=True, allow_sign_equiv_t3=False)
            sfo = eval_rows(main_items_all, rows, allow_body_fallback=False, allow_sign_equiv_t3=False)
            main_scored[bb]["wo_Passage_Nodes"] = {"v2": v2_check, "sfo": sfo}

    for bb in BACKBONES:
        report["main"][bb] = {}
        for m, res in main_scored[bb].items():
            report["main"][bb][m] = {
                "v2_overall": res["v2"]["overall_acc"],
                "sfo_overall": res["sfo"]["overall_acc"],
                "delta_overall_pp": round(res["sfo"]["overall_acc"] - res["v2"]["overall_acc"], 2),
                "v2_complex": res["v2"]["complex_acc"],
                "sfo_complex": res["sfo"]["complex_acc"],
                "delta_complex_pp": round(res["sfo"]["complex_acc"] - res["v2"]["complex_acc"], 2),
                "n_flipped": len(res["sfo"]["flipped_qids"]),
                "flipped": res["sfo"]["flipped_qids"],
            }

    # Main confirmatory Holm family under Strict-Final-Only
    pvals_conf = []
    conf_labels = []
    conf_stats = []
    for bb in BACKBONES:
        ours_rows = main_scored[bb]["Ours_EEMV_HippoRAG"]["sfo"]["rows"]
        b3_rows = main_scored[bb]["B3_Hybrid_BM25_Dense"]["sfo"]["rows"]
        for stratum_name, types_set in [("T1+T2", {"T1_single_hop", "T2_static"}), ("T3+T4", {"T3_multihop", "T4_aggregation"})]:
            o_sub = [r for r in ours_rows if r["question_type"] in types_set]
            b_sub = [r for r in b3_rows if r["question_type"] in types_set]
            st = paired_stats(
                [r["strict_correct"] for r in o_sub],
                [r["strict_correct"] for r in b_sub],
                [r["question_type"] for r in o_sub],
                n_boot=5000,
                seed=20261124,
            )
            pvals_conf.append(st["mcnemar_p"])
            conf_labels.append(f"Main_{bb}_Ours_vs_B3_{stratum_name}_SFO")
            conf_stats.append(st)
    adj_conf = holm(pvals_conf)
    report["holm_tests"]["main_confirmatory_sfo"] = [
        {
            "label": lbl,
            "diff_pp": round(st["delta_acc"] * 100, 2),
            "ci_95_pp": [round(st["ci95"][0] * 100, 2), round(st["ci95"][1] * 100, 2)],
            "raw_p": st["mcnemar_p"],
            "holm_p": round(adj, 6),
        }
        for lbl, st, adj in zip(conf_labels, conf_stats, adj_conf)
    ]

    # Beijing evaluation
    bj_methods = [
        "B3_Hybrid_BM25_Dense",
        "B5_Vanilla_HippoRAG2",
        "B7_EEMV_Vanilla_PPR",
        "B8_Flat_BM25_Dense_EEMV",
        "Ours_EEMV_HippoRAG",
        "Router_3Branch_AutoBeta0",
    ]
    bj_scored: dict[str, dict[str, dict[str, Any]]] = {bb: {} for bb in BACKBONES}
    for bb in BACKBONES:
        report["beijing"][bb] = {}
        for m in bj_methods:
            rows = json.loads((BJ_RESULTS_DIR / f"details_{bb}_{m}.json").read_text(encoding="utf-8"))
            v2 = eval_rows(bj_items, rows, allow_body_fallback=True, allow_sign_equiv_t3=False)
            sfo = eval_rows(bj_items, rows, allow_body_fallback=False, allow_sign_equiv_t3=False)
            v2_sign = eval_rows(bj_items, rows, allow_body_fallback=True, allow_sign_equiv_t3=True)
            sfo_sign = eval_rows(bj_items, rows, allow_body_fallback=False, allow_sign_equiv_t3=True)
            bj_scored[bb][m] = {"v2": v2, "sfo": sfo, "v2_sign": v2_sign, "sfo_sign": sfo_sign}
            report["beijing"][bb][m] = {
                "v2_overall": v2["overall_acc"],
                "sfo_overall": sfo["overall_acc"],
                "v2_sign_overall": v2_sign["overall_acc"],
                "sfo_sign_overall": sfo_sign["overall_acc"],
                "v2_t3": v2["t3_acc"],
                "v2_sign_t3": v2_sign["t3_acc"],
                "v2_t4": v2["t4_acc"],
                "sfo_t4": sfo["t4_acc"],
                "sfo_flipped": sfo["flipped_qids"],
                "sign_flipped": v2_sign["flipped_qids"],
            }

    # Beijing Holm tests under SFO
    bj_pvals = []
    bj_labels = []
    bj_stats = []
    for bb in BACKBONES:
        o_rows = bj_scored[bb]["Ours_EEMV_HippoRAG"]["sfo"]["rows"]
        b5_rows = bj_scored[bb]["B5_Vanilla_HippoRAG2"]["sfo"]["rows"]
        b3_rows = bj_scored[bb]["B3_Hybrid_BM25_Dense"]["sfo"]["rows"]
        st_ov = paired_stats([r["strict_correct"] for r in o_rows], [r["strict_correct"] for r in b5_rows], [r["question_type"] for r in o_rows], n_boot=5000, seed=20261124)
        bj_pvals.append(st_ov["mcnemar_p"]); bj_labels.append(f"BJ_{bb}_Ours_vs_B5_Overall_SFO"); bj_stats.append(st_ov)
        o_t4 = [r for r in o_rows if r["question_type"] == "T4_aggregation"]
        b5_t4 = [r for r in b5_rows if r["question_type"] == "T4_aggregation"]
        st_t4_b5 = paired_stats([r["strict_correct"] for r in o_t4], [r["strict_correct"] for r in b5_t4], [r["question_type"] for r in o_t4], n_boot=5000, seed=20261124)
        bj_pvals.append(st_t4_b5["mcnemar_p"]); bj_labels.append(f"BJ_{bb}_Ours_vs_B5_T4_SFO"); bj_stats.append(st_t4_b5)
        b3_t4 = [r for r in b3_rows if r["question_type"] == "T4_aggregation"]
        st_t4_b3 = paired_stats([r["strict_correct"] for r in o_t4], [r["strict_correct"] for r in b3_t4], [r["question_type"] for r in o_t4], n_boot=5000, seed=20261124)
        bj_pvals.append(st_t4_b3["mcnemar_p"]); bj_labels.append(f"BJ_{bb}_Ours_vs_B3_T4_SFO"); bj_stats.append(st_t4_b3)
    bj_adj = holm(bj_pvals)
    report["holm_tests"]["beijing_sfo"] = [
        {
            "label": lbl,
            "diff_pp": round(st["delta_acc"] * 100, 2),
            "raw_p": st["mcnemar_p"],
            "holm_p": round(adj, 6),
        }
        for lbl, st, adj in zip(bj_labels, bj_stats, bj_adj)
    ]

    out_path = RESULTS_DIR / "v4_3_audit" / "scorer_sensitivity_offline_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved offline sensitivity audit to {out_path}")

    print("\n=== MAIN CONFIRMATORY (Strict-Final-Only) ===")
    for row in report["holm_tests"]["main_confirmatory_sfo"]:
        print(row)

    print("\n=== MAIN SUMMARY (Strict v2 -> SFO) ===")
    for bb in BACKBONES:
        print(f"-- {bb} --")
        for m, v in report["main"][bb].items():
            print(f"  {m:30s}: v2={v['v2_overall']:5.2f}% -> sfo={v['sfo_overall']:5.2f}% ({v['delta_overall_pp']:+5.2f} pp) | comp: {v['v2_complex']:5.2f}% -> {v['sfo_complex']:5.2f}% | flips={v['n_flipped']}")

    print("\n=== BEIJING SUMMARY (Strict v2 -> SFO / SignEquiv) ===")
    for bb in BACKBONES:
        print(f"-- {bb} --")
        for m, v in report["beijing"][bb].items():
            print(f"  {m:30s}: v2={v['v2_overall']:5.1f}% | sfo={v['sfo_overall']:5.1f}% | v2+sign={v['v2_sign_overall']:5.1f}% | sfo+sign={v['sfo_sign_overall']:5.1f}% | T4: v2={v['v2_t4']:5.1f}% sfo={v['sfo_t4']:5.1f}%")

    print("\n=== BEIJING HOLM (SFO) ===")
    for row in report["holm_tests"]["beijing_sfo"]:
        print(row)


if __name__ == "__main__":
    main()
