# -*- coding: utf-8 -*-
"""Phase 1 zero-API offline audits:
1. Dev/Test non-overlapping chunk subset audit -> eval/results/v4_3_audit/non_overlap_subset_audit.json
2. Explicit Ours vs B8 paired comparison table -> eval/results/v4_3_audit/ours_vs_b8_paired_summary.json
3. Stratified 100-item human scorer validation CSV -> eval/results/v4_3_audit/scorer_human_validation_100.csv
"""
from __future__ import annotations

import collections
import csv
import json
import pathlib
import random
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eemv_graph.eval.run_full_experiments import paired_stats
from eemv_graph.eval.strict_v3_ulp_scorer import score_item_v3_ulp

EEMV_DIR = ROOT / "eemv_graph"
AUDIT_DIR = EEMV_DIR / "eval" / "results" / "v4_3_audit"
BACKBONES = ("deepseek-v4.1-flash", "qwen3.7-flash")


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted


def load_frozen_predictions() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, dict[str, Any]]],
    dict[tuple[str, str], dict[str, dict[str, Any]]],
]:
    """Load and score Main-400 and Beijing-100 frozen detail files under Strict v3+ULP."""
    main_items = {it["qid"]: it for it in load_jsonl(EEMV_DIR / "benchmark" / "test_400_v3.jsonl")}
    bj_items = {it["qid"]: it for it in load_jsonl(EEMV_DIR / "external_beijing" / "benchmark" / "hydro_ext_beijing_100.jsonl")}

    main_methods_core = ["B3_Hybrid_BM25_Dense", "Ours_EEMV_HippoRAG"]
    main_methods_supp = ["B8_Flat_BM25_Dense_EEMV", "B3_Top8_7500"]
    bj_methods = ["B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG"]

    main_scored: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for bb in BACKBONES:
        d_core = json.loads((EEMV_DIR / "eval" / "results" / f"test_400_v3_details_{bb}.json").read_text(encoding="utf-8"))
        for m in main_methods_core:
            by_q = {}
            for r in d_core[m]:
                sc = score_item_v3_ulp(main_items[r["qid"]], r)
                by_q[r["qid"]] = {**r, "v3_ulp_correct": sc["strict_correct"], "v3_ulp_reason": sc["strict_reason"], "v2_correct": r["strict_correct"]}
            main_scored[(bb, m)] = by_q
        for m in main_methods_supp:
            rows = json.loads((EEMV_DIR / "eval" / "results" / "supp_v4" / f"details_{bb}_{m}.json").read_text(encoding="utf-8"))
            by_q = {}
            for r in rows:
                sc = score_item_v3_ulp(main_items[r["qid"]], r)
                by_q[r["qid"]] = {**r, "v3_ulp_correct": sc["strict_correct"], "v3_ulp_reason": sc["strict_reason"], "v2_correct": r["strict_correct"]}
            main_scored[(bb, m)] = by_q

    bj_scored: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for bb in BACKBONES:
        for m in bj_methods:
            rows = json.loads((EEMV_DIR / "external_beijing" / "results" / f"details_{bb}_{m}.json").read_text(encoding="utf-8"))
            by_q = {}
            for r in rows:
                sc = score_item_v3_ulp(bj_items[r["qid"]], r)
                by_q[r["qid"]] = {**r, "v3_ulp_correct": sc["strict_correct"], "v3_ulp_reason": sc["strict_reason"], "v2_correct": r["strict_correct"]}
            bj_scored[(bb, m)] = by_q

    return main_items, bj_items, main_scored, bj_scored


def run_non_overlap_audit(
    main_items: dict[str, dict[str, Any]],
    main_scored: dict[tuple[str, str], dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    dev_items = load_jsonl(EEMV_DIR / "benchmark" / "dev_100_v3.jsonl")
    dev_pids = {pid for it in dev_items for pid in (it.get("gold_passage_ids") or [])}

    all_qids = list(main_items.keys())
    non_ov_all = [q for q in all_qids if not (set(main_items[q].get("gold_passage_ids") or []) & dev_pids)]
    non_ov_ans = [q for q in non_ov_all if main_items[q]["question_type"] != "T5_unanswerable"]
    non_ov_t1t2 = [q for q in non_ov_all if main_items[q]["question_type"] in ("T1_single_hop", "T2_static")]
    non_ov_t3t4 = [q for q in non_ov_all if main_items[q]["question_type"] in ("T3_multihop", "T4_aggregation")]
    non_ov_t5 = [q for q in non_ov_all if main_items[q]["question_type"] == "T5_unanswerable"]

    ov_ans = [q for q in all_qids if main_items[q]["question_type"] != "T5_unanswerable" and (set(main_items[q].get("gold_passage_ids") or []) & dev_pids)]

    methods = ["B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG", "B3_Top8_7500"]
    subsets = {
        "non_overlap_all": non_ov_all,
        "non_overlap_answerable_T1_T4": non_ov_ans,
        "non_overlap_basic_T1_T2": non_ov_t1t2,
        "non_overlap_complex_T3_T4": non_ov_t3t4,
        "non_overlap_T5": non_ov_t5,
        "overlap_answerable_T1_T4": ov_ans,
    }

    accs: dict[str, dict[str, dict[str, Any]]] = {}
    for bb in BACKBONES:
        accs[bb] = {}
        for m in methods:
            accs[bb][m] = {}
            for sname, qlist in subsets.items():
                hits = sum(main_scored[(bb, m)][q]["v3_ulp_correct"] for q in qlist)
                accs[bb][m][sname] = {
                    "n": len(qlist),
                    "hits": hits,
                    "acc_pct": round(hits / len(qlist) * 100.0, 2) if qlist else 0.0,
                }

    contrasts: list[dict[str, Any]] = []
    pvals_key: list[float] = []
    for bb in BACKBONES:
        for sname in ("non_overlap_all", "non_overlap_answerable_T1_T4", "non_overlap_complex_T3_T4"):
            qlist = subsets[sname]
            qtypes = [main_items[q]["question_type"] for q in qlist]
            for lhs, rhs in [
                ("Ours_EEMV_HippoRAG", "B3_Hybrid_BM25_Dense"),
                ("Ours_EEMV_HippoRAG", "B8_Flat_BM25_Dense_EEMV"),
                ("Ours_EEMV_HippoRAG", "B3_Top8_7500"),
                ("B8_Flat_BM25_Dense_EEMV", "B3_Hybrid_BM25_Dense"),
            ]:
                a = [main_scored[(bb, lhs)][q]["v3_ulp_correct"] for q in qlist]
                b = [main_scored[(bb, rhs)][q]["v3_ulp_correct"] for q in qlist]
                st = paired_stats(a, b, qtypes, n_boot=5000, seed=20261124)
                rec = {
                    "backbone": bb,
                    "subset": sname,
                    "n": len(qlist),
                    "contrast": f"{lhs}_vs_{rhs}",
                    "lhs_acc_pct": round(sum(a) / len(a) * 100.0, 2),
                    "rhs_acc_pct": round(sum(b) / len(b) * 100.0, 2),
                    "delta_pp": round(st["delta_acc"] * 100.0, 2),
                    "ci95_pp": [round(st["ci95"][0] * 100.0, 2), round(st["ci95"][1] * 100.0, 2)],
                    "n10": st["n10_ours_only"],
                    "n01": st["n01_base_only"],
                    "raw_p": st["mcnemar_p"],
                    "cohens_g": st["cohens_g"],
                }
                contrasts.append(rec)

    # Apply Holm correction within Ours_vs_B3 non_overlap_complex_T3_T4 (2 backbones) & within non_overlap_all Ours_vs_B3 (2 backbones)
    for cname, sname in [("Ours_vs_B3_nonov_complex", "non_overlap_complex_T3_T4"), ("Ours_vs_B3_nonov_all", "non_overlap_all")]:
        idxs = [i for i, r in enumerate(contrasts) if r["subset"] == sname and r["contrast"] == "Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense"]
        padj = holm([contrasts[i]["raw_p"] for i in idxs])
        for i, hp in zip(idxs, padj):
            contrasts[i]["holm_2bb_p"] = round(hp, 6)

    out = {
        "dev_unique_gold_passage_ids": len(dev_pids),
        "test_total": len(all_qids),
        "non_overlap_all_count": len(non_ov_all),
        "non_overlap_by_type": dict(collections.Counter(main_items[q]["question_type"] for q in non_ov_all)),
        "note": "73 of 80 T5_unanswerable Test items have gold_passage_ids=[]; non_overlap_answerable_T1_T4 isolates answerable items (n=138) whose gold chunks never appeared in Dev-100.",
        "accuracies": accs,
        "paired_contrasts": contrasts,
    }
    (AUDIT_DIR / "non_overlap_subset_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def run_ours_vs_b8_summary(
    main_items: dict[str, dict[str, Any]],
    bj_items: dict[str, dict[str, Any]],
    main_scored: dict[tuple[str, str], dict[str, dict[str, Any]]],
    bj_scored: dict[tuple[str, str], dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    ledger = json.loads((AUDIT_DIR / "v4_3_frozen_metrics_ledger.json").read_text(encoding="utf-8"))
    fam_b = {d["name"]: d["holm_p"] for d in ledger["holm_families"]["Family_B"]}

    rows_out: list[dict[str, Any]] = []
    specs = [
        ("Main-400", "Overall (n=400)", main_items, main_scored, lambda it: True, "Family_B"),
        ("Main-400", "Basic T1+T2 (n=160)", main_items, main_scored, lambda it: it["question_type"] in ("T1_single_hop", "T2_static"), None),
        ("Main-400", "Complex T3+T4 (n=160)", main_items, main_scored, lambda it: it["question_type"] in ("T3_multihop", "T4_aggregation"), None),
        ("Beijing-100", "Overall (n=100)", bj_items, bj_scored, lambda it: True, None),
        ("Beijing-100", "Complex T3+T4 (n=60)", bj_items, bj_scored, lambda it: it["question_type"] in ("T3_multihop", "T4_aggregation"), None),
        ("Beijing-100", "Aggregation T4 (n=30)", bj_items, bj_scored, lambda it: it["question_type"] == "T4_aggregation", None),
    ]
    for bench, slice_lbl, items_map, sc_map, pred_fn, fam_key in specs:
        qlist = [q for q, it in items_map.items() if pred_fn(it)]
        qtypes = [items_map[q]["question_type"] for q in qlist]
        for bb in BACKBONES:
            a = [sc_map[(bb, "Ours_EEMV_HippoRAG")][q]["v3_ulp_correct"] for q in qlist]
            b = [sc_map[(bb, "B8_Flat_BM25_Dense_EEMV")][q]["v3_ulp_correct"] for q in qlist]
            st = paired_stats(a, b, qtypes, n_boot=5000, seed=20261124)
            ms_holm = fam_b.get(f"{bb}:Ours_vs_B8_Flat_BM25_Dense_EEMV") if fam_key == "Family_B" else None
            rows_out.append({
                "benchmark": bench,
                "slice": slice_lbl,
                "n": len(qlist),
                "backbone": bb,
                "ours_acc_pct": round(sum(a) / len(a) * 100.0, 2),
                "b8_acc_pct": round(sum(b) / len(b) * 100.0, 2),
                "delta_pp": round(st["delta_acc"] * 100.0, 2),
                "ci95_pp": [round(st["ci95"][0] * 100.0, 2), round(st["ci95"][1] * 100.0, 2)],
                "n10_ours_only": st["n10_ours_only"],
                "n01_b8_only": st["n01_base_only"],
                "raw_mcnemar_p": st["mcnemar_p"],
                "cohens_g": st["cohens_g"],
                "manuscript_family_b_holm_p": ms_holm,
            })

    # Also compute a clean 8-test Holm across Main Overall/Complex & Beijing Overall/T4 (4 strata x 2 backbones)
    key_idxs = [i for i, r in enumerate(rows_out) if r["slice"] in ("Overall (n=400)", "Complex T3+T4 (n=160)", "Overall (n=100)", "Aggregation T4 (n=30)")]
    adj8 = holm([rows_out[i]["raw_mcnemar_p"] for i in key_idxs])
    for i, hp in zip(key_idxs, adj8):
        rows_out[i]["table_8test_holm_p"] = round(hp, 6)

    out = {"ours_vs_b8_paired_contrasts": rows_out}
    (AUDIT_DIR / "ours_vs_b8_paired_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def export_human_validation_100(
    main_items: dict[str, dict[str, Any]],
    bj_items: dict[str, dict[str, Any]],
    main_scored: dict[tuple[str, str], dict[str, dict[str, Any]]],
    bj_scored: dict[tuple[str, str], dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Stratified random sample of 100 frozen predictions (70 Main + 30 Beijing), including flips & edge cases."""
    rng = random.Random(20261209)
    methods = ["B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG"]

    def build_pool(bench_name: str, items_map: dict[str, dict[str, Any]], sc_map: dict[tuple[str, str], dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        pool = []
        for bb in BACKBONES:
            for m in methods:
                for qid, rec in sc_map[(bb, m)].items():
                    it = items_map[qid]
                    is_flip = int(rec["v3_ulp_correct"]) != int(rec["v2_correct"])
                    is_null_fn_pass = rec["v3_ulp_reason"] == "answer_match_null_fn"
                    is_ulp_or_sym = rec["v3_ulp_reason"] in ("structured_match_ulp_prec", "structured_match_sym_abs", "structured_match_sym_abs_ulp")
                    is_edge = is_flip or is_null_fn_pass or is_ulp_or_sym
                    pool.append({
                        "bench": bench_name,
                        "bb": bb,
                        "method": m,
                        "qid": qid,
                        "qtype": it["question_type"],
                        "question": it["question"],
                        "gold_answer": it["gold_answer"],
                        "rec": rec,
                        "pred": int(rec["v3_ulp_correct"]),
                        "is_edge": is_edge,
                    })
        return pool

    main_pool = build_pool("Main-400", main_items, main_scored)
    bj_pool = build_pool("Beijing-100", bj_items, bj_scored)

    def stratified_pick(pool: list[dict[str, Any]], target_n: int, edge_quota: int) -> list[dict[str, Any]]:
        picked: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str, str]] = set()

        def key_of(x: dict[str, Any]) -> tuple[str, str, str, str]:
            return (x["bench"], x["bb"], x["method"], x["qid"])

        # 1. Include diverse boundary / flip cases first (capped at edge_quota, distinct qids preferred)
        edges = [x for x in pool if x["is_edge"]]
        rng.shuffle(edges)
        seen_edge_qids: set[str] = set()
        for x in edges:
            if len(picked) >= edge_quota:
                break
            if x["qid"] in seen_edge_qids and len([e for e in edges if e["qid"] not in seen_edge_qids]) > 0:
                continue
            picked.append(x)
            seen_keys.add(key_of(x))
            seen_edge_qids.add(x["qid"])

        # 2. Fill remaining quota evenly across task types, backbones, methods, and pred (0 vs 1)
        remaining_need = target_n - len(picked)
        buckets: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
        for x in pool:
            if key_of(x) not in seen_keys:
                buckets[(x["qtype"], x["pred"])].append(x)
        for blist in buckets.values():
            rng.shuffle(blist)

        qtypes = sorted({x["qtype"] for x in pool})
        per_type = remaining_need // len(qtypes)
        # Ensure we sample errors (pred=0) as well as passes (pred=1) in each type
        for qt in qtypes:
            zeros = buckets.get((qt, 0), [])
            ones = buckets.get((qt, 1), [])
            n0 = min(len(zeros), max(2, per_type // 3))
            n1 = min(len(ones), per_type - n0)
            for src, cnt in [(zeros, n0), (ones, n1)]:
                for _ in range(cnt):
                    if src and len(picked) < target_n:
                        x = src.pop()
                        picked.append(x)
                        seen_keys.add(key_of(x))

        leftover = [x for x in pool if key_of(x) not in seen_keys]
        rng.shuffle(leftover)
        while len(picked) < target_n and leftover:
            picked.append(leftover.pop())
        return picked

    sel_main = stratified_pick(main_pool, 70, edge_quota=10)
    sel_bj = stratified_pick(bj_pool, 30, edge_quota=8)
    combined = sel_main + sel_bj
    rng.shuffle(combined)

    out_csv = AUDIT_DIR / "scorer_human_validation_100.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id",
            "benchmark",
            "qid",
            "task_type",
            "question",
            "gold_answer",
            "model_output",
            "strict_v3_ulp_pred",
            "human_label_blank",
        ])
        for idx, x in enumerate(combined, 1):
            r = x["rec"]
            bb_short = "DeepSeek" if x["bb"].startswith("deepseek") else "Qwen"
            m_short = {"B3_Hybrid_BM25_Dense": "B3", "B8_Flat_BM25_Dense_EEMV": "B8", "Ours_EEMV_HippoRAG": "Ours"}[x["method"]]
            model_out = (
                f"[{bb_short} | {m_short}] abstained={bool(r.get('abstained'))} | "
                f"final_number={r.get('final_number')} | final_unit={r.get('final_unit') or ''} | "
                f"reason={r['v3_ulp_reason']}\n{r.get('pred_answer') or ''}"
            )
            writer.writerow([
                f"HV-{idx:03d}",
                x["bench"],
                x["qid"],
                x["qtype"],
                x["question"],
                x["gold_answer"],
                model_out,
                x["pred"],
                "",
            ])

    stats = {
        "total": len(combined),
        "by_benchmark": dict(collections.Counter(x["bench"] for x in combined)),
        "by_backbone": dict(collections.Counter(x["bb"] for x in combined)),
        "by_method": dict(collections.Counter(x["method"] for x in combined)),
        "by_task_type": dict(collections.Counter(x["qtype"] for x in combined)),
        "by_pred": dict(collections.Counter(x["pred"] for x in combined)),
        "edge_or_flip_count": sum(1 for x in combined if x["is_edge"]),
    }
    return stats


def main() -> None:
    main_items, bj_items, main_scored, bj_scored = load_frozen_predictions()
    no_ov = run_non_overlap_audit(main_items, main_scored)
    b8_cmp = run_ours_vs_b8_summary(main_items, bj_items, main_scored, bj_scored)
    hv_stats = export_human_validation_100(main_items, bj_items, main_scored, bj_scored)

    print("=== 1. NON-OVERLAP SUBSET SUMMARY ===")
    print(f"Dev-100 unique chunks={no_ov['dev_unique_gold_passage_ids']} | Non-overlap Test total={no_ov['non_overlap_all_count']} {no_ov['non_overlap_by_type']} | Answerable T1-T4={no_ov['accuracies']['deepseek-v4.1-flash']['Ours_EEMV_HippoRAG']['non_overlap_answerable_T1_T4']['n']}")
    for bb in BACKBONES:
        print(f"-- {bb} --")
        for m in ["B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG", "B3_Top8_7500"]:
            a = no_ov["accuracies"][bb][m]
            print(f"  {m:25s}: All(212)={a['non_overlap_all']['acc_pct']:5.2f}% | AnsT1-4(138)={a['non_overlap_answerable_T1_T4']['acc_pct']:5.2f}% | T1+T2(74)={a['non_overlap_basic_T1_T2']['acc_pct']:5.2f}% | T3+T4(64)={a['non_overlap_complex_T3_T4']['acc_pct']:5.2f}% | T5(74)={a['non_overlap_T5']['acc_pct']:5.2f}%")
    print("Key contrasts:")
    for c in no_ov["paired_contrasts"]:
        if c["contrast"] in ("Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense", "Ours_EEMV_HippoRAG_vs_B8_Flat_BM25_Dense_EEMV"):
            print(f"  {c['backbone']} | {c['subset']:27s} | {c['contrast']:42s}: {c['delta_pp']:+6.2f} pp CI={c['ci95_pp']} p={c['raw_p']:.5f} holm2={c.get('holm_2bb_p')}")

    print("\n=== 2. OURS VS B8 EXPLICIT PAIRED SUMMARY ===")
    for r in b8_cmp["ours_vs_b8_paired_contrasts"]:
        print(f"  {r['benchmark']:11s} | {r['slice']:22s} | {r['backbone']:19s}: Ours={r['ours_acc_pct']:5.2f}% vs B8={r['b8_acc_pct']:5.2f}% | {r['delta_pp']:+6.2f} pp CI={r['ci95_pp']} n10/n01={r['n10_ours_only']}/{r['n01_b8_only']} raw_p={r['raw_mcnemar_p']:.5f} holm8={r.get('table_8test_holm_p')} famB_holm={r.get('manuscript_family_b_holm_p')}")

    print("\n=== 3. HUMAN VALIDATION CSV STATS (scorer_human_validation_100.csv) ===")
    print(json.dumps(hv_stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

