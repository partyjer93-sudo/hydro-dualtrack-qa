# -*- coding: utf-8 -*-
"""Cluster-robust sensitivity audit for supp_v4 claims (zero API calls).

A. 200-fact human audit: facts are nested in 10 passages -> passage-cluster bootstrap,
   per-passage paired deltas, sign test across passages, leave-one-passage-out.
B. Test-400 key contrasts: questions sharing a primary gold passage are correlated ->
   passage-cluster bootstrap for T3+T4 contrasts (T5 excluded: no gold passage).
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np
import openpyxl
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RES = ROOT / "eemv_graph" / "eval" / "results"
SUPP = RES / "supp_v4"
XLSX = SUPP / "representation_audit" / "supp_v4_representation_audit.xlsx"
OUT = SUPP / "cluster_robust_audit.json"
N_BOOT, SEED = 5000, 20261130


def cluster_boot(diff: np.ndarray, clusters: list[str]) -> dict:
    ids = sorted(set(clusters))
    idx = {c: np.array([i for i, x in enumerate(clusters) if x == c]) for c in ids}
    rng = np.random.default_rng(SEED)
    draws = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pick = rng.choice(ids, size=len(ids), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        draws[b] = diff[sel].mean()
    return {
        "n_items": len(diff), "n_clusters": len(ids), "delta": round(float(diff.mean()), 4),
        "cluster_ci95": [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)],
        "share_boot_le_0": round(float((draws <= 0).mean()), 4),
    }


def item_boot(diff: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    d = diff[rng.integers(0, len(diff), size=(N_BOOT, len(diff)))].mean(axis=1)
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def audit_human() -> dict:
    ws = openpyxl.load_workbook(XLSX, data_only=True)["02_Human_Audit_Sheet"]
    rows = list(ws.iter_rows(values_only=True))
    h = {str(k): i for i, k in enumerate(rows[0])}
    recs = [r for r in rows[1:] if str(r[h["human_is_valid_quant_fact"]]).strip() in {"1", "1.0"}]
    pids = [r[h["passage_id"]] for r in recs]
    out = {"n_facts": len(recs), "n_passages": len(set(pids)),
           "is_table_row_count": sum(int(r[h["is_table_row"]] or 0) for r in recs),
           "facts_per_passage": dict(collections.Counter(pids)), "dims": {}}
    for d in ("entity", "time", "caliber", "val_unit", "complete"):
        e = np.array([int(r[h[f"human_eemv_{d}"]]) for r in recs], float)
        o = np.array([int(r[h[f"human_oie_{d}"]]) for r in recs], float)
        diff = e - o
        res = cluster_boot(diff, pids)
        res["item_ci95"] = item_boot(diff)
        per_p = {p: round(float(diff[[i for i, x in enumerate(pids) if x == p]].mean()), 4) for p in sorted(set(pids))}
        pos = sum(v > 0 for v in per_p.values()); neg = sum(v < 0 for v in per_p.values())
        res["per_passage_delta"] = per_p
        res["passage_sign_test"] = {"pos": pos, "neg": neg, "ties": len(per_p) - pos - neg,
                                    "p": round(float(binomtest(pos, pos + neg, 0.5).pvalue), 6) if pos + neg else 1.0}
        loo = [float(np.delete(diff, [i for i, x in enumerate(pids) if x == p]).mean()) for p in sorted(set(pids))]
        res["leave_one_passage_out_range"] = [round(min(loo), 4), round(max(loo), 4)]
        out["dims"][d] = res
    return out


def audit_test400() -> dict:
    items = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "eemv_graph/benchmark/test_400_v3.jsonl", encoding="utf-8")}
    det = {bb: json.loads((RES / f"test_400_v3_details_{bb}.json").read_text(encoding="utf-8"))
           for bb in ("deepseek-v4.1-flash", "qwen3.7-flash")}

    def rows(bb, name):
        if name in det[bb]:
            return {r["qid"]: int(r["strict_correct"]) for r in det[bb][name]}
        return {r["qid"]: int(r["strict_correct"]) for r in json.loads((SUPP / f"details_{bb}_{name}.json").read_text(encoding="utf-8"))}

    pairs = [("Ours_EEMV_HippoRAG", "B3_Hybrid_BM25_Dense"), ("B8_Flat_BM25_Dense_EEMV", "B3_Hybrid_BM25_Dense"),
             ("Ours_EEMV_HippoRAG", "B8_Flat_BM25_Dense_EEMV"), ("Ours_EEMV_HippoRAG", "F2x2_C_TMPPR_PassagesOnly"),
             ("F2x2_B_VanillaPPR_Inject", "B7_EEMV_Vanilla_PPR"), ("Router_3Branch_AutoBeta0", "B3_Hybrid_BM25_Dense")]
    out = {}
    for bb in det:
        out[bb] = {}
        for a, b in pairs:
            ra, rb = rows(bb, a), rows(bb, b)
            for label, types in (("T3T4", {"T3_multihop", "T4_aggregation"}), ("T1toT4", {"T1_single_hop", "T2_static", "T3_multihop", "T4_aggregation"})):
                qids = [q for q in items if items[q]["question_type"] in types]
                diff = np.array([ra[q] - rb[q] for q in qids], float)
                cl = [(items[q].get("gold_passage_ids") or ["NA"])[0] for q in qids]
                res = cluster_boot(diff, cl)
                res["item_ci95"] = item_boot(diff)
                out[bb][f"{a}__vs__{b}__{label}"] = res
    return out


def main() -> None:
    report = {"human_200": audit_human(), "test400_passage_cluster": audit_test400()}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hu = report["human_200"]
    print(f"Human audit: {hu['n_facts']} facts / {hu['n_passages']} passages, table rows={hu['is_table_row_count']}")
    print("facts per passage:", hu["facts_per_passage"])
    for d, r in hu["dims"].items():
        print(f"  {d:9s} delta={r['delta']:+.4f} itemCI={r['item_ci95']} clusterCI={r['cluster_ci95']} "
              f"sign={r['passage_sign_test']} LOO={r['leave_one_passage_out_range']}")
    for bb, d in report["test400_passage_cluster"].items():
        print(f"--- {bb} ---")
        for k, r in d.items():
            print(f"  {k:70s} d={r['delta']:+.4f} itemCI={r['item_ci95']} clusterCI={r['cluster_ci95']} (k={r['n_clusters']})")


if __name__ == "__main__":
    main()

