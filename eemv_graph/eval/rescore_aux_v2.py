# -*- coding: utf-8 -*-
"""Offline v2 rescoring for ablations and parameter sensitivity."""
from __future__ import annotations

import json
import pathlib
from typing import Any

from eemv_graph.eval.rescore_v2 import rescore_records, summarize_scored
from eemv_graph.eval.run_full_experiments import BENCH_DIR, RESULTS_DIR, paired_stats


def _load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: pathlib.Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _merge(base: dict[str, list[dict[str, Any]]], fixes: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    out = {}
    for method, rows in base.items():
        replacements = {r["qid"]: r for r in fixes.get(method, [])}
        out[method] = [replacements.get(r["qid"], r) for r in rows]
    return out


def main() -> None:
    items = [json.loads(line) for line in (BENCH_DIR / "test_400_v2.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    qc = _load(BENCH_DIR / "benchmark_qc_diff.json")
    pending_qids = set(qc.get("requires_rerun_qids", []))

    abl_base = _load(RESULTS_DIR / "test_400_cached_v1_ablation_details.json")
    abl_fix_path = RESULTS_DIR / "targeted_ablation_fixes.json"
    if abl_fix_path.exists():
        abl_base = _merge(abl_base, _load(abl_fix_path))
    atomic_path = RESULTS_DIR / "test_400_v2_atomic_isolated_details.json"
    if atomic_path.exists():
        abl_base["wo_Atomic_Closure_Guard_Kept"] = _load(atomic_path)
    complete = abl_fix_path.exists() and atomic_path.exists()
    abl_scored: dict[str, list[dict[str, Any]]] = {}
    abl_summaries: dict[str, Any] = {}
    legacy_abl = _load(RESULTS_DIR / "test_400_ablations.json")["summaries"]
    for method, rows in abl_base.items():
        scored, pending = rescore_records(items, rows, set() if complete else pending_qids)
        abl_scored[method] = scored
        abl_summaries[method] = summarize_scored(scored, legacy_abl.get(method))
        abl_summaries[method]["method"] = method
        abl_summaries[method]["pending_qids"] = [p["qid"] for p in pending]
    full = abl_scored["Full_EEMV_HippoRAG"]
    full_by_qid = {r["qid"]: r for r in full}
    full_types = [r["question_type"] for r in full]
    sig: dict[str, Any] = {}
    for method, rows in abl_scored.items():
        if method == "Full_EEMV_HippoRAG":
            continue
        rows_by_qid = {r["qid"]: r for r in rows}
        if set(rows_by_qid) != set(full_by_qid):
            raise ValueError(f"Unpaired qids in Full vs {method}: {len(full_by_qid)} vs {len(rows_by_qid)}")
        aligned = [rows_by_qid[r["qid"]] for r in full]
        sig[f"Full_vs_{method}"] = {
            "strict": paired_stats([r["strict_correct"] for r in full], [r["strict_correct"] for r in aligned], full_types),
            "relaxed": paired_stats([r["relaxed_correct"] for r in full], [r["relaxed_correct"] for r in aligned], full_types),
        }
    _save(RESULTS_DIR / "test_400_v2_ablations.json", {"summaries": abl_summaries, "significance_vs_full": sig, "complete": complete})
    _save(RESULTS_DIR / "test_400_v2_ablation_details.json", abl_scored)

    sens_base = _load(RESULTS_DIR / "test_400_cached_v1_sensitivity_details.json")
    sens_fix_path = RESULTS_DIR / "targeted_sensitivity_fixes.json"
    if sens_fix_path.exists():
        sens_base = _merge(sens_base, _load(sens_fix_path))
    sens_complete = sens_fix_path.exists()
    sens_legacy = _load(RESULTS_DIR / "test_400_sensitivity.json")
    legacy_by_name = {r["method"]: r for key in ("alpha_sweep", "beta_sweep", "topk_sweep") for r in sens_legacy[key]}
    sens_out: dict[str, Any] = {"complete": sens_complete, "alpha_sweep": [], "beta_sweep": [], "topk_sweep": []}
    sens_details: dict[str, list[dict[str, Any]]] = {}
    for method, rows in sens_base.items():
        scored, pending = rescore_records(items, rows, set() if sens_complete else pending_qids)
        sens_details[method] = scored
        summary = summarize_scored(scored, legacy_by_name.get(method))
        summary["method"] = method
        summary["pending_qids"] = [p["qid"] for p in pending]
        if method.startswith("Sens_alpha_"):
            summary["alpha"] = float(method.rsplit("_", 1)[1])
            sens_out["alpha_sweep"].append(summary)
        elif method.startswith("Sens_beta_"):
            summary["beta"] = float(method.rsplit("_", 1)[1])
            sens_out["beta_sweep"].append(summary)
        else:
            summary["top_k_passages"] = int(method.rsplit("_", 1)[1])
            sens_out["topk_sweep"].append(summary)
    _save(RESULTS_DIR / "test_400_v2_sensitivity.json", sens_out)
    _save(RESULTS_DIR / "test_400_v2_sensitivity_details.json", sens_details)
    print("v2 ablations complete=", complete, "sensitivity complete=", sens_complete)


if __name__ == "__main__":
    main()
