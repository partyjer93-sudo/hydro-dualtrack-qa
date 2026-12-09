# -*- coding: utf-8 -*-
"""Targeted API reruns required by benchmark v2 and isolated ablation fixes."""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from eemv_graph.eval.run_full_experiments import BENCH_DIR, RESULTS_DIR, evaluate_method_on_dataset
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.baselines import BaselineSuite
from eemv_graph.retrieval.closure_and_guard import retrieve_eemv_hipporag
from eemv_graph.retrieval.tm_ppr import TMPPREngine


def _save(path: pathlib.Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _merge_record_file(path: pathlib.Path, records: dict[str, list[dict[str, Any]]], single_method: str | None = None) -> dict[str, list[dict[str, Any]]]:
    if not path.exists():
        return records
    existing = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(existing, list):
        if single_method is None:
            raise ValueError(f"single_method required for row-list file: {path}")
        existing = {single_method: existing}
    merged: dict[str, list[dict[str, Any]]] = {}
    for method, rows in existing.items():
        replacements = {r["qid"]: r for r in records.get(method, [])}
        old_qids = {r["qid"] for r in rows}
        merged[method] = [replacements.get(r["qid"], r) for r in rows]
        merged[method].extend(r for r in records.get(method, []) if r["qid"] not in old_qids)
    for method, rows in records.items():
        if method not in merged:
            merged[method] = rows
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", nargs="+", required=True, choices=("main_fixes", "b4_fixed", "atomic_isolated", "ablation_fixes", "sensitivity_fixes"))
    ap.add_argument("--only-qids", nargs="*", default=None)
    args = ap.parse_args()
    items = [json.loads(line) for line in (BENCH_DIR / "test_400_v2.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    qc = json.loads((BENCH_DIR / "benchmark_qc_diff.json").read_text(encoding="utf-8"))
    changed_qids = set(qc.get("requires_rerun_qids", []))
    if args.only_qids is not None:
        unknown = set(args.only_qids) - changed_qids
        if unknown:
            raise ValueError(f"Qids not marked for rerun: {sorted(unknown)}")
        changed_qids = set(args.only_qids)
    changed = [it for it in items if it["qid"] in changed_qids]
    locked = json.loads((RESULTS_DIR / "dev_100_tuning.json").read_text(encoding="utf-8"))
    alpha, beta = locked["locked_alpha"], locked["locked_beta"]
    engine = TMPPREngine()
    baselines = BaselineSuite(engine)
    llm = CachedLLMClient()
    embedding_api_calls = 0
    _embed_texts = llm.embed_texts

    def counted_embed_texts(*args: Any, **kwargs: Any) -> list[list[float]]:
        nonlocal embedding_api_calls
        embedding_api_calls += 1
        return _embed_texts(*args, **kwargs)

    llm.embed_texts = counted_embed_texts
    engine.embedder._llm = llm
    baselines._llm = llm

    methods = {
        "B1_Zero_Shot": lambda q: baselines.retrieve_zero_shot(q),
        "B2_Naive_Dense_RAG": lambda q: baselines.retrieve_naive_dense(q, top_k=5),
        "B3_Hybrid_BM25_Dense": lambda q: baselines.retrieve_hybrid_bm25_dense(q, top_k=5),
        "B4_LightRAG": lambda q: baselines.retrieve_lightrag(q, top_k_passages=4),
        "B5_Vanilla_HippoRAG2": lambda q: baselines.retrieve_vanilla_hipporag2(q, top_k_passages=5),
        "B6_EEMV_Baseline": lambda q: baselines.retrieve_eemv_legacy(q, top_k_events=15),
        "Ours_EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta),
    }
    audit_path = RESULTS_DIR / "targeted_api_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

    for mode in args.mode:
        before = dict(llm.stats)
        embedding_calls_before = embedding_api_calls
        if mode == "main_fixes":
            for backbone in ("deepseek-v4.1-flash", "qwen3.7-flash"):
                records: dict[str, list[dict[str, Any]]] = {}
                for name, fn in methods.items():
                    if name == "B4_LightRAG":
                        continue
                    _, rows = evaluate_method_on_dataset(name, fn, changed, llm, backbone)
                    records[name] = rows
                _save(RESULTS_DIR / f"targeted_main_fixes_{backbone}.json", _merge_record_file(RESULTS_DIR / f"targeted_main_fixes_{backbone}.json", records))
        elif mode == "b4_fixed":
            rerun_items = changed if args.only_qids is not None else items
            for backbone in ("deepseek-v4.1-flash", "qwen3.7-flash"):
                summary, rows = evaluate_method_on_dataset("B4_LightRAG", methods["B4_LightRAG"], rerun_items, llm, backbone)
                path = RESULTS_DIR / f"test_400_v2_b4_details_{backbone}.json"
                records = _merge_record_file(path, {"B4_LightRAG": rows}, "B4_LightRAG")
                _save(path, records["B4_LightRAG"])
                _save(RESULTS_DIR / f"test_400_v2_b4_summary_{backbone}.json", summary)
        elif mode == "atomic_isolated":
            fn = lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_atomic_closure=False)
            rerun_items = changed if args.only_qids is not None else items
            summary, rows = evaluate_method_on_dataset("wo_Atomic_Closure_Guard_Kept", fn, rerun_items, llm, "deepseek-v4.1-flash")
            path = RESULTS_DIR / "test_400_v2_atomic_isolated_details.json"
            records = _merge_record_file(path, {"wo_Atomic_Closure_Guard_Kept": rows}, "wo_Atomic_Closure_Guard_Kept")
            _save(path, records["wo_Atomic_Closure_Guard_Kept"])
            _save(RESULTS_DIR / "test_400_v2_atomic_isolated_summary.json", summary)
        elif mode == "ablation_fixes":
            variants = {
                "Full_EEMV_HippoRAG": methods["Ours_EEMV_HippoRAG"],
                "wo_Passage_Nodes": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_passage_nodes=False),
                "wo_Temporal_Weight": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=0.0),
                "wo_Aggregation_Guard": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_aggregation_guard=False),
                "wo_Synonym_and_Weak": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_synonym_and_weak=False),
            }
            records = {}
            for name, fn in variants.items():
                _, rows = evaluate_method_on_dataset(name, fn, changed, llm, "deepseek-v4.1-flash")
                records[name] = rows
            _save(RESULTS_DIR / "targeted_ablation_fixes.json", _merge_record_file(RESULTS_DIR / "targeted_ablation_fixes.json", records))
        else:
            configs: list[tuple[str, dict[str, Any]]] = []
            configs.extend((f"Sens_alpha_{a}", {"alpha": a}) for a in (0.1, 0.3, 0.5, 0.7))
            configs.extend((f"Sens_beta_{b}", {"beta": b}) for b in (0.0, 0.5, 1.0, 1.5, 2.5))
            configs.extend((f"Sens_topK_{k}", {"top_k_passages": k, "max_context_chars": min(7500, 1300 + k * 900)}) for k in (2, 3, 4, 6, 8))
            records = {}
            for name, kwargs in configs:
                def fn(q: str, kw: dict[str, Any] = kwargs) -> dict[str, Any]:
                    return retrieve_eemv_hipporag(engine, q, **{"alpha": alpha, "beta": beta, **kw})
                _, rows = evaluate_method_on_dataset(name, fn, changed, llm, "deepseek-v4.1-flash")
                records[name] = rows
            _save(RESULTS_DIR / "targeted_sensitivity_fixes.json", _merge_record_file(RESULTS_DIR / "targeted_sensitivity_fixes.json", records))
        entry = {
            "changed_qids": sorted(changed_qids),
            "n_changed": len(changed),
            "cache_hits": llm.stats["cache_hits"] - before["cache_hits"],
            "api_calls": llm.stats["api_calls"] - before["api_calls"],
            "input_tokens": llm.stats["input_tokens"] - before["input_tokens"],
            "output_tokens": llm.stats["output_tokens"] - before["output_tokens"],
            "embedding_api_calls": embedding_api_calls - embedding_calls_before,
        }
        previous = audit.get(mode)
        if previous:
            runs = previous.get("runs", [previous]) if isinstance(previous, dict) else previous
            audit[mode] = {
                "runs": runs + [entry],
                "totals": {key: sum(run[key] for run in runs + [entry]) for key in ("cache_hits", "api_calls", "input_tokens", "output_tokens", "embedding_api_calls")},
            }
        else:
            audit[mode] = entry
        _save(audit_path, audit)
        print("TARGETED_MODE_DONE", mode, entry, flush=True)


if __name__ == "__main__":
    main()
