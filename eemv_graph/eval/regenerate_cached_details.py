# -*- coding: utf-8 -*-
"""Regenerate detailed experiment records strictly from existing LLM and embedding caches."""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from eemv_graph.eval.run_full_experiments import (
    BENCH_DIR,
    RESULTS_DIR,
    evaluate_method_on_dataset,
    prewarm_query_embeddings,
)
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.baselines import BaselineSuite
from eemv_graph.retrieval.closure_and_guard import retrieve_eemv_hipporag
from eemv_graph.retrieval.tm_ppr import TMPPREngine


def _offline_client() -> CachedLLMClient:
    client = CachedLLMClient()
    def fail(**kwargs: Any) -> Any:
        raise RuntimeError(f"OFFLINE_CACHE_MISS: {kwargs.get('model', 'embedding')}")
    client._create = fail
    client.embed_texts = fail
    return client


def _save(path: pathlib.Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("main", "ablation_cached", "sensitivity"), required=True)
    ap.add_argument("--benchmark", default="test_400.jsonl")
    args = ap.parse_args()
    items = [json.loads(line) for line in (BENCH_DIR / args.benchmark).read_text(encoding="utf-8").splitlines() if line.strip()]
    locked = json.loads((RESULTS_DIR / "dev_100_tuning.json").read_text(encoding="utf-8"))
    alpha, beta = locked["locked_alpha"], locked["locked_beta"]
    engine = TMPPREngine()
    baselines = BaselineSuite(engine)
    llm = _offline_client()
    baselines._llm = llm
    prewarm_query_embeddings(engine, items, llm)

    if args.phase == "main":
        methods = {
            "B1_Zero_Shot": lambda q: baselines.retrieve_zero_shot(q),
            "B2_Naive_Dense_RAG": lambda q: baselines.retrieve_naive_dense(q, top_k=5),
            "B3_Hybrid_BM25_Dense": lambda q: baselines.retrieve_hybrid_bm25_dense(q, top_k=5),
            "B4_LightRAG": lambda q: baselines.retrieve_lightrag(q, top_k_passages=4),
            "B5_Vanilla_HippoRAG2": lambda q: baselines.retrieve_vanilla_hipporag2(q, top_k_passages=5),
            "B6_EEMV_Baseline": lambda q: baselines.retrieve_eemv_legacy(q, top_k_events=15),
            "Ours_EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta),
        }
        for backbone in ("deepseek-v4.1-flash", "qwen3.7-flash"):
            records: dict[str, list[dict[str, Any]]] = {}
            summaries: dict[str, Any] = {}
            legacy_details = json.loads((RESULTS_DIR / f"test_400_details_{backbone}.json").read_text(encoding="utf-8"))
            for name, fn in methods.items():
                if name == "B4_LightRAG":
                    records[name] = legacy_details[name]
                    print(f"[{backbone} | {name}] reused legacy details; structured fields unavailable", flush=True)
                    continue
                summary, rows = evaluate_method_on_dataset(name, fn, items, llm, backbone)
                records[name], summaries[name] = rows, summary
            summaries["B4_LightRAG"] = json.loads((RESULTS_DIR / "test_400_main_table.json").read_text(encoding="utf-8"))[backbone]["summaries"]["B4_LightRAG"]
            _save(RESULTS_DIR / f"test_400_cached_v1_details_{backbone}.json", records)
            _save(RESULTS_DIR / f"test_400_cached_v1_summaries_{backbone}.json", summaries)
    elif args.phase == "ablation_cached":
        variants = {
            "Full_EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta),
            "wo_Passage_Nodes": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_passage_nodes=False),
            "wo_Temporal_Weight": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=0.0),
            "wo_Aggregation_Guard": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_aggregation_guard=False),
            "wo_Synonym_and_Weak": lambda q: retrieve_eemv_hipporag(engine, q, alpha=alpha, beta=beta, use_synonym_and_weak=False),
        }
        records: dict[str, list[dict[str, Any]]] = {}
        summaries: dict[str, Any] = {}
        for name, fn in variants.items():
            summary, rows = evaluate_method_on_dataset(name, fn, items, llm, "deepseek-v4.1-flash")
            records[name], summaries[name] = rows, summary
        _save(RESULTS_DIR / "test_400_cached_v1_ablation_details.json", records)
        _save(RESULTS_DIR / "test_400_cached_v1_ablation_summaries.json", summaries)
    else:
        records: dict[str, list[dict[str, Any]]] = {}
        summaries: dict[str, Any] = {}
        configs: list[tuple[str, dict[str, Any]]] = []
        configs.extend((f"Sens_alpha_{a}", {"alpha": a}) for a in (0.1, 0.3, 0.5, 0.7))
        configs.extend((f"Sens_beta_{b}", {"beta": b}) for b in (0.0, 0.5, 1.0, 1.5, 2.5))
        configs.extend((f"Sens_topK_{k}", {"top_k_passages": k, "max_context_chars": min(7500, 1300 + k * 900)}) for k in (2, 3, 4, 6, 8))
        for name, kwargs in configs:
            def fn(q: str, kw: dict[str, Any] = kwargs) -> dict[str, Any]:
                params = {"alpha": alpha, "beta": beta, **kw}
                return retrieve_eemv_hipporag(engine, q, **params)
            summary, rows = evaluate_method_on_dataset(name, fn, items, llm, "deepseek-v4.1-flash")
            records[name], summaries[name] = rows, summary
        _save(RESULTS_DIR / "test_400_cached_v1_sensitivity_details.json", records)
        _save(RESULTS_DIR / "test_400_cached_v1_sensitivity_summaries.json", summaries)

    if llm.stats["api_calls"]:
        raise RuntimeError(f"Offline guard failed: {llm.stats}")
    print("CACHE_ONLY_OK", llm.stats)


if __name__ == "__main__":
    main()
