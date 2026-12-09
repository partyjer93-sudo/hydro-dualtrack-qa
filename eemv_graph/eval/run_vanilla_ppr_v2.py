# -*- coding: utf-8 -*-
"""Run the Route-A B7 control: EEMV-Passage graph + all-edge-uniform vanilla PPR."""
from __future__ import annotations

import argparse
import json
import pathlib
import sqlite3
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))

from eemv_graph.eval.qa_scorer import retrieval_metrics
from eemv_graph.eval.run_full_experiments import evaluate_method_on_dataset, prewarm_query_embeddings
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.baselines import BaselineSuite
from eemv_graph.retrieval.tm_ppr import EMB_MODEL, TMPPREngine

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmark" / "test_400_v2.jsonl"
RESULTS = pathlib.Path(__file__).resolve().parent / "results"
METHOD = "B7_EEMV_Vanilla_PPR"
BACKBONES = ("deepseek-v4.1-flash", "qwen3.7-flash")
DEFINITION = {
    "method": METHOD,
    "graph": "frozen EEMV-Passage heterogeneous graph",
    "seed": "same query analyzer and multi-anchor seed vector as Ours",
    "transition": "column-normalized all-edge-equal random walk; no edge priors, temporal gate, or target semantic modulation",
    "damping_alpha": 0.5,
    "readout": "same 0.60 normalized PPR passage/event mass + 0.40 normalized dense passage score as Ours",
    "top_k_passages": 5,
    "max_context_chars": 4500,
    "atomic_closure": False,
    "aggregation_guard": False,
    "purpose": "Separate graph construction from the TM-PPR + closure + guard system; not a single-variable transition-only ablation.",
}


def verify_embedding_cache(items: list[dict[str, Any]]) -> None:
    db = ROOT / "cache" / "emb_cache.sqlite"
    conn = sqlite3.connect(str(db))
    missing = []
    for item in items:
        text = item["question"].strip() or "空"
        if not conn.execute(
            "SELECT 1 FROM emb_cache WHERE text_key = ? AND model = ?", (text, EMB_MODEL)
        ).fetchone():
            missing.append(item["qid"])
    conn.close()
    if missing:
        raise RuntimeError(f"Embedding cache miss; refusing implicit API calls: {missing[:20]}")


def retrieval_only_audit(engine: TMPPREngine, baselines: BaselineSuite, items: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [it for it in items if it["question_type"] in {"T1_single_hop", "T2_static", "T3_multihop", "T4_aggregation"}]
    r5, r10, ndcg = [], [], []
    for item in answerable:
        out = baselines.retrieve_eemv_vanilla_ppr(item["question"])
        metric = retrieval_metrics(out["ranked_passage_ids"], item.get("gold_passage_ids") or [])
        r5.append(metric["recall_at_5"])
        r10.append(metric["recall_at_10"])
        ndcg.append(metric["ndcg_at_10"])
    return {
        "n_answerable": len(answerable),
        "recall_at_5": round(sum(r5) / len(r5), 4),
        "recall_at_10": round(sum(r10) / len(r10), 4),
        "ndcg_at_10": round(sum(ndcg) / len(ndcg), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output-prefix", default="test_400_v2_b7")
    args = parser.parse_args()
    items = [json.loads(line) for line in BENCH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        items = items[:args.limit]
    verify_embedding_cache(items)
    engine = TMPPREngine()
    baselines = BaselineSuite(engine)
    llm = CachedLLMClient()
    prewarm_query_embeddings(engine, items, llm)
    retrieval_audit = retrieval_only_audit(engine, baselines, items)
    run_audit: dict[str, Any] = {
        "definition": DEFINITION,
        "benchmark": "benchmark/test_400_v2.jsonl",
        "n_items": len(items),
        "retrieval_test_320_audit": retrieval_audit,
        "embedding_cache_misses": 0,
        "runs": [],
    }
    for backbone in BACKBONES:
        before = dict(llm.stats)
        summary, records = evaluate_method_on_dataset(
            METHOD,
            lambda q: baselines.retrieve_eemv_vanilla_ppr(q, top_k_passages=5),
            items,
            llm,
            backbone,
            workers=16,
        )
        (RESULTS / f"{args.output_prefix}_details_{backbone}.json").write_text(
            json.dumps(records, ensure_ascii=False), encoding="utf-8"
        )
        (RESULTS / f"{args.output_prefix}_summary_{backbone}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        run_audit["runs"].append({
            "backbone": backbone,
            "cache_hits": llm.stats["cache_hits"] - before["cache_hits"],
            "api_calls": llm.stats["api_calls"] - before["api_calls"],
            "input_tokens": llm.stats["input_tokens"] - before["input_tokens"],
            "output_tokens": llm.stats["output_tokens"] - before["output_tokens"],
        })
        (RESULTS / f"{args.output_prefix}_api_audit.json").write_text(
            json.dumps(run_audit, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(json.dumps(run_audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
