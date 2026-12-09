# -*- coding: utf-8 -*-
"""Offline Dev-only weak/synonym-edge case audit; never uses Test-400."""
from __future__ import annotations

import json
import pathlib
from typing import Any

from eemv_graph.eval.qa_scorer import retrieval_metrics
from eemv_graph.retrieval.closure_and_guard import retrieve_eemv_hipporag
from eemv_graph.retrieval.tm_ppr import TMPPREngine

BENCH_DIR = pathlib.Path(__file__).resolve().parent.parent / "benchmark"
RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"


def main() -> None:
    items = [json.loads(line) for line in (BENCH_DIR / "dev_100.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    locked = json.loads((RESULTS_DIR / "dev_100_tuning.json").read_text(encoding="utf-8"))
    engine = TMPPREngine()

    def offline(**kwargs: Any) -> Any:
        raise RuntimeError(f"OFFLINE_CACHE_MISS: {kwargs.get('model', 'embedding')}")

    engine.embedder._llm = type("Offline", (), {"embed_texts": offline})()
    cases = []
    unchanged = []
    for item in items:
        if not item.get("gold_passage_ids"):
            continue
        full = retrieve_eemv_hipporag(engine, item["question"], alpha=locked["locked_alpha"], beta=locked["locked_beta"], use_synonym_and_weak=True)
        removed = retrieve_eemv_hipporag(engine, item["question"], alpha=locked["locked_alpha"], beta=locked["locked_beta"], use_synonym_and_weak=False)
        fm = retrieval_metrics(full["ranked_passage_ids"], item["gold_passage_ids"])
        rm = retrieval_metrics(removed["ranked_passage_ids"], item["gold_passage_ids"])
        delta = fm["ndcg_at_10"] - rm["ndcg_at_10"]
        case = {
            "qid": item["qid"], "question_type": item["question_type"], "question": item["question"],
            "gold_passage_ids": item["gold_passage_ids"], "delta_ndcg10": round(delta, 4),
            "delta_recall5": round(fm["recall_at_5"] - rm["recall_at_5"], 4),
            "full_top10": full["ranked_passage_ids"][:10], "removed_top10": removed["ranked_passage_ids"][:10],
            "full_selected": full["selected_passage_ids"], "removed_selected": removed["selected_passage_ids"],
            "interpretation": "retrieval_benefit" if delta > 0 else "retrieval_regression",
        }
        if abs(delta) > 1e-9 or fm["recall_at_5"] != rm["recall_at_5"]:
            cases.append(case)
        elif abs(delta) <= 1e-9:
            unchanged.append({**case, "interpretation": "no_observed_metric_change"})
    gains = sorted((c for c in cases if c["delta_ndcg10"] > 0), key=lambda c: -c["delta_ndcg10"])[:5]
    losses = sorted((c for c in cases if c["delta_ndcg10"] < 0), key=lambda c: c["delta_ndcg10"])[:5]
    selected = gains + losses
    for qtype, quota in (("T1_single_hop", 3), ("T2_static", 2), ("T3_multihop", 2), ("T4_aggregation", 2)):
        selected.extend([c for c in unchanged if c["question_type"] == qtype][:quota])
    selected = selected[:10]
    out = {
        "split": "dev_100_only", "api_calls": 0,
        "selection": "all observed metric-changing cases (up to 5 gains and 5 regressions), then stratified unchanged cases to reach 10",
        "n_changed_cases": len(cases), "n_selected": len(selected),
        "n_unchanged_sampled": sum(c["interpretation"] == "no_observed_metric_change" for c in selected),
        "caveat": "PPR output is not path-attributed; cases show rank effects, not proof that a specific weak edge caused the change.",
        "cases": selected,
    }
    (RESULTS_DIR / "dev_weak_edge_cases.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("changed", len(cases), "selected", len(selected), "gains", len(gains), "losses", len(losses))


if __name__ == "__main__":
    main()
