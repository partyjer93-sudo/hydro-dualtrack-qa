# -*- coding: utf-8 -*-
"""Rebuild exact cached prompts, API token usage, and harmonized retrieval CPU time without API calls."""
from __future__ import annotations

import collections
import json
import pathlib
import sqlite3
import statistics
import sys
import time
from typing import Any, Callable

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent))

from eemv_graph.eval.qa_scorer import ABSTAIN_PHRASES, QA_SYSTEM_PROMPT, QA_USER_PROMPT
from eemv_graph.llm_cache import CachedLLMClient, extract_json_robust
from eemv_graph.retrieval.baselines import BaselineSuite
from eemv_graph.retrieval.closure_and_guard import retrieve_eemv_hipporag
from eemv_graph.retrieval.tm_ppr import EMB_MODEL, TMPPREngine

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
BENCH = ROOT / "benchmark" / "test_400_v2.jsonl"
BACKBONES = ("deepseek-v4.1-flash", "qwen3.7-flash")
METHODS = (
    "B1_Zero_Shot", "B2_Naive_Dense_RAG", "B3_Hybrid_BM25_Dense", "B4_LightRAG",
    "B5_Vanilla_HippoRAG2", "B6_EEMV_Baseline", "B7_EEMV_Vanilla_PPR", "Ours_EEMV_HippoRAG",
)
CPU_REPEATS = 5
KW_SYSTEM = "你是 LightRAG 关键词提取器，只输出合法 JSON。"


def load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: pathlib.Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def kw_prompt(query: str) -> str:
    return (
        "请从用户问题中提取用于双层知识图谱检索的关键词，输出严格 JSON：\n"
        '{"low_level_keywords": ["具体实体/指标/年份"], "high_level_keywords": ["宏观主题/流域过程/调度类别"]}\n\n'
        f"问题：{query}"
    )


def cache_row(conn: sqlite3.Connection, key: str, label: str = "") -> tuple[str, int, int]:
    row = conn.execute(
        "SELECT content, input_tokens, output_tokens FROM llm_cache WHERE cache_key = ?", (key,)
    ).fetchone()
    if row is None:
        raise RuntimeError(f"LLM cache miss; refusing API call for {label} key {key}")
    return str(row[0]), int(row[1]), int(row[2])


def parsed_answer(content: str) -> dict[str, Any]:
    parsed = extract_json_robust(content)
    if not isinstance(parsed, dict):
        raise ValueError("Cached QA response is not a JSON object")
    answer = str(parsed.get("answer") or "").strip()
    return {
        "answer": answer,
        "final_number": parsed.get("final_number"),
        "final_unit": str(parsed.get("final_unit") or "").strip(),
        "abstained": bool(parsed.get("abstained", False)) or any(k in answer for k in ABSTAIN_PHRASES),
    }


def same_number(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return str(a) == str(b)


def match_qa_cache(
    conn: sqlite3.Connection,
    key: str,
    backbone: str,
    method: str,
    rec: dict[str, Any],
    label: str,
    context_length_matches: bool,
    prompt_chars: int,
    exact_samples: list[tuple[int, int]],
) -> tuple[tuple[str, int, int], str]:
    row = conn.execute(
        "SELECT content, input_tokens, output_tokens FROM llm_cache WHERE cache_key = ?", (key,)
    ).fetchone()
    if row is not None and context_length_matches:
        cached = parsed_answer(str(row[0]))
        if (
            cached["answer"] == str(rec.get("pred_answer") or "")
            and same_number(cached["final_number"], rec.get("final_number"))
            and cached["final_unit"] == str(rec.get("final_unit") or "")
            and cached["abstained"] == bool(rec.get("abstained"))
        ):
            return (str(row[0]), int(row[1]), int(row[2])), "exact_prompt"
    stage = f"exp_{backbone}_{method}"
    stage_rows = conn.execute(
        "SELECT content, input_tokens, output_tokens FROM llm_cache WHERE model = ? AND stage = ?",
        (backbone, stage),
    ).fetchall()
    all_rows = conn.execute(
        "SELECT content, input_tokens, output_tokens, stage FROM llm_cache WHERE model = ?",
        (backbone,),
    ).fetchall()

    def matching(rows: list[Any]) -> list[tuple[str, int, int]]:
        matched = []
        for candidate in rows:
            cached = parsed_answer(str(candidate[0]))
            if (
                cached["answer"] == str(rec.get("pred_answer") or "")
                and same_number(cached["final_number"], rec.get("final_number"))
                and cached["final_unit"] == str(rec.get("final_unit") or "")
                and cached["abstained"] == bool(rec.get("abstained"))
            ):
                matched.append((str(candidate[0]), int(candidate[1]), int(candidate[2])))
        return matched

    stage_matched = matching(stage_rows)
    all_matched = matching(all_rows)
    candidates = stage_matched or all_matched
    usages = {(in_tok, out_tok) for _, in_tok, out_tok in candidates}
    if len(usages) == 1 and candidates:
        row = candidates[0]
        return (row[0], row[1], row[2]), "stage_answer_fallback" if stage_matched else "answer_usage_fallback"
    if candidates and len(exact_samples) >= 30:
        xs = np.asarray([x for x, _ in exact_samples], dtype=np.float64)
        ys = np.asarray([y for _, y in exact_samples], dtype=np.float64)
        slope, intercept = np.polyfit(xs, ys, 1)
        predicted = float(slope * prompt_chars + intercept)
        distances = [abs(in_tok - predicted) for _, in_tok, _ in candidates]
        best = min(distances)
        best_rows = [row for row, distance in zip(candidates, distances) if abs(distance - best) < 1e-9]
        if len(best_rows) == 1:
            row = best_rows[0]
            return (row[0], row[1], row[2]), "context_length_inferred_fallback"
    raise RuntimeError(
        f"Prompt cache miss and answer fallback has ambiguous token usage for {label}"
    )


def verify_embedding_cache(items: list[dict[str, Any]], keywords: dict[str, tuple[list[str], list[str]]]) -> None:
    conn = sqlite3.connect(str(ROOT / "cache" / "emb_cache.sqlite"))
    texts = {it["question"].strip() or "空" for it in items}
    for low, high in keywords.values():
        texts.add(" ".join(low) if low else "")
        texts.add(" ".join(high) if high else "")
    texts.discard("")
    missing = [text for text in texts if not conn.execute(
        "SELECT 1 FROM emb_cache WHERE text_key = ? AND model = ?", (text, EMB_MODEL)
    ).fetchone()]
    conn.close()
    if missing:
        raise RuntimeError(f"Embedding cache miss; refusing API calls: {missing[:10]}")


def main() -> None:
    items = [json.loads(line) for line in BENCH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(items) != 400:
        raise ValueError("Expected Test-400")
    main_data = load_json(RESULTS / "test_400_v2_main_table.json")
    details = {bb: load_json(RESULTS / f"test_400_v2_details_{bb}.json") for bb in BACKBONES}
    conn = sqlite3.connect(str(ROOT / "cache" / "llm_cache.sqlite"))
    keywords: dict[str, tuple[list[str], list[str]]] = {}
    kw_usage: dict[str, tuple[int, int]] = {}
    for item in items:
        q = item["question"]
        key = CachedLLMClient._make_key("qwen3.7-flash", KW_SYSTEM, kw_prompt(q), True)
        content, in_tok, out_tok = cache_row(conn, key)
        parsed = extract_json_robust(content)
        if not isinstance(parsed, dict):
            raise ValueError(f"Invalid cached LightRAG keywords: {item['qid']}")
        low = [str(x) for x in (parsed.get("low_level_keywords") or []) if str(x).strip()]
        high = [str(x) for x in (parsed.get("high_level_keywords") or []) if str(x).strip()]
        keywords[item["qid"]] = (low, high)
        kw_usage[item["qid"]] = (in_tok, out_tok)
    verify_embedding_cache(items, keywords)
    conn.close()

    engine = TMPPREngine()
    baselines = BaselineSuite(engine)
    retrievers: dict[str, Callable[[str], dict[str, Any]]] = {
        "B1_Zero_Shot": lambda q: baselines.retrieve_zero_shot(q),
        "B2_Naive_Dense_RAG": lambda q: baselines.retrieve_naive_dense(q, top_k=5),
        "B3_Hybrid_BM25_Dense": lambda q: baselines.retrieve_hybrid_bm25_dense(q, top_k=5),
        "B4_LightRAG": lambda q: baselines.retrieve_lightrag_with_keywords(q, *keywords[qid_by_question[q]]),
        "B5_Vanilla_HippoRAG2": lambda q: baselines.retrieve_vanilla_hipporag2(q, top_k_passages=5),
        "B6_EEMV_Baseline": lambda q: baselines.retrieve_eemv_legacy(q, top_k_events=15),
        "B7_EEMV_Vanilla_PPR": lambda q: baselines.retrieve_eemv_vanilla_ppr(q, top_k_passages=5),
        "Ours_EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(engine, q, alpha=0.5, beta=1.5),
    }
    qid_by_question = {it["question"]: it["qid"] for it in items}
    if len(qid_by_question) != len(items):
        raise ValueError("Duplicate question text prevents LightRAG keyword lookup")
    conn = sqlite3.connect(str(ROOT / "cache" / "llm_cache.sqlite"))
    per_qid: dict[str, dict[str, dict[str, Any]]] = {bb: {} for bb in BACKBONES}
    context_matches = 0
    answer_matches = 0
    match_counts: collections.Counter[str] = collections.Counter()
    fallback_rows: list[dict[str, str]] = []
    context_mismatches: list[dict[str, Any]] = []
    exact_samples: dict[str, list[tuple[int, int]]] = {bb: [] for bb in BACKBONES}
    for method in METHODS:
        retrieve = retrievers[method]
        for bb in BACKBONES:
            rec_by_qid = {r["qid"]: r for r in details[bb][method]}
            if set(rec_by_qid) != {it["qid"] for it in items}:
                raise ValueError(f"Detail qid mismatch: {bb} {method}")
            per_qid[bb][method] = {}
        for item in items:
            qid, question = item["qid"], item["question"]
            context = retrieve(question)["context"]
            prompt = QA_USER_PROMPT.format(
                context=context if context.strip() else "（无检索上下文）", question=question
            )
            for bb in BACKBONES:
                rec = next(r for r in details[bb][method] if r["qid"] == qid)
                context_length_matches = len(context) == int(rec["context_chars"])
                if not context_length_matches:
                    context_mismatches.append({
                        "backbone": bb, "method": method, "qid": qid,
                        "reconstructed_chars": len(context), "cached_chars": int(rec["context_chars"]),
                    })
                else:
                    context_matches += 1
                key = CachedLLMClient._make_key(bb, QA_SYSTEM_PROMPT, prompt, True)
                cached_chars = int(rec["context_chars"])
                historical_prompt_chars = len(QA_USER_PROMPT.format(
                    context="X" * cached_chars if cached_chars else "（无检索上下文）", question=question
                ))
                (content, in_tok, out_tok), match_method = match_qa_cache(
                    conn, key, bb, method, rec, f"{bb} {method} {qid}", context_length_matches,
                    historical_prompt_chars, exact_samples[bb],
                )
                if match_method == "exact_prompt":
                    exact_samples[bb].append((len(prompt), in_tok))
                match_counts[match_method] += 1
                if match_method != "exact_prompt":
                    fallback_rows.append({"backbone": bb, "method": method, "qid": qid, "match_method": match_method})
                cached = parsed_answer(content)
                if cached["answer"] != str(rec.get("pred_answer") or ""):
                    raise ValueError(f"Cached answer mismatch {bb} {method} {qid}")
                if not same_number(cached["final_number"], rec.get("final_number")):
                    raise ValueError(f"Cached final_number mismatch {bb} {method} {qid}")
                if cached["final_unit"] != str(rec.get("final_unit") or ""):
                    raise ValueError(f"Cached final_unit mismatch {bb} {method} {qid}")
                if cached["abstained"] != bool(rec.get("abstained")):
                    raise ValueError(f"Cached abstention mismatch {bb} {method} {qid}")
                answer_matches += 1
                if method == "B4_LightRAG":
                    kw_in, kw_out = kw_usage[qid]
                    in_tok += kw_in
                    out_tok += kw_out
                per_qid[bb][method][qid] = {
                    "input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok,
                }
    conn.close()

    cpu_by_method: dict[str, dict[str, float]] = {}
    for method, retrieve in retrievers.items():
        cpu_by_method[method] = {}
        for item in items:
            samples = []
            for _ in range(CPU_REPEATS):
                t0 = time.perf_counter()
                retrieve(item["question"])
                samples.append((time.perf_counter() - t0) * 1000.0)
            cpu_by_method[method][item["qid"]] = statistics.median(samples)

    efficiency: dict[str, Any] = {
        "generated_date": "2026-11-24",
        "status": "PASS",
        "api_calls": 0,
        "unresolved_llm_cache_misses": 0,
        "exact_prompt_cache_misses": len(fallback_rows),
        "embedding_cache_misses": 0,
        "context_reconstructions_verified": context_matches,
        "cached_answers_verified": answer_matches,
        "token_match_method_counts": dict(match_counts),
        "token_match_fallbacks": fallback_rows,
        "context_length_mismatches": context_mismatches,
        "token_match_caveat": "Exact prompt hash plus answer verification is preferred. Unique stage/answer or answer/token-usage fallbacks are used when original prompts cannot be reconstructed byte-for-byte. Rare ambiguous cases use a per-backbone linear input-token vs prompt-character model fitted only on exact matches; all non-exact rows are listed.",
        "token_scope": "Stored API usage for each logical QA request; B4 also includes cached Qwen dual-level keyword extraction. Shared prompts may be cache hits in a rerun and are not additional billed calls.",
        "cpu_scope": "Wall-clock retrieval including cached embedding lookup, graph/lexical scoring, PPR, readout, closure/guard and context packing; excludes all LLM generation and B4 keyword extraction.",
        "cpu_repeats_per_item": CPU_REPEATS,
        "cpu_aggregation": "mean across 400 per-item medians; p50/p95 across per-item medians",
        "backbones": {},
    }
    for bb in BACKBONES:
        efficiency["backbones"][bb] = {}
        for method in METHODS:
            rows = list(per_qid[bb][method].values())
            cpu_vals = list(cpu_by_method[method].values())
            summary = {
                "n": len(rows),
                "avg_input_tokens": round(sum(r["input_tokens"] for r in rows) / len(rows), 2),
                "avg_output_tokens": round(sum(r["output_tokens"] for r in rows) / len(rows), 2),
                "avg_total_tokens": round(sum(r["total_tokens"] for r in rows) / len(rows), 2),
                "avg_retrieval_cpu_ms": round(sum(cpu_vals) / len(cpu_vals), 3),
                "retrieval_cpu_p50_ms": round(statistics.median(cpu_vals), 3),
                "retrieval_cpu_p95_ms": round(sorted(cpu_vals)[int(0.95 * (len(cpu_vals) - 1))], 3),
            }
            efficiency["backbones"][bb][method] = summary
            main_summary = main_data["backbones"][bb]["summaries"][method]
            main_summary.update(summary)
            main_summary["token_source"] = "sqlite_api_usage_cache"
            main_summary["cpu_timing_scope"] = efficiency["cpu_scope"]
            for rec in details[bb][method]:
                qid = rec["qid"]
                rec["retrieval_cpu_ms"] = round(cpu_by_method[method][qid], 3)
                rec.update(per_qid[bb][method][qid])
    save_json(RESULTS / "route_a_efficiency.json", efficiency)
    save_json(RESULTS / "route_a_efficiency_details.json", per_qid)
    save_json(RESULTS / "test_400_v2_main_table.json", main_data)
    for bb in BACKBONES:
        save_json(RESULTS / f"test_400_v2_details_{bb}.json", details[bb])
    print(json.dumps({
        "status": "PASS", "api_calls": 0,
        "context_reconstructions_verified": context_matches,
        "cached_answers_verified": answer_matches,
        "deepseek": efficiency["backbones"]["deepseek-v4.1-flash"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
