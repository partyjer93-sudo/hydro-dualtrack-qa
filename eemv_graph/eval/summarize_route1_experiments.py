# -*- coding: utf-8 -*-
"""Zero-API consolidated summary & statistical audit for Route 1 Experiments A & B.

Reads:
  - external_beijing/results/beijing_full_context_results.json (Exp A: 3 models x 100)
  - eval/results/v4_3_audit/kimi_third_family_full.json (Exp B: kimi x 500 x 3 configs)
  - Frozen DeepSeek / Qwen Main-400 & Beijing-100 detail records
Writes:
  - eval/results/v4_3_audit/route1_full_experiments_summary.json
  - eval/results/v4_3_audit/route1_experiments_report.md
"""
from __future__ import annotations

import collections
import json
import pathlib
import sqlite3
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eemv_graph.eval.run_full_experiments import paired_stats
from eemv_graph.eval.strict_v3_ulp_scorer import score_item_v3_ulp

EEMV_DIR = ROOT / "eemv_graph"
AUDIT_DIR = EEMV_DIR / "eval" / "results" / "v4_3_audit"
BJ_DIR = EEMV_DIR / "external_beijing"


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    m = len(p_values)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[idx]))
        adjusted[idx] = running
    return adjusted


def _paired(
    recs_a: dict[str, dict[str, Any]],
    recs_b: dict[str, dict[str, Any]],
    items: list[dict[str, Any]],
    score_key: str = "strict_correct",
) -> dict[str, Any]:
    qids = [it["qid"] for it in items]
    a = [int(recs_a[q][score_key]) for q in qids]
    b = [int(recs_b[q][score_key]) for q in qids]
    qt = [it["question_type"] for it in items]
    st = paired_stats(a, b, qt, n_boot=5000, seed=20261124)
    return {
        "n": len(qids),
        "a_acc_pct": round(sum(a) / len(a) * 100.0, 2),
        "b_acc_pct": round(sum(b) / len(b) * 100.0, 2),
        "delta_pp": round(st["delta_acc"] * 100.0, 2),
        "ci95_pp": [round(st["ci95"][0] * 100.0, 2), round(st["ci95"][1] * 100.0, 2)],
        "n10": st["n10_ours_only"],
        "n01": st["n01_base_only"],
        "raw_p": st["mcnemar_p"],
        "cohens_g": st["cohens_g"],
    }


def main() -> None:
    main_items = load_jsonl(EEMV_DIR / "benchmark" / "test_400_v3.jsonl")
    dev_items = load_jsonl(EEMV_DIR / "benchmark" / "dev_100_v3.jsonl")
    bj_items = load_jsonl(BJ_DIR / "benchmark" / "hydro_ext_beijing_100.jsonl")

    main_by_q = {it["qid"]: it for it in main_items}
    bj_by_q = {it["qid"]: it for it in bj_items}
    dev_pids = {pid for it in dev_items for pid in (it.get("gold_passage_ids") or [])}
    non_ov_complex_items = [
        it for it in main_items
        if it["question_type"] in ("T3_multihop", "T4_aggregation")
        and not (set(it.get("gold_passage_ids") or []) & dev_pids)
    ]

    full_ctx_data = json.loads((BJ_DIR / "results" / "beijing_full_context_results.json").read_text(encoding="utf-8"))
    kimi_data = json.loads((AUDIT_DIR / "kimi_third_family_full.json").read_text(encoding="utf-8"))

    # Load & score frozen DS/Qw Beijing and Main records under Strict v3+ULP
    ds_qw_bj: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for bb in ("deepseek-v4.1-flash", "qwen3.7-flash"):
        for m in ("B3_Hybrid_BM25_Dense", "B7_EEMV_Vanilla_PPR", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG"):
            rows = json.loads((BJ_DIR / "results" / f"details_{bb}_{m}.json").read_text(encoding="utf-8"))
            ds_qw_bj[(bb, m)] = {r["qid"]: {**r, **score_item_v3_ulp(bj_by_q[r["qid"]], r)} for r in rows}

    # --- 1. Experiment A Summary & Paired Comparisons ---
    exp_a_models = ("deepseek-v4.1-flash", "qwen3.7-flash", "kimi-k3.1-pro")
    exp_a_summary: dict[str, Any] = {}
    exp_a_contrasts: list[dict[str, Any]] = []
    bj_t34 = [it for it in bj_items if it["question_type"] in ("T3_multihop", "T4_aggregation")]
    bj_t4 = [it for it in bj_items if it["question_type"] == "T4_aggregation"]
    bj_t4_multi = [it for it in bj_t4 if len(it.get("gold_passage_ids") or []) >= 2]

    for bb in exp_a_models:
        recs = full_ctx_data["models"][bb]["records"]
        by_q = {r["qid"]: r for r in recs}
        s = dict(full_ctx_data["models"][bb]["summary"])
        # Add cross-chunk T4 (n=20)
        s["T4_multipassage_20"] = round(sum(by_q[it["qid"]]["strict_correct"] for it in bj_t4_multi) / len(bj_t4_multi), 4)
        exp_a_summary[bb] = s

        # Get dual-track B8 and Ours for this model
        if bb == "kimi-k3.1-pro":
            ours_map = {r["qid"]: r for r in kimi_data["beijing"]["details"]["Ours_EEMV_HippoRAG"]}
            b8_map = {r["qid"]: r for r in kimi_data["beijing"]["details"]["B8_Flat_BM25_Dense_EEMV"]}
            b3_map = {r["qid"]: r for r in kimi_data["beijing"]["details"]["B3_Hybrid_BM25_Dense"]}
        else:
            ours_map = ds_qw_bj[(bb, "Ours_EEMV_HippoRAG")]
            b8_map = ds_qw_bj[(bb, "B8_Flat_BM25_Dense_EEMV")]
            b3_map = ds_qw_bj[(bb, "B3_Hybrid_BM25_Dense")]

        for cfg_lbl, cfg_map in [("Ours", ours_map), ("B8", b8_map), ("B3", b3_map)]:
            for sl_lbl, sub_items in [("Overall(100)", bj_items), ("T3+T4(60)", bj_t34), ("T4(30)", bj_t4)]:
                st = _paired(cfg_map, by_q, sub_items)
                exp_a_contrasts.append({
                    "backbone": bb,
                    "contrast": f"{cfg_lbl}_vs_FullContext",
                    "slice": sl_lbl,
                    **st,
                })

    # Holm across 3 backbones for Ours_vs_FullContext Overall & B8_vs_FullContext Overall
    for cname in ("Ours_vs_FullContext", "B8_vs_FullContext"):
        idxs = [i for i, c in enumerate(exp_a_contrasts) if c["contrast"] == cname and c["slice"] == "Overall(100)"]
        for i, hp in zip(idxs, holm([exp_a_contrasts[i]["raw_p"] for i in idxs])):
            exp_a_contrasts[i]["holm_3bb_p"] = round(hp, 6)

    # --- 2. Experiment B (Kimi-k3.1-pro) Full Audit ---
    kimi_summary = {
        "main": kimi_data["main"]["summaries"],
        "beijing": kimi_data["beijing"]["summaries"],
        "beijing_t4_multipassage_20": {},
    }
    for cfg in ("B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG"):
        by_q_bj = {r["qid"]: r for r in kimi_data["beijing"]["details"][cfg]}
        kimi_summary["beijing_t4_multipassage_20"][cfg] = round(
            sum(by_q_bj[it["qid"]]["strict_correct"] for it in bj_t4_multi) / len(bj_t4_multi), 4
        )

    # Error breakdown on Kimi Main-400 & Beijing-100
    kimi_errors: dict[str, Any] = {"main": {}, "beijing": {}}
    for bkey in ("main", "beijing"):
        for cfg in ("B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG"):
            errs = [r for r in kimi_data[bkey]["details"][cfg] if r["strict_correct"] == 0]
            kimi_errors[bkey][cfg] = {
                "total_errors": len(errs),
                "by_type": dict(collections.Counter(r["question_type"] for r in errs)),
                "by_reason": dict(collections.Counter(r["strict_reason"] for r in errs)),
            }

    # Kimi Paired Contrasts (Main + Non-Overlap + Beijing) + Cross-3-Backbone Holm Check
    kimi_contrasts: list[dict[str, Any]] = []
    main_t1t2 = [it for it in main_items if it["question_type"] in ("T1_single_hop", "T2_static")]
    main_t3t4 = [it for it in main_items if it["question_type"] in ("T3_multihop", "T4_aggregation")]
    main_t5 = [it for it in main_items if it["question_type"] == "T5_unanswerable"]

    k_main = {cfg: {r["qid"]: r for r in kimi_data["main"]["details"][cfg]} for cfg in ("B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG")}
    k_bj = {cfg: {r["qid"]: r for r in kimi_data["beijing"]["details"][cfg]} for cfg in ("B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG")}

    contrast_specs = [
        ("Main-400", "Overall(400)", k_main, main_items),
        ("Main-400", "Basic T1+T2(160)", k_main, main_t1t2),
        ("Main-400", "Complex T3+T4(160)", k_main, main_t3t4),
        ("Main-400", "T5 Unans(80)", k_main, main_t5),
        ("Main-NonOverlap", "Complex T3+T4(64)", k_main, non_ov_complex_items),
        ("Beijing-100", "Overall(100)", k_bj, bj_items),
        ("Beijing-100", "Complex T3+T4(60)", k_bj, bj_t34),
        ("Beijing-100", "Aggregation T4(30)", k_bj, bj_t4),
    ]
    for bench_lbl, sl_lbl, cmap, sub_items in contrast_specs:
        for lhs, rhs in [
            ("Ours_EEMV_HippoRAG", "B3_Hybrid_BM25_Dense"),
            ("B8_Flat_BM25_Dense_EEMV", "B3_Hybrid_BM25_Dense"),
            ("Ours_EEMV_HippoRAG", "B8_Flat_BM25_Dense_EEMV"),
        ]:
            st = _paired(cmap[lhs], cmap[rhs], sub_items)
            kimi_contrasts.append({
                "benchmark": bench_lbl,
                "slice": sl_lbl,
                "contrast": f"{lhs}_vs_{rhs}",
                **st,
            })

    # Replicate Family A style Holm on Kimi (T1+T2 & T3+T4 for Ours vs B3 = 2 tests; and vs B8/B3 4 tests)
    fam_kimi_idxs = [
        i for i, r in enumerate(kimi_contrasts)
        if r["benchmark"] == "Main-400" and r["slice"] in ("Basic T1+T2(160)", "Complex T3+T4(160)")
        and r["contrast"] in ("Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV_vs_B3_Hybrid_BM25_Dense")
    ]
    for i, hp in zip(fam_kimi_idxs, holm([kimi_contrasts[i]["raw_p"] for i in fam_kimi_idxs])):
        kimi_contrasts[i]["holm_4test_p"] = round(hp, 6)

    # DB integrity & API call ledger (falls back to archived summary ledger when SQLite cache is omitted in lightweight release)
    db_path = EEMV_DIR / "cache" / "llm_cache_v4_4_route1.sqlite"
    summary_path = AUDIT_DIR / "route1_full_experiments_summary.json"
    if db_path.exists():
        db = sqlite3.connect(db_path)
        db_stats = db.execute(
            "SELECT request_model, response_model, system_fingerprint, COUNT(*), SUM(input_tokens), SUM(output_tokens), AVG(latency_ms) "
            "FROM llm_cache_route1 GROUP BY request_model, response_model, system_fingerprint"
        ).fetchall()
        sqlite_audit = [
            {
                "request_model": r[0],
                "response_model": r[1],
                "system_fingerprint": r[2],
                "calls": r[3],
                "sum_input_tokens": r[4],
                "sum_output_tokens": r[5],
                "avg_latency_ms": round(r[6], 2),
            }
            for r in db_stats
        ]
    elif summary_path.exists():
        sqlite_audit = json.loads(summary_path.read_text(encoding="utf-8")).get("sqlite_cache_audit", [])
    else:
        sqlite_audit = []

    out = {
        "sqlite_cache_audit": sqlite_audit,
        "experiment_a_full_context": {
            "context_metadata": full_ctx_data["context_metadata"],
            "summaries_by_model": exp_a_summary,
            "paired_contrasts_vs_retrieval": exp_a_contrasts,
        },
        "experiment_b_kimi_third_family": {
            "summaries": kimi_summary,
            "errors": kimi_errors,
            "paired_contrasts": kimi_contrasts,
        },
    }
    (AUDIT_DIR / "route1_full_experiments_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Build crisp Markdown report for quick review
    lines = ["# Route 1 第二阶段完整实验汇总报告（Experiment A + Experiment B）\n"]
    lines.append("## 0. 隔离缓存账本审计（`cache/llm_cache_v4_4_route1.sqlite`）\n")
    lines.append("| request_model | response_model | system_fingerprint | 缓存记录数 | 总输入 Token | 总输出 Token | 平均耗时 (ms) |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for r in out["sqlite_cache_audit"]:
        lines.append(f"| `{r['request_model']}` | `{r['response_model']}` | `{r['system_fingerprint']}` | {r['calls']} | {r['sum_input_tokens']:,} | {r['sum_output_tokens']:,} | {r['avg_latency_ms']:.1f} |")

    lines.append("\n## 1. 实验 A：北京 24 切片 Full-Context 基线（`19,951` 原文字符 / `21,221` 带出处头字符）\n")
    lines.append("| 阅读器 | 配置 | Overall (`n=100`) | `T1+T2` (`30`) | `T3+T4` (`60`) | `T4` (`30`) | 跨切片 `T4` (`20`) | `T5` (`10`) | 均输入 Token | 均输出 Token | 耗时 (ms) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for bb in exp_a_models:
        s = exp_a_summary[bb]
        lines.append(
            f"| `{bb}` | **Full-Context (24 chunks)** | **{s['overall']*100:.2f}%** | {s['basic_T1T2']*100:.2f}% | {s['complex_T3T4']*100:.2f}% | {s['T4_aggregation']*100:.2f}% | {s['T4_multipassage_20']*100:.2f}% | {s['T5_unanswerable']*100:.2f}% | {s['mean_input_tokens']:,.1f} | {s['mean_output_tokens']:.1f} | {s['mean_latency_ms']:.1f} |"
        )
    lines.append("\n### 实验 A 与 4,500 字符检索受控配对对比（`Ours`/`B8` 减 `Full-Context`）\n")
    lines.append("| 底座 | 对比 (`4,500-char` vs `Full-Context`) | 子集 | 检索准确率 | 全文准确率 | 差值 (pp) | 95% CI (pp) | $n_{10}/n_{01}$ | raw $p$ | 3模型 Holm $p$ |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c in exp_a_contrasts:
        if c["contrast"] in ("Ours_vs_FullContext", "B8_vs_FullContext"):
            hp = f"{c['holm_3bb_p']:.5f}" if "holm_3bb_p" in c else "—"
            lines.append(
                f"| `{c['backbone']}` | `{c['contrast']}` | {c['slice']} | {c['a_acc_pct']:.2f}% | {c['b_acc_pct']:.2f}% | {c['delta_pp']:+.2f} | [{c['ci95_pp'][0]:+.2f}, {c['ci95_pp'][1]:+.2f}] | {c['n10']}/{c['n01']} | {c['raw_p']:.5f} | {hp} |"
            )

    lines.append("\n## 2. 实验 B：第三独立家族阅读器 `kimi-k3.1-pro`（复用冻结检索上下文）\n")
    lines.append("| 基准 | 配置 | Overall | `T1` | `T2` | `T3` | `T4` | `T5` | `T1+T2` | `T3+T4` | 均输入 Token | JSON 解析率 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for bkey, blbl in [("main", "Main-400"), ("beijing", "Beijing-100")]:
        for cfg in ("B3_Hybrid_BM25_Dense", "B8_Flat_BM25_Dense_EEMV", "Ours_EEMV_HippoRAG"):
            s = kimi_summary[bkey][cfg]
            lines.append(
                f"| {blbl} | `{cfg}` | **{s['overall']*100:.2f}%** | {s['T1_single_hop']*100:.2f}% | {s['T2_static']*100:.2f}% | {s['T3_multihop']*100:.2f}% | {s['T4_aggregation']*100:.2f}% | {s['T5_unanswerable']*100:.2f}% | {s['basic_T1T2']*100:.2f}% | **{s['complex_T3T4']*100:.2f}%** | {s['mean_input_tokens']:,.1f} | {s['json_parsed_rate']*100:.1f}% |"
            )

    lines.append("\n### 实验 B (`kimi-k3.1-pro`) 配对统计显著性检验\n")
    lines.append("| 基准 | 子集 | 对比 | 左方 | 右方 | 差值 (pp) | 95% CI (pp) | $n_{10}/n_{01}$ | raw $p$ | 4项 Holm $p$ |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c in kimi_contrasts:
        hp = f"{c['holm_4test_p']:.5f}" if "holm_4test_p" in c else "—"
        lines.append(
            f"| {c['benchmark']} | {c['slice']} | `{c['contrast']}` | {c['a_acc_pct']:.2f}% | {c['b_acc_pct']:.2f}% | {c['delta_pp']:+.2f} | [{c['ci95_pp'][0]:+.2f}, {c['ci95_pp'][1]:+.2f}] | {c['n10']}/{c['n01']} | {c['raw_p']:.5f} | {hp} |"
        )

    lines.append("\n### 实验 B `kimi-k3.1-pro` 错因分布\n")
    for bkey in ("main", "beijing"):
        for cfg, ed in kimi_errors[bkey].items():
            lines.append(f"- **{bkey} · `{cfg}`** (`{ed['total_errors']}` errs): by_type={ed['by_type']} | by_reason={ed['by_reason']}")

    report_md = "\n".join(lines) + "\n"
    (AUDIT_DIR / "route1_experiments_report.md").write_text(report_md, encoding="utf-8")
    print(report_md)


if __name__ == "__main__":
    main()
