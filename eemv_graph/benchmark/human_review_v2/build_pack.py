# -*- coding: utf-8 -*-
"""Build a deterministic, blinded 80-item human-review pack for Benchmark v2."""
from __future__ import annotations

import collections
import csv
import hashlib
import html
import json
import random
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmark"
OUT = Path(__file__).resolve().parent
SEED = 20261124
QUOTAS = {
    "T1_single_hop": 10,
    "T2_static": 10,
    "T3_multihop": 20,
    "T4_aggregation": 20,
    "T5_unanswerable": 20,
}
RESPONSE_FIELDS = [
    "blind_id", "question", "evidence_refs",
    "question_clear", "answerable_from_evidence", "single_correct_answer",
    "units_caliber_consistent", "evidence_sufficient", "proposed_answer",
    "proposed_unit", "extremum_label", "evidence_passage_ids",
    "benchmark_decision", "issue_category", "notes",
]
ALLOWED = {
    "question_clear": ["YES", "NO", "UNCERTAIN"],
    "answerable_from_evidence": ["YES", "NO", "UNCERTAIN"],
    "single_correct_answer": ["YES", "NO", "UNCERTAIN"],
    "units_caliber_consistent": ["YES", "NO", "NA", "UNCERTAIN"],
    "evidence_sufficient": ["YES", "PARTIAL", "NO"],
    "benchmark_decision": ["PASS", "REVISE", "EXCLUDE"],
    "issue_category": [
        "NONE", "AMBIGUOUS_QUESTION", "WRONG_ANSWER", "UNIT_CALIBER",
        "AGGREGATION_OVERLAP", "MISSING_EVIDENCE", "UNANSWERABLE_MISLABELED",
        "SOURCE_CONFLICT", "OTHER",
    ],
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose_items(rows: list[dict[str, Any]], rerun: set[str], changed: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    report: dict[str, Any] = {"seed": SEED, "design": "risk_enriched_not_prevalence_sample", "strata": {}}
    for qtype, quota in QUOTAS.items():
        pool = sorted((r for r in rows if r["question_type"] == qtype), key=lambda r: r["qid"])
        priority = [r for r in pool if r["qid"] in rerun]
        changed_only = [r for r in pool if r["qid"] in changed and r["qid"] not in rerun]
        remaining = [r for r in pool if r["qid"] not in rerun and r["qid"] not in changed]
        random.Random(f"{SEED}:{qtype}:fill").shuffle(remaining)
        ordered = priority + changed_only + remaining
        if len(ordered) < quota:
            raise ValueError(f"Insufficient items for {qtype}")
        picked = ordered[:quota]
        for row in picked:
            if row["qid"] in rerun:
                basis = "semantic_rerun_priority"
            elif row["qid"] in changed:
                basis = "qc_changed_priority"
            else:
                basis = "seeded_random_fill"
            selected.append({**row, "selection_basis": basis})
        report["strata"][qtype] = {
            "quota": quota,
            "pool_n": len(pool),
            "semantic_rerun_priority": sum(r["qid"] in rerun for r in picked),
            "qc_changed_priority": sum(r["qid"] in changed and r["qid"] not in rerun for r in picked),
            "seeded_random_fill": sum(r["qid"] not in changed and r["qid"] not in rerun for r in picked),
        }
    random.Random(f"{SEED}:blind_order").shuffle(selected)
    for index, row in enumerate(selected, 1):
        row["blind_id"] = f"HBR-{index:03d}"
    return selected, report


def build_evidence(selected: list[dict[str, Any]], passages: dict[str, dict[str, Any]], details: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ours = {r["qid"]: r for r in details["Ours_EEMV_HippoRAG"]}
    b3 = {r["qid"]: r for r in details["B3_Hybrid_BM25_Dense"]}
    evidence_rows: list[dict[str, Any]] = []
    public_rows: list[dict[str, Any]] = []
    for row in selected:
        qid = row["qid"]
        if row["question_type"] == "T5_unanswerable":
            gold = list(row.get("gold_passage_ids") or [])
            candidate = gold + list(ours[qid].get("selected_passage_ids") or []) + list(b3[qid].get("selected_passage_ids") or [])
            pids = list(dict.fromkeys(candidate))[:6]
            basis = "benchmark_negative_evidence_plus_retrieval_context" if gold else "retrieval_context_only_not_proof_of_global_absence"
        else:
            pids = list(dict.fromkeys(row.get("gold_passage_ids") or []))
            basis = "benchmark_gold_evidence"
        if not pids:
            raise ValueError(f"No evidence available: {qid}")
        missing = [pid for pid in pids if pid not in passages]
        if missing:
            raise ValueError(f"Missing passages for {qid}: {missing}")
        refs = []
        row_evidence_pids = []
        for index, pid in enumerate(pids, 1):
            ref = f"E{index:02d}"
            refs.append(ref)
            row_evidence_pids.append(pid)
            p = passages[pid]
            evidence_rows.append({
                "blind_id": row["blind_id"],
                "evidence_ref": ref,
                "passage_id": pid,
                "year": p.get("year"),
                "project_or_basin": p.get("project_or_basin"),
                "title": p.get("title"),
                "chapter_path": p.get("chapter_path"),
                "page_start": p.get("page_start"),
                "page_end": p.get("page_end"),
                "text": p.get("text", ""),
            })
        public_rows.append({
            "blind_id": row["blind_id"],
            "question": row["question"],
            "evidence_refs": ";".join(refs),
            "evidence_passage_ids": ";".join(row_evidence_pids),
        })
        row["evidence_refs"] = refs
        row["public_evidence_passage_ids"] = row_evidence_pids
        row["evidence_selection_basis"] = basis
    return evidence_rows, public_rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_instructions() -> None:
    text = """HydroMultiHop-500-v2 人工双盲复核材料（标注者版）

一、独立性与盲法
1. 仅使用本包中的 TASKS、EVIDENCE、CODEBOOK 和 instructions_ANNOTATOR.txt。
2. 不要查看 ADMIN 目录、原题号、原题型、标准答案、QC 差异或其他标注者的结果。
3. 两名标注者独立完成，不讨论单题判断；完成后分别提交 response CSV。
4. 盲号 HBR-xxx 是两人对齐标记，不包含原始题号或题型信息。

二、复核范围
- 共 80 题。题目顺序已随机打乱。
- 证据按 E01、E02 等编号，完整文本在 EVIDENCE 表。
- 可答题提供 Benchmark 的黄金证据；拒答题提供负向证据与检索上下文。
- 检索上下文不能证明整个语料中绝对不存在答案。若无法判断，请选择 UNCERTAIN/NO，并在 notes 说明。
- 本样本为风险加强样本，不是按比例随机样本；不能据此直接估计全库错误率。

三、逐题字段
question_clear: YES/NO/UNCERTAIN。问题是否唯一、时间/对象/地点/指标清楚。
answerable_from_evidence: YES/NO/UNCERTAIN。仅依据所给证据能否回答。
single_correct_answer: YES/NO/UNCERTAIN。是否存在唯一正确答案，而非多个互斥口径。
units_caliber_consistent: YES/NO/NA/UNCERTAIN。单位、量纲、时间口径、累计/增量、分段是否互斥且兼容；非数值题可填 NA。
evidence_sufficient: YES/PARTIAL/NO。证据是否足以支持答案或支持“无法确定”的结论。
proposed_answer: 若可答，写出完整答案；若不可答或不确定，写“无法确定”。
proposed_unit: 数值答案必填；不可答或非数值题可留空。
extremum_label: 若问最大/最小/最多/最少，写出获胜对象、年份、月份、时段、区域或分段；否则留空。
evidence_passage_ids: 用分号分隔你实际依据的 passage_id；不可答时也可填写支持“无法确定”的上下文。
benchmark_decision: PASS/REVISE/EXCLUDE。PASS=可直接使用；REVISE=可修正后使用；EXCLUDE=存在根本性问题。
issue_category: 选一个最主要的问题；无问题填 NONE，次要问题写入 notes。
notes: 写明计算、口径判断、冲突或不确定原因。所有计算题请保留关键算式。

四、最值题示例
问“哪个水库年初蓄水量最大”，答案不能只写数值和“蓄水量”，还应写获胜水库名称。
问“新安江水库哪个时段蓄水量最大”，应写“汛末”等时段本身，而不是把“新安江水库汛末蓄水量”整体当标签。
并列最值应列出全部并列对象。

五、提交方式
推荐直接填写 XLSX 的 TASKS 表，完成后将该表另存为 CSV UTF-8。
也可以填写 response_template.csv。不要改动 blind_id、question、evidence_refs 三列。
CSV 必须包含全部 80 行和完整列名。答案列不要以 = 开头。
提交前检查：80 行均有 question_clear、answerable_from_evidence、single_correct_answer、units_caliber_consistent、evidence_sufficient、benchmark_decision、issue_category。
"""
    (OUT / "shared" / "instructions_ANNOTATOR.txt").write_text(text, encoding="utf-8")
    admin = """HydroMultiHop-500-v2 人工双盲复核材料（管理员版）

分发
1. 将 annotator_A.zip 与 annotator_B.zip 分别发给两名互不讨论的标注者。
2. ADMIN 目录仅管理员可见。不得在标注完成前向标注者泄露答案键或映射。
3. 标注者完成后收集两份 response CSV；保留原始文件，不覆盖。

汇总
python calculate_kappa.py --a annotator_A_completed.csv --b annotator_B_completed.csv --manifest sample_manifest_ADMIN.json --out results

输出
- kappa_by_field.csv/json：逐字段 Cohen κ、原始一致率、成对完整样本数、5000 次 bootstrap 95% CI。
- disagreements.csv：至少一个核心分类字段不一致的题目及双方标签。
- completion_report.json：ID 集合、缺失值、非法值及完整性检查。
- reference_comparison.json：解盲后与 Benchmark 可答性标签的对照，仅用于发现潜在错标，不作为人工 κ。

解释
- κ 是标注者一致性，不是 Benchmark 正确率，也不是模型性能。
- 风险加强样本的字段一致率不能直接外推为全库比例。
- 不预设一个事后阈值来“通过”质检；逐字段报告 κ，并对全部分歧进行独立裁决。
- 对 REVISE/EXCLUDE、可答性分歧、单位/口径分歧，使用 adjudication_template.csv 记录最终结论与依据。
- 若修改 Benchmark，必须保留 v2 原文件，新建版本并记录前后差异；不得覆盖冻结文件。

限制
- 对无黄金证据的 T5 题，标注者只能依据提供的检索上下文判断“现有证据是否支持回答”。
- “UNCERTAIN”是有效标签，不应为了强行一致而删除。
"""
    (OUT / "admin" / "instructions_ADMIN.txt").write_text(admin, encoding="utf-8")


def write_review_html(path: Path, annotator: str, public_rows: list[dict[str, Any]], evidence_rows: list[dict[str, Any]]) -> None:
    evidence_by_id: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in evidence_rows:
        evidence_by_id[row["blind_id"]].append(row)
    nav = "\n".join(
        f'<li><a href="#{html.escape(r["blind_id"])}">{html.escape(r["blind_id"])}</a> {html.escape(r["question"])}</li>'
        for r in public_rows
    )
    sections = []
    for row in public_rows:
        bid = row["blind_id"]
        evidence = []
        for e in evidence_by_id[bid]:
            evidence.append(f"""
<article class="evidence" id="{html.escape(bid)}-{html.escape(e['evidence_ref'])}">
<h4>{html.escape(e['evidence_ref'])} · {html.escape(str(e['title'] or ''))}</h4>
<p class="meta">{html.escape(str(e['project_or_basin'] or ''))} · {html.escape(str(e['year'] or ''))} · {html.escape(str(e['chapter_path'] or ''))} · 第 {html.escape(str(e['page_start'] or ''))}–{html.escape(str(e['page_end'] or ''))} 页 · {html.escape(e['passage_id'])}</p>
<pre>{html.escape(e['text'])}</pre>
</article>""")
        sections.append(f"""
<section class="item" id="{html.escape(bid)}">
<h3>{html.escape(bid)} <a href="#top">返回目录</a></h3>
<p class="question">{html.escape(row['question'])}</p>
<p class="refs">证据引用：{html.escape(row['evidence_refs'])}</p>
{''.join(evidence)}
</section>""")
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HydroMultiHop-500-v2 盲审材料 · {html.escape(annotator)}</title>
<style>
body{{font-family:system-ui,'Microsoft YaHei',sans-serif;line-height:1.65;color:#17202a;max-width:1100px;margin:0 auto;padding:24px;background:#fff}}
h1,h2,h3,h4{{line-height:1.3}} h1{{font-size:26px}} .notice{{padding:14px;background:#eef5fb;border-left:4px solid #21618c}}
nav li{{margin:4px 0}} .item{{border-top:2px solid #34495e;padding-top:18px;margin-top:30px}} .question{{font-size:19px;font-weight:600}}
.evidence{{background:#f7f9fa;border:1px solid #d5d8dc;padding:12px;margin:12px 0}} pre{{white-space:pre-wrap;word-break:break-word;font-family:inherit;font-size:15px}}
.meta,.refs{{color:#566573;font-size:14px}} a{{color:#21618c}} @media print{{nav{{display:none}} .item{{break-before:page}} a{{color:inherit;text-decoration:none}}}}
</style></head><body id="top">
<h1>HydroMultiHop-500-v2 人工盲审材料</h1>
<p>标注者：<strong>{html.escape(annotator)}</strong>。共 80 题，按 HBR 盲号作答。</p>
<div class="notice">本页不包含原题号、原题型、标准答案或 QC 差异。请独立判断，不与他人讨论。逐题填写 response_template.csv；字段定义见 instructions_ANNOTATOR.txt。对无负向证据的题目，检索上下文不能证明全语料绝对无答案，无法判断时请选择 UNCERTAIN/NO 并说明。</div>
<nav><h2>题目目录</h2><ol>{nav}</ol></nav>
{''.join(sections)}
</body></html>
"""
    path.write_text(document, encoding="utf-8")


def main() -> None:
    for name in ("annotator_A", "annotator_B", "admin", "shared", "packages"):
        (OUT / name).mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(BENCH / "test_400_v2.jsonl")
    passages = {p["passage_id"]: p for p in load_jsonl(ROOT / "corpus" / "passages.jsonl")}
    qc = json.loads((BENCH / "benchmark_qc_diff.json").read_text(encoding="utf-8"))
    rerun = set(qc.get("requires_rerun_qids") or [])
    changed = {c["qid"] for c in qc.get("changes", []) if c["qid"].startswith("TST-")}
    details = json.loads((ROOT / "eval" / "results" / "test_400_v2_details_deepseek-v4.1-flash.json").read_text(encoding="utf-8"))
    selected, selection_report = choose_items(rows, rerun, changed)
    evidence_rows, public_rows = build_evidence(selected, passages, details)
    selection_report.update({
        "n": len(selected),
        "n_per_type": dict(collections.Counter(r["question_type"] for r in selected)),
        "n_semantic_rerun": sum(r["qid"] in rerun for r in selected),
        "n_qc_changed": sum(r["qid"] in changed for r in selected),
        "n_evidence_rows": len(evidence_rows),
        "max_evidence_chars_per_item": max(sum(len(e["text"]) for e in evidence_rows if e["blind_id"] == r["blind_id"]) for r in selected),
        "benchmark_file": "benchmark/test_400_v2.jsonl",
        "benchmark_sha256": sha256(BENCH / "test_400_v2.jsonl"),
    })
    write_json(OUT / "shared" / "sample_public.json", public_rows)
    write_json(OUT / "shared" / "evidence_public.json", evidence_rows)
    write_json(OUT / "shared" / "allowed_values_public.json", ALLOWED)
    write_json(OUT / "admin" / "selection_report.json", selection_report)
    manifest = []
    answer_rows = []
    for row, public in zip(selected, public_rows):
        if row["blind_id"] != public["blind_id"]:
            raise ValueError("Blind ID mismatch")
        manifest.append({
            "blind_id": row["blind_id"],
            "qid": row["qid"],
            "question_type": row["question_type"],
            "question": row["question"],
            "gold_answer": row.get("gold_answer"),
            "gold_num_val": row.get("gold_num_val"),
            "gold_unit": row.get("gold_unit"),
            "required_keywords": row.get("required_keywords"),
            "strict_required_keywords": row.get("strict_required_keywords"),
            "gold_passage_ids": row.get("gold_passage_ids"),
            "evidence_refs": row["evidence_refs"],
            "public_evidence_passage_ids": row["public_evidence_passage_ids"],
            "evidence_selection_basis": row["evidence_selection_basis"],
            "selection_basis": row["selection_basis"],
            "requires_rerun": row["qid"] in rerun,
            "qc_changed": row["qid"] in changed,
            "qc_note": row.get("qc_note"),
        })
        answer_rows.append({
            "blind_id": row["blind_id"], "qid": row["qid"], "question_type": row["question_type"],
            "gold_answer": row.get("gold_answer"), "gold_num_val": row.get("gold_num_val"),
            "gold_unit": row.get("gold_unit"), "strict_required_keywords": json.dumps(row.get("strict_required_keywords") or [], ensure_ascii=False),
            "gold_passage_ids": ";".join(row.get("gold_passage_ids") or []),
            "requires_rerun": "YES" if row["qid"] in rerun else "NO",
            "selection_basis": row["selection_basis"],
        })
    write_json(OUT / "admin" / "sample_manifest_ADMIN.json", manifest)
    write_csv(OUT / "admin" / "answer_key_ADMIN.csv", list(answer_rows[0]), answer_rows)
    template_rows = [{**p, **{field: "" for field in RESPONSE_FIELDS if field not in p}} for p in public_rows]
    write_instructions()
    for annotator in ("annotator_A", "annotator_B"):
        write_csv(OUT / annotator / "response_template.csv", RESPONSE_FIELDS, template_rows)
        for name in ("sample_public.json", "evidence_public.json", "allowed_values_public.json"):
            shutil.copyfile(OUT / "shared" / name, OUT / annotator / name)
        shutil.copyfile(OUT / "shared" / "instructions_ANNOTATOR.txt", OUT / annotator / "instructions_ANNOTATOR.txt")
        write_review_html(OUT / annotator / "review_packet.html", annotator, public_rows, evidence_rows)
    adjudication_fields = [
        "blind_id", "qid", "disagreement_fields", "adjudicator_1", "adjudicator_2",
        "final_question_clear", "final_answerable_from_evidence", "final_single_correct_answer",
        "final_units_caliber_consistent", "final_evidence_sufficient", "final_proposed_answer",
        "final_proposed_unit", "final_extremum_label", "final_benchmark_decision",
        "final_issue_category", "rationale", "benchmark_change_required", "change_applied",
    ]
    write_csv(OUT / "admin" / "adjudication_template.csv", adjudication_fields, [
        {"blind_id": r["blind_id"], "qid": r["qid"]} for r in manifest
    ])
    audit = {
        "status": "PASS",
        "n": len(selected),
        "unique_blind_ids": len({r["blind_id"] for r in selected}),
        "unique_qids": len({r["qid"] for r in selected}),
        "all_evidence_text_nonempty": all(e["text"].strip() for e in evidence_rows),
        "all_evidence_passages_exist": True,
        "public_leakage_scan": {},
    }
    forbidden = ["TST-", "DEV-", "gold_answer", "question_type", "qc_note", "requires_rerun"]
    public_text = "\n".join((OUT / "shared" / name).read_text(encoding="utf-8") for name in ("sample_public.json", "evidence_public.json", "allowed_values_public.json", "instructions_ANNOTATOR.txt"))
    public_text += "\n".join((OUT / annotator / "review_packet.html").read_text(encoding="utf-8") for annotator in ("annotator_A", "annotator_B"))
    for token in forbidden:
        audit["public_leakage_scan"][token] = token in public_text
    if any(audit["public_leakage_scan"].values()):
        raise ValueError(f"Public leakage detected: {audit['public_leakage_scan']}")
    write_json(OUT / "admin" / "material_audit.json", audit)
    print(json.dumps({"status": "PASS", **selection_report, "leakage_scan": audit["public_leakage_scan"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
