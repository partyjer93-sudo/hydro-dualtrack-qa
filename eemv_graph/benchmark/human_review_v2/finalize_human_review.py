# -*- coding: utf-8 -*-
"""Finalize two-human kappa results and build a blind adjudication packet."""
from __future__ import annotations

import collections
import csv
import html
import json
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
ADMIN = ROOT / "admin"
COMPLETED = ADMIN / "completed"
RESULTS = COMPLETED / "results"
BENCH = ROOT.parent
CORE_FIELDS = [
    "question_clear", "answerable_from_evidence", "single_correct_answer",
    "units_caliber_consistent", "evidence_sufficient", "benchmark_decision", "issue_category",
]
FINAL_FIELDS = [
    "question_clear", "answerable_from_evidence", "single_correct_answer",
    "units_caliber_consistent", "evidence_sufficient", "proposed_answer", "proposed_unit",
    "extremum_label", "evidence_passage_ids", "benchmark_decision", "issue_category", "notes",
]


def load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: pathlib.Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: pathlib.Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def priority(row: dict[str, str]) -> str:
    if row["A_answerable_from_evidence"] != row["B_answerable_from_evidence"]:
        return "P1_answerable_conflict"
    if {row["A_benchmark_decision"], row["B_benchmark_decision"]} != {row["A_benchmark_decision"]}:
        return "P1_decision_conflict"
    if row["A_question_clear"] != row["B_question_clear"]:
        return "P1_question_clarity_conflict"
    return "P2_other_label_conflict"


def write_html(path: pathlib.Path, rows: list[dict[str, Any]], evidence: dict[str, list[dict[str, Any]]]) -> None:
    sections = []
    for row in rows:
        bid = row["blind_id"]
        ev = []
        for item in evidence[bid]:
            ev.append(f"""
<article class="evidence"><h4>{html.escape(item['evidence_ref'])} · {html.escape(str(item['title'] or ''))}</h4>
<p class="meta">{html.escape(str(item['project_or_basin'] or ''))} · {html.escape(str(item['year'] or ''))} · {html.escape(str(item['chapter_path'] or ''))} · 第 {html.escape(str(item['page_start'] or ''))}–{html.escape(str(item['page_end'] or ''))} 页 · {html.escape(item['passage_id'])}</p>
<pre>{html.escape(item['text'])}</pre></article>""")
        sections.append(f"""
<section class="item" id="{html.escape(bid)}"><h3>{html.escape(bid)} <a href="#top">返回目录</a></h3>
<p class="question">{html.escape(row['question'])}</p><p class="refs">证据：{html.escape(row['evidence_refs'])}</p>{''.join(ev)}</section>""")
    nav = "".join(f'<li><a href="#{html.escape(r["blind_id"])}">{html.escape(r["blind_id"])}</a></li>' for r in rows)
    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HydroMultiHop-500-v2 独立裁决材料</title><style>
body{{font-family:system-ui,'Microsoft YaHei',sans-serif;line-height:1.65;max-width:1100px;margin:auto;padding:24px;color:#17202a}}
.notice{{background:#fff4e5;border-left:4px solid #b45309;padding:14px}} .item{{border-top:2px solid #475569;margin-top:28px;padding-top:16px}}
.question{{font-size:19px;font-weight:600}} .evidence{{background:#f8fafc;border:1px solid #cbd5e1;padding:12px;margin:12px 0}}
pre{{white-space:pre-wrap;word-break:break-word;font-family:inherit}} .meta,.refs{{color:#475569;font-size:14px}} a{{color:#1d4ed8}}
@media print{{nav{{display:none}} .item{{break-before:page}}}}
</style></head><body id="top"><h1>HydroMultiHop-500-v2 独立裁决材料</h1>
<div class="notice">本包仅含 34 道分歧题，不含原题号、原题型、标准答案及 A/B 标注结果。裁决者应独立填写 adjudication_blind.csv，不要查看 ADMIN 比较表。字段定义与 instructions_ANNOTATOR.txt 相同；无法判断时保留 UNCERTAIN。</div>
<nav><h2>分歧题目录</h2><ol>{nav}</ol></nav>{''.join(sections)}</body></html>"""
    path.write_text(document, encoding="utf-8")


def main() -> None:
    kappa = load(RESULTS / "kappa_by_field.json")
    completion = load(RESULTS / "completion_report.json")
    reference = load(RESULTS / "reference_comparison.json")
    normalization = load(COMPLETED / "normalization_log.json")
    if kappa["status"] != "COMPLETE" or completion["status"] != "PASS":
        raise ValueError("Human annotation results are incomplete")
    a_rows = read_csv(COMPLETED / "response_annotator_A_normalized.csv")
    b_rows = read_csv(COMPLETED / "response_annotator_B.csv")
    a = {r["blind_id"]: r for r in a_rows}
    b = {r["blind_id"]: r for r in b_rows}
    manifest = {r["blind_id"]: r for r in load(ADMIN / "sample_manifest_ADMIN.json")}
    evidence_public = load(ROOT / "shared" / "evidence_public.json")
    evidence: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in evidence_public:
        evidence[row["blind_id"]].append(row)
    disagreements = read_csv(RESULTS / "disagreements.csv")
    if len(disagreements) != 34:
        raise ValueError(f"Expected 34 disagreement items, got {len(disagreements)}")
    for row in disagreements:
        row["priority"] = priority(row)
        row["gold_answer_ADMIN"] = manifest[row["blind_id"]]["gold_answer"]
    decision_pairs = collections.Counter((a[bid]["benchmark_decision"], b[bid]["benchmark_decision"]) for bid in sorted(a))
    decision_counts = {
        "annotator_A": dict(collections.Counter(r["benchmark_decision"] for r in a_rows)),
        "annotator_B": dict(collections.Counter(r["benchmark_decision"] for r in b_rows)),
        "pairs": {f"{x}|{y}": n for (x, y), n in sorted(decision_pairs.items())},
    }
    high_priority = [r for r in disagreements if r["priority"].startswith("P1")]
    receipt = {
        "generated_date": "2026-11-24",
        "status": "HUMAN_BLIND_REVIEW_COMPLETE_ADJUDICATION_PENDING",
        "human_blind_review_completed": True,
        "adjudication_completed": False,
        "annotator_count": 2,
        "n_items": 80,
        "sample_design": "risk_enriched_not_prevalence_sample",
        "structural_validation": completion,
        "normalization": normalization,
        "kappa": {
            "bootstrap": kappa["bootstrap"], "seed": kappa["seed"],
            "fields": [
                {
                    "field": r["field"], "n": r["n"], "observed_agreement": r["observed_agreement"],
                    "expected_agreement": r["expected_agreement"], "cohen_kappa": r["cohen_kappa"],
                    "ci95": r["ci95"], "annotator_a_counts": r["annotator_a_counts"],
                    "annotator_b_counts": r["annotator_b_counts"],
                } for r in kappa["fields"]
            ],
        },
        "n_disagreement_items": len(disagreements),
        "n_high_priority_disagreements": len(high_priority),
        "decision_counts": decision_counts,
        "answerability_reference_comparison": reference,
        "answerability_reference_mismatches": [
            r for r in read_csv(RESULTS / "reference_comparison.csv")
            if r["A_matches_benchmark_label"] == "0" or r["B_matches_benchmark_label"] == "0"
        ],
        "interpretation": "Answerability and evidence sufficiency show high agreement. Question-clarity kappa is low in a highly prevalent YES category, and benchmark-use decisions show only moderate agreement; 34 items require independent adjudication before human certification.",
        "limitations": [
            "Risk-enriched sample; agreement statistics do not estimate full-Test-400 error prevalence.",
            "Cohen kappa is inter-annotator agreement, not benchmark accuracy or model performance.",
            "No post-hoc consensus labels have been substituted for the independent annotations.",
            "Two date questions triggered an initial numeric-unit warning; the validator was corrected to exclude Chinese calendar dates and the final report has no warnings.",
        ],
        "go_no_go": {
            "report_human_kappa": "GO",
            "human_benchmark_certification": "NO-GO until the 34 disagreement items are independently adjudicated",
            "modify_frozen_benchmark_from_human_review": "NO-GO until adjudication and a new versioned diff are approved",
        },
        "files": {
            "kappa_by_field": "admin/completed/results/kappa_by_field.json",
            "completion_report": "admin/completed/results/completion_report.json",
            "disagreements": "admin/completed/results/disagreements.csv",
            "adjudication_blind": "admin/adjudication/adjudication_blind.csv",
            "adjudication_admin_comparison": "admin/adjudication/adjudication_admin_comparison.csv",
        },
    }
    save(ADMIN / "benchmark_human_review_receipt.json", receipt)
    adjudication_dir = ADMIN / "adjudication"
    adjudication_dir.mkdir(exist_ok=True)
    blind_rows = []
    for row in disagreements:
        bid = row["blind_id"]
        ev_text = "\n\n".join(
            f"[{e['evidence_ref']} | {e['passage_id']} | {e['title']} | p.{e['page_start']}-{e['page_end']}]\n{e['text']}"
            for e in evidence[bid]
        )
        blind_rows.append({
            "blind_id": bid, "question": row["question"], "evidence_refs": ";".join(manifest[bid]["evidence_refs"]),
            "evidence_text": ev_text, "adjudicator_id": "", "adjudication_date": "",
            **{field: "" for field in FINAL_FIELDS},
        })
    write_csv(adjudication_dir / "adjudication_blind.csv", [
        "blind_id", "question", "evidence_refs", "evidence_text", "adjudicator_id", "adjudication_date", *FINAL_FIELDS,
    ], blind_rows)
    comparison_fields = [
        "priority", "blind_id", "qid", "question_type", "question", "gold_answer_ADMIN", "disagreement_fields",
    ]
    for field in CORE_FIELDS + ["proposed_answer", "proposed_unit", "extremum_label", "evidence_passage_ids", "notes"]:
        comparison_fields.extend([f"A_{field}", f"B_{field}"])
    write_csv(adjudication_dir / "adjudication_admin_comparison.csv", comparison_fields, disagreements)
    write_html(adjudication_dir / "adjudication_packet.html", blind_rows, evidence)
    (adjudication_dir / "instructions_ADJUDICATOR.txt").write_text(
        "独立裁决说明\n\n"
        "1. 仅使用 adjudication_blind.csv 或 adjudication_packet.html；不要查看 admin_comparison、答案键或 A/B 原始标注。\n"
        "2. 共 34 道预选分歧题。逐题独立填写 question_clear、answerable_from_evidence、single_correct_answer、units_caliber_consistent、evidence_sufficient、proposed_answer、proposed_unit、extremum_label、evidence_passage_ids、benchmark_decision、issue_category、notes。\n"
        "3. 字段定义与 instructions_ANNOTATOR.txt 相同；不确定时使用 UNCERTAIN，不要为了与任何一方一致而修改判断。\n"
        "4. 提交完整 CSV，保留 blind_id。裁决结果将与 A/B 独立标注分开保存，不覆盖原始文件。\n",
        encoding="utf-8",
    )
    validation = load(BENCH / "benchmark_validation_v2.json")
    validation.update({
        "human_blind_review_completed": True,
        "human_adjudication_completed": False,
        "cohen_kappa": {r["field"]: r["cohen_kappa"] for r in receipt["kappa"]["fields"]},
        "human_review_receipt": "benchmark/human_review_v2/admin/benchmark_human_review_receipt.json",
        "human_review_status": receipt["status"],
    })
    save(BENCH / "benchmark_validation_v2_human_review.json", validation)
    manifest = load(BENCH / "benchmark_manifest_v2.json")
    manifest.update({
        "human_blind_review_completed": True,
        "human_adjudication_completed": False,
        "human_review_n": 80,
        "human_review_design": "risk_enriched_not_prevalence_sample",
        "cohen_kappa": {r["field"]: r["cohen_kappa"] for r in receipt["kappa"]["fields"]},
        "human_review_receipt": "benchmark/human_review_v2/admin/benchmark_human_review_receipt.json",
        "human_review_status": receipt["status"],
    })
    save(BENCH / "benchmark_manifest_v2_human_review.json", manifest)
    print(json.dumps({
        "status": receipt["status"], "n_disagreements": len(disagreements),
        "n_high_priority": len(high_priority),
        "kappa": {r["field"]: r["cohen_kappa"] for r in receipt["kappa"]["fields"]},
        "decision_counts": decision_counts,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
