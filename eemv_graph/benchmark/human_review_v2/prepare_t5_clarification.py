# -*- coding: utf-8 -*-
"""Prepare a targeted T5 rubric-clarification review without altering original annotations."""
from __future__ import annotations

import collections
import csv
import html
import json
import pathlib
import zipfile
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
ADMIN = ROOT / "admin"
RESULTS = ADMIN / "completed" / "results"
BENCH = ROOT.parent
OUT = ADMIN / "t5_clarification"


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
<p class="question">{html.escape(row['question'])}</p><p class="context">{html.escape(row['review_context'])}</p>
<p class="refs">证据：{html.escape(row['evidence_refs'])}</p>{''.join(ev)}</section>""")
    nav = "".join(f'<li><a href="#{html.escape(r["blind_id"])}">{html.escape(r["blind_id"])}</a></li>' for r in rows)
    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HydroMultiHop-500-v2 T5 拒答题规则澄清复核</title><style>
body{{font-family:system-ui,'Microsoft YaHei',sans-serif;line-height:1.65;max-width:1100px;margin:auto;padding:24px;color:#17202a}}
.notice{{background:#ecfdf5;border-left:4px solid #047857;padding:14px}} .item{{border-top:2px solid #475569;margin-top:28px;padding-top:16px}}
.question{{font-size:19px;font-weight:600}} .context{{background:#fff7ed;padding:10px}} .evidence{{background:#f8fafc;border:1px solid #cbd5e1;padding:12px;margin:12px 0}}
pre{{white-space:pre-wrap;word-break:break-word;font-family:inherit}} .meta,.refs{{color:#475569;font-size:14px}} a{{color:#1d4ed8}}
@media print{{nav{{display:none}} .item{{break-before:page}}}}
</style></head><body id="top"><h1>HydroMultiHop-500-v2 T5 拒答题规则澄清复核</h1>
<div class="notice">本包中的题目候选属于 T5_unanswerable 拒答测试。<b>“语料没有答案”本身不是删题理由</b>。请判断它是否构成清晰、合法、可判定为“无法回答”的拒答题；只有前提错误、题干自相矛盾、对象/年份歧义或无法支持拒答结论时才考虑 REVISE/DROP。不要查看原 A/B/ADJ 标签。</div>
<nav><h2>题目目录</h2><ol>{nav}</ol></nav>{''.join(sections)}</body></html>"""
    path.write_text(document, encoding="utf-8")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    final_rows = read_csv(RESULTS / "human_adjudicated_final.csv")
    t5 = [r for r in final_rows if r["question_type"] == "T5_unanswerable"]
    if len(t5) != 20:
        raise ValueError(f"Expected 20 sampled T5 items, got {len(t5)}")
    evidence_public = load(ROOT / "shared" / "evidence_public.json")
    evidence: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in evidence_public:
        evidence[row["blind_id"]].append(row)
    context = (
        "本题候选属于 T5_unanswerable 拒答测试。请判断它是否为清晰、合法、可判定为“无法回答”的拒答题。"
        "语料缺少所问数值、年份不在语料范围内，本身可以是合法拒答原因，不等于题目应被删除。"
    )
    fields = [
        "blind_id", "question", "evidence_refs", "evidence_text", "review_context",
        "adjudicator_id", "adjudication_date", "question_clear", "answerable_from_evidence",
        "single_correct_answer", "units_caliber_consistent", "evidence_sufficient_for_abstention",
        "valid_unanswerable_test", "clarified_decision", "issue_category", "proposed_answer",
        "evidence_passage_ids", "notes",
    ]
    rows = []
    for row in t5:
        bid = row["blind_id"]
        ev_text = "\n\n".join(
            f"[{e['evidence_ref']} | {e['passage_id']} | {e['title']} | p.{e['page_start']}-{e['page_end']}]\n{e['text']}"
            for e in evidence[bid]
        )
        rows.append({
            "blind_id": bid, "question": row["question"],
            "evidence_refs": ";".join(evidence[bid][i]["evidence_ref"] for i in range(len(evidence[bid]))),
            "evidence_text": ev_text, "review_context": context,
            "adjudicator_id": "", "adjudication_date": "", "question_clear": "",
            "answerable_from_evidence": "", "single_correct_answer": "",
            "units_caliber_consistent": "", "evidence_sufficient_for_abstention": "",
            "valid_unanswerable_test": "", "clarified_decision": "", "issue_category": "",
            "proposed_answer": "", "evidence_passage_ids": "", "notes": "",
        })
    write_csv(OUT / "t5_clarification_blind.csv", fields, rows)
    write_html(OUT / "t5_clarification_packet.html", rows, evidence)
    (OUT / "instructions_T5_CLARIFICATION.txt").write_text(
        "T5 拒答题规则澄清复核\n\n"
        "本包用于纠正一个可能的规则理解偏差，不改变此前的独立 κ 或原始裁决记录。\n"
        "1. 本题候选属于 T5_unanswerable。没有答案、年份不在语料中、报告未记载，均可以是合法拒答原因。\n"
        "2. 请判断问题是否清晰、是否确实无法从本 Benchmark 语料回答、是否适合作为拒答测试。\n"
        "3. clarified_decision: KEEP=合法拒答题，保留；REVISE=修改后可成为合法拒答题；DROP=前提错误、自相矛盾或无法形成合法拒答测试。\n"
        "4. valid_unanswerable_test: YES/NO/UNCERTAIN。answerable_from_evidence 通常应为 NO；若认为可答，请给出答案并说明原标注问题。\n"
        "5. evidence_sufficient_for_abstention: YES/PARTIAL/NO，判断所给证据是否足以支持“无法回答”的结论。\n"
        "6. 不要查看 A/B/ADJ 原标签或标准答案；无法判断时使用 UNCERTAIN。\n",
        encoding="utf-8",
    )
    admin_rows = [
        {
            "blind_id": r["blind_id"], "qid": r["qid"], "question": r["question"],
            "original_adjudication_decision": r["benchmark_decision"],
            "original_adjudication_issue": r["issue_category"],
            "original_adjudication_notes": r["notes"],
        } for r in t5
    ]
    write_csv(OUT / "t5_clarification_ADMIN_comparison.csv", list(admin_rows[0]), admin_rows)
    receipt = load(ADMIN / "benchmark_human_review_receipt.json")
    non_t5 = [r for r in final_rows if r["question_type"] != "T5_unanswerable"]
    receipt.update({
        "status": "HUMAN_REVIEW_COMPLETE_T5_RUBRIC_CLARIFICATION_REQUIRED",
        "t5_clarification_completed": False,
        "t5_clarification_n": 20,
        "t5_raw_adjudication_pattern": {
            "decisions": dict(collections.Counter(r["benchmark_decision"] for r in t5)),
            "issues": dict(collections.Counter(r["issue_category"] for r in t5)),
            "interpretation": "All sampled T5 items were marked DROP/REVISE, mostly because the requested information is absent. That is expected for an unanswerable class and cannot justify deletion without a clarified rubric.",
        },
        "non_t5_final_decisions": dict(collections.Counter(r["benchmark_decision"] for r in non_t5)),
        "proposed_v3_action_counts_provisional": receipt.get("proposed_v3_action_counts"),
        "go_no_go": {
            "report_human_kappa_and_original_adjudication": "GO",
            "apply_t5_drop_or_replacement": "NO-GO until T5 rubric clarification is completed",
            "certify_current_benchmark_v2": "NO-GO pending T5 clarification",
            "create_benchmark_v3_candidate": "PENDING T5 clarification; non-T5 revision candidates may be prepared",
        },
        "files": {
            **receipt.get("files", {}),
            "t5_clarification_blind": "admin/t5_clarification/t5_clarification_blind.csv",
            "t5_clarification_admin_comparison": "admin/t5_clarification/t5_clarification_ADMIN_comparison.csv",
        },
    })
    save(ADMIN / "benchmark_human_review_receipt.json", receipt)
    for name in ("benchmark_validation_v2_human_review.json", "benchmark_manifest_v2_human_review.json"):
        path = BENCH / name
        data = load(path)
        data.update({
            "human_review_status": receipt["status"],
            "t5_clarification_completed": False,
            "t5_clarification_n": 20,
            "benchmark_v3_candidate_actions_status": "PROVISIONAL_NOT_APPLIED",
        })
        save(path, data)
    with zipfile.ZipFile(ROOT / "packages" / "t5_clarification_blind.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("t5_clarification_blind.csv", "t5_clarification_packet.html", "instructions_T5_CLARIFICATION.txt"):
            archive.write(OUT / name, f"t5_clarification_blind/{name}")
    with zipfile.ZipFile(ROOT / "packages" / "t5_clarification_ADMIN_only.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (OUT / "t5_clarification_ADMIN_comparison.csv", ADMIN / "benchmark_human_review_receipt.json"):
            archive.write(path, f"ADMIN_only/{path.name}")
    print(json.dumps({
        "status": receipt["status"], "n_t5": len(t5),
        "t5_raw_adjudication_pattern": receipt["t5_raw_adjudication_pattern"],
        "non_t5_final_decisions": receipt["non_t5_final_decisions"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
