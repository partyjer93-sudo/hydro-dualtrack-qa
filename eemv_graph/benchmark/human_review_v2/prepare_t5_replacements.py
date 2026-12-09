# -*- coding: utf-8 -*-
"""Prepare blinded human review materials for four T5 replacement candidates."""
from __future__ import annotations

import collections
import html
import json
import pathlib
import random
import zipfile
from typing import Any

from build_pack import build_evidence, load_jsonl, sha256, write_csv, write_json

ROOT = pathlib.Path(__file__).resolve().parent
ADMIN = ROOT / "admin"
BENCH = ROOT.parent
PROJECT = BENCH.parent
OUT = ADMIN / "t5_replacements"
PACKAGES = ROOT / "packages"
SEED = 20261124
EXPECTED_QIDS = {"TST-324", "TST-329", "TST-337", "TST-342"}
FIELDS = [
    "blind_id", "question", "evidence_refs", "evidence_text", "corpus_inventory",
    "review_context", "reviewer_id", "review_date", "question_clear",
    "answerable_from_evidence", "single_correct_answer", "units_caliber_consistent",
    "evidence_sufficient_for_abstention", "valid_unanswerable_test",
    "replacement_decision", "replacement_selection", "issue_category",
    "proposed_answer", "evidence_passage_ids", "notes",
]


def read_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_inventory(passages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    counts: dict[tuple[str, int], int] = collections.Counter()
    for passage in passages:
        counts[(str(passage.get("project_or_basin") or ""), int(passage.get("year")))] += 1
    rows = [
        {"report": f"R{index:02d}", "project_or_basin": basin, "year": year, "n_passages": count}
        for index, ((basin, year), count) in enumerate(sorted(counts.items()), 1)
    ]
    text = "\n".join(
        f"{row['report']} | {row['project_or_basin']} | {row['year']}年 | {row['n_passages']}个passage"
        for row in rows
    )
    return rows, text


def write_html(
    path: pathlib.Path,
    rows: list[dict[str, Any]],
    evidence: dict[str, list[dict[str, Any]]],
    inventory: list[dict[str, Any]],
) -> None:
    inventory_html = "".join(
        f"<tr><td>{html.escape(row['report'])}</td><td>{html.escape(row['project_or_basin'])}</td>"
        f"<td>{row['year']}</td><td>{row['n_passages']}</td></tr>"
        for row in inventory
    )
    sections = []
    for row in rows:
        bid = row["blind_id"]
        evidence_html = []
        for item in evidence[bid]:
            evidence_html.append(f"""
<article class="evidence"><h4>{html.escape(item['evidence_ref'])} · {html.escape(str(item['title'] or ''))}</h4>
<p class="meta">{html.escape(str(item['project_or_basin'] or ''))} · {html.escape(str(item['year'] or ''))} · {html.escape(str(item['chapter_path'] or ''))} · 第 {html.escape(str(item['page_start'] or ''))}–{html.escape(str(item['page_end'] or ''))} 页 · {html.escape(item['passage_id'])}</p>
<pre>{html.escape(item['text'])}</pre></article>""")
        sections.append(f"""
<section class="item" id="{html.escape(bid)}"><h3>{html.escape(bid)} <a href="#top">返回目录</a></h3>
<p class="question">{html.escape(row['question'])}</p><p class="context">{html.escape(row['review_context'])}</p>
<p class="refs">证据：{html.escape(row['evidence_refs'])}</p>{''.join(evidence_html)}</section>""")
    nav = "".join(
        f'<li><a href="#{html.escape(row["blind_id"])}">{html.escape(row["blind_id"])}</a></li>'
        for row in rows
    )
    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>T5 替换候选真人盲审</title><style>
body{{font-family:system-ui,'Microsoft YaHei',sans-serif;line-height:1.65;max-width:1100px;margin:auto;padding:24px;color:#17202a}}
.notice{{background:#ecfdf5;border-left:4px solid #047857;padding:14px}} .item{{border-top:2px solid #475569;margin-top:28px;padding-top:16px}}
.question{{font-size:19px;font-weight:600}} .context{{background:#fff7ed;padding:10px}} .evidence{{background:#f8fafc;border:1px solid #cbd5e1;padding:12px;margin:12px 0}}
pre{{white-space:pre-wrap;word-break:break-word;font-family:inherit}} .meta,.refs{{color:#475569;font-size:14px}} table{{border-collapse:collapse;width:100%}} th,td{{border:1px solid #cbd5e1;padding:7px;text-align:left}} a{{color:#1d4ed8}}
@media print{{nav{{display:none}} .item{{break-before:page}}}}
</style></head><body id="top"><h1>T5 替换候选真人盲审</h1>
<div class="notice"><b>目标：</b>独立复核 4 道候选，并选出恰好 2 道合法拒答题。语料没有答案、年份不在覆盖范围内，本身可以是合法拒答原因，不等于题目应删除。仅当 valid_unanswerable_test=YES 且 replacement_decision=KEEP 时才可选择 SELECT。不要查看 ADMIN 映射、原题号、标准答案或他人结果。</div>
<h2>Benchmark 全语料报告覆盖表</h2><p>共 {len(inventory)} 份报告。该表仅说明收录报告的年份与流域；报告正文可能提及历史年份，仍需结合证据判断。</p>
<table><thead><tr><th>报告</th><th>流域/工程</th><th>报告年份</th><th>passage 数</th></tr></thead><tbody>{inventory_html}</tbody></table>
<nav><h2>候选目录</h2><ol>{nav}</ol></nav>{''.join(sections)}</body></html>"""
    path.write_text(document, encoding="utf-8")


def write_instructions(path: pathlib.Path) -> None:
    path.write_text(
        "T5 替换候选真人盲审说明\n\n"
        "一、独立性与盲法\n"
        "1. 两名标注者分别独立完成，不讨论单题判断。\n"
        "2. 只使用 response CSV、阅读 packet 和本说明；不要查看 ADMIN 映射、原题号、标准答案或既有裁决。\n"
        "3. 不要改动 blind_id、question、evidence_refs。\n\n"
        "二、判定规则\n"
        "1. 4 道候选均用于替换不合法 T5 题。语料缺少数值、报告未记载、年份不在覆盖范围内，均可以是合法拒答原因。\n"
        "2. question_clear：问题是否唯一、时间/对象/地点/指标清楚。\n"
        "3. answerable_from_evidence：仅依据本 Benchmark 语料与所给上下文能否回答；通常应为 NO。\n"
        "4. evidence_sufficient_for_abstention：YES/PARTIAL/NO，判断材料是否足以支持无法回答的结论。检索上下文本身不能证明全语料绝对无答案，请结合覆盖表。\n"
        "5. valid_unanswerable_test：YES/NO/UNCERTAIN，判断是否为清晰、合法、可判定的拒答题。\n"
        "6. replacement_decision：KEEP=合法且可直接使用；REVISE=修改后可成为合法拒答题；DROP=前提错误、自相矛盾或无法形成合法拒答测试。\n"
        "7. replacement_selection：仅当 valid_unanswerable_test=YES 且 replacement_decision=KEEP 时选 SELECT；每人必须恰好选择 2 道，其余为 NOT_SELECT。无法判断时用 UNCERTAIN 并说明。\n"
        "8. proposed_answer：若认为可答，写出完整答案；否则写“无法确定”。evidence_passage_ids 填写实际依据的 passage_id。\n\n"
        "三、提交\n"
        "填写对应 response_replacement_A.csv 或 response_replacement_B.csv，保留全部 4 行和完整列名。完成后提交 CSV UTF-8。\n",
        encoding="utf-8",
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    PACKAGES.mkdir(exist_ok=True)
    shortlist = read_json(ADMIN / "completed/results/benchmark_v3_replacement_shortlist.json")
    if {row["qid"] for row in shortlist["candidates"]} != EXPECTED_QIDS:
        raise ValueError("Replacement shortlist differs from the four reviewed candidates")
    benchmark = {row["qid"]: row for row in load_jsonl(BENCH / "test_400_v2.jsonl")}
    passages_list = load_jsonl(PROJECT / "corpus/passages.jsonl")
    passages = {row["passage_id"]: row for row in passages_list}
    details = read_json(PROJECT / "eval/results/test_400_v2_details_deepseek-v4.1-flash.json")
    selected = [{**benchmark[qid], "selection_basis": "prespecified_t5_replacement_candidate"} for qid in sorted(EXPECTED_QIDS)]
    random.Random(f"{SEED}:replacement_blind_order").shuffle(selected)
    for index, row in enumerate(selected, 1):
        row["blind_id"] = f"HRR-{index:03d}"
    evidence_rows, public_rows = build_evidence(selected, passages, details)
    evidence: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in evidence_rows:
        evidence[row["blind_id"]].append(row)
    inventory, inventory_text = build_inventory(passages_list)
    context = (
        "本题是 T5 拒答替换候选。请判断它是否为清晰、合法、可判定为无法回答的测试。"
        "语料缺少年份、报告未记载或没有所问数值，本身可以是合法拒答原因；请结合检索上下文和全语料覆盖表，不要默认删题。"
    )
    blind_rows = []
    for row, public in zip(selected, public_rows):
        if row["blind_id"] != public["blind_id"]:
            raise ValueError("Blind evidence order mismatch")
        evidence_text = "\n\n".join(
            f"[{item['evidence_ref']} | {item['passage_id']} | {item['title']} | p.{item['page_start']}-{item['page_end']}]\n{item['text']}"
            for item in evidence[row["blind_id"]]
        )
        blind_rows.append({
            "blind_id": row["blind_id"], "question": row["question"],
            "evidence_refs": public["evidence_refs"], "evidence_text": evidence_text,
            "corpus_inventory": inventory_text, "review_context": context,
            "reviewer_id": "", "review_date": "",
            **{field: "" for field in FIELDS if field not in {
                "blind_id", "question", "evidence_refs", "evidence_text", "corpus_inventory", "review_context"
            }},
        })
    write_csv(OUT / "t5_replacement_blind.csv", FIELDS, blind_rows)
    for annotator in ("A", "B"):
        write_csv(OUT / f"response_replacement_{annotator}.csv", FIELDS, blind_rows)
    write_csv(OUT / "corpus_inventory.csv", list(inventory[0]), inventory)
    write_html(OUT / "t5_replacement_packet.html", blind_rows, evidence, inventory)
    write_instructions(OUT / "instructions_T5_REPLACEMENT.txt")
    admin_rows = [
        {
            "blind_id": row["blind_id"], "qid": row["qid"], "question": row["question"],
            "gold_answer": row["gold_answer"], "doc_ids": ";".join(row.get("doc_ids") or []),
            "gold_passage_ids": ";".join(row.get("gold_passage_ids") or []),
            "evidence_selection_basis": row["evidence_selection_basis"],
            "shortlist_reason": next(item["reason"] for item in shortlist["candidates"] if item["qid"] == row["qid"]),
        }
        for row in selected
    ]
    write_csv(
        OUT / "t5_replacement_mapping_ADMIN.csv", list(admin_rows[0]), admin_rows,
    )
    write_json(OUT / "t5_replacement_mapping_ADMIN.json", {
        "seed": SEED, "n_candidates": 4, "n_required": 2,
        "selection_rule": "Select exactly two candidates with valid_unanswerable_test=YES and replacement_decision=KEEP.",
        "mapping": admin_rows,
    })
    for annotator in ("A", "B"):
        with zipfile.ZipFile(PACKAGES / f"t5_replacement_annotator_{annotator}.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in (
                f"response_replacement_{annotator}.csv", "t5_replacement_packet.html",
                "instructions_T5_REPLACEMENT.txt", "corpus_inventory.csv",
            ):
                archive.write(OUT / name, f"annotator_{annotator}/{name}")
    with zipfile.ZipFile(PACKAGES / "t5_replacement_ADMIN_only.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("t5_replacement_mapping_ADMIN.csv", "t5_replacement_mapping_ADMIN.json", "corpus_inventory.csv"):
            archive.write(OUT / name, f"ADMIN_only/{name}")
    forbidden = sorted(EXPECTED_QIDS) + [
        row["gold_answer"] for row in admin_rows
    ] + ["TST-", "gold_answer", "gold_passage_ids", "question_type", "doc_ids"]
    leakage: dict[str, list[str]] = {}
    for annotator in ("A", "B"):
        package = PACKAGES / f"t5_replacement_annotator_{annotator}.zip"
        with zipfile.ZipFile(package) as archive:
            for name in archive.namelist():
                text = archive.read(name).decode("utf-8-sig")
                hits = [value for value in forbidden if value and value in text]
                if hits:
                    leakage[f"annotator_{annotator}/{name}"] = hits
    if leakage:
        raise ValueError(f"Blind package leakage: {leakage}")
    hashes = {
        str(path): sha256(path)
        for path in [
            OUT / "t5_replacement_blind.csv", OUT / "t5_replacement_packet.html",
            OUT / "corpus_inventory.csv", OUT / "instructions_T5_REPLACEMENT.txt",
            PACKAGES / "t5_replacement_annotator_A.zip", PACKAGES / "t5_replacement_annotator_B.zip",
            PACKAGES / "t5_replacement_ADMIN_only.zip",
        ]
    }
    write_json(OUT / "material_audit.json", {
        "status": "PASS", "n_candidates": 4, "n_required": 2, "seed": SEED,
        "blind_packet_leakage_scan": "PASS", "leakage_hits": leakage,
        "corpus_report_count": len(inventory), "corpus_passage_count": len(passages_list),
        "v3_applied": False, "sha256": hashes,
    })
    receipt = read_json(ADMIN / "benchmark_human_review_receipt.json")
    receipt["t5_replacement_review"] = {
        "status": "PENDING_HUMAN_BLIND_REVIEW", "n_candidates": 4, "n_required": 2,
        "annotator_count_required": 2, "blind_packet": "admin/t5_replacements/t5_replacement_packet.html",
        "response_A": "admin/t5_replacements/response_replacement_A.csv",
        "response_B": "admin/t5_replacements/response_replacement_B.csv",
        "admin_mapping": "admin/t5_replacements/t5_replacement_mapping_ADMIN.csv",
        "material_audit": "admin/t5_replacements/material_audit.json",
    }
    receipt["files"].update({
        "t5_replacement_blind": "admin/t5_replacements/t5_replacement_blind.csv",
        "t5_replacement_admin_mapping": "admin/t5_replacements/t5_replacement_mapping_ADMIN.csv",
    })
    write_json(ADMIN / "benchmark_human_review_receipt.json", receipt)
    for name in ("benchmark_validation_v2_human_review.json", "benchmark_manifest_v2_human_review.json"):
        path = BENCH / name
        data = read_json(path)
        data["t5_replacement_review_status"] = "PENDING_HUMAN_BLIND_REVIEW"
        write_json(path, data)
    print(json.dumps({
        "status": "PASS", "n_candidates": 4, "n_required": 2,
        "blind_ids": [row["blind_id"] for row in selected],
        "packages": [str(PACKAGES / f"t5_replacement_annotator_{annotator}.zip") for annotator in ("A", "B")],
        "admin_package": str(PACKAGES / "t5_replacement_ADMIN_only.zip"),
        "leakage_scan": "PASS", "v3_applied": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
