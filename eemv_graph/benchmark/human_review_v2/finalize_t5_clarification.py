# -*- coding: utf-8 -*-
"""Validate T5 clarification, finalize human labels, and prepare versioned v3 patch candidates."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
ADMIN = ROOT / "admin"
RESULTS = ADMIN / "completed" / "results"
BENCH = ROOT.parent
SOURCE = pathlib.Path("data/raw/t5_clarification_blind_completed.csv")
ALLOWED = {
    "question_clear": {"YES", "NO", "UNCERTAIN"},
    "answerable_from_evidence": {"YES", "NO", "UNCERTAIN"},
    "single_correct_answer": {"YES", "NO", "UNCERTAIN"},
    "units_caliber_consistent": {"YES", "NO", "NA", "UNCERTAIN"},
    "evidence_sufficient_for_abstention": {"YES", "PARTIAL", "NO"},
    "valid_unanswerable_test": {"YES", "NO", "UNCERTAIN"},
    "clarified_decision": {"KEEP", "REVISE", "DROP"},
    "issue_category": {
        "NONE", "UNANSWERABLE_MISSING_INFO", "OUT_OF_CORPUS_YEAR", "FALSE_PREMISE",
        "YEAR_TYPO_SELF_CONTRADICTION", "AMBIGUOUS_QUESTION", "SOURCE_CONFLICT", "OTHER",
    },
}
DECISION_MAP = {"KEEP": "PASS", "REVISE": "REVISE", "DROP": "EXCLUDE"}
EXPECTED_REVISION_QIDS = {"TST-243", "TST-208", "TST-158", "TST-301", "TST-242", "TST-300", "TST-318", "TST-166"}
EXPECTED_DROP_QIDS = {"TST-352", "TST-336"}
EXPECTED_REPLACEMENT_QIDS = {"TST-324", "TST-329", "TST-337", "TST-342"}
PATCHES: dict[str, dict[str, Any]] = {
    "TST-243": {
        "question": "2019年三峡左右岸电站厂房高程67m水轮机层垂直位移年变化量上限与截至12月累计沉降上限分别为多少mm？",
        "gold_answer": "垂直位移年变化量上限为1.53mm；截至12月累计沉降上限为15.74mm。",
        "gold_num_val": None, "gold_unit": "", "required_keywords": ["垂直位移年变化量上限1.53mm", "累计沉降上限15.74mm"], "strict_required_keywords": None,
        "reason": "Avoid comparing an annual increment with a multi-year cumulative quantity; request both values without a cross-caliber maximum.",
    },
    "TST-208": {
        "question": "按2020年报和2021年报正文直接标注的2020年/2021年库区干流段（江津至大坝）累计淤积泥沙值，两年相差多少万m³（不解释为当年增量）？",
        "gold_answer": "4160万m³（2020年为10657万m³，2021年为6497万m³）",
        "gold_num_val": 4160.0, "gold_unit": "万m³", "required_keywords": [], "strict_required_keywords": None,
        "reason": "Lock the report-year cumulative-value caliber and exclude annual-increment or since-impoundment interpretations.",
    },
    "TST-158": {
        "question": "2024年太湖局水文局（信息中心）开展太湖及河网代表站水位日常化水位预报时，共涉及几个河网代表站？",
        "gold_answer": "8个", "gold_num_val": 8.0, "gold_unit": "个", "required_keywords": [], "strict_required_keywords": None,
        "reason": "Add the missing report year because the station count differs across annual reports.",
    },
    "TST-301": {
        "question": "2024年太湖局水文局（信息中心）全年编制并报送的水情月报、汛情快报、台风防御动态三类材料中，编制期数最多的是哪一类或哪几类，各为多少期？",
        "gold_answer": "水情月报与汛情快报并列最多，均为12期",
        "gold_num_val": 12.0, "gold_unit": "期", "required_keywords": [], "strict_required_keywords": ["水情月报", "汛情快报"],
        "reason": "Remove the answer-structure hint '并列最多的是哪两类' while preserving tied extrema.",
    },
    "TST-242": {
        "question": "2024年九龙江北溪支流雁石溪东兴水位站、西溪郑店水文站、北溪浦南水文站的年最高水位分别是多少米？",
        "gold_answer": "雁石溪东兴水位站321.03米，西溪郑店水文站6.13米，北溪浦南水文站8.91米。",
        "gold_num_val": None, "gold_unit": "",
        "required_keywords": ["雁石溪东兴水位站321.03米", "西溪郑店水文站6.13米", "北溪浦南水文站8.91米"],
        "strict_required_keywords": None,
        "reason": "Avoid ranking absolute water levels across sites with different vertical datums; request the three reported values instead.",
    },
    "TST-300": {
        "question": "2019年三峡集团长江鲟人工繁殖获得的孵化仔鱼约多少万尾，2020年成功孵化鱼苗多少万尾，两者合计约多少万尾？",
        "gold_answer": "2019年孵化仔鱼约5万尾，2020年孵化鱼苗15万尾，合计约20万尾。",
        "gold_num_val": 20.0, "gold_unit": "万尾",
        "required_keywords": ["孵化仔鱼", "5万尾", "15万尾", "20万尾"], "strict_required_keywords": None,
        "reason": "Define the aggregation caliber as hatched larvae/fry and preserve approximate quantities.",
    },
    "TST-318": {
        "question": "2018—2019年度岁修，三峡电站发变电主设备完成的C级检修与D级检修中，检修数量最大的是哪个分项，数值为多少台次？",
        "gold_answer": "C级检修最大，为19台次", "gold_num_val": 19.0, "gold_unit": "台次",
        "required_keywords": [], "strict_required_keywords": ["C级检修"],
        "reason": "Remove the two numeric answers from the question to eliminate direct answer leakage.",
    },
    "TST-166": {
        "question": "分别采用2020年报和2021年报正文直接记载的年度来水总量（不混用2021年报回溯的2020年同期值），2020年与2021年三峡水库来水总量相差多少亿m³？",
        "gold_answer": "710.48亿m³（2020年为5246.88亿m³，2021年为4536.4亿m³）",
        "gold_num_val": 710.48, "gold_unit": "亿m³", "required_keywords": [], "strict_required_keywords": None,
        "reason": "Make the cross-report source-adjudication rule explicit because the 2021 report restates 2020 as 5247.8亿m³.",
    },
}


def load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: pathlib.Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: pathlib.Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: pathlib.Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    (RESULTS / "t5_clarification_completed_raw.csv").write_bytes(SOURCE.read_bytes())
    fields, rows = read_csv(SOURCE)
    required = {"blind_id", "question", "evidence_refs", "adjudicator_id", "adjudication_date", *ALLOWED, "proposed_answer", "evidence_passage_ids"}
    if required - set(fields):
        raise ValueError(f"Missing columns: {sorted(required - set(fields))}")
    _, template_rows = read_csv(ADMIN / "t5_clarification" / "t5_clarification_blind.csv")
    template = {r["blind_id"]: r for r in template_rows}
    clarified = {r["blind_id"]: r for r in rows}
    if len(rows) != 20 or len(clarified) != 20 or set(clarified) != set(template):
        raise ValueError("T5 clarification IDs do not match the 20-item blind set")
    for bid, row in clarified.items():
        if row["question"] != template[bid]["question"] or row["evidence_refs"] != template[bid]["evidence_refs"]:
            raise ValueError(f"T5 row content mismatch: {bid}")
        for field, allowed in ALLOWED.items():
            if row[field] not in allowed:
                raise ValueError(f"Invalid {field} for {bid}: {row[field]}")
        for field in ("proposed_answer", "evidence_passage_ids", "adjudicator_id", "adjudication_date"):
            if not row[field].strip():
                raise ValueError(f"Missing {field} for {bid}")
        if row["clarified_decision"] == "KEEP" and row["valid_unanswerable_test"] != "YES":
            raise ValueError(f"KEEP requires valid_unanswerable_test=YES: {bid}")
        if row["clarified_decision"] == "DROP" and row["valid_unanswerable_test"] != "NO":
            raise ValueError(f"DROP requires valid_unanswerable_test=NO: {bid}")
    final_fields, final_rows = read_csv(RESULTS / "human_adjudicated_final.csv")
    final = {r["blind_id"]: r for r in final_rows}
    for bid, row in clarified.items():
        issue = "NONE" if row["clarified_decision"] == "KEEP" else (
            "WRONG_ANSWER" if row["issue_category"] == "FALSE_PREMISE" else
            "AMBIGUOUS_QUESTION" if row["issue_category"] == "YEAR_TYPO_SELF_CONTRADICTION" else
            ISSUE_MAP_FALLBACK(row["issue_category"])
        )
        final[bid].update({
            "question_clear": row["question_clear"],
            "answerable_from_evidence": row["answerable_from_evidence"],
            "single_correct_answer": row["single_correct_answer"],
            "units_caliber_consistent": row["units_caliber_consistent"],
            "evidence_sufficient": row["evidence_sufficient_for_abstention"],
            "benchmark_decision": DECISION_MAP[row["clarified_decision"]],
            "issue_category": issue,
            "proposed_answer": row["proposed_answer"], "proposed_unit": row.get("proposed_unit", ""),
            "extremum_label": row.get("extremum_label", ""),
            "evidence_passage_ids": row["evidence_passage_ids"], "notes": row["notes"],
            "final_label_source": "t5_rubric_clarification",
        })
    final_rows = [final[bid] for bid in sorted(final)]
    write_csv(RESULTS / "human_adjudicated_final.csv", final_fields, final_rows)
    action_rows = []
    patch_rows = []
    for row in final_rows:
        expected = row["expected_answerable"]
        answerable_match = row["answerable_from_evidence"] == expected
        if row["benchmark_decision"] == "EXCLUDE":
            action = "DROP_AND_REPLACE"
        elif row["benchmark_decision"] == "REVISE" or not answerable_match or row["issue_category"] != "NONE":
            action = "REVISE"
        else:
            action = "KEEP"
        action_rows.append({
            "blind_id": row["blind_id"], "qid": row["qid"], "question_type": row["question_type"],
            "question": row["question"], "current_expected_answerable": expected,
            "final_answerable": row["answerable_from_evidence"], "final_decision": row["benchmark_decision"],
            "final_issue_category": row["issue_category"], "proposed_v3_action": action,
            "final_label_source": row["final_label_source"], "adjudicator_or_consensus_notes": row["notes"],
        })
        if action == "REVISE":
            if row["qid"] not in PATCHES:
                raise ValueError(f"Missing exact patch candidate: {row['qid']}")
            patch_rows.append({
                "qid": row["qid"], "action": "REVISE", "question_type": row["question_type"],
                "current_question": row["question"], "proposed_patch": PATCHES[row["qid"]],
                "reason": PATCHES[row["qid"]]["reason"], "requires_rerun": True,
                "status": "CANDIDATE_NOT_APPLIED",
            })
        elif action == "DROP_AND_REPLACE":
            patch_rows.append({
                "qid": row["qid"], "action": "DROP_AND_REPLACE", "question_type": row["question_type"],
                "current_question": row["question"], "proposed_patch": None,
                "reason": row["notes"], "requires_rerun": True, "replacement_required": True,
                "status": "CANDIDATE_NOT_APPLIED",
            })
    write_csv(RESULTS / "benchmark_v3_candidate_actions.csv", list(action_rows[0]), action_rows)
    save(RESULTS / "benchmark_v3_patch_candidates.json", {
        "generated_date": "2026-11-24", "status": "CANDIDATES_NOT_APPLIED",
        "n_patch_candidates": len(patch_rows), "patches": patch_rows,
        "note": "Frozen v2 files are unchanged. Two T5 replacements must be selected and reviewed before freezing v3.",
    })
    benchmark = [json.loads(line) for line in (BENCH / "test_400_v2.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    sampled = {r["qid"] for r in load(ADMIN / "sample_manifest_ADMIN.json")}
    replacement_shortlist = [
        {"qid": r["qid"], "question": r["question"], "gold_answer": r["gold_answer"],
         "reason": "Unsampled T5 candidate with a clear out-of-corpus-year abstention target; requires T5 human review before selection."}
        for r in benchmark if r["question_type"] == "T5_unanswerable" and r["qid"] not in sampled and r["qid"] in {"TST-324", "TST-329", "TST-337", "TST-342"}
    ]
    save(RESULTS / "benchmark_v3_replacement_shortlist.json", {
        "status": "REQUIRES_HUMAN_REVIEW", "n_candidates": len(replacement_shortlist),
        "n_required": 2, "candidates": replacement_shortlist,
    })
    if {r["qid"] for r in patch_rows if r["action"] == "REVISE"} != EXPECTED_REVISION_QIDS:
        raise ValueError("Revision patch qids do not match the human-finalized set")
    if {r["qid"] for r in patch_rows if r["action"] == "DROP_AND_REPLACE"} != EXPECTED_DROP_QIDS:
        raise ValueError("Drop/replacement qids do not match the human-finalized set")
    if {r["qid"] for r in replacement_shortlist} != EXPECTED_REPLACEMENT_QIDS:
        raise ValueError("Replacement shortlist qids do not match the prespecified set")
    final_decisions = dict(collections.Counter(r["benchmark_decision"] for r in final_rows))
    actions = dict(collections.Counter(r["proposed_v3_action"] for r in action_rows))
    if final_decisions != {"PASS": 70, "REVISE": 8, "EXCLUDE": 2}:
        raise ValueError(f"Unexpected final decision counts: {final_decisions}")
    if actions != {"KEEP": 70, "REVISE": 8, "DROP_AND_REPLACE": 2}:
        raise ValueError(f"Unexpected v3 action counts: {actions}")
    receipt = load(ADMIN / "benchmark_human_review_receipt.json")
    receipt.update({
        "status": "HUMAN_REVIEW_COMPLETE_V3_PATCH_CANDIDATES_READY",
        "t5_clarification_completed": True,
        "t5_clarification_n": 20,
        "t5_clarification_decisions": dict(collections.Counter(r["clarified_decision"] for r in rows)),
        "final_human_decision_counts": final_decisions,
        "proposed_v3_action_counts": actions,
        "proposed_v3_action_counts_provisional": None,
        "answerability_conflicts_n": sum(r["answerable_from_evidence"] != r["expected_answerable"] for r in final_rows),
        "go_no_go": {
            "report_human_kappa_adjudication_and_t5_clarification": "GO",
            "certify_current_benchmark_v2": "NO-GO; 8 revisions and 2 replacements are required",
            "apply_v3_patches": "CANDIDATES_READY; not applied to frozen v2",
            "freeze_benchmark_v3": "PENDING selection and human review of two T5 replacements",
            "rerun_affected_experiments": "PENDING v3 freeze",
        },
        "files": {
            **receipt.get("files", {}),
            "benchmark_v3_patch_candidates": "admin/completed/results/benchmark_v3_patch_candidates.json",
            "benchmark_v3_replacement_shortlist": "admin/completed/results/benchmark_v3_replacement_shortlist.json",
        },
    })
    save(ADMIN / "benchmark_human_review_receipt.json", receipt)
    for name in ("benchmark_validation_v2_human_review.json", "benchmark_manifest_v2_human_review.json"):
        path = BENCH / name
        data = load(path)
        data.update({
            "human_review_status": receipt["status"], "t5_clarification_completed": True,
            "final_human_decision_counts": final_decisions, "proposed_v3_action_counts": actions,
            "benchmark_v3_candidate_actions": "benchmark/human_review_v2/admin/completed/results/benchmark_v3_candidate_actions.csv",
            "benchmark_v3_patch_candidates": "benchmark/human_review_v2/admin/completed/results/benchmark_v3_patch_candidates.json",
            "benchmark_v3_replacement_shortlist": "benchmark/human_review_v2/admin/completed/results/benchmark_v3_replacement_shortlist.json",
            "benchmark_v3_candidate_actions_status": "CANDIDATES_NOT_APPLIED",
        })
        save(path, data)
    frozen_manifest = load(BENCH / "benchmark_manifest_v2.json")
    hash_checks = {
        name: {
            "expected": expected,
            "actual": hashlib.sha256((BENCH / name).read_bytes()).hexdigest(),
        }
        for name, expected in frozen_manifest["sha256"].items()
    }
    for name, check in hash_checks.items():
        check["match"] = check["expected"] == check["actual"]
    hashes_unchanged = all(check["match"] for check in hash_checks.values())
    if not hashes_unchanged:
        raise ValueError(f"Frozen Benchmark v2 hash mismatch: {hash_checks}")
    audit = {
        "status": "PASS", "source_file": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "n_t5_clarified": 20, "t5_clarification_decisions": receipt["t5_clarification_decisions"],
        "final_human_decision_counts": final_decisions, "proposed_v3_action_counts": actions,
        "revision_qids": sorted(EXPECTED_REVISION_QIDS), "drop_and_replace_qids": sorted(EXPECTED_DROP_QIDS),
        "replacement_shortlist_qids": sorted(EXPECTED_REPLACEMENT_QIDS),
        "n_patch_candidates": len(patch_rows), "n_replacement_candidates": len(replacement_shortlist),
        "benchmark_data_hashes_unchanged": hashes_unchanged, "benchmark_data_hash_checks": hash_checks,
        "v3_applied": False,
    }
    save(ADMIN / "t5_clarification_completed_audit.json", audit)
    print(json.dumps({
        "status": receipt["status"], "t5_clarification_decisions": receipt["t5_clarification_decisions"],
        "final_decisions": final_decisions, "actions": actions,
        "patch_qids": [r["qid"] for r in patch_rows],
        "replacement_shortlist": [r["qid"] for r in replacement_shortlist],
    }, ensure_ascii=False, indent=2))


def ISSUE_MAP_FALLBACK(value: str) -> str:
    return {
        "AMBIGUOUS_QUESTION": "AMBIGUOUS_QUESTION", "SOURCE_CONFLICT": "SOURCE_CONFLICT", "OTHER": "OTHER",
    }.get(value, "OTHER")


if __name__ == "__main__":
    main()
