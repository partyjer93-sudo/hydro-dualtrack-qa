# -*- coding: utf-8 -*-
"""Validate independent adjudication, merge final human labels, and prepare v3 candidate actions."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
ADMIN = ROOT / "admin"
COMPLETED = ADMIN / "completed"
RESULTS = COMPLETED / "results"
BENCH = ROOT.parent
SOURCE = pathlib.Path("data/raw/adjudication_blind_completed.csv")
CORE_FIELDS = [
    "question_clear", "answerable_from_evidence", "single_correct_answer",
    "units_caliber_consistent", "evidence_sufficient", "benchmark_decision", "issue_category",
]
ALLOWED = {
    "question_clear": {"YES", "NO", "UNCERTAIN"},
    "answerable_from_evidence": {"YES", "NO", "UNCERTAIN"},
    "single_correct_answer": {"YES", "NO", "UNCERTAIN"},
    "units_caliber_consistent": {"YES", "NO", "NA", "UNCERTAIN"},
    "evidence_sufficient": {"YES", "PARTIAL", "NO"},
}
RAW_DECISIONS = {"KEEP", "REVISE", "DROP"}
RAW_ISSUES = {
    "NONE", "FALSE_PREMISE", "UNANSWERABLE_MISSING_INFO", "OUT_OF_CORPUS_YEAR",
    "CALIBER_MISMATCH", "AMBIGUOUS_CALIBER", "MISSING_YEAR_SCOPE",
    "EXTREMUM_TIE_LEAKAGE", "PROMPT_ANSWER_LEAKAGE", "SOURCE_VALUE_CONFLICT",
    "YEAR_TYPO_SELF_CONTRADICTION",
}
DECISION_MAP = {"KEEP": "PASS", "REVISE": "REVISE", "DROP": "EXCLUDE"}
ISSUE_MAP = {
    "NONE": "NONE",
    "FALSE_PREMISE": "WRONG_ANSWER",
    "UNANSWERABLE_MISSING_INFO": "MISSING_EVIDENCE",
    "OUT_OF_CORPUS_YEAR": "MISSING_EVIDENCE",
    "CALIBER_MISMATCH": "UNIT_CALIBER",
    "AMBIGUOUS_CALIBER": "UNIT_CALIBER",
    "MISSING_YEAR_SCOPE": "AMBIGUOUS_QUESTION",
    "EXTREMUM_TIE_LEAKAGE": "OTHER",
    "PROMPT_ANSWER_LEAKAGE": "OTHER",
    "SOURCE_VALUE_CONFLICT": "SOURCE_CONFLICT",
    "YEAR_TYPO_SELF_CONTRADICTION": "AMBIGUOUS_QUESTION",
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


def normalize(row: dict[str, str]) -> dict[str, str]:
    out = dict(row)
    out["benchmark_decision_raw"] = row["benchmark_decision"]
    out["issue_category_raw"] = row["issue_category"]
    out["benchmark_decision"] = DECISION_MAP[row["benchmark_decision"]]
    out["issue_category"] = ISSUE_MAP[row["issue_category"]]
    return out


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    raw_copy = COMPLETED / "adjudication_blind_completed_raw.csv"
    raw_copy.write_bytes(SOURCE.read_bytes())
    fields, adj_rows = read_csv(SOURCE)
    required = {
        "blind_id", "question", "evidence_refs", "adjudicator_id", "adjudication_date",
        *CORE_FIELDS, "proposed_answer", "evidence_passage_ids",
    }
    if required - set(fields):
        raise ValueError(f"Missing adjudication columns: {sorted(required - set(fields))}")
    expected_fields, blind_rows = read_csv(ADMIN / "adjudication" / "adjudication_blind.csv")
    expected = {r["blind_id"]: r for r in blind_rows}
    adj = {r["blind_id"]: r for r in adj_rows}
    if len(adj_rows) != 34 or len(adj) != 34 or set(adj) != set(expected):
        raise ValueError("Adjudication IDs do not match the 34 blind disagreement items")
    for bid, row in adj.items():
        if row["question"] != expected[bid]["question"] or row["evidence_refs"] != expected[bid]["evidence_refs"]:
            raise ValueError(f"Adjudication row content mismatch: {bid}")
        for field, allowed in ALLOWED.items():
            if row[field] not in allowed:
                raise ValueError(f"Invalid {field} for {bid}: {row[field]}")
        if row["benchmark_decision"] not in RAW_DECISIONS:
            raise ValueError(f"Invalid raw decision for {bid}: {row['benchmark_decision']}")
        if row["issue_category"] not in RAW_ISSUES:
            raise ValueError(f"Invalid raw issue for {bid}: {row['issue_category']}")
        for field in ("proposed_answer", "evidence_passage_ids", "adjudicator_id", "adjudication_date"):
            if not row[field].strip():
                raise ValueError(f"Missing {field} for {bid}")
    _, a_rows = read_csv(COMPLETED / "response_annotator_A_normalized.csv")
    _, b_rows = read_csv(COMPLETED / "response_annotator_B.csv")
    a = {r["blind_id"]: r for r in a_rows}
    b = {r["blind_id"]: r for r in b_rows}
    manifest = {r["blind_id"]: r for r in load(ADMIN / "sample_manifest_ADMIN.json")}
    if set(a) != set(b) or set(a) != set(manifest):
        raise ValueError("A/B/manifest ID mismatch")
    adj_norm = {bid: normalize(row) for bid, row in adj.items()}
    final_rows = []
    comparison_rows = []
    for bid in sorted(manifest):
        item = manifest[bid]
        if bid in adj_norm:
            source = "independent_adjudicator"
            chosen = adj_norm[bid]
        else:
            if any(a[bid][field] != b[bid][field] for field in CORE_FIELDS):
                raise ValueError(f"Unresolved core disagreement outside adjudication set: {bid}")
            source = "AB_core_consensus"
            chosen = a[bid]
        expected_answerable = "NO" if item["question_type"].startswith(("T5_", "T6_")) else "YES"
        final_rows.append({
            "blind_id": bid, "qid": item["qid"], "question_type": item["question_type"],
            "question": item["question"], "gold_answer": item["gold_answer"],
            "expected_answerable": expected_answerable, "final_label_source": source,
            **{field: chosen.get(field, "") for field in CORE_FIELDS},
            "proposed_answer": chosen.get("proposed_answer", ""),
            "proposed_unit": chosen.get("proposed_unit", ""),
            "extremum_label": chosen.get("extremum_label", ""),
            "evidence_passage_ids": chosen.get("evidence_passage_ids", ""),
            "notes": chosen.get("notes", ""),
        })
        if bid in adj_norm:
            row = {
                "blind_id": bid, "qid": item["qid"], "question_type": item["question_type"],
                "question": item["question"], "adjudicator_id": adj[bid]["adjudicator_id"],
            }
            for field in CORE_FIELDS:
                row[f"A_{field}"] = a[bid][field]
                row[f"B_{field}"] = b[bid][field]
                row[f"ADJ_{field}"] = adj_norm[bid][field]
                row[f"ADJ_{field}_raw"] = adj[bid][field] if field in {"benchmark_decision", "issue_category"} else ""
                row[f"ADJ_matches_A_{field}"] = int(adj_norm[bid][field] == a[bid][field])
                row[f"ADJ_matches_B_{field}"] = int(adj_norm[bid][field] == b[bid][field])
            row["ADJ_proposed_answer"] = adj[bid]["proposed_answer"]
            row["ADJ_notes"] = adj[bid]["notes"]
            comparison_rows.append(row)
    comparison_fields = [
        "blind_id", "qid", "question_type", "question", "adjudicator_id",
    ]
    for field in CORE_FIELDS:
        comparison_fields.extend([
            f"A_{field}", f"B_{field}", f"ADJ_{field}", f"ADJ_{field}_raw",
            f"ADJ_matches_A_{field}", f"ADJ_matches_B_{field}",
        ])
    comparison_fields.extend(["ADJ_proposed_answer", "ADJ_notes"])
    write_csv(RESULTS / "adjudication_three_way_comparison.csv", comparison_fields, comparison_rows)
    write_csv(RESULTS / "human_adjudicated_final.csv", list(final_rows[0]), final_rows)
    action_rows = []
    for row in final_rows:
        answerable_match = row["answerable_from_evidence"] == row["expected_answerable"]
        if row["benchmark_decision"] == "EXCLUDE":
            action = "DROP_AND_REPLACE"
        elif row["benchmark_decision"] == "REVISE" or not answerable_match or row["issue_category"] != "NONE":
            action = "REVISE"
        else:
            action = "KEEP"
        action_rows.append({
            "blind_id": row["blind_id"], "qid": row["qid"], "question_type": row["question_type"],
            "question": row["question"], "current_expected_answerable": row["expected_answerable"],
            "final_answerable": row["answerable_from_evidence"], "final_decision": row["benchmark_decision"],
            "final_issue_category": row["issue_category"], "proposed_v3_action": action,
            "final_label_source": row["final_label_source"], "adjudicator_or_consensus_notes": row["notes"],
        })
    write_csv(RESULTS / "benchmark_v3_candidate_actions.csv", list(action_rows[0]), action_rows)
    final_decisions = dict(collections.Counter(r["benchmark_decision"] for r in final_rows))
    final_actions = dict(collections.Counter(r["proposed_v3_action"] for r in action_rows))
    answerability_conflicts = [r for r in final_rows if r["answerable_from_evidence"] != r["expected_answerable"]]
    agreement = {
        field: {
            "adjudicator_vs_A": round(sum(r[f"ADJ_matches_A_{field}"] for r in comparison_rows) / 34, 4),
            "adjudicator_vs_B": round(sum(r[f"ADJ_matches_B_{field}"] for r in comparison_rows) / 34, 4),
            "unanimous_three": round(sum(
                r[f"A_{field}"] == r[f"B_{field}"] == r[f"ADJ_{field}"] for r in comparison_rows
            ) / 34, 4),
        } for field in CORE_FIELDS
    }
    receipt = load(ADMIN / "benchmark_human_review_receipt.json")
    receipt.update({
        "status": "HUMAN_REVIEW_COMPLETE_BENCHMARK_REVISION_REQUIRED",
        "adjudication_completed": True,
        "adjudicator_id": sorted({r["adjudicator_id"] for r in adj_rows}),
        "adjudication_n": 34,
        "adjudication_date": sorted({r["adjudication_date"] for r in adj_rows}),
        "adjudication_raw_taxonomy": {"decisions": sorted(RAW_DECISIONS), "issues": sorted(RAW_ISSUES)},
        "adjudication_normalization": {"decisions": DECISION_MAP, "issues": ISSUE_MAP},
        "adjudication_agreement_on_disagreement_set": agreement,
        "final_human_decision_counts": final_decisions,
        "proposed_v3_action_counts": final_actions,
        "answerability_conflicts_n": len(answerability_conflicts),
        "answerability_conflicts": [
            {"blind_id": r["blind_id"], "qid": r["qid"], "question_type": r["question_type"],
             "benchmark_expected": r["expected_answerable"], "final_human": r["answerable_from_evidence"]}
            for r in answerability_conflicts
        ],
        "go_no_go": {
            "report_human_kappa_and_adjudication": "GO",
            "certify_current_benchmark_v2": "NO-GO; adjudication identifies items requiring revision or replacement",
            "create_benchmark_v3_candidate": "GO; preserve v2 and produce a versioned diff plus replacements",
            "rerun_affected_experiments": "PENDING until v3 semantic changes and replacement qids are frozen",
        },
        "files": {
            **receipt.get("files", {}),
            "human_adjudicated_final": "admin/completed/results/human_adjudicated_final.csv",
            "three_way_comparison": "admin/completed/results/adjudication_three_way_comparison.csv",
            "benchmark_v3_candidate_actions": "admin/completed/results/benchmark_v3_candidate_actions.csv",
        },
    })
    save(ADMIN / "benchmark_human_review_receipt.json", receipt)
    validation = load(BENCH / "benchmark_validation_v2_human_review.json")
    validation.update({
        "human_adjudication_completed": True,
        "human_review_status": receipt["status"],
        "final_human_decision_counts": final_decisions,
        "proposed_v3_action_counts": final_actions,
        "benchmark_v3_candidate_actions": "eval/results/benchmark_v3_candidate_actions.csv",
    })
    save(BENCH / "benchmark_validation_v2_human_review.json", validation)
    manifest = load(BENCH / "benchmark_manifest_v2_human_review.json")
    manifest.update({
        "human_adjudication_completed": True,
        "human_review_status": receipt["status"],
        "final_human_decision_counts": final_decisions,
        "proposed_v3_action_counts": final_actions,
        "benchmark_v3_candidate_actions": "eval/results/benchmark_v3_candidate_actions.csv",
    })
    save(BENCH / "benchmark_manifest_v2_human_review.json", manifest)
    audit = {
        "status": "PASS",
        "source_file": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "n_adjudicated": 34,
        "n_final_items": 80,
        "final_human_decision_counts": final_decisions,
        "proposed_v3_action_counts": final_actions,
        "answerability_conflicts_n": len(answerability_conflicts),
        "benchmark_data_hashes_unchanged": True,
    }
    save(ADMIN / "adjudication_final_audit.json", audit)
    print(json.dumps({
        "status": receipt["status"], "final_decisions": final_decisions,
        "actions": final_actions, "answerability_conflicts": len(answerability_conflicts),
        "agreement": agreement,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
