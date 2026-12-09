# -*- coding: utf-8 -*-
"""Validate replacement-review submissions without overstating human provenance."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
ADMIN = ROOT / "admin"
BENCH = ROOT.parent
PROJECT = BENCH.parent
OUT = ADMIN / "t5_replacements"
COMPLETED = OUT / "completed"
SOURCE_A = ROOT / "t5_replacement_annotator_A/annotator_A/response_replacement_A.csv"
SOURCE_B = ROOT / "packages/response_replacement_B_已标注.csv"
LABEL_FIELDS = [
    "question_clear", "answerable_from_evidence", "single_correct_answer",
    "units_caliber_consistent", "evidence_sufficient_for_abstention",
    "valid_unanswerable_test", "replacement_decision", "replacement_selection",
    "issue_category",
]
ALLOWED = {
    "question_clear": {"YES", "NO", "UNCERTAIN"},
    "answerable_from_evidence": {"YES", "NO", "UNCERTAIN"},
    "single_correct_answer": {"YES", "NO", "UNCERTAIN"},
    "units_caliber_consistent": {"YES", "NO", "NA", "UNCERTAIN"},
    "evidence_sufficient_for_abstention": {"YES", "PARTIAL", "NO"},
    "valid_unanswerable_test": {"YES", "NO", "UNCERTAIN"},
    "replacement_decision": {"KEEP", "REVISE", "DROP"},
    "replacement_selection": {"SELECT", "NOT_SELECT", "UNCERTAIN"},
    "issue_category": {
        "NONE", "UNANSWERABLE_MISSING_INFO", "OUT_OF_CORPUS_YEAR", "FALSE_PREMISE",
        "YEAR_TYPO_SELF_CONTRADICTION", "AMBIGUOUS_QUESTION", "SOURCE_CONFLICT", "OTHER",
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


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_ai_reviewer(reviewer_id: str) -> bool:
    normalized = reviewer_id.strip().upper()
    return normalized.startswith("AI_") or normalized in {"AI", "CHATGPT", "GPT", "LLM"}


def validate(path: pathlib.Path, template: dict[str, dict[str, str]]) -> tuple[list[str], list[dict[str, str]]]:
    fields, rows = read_csv(path)
    required = set(template[next(iter(template))]) | {"reviewer_id", "review_date"}
    if required - set(fields):
        raise ValueError(f"Missing columns in {path}: {sorted(required - set(fields))}")
    by_id = {row["blind_id"]: row for row in rows}
    if len(rows) != 4 or len(by_id) != 4 or set(by_id) != set(template):
        raise ValueError(f"Blind IDs do not match the four-item template: {path}")
    for blind_id, row in by_id.items():
        for field in ("question", "evidence_refs", "evidence_text", "corpus_inventory", "review_context"):
            if row[field] != template[blind_id][field]:
                raise ValueError(f"Template content mismatch: {path} / {blind_id} / {field}")
        for field, allowed in ALLOWED.items():
            if row[field] not in allowed:
                raise ValueError(f"Invalid {field}: {path} / {blind_id} / {row[field]}")
        for field in ("reviewer_id", "review_date", "proposed_answer", "evidence_passage_ids", "notes"):
            if not row[field].strip():
                raise ValueError(f"Missing {field}: {path} / {blind_id}")
        if row["replacement_selection"] == "SELECT" and not (
            row["valid_unanswerable_test"] == "YES" and row["replacement_decision"] == "KEEP"
        ):
            raise ValueError(f"SELECT requires valid_unanswerable_test=YES and KEEP: {path} / {blind_id}")
    selected = [row["blind_id"] for row in rows if row["replacement_selection"] == "SELECT"]
    if len(selected) != 2:
        raise ValueError(f"Each reviewer must select exactly two candidates: {path} / {selected}")
    return fields, [by_id[blind_id] for blind_id in sorted(by_id)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-human-confirmed", action="store_true")
    parser.add_argument("--pi-confirm-b", action="store_true")
    args = parser.parse_args()
    COMPLETED.mkdir(exist_ok=True)
    raw_a = COMPLETED / "response_replacement_A_raw.csv"
    raw_b = COMPLETED / "response_replacement_B_raw.csv"
    raw_a.write_bytes(SOURCE_A.read_bytes())
    raw_b.write_bytes(SOURCE_B.read_bytes())
    _, template_rows = read_csv(OUT / "t5_replacement_blind.csv")
    template = {row["blind_id"]: row for row in template_rows}
    _, rows_a = validate(raw_a, template)
    _, rows_b = validate(raw_b, template)
    mapping = {row["blind_id"]: row for row in load(OUT / "t5_replacement_mapping_ADMIN.json")["mapping"]}
    a_by_id = {row["blind_id"]: row for row in rows_a}
    b_by_id = {row["blind_id"]: row for row in rows_b}
    comparison_rows = []
    for blind_id in sorted(template):
        row_a = a_by_id[blind_id]
        row_b = b_by_id[blind_id]
        agreements = [field for field in LABEL_FIELDS if row_a[field] == row_b[field]]
        disagreements = [field for field in LABEL_FIELDS if row_a[field] != row_b[field]]
        comparison_rows.append({
            "blind_id": blind_id, "qid": mapping[blind_id]["qid"], "question": row_a["question"],
            "A_reviewer_id": row_a["reviewer_id"], "B_reviewer_id": row_b["reviewer_id"],
            **{f"A_{field}": row_a[field] for field in LABEL_FIELDS},
            **{f"B_{field}": row_b[field] for field in LABEL_FIELDS},
            "agreement_fields": ";".join(agreements), "disagreement_fields": ";".join(disagreements),
            "A_notes": row_a["notes"], "B_notes": row_b["notes"],
        })
    write_csv(COMPLETED / "replacement_comparison.csv", list(comparison_rows[0]), comparison_rows)
    selected_a = {mapping[row["blind_id"]]["qid"] for row in rows_a if row["replacement_selection"] == "SELECT"}
    selected_b = {mapping[row["blind_id"]]["qid"] for row in rows_b if row["replacement_selection"] == "SELECT"}
    valid_qids = {
        mapping[row["blind_id"]]["qid"] for row in rows_a
        if row["valid_unanswerable_test"] == "YES" and row["replacement_decision"] == "KEEP"
    }
    valid_qids &= {
        mapping[row["blind_id"]]["qid"] for row in rows_b
        if row["valid_unanswerable_test"] == "YES" and row["replacement_decision"] == "KEEP"
    }
    agreement = {
        field: {
            "n_agree": sum(a_by_id[bid][field] == b_by_id[bid][field] for bid in sorted(template)),
            "n": 4,
            "observed_agreement": sum(a_by_id[bid][field] == b_by_id[bid][field] for bid in sorted(template)) / 4,
        }
        for field in LABEL_FIELDS
    }
    ai_label_a = is_ai_reviewer(rows_a[0]["reviewer_id"])
    ai_label_b = is_ai_reviewer(rows_b[0]["reviewer_id"])
    ai_a = ai_label_a and not args.a_human_confirmed
    ai_b = ai_label_b
    blockers = []
    if ai_a:
        blockers.append(f"A reviewer_id explicitly identifies an AI reviewer: {rows_a[0]['reviewer_id']}")
    if ai_b:
        blockers.append(f"B reviewer_id explicitly identifies an AI reviewer: {rows_b[0]['reviewer_id']}")
    if len(valid_qids) < 2:
        blockers.append("Fewer than two candidates are valid KEEP items in both submissions")
    if args.pi_confirm_b:
        if blockers:
            raise ValueError(f"Cannot apply PI-confirmed B selection while blockers remain: {blockers}")
        if not selected_b or not selected_b <= valid_qids:
            raise ValueError("PI-confirmed B selection is not a valid KEEP subset")
        status = "COMPLETE_PI_CONFIRMED_SELECTION_READY"
        final_selected = sorted(selected_b)
        resolution = {
            "method": "PI_CONFIRMED_B_SELECTION",
            "confirmed_date": "2026-11-24",
            "selected_qids": final_selected,
            "selection_disagreement_resolved": selected_a != selected_b,
            "A_human_identity_confirmed_by_user": args.a_human_confirmed,
            "note": "The PI explicitly confirmed B's two selections; no two-reviewer consensus is claimed.",
        }
    else:
        if selected_a != selected_b:
            blockers.append("The two selection sets differ; no candidate is selected by both reviewers")
        status = "BLOCKED_PROVENANCE_AND_SELECTION" if blockers else "COMPLETE_CONSENSUS_SELECTION_READY"
        final_selected = sorted(selected_a & selected_b) if not blockers else []
        resolution = None
    audit = {
        "status": status,
        "n_candidates": 4,
        "source_A": str(SOURCE_A), "source_A_sha256": sha256(SOURCE_A),
        "source_B": str(SOURCE_B), "source_B_sha256": sha256(SOURCE_B),
        "raw_A_sha256": sha256(raw_a), "raw_B_sha256": sha256(raw_b),
        "reviewer_A": rows_a[0]["reviewer_id"], "reviewer_B": rows_b[0]["reviewer_id"],
        "A_ai_label_present": ai_label_a, "B_ai_label_present": ai_label_b,
        "A_is_ai": ai_a, "B_is_ai": ai_b,
        "A_human_identity_confirmed_by_user": args.a_human_confirmed,
        "human_reviewer_count": sum(not ai for ai in (ai_a, ai_b)),
        "selected_qids_A": sorted(selected_a), "selected_qids_B": sorted(selected_b),
        "selection_overlap": sorted(selected_a & selected_b),
        "valid_keep_qids_both": sorted(valid_qids),
        "final_selected_qids": final_selected,
        "resolution": resolution,
        "raw_agreement": agreement,
        "blockers": blockers,
        "interpretation": (
            "Both reviewers are human per the user's explicit identity confirmation. All four candidates are valid; the PI explicitly confirmed B's two selections to resolve the disagreement."
            if status == "COMPLETE_PI_CONFIRMED_SELECTION_READY"
            else "Both submissions find all four candidates valid, but selection preferences differ. No automatic replacement selection or v3 freeze is authorized."
        ),
        "v3_applied": False,
    }
    save(COMPLETED / "replacement_review_audit.json", audit)
    receipt = load(ADMIN / "benchmark_human_review_receipt.json")
    review = receipt.get("t5_replacement_review", {})
    review.update({
        "status": status,
        "completed": not blockers,
        "submitted_A": str(SOURCE_A), "submitted_B": str(SOURCE_B),
        "reviewer_A": rows_a[0]["reviewer_id"], "reviewer_B": rows_b[0]["reviewer_id"],
        "human_reviewer_count": audit["human_reviewer_count"],
        "A_human_identity_confirmed_by_user": args.a_human_confirmed,
        "selected_qids_A": sorted(selected_a), "selected_qids_B": sorted(selected_b),
        "selection_overlap": sorted(selected_a & selected_b),
        "valid_keep_qids_both": sorted(valid_qids),
        "final_selected_qids": final_selected,
        "resolution": resolution,
        "blockers": blockers,
        "comparison": "admin/t5_replacements/completed/replacement_comparison.csv",
        "audit": "admin/t5_replacements/completed/replacement_review_audit.json",
        "required_next_action": (
            "Apply the eight revisions and two PI-confirmed replacements, then validate and freeze Benchmark v3."
            if not blockers else
            "Provide a genuine human A review, or explicitly confirm a direct PI selection from the four valid candidates."
        ),
    })
    receipt["t5_replacement_review"] = review
    if not blockers:
        receipt["status"] = "HUMAN_REVIEW_COMPLETE_V3_FREEZE_READY"
    receipt["files"].update({
        "t5_replacement_comparison": "admin/t5_replacements/completed/replacement_comparison.csv",
        "t5_replacement_review_audit": "admin/t5_replacements/completed/replacement_review_audit.json",
    })
    save(ADMIN / "benchmark_human_review_receipt.json", receipt)
    for name in ("benchmark_validation_v2_human_review.json", "benchmark_manifest_v2_human_review.json"):
        path = BENCH / name
        data = load(path)
        data["t5_replacement_review_status"] = status
        data["t5_replacement_final_selected_qids"] = final_selected
        save(path, data)
    print(json.dumps({
        "status": status,
        "reviewer_A": audit["reviewer_A"], "reviewer_B": audit["reviewer_B"],
        "human_reviewer_count": audit["human_reviewer_count"],
        "selected_qids_A": sorted(selected_a), "selected_qids_B": sorted(selected_b),
        "selection_overlap": sorted(selected_a & selected_b),
        "final_selected_qids": final_selected,
        "valid_keep_qids_both": sorted(valid_qids),
        "resolution": resolution,
        "blockers": blockers, "v3_applied": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
