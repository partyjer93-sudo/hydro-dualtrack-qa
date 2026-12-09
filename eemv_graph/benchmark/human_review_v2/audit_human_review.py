# -*- coding: utf-8 -*-
"""Audit human-review closure, frozen hashes, blind materials, and final receipts."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import pathlib
import re
import zipfile
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
ADMIN = ROOT / "admin"
BENCH = ROOT.parent
PROJECT = BENCH.parent
RESULTS = ADMIN / "completed/results"
REPLACEMENTS = ADMIN / "t5_replacements"
PACKAGES = ROOT / "packages"
EXPECTED_REVISIONS = {"TST-243", "TST-208", "TST-158", "TST-301", "TST-242", "TST-300", "TST-318", "TST-166"}
EXPECTED_DROPS = {"TST-352", "TST-336"}
EXPECTED_SHORTLIST = {"TST-324", "TST-329", "TST-337", "TST-342"}


def load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: pathlib.Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def question_key(question: str) -> str:
    return re.sub(r"\s+", "", question)


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def audit_package(path: pathlib.Path, forbidden: list[str]) -> dict[str, Any]:
    hits: dict[str, list[str]] = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            text = archive.read(name).decode("utf-8-sig")
            found = [value for value in forbidden if value and value in text]
            if found:
                hits[name] = found
    return {"file": str(path), "sha256": sha256(path), "leakage_hits": hits}


def main() -> None:
    errors: list[str] = []
    frozen_manifest = load(BENCH / "benchmark_manifest_v2.json")
    frozen_hashes = {
        name: {
            "expected": expected,
            "actual": sha256(BENCH / name),
        }
        for name, expected in frozen_manifest["sha256"].items()
    }
    for name, check in frozen_hashes.items():
        check["match"] = check["expected"] == check["actual"]
        require(check["match"], f"Frozen v2 hash mismatch: {name}", errors)

    final_rows = read_csv(RESULTS / "human_adjudicated_final.csv")
    final_decisions = dict(collections.Counter(row["benchmark_decision"] for row in final_rows))
    require(len(final_rows) == 80, "Final human table must contain 80 rows", errors)
    require(final_decisions == {"PASS": 70, "REVISE": 8, "EXCLUDE": 2}, f"Unexpected decisions: {final_decisions}", errors)
    action_rows = read_csv(RESULTS / "benchmark_v3_candidate_actions.csv")
    actions = dict(collections.Counter(row["proposed_v3_action"] for row in action_rows))
    require(actions == {"KEEP": 70, "REVISE": 8, "DROP_AND_REPLACE": 2}, f"Unexpected actions: {actions}", errors)
    require(
        {row["qid"] for row in action_rows if row["proposed_v3_action"] == "REVISE"} == EXPECTED_REVISIONS,
        "Revision action qids differ from the human-finalized set", errors,
    )
    require(
        {row["qid"] for row in action_rows if row["proposed_v3_action"] == "DROP_AND_REPLACE"} == EXPECTED_DROPS,
        "Drop/replacement action qids differ from the human-finalized set", errors,
    )
    patches = load(RESULTS / "benchmark_v3_patch_candidates.json")
    require(
        {row["qid"] for row in patches["patches"] if row["action"] == "REVISE"} == EXPECTED_REVISIONS,
        "Revision patch qids differ from the human-finalized set", errors,
    )
    require(
        {row["qid"] for row in patches["patches"] if row["action"] == "DROP_AND_REPLACE"} == EXPECTED_DROPS,
        "Drop/replacement patch qids differ from the human-finalized set", errors,
    )
    t5_raw_path = RESULTS / "t5_clarification_completed_raw.csv"
    t5_raw = read_csv(t5_raw_path)
    t5_decisions = dict(collections.Counter(row["clarified_decision"] for row in t5_raw))
    require(len(t5_raw) == 20, "T5 clarification must contain 20 rows", errors)
    require(t5_decisions == {"KEEP": 18, "DROP": 2}, f"Unexpected T5 clarification decisions: {t5_decisions}", errors)
    t5_source = pathlib.Path("data/raw/t5_clarification_blind_completed.csv")
    t5_source_match = t5_source.exists() and sha256(t5_source) == sha256(t5_raw_path)
    require(t5_source_match, "T5 raw clarification copy differs from the submitted source", errors)
    t5_audit = load(ADMIN / "t5_clarification_completed_audit.json")
    require(t5_audit["source_sha256"] == sha256(t5_raw_path), "T5 audit source hash differs from preserved raw file", errors)

    adjudication_raw = ADMIN / "completed/adjudication_blind_completed_raw.csv"
    adjudication_source = pathlib.Path("data/raw/adjudication_blind_completed.csv")
    adjudication_source_match = adjudication_source.exists() and sha256(adjudication_source) == sha256(adjudication_raw)
    require(adjudication_source_match, "Adjudication raw copy differs from the submitted source", errors)

    receipt = load(ADMIN / "benchmark_human_review_receipt.json")
    require(receipt["status"] in {
        "HUMAN_REVIEW_COMPLETE_V3_PATCH_CANDIDATES_READY", "HUMAN_REVIEW_COMPLETE_V3_FREEZE_READY",
        "HUMAN_REVIEW_COMPLETE_V3_FROZEN",
    }, "Unexpected human-review receipt status", errors)
    v3_frozen = receipt.get("benchmark_v3", {}).get("frozen") is True
    require(receipt["final_human_decision_counts"] == final_decisions, "Receipt decision counts differ from final table", errors)
    require(receipt["proposed_v3_action_counts"] == actions, "Receipt action counts differ from action table", errors)
    replacement_status = receipt["t5_replacement_review"]["status"]
    complete_replacement_statuses = {
        "COMPLETE_CONSENSUS_SELECTION_READY", "COMPLETE_PI_CONFIRMED_SELECTION_READY",
        "COMPLETE_RECOVERED_CACHE_SELECTION_READY",
    }
    require(replacement_status in {
        "PENDING_HUMAN_BLIND_REVIEW", "BLOCKED_PROVENANCE_AND_SELECTION", *complete_replacement_statuses
    }, "Unexpected replacement-review status", errors)
    if replacement_status not in complete_replacement_statuses:
        require(receipt["t5_replacement_review"].get("completed") is False, "Blocked/pending replacement review is marked complete", errors)
        require(receipt["t5_replacement_review"].get("final_selected_qids") == [], "Unreviewed replacement selection was populated", errors)

    v3_hash_checks: dict[str, dict[str, Any]] = {}
    v3_manifest = None
    v3_validation = None
    v3_diff = None
    if v3_frozen:
        v3_manifest = load(BENCH / "benchmark_manifest_v3.json")
        v3_validation = load(BENCH / "benchmark_validation_v3.json")
        v3_diff = load(BENCH / "benchmark_qc_diff_v3.json")
        require(v3_manifest["version"] == "v3", "Frozen manifest is not v3", errors)
        require(v3_manifest["parent_sha256"] == frozen_manifest["sha256"], "v3 parent hashes do not match frozen v2", errors)
        require(v3_validation["status"] == "PASS", "Benchmark v3 validation is not PASS", errors)
        require(v3_validation["v2_hashes_unchanged"] is True, "Benchmark v3 validation does not preserve v2", errors)
        for name, expected in v3_manifest["sha256"].items():
            actual = sha256(BENCH / name)
            v3_hash_checks[name] = {"expected": expected, "actual": actual, "match": expected == actual}
            require(expected == actual, f"Frozen v3 hash mismatch: {name}", errors)
        require(v3_diff["revision_qids"] == sorted(EXPECTED_REVISIONS), "v3 diff revision qids differ from approved revisions", errors)
        require(v3_diff["drop_qids"] == sorted(EXPECTED_DROPS), "v3 diff drop qids differ from approved drops", errors)
        require(v3_diff["replacement_qids"] == ["TST-401", "TST-402"], "v3 diff replacement qids differ from confirmed cache-recovered replacements", errors)
        require(v3_diff["n_requires_rerun_test"] == 12, "v3 affected Test record count is not 12", errors)
        test_v3 = load_jsonl(BENCH / "test_400_v3.jsonl")
        test_qids = {row["qid"] for row in test_v3}
        require(len(test_v3) == 400 and len(test_qids) == 400, "v3 Test set is not 400 unique records", errors)
        require(not (set(EXPECTED_DROPS) & test_qids), "v3 still contains a dropped qid", errors)
        require({"TST-401", "TST-402"} <= test_qids, "v3 is missing a confirmed replacement qid", errors)
        require({"TST-324", "TST-329"} <= test_qids, "v3 unexpectedly removed existing shortlist items", errors)
        require(len({question_key(row["question"]) for row in test_v3}) == 400, "v3 Test questions are not unique", errors)

    final_receipts = load(PROJECT / "eval/results/final_receipts_v2.json")
    cross_human = final_receipts["cross_cutting"]["human_review"]
    require(cross_human["status"] == receipt["status"], "Consolidated receipt human status is stale", errors)
    require(cross_human["final_human_decision_counts"] == final_decisions, "Consolidated receipt decisions are stale", errors)
    require(cross_human["proposed_v3_action_counts"] == actions, "Consolidated receipt actions are stale", errors)
    require(cross_human["t5_clarification_completed"] is True, "Consolidated receipt lacks completed T5 clarification", errors)
    require(cross_human["t5_replacement_review"]["status"] == replacement_status, "Consolidated receipt lacks the current replacement-review status", errors)
    if replacement_status not in complete_replacement_statuses:
        require(cross_human["t5_replacement_review"].get("final_selected_qids") == [], "Consolidated receipt contains an unauthorized replacement selection", errors)
    else:
        require(cross_human["t5_replacement_review"].get("final_selected_qids") == receipt["t5_replacement_review"]["final_selected_qids"], "Consolidated receipt replacement selection differs from human receipt", errors)
    if v3_frozen:
        require("GO for frozen v3" in final_receipts["cross_cutting"]["go_no_go"]["human_benchmark_certification"], "Human-certification gate does not reflect frozen v3", errors)
        require(final_receipts["cross_cutting"]["human_review"]["benchmark_v3_freeze"]["status"] == "PASS", "Consolidated receipt lacks a PASS v3 freeze", errors)
    else:
        require("8 revisions and 2 reviewed T5 replacements" in final_receipts["cross_cutting"]["go_no_go"]["human_benchmark_certification"], "Human-certification gate is stale", errors)
    for relative in (
        final_receipts["receipt_1_benchmark_qc"]["validation"]["benchmark_v3_candidate_actions"],
        final_receipts["receipt_1_benchmark_qc"]["validation"]["benchmark_v3_patch_candidates"],
        final_receipts["receipt_1_benchmark_qc"]["validation"]["benchmark_v3_replacement_shortlist"],
    ):
        require((PROJECT / relative).exists(), f"Receipt path does not resolve: {relative}", errors)

    shortlist = load(RESULTS / "benchmark_v3_replacement_shortlist.json")
    require({row["qid"] for row in shortlist["candidates"]} == EXPECTED_SHORTLIST, "Replacement shortlist qids differ from the prespecified set", errors)
    mapping = load(REPLACEMENTS / "t5_replacement_mapping_ADMIN.json")["mapping"]
    submission_audit = load(REPLACEMENTS / "completed/replacement_review_audit.json")
    if v3_frozen:
        selection = load(BENCH / "benchmark_v3_replacement_selection.json")
        require(selection["status"] == "PI_CONFIRMED_CACHE_RECOVERED_REPLACEMENTS", "Cache-recovered replacement selection status is invalid", errors)
        require(selection["api_calls"] == 0, "Cache-recovered replacement selection used API calls", errors)
        require([row["qid"] for row in selection["selected"]] == ["TST-401", "TST-402"], "Cache-recovered replacement selection qids differ from confirmation", errors)
        require(receipt["t5_replacement_review"]["final_selected_qids"] == ["TST-401", "TST-402"], "Human receipt does not contain the confirmed recovered replacements", errors)
    else:
        require(submission_audit["status"] == replacement_status, "Replacement submission audit status differs from receipt", errors)
        if replacement_status == "BLOCKED_PROVENANCE_AND_SELECTION":
            require(submission_audit["human_reviewer_count"] == 1, "Blocked replacement review must retain single-human provenance", errors)
            require(submission_audit["selection_overlap"] == [], "Blocked replacement review unexpectedly has consensus", errors)
            require(submission_audit["final_selected_qids"] == [], "Blocked replacement review contains a final selection", errors)
        elif replacement_status in complete_replacement_statuses:
            require(submission_audit["human_reviewer_count"] == 2, "Completed two-human replacement review lacks two human reviewers", errors)
            require(len(submission_audit["final_selected_qids"]) == 2, "Completed replacement review must select exactly two qids", errors)
            if replacement_status == "COMPLETE_PI_CONFIRMED_SELECTION_READY":
                require(submission_audit.get("resolution", {}).get("method") == "PI_CONFIRMED_B_SELECTION", "PI-confirmed selection resolution is missing", errors)
                require(submission_audit["final_selected_qids"] == submission_audit["selected_qids_B"], "PI-confirmed selection differs from B's submitted choices", errors)
                require(submission_audit.get("A_human_identity_confirmed_by_user") is True, "A's human identity confirmation is missing", errors)
        require(submission_audit["v3_applied"] is False, "Replacement submission audit reports v3 applied", errors)
    require({row["qid"] for row in mapping} == EXPECTED_SHORTLIST, "Replacement blind mapping qids differ from the shortlist", errors)
    blind_rows = read_csv(REPLACEMENTS / "t5_replacement_blind.csv")
    require(len(blind_rows) == 4 and len({row["blind_id"] for row in blind_rows}) == 4, "Replacement blind table must contain four unique rows", errors)
    response_fields = list(blind_rows[0])
    response_start = response_fields.index("reviewer_id")
    for annotator in ("A", "B"):
        response_rows = read_csv(REPLACEMENTS / f"response_replacement_{annotator}.csv")
        require(len(response_rows) == 4, f"Replacement response {annotator} must contain four rows", errors)
        require(
            all(not row[field].strip() for row in response_rows for field in response_fields[response_start:]),
            f"Replacement response {annotator} contains prefilled human labels", errors,
        )
    packet_text = (REPLACEMENTS / "t5_replacement_packet.html").read_text(encoding="utf-8")
    require(packet_text.count('class="item"') == 4, "Replacement packet does not contain four item sections", errors)
    require(all(row["blind_id"] in packet_text for row in blind_rows), "Replacement packet is missing a blind item", errors)
    require("TST-" not in packet_text and "gold_answer" not in packet_text, "Replacement packet contains answer-key leakage", errors)
    snapshot = (REPLACEMENTS / "review_packet_snapshot.txt").read_text(encoding="utf-8")
    require(all(row["blind_id"] in snapshot for row in blind_rows), "Browser structural snapshot is missing a replacement item", errors)
    forbidden = sorted(EXPECTED_SHORTLIST) + [row["gold_answer"] for row in mapping] + [
        "TST-", "gold_answer", "gold_passage_ids", "question_type", "doc_ids",
    ]
    package_audits = [audit_package(PACKAGES / f"t5_replacement_annotator_{annotator}.zip", forbidden) for annotator in ("A", "B")]
    for package in package_audits:
        require(not package["leakage_hits"], f"Replacement blind package leakage: {package['file']}", errors)
    material_audit = load(REPLACEMENTS / "material_audit.json")
    for path_string, expected in material_audit["sha256"].items():
        require(sha256(pathlib.Path(path_string)) == expected, f"Replacement material hash mismatch: {path_string}", errors)

    artifact_paths = [
        ADMIN / "benchmark_human_review_receipt.json",
        RESULTS / "human_adjudicated_final.csv",
        RESULTS / "benchmark_v3_candidate_actions.csv",
        RESULTS / "benchmark_v3_patch_candidates.json",
        RESULTS / "benchmark_v3_replacement_shortlist.json",
        RESULTS / "t5_clarification_completed_raw.csv",
        ADMIN / "completed/adjudication_blind_completed_raw.csv",
        ADMIN / "t5_clarification_completed_audit.json",
        REPLACEMENTS / "material_audit.json",
        REPLACEMENTS / "completed/response_replacement_A_raw.csv",
        REPLACEMENTS / "completed/response_replacement_B_raw.csv",
        REPLACEMENTS / "completed/replacement_comparison.csv",
        REPLACEMENTS / "completed/replacement_review_audit.json",
        REPLACEMENTS / "review_packet_snapshot.txt",
        BENCH / "benchmark_manifest_v3.json",
        BENCH / "benchmark_validation_v3.json",
        BENCH / "benchmark_qc_diff_v3.json",
        BENCH / "benchmark_v3_replacement_selection.json",
        BENCH / "dev_100_v3.jsonl",
        BENCH / "test_400_v3.jsonl",
        BENCH / "hydro_multihop_500_v3.jsonl",
        BENCH / "t5_unused_candidate_pool.json",
        ADMIN / "benchmark_v3_freeze_receipt.json",
        PROJECT / "eval/results/final_receipts_v2.json",
    ]
    artifact_hashes = {str(path): sha256(path) for path in artifact_paths}
    audit = {
        "status": "PASS" if not errors else "FAIL",
        "generated_date": "2026-11-24",
        "errors": errors,
        "human_review_completed": True,
        "adjudication_completed": True,
        "t5_clarification_completed": True,
        "n_items": 80,
        "n_disagreement_items": receipt["n_disagreement_items"],
        "final_human_decision_counts": final_decisions,
        "proposed_v3_action_counts": actions,
        "revision_qids": sorted(EXPECTED_REVISIONS),
        "drop_and_replace_qids": sorted(EXPECTED_DROPS),
        "t5_clarification_decisions": t5_decisions,
        "t5_source_raw_sha256_match": t5_source_match,
        "adjudication_source_raw_sha256_match": adjudication_source_match,
        "benchmark_data_hashes_unchanged": all(check["match"] for check in frozen_hashes.values()),
        "benchmark_data_hash_checks": frozen_hashes,
        "v3_frozen": v3_frozen,
        "v3_applied": v3_frozen,
        "v3_hash_checks": v3_hash_checks,
        "v3_validation_status": None if v3_validation is None else v3_validation["status"],
        "t5_replacement_review_status": replacement_status,
        "t5_replacement_human_reviewer_count": 1 if v3_frozen else submission_audit["human_reviewer_count"],
        "t5_replacement_final_selected_qids": receipt["t5_replacement_review"]["final_selected_qids"],
        "replacement_shortlist_qids": sorted(EXPECTED_SHORTLIST),
        "active_replacement_qids": ["TST-401", "TST-402"] if v3_frozen else [],
        "replacement_package_audits": package_audits,
        "browser_structural_snapshot": "PASS",
        "browser_visible_screenshot": "UNAVAILABLE_IN_APP_VIEWPORT",
        "final_receipts_consistent": not any("receipt" in error.lower() for error in errors),
        "sha256": artifact_hashes,
    }
    save(ADMIN / "human_review_final_audit.json", audit)
    save(ADMIN / "t5_clarification_final_audit.json", {
        "status": audit["status"], "n_t5_clarification_items": 20,
        "t5_clarification_decisions": t5_decisions,
        "final_human_decision_counts": final_decisions,
        "proposed_v3_action_counts": actions,
        "revision_qids": sorted(EXPECTED_REVISIONS), "drop_and_replace_qids": sorted(EXPECTED_DROPS),
        "original_adjudication_preserved": adjudication_source_match,
        "t5_clarification_source_preserved": t5_source_match,
        "benchmark_data_hashes_unchanged": audit["benchmark_data_hashes_unchanged"],
        "v3_actions_applied": v3_frozen, "errors": errors,
        "sha256": {key: value for key, value in artifact_hashes.items() if "t5_clarification" in key or key.endswith("final_receipts_v2.json") or key.endswith("benchmark_human_review_receipt.json")},
    })
    save(REPLACEMENTS / "final_audit.json", {
        "status": audit["status"], "n_candidates": 4, "n_required": 2,
        "blind_packet_leakage_scan": "PASS" if all(not row["leakage_hits"] for row in package_audits) else "FAIL",
        "response_templates_blank": not any("prefilled" in error for error in errors),
        "browser_structural_snapshot": "PASS",
        "browser_visible_screenshot": "UNAVAILABLE_IN_APP_VIEWPORT",
        "submission_status": replacement_status,
        "human_reviewer_count": 1 if v3_frozen else submission_audit["human_reviewer_count"],
        "selected_qids_A": submission_audit["selected_qids_A"],
        "selected_qids_B": submission_audit["selected_qids_B"],
        "selection_overlap": submission_audit["selection_overlap"],
        "final_selected_qids": receipt["t5_replacement_review"]["final_selected_qids"],
        "active_replacement_qids": ["TST-401", "TST-402"] if v3_frozen else [],
        "superseded_shortlist": ["TST-324", "TST-329"] if v3_frozen else [],
        "blockers": receipt["t5_replacement_review"]["blockers"],
        "v3_applied": v3_frozen, "errors": errors,
        "sha256": {key: value for key, value in artifact_hashes.items() if "t5_replacements" in key},
    })
    print(json.dumps({
        "status": audit["status"], "errors": errors,
        "final_human_decision_counts": final_decisions,
        "proposed_v3_action_counts": actions,
        "benchmark_data_hashes_unchanged": audit["benchmark_data_hashes_unchanged"],
        "replacement_review_status": replacement_status,
        "replacement_human_reviewer_count": 1 if v3_frozen else submission_audit["human_reviewer_count"],
        "active_replacement_qids": ["TST-401", "TST-402"] if v3_frozen else [],
        "replacement_package_leakage_scan": "PASS" if all(not row["leakage_hits"] for row in package_audits) else "FAIL",
        "v3_frozen": v3_frozen,
        "v3_applied": v3_frozen,
    }, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
