# -*- coding: utf-8 -*-
"""Apply human-reviewed v3 patches and cache-recovered replacements without altering v2."""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import pathlib
import re
import sys
from typing import Any

from paper_a.norm_eval import norm_evidence

BENCH = pathlib.Path(__file__).resolve().parent
HUMAN = BENCH / "human_review_v2"
RESULTS = HUMAN / "admin/completed/results"
REVISION_QIDS = {"TST-243", "TST-208", "TST-158", "TST-301", "TST-242", "TST-300", "TST-318", "TST-166"}
DROP_QIDS = ["TST-336", "TST-352"]
REPLACEMENTS = [
    {
        "qid": "TST-401",
        "source_passage_id": "WH-SX-2019-U04-P01",
        "question": "2023年，三峡左右岸电站厂房高程67ｍ水轮机层垂直位移年变化量在多少ｍｍ之间？",
    },
    {
        "qid": "TST-402",
        "source_passage_id": "WH-TH-2023-U18-P01",
        "question": "2025年第11号台风“海葵”影响期间，福建省晋安区岭头站的最大点雨量是多少毫米？",
    },
]


def load(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: pathlib.Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def question_key(question: str) -> str:
    return re.sub(r"\s+", "", question)


def changed_fields(before: dict[str, Any], after: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        key: {"before": before.get(key), "after": after.get(key)}
        for key in sorted(set(before) | set(after))
        if before.get(key) != after.get(key)
    }


def evidence_quote_is_verbatim(row: dict[str, Any], passages: dict[str, dict[str, Any]]) -> bool:
    if row["question_type"].startswith("T5_"):
        return True
    quote = str(row.get("evidence_quote") or "")
    if not quote:
        return False
    segments = [segment.strip() for segment in re.split(r"\s*\|\|\s*", quote) if segment.strip()]
    for segment in segments:
        match = re.match(r"^\[([^\]]+)\]\s*(.*)$", segment, flags=re.S)
        if match:
            pid, text = match.group(1), match.group(2)
            if pid not in row.get("gold_passage_ids", []) or pid not in passages:
                return False
            if norm_evidence(text) not in norm_evidence(passages[pid]["text"]):
                return False
        else:
            if not any(norm_evidence(segment) in norm_evidence(passages[pid]["text"]) for pid in row.get("gold_passage_ids", []) if pid in passages):
                return False
    return True


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    v2_manifest = load(BENCH / "benchmark_manifest_v2.json")
    v2_hash_checks = {}
    for name, expected in v2_manifest["sha256"].items():
        actual = sha256(BENCH / name)
        v2_hash_checks[name] = {"expected": expected, "actual": actual, "match": expected == actual}
        if expected != actual:
            raise ValueError(f"Frozen v2 hash mismatch before v3 freeze: {name}")

    dev_v2 = load_jsonl(BENCH / "dev_100_v2.jsonl")
    test_v2 = load_jsonl(BENCH / "test_400_v2.jsonl")
    patch_doc = load(RESULTS / "benchmark_v3_patch_candidates.json")
    patches = {row["qid"]: row for row in patch_doc["patches"] if row["action"] == "REVISE"}
    all_patches = {row["qid"]: row for row in patch_doc["patches"]}
    if set(patches) != REVISION_QIDS:
        raise ValueError("Revision patch qids differ from the approved set")
    if {row["qid"] for row in patch_doc["patches"] if row["action"] == "DROP_AND_REPLACE"} != set(DROP_QIDS):
        raise ValueError("Drop qids differ from the approved set")

    pool_doc = load(BENCH / "t5_unused_candidate_pool.json")
    if pool_doc["api_calls"] != 0 or pool_doc["status"] != "RECOVERED_FROM_CACHE_NO_API":
        raise ValueError("Replacement pool is not a zero-API cache recovery")
    pool = pool_doc["candidates"]
    replacement_rows = []
    replacement_provenance = []
    for spec in REPLACEMENTS:
        matches = [
            row for row in pool
            if row["source_passage_id"] == spec["source_passage_id"] and row["question"] == spec["question"]
        ]
        if len(matches) != 1:
            raise ValueError(f"Replacement candidate match count is not one: {spec['qid']}")
        source = matches[0]
        row = {key: copy.deepcopy(value) for key, value in source.items() if key not in {"source_subtype", "source_passage_id", "source_cache_key"}}
        row["qid"] = spec["qid"]
        replacement_rows.append(row)
        replacement_provenance.append({
            "qid": spec["qid"], "source_passage_id": source["source_passage_id"],
            "source_cache_key": source["source_cache_key"], "source_subtype": source["source_subtype"],
            "selection_method": "PI_DIRECT_CONFIRMATION", "confirmed_date": "2026-11-24",
        })

    existing_questions = {question_key(row["question"]) for row in dev_v2 + test_v2}
    for row in replacement_rows:
        if row["question_type"] != "T5_unanswerable" or row["gold_num_val"] is not None:
            raise ValueError(f"Invalid recovered replacement schema: {row['qid']}")
        if question_key(row["question"]) in existing_questions:
            raise ValueError(f"Recovered replacement duplicates an existing question: {row['qid']}")
        existing_questions.add(question_key(row["question"]))

    original_test = {row["qid"]: copy.deepcopy(row) for row in test_v2}
    revised_test = []
    for row in test_v2:
        if row["qid"] in DROP_QIDS:
            continue
        current = copy.deepcopy(row)
        patch = patches.get(current["qid"])
        if patch:
            for key, value in patch["proposed_patch"].items():
                if key == "reason":
                    continue
                if key == "strict_required_keywords" and value is None:
                    current.pop(key, None)
                else:
                    current[key] = copy.deepcopy(value)
            current["qc_note"] = f"v3 human-reviewed patch: {patch['reason']}"
            if current["question_type"] == "T4_aggregation" and any(token in current["gold_answer"] for token in ("最大", "最小", "最多")):
                if not current.get("strict_required_keywords"):
                    raise ValueError(f"Extrema patch lacks strict winner labels: {current['qid']}")
        revised_test.append(current)

    replacement_iter = iter(replacement_rows)
    test_v3 = []
    for row in revised_test:
        test_v3.append(row)
    drop_positions = [index for index, row in enumerate(test_v2) if row["qid"] in DROP_QIDS]
    if len(drop_positions) != 2:
        raise ValueError("Expected exactly two drop positions")
    for position in sorted(drop_positions, reverse=True):
        test_v3.insert(position, next(replacement_iter))
    try:
        next(replacement_iter)
        raise ValueError("Unused replacement row")
    except StopIteration:
        pass

    dev_v3 = copy.deepcopy(dev_v2)
    all_v3 = dev_v3 + test_v3
    if len(dev_v3) != 100 or len(test_v3) != 400 or len(all_v3) != 500:
        raise ValueError("v3 must preserve 100 Dev and 400 Test items")
    qids = [row["qid"] for row in all_v3]
    if len(set(qids)) != 500:
        raise ValueError("v3 qids are not unique")
    if len({question_key(row["question"]) for row in all_v3}) != 500:
        raise ValueError("v3 questions are not unique")

    change_rows = []
    for qid in sorted(REVISION_QIDS):
        before = original_test[qid]
        after = next(row for row in test_v3 if row["qid"] == qid)
        change_rows.append({
            "action": "REVISE", "qid": qid, "question_type": after["question_type"],
            "reason": patches[qid]["reason"], "requires_rerun": True,
            "changed_fields": changed_fields(before, after),
        })
    for drop_qid, replacement in zip(DROP_QIDS, replacement_rows):
        change_rows.append({
            "action": "DROP_AND_REPLACE", "qid": drop_qid, "replacement_qid": replacement["qid"],
            "question_type": "T5_unanswerable", "reason": all_patches[drop_qid]["reason"],
            "requires_rerun": True, "before": original_test[drop_qid], "after": replacement,
        })
    affected_qids = sorted(REVISION_QIDS | set(DROP_QIDS) | {row["qid"] for row in replacement_rows})
    diff = {
        "qc_version": "v3", "parent_version": "v2", "generated_date": "2026-11-24",
        "n_dev": 100, "n_test": 400, "n_changed": 10,
        "n_changed_test": 10, "n_changed_dev": 0, "n_requires_rerun_test": len(affected_qids),
        "requires_rerun_qids": affected_qids,
        "revision_qids": sorted(REVISION_QIDS), "drop_qids": DROP_QIDS,
        "replacement_qids": [row["qid"] for row in replacement_rows],
        "changes_by_type": dict(collections.Counter(row["question_type"] for row in change_rows)),
        "invalid_previous_shortlist": {
            "qids": ["TST-324", "TST-329"],
            "reason": "Both candidates already existed in Test-400 v2 and could not serve as additional replacements without duplication or reducing the 400-item Test set.",
            "used": False,
        },
        "replacement_provenance": replacement_provenance,
        "human_review": {
            "blind_review_n": 80, "adjudication_n": 34, "t5_clarification_n": 20,
            "replacement_selection_method": "PI_DIRECT_CONFIRMATION_FROM_ZERO_API_CACHE_RECOVERY",
            "note": "The earlier A/B replacement shortlist was preserved but superseded because its candidates were already in Test-400.",
        },
        "changes": change_rows,
    }
    save(BENCH / "benchmark_qc_diff_v3.json", diff)
    save(BENCH / "benchmark_v3_replacement_selection.json", {
        "status": "PI_CONFIRMED_CACHE_RECOVERED_REPLACEMENTS",
        "confirmed_date": "2026-11-24", "api_calls": 0,
        "source_pool": "benchmark/t5_unused_candidate_pool.json",
        "n_recovered_unused": pool_doc["n_unused"], "n_selected": 2,
        "selected": replacement_provenance,
        "superseded_shortlist": ["TST-324", "TST-329"],
    })

    write_jsonl(BENCH / "dev_100_v3.jsonl", dev_v3)
    write_jsonl(BENCH / "test_400_v3.jsonl", test_v3)
    write_jsonl(BENCH / "hydro_multihop_500_v3.jsonl", all_v3)
    hashes = {name: sha256(BENCH / name) for name in ("dev_100_v3.jsonl", "test_400_v3.jsonl", "hydro_multihop_500_v3.jsonl")}
    manifest = copy.deepcopy(v2_manifest)
    manifest.update({
        "benchmark_name": "HydroMultiHop-500-v3", "version": "v3",
        "frozen_status": "FROZEN_V3_HUMAN_REVIEW_PATCHED",
        "parent_sha256": v2_manifest["sha256"], "sha256": hashes,
        "by_type_dev": dict(collections.Counter(row["question_type"] for row in dev_v3)),
        "by_type_test": dict(collections.Counter(row["question_type"] for row in test_v3)),
        "qc_changed_items": 10, "qc_requires_rerun_test": len(affected_qids),
        "human_blind_review_completed": True,
        "human_review_receipt": "benchmark/human_review_v2/admin/benchmark_human_review_receipt.json",
        "replacement_qids": [row["qid"] for row in replacement_rows],
        "removed_qids": DROP_QIDS,
        "schema_note": "T5_unanswerable is the abstention type; there is no separate T5_mixed or T6_unanswerable subset.",
    })
    save(BENCH / "benchmark_manifest_v3.json", manifest)

    passages = {row["passage_id"]: row for row in load_jsonl(BENCH.parent / "corpus/passages.jsonl")}
    errors = []
    for row in all_v3:
        if any(pid not in passages for pid in row.get("gold_passage_ids", [])):
            errors.append(f"Unknown gold passage: {row['qid']}")
        if row["question_type"] == "T3_multihop" and len(set(row.get("gold_passage_ids", []))) < 2:
            errors.append(f"T3 needs two passages: {row['qid']}")
        if row["question_type"] == "T5_unanswerable" and row.get("gold_num_val") is not None:
            errors.append(f"T5 has numeric gold: {row['qid']}")
        if not evidence_quote_is_verbatim(row, passages):
            errors.append(f"Evidence quote is not verbatim: {row['qid']}")
        if row["question_type"] == "T4_aggregation" and any(token in row["gold_answer"] for token in ("最大", "最小", "最多")):
            labels = row.get("strict_required_keywords") or []
            if not labels or any(norm_evidence(str(label)) not in norm_evidence(row["gold_answer"]) for label in labels):
                errors.append(f"T4 extrema labels invalid: {row['qid']}")
    by_type = dict(collections.Counter(row["question_type"] for row in all_v3))
    if by_type != {f"T{index}_{name}": 100 for index, name in enumerate(("single_hop", "static", "multihop", "aggregation", "unanswerable"), 1)}:
        errors.append(f"Unexpected type counts: {by_type}")
    for name, expected in hashes.items():
        if sha256(BENCH / name) != expected:
            errors.append(f"Manifest hash mismatch: {name}")
    validation = {
        "status": "PASS" if not errors else "FAIL", "n": 500,
        "n_answerable": sum(not row["question_type"].startswith("T5_") for row in all_v3),
        "n_numeric_gold": sum(row.get("gold_num_val") is not None for row in all_v3),
        "by_type": by_type, "unique_qids": len(set(qids)),
        "unique_questions": len({question_key(row["question"]) for row in all_v3}),
        "answerable_evidence_verbatim_check": not any("Evidence quote" in error for error in errors),
        "gold_passage_existence_check": not any("Unknown gold" in error for error in errors),
        "t3_two_passage_check": not any("T3 needs" in error for error in errors),
        "t4_extrema_label_check": not any("extrema" in error for error in errors),
        "manifest_hash_check": not any("Manifest hash" in error for error in errors),
        "v2_hashes_unchanged": all(check["match"] for check in v2_hash_checks.values()),
        "replacement_duplicate_check": True,
        "human_blind_review_completed": True,
        "human_review_n": 80,
        "replacement_selection_method": "PI_DIRECT_CONFIRMATION_FROM_ZERO_API_CACHE_RECOVERY",
        "errors": errors,
    }
    save(BENCH / "benchmark_validation_v3.json", validation)
    if errors:
        raise ValueError(json.dumps(validation, ensure_ascii=False))

    receipt = load(HUMAN / "admin/benchmark_human_review_receipt.json")
    receipt["status"] = "HUMAN_REVIEW_COMPLETE_V3_FROZEN"
    receipt["benchmark_v3"] = {
        "frozen": True, "manifest": "benchmark/benchmark_manifest_v3.json",
        "validation": "benchmark/benchmark_validation_v3.json",
        "diff": "benchmark/benchmark_qc_diff_v3.json",
        "replacement_selection": "benchmark/benchmark_v3_replacement_selection.json",
        "revision_qids": sorted(REVISION_QIDS), "removed_qids": DROP_QIDS,
        "replacement_qids": [row["qid"] for row in replacement_rows],
        "affected_qids": affected_qids,
    }
    receipt["t5_replacement_review"].update({
        "status": "COMPLETE_RECOVERED_CACHE_SELECTION_READY",
        "completed": True,
        "final_selected_qids": [row["qid"] for row in replacement_rows],
        "selection_method": "PI_DIRECT_CONFIRMATION_FROM_ZERO_API_CACHE_RECOVERY",
        "previous_shortlist_superseded": True,
        "previous_shortlist_reason": "TST-324 and TST-329 already existed in Test-400 v2.",
        "blockers": [],
        "required_next_action": "Rerun the 12 affected Test records after v3 semantic freeze.",
    })
    receipt["go_no_go"] = {
        "report_human_kappa_adjudication_and_t5_clarification": "GO",
        "certify_current_benchmark_v2": "NO-GO; superseded by frozen v3",
        "apply_v3_patches": "DONE",
        "freeze_benchmark_v3": "GO; frozen and validated",
        "rerun_affected_experiments": "GO; 12 affected Test records require rerun",
    }
    receipt["files"].update({
        "benchmark_v3_manifest": "benchmark/benchmark_manifest_v3.json",
        "benchmark_v3_validation": "benchmark/benchmark_validation_v3.json",
        "benchmark_v3_diff": "benchmark/benchmark_qc_diff_v3.json",
        "benchmark_v3_replacement_selection": "benchmark/benchmark_v3_replacement_selection.json",
    })
    save(HUMAN / "admin/benchmark_human_review_receipt.json", receipt)
    for name in ("benchmark_validation_v2_human_review.json", "benchmark_manifest_v2_human_review.json"):
        path = BENCH / name
        data = load(path)
        data.update({
            "human_review_status": receipt["status"],
            "benchmark_v3_frozen": True,
            "benchmark_v3_manifest": "benchmark/benchmark_manifest_v3.json",
            "benchmark_v3_validation": "benchmark/benchmark_validation_v3.json",
            "benchmark_v3_diff": "benchmark/benchmark_qc_diff_v3.json",
            "benchmark_v3_replacement_qids": [row["qid"] for row in replacement_rows],
            "benchmark_v3_affected_test_records": len(affected_qids),
        })
        save(path, data)
    save(HUMAN / "admin/benchmark_v3_freeze_receipt.json", {
        "status": "PASS", "frozen_date": "2026-11-24", "version": "v3",
        "n_dev": 100, "n_test": 400, "n_total": 500,
        "n_revisions": 8, "n_replacements": 2, "n_affected_test_records": len(affected_qids),
        "affected_qids": affected_qids, "v2_hashes_unchanged": True,
        "v2_hash_checks": v2_hash_checks, "v3_sha256": hashes,
        "validation": validation, "api_calls": 0,
    })
    print(json.dumps({
        "status": "PASS", "version": "v3", "n_changed": 10,
        "revision_qids": sorted(REVISION_QIDS), "removed_qids": DROP_QIDS,
        "replacement_qids": [row["qid"] for row in replacement_rows],
        "n_affected_test_records": len(affected_qids), "n_numeric_gold": validation["n_numeric_gold"],
        "v2_hashes_unchanged": True, "v3_sha256": hashes, "api_calls": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
