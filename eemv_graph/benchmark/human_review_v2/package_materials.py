# -*- coding: utf-8 -*-
"""Package and audit the Benchmark v2 human-review materials."""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

OUT = Path(__file__).resolve().parent
ADMIN_FILES = [
    "admin/instructions_ADMIN.txt",
    "admin/sample_manifest_ADMIN.json",
    "admin/answer_key_ADMIN.csv",
    "admin/adjudication_template.csv",
    "admin/selection_report.json",
    "admin/material_audit.json",
    "admin/script_test_report.json",
    "calculate_kappa.py",
    "build_pack.py",
    "package_materials.py",
]
ANNOTATOR_FILES = [
    "instructions_ANNOTATOR.txt",
    "review_packet.html",
    "response_template.csv",
    "sample_public.json",
    "evidence_public.json",
    "allowed_values_public.json",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def zip_dir(files: list[str], target: Path, prefix: str) -> None:
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for rel in files:
            archive.write(OUT / rel, f"{prefix}/{Path(rel).name}")


def main() -> None:
    packages = OUT / "packages"
    packages.mkdir(exist_ok=True)
    manifest = load_json(OUT / "admin" / "sample_manifest_ADMIN.json")
    public = load_json(OUT / "shared" / "sample_public.json")
    evidence = load_json(OUT / "shared" / "evidence_public.json")
    expected_ids = {r["blind_id"] for r in manifest}
    if len(manifest) != 80 or len(expected_ids) != 80:
        raise ValueError("Admin manifest must contain 80 unique blind IDs")
    if len(public) != 80 or {r["blind_id"] for r in public} != expected_ids:
        raise ValueError("Public sample mismatch")
    if not evidence or any(not r.get("text", "").strip() for r in evidence):
        raise ValueError("Empty evidence")
    html_a = (OUT / "annotator_A" / "review_packet.html").read_text(encoding="utf-8")
    if html_a.count('class="item"') != 80 or html_a.count('class="evidence"') != len(evidence):
        raise ValueError("HTML item/evidence count mismatch")
    forbidden = ["TST-", "DEV-", "gold_answer", "question_type", "qc_note", "requires_rerun", "sample_manifest_ADMIN"]
    leakage: dict[str, dict[str, bool]] = {}
    for who in ("annotator_A", "annotator_B"):
        text = "\n".join((OUT / who / name).read_text(encoding="utf-8") for name in ANNOTATOR_FILES)
        leakage[who] = {token: token in text for token in forbidden}
        if any(leakage[who].values()):
            raise ValueError(f"Leakage in {who}: {leakage[who]}")
        fields, rows = csv_rows(OUT / who / "response_template.csv")
        if len(rows) != 80 or {r["blind_id"] for r in rows} != expected_ids:
            raise ValueError(f"Response template mismatch: {who}")
        if "proposed_answer" not in fields or "benchmark_decision" not in fields:
            raise ValueError(f"Missing response columns: {who}")
    for who in ("annotator_A", "annotator_B"):
        zip_dir([f"{who}/{name}" for name in ANNOTATOR_FILES], packages / f"{who}.zip", who)
    zip_dir(ADMIN_FILES, packages / "ADMIN_only.zip", "ADMIN_only")
    zip_audit = {}
    for zip_path in sorted(packages.glob("*.zip")):
        with zipfile.ZipFile(zip_path) as archive:
            names = archive.namelist()
            bad = archive.testzip()
        zip_audit[zip_path.name] = {"n_files": len(names), "crc_check": bad is None, "files": names}
        if bad is not None:
            raise ValueError(f"Corrupt ZIP member: {zip_path.name}: {bad}")
    file_hashes = {}
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and "packages" not in path.parts and not path.name.startswith("_smoke") and path.name not in {"browser_snapshot.txt", "review_packet_top.png", "review_packet_item.png"}:
            file_hashes[str(path.relative_to(OUT)).replace("\\", "/")] = sha256(path)
    package_hashes = {p.name: sha256(p) for p in sorted(packages.glob("*.zip"))}
    report = {
        "status": "PASS",
        "generated_date": "2026-11-24",
        "n_items": 80,
        "n_evidence_rows": len(evidence),
        "public_leakage_scan": leakage,
        "zip_audit": zip_audit,
        "package_sha256": package_hashes,
        "source_file_sha256": file_hashes,
        "human_review_completed": False,
        "cohen_kappa": None,
        "note": "Packages are ready for distribution; no human annotations or kappa values are included.",
    }
    (OUT / "admin" / "package_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "n_items", "n_evidence_rows", "package_sha256")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
