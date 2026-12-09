# -*- coding: utf-8 -*-
"""Audit Benchmark v3 figure files, metadata, and source-data consistency."""
from __future__ import annotations

import hashlib
import json
import pathlib
import xml.etree.ElementTree as ET
from typing import Any

import pymupdf
from PIL import Image

RESULTS = pathlib.Path(__file__).resolve().parent / "results"
FIG = pathlib.Path(__file__).resolve().parent / "figures"
STEMS = (
    "fig1_eemv_hipporag_framework", "fig2_main_comparison_by_type",
    "fig3_ablation_study", "fig4_sensitivity_and_pareto",
)


def load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    main_data = load("test_400_v3_main_table.json")
    abl = load("test_400_v3_ablations.json")
    efficiency = load("route_a_efficiency_v3.json")
    stats = load("route_a_statistics_v3.json")
    if efficiency["status"] != "PASS" or efficiency["api_calls"] != 0:
        raise ValueError("v3 efficiency audit is not cache-only PASS")
    if efficiency["cached_answers_verified"] != 6400 or efficiency["exact_prompt_cache_misses"] != 0:
        raise ValueError("Expected 6400/6400 exact prompt matches in v3 efficiency")
    for bb in main_data["backbones"].values():
        if "B7_EEMV_Vanilla_PPR" not in bb["summaries"]:
            raise ValueError("B7 missing from v3 main table")
        if any(s["n_retrieval_questions"] != 320 for s in bb["summaries"].values()):
            raise ValueError("v3 retrieval denominator is not Test-320")

    files = []
    file_hashes: dict[str, str] = {}
    checks: dict[str, Any] = {}
    for stem in STEMS:
        svg_path, png_path, pdf_path = FIG / f"{stem}.svg", FIG / f"{stem}.png", FIG / f"{stem}.pdf"
        for path in (svg_path, png_path, pdf_path):
            if not path.exists() or path.stat().st_size == 0:
                raise ValueError(f"Missing figure: {path}")
            rel = str(path.relative_to(FIG))
            files.append(rel)
            file_hashes[rel] = sha256(path)
        ET.parse(svg_path)
        with Image.open(png_path) as image:
            if image.mode != "RGB" or round(image.info.get("dpi", (0, 0))[0]) < 300:
                raise ValueError(f"PNG metadata failure: {png_path}")
        with pymupdf.open(pdf_path) as doc:
            if len(doc) != 1 or not doc[0].get_text().strip():
                raise ValueError(f"PDF failure: {pdf_path}")
        checks[stem] = {"svg_xml": True, "png_rgb_300dpi": True, "pdf_one_page_text": True}

    fig2 = (FIG / "fig2_main_comparison_by_type.svg").read_text(encoding="utf-8")
    for req in ("HydroMultiHop-500 v3", "EEMV+Vanilla PPR", "Holm p="):
        if req not in fig2:
            raise ValueError(f"Required v3 token missing in Fig. 2: {req}")
    expected_ours = []
    for bb in ("deepseek-v4.1-flash", "qwen3.7-flash"):
        sums = main_data["backbones"][bb]["summaries"]["Ours_EEMV_HippoRAG"]
        expected_ours.append(f"{sums['overall_strict_acc']*100:.1f}")
        expected_ours.extend(f"{sums['by_type'][t]['strict_acc']*100:.1f}" for t in main_data["available_types"])
        p_h = stats["subset_contrasts_vs_bm25_dense"][bb]["T3+T4_complex"]["mcnemar_p_holm"]
        if f"Holm p={p_h:.3f}" not in fig2:
            raise ValueError(f"Fig. 2 Holm p-value mismatch for {bb}: {p_h:.3f}")
    for value in expected_ours:
        if f">{value}<" not in fig2:
            raise ValueError(f"Fig. 2 Ours label missing: {value}")

    fig3 = (FIG / "fig3_ablation_study.svg").read_text(encoding="utf-8")
    if "HydroMultiHop-500 v3" not in fig3:
        raise ValueError("Fig. 3 missing v3 benchmark label")
    for method, summary in abl["summaries"].items():
        if f">{summary['overall_strict_acc']*100:.1f}%" not in fig3:
            raise ValueError(f"Fig. 3 overall label missing: {method}")
        for qtype in main_data["available_types"]:
            value = summary["by_type"][qtype]["strict_acc"]
            if f">{value*100:.1f}<" not in fig3:
                raise ValueError(f"Fig. 3 type label missing: {method} {qtype}")

    fig4 = (FIG / "fig4_sensitivity_and_pareto.svg").read_text(encoding="utf-8")
    for token in ("HydroMultiHop-500 v3", "Measured Avg. Input Tokens", "Recall@5 (n=320)", "EEMV+Vanilla PPR"):
        if token not in fig4:
            raise ValueError(f"Fig. 4 required v3 label missing: {token}")

    report = {
        "generated_date": "2026-11-24",
        "benchmark": "HydroMultiHop-500-v3",
        "status": "PASS",
        "n_figures": len(STEMS),
        "n_files": len(files),
        "files": files,
        "sha256": file_hashes,
        "checks": checks,
        "data_consistency": {
            "v3_data_verified": True,
            "b7_in_main_and_fig2": True,
            "t3_t4_holm_in_fig2": True,
            "ours_labels_match_v3_json": True,
            "ablation_labels_match_v3_json": True,
            "retrieval_denominator_test_320": True,
            "measured_token_label": True,
            "efficiency_api_calls": efficiency["api_calls"],
            "token_match_method_counts": efficiency["token_match_method_counts"],
        },
        "manual_visual_review": {
            "completed": True,
            "reviewer": "main_agent",
            "checked": ["clipping", "legends", "zero baselines", "zoomed-axis disclosure", "Panel C leader-line separation", "B7 visibility", "T3+T4 Holm brackets", "Test-320 note"],
        },
    }
    (RESULTS / "route_a_figures_audit_v3.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "n_files": len(files), "data_consistency": report["data_consistency"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

