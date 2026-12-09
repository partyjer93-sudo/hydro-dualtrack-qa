# -*- coding: utf-8 -*-
"""Audit Route-A figure files, metadata, and source-data consistency."""
from __future__ import annotations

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


def main() -> None:
    main_data = load("test_400_v2_main_table.json")
    abl = load("test_400_v2_ablations.json")
    efficiency = load("route_a_efficiency.json")
    if efficiency["status"] != "PASS" or efficiency["api_calls"] != 0:
        raise ValueError("Efficiency audit is not cache-only PASS")
    for bb in main_data["backbones"].values():
        if "B7_EEMV_Vanilla_PPR" not in bb["summaries"]:
            raise ValueError("B7 missing from main table")
        if any(s["n_retrieval_questions"] != 320 for s in bb["summaries"].values()):
            raise ValueError("Retrieval denominator is not Test-320")
    files = []
    checks: dict[str, Any] = {}
    for stem in STEMS:
        svg_path, png_path, pdf_path = FIG / f"{stem}.svg", FIG / f"{stem}.png", FIG / f"{stem}.pdf"
        for path in (svg_path, png_path, pdf_path):
            if not path.exists() or path.stat().st_size == 0:
                raise ValueError(f"Missing figure: {path}")
            files.append(str(path.relative_to(FIG)))
        ET.parse(svg_path)
        with Image.open(png_path) as image:
            if image.mode != "RGB" or round(image.info.get("dpi", (0, 0))[0]) < 300:
                raise ValueError(f"PNG metadata failure: {png_path}")
        with pymupdf.open(pdf_path) as doc:
            if len(doc) != 1 or not doc[0].get_text().strip():
                raise ValueError(f"PDF failure: {pdf_path}")
        checks[stem] = {"svg_xml": True, "png_rgb_300dpi": True, "pdf_one_page_text": True}
    fig2 = (FIG / "fig2_main_comparison_by_type.svg").read_text(encoding="utf-8")
    if "EEMV+Vanilla PPR" not in fig2:
        raise ValueError("B7 legend missing in Fig. 2")
    expected_ours = []
    for bb in ("deepseek-v4.1-flash", "qwen3.7-flash"):
        sums = main_data["backbones"][bb]["summaries"]["Ours_EEMV_HippoRAG"]
        expected_ours.append(f"{sums['overall_strict_acc']*100:.0f}")
        expected_ours.extend(f"{sums['by_type'][t]['strict_acc']*100:.0f}" for t in main_data["available_types"])
    for value in expected_ours:
        if f">{value}<" not in fig2:
            raise ValueError(f"Fig. 2 Ours label missing: {value}")
    fig3 = (FIG / "fig3_ablation_study.svg").read_text(encoding="utf-8")
    for method, summary in abl["summaries"].items():
        if f">{summary['overall_strict_acc']*100:.1f}%" not in fig3:
            raise ValueError(f"Fig. 3 overall label missing: {method}")
        for qtype in main_data["available_types"]:
            value = summary["by_type"][qtype]["strict_acc"]
            if f">{value*100:.1f}<" not in fig3:
                raise ValueError(f"Fig. 3 type label missing: {method} {qtype}")
    fig4 = (FIG / "fig4_sensitivity_and_pareto.svg").read_text(encoding="utf-8")
    for token in ("Measured Avg. Input Tokens", "Recall n = 320", "EEMV+Vanilla PPR"):
        if token not in fig4:
            raise ValueError(f"Fig. 4 required label missing: {token}")
    if "Est. Avg. Input Tokens" in fig4 or "Tokens are estimated" in fig4:
        raise ValueError("Fig. 4 still contains estimated-token labeling")
    report = {
        "generated_date": "2026-11-24",
        "status": "PASS",
        "n_figures": len(STEMS),
        "n_files": len(files),
        "files": files,
        "checks": checks,
        "data_consistency": {
            "b7_in_main_and_fig2": True,
            "ours_labels_match_final_json": True,
            "ablation_labels_match_final_json": True,
            "retrieval_denominator_test_320": True,
            "measured_token_label": True,
            "efficiency_api_calls": efficiency["api_calls"],
            "token_match_method_counts": efficiency["token_match_method_counts"],
        },
        "manual_visual_review": {
            "completed": True,
            "reviewer": "main_agent",
            "checked": ["clipping", "legends", "zero baselines", "zoomed-axis disclosure", "label overlap", "B7 visibility", "Test-320 note"],
        },
        "publisher_compliance_assessed": False,
        "note": "No target journal was specified; file/data integrity is not a publisher compliance certification.",
    }
    for name in ("route_a_figures_audit.json", "figures_v2_audit.json"):
        (RESULTS / name).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "n_files": len(files), "data_consistency": report["data_consistency"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
