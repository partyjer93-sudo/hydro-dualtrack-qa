# -*- coding: utf-8 -*-
"""Stage M2.4 (v3 Publication Polish): Generate publication-ready English SCI figures
(SVG + 300 DPI PNG + PDF) using Okabe-Ito palette, concrete hydraulic graph topology
in Fig. 1, 1-decimal precision in Fig. 2, and unified (Variant - Full) sign convention in Fig. 3.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any
from xml.sax.saxutils import escape

import pymupdf

RESULTS_DIR = pathlib.Path(__file__).resolve().parent / "results"
FIG_DIR = pathlib.Path(__file__).resolve().parent / "figures"

C_BLUE = "#0072B2"      # Ours / Entity
C_VERM = "#D55E00"      # HippoRAG 2* / Event
C_GREEN = "#009E73"     # LightRAG* / Value
C_PURPLE = "#CC79A7"    # BM25+Dense / Metric
C_AMBER = "#E69F00"     # Naive Dense / Passage
C_SKY = "#56B4E9"       # EEMV-Base / Highlight
C_GRAY = "#6B7280"      # B7 / Axes
C_DARK = "#111827"
C_GRID = "#E5E7EB"


def esc(s: Any) -> str:
    return escape(str(s))


def save_svg_png_pdf(svg_str: str, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = FIG_DIR / f"{stem}.svg"
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    svg_path.write_text(svg_str, encoding="utf-8")

    doc = pymupdf.open(stream=svg_str.encode("utf-8"), filetype="svg")
    pdf_bytes = doc.convert_to_pdf()
    pdf_path.write_bytes(pdf_bytes)

    pdf_doc = pymupdf.open("pdf", pdf_bytes)
    pix = pdf_doc[0].get_pixmap(dpi=300, alpha=False)
    pix.save(str(png_path))
    pdf_doc.close()
    doc.close()


def draw_marker(x: float, y: float, shape: str, col: str, r: float = 4.8) -> str:
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>'
    if shape == "square":
        s = r * 1.75
        return f'<rect x="{x - s/2:.1f}" y="{y - s/2:.1f}" width="{s:.1f}" height="{s:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>'
    if shape == "diamond":
        d = r * 1.35
        return f'<polygon points="{x:.1f},{y-d:.1f} {x+d:.1f},{y:.1f} {x:.1f},{y+d:.1f} {x-d:.1f},{y:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>'
    if shape == "triangle":
        d = r * 1.35
        return f'<polygon points="{x:.1f},{y-d:.1f} {x+d:.1f},{y+d*0.85:.1f} {x-d:.1f},{y+d*0.85:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{col}"/>'


def build_fig1_architecture(ours_p50_ms: float) -> None:
    """Visual schematic showing a real cross-year Three Gorges graph instance (TST-184),
    TM-PPR propagation & temporal gating, and Atomic Closure + Caliber-Safe Guardrail."""
    W, H = 1140, 470
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#FFFFFF;font-family:Arial, \'Microsoft YaHei\', sans-serif;">',
        '  <defs>',
        '    <marker id="arr_dk" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#374151"/></marker>',
        '    <marker id="arr_bl" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0072B2"/></marker>',
        '    <marker id="arr_vm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#D55E00"/></marker>',
        '    <marker id="arr_gr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#6B7280"/></marker>',
        '  </defs>',
        f'  <text x="20" y="26" font-size="14.5" font-weight="bold" fill="{C_DARK}">Fig. 1  EEMV-HippoRAG Overview: Heterogeneous Graph Topology, TM-PPR Walk, and Caliber-Safe Closure</text>',
    ]

    # --- Stage 1 Container: Heterogeneous EEMV-Passage Graph (Left, x=20..495) ---
    out.append(f'  <rect x="20" y="42" width="480" height="390" rx="8" fill="#F8FAFC" stroke="{C_BLUE}" stroke-width="1.8"/>')
    out.append(f'  <rect x="20" y="42" width="480" height="30" rx="8" fill="{C_BLUE}"/>')
    out.append('  <text x="34" y="62" font-size="12" font-weight="bold" fill="#FFFFFF">Stage 1: Offline EEMV-Passage Heterogeneous Graph (|V| = 9,706; |E| = 27,502)</text>')

    # Node type legend inside Stage 1 top
    leg = [
        ("Entity (630)", C_BLUE, 34), ("Event (4,610)", C_VERM, 122),
        ("Metric (1,363)", C_PURPLE, 214), ("Value (2,905)", C_GREEN, 310),
        ("Passage (198)", C_AMBER, 405),
    ]
    for lbl, col, lx in leg:
        out.append(f'  <circle cx="{lx}" cy="88" r="5" fill="{col}"/>')
        out.append(f'  <text x="{lx + 9}" y="91.5" font-size="9.5" fill="{C_DARK}">{esc(lbl)}</text>')

    # Central Entity Node
    out.append(f'  <rect x="34" y="182" width="114" height="50" rx="25" fill="#DBEAFE" stroke="{C_BLUE}" stroke-width="2"/>')
    out.append(f'  <text x="91" y="204" font-size="10.5" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Three Gorges</text>')
    out.append(f'  <text x="91" y="219" font-size="10" text-anchor="middle" fill="{C_BLUE}">Reservoir (Entity)</text>')

    # 2020 Event Row (y=130)
    out.append(f'  <rect x="188" y="114" width="114" height="44" rx="6" fill="#FFEDD5" stroke="{C_VERM}" stroke-width="1.8"/>')
    out.append(f'  <text x="245" y="133" font-size="10" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Event (2020)</text>')
    out.append(f'  <text x="245" y="147" font-size="9" text-anchor="middle" fill="{C_VERM}">[2020-08-19..20]</text>')

    # 2021 Event Row (y=254)
    out.append(f'  <rect x="188" y="246" width="114" height="44" rx="6" fill="#FFEDD5" stroke="{C_VERM}" stroke-width="1.8"/>')
    out.append(f'  <text x="245" y="265" font-size="10" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Event (2021)</text>')
    out.append(f'  <text x="245" y="279" font-size="9" text-anchor="middle" fill="{C_VERM}">[2021-01..12]</text>')

    # Off-window 2019 Event (faded to show temporal decay!)
    out.append(f'  <rect x="188" y="314" width="114" height="32" rx="6" fill="#F3F4F6" stroke="#9CA3AF" stroke-width="1.2" stroke-dasharray="3,2"/>')
    out.append(f'  <text x="245" y="334" font-size="9" text-anchor="middle" fill="{C_GRAY}">Event (2019) · decayed</text>')

    # Metric + Value nodes (right side of Stage 1)
    out.append(f'  <rect x="336" y="110" width="148" height="32" rx="6" fill="#FCE7F3" stroke="{C_PURPLE}" stroke-width="1.6"/>')
    out.append(f'  <text x="410" y="129" font-size="9.5" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Metric: Peak Inflow</text>')

    out.append(f'  <rect x="336" y="160" width="148" height="30" rx="6" fill="#D1FAE5" stroke="{C_GREEN}" stroke-width="1.6"/>')
    out.append(f'  <text x="410" y="179" font-size="9.8" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Value: 75,000 m³/s</text>')

    out.append(f'  <rect x="336" y="232" width="148" height="32" rx="6" fill="#FCE7F3" stroke="{C_PURPLE}" stroke-width="1.6"/>')
    out.append(f'  <text x="410" y="251" font-size="9.5" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Metric: Max Inflow</text>')

    out.append(f'  <rect x="336" y="282" width="148" height="30" rx="6" fill="#D1FAE5" stroke="{C_GREEN}" stroke-width="1.6"/>')
    out.append(f'  <text x="410" y="301" font-size="9.8" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Value: 55,000 m³/s</text>')

    # Passage nodes at bottom of Stage 1
    out.append(f'  <rect x="34" y="366" width="206" height="50" rx="6" fill="#FEF3C7" stroke="{C_AMBER}" stroke-width="1.8"/>')
    out.append(f'  <text x="137" y="385" font-size="9.5" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Passage WH-SX-2020-U08-P01</text>')
    out.append(f'  <text x="137" y="401" font-size="8.8" text-anchor="middle" fill="{C_GRAY}">"...Flood #5 peak inflow 75,000 m³/s..."</text>')

    out.append(f'  <rect x="278" y="366" width="206" height="50" rx="6" fill="#FEF3C7" stroke="{C_AMBER}" stroke-width="1.8"/>')
    out.append(f'  <text x="381" y="385" font-size="9.5" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Passage WH-SX-2021-U06-P01</text>')
    out.append(f'  <text x="381" y="401" font-size="8.8" text-anchor="middle" fill="{C_GRAY}">"...2021 max inflow 55,000 m³/s..."</text>')

    # Edges inside Stage 1
    # Entity -> Events
    out.append(f'  <line x1="148" y1="194" x2="186" y2="142" stroke="{C_BLUE}" stroke-width="1.6" marker-end="url(#arr_bl)"/>')
    out.append('  <text x="145" y="160" font-size="8" fill="#0072B2" transform="rotate(-38 145 160)">HAS_EVENT</text>')
    out.append(f'  <line x1="148" y1="220" x2="186" y2="264" stroke="{C_BLUE}" stroke-width="1.6" marker-end="url(#arr_bl)"/>')
    out.append(f'  <line x1="130" y1="232" x2="186" y2="326" stroke="#9CA3AF" stroke-width="1.1" stroke-dasharray="3,2"/>')
    # NEXT_EVENT between 2020 and 2021
    out.append(f'  <line x1="245" y1="158" x2="245" y2="244" stroke="{C_VERM}" stroke-width="1.8" stroke-dasharray="4,2" marker-end="url(#arr_vm)"/>')
    out.append('  <text x="251" y="205" font-size="8.2" font-weight="bold" fill="#D55E00">NEXT_EVENT</text>')
    # Event -> Metric -> Value
    out.append(f'  <line x1="302" y1="126" x2="334" y2="126" stroke="{C_DARK}" stroke-width="1.3" marker-end="url(#arr_dk)"/>')
    out.append(f'  <line x1="410" y1="142" x2="410" y2="158" stroke="{C_DARK}" stroke-width="1.3" marker-end="url(#arr_dk)"/>')
    out.append(f'  <line x1="302" y1="256" x2="334" y2="248" stroke="{C_DARK}" stroke-width="1.3" marker-end="url(#arr_dk)"/>')
    out.append(f'  <line x1="410" y1="264" x2="410" y2="280" stroke="{C_DARK}" stroke-width="1.3" marker-end="url(#arr_dk)"/>')
    # SYNONYM_OF between Peak Inflow & Max Inflow
    out.append(f'  <path d="M 484 126 C 496 160, 496 214, 484 248" fill="none" stroke="{C_PURPLE}" stroke-width="1.5" stroke-dasharray="3,2"/>')
    out.append(f'  <text x="488" y="196" font-size="7.8" fill="{C_PURPLE}" transform="rotate(-90 488 196)">SYNONYM_OF</text>')
    # EVIDENCED_BY (Event -> Passage)
    out.append(f'  <path d="M 205 158 C 175 240, 150 300, 137 364" fill="none" stroke="{C_AMBER}" stroke-width="1.5" marker-end="url(#arr_dk)"/>')
    out.append(f'  <path d="M 272 290 C 310 325, 345 340, 372 364" fill="none" stroke="{C_AMBER}" stroke-width="1.5" marker-end="url(#arr_dk)"/>')
    out.append('  <text x="310" y="346" font-size="8" font-weight="bold" fill="#B45309">EVIDENCED_BY</text>')
    # ADJACENT / MENTIONED_IN subtle link
    out.append(f'  <line x1="240" y1="391" x2="276" y2="391" stroke="{C_GRAY}" stroke-width="1.2" stroke-dasharray="3,2"/>')
    out.append('  <text x="258" y="384" font-size="7.5" text-anchor="middle" fill="#6B7280">ADJ / MENT</text>')

    # --- Stage 2 Container: Query Seeding & Sparse TM-PPR (Middle, x=524..818) ---
    out.append(f'  <rect x="524" y="42" width="294" height="390" rx="8" fill="#ECFDF5" stroke="{C_GREEN}" stroke-width="1.8"/>')
    out.append(f'  <rect x="524" y="42" width="294" height="30" rx="8" fill="{C_GREEN}"/>')
    out.append(f'  <text x="538" y="62" font-size="12" font-weight="bold" fill="#FFFFFF">Stage 2: Sparse TM-PPR ({ours_p50_ms:.1f} ms CPU)</text>')

    # Query box at top
    out.append(f'  <rect x="538" y="84" width="266" height="58" rx="6" fill="#FFFFFF" stroke="#A7F3D0" stroke-width="1.4"/>')
    out.append(f'  <text x="548" y="102" font-size="10" font-weight="bold" fill="{C_DARK}">Query q (TST-184, Cross-Year Multi-Hop):</text>')
    out.append(f'  <text x="548" y="118" font-size="9.5" fill="{C_BLUE}">"Three Gorges peak inflow Δ: 2020 vs. 2021?"</text>')
    out.append(f'  <text x="548" y="133" font-size="8.8" fill="{C_GRAY}">0-LLM Parser → T_q={{2020, 2021}}, intent=compare</text>')

    # Four-channel seed + Temporal Gate box
    out.append(f'  <rect x="538" y="156" width="266" height="86" rx="6" fill="#FFFFFF" stroke="#A7F3D0" stroke-width="1.4"/>')
    out.append(f'  <text x="548" y="174" font-size="10" font-weight="bold" fill="{C_DARK}">1. Multi-Anchor Seeding &amp; Temporal Gate:</text>')
    out.append(f'  <text x="548" y="191" font-size="9.2" fill="{C_DARK}">• Vector s combines Entity, Metric, Event &amp; Passage</text>')
    out.append(f'  <text x="548" y="207" font-size="9.2" fill="{C_DARK}">• Exponential gate Φ_time = exp(−β·Δt(T_q, T_v))</text>')
    out.append(f'  <text x="548" y="223" font-size="9" fill="{C_GREEN}">  → Retains 2020 &amp; 2021 (Δt=0); suppresses 2019</text>')
    out.append(f'  <text x="548" y="236" font-size="8.8" fill="{C_GRAY}">  (Offline cached 1024-d embeddings; 0 GPU needed)</text>')

    # Transition & Readout box
    out.append(f'  <rect x="538" y="256" width="266" height="90" rx="6" fill="#FFFFFF" stroke="#A7F3D0" stroke-width="1.4"/>')
    out.append(f'  <text x="548" y="274" font-size="10" font-weight="bold" fill="{C_DARK}">2. Sparse Power Iteration &amp; Readout:</text>')
    out.append(f'  <text x="548" y="291" font-size="9.2" fill="{C_DARK}">• Edge bias w_q(u→v) = λ_τ · Φ_time · (ε + cos+)</text>')
    out.append(f'  <text x="548" y="307" font-size="9.2" fill="{C_DARK}">• p^(k+1) = (1−α)(M_q p^(k) + s·d) + α·s</text>')
    out.append(f'  <text x="548" y="323" font-size="9.2" fill="{C_DARK}">• Subgraph Readout S_sub(u) fuses Passage +</text>')
    out.append(f'  <text x="548" y="338" font-size="9.2" fill="{C_DARK}">  EVIDENCED_BY Event mass (0.60) &amp; dense sim (0.40)</text>')

    # Output ranking pill
    out.append(f'  <rect x="538" y="360" width="266" height="58" rx="6" fill="#D1FAE5" stroke="{C_GREEN}" stroke-width="1.4"/>')
    out.append(f'  <text x="671" y="379" font-size="9.8" font-weight="bold" text-anchor="middle" fill="{C_DARK}">Top Ranked Evidence Retrieved:</text>')
    out.append(f'  <text x="671" y="395" font-size="9" text-anchor="middle" fill="{C_DARK}">Events (2020 &amp; 2021) + Passages (U08-P01, U06-P01)</text>')
    out.append(f'  <text x="671" y="409" font-size="8.6" text-anchor="middle" fill="{C_GREEN}">(BM25+Dense B3 missed 2020 passage &amp; abstained)</text>')

    # --- Stage 3 Container: Closure & Caliber-Safe Guardrail (Right, x=842..1120) ---
    out.append(f'  <rect x="842" y="42" width="278" height="390" rx="8" fill="#FEF2F2" stroke="{C_VERM}" stroke-width="1.8"/>')
    out.append(f'  <rect x="842" y="42" width="278" height="30" rx="8" fill="{C_VERM}"/>')
    out.append('  <text x="856" y="62" font-size="12" font-weight="bold" fill="#FFFFFF">Stage 3: Closure &amp; Caliber-Safe Guard</text>')

    # Atomic closure block
    out.append(f'  <rect x="856" y="84" width="250" height="92" rx="6" fill="#FFFFFF" stroke="#FECACA" stroke-width="1.4"/>')
    out.append(f'  <text x="866" y="102" font-size="10" font-weight="bold" fill="{C_DARK}">Atomic Evidence-Chain Closure:</text>')
    out.append(f'  <text x="866" y="119" font-size="8.8" fill="{C_DARK}">• [U08-P01] Three Gorges | Peak Inflow |</text>')
    out.append(f'  <text x="866" y="133" font-size="8.8" fill="{C_BLUE}">  2020-08-19 | 75,000 m³/s</text>')
    out.append(f'  <text x="866" y="149" font-size="8.8" fill="{C_DARK}">• [U06-P01] Three Gorges | Max Inflow |</text>')
    out.append(f'  <text x="866" y="163" font-size="8.8" fill="{C_BLUE}">  2021 | 55,000 m³/s</text>')

    # Caliber Guard block
    out.append(f'  <rect x="856" y="190" width="250" height="106" rx="6" fill="#FFFFFF" stroke="#FECACA" stroke-width="1.4"/>')
    out.append(f'  <text x="866" y="208" font-size="10" font-weight="bold" fill="{C_DARK}">Caliber-Safe Guardrail:</text>')
    out.append(f'  <text x="866" y="225" font-size="8.8" fill="{C_DARK}">• Isolates (Subject, Metric, Caliber, Unit):</text>')
    out.append(f'  <text x="866" y="239" font-size="8.8" fill="{C_VERM}">  ✓ Inflow bucket (blocks Outflow mixing)</text>')
    out.append(f'  <text x="866" y="255" font-size="8.8" fill="{C_DARK}">• Pre-computed Delta: 75,000 − 55,000</text>')
    out.append(f'  <text x="866" y="269" font-size="8.8" font-weight="bold" fill="{C_GREEN}">  → Δ = 20,000 m³/s</text>')
    out.append(f'  <text x="866" y="285" font-size="8.5" fill="{C_GRAY}">• Out-of-scope year alert triggers abstention</text>')

    # LLM Answer box
    out.append(f'  <rect x="856" y="310" width="250" height="108" rx="6" fill="#FFF7ED" stroke="{C_VERM}" stroke-width="1.6"/>')
    out.append(f'  <text x="866" y="329" font-size="10" font-weight="bold" fill="{C_DARK}">LLM Reader Output (Strict v2 Match):</text>')
    out.append(f'  <text x="866" y="347" font-size="9" fill="{C_DARK}">"2020 peak inflow was 75,000 m³/s and</text>')
    out.append(f'  <text x="866" y="362" font-size="9" fill="{C_DARK}">2021 max inflow was 55,000 m³/s, a</text>')
    out.append(f'  <text x="866" y="377" font-size="9" font-weight="bold" fill="{C_BLUE}">difference of 20,000 m³/s."</text>')
    out.append(f'  <text x="866" y="399" font-size="8.8" font-weight="bold" fill="{C_GREEN}">+9.38 pp on T3+T4 (Holm p &lt; 0.025)</text>')

    # Inter-stage Arrows (Stage 1 -> Stage 2 -> Stage 3)
    out.append(f'  <line x1="500" y1="236" x2="522" y2="236" stroke="#374151" stroke-width="2.4" marker-end="url(#arr_dk)"/>')
    out.append(f'  <line x1="818" y1="236" x2="840" y2="236" stroke="#374151" stroke-width="2.4" marker-end="url(#arr_dk)"/>')

    out.append(f'  <text x="20" y="454" font-size="9.2" fill="{C_GRAY}">Note: Illustrated on real test query TST-184 (Three Gorges 2020 vs. 2021 peak inflow). Solid/dashed edges distinguish structural provenance from temporal and synonym bridges.</text>')
    out.append("</svg>")
    save_svg_png_pdf("\n".join(out), "fig1_eemv_hipporag_framework")


def build_fig2_main_comparison(main_data: dict[str, Any], stats_data: dict[str, Any]) -> None:
    W, H = 1140, 510
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#FFFFFF;font-family:Arial, \'Microsoft YaHei\', sans-serif;">',
        f'  <text x="24" y="28" font-size="14.5" font-weight="bold" fill="{C_DARK}">Fig. 2  Strict-Accuracy Comparison Across Question Types and Dual LLM Backbones (HydroMultiHop-500 v3, n = 400)</text>',
    ]
    methods_cfg = [
        ("B2_Naive_Dense_RAG", "Naive Dense", C_AMBER),
        ("B3_Hybrid_BM25_Dense", "BM25+Dense", C_PURPLE),
        ("B4_LightRAG", "LightRAG*", C_GREEN),
        ("B5_Vanilla_HippoRAG2", "HippoRAG 2*", C_VERM),
        ("B6_EEMV_Baseline", "EEMV-Base", C_SKY),
        ("B7_EEMV_Vanilla_PPR", "EEMV+Vanilla PPR", C_GRAY),
        ("Ours_EEMV_HippoRAG", "EEMV-HippoRAG (Ours)", C_BLUE),
    ]
    cats = [
        ("overall", "Overall"),
        ("T1_single_hop", "T1 Single"),
        ("T2_static", "T2 Static"),
        ("T3_multihop", "T3 MultiHop"),
        ("T4_aggregation", "T4 Aggreg."),
        ("T5_unanswerable", "T5 Abstain"),
    ]

    for idx, (_, label, col) in enumerate(methods_cfg):
        lx = 24 + idx * 152
        out.append(f'  <rect x="{lx}" y="42" width="14" height="14" rx="2" fill="{col}"/>')
        out.append(f'  <text x="{lx + 20}" y="53" font-size="11.5" fill="{C_DARK}" font-weight="{"bold" if "Ours" in label else "normal"}">{esc(label)}</text>')

    backbones = [
        ("deepseek-v4.1-flash", "Panel A: DeepSeek-V4.1-Flash Backbone", 24),
        ("qwen3.7-flash", "Panel B: Qwen3.7-Flash Backbone", 584),
    ]

    for bb_key, panel_title, px0 in backbones:
        pw, py0, ph = 528, 124, 310
        out.append(f'  <text x="{px0}" y="80" font-size="12.5" font-weight="bold" fill="{C_DARK}">{esc(panel_title)}</text>')
        for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            yy = py0 + ph - tick * ph
            out.append(f'  <line x1="{px0 + 38}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
            out.append(f'  <text x="{px0 + 32}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{C_GRAY}">{tick:.1f}</text>')

        out.append(f'  <line x1="{px0 + 38}" y1="{py0}" x2="{px0 + 38}" y2="{py0 + ph}" stroke="{C_DARK}" stroke-width="1.2"/>')
        out.append(f'  <line x1="{px0 + 38}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{C_DARK}" stroke-width="1.2"/>')

        sums = main_data["backbones"][bb_key]["summaries"]
        grp_w = (pw - 46) / len(cats)
        bar_w = (grp_w - 14) / len(methods_cfg)

        t3_x0 = t4_x1 = None
        for ci, (ckey, clabel) in enumerate(cats):
            gx = px0 + 44 + ci * grp_w
            if ckey == "T3_multihop":
                t3_x0 = gx
            if ckey == "T4_aggregation":
                t4_x1 = gx + len(methods_cfg) * bar_w
            for mi, (mkey, _, col) in enumerate(methods_cfg):
                val = sums[mkey]["overall_strict_acc"] if ckey == "overall" else sums[mkey]["by_type"][ckey]["strict_acc"]
                bh = max(1.0, val * ph)
                bx = gx + mi * bar_w
                by = py0 + ph - bh
                out.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 1.2:.1f}" height="{bh:.1f}" fill="{col}"/>')
                if mkey == "Ours_EEMV_HippoRAG":
                    # 1-decimal precision matching Table 5 / Table 6 / Fig. 3
                    out.append(f'  <text x="{bx + (bar_w-1.2)/2:.1f}" y="{by - 4:.1f}" font-size="7.8" font-weight="bold" text-anchor="middle" fill="{C_BLUE}">{val*100:.1f}</text>')
            out.append(f'  <text x="{gx + (grp_w - 14)/2:.1f}" y="{py0 + ph + 18}" font-size="10.5" text-anchor="middle" fill="{C_DARK}">{esc(clabel)}</text>')

        if t3_x0 is not None and t4_x1 is not None:
            c_sub = stats_data["subset_contrasts_vs_bm25_dense"][bb_key]["T3+T4_complex"]
            d_pct = c_sub["delta_acc"] * 100.0
            p_h = c_sub["mcnemar_p_holm"]
            star = "**" if p_h < 0.01 else ("*" if p_h < 0.05 else "")
            by_b = py0 - 16
            cx_mid = (t3_x0 + t4_x1) / 2.0
            out.append(f'  <path d="M {t3_x0 + 4:.1f} {by_b + 8:.1f} L {t3_x0 + 4:.1f} {by_b:.1f} L {t4_x1 - 4:.1f} {by_b:.1f} L {t4_x1 - 4:.1f} {by_b + 8:.1f}" fill="none" stroke="{C_BLUE}" stroke-width="1.4"/>')
            out.append(f'  <rect x="{cx_mid - 118:.1f}" y="{by_b - 22:.1f}" width="236" height="19" rx="4" fill="#EFF6FF" stroke="{C_BLUE}" stroke-width="1"/>')
            out.append(f'  <text x="{cx_mid:.1f}" y="{by_b - 9:.1f}" font-size="9.5" font-weight="bold" text-anchor="middle" fill="{C_BLUE}">T3+T4 vs BM25+Dense: +{d_pct:.1f}% (Holm p={p_h:.3f}{star})</text>')

    out.append(f'  <text x="24" y="476" font-size="9.5" fill="{C_GRAY}">Note: Evaluated on HydroMultiHop-500 v3 (Test n = 400; Retrieval n = 320 answerable items). Strict v2 enforces unit compatibility and extremum attribution.</text>')
    out.append(f'  <text x="24" y="492" font-size="9.5" fill="{C_GRAY}">Bars start at zero; blue bar-top labels denote Ours (% to 1 decimal place). Holm correction covers 4 prespecified B3 subset comparisons. *Same-corpus reimplementations.</text>')
    out.append("</svg>")
    save_svg_png_pdf("\n".join(out), "fig2_main_comparison_by_type")


def build_fig3_ablations(abl_data: dict[str, Any]) -> None:
    """Unified sign convention matching Table 7: Delta = Variant - Full (negative = accuracy drop)."""
    W, H = 1040, 445
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#FFFFFF;font-family:Arial, \'Microsoft YaHei\', sans-serif;">',
        f'  <text x="24" y="28" font-size="14.5" font-weight="bold" fill="{C_DARK}">Fig. 3  Controlled Single-Variable Ablation Study (HydroMultiHop-500 v3, n = 400, DeepSeek-V4.1-Flash)</text>',
    ]
    variants = [
        ("Full_EEMV_HippoRAG", "Full EEMV-HippoRAG", C_BLUE),
        ("wo_Passage_Nodes", "w/o Passage Nodes", C_VERM),
        ("wo_Temporal_Weight", "w/o Temporal Gate (β=0)", C_AMBER),
        ("wo_Atomic_Closure_Guard_Kept", "w/o Atomic Closure (Guard Kept)", C_PURPLE),
        ("wo_Aggregation_Guard", "w/o Caliber Guard", C_GREEN),
        ("wo_Synonym_and_Weak", "w/o Synonym & Weak Edges", C_SKY),
    ]
    sums = abl_data["summaries"]
    sigs = abl_data["significance_vs_full"]

    px0, py0, pw, ph = 215, 68, 315, 290
    out.append(f'  <text x="24" y="54" font-size="12.5" font-weight="bold" fill="{C_DARK}">Panel A: Overall Accuracy (0–100%)</text>')
    for tick in (0.0, 0.25, 0.50, 0.75, 1.0):
        xx = px0 + tick * pw
        out.append(f'  <line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0 + ph}" stroke="{C_GRID}" stroke-width="1"/>')
        out.append(f'  <text x="{xx:.1f}" y="{py0 + ph + 16}" font-size="10" text-anchor="middle" fill="{C_GRAY}">{int(tick*100)}%</text>')
    out.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="{C_DARK}" stroke-width="1.2"/>')

    row_h = ph / len(variants)
    for idx, (vkey, vlabel, col) in enumerate(variants):
        acc = sums[vkey]["overall_strict_acc"]
        ry = py0 + idx * row_h + 8
        bh = row_h - 16
        bw = acc * pw
        out.append(f'  <text x="{px0 - 10}" y="{ry + bh/2 + 4:.1f}" font-size="11.5" text-anchor="end" fill="{C_DARK}" font-weight="{"bold" if idx==0 else "normal"}">{esc(vlabel)}</text>')
        out.append(f'  <rect x="{px0}" y="{ry:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
        delta_txt = ""
        if idx > 0:
            st = sigs.get(f"Full_vs_{vkey}", {}).get("strict", {})
            # Variant - Full (negative = accuracy drop upon removal, matching Table 7)
            diff_vf = -float(st.get("delta_acc", 0.0))
            p_m = st.get("mcnemar_p", 1.0)
            star = "**" if p_m < 0.01 else ("*" if p_m < 0.05 else "")
            sign = "+" if diff_vf > 0 else ""
            delta_txt = f" ({sign}{diff_vf*100:.1f}%{star})"
        out.append(f'  <text x="{px0 + bw + 6:.1f}" y="{ry + bh/2 + 4:.1f}" font-size="10.5" fill="{C_DARK}">{acc*100:.1f}%{esc(delta_txt)}</text>')

    bx0, by0, bw_p = 640, 68, 370
    out.append(f'  <text x="{bx0}" y="54" font-size="12.5" font-weight="bold" fill="{C_DARK}">Panel B: Diagnostic Task Breakdown (%)</text>')
    diag_cols = [("T1_single_hop", "T1 Single"), ("T2_static", "T2 Static"), ("T3_multihop", "T3 MultiHop"), ("T4_aggregation", "T4 Aggreg."), ("T5_unanswerable", "T5 Abstain")]
    cw = bw_p / len(diag_cols)
    for ci, (_, clbl) in enumerate(diag_cols):
        out.append(f'  <text x="{bx0 + ci*cw + cw/2:.1f}" y="{by0 - 4}" font-size="10.5" font-weight="bold" text-anchor="middle" fill="{C_DARK}">{esc(clbl)}</text>')

    full_by_t = sums["Full_EEMV_HippoRAG"]["by_type"]
    for ri, (vkey, _, _) in enumerate(variants):
        ry = by0 + ri * row_h + 4
        ch = row_h - 8
        for ci, (tkey, _) in enumerate(diag_cols):
            val = sums[vkey]["by_type"].get(tkey, {"strict_acc": 0.0})["strict_acc"]
            drop = full_by_t.get(tkey, {"strict_acc": 0.0})["strict_acc"] - val
            bg = "#EFF6FF" if ri == 0 else ("#FEE2E2" if drop >= 0.05 else ("#FEF3C7" if drop >= 0.02 else "#F9FAFB"))
            cx = bx0 + ci * cw + 3
            out.append(f'  <rect x="{cx:.1f}" y="{ry:.1f}" width="{cw - 6:.1f}" height="{ch:.1f}" rx="4" fill="{bg}" stroke="#D1D5DB"/>')
            out.append(f'  <text x="{cx + (cw-6)/2:.1f}" y="{ry + ch/2 + 4:.1f}" font-size="11" font-weight="{"bold" if ri==0 or drop>=0.05 else "normal"}" text-anchor="middle" fill="{C_DARK}">{val*100:.1f}</text>')

    out.append(f'  <text x="24" y="410" font-size="9.5" fill="{C_GRAY}">Note: Atomic Closure is isolated while Guard, static facts, PPR, and Passage selection are held fixed. Parentheses report Δ = Variant − Full (matching Table 7).</text>')
    out.append(f'  <text x="24" y="426" font-size="9.5" fill="{C_GRAY}">Stars indicate two-sided exact McNemar p (** p &lt; 0.01). Coupling source Passage nodes with EEMV paths is the sole statistically significant controlled driver.</text>')
    out.append("</svg>")
    save_svg_png_pdf("\n".join(out), "fig3_ablation_study")


def build_fig4_sensitivity_and_pareto(sens_data: dict[str, Any], main_data: dict[str, Any]) -> None:
    W, H = 1140, 415
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#FFFFFF;font-family:Arial, \'Microsoft YaHei\', sans-serif;">',
        f'  <text x="24" y="28" font-size="14.5" font-weight="bold" fill="{C_DARK}">Fig. 4  Hyperparameter Sensitivity (α, β) and Accuracy–Token Efficiency Frontier (HydroMultiHop-500 v3; Acc n = 400; Recall n = 320)</text>',
    ]

    def _line_panel(px0: float, title: str, xlabel: str, xs: list[float], ys_acc: list[float], ys_r5: list[float], show_legend: bool = False) -> None:
        pw, py0, ph = 310, 76, 255
        out.append(f'  <text x="{px0}" y="56" font-size="12" font-weight="bold" fill="{C_DARK}">{esc(title)}</text>')
        all_v = ys_acc + ys_r5
        ymin = max(0.0, min(all_v) - 0.08)
        ymax = min(1.0, max(all_v) + 0.05)
        if ymax - ymin < 0.15:
            ymin = max(0.0, ymax - 0.20)

        for k in range(5):
            tv = ymin + k * (ymax - ymin) / 4.0
            yy = py0 + ph - (tv - ymin) / (ymax - ymin) * ph
            out.append(f'  <line x1="{px0 + 40}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{C_GRID}"/>')
            out.append(f'  <text x="{px0 + 35}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="{C_GRAY}">{tv*100:.0f}%</text>')

        out.append(f'  <line x1="{px0 + 40}" y1="{py0}" x2="{px0 + 40}" y2="{py0 + ph}" stroke="{C_DARK}"/>')
        out.append(f'  <line x1="{px0 + 40}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{C_DARK}"/>')

        xmin, xmax = min(xs), max(xs)
        pts_acc, pts_r5 = [], []
        for xv, ya, yr in zip(xs, ys_acc, ys_r5):
            xx = px0 + 58 + (xv - xmin) / max(1e-6, xmax - xmin) * (pw - 78)
            yya = py0 + ph - (ya - ymin) / (ymax - ymin) * ph
            yyr = py0 + ph - (yr - ymin) / (ymax - ymin) * ph
            pts_acc.append((xx, yya, xv, ya))
            pts_r5.append((xx, yyr, xv, yr))
            out.append(f'  <text x="{xx:.1f}" y="{py0 + ph + 16}" font-size="10" text-anchor="middle" fill="{C_DARK}">{xv}</text>')

        out.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts_acc)}" fill="none" stroke="{C_BLUE}" stroke-width="2.2"/>')
        out.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts_r5)}" fill="none" stroke="{C_VERM}" stroke-width="2.0" stroke-dasharray="5,3"/>')
        for x, y, _, v in pts_acc:
            out.append("  " + draw_marker(x, y, "circle", C_BLUE))
            out.append(f'  <text x="{x:.1f}" y="{y - 8:.1f}" font-size="9.5" text-anchor="middle" fill="{C_BLUE}">{v*100:.1f}</text>')
        for x, y, _, _ in pts_r5:
            out.append("  " + draw_marker(x, y, "square", C_VERM))

        if show_legend:
            lx, ly = px0 + 56, py0 + ph - 42
            out.append(f'  <line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{C_BLUE}" stroke-width="2.2"/>')
            out.append("  " + draw_marker(lx + 10, ly, "circle", C_BLUE, r=3.8))
            out.append(f'  <text x="{lx + 26}" y="{ly + 3.5}" font-size="9.5" fill="{C_DARK}">Strict-Acc (%)</text>')
            out.append(f'  <line x1="{lx}" y1="{ly + 18}" x2="{lx + 20}" y2="{ly + 18}" stroke="{C_VERM}" stroke-width="2.0" stroke-dasharray="4,2"/>')
            out.append("  " + draw_marker(lx + 10, ly + 18, "square", C_VERM, r=3.6))
            out.append(f'  <text x="{lx + 26}" y="{ly + 21.5}" font-size="9.5" fill="{C_DARK}">Recall@5 (n=320)</text>')

        out.append(f'  <text x="{px0 + 40 + (pw-40)/2:.1f}" y="{py0 + ph + 36}" font-size="11" text-anchor="middle" fill="{C_DARK}">{esc(xlabel)}</text>')

    a_rows = sens_data["alpha_sweep"]
    _line_panel(24, "Panel A: Damping Factor α", "Restart Probability α",
                [r["alpha"] for r in a_rows], [r["overall_strict_acc"] for r in a_rows], [r["recall_at_5"] for r in a_rows], show_legend=True)

    b_rows = sens_data["beta_sweep"]
    _line_panel(384, "Panel B: Temporal Decay β", "Temporal Decay Coefficient β",
                [r["beta"] for r in b_rows], [r["overall_strict_acc"] for r in b_rows], [r["recall_at_5"] for r in b_rows], show_legend=False)

    px0, pw, py0, ph = 744, 372, 76, 255
    out.append(f'  <text x="{px0}" y="56" font-size="12" font-weight="bold" fill="{C_DARK}">Panel C: Accuracy vs. Measured Input Tokens</text>')
    sums = main_data["backbones"]["deepseek-v4.1-flash"]["summaries"]
    m_pts = [
        ("Naive Dense", sums["B2_Naive_Dense_RAG"], C_AMBER, "triangle"),
        ("BM25+Dense", sums["B3_Hybrid_BM25_Dense"], C_PURPLE, "diamond"),
        ("LightRAG*", sums["B4_LightRAG"], C_GREEN, "square"),
        ("HippoRAG 2*", sums["B5_Vanilla_HippoRAG2"], C_VERM, "square"),
        ("EEMV-Base", sums["B6_EEMV_Baseline"], C_SKY, "triangle"),
        ("EEMV+Vanilla PPR", sums["B7_EEMV_Vanilla_PPR"], C_GRAY, "diamond"),
        ("Ours", sums["Ours_EEMV_HippoRAG"], C_BLUE, "circle"),
    ]
    toks = [m[1]["avg_input_tokens"] for m in m_pts]
    accs = [m[1]["overall_strict_acc"] for m in m_pts]
    tmin, tmax = max(0.0, min(toks) - 450), max(toks) + 520
    amin, amax = max(0.0, min(accs) - 0.08), min(1.0, max(accs) + 0.06)

    for k in range(5):
        tv = amin + k * (amax - amin) / 4.0
        yy = py0 + ph - (tv - amin) / (amax - amin) * ph
        out.append(f'  <line x1="{px0 + 42}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{C_GRID}"/>')
        out.append(f'  <text x="{px0 + 37}" y="{yy + 4:.1f}" font-size="10" text-anchor="end" fill="{C_GRAY}">{tv*100:.0f}%</text>')
    out.append(f'  <line x1="{px0 + 42}" y1="{py0}" x2="{px0 + 42}" y2="{py0 + ph}" stroke="{C_DARK}"/>')
    out.append(f'  <line x1="{px0 + 42}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{C_DARK}"/>')

    for k in range(4):
        tk = tmin + k * (tmax - tmin) / 3.0
        xx = px0 + 42 + (tk - tmin) / (tmax - tmin) * (pw - 52)
        out.append(f'  <text x="{xx:.1f}" y="{py0 + ph + 16}" font-size="10" text-anchor="middle" fill="{C_GRAY}">{int(tk)}</text>')

    callout_cfg = {
        "Ours":               (+6, -14, "start", False),
        "EEMV+Vanilla PPR":   (-30, -24, "end", True),
        "BM25+Dense":         (-42,  -4, "end", True),
        "Naive Dense":        (-36, +18, "end", True),
        "HippoRAG 2*":        (+18, +26, "start", True),
        "EEMV-Base":          (+10,  +4, "start", False),
        "LightRAG*":          (+10,  +4, "start", False),
    }
    for lbl, sdict, col, shp in m_pts:
        xx = px0 + 42 + (sdict["avg_input_tokens"] - tmin) / (tmax - tmin) * (pw - 52)
        yy = py0 + ph - (sdict["overall_strict_acc"] - amin) / (amax - amin) * ph
        dx, dy, anchor, draw_line = callout_cfg[lbl]
        if draw_line:
            lx = xx + dx + (3 if anchor == "end" else -3)
            ly = yy + dy - 3
            out.append(f'  <line x1="{xx:.1f}" y1="{yy:.1f}" x2="{lx:.1f}" y2="{ly:.1f}" stroke="{col}" stroke-width="0.9" stroke-opacity="0.75"/>')
        out.append("  " + draw_marker(xx, yy, shp, col, r=5.6 if lbl == "Ours" else 4.8))
        out.append(f'  <text x="{xx + dx:.1f}" y="{yy + dy:.1f}" font-size="9.8" font-weight="{"bold" if lbl=="Ours" else "normal"}" text-anchor="{anchor}" fill="{col}">{esc(lbl)} ({sdict["overall_strict_acc"]*100:.1f}%)</text>')

    out.append(f'  <text x="{px0 + 42 + (pw-42)/2:.1f}" y="{py0 + ph + 36}" font-size="11" text-anchor="middle" fill="{C_DARK}">Measured Avg. Input Tokens</text>')
    out.append(f'  <text x="24" y="392" font-size="9.5" fill="{C_GRAY}">Note: Panels A–B use zoomed y-axes with exact ticks; blue circles = Strict-Acc, dashed vermilion squares = Recall@5 (Test-320). Panel C reports measured input tokens</text>')
    out.append(f'  <text x="24" y="407" font-size="9.5" fill="{C_GRAY}">on DeepSeek-V4.1-Flash (details in Supplementary Table S5). *Same-corpus API-compatible reimplementations.</text>')
    out.append("</svg>")
    save_svg_png_pdf("\n".join(out), "fig4_sensitivity_and_pareto")


def main() -> None:
    main_data = json.loads((RESULTS_DIR / "test_400_v3_main_table.json").read_text(encoding="utf-8"))
    abl_data = json.loads((RESULTS_DIR / "test_400_v3_ablations.json").read_text(encoding="utf-8"))
    sens_data = json.loads((RESULTS_DIR / "test_400_v3_sensitivity.json").read_text(encoding="utf-8"))
    stats_data = json.loads((RESULTS_DIR / "route_a_statistics_v3.json").read_text(encoding="utf-8"))
    if not abl_data.get("complete") or not sens_data.get("complete"):
        raise ValueError("Refusing to render figures from incomplete v3 ablations/sensitivity")
    for backbone in ("deepseek-v4.1-flash", "qwen3.7-flash"):
        if any(rows for rows in main_data["backbones"][backbone]["pending"].values()):
            raise ValueError(f"Refusing to render incomplete main results: {backbone}")

    ours_p50 = float(main_data["backbones"]["deepseek-v4.1-flash"]["summaries"]["Ours_EEMV_HippoRAG"]["retrieval_cpu_p50_ms"])
    build_fig1_architecture(ours_p50)
    build_fig2_main_comparison(main_data, stats_data)
    build_fig3_ablations(abl_data)
    build_fig4_sensitivity_and_pareto(sens_data, main_data)
    print("Generated publication-polished v3 EN figures in", FIG_DIR)


if __name__ == "__main__":
    main()
