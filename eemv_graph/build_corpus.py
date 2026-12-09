# -*- coding: utf-8 -*-
"""Milestone 1: Build unified corpus (4 existing reports + OCR'd WH-SX-2021),
segment into logical units, slice into passages.jsonl (DOC-Uxx-Pyy), and export corpus_manifest.json.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from html.parser import HTMLParser
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_a.build_g1_d_units import build_sections, merge_small, split_long
from paper_a.table_slicer import doc_context_line, slice_unit_for_inference

OCR_2021_JSON = pathlib.Path(__file__).resolve().parent / "cache" / "ocr_2021" / "WH-SX-2021_ocr_pages.json"
CORPUS_DIR = pathlib.Path(__file__).resolve().parent / "corpus"

DOC_META: dict[str, dict[str, Any]] = {
    "WH-TH-2023": {
        "year": 2023,
        "project_or_basin": "太湖流域及东南诸河",
        "source_file": "2023太湖流域及东南诸河.pdf",
        "split_in_paper_a": "D (LRE)",
    },
    "WH-TH-2024": {
        "year": 2024,
        "project_or_basin": "太湖流域及东南诸河",
        "source_file": "2024太湖流域及东南诸河.pdf",
        "split_in_paper_a": "T (LRE)",
    },
    "WH-SX-2019": {
        "year": 2019,
        "project_or_basin": "长江三峡工程",
        "source_file": "长江三峡工程运行实录2019.pdf",
        "split_in_paper_a": "T (LRE)",
    },
    "WH-SX-2020": {
        "year": 2020,
        "project_or_basin": "长江三峡工程",
        "source_file": "长江三峡工程运行实录2020.pdf",
        "split_in_paper_a": "D (LRE)",
    },
    "WH-SX-2021": {
        "year": 2021,
        "project_or_basin": "长江三峡工程",
        "source_file": "长江三峡工程运行实录2021.pdf",
        "split_in_paper_a": "NEW_OCR",
    },
}


class _HTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cur_cell: list[str] | None = None
        self._colspan = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in ("td", "th") and self._cur_row is not None:
            self._cur_cell = []
            d = dict(attrs)
            try:
                self._colspan = max(1, int(d.get("colspan") or 1))
            except ValueError:
                self._colspan = 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._cur_row is not None and self._cur_cell is not None:
            txt = re.sub(r"\s+", " ", "".join(self._cur_cell)).strip()
            self._cur_row.append(txt)
            for _ in range(self._colspan - 1):
                self._cur_row.append("")
            self._cur_cell = None
            self._colspan = 1
        elif t == "tr" and self._cur_row is not None:
            if any(c for c in self._cur_row):
                self.rows.append(self._cur_row)
            self._cur_row = None

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._cur_cell.append(data)


def _clean_inline_latex(text: str) -> str:
    """Convert inline LaTeX math like $22500 \\mathrm{~m}^{3} / \\mathrm{s}$ into plain text."""
    def _repl(m: re.Match[str]) -> str:
        inner = m.group(1)
        inner = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", inner)
        inner = inner.replace("~", " ").replace("^{3}", "³").replace("^3", "³").replace("^{2}", "²").replace("^2", "²")
        inner = inner.replace("\\%", "%").replace("\\times", "×").replace("\\cdot", "·")
        inner = re.sub(r"\\[a-zA-Z]+", "", inner)
        inner = inner.replace("{", "").replace("}", "").strip()
        inner = re.sub(r"\s*/\s*", "/", inner)
        inner = re.sub(r"\s+", " ", inner)
        return inner

    text = re.sub(r"\$([^$]+)\$", _repl, text)
    text = text.replace("\\%", "%")
    return text


def _rows_to_table_lines(rows_raw: list[list[str]]) -> list[str]:
    if not rows_raw:
        return []
    if len(rows_raw) == 1:
        return ["[TABLE_ROW] " + "；".join(c for c in rows_raw[0] if c)]
    headers = rows_raw[0]
    # Check if row 1 is a sub-header (e.g. merged multi-level header where row 0 has empty cells or subheader has non-numeric headers)
    data_start = 1
    if len(rows_raw) >= 3 and sum(1 for c in rows_raw[1] if c and not re.search(r"\d", c)) >= max(2, len(headers) // 2):
        # Merge 2 header rows
        merged_h = []
        last_top = ""
        for idx in range(max(len(headers), len(rows_raw[1]))):
            top = headers[idx] if idx < len(headers) else ""
            if top:
                last_top = top
            sub = rows_raw[1][idx] if idx < len(rows_raw[1]) else ""
            if top and sub and top != sub:
                merged_h.append(f"{top}-{sub}")
            elif sub and last_top and not top:
                merged_h.append(f"{last_top}-{sub}")
            else:
                merged_h.append(top or sub or f"列{idx+1}")
        headers = merged_h
        data_start = 2

    out: list[str] = []
    for r in rows_raw[data_start:]:
        pairs = []
        for idx, val in enumerate(r):
            if not val:
                continue
            col = headers[idx] if idx < len(headers) and headers[idx] else f"列{idx+1}"
            pairs.append(f"{col}={val}")
        if pairs:
            out.append("[TABLE_ROW] " + "；".join(pairs))
    return out


def _parse_latex_tabular(block: str) -> list[str]:
    body = re.sub(r"\\begin\{tabular\}\{[^}]*\}", "", block)
    body = re.sub(r"\\end\{tabular\}", "", body)
    body = re.sub(r"\\hline|\\cline\{[^}]*\}", "", body)
    raw_lines = [ln.strip() for ln in body.split("\\\\") if ln.strip()]
    rows: list[list[str]] = []
    for ln in raw_lines:
        cells: list[str] = []
        for cell in ln.split("&"):
            c = cell.strip()
            m_mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", c)
            if m_mc:
                span = max(1, int(m_mc.group(1)))
                val = _clean_inline_latex(m_mc.group(2)).strip()
                cells.append(val)
                for _ in range(span - 1):
                    cells.append("")
            else:
                cells.append(_clean_inline_latex(c).strip())
        if any(cells):
            rows.append(cells)
    return _rows_to_table_lines(rows)


def _parse_html_table(block: str) -> list[str]:
    p = _HTMLTableParser()
    p.feed(block)
    return _rows_to_table_lines(p.rows)


def _parse_md_table(table_lines: list[str]) -> list[str]:
    rows_raw: list[list[str]] = []
    for ln in table_lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "") or c == "" for c in cells):
            continue
        rows_raw.append(cells)
    return _rows_to_table_lines(rows_raw)


def _normalize_ocr_page_text(raw: str) -> str:
    s = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    s = re.sub(r"```[a-zA-Z]*\s*", "", s)
    s = s.replace("```", "")
    s = _clean_inline_latex(s)
    # Replace LaTeX tabular blocks
    s = re.sub(
        r"\\begin\{tabular\}.*?\\end\{tabular\}",
        lambda m: "\n" + "\n".join(_parse_latex_tabular(m.group(0))) + "\n",
        s,
        flags=re.S,
    )
    # Replace HTML table blocks
    s = re.sub(
        r"<table\b[^>]*>.*?</table>",
        lambda m: "\n" + "\n".join(_parse_html_table(m.group(0))) + "\n",
        s,
        flags=re.S | re.I,
    )
    # Convert HTML <p> tags into lines and strip html/body wrappers
    s = re.sub(r"</?(?:html|body)[^>]*>", "", s, flags=re.I)
    s = re.sub(r"<p[^>]*>", "\n", s, flags=re.I)
    s = re.sub(r"</p>", "\n", s, flags=re.I)
    return s


def ocr_2021_to_blocks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert WH-SX-2021 OCR pages into parse_pilot-compatible block dicts."""
    blocks: list[dict[str, Any]] = []
    seen_l1_titles: set[str] = set()
    carry_para: dict[str, Any] | None = None

    for p in pages:
        pno = int(p["page"])
        raw_text = (p.get("text") or "").strip()
        if not raw_text:
            continue
        text = _normalize_ocr_page_text(raw_text)
        lines = text.splitlines()
        i = 0
        first_nonempty_done = False

        while i < len(lines):
            s = lines[i].strip()
            if not s:
                i += 1
                continue

            # Drop running page headers
            s_nospace = re.sub(r"\s+", "", s)
            if s_nospace in {"#长江三峡工程运行实录2021", "长江三峡工程运行实录2021", "#前言", "前言"}:
                if s_nospace == "#前言" and "前言" not in seen_l1_titles and pno == 5:
                    pass
                else:
                    i += 1
                    continue
            if re.fullmatch(r"#*\s*[·•\-—]?\s*\d{1,3}\s*[·•\-—]?", s):
                i += 1
                continue

            if s.startswith("[TABLE_ROW] "):
                blocks.append({"page": pno, "type": "table_row", "text": s[len("[TABLE_ROW] "):]})
                carry_para = None
                i += 1
                first_nonempty_done = True
                continue

            # Markdown table block
            if s.startswith("|"):
                tbl_lines = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    tbl_lines.append(lines[i])
                    i += 1
                for row_txt in _parse_md_table(tbl_lines):
                    txt_clean = row_txt[len("[TABLE_ROW] "):] if row_txt.startswith("[TABLE_ROW] ") else row_txt
                    blocks.append({"page": pno, "type": "table_row", "text": txt_clean})
                carry_para = None
                first_nonempty_done = True
                continue

            # Heading detection & normalization
            m_hd = re.match(r"^(#{1,4})\s+(.+)$", s)
            if m_hd:
                htxt = m_hd.group(2).strip()
                htxt_ns = re.sub(r"\s+", "", htxt)
                if re.match(r"^(图|表)\s*\d", htxt):
                    blocks.append({"page": pno, "type": "caption", "text": htxt})
                    i += 1
                    first_nonempty_done = True
                    continue
                if re.match(r"^\d+\.\d+\.\d+\s*", htxt):
                    lvl = 3
                elif re.match(r"^\d+\.\d+\s*", htxt):
                    lvl = 2
                elif re.match(r"^\(\d+\)|^（\d+）", htxt):
                    lvl = 4
                elif re.match(r"^\d+\s+", htxt) or htxt_ns in {"前言", "三峡工程运行关键节点事件"}:
                    lvl = 1
                else:
                    lvl = min(4, len(m_hd.group(1)))

                if lvl == 1 and htxt_ns in seen_l1_titles:
                    i += 1
                    first_nonempty_done = True
                    continue
                if lvl == 1:
                    seen_l1_titles.add(htxt_ns)

                blocks.append({"page": pno, "type": "heading", "level": lvl, "text": htxt})
                carry_para = None
                i += 1
                first_nonempty_done = True
                continue

            if re.match(r"^(图|表)\s*\d+[-–—.]\d+", s):
                blocks.append({"page": pno, "type": "caption", "text": s})
                i += 1
                first_nonempty_done = True
                continue

            if s in {"续表"}:
                i += 1
                continue

            # Plain paragraph: merge across page boundary if previous paragraph did not end with sentence punctuation
            if (
                not first_nonempty_done
                and carry_para is not None
                and not carry_para["text"].endswith(("。", "！", "？", "：", "；", "”"))
            ):
                carry_para["text"] += s
                carry_para["page_end"] = pno
                if s.endswith(("。", "！", "？", "”")):
                    carry_para = None
            else:
                blk = {"page": pno, "type": "paragraph", "text": s}
                blocks.append(blk)
                carry_para = None if s.endswith(("。", "！", "？", "”")) else blk

            i += 1
            first_nonempty_done = True

    return blocks


def build_2021_units() -> list[dict[str, Any]]:
    pages = json.loads(OCR_2021_JSON.read_text(encoding="utf-8"))
    blocks = ocr_2021_to_blocks(pages)
    secs = []
    for s in merge_small(build_sections(blocks)):
        secs.extend(split_long(s))
    units: list[dict[str, Any]] = []
    for idx, s in enumerate(secs, 1):
        uid = f"WH-SX-2021-U{idx:02d}"
        full_text = "\n".join(s["texts"])
        units.append(
            {
                "unit_id": uid,
                "doc_id": "WH-SX-2021",
                "title": s["title"],
                "chapter_path": s["path"],
                "page_start": s["page"],
                "page_end": s["page_end"],
                "chars": len(full_text),
                "text": full_text,
            }
        )
    return units


def _doc_ctx(doc_id: str) -> str:
    if doc_id == "WH-SX-2021":
        return "[文档所属工程与年度（降水面雨量表主体填“长江上游流域”，水库来水/调度填“三峡水库”，发电填“三峡电站”，严禁填章节名）] 三峡水库 | 2021年"
    return doc_context_line(doc_id)


def _slice_unit_to_passages(unit: dict[str, Any], max_chars: int = 1300) -> list[str]:
    text = str(unit.get("text") or "")
    doc_id = str(unit.get("doc_id") or "")
    cpath = str(unit.get("chapter_path") or unit.get("title") or "")
    if len(text) <= 2500:
        return [text]

    lines = [ln for ln in text.splitlines() if ln.strip()]
    dctx = _doc_ctx(doc_id)
    base_header = f"{dctx}\n[章节背景（勿直接作主体名）] {cpath}".strip()

    prose_lines = [ln for ln in lines if not ln.startswith("[表] ")]
    table_lines = [ln for ln in lines if ln.startswith("[表] ")]

    passages: list[str] = []

    def _chunk_lines(src_lines: list[str], header: str) -> list[str]:
        if not src_lines:
            return []
        budget = max(550, max_chars - len(header) - 2)
        chunks: list[list[str]] = []
        cur: list[str] = []
        cur_len = 0
        for ln in src_lines:
            cost = len(ln) + 1
            if cur and cur_len + cost > budget:
                chunks.append(cur)
                cur = []
                cur_len = 0
            cur.append(ln)
            cur_len += cost
        if cur:
            chunks.append(cur)
        return [header + "\n" + "\n".join(ch) for ch in chunks]

    # Separate prose and table chunks so prose is never duplicated across table slices
    if prose_lines:
        passages.extend(_chunk_lines(prose_lines, base_header))

    if table_lines:
        # Attach short table caption/unit context (last 1-2 short prose lines) + column headers
        tbl_ctx = [base_header]
        for ln in prose_lines[-2:]:
            if len(ln) <= 120:
                tbl_ctx.append(ln)
        cols = [seg.split("=", 1)[0].strip() for seg in table_lines[0][4:].split("；") if "=" in seg]
        if cols:
            tbl_ctx.append("[表头列] " + " | ".join(cols))
        passages.extend(_chunk_lines(table_lines, "\n".join(tbl_ctx)))

    return passages or [text]


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    d_by_doc = json.loads((ROOT / "paper_a" / "g1_package" / "D_units_text_g1.json").read_text(encoding="utf-8"))
    t_by_doc = json.loads((ROOT / "paper_a" / "s2_silver" / "t_units_only.json").read_text(encoding="utf-8"))
    u2021 = build_2021_units()

    units_by_doc: dict[str, list[dict[str, Any]]] = {
        "WH-TH-2023": d_by_doc["WH-TH-2023"],
        "WH-TH-2024": t_by_doc["WH-TH-2024"],
        "WH-SX-2019": t_by_doc["WH-SX-2019"],
        "WH-SX-2020": d_by_doc["WH-SX-2020"],
        "WH-SX-2021": u2021,
    }

    all_units: list[dict[str, Any]] = []
    all_passages: list[dict[str, Any]] = []
    manifest_docs: list[dict[str, Any]] = []

    for doc_id, units in units_by_doc.items():
        meta = DOC_META[doc_id]
        doc_passages = 0
        doc_chars = 0
        for u in units:
            doc_chars += int(u.get("chars") or len(u["text"]))
            all_units.append({**u, "year": meta["year"], "project_or_basin": meta["project_or_basin"]})
            p_texts = _slice_unit_to_passages(u, max_chars=1300)
            for idx, ptxt in enumerate(p_texts, 1):
                pid = f"{u['unit_id']}-P{idx:02d}"
                all_passages.append(
                    {
                        "passage_id": pid,
                        "unit_id": u["unit_id"],
                        "doc_id": doc_id,
                        "year": meta["year"],
                        "project_or_basin": meta["project_or_basin"],
                        "title": u["title"],
                        "chapter_path": u["chapter_path"],
                        "page_start": u["page_start"],
                        "page_end": u["page_end"],
                        "passage_index": idx,
                        "passage_total": len(p_texts),
                        "chars": len(ptxt),
                        "text": ptxt,
                    }
                )
                doc_passages += 1
        manifest_docs.append(
            {
                "doc_id": doc_id,
                "year": meta["year"],
                "project_or_basin": meta["project_or_basin"],
                "source_file": meta["source_file"],
                "split_in_paper_a": meta["split_in_paper_a"],
                "total_chars": doc_chars,
                "logical_units": len(units),
                "passages": doc_passages,
            }
        )

    with (CORPUS_DIR / "units.jsonl").open("w", encoding="utf-8") as f:
        for u in all_units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")

    with (CORPUS_DIR / "passages.jsonl").open("w", encoding="utf-8") as f:
        for p in all_passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    manifest = {
        "total_docs": len(manifest_docs),
        "total_projects_or_basins": len({d["project_or_basin"] for d in manifest_docs}),
        "total_chars": sum(d["total_chars"] for d in manifest_docs),
        "total_logical_units": len(all_units),
        "total_passages": len(all_passages),
        "documents": manifest_docs,
    }
    (CORPUS_DIR / "corpus_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
