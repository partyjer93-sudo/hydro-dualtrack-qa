# -*- coding: utf-8 -*-
"""OCR Chinese pages of 长江三峡工程运行实录2021.pdf via DashScope qwen-vl-ocr-2025-11-20 with disk cache."""
from __future__ import annotations

import base64
import concurrent.futures as cf
import json
import os
import pathlib
import re
import threading
import time
from typing import Any

import httpx
import numpy as np
import pymupdf
from dotenv import load_dotenv
from openai import OpenAI

ROOT = pathlib.Path(__file__).resolve().parent.parent
PDF_PATH = ROOT / "长江三峡工程运行实录2021.pdf"
CACHE_DIR = pathlib.Path(__file__).resolve().parent / "cache" / "ocr_2021"
OUT_MD = CACHE_DIR / "WH-SX-2021_ocr_pages.json"

# Based on 2021 PDF inspection:
# p5-7: 前言, p19-72: 中文正文 (1..53 printed pages)
CHINESE_PAGES_1BASED = list(range(5, 8)) + list(range(19, 73))

OCR_PROMPT = """请精确识别这页中文水利运行报告中的所有正文、标题与表格文字，严格遵守：
1. 按原有层级输出标题：一级章标题用 `# `（如 `# 1 2021年运行概况`、`# 2 枢纽建筑物`、`# 三峡工程运行关键节点事件`），二级节标题用 `## `（如 `## 2.1 大坝`），三级小节标题用 `### `（如 `### 3.3.1 防洪调度`）；
2. 忽略页眉（如“长江三峡工程运行实录 2021”、“1 2021年运行概况”等顶部重复行）和底部页码（如 `· 12 ·` 或独立页码数字）；
3. 若页面中有统计表格，请严格用标准 Markdown 表格输出完整所有行与列（保留表头、单位注、数值与百分号）；
4. 若页面中有插图，仅保留图题（如 `图2-1 ...`），不要描述图片画面；
5. 保持原文全部汉字、数字、小数点、单位符号（如 m³/s、亿m³、亿kW·h、℃）原样，绝不改写、合并或编造内容；若页面为空白或纯插图无文字，输出空字符串。"""


def _get_client() -> OpenAI:
    load_dotenv(ROOT / ".env", override=False)
    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    if not api_key or not base_url:
        raise RuntimeError("Missing DASHSCOPE_API_KEY or DASHSCOPE_BASE_URL in .env")
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=httpx.Client(trust_env=False, timeout=90.0),
    )


def ocr_one_page(doc_path: pathlib.Path, page_1based: int, client: OpenAI) -> dict[str, Any]:
    page_cache = CACHE_DIR / f"page_{page_1based:03d}.json"
    if page_cache.exists():
        return json.loads(page_cache.read_text(encoding="utf-8"))

    doc = pymupdf.open(doc_path)
    page = doc[page_1based - 1]
    pix_gray = page.get_pixmap(dpi=60, colorspace=pymupdf.csGRAY)
    arr = np.frombuffer(pix_gray.samples, dtype=np.uint8)
    dark_ratio = float((arr < 240).mean())
    if dark_ratio < 0.002:
        rec = {"page": page_1based, "text": "", "dark_ratio": dark_ratio, "skipped": True}
        page_cache.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return rec

    pix = page.get_pixmap(dpi=180)
    b64 = base64.b64encode(pix.tobytes("png")).decode("ascii")
    doc.close()

    last_err = ""
    text = ""
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model="qwen-vl-ocr-2025-11-20",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": OCR_PROMPT},
                        ],
                    }
                ],
                temperature=0.0,
                max_tokens=4000,
            )
            text = (resp.choices[0].message.content or "").strip()
            break
        except Exception as e:
            last_err = str(e)
            time.sleep(2 * (attempt + 1))
    else:
        raise RuntimeError(f"OCR failed on page {page_1based}: {last_err}")

    # Strip accidental markdown code fences if model wraps output
    text = re.sub(r"^```(?:markdown|md)?\s*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)

    rec = {"page": page_1based, "text": text.strip(), "dark_ratio": round(dark_ratio, 4), "skipped": False}
    page_cache.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    client = _get_client()
    results: dict[int, dict[str, Any]] = {}
    lock = threading.Lock()

    def worker(pno: int) -> dict[str, Any]:
        rec = ocr_one_page(PDF_PATH, pno, client)
        with lock:
            results[pno] = rec
        return rec

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(worker, CHINESE_PAGES_1BASED))

    ordered = [results[p] for p in CHINESE_PAGES_1BASED]
    OUT_MD.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    total_chars = sum(len(r["text"]) for r in ordered)
    print(f"OCR done: {len(ordered)} pages in {time.time()-t0:.1f}s, total_chars={total_chars}")


if __name__ == "__main__":
    main()
