# -*- coding: utf-8 -*-
"""Deterministic Chinese water-operation time expression -> [time_start, time_end] (YYYY-MM-DD)."""
from __future__ import annotations

import calendar
import re
import unicodedata
from typing import Optional, Tuple


def _last_day(year: int, month: int) -> int:
    month = max(1, min(12, month))
    return calendar.monthrange(year, month)[1]


def _fmt(y: int, m: int, d: int) -> str:
    d = max(1, min(_last_day(y, m), d))
    return f"{y:04d}-{m:02d}-{d:02d}"


def _clean_time_str(raw: str) -> str:
    s = unicodedata.normalize("NFKC", str(raw or "")).strip()
    s = re.sub(r"^(?:月份|时间|年份|时段|日期)\s*[:=]\s*", "", s)
    s = s.replace("—", "-").replace("–", "-").replace("－", "-").replace("～", "~").replace("至", "~")
    s = s.replace("到", "~").replace("－", "-")
    # Strip trailing time-of-day like 14时30分, 14:00, 14时
    s = re.sub(r"\s*\d{1,2}时(?:\d{1,2}分)?", "", s)
    s = re.sub(r"\s*\d{1,2}:\d{2}(?::\d{2})?", "", s)
    s = re.sub(r"\s+", "", s)
    return s


def parse_time_interval(
    time_raw: Optional[str],
    doc_year: Optional[int] = None,
    allow_doc_year_fallback: bool = True,
) -> Tuple[Optional[str], Optional[str]]:
    """Parse Chinese time text into closed interval (time_start, time_end) in YYYY-MM-DD.

    Returns (None, None) when unparseable or explicitly static/timeless.
    """
    if time_raw is None:
        return (None, None)
    s = _clean_time_str(time_raw)
    if not s or s.lower() in {"null", "none", "unknown", "未知", "无", "static", "静态"}:
        return (None, None)

    # Remove common prefix/suffix wrappers
    s_core = re.sub(r"^(?:截至|截止|自|从|于|在)", "", s)
    s_core = re.sub(r"(?:以来|为止|底前|前后|左右|期间|年度岁修|年度|岁修|全过程|全时段)$", "", s_core)

    # 1. Explicit full date range: YYYY年M月D日~YYYY年M月D日 or YYYY-MM-DD~YYYY-MM-DD
    m = re.fullmatch(
        r"(\d{4})[年\-/.](\d{1,2})[月\-/.](\d{1,2})日?[~-](\d{4})[年\-/.](\d{1,2})[月\-/.](\d{1,2})日?",
        s_core,
    )
    if m:
        y1, m1, d1, y2, m2, d2 = map(int, m.groups())
        return (_fmt(y1, m1, d1), _fmt(y2, m2, d2))

    # 2. Same-year month-day range: YYYY年M月D日~M月D日 or M月D日~M月D日
    m = re.fullmatch(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})日[~-](\d{1,2})月(\d{1,2})日", s_core)
    if m:
        y = int(m.group(1)) if m.group(1) else doc_year
        if y:
            m1, d1, m2, d2 = map(int, m.groups()[1:])
            return (_fmt(y, m1, d1), _fmt(y, m2, d2))

    # 3. Same-month day range: (YYYY年)M月D1~D2日
    m = re.fullmatch(r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})日?[~-](\d{1,2})日", s_core)
    if m:
        y = int(m.group(1)) if m.group(1) else doc_year
        if y:
            mo, d1, d2 = map(int, m.groups()[1:])
            return (_fmt(y, mo, d1), _fmt(y, mo, d2))

    # 4. Year-month range: YYYY年M月~YYYY年M月 or YYYY年M~M月 or M~M月
    m = re.fullmatch(r"(\d{4})年(\d{1,2})月[~-](\d{4})年(\d{1,2})月", s_core)
    if m:
        y1, m1, y2, m2 = map(int, m.groups())
        return (_fmt(y1, m1, 1), _fmt(y2, m2, _last_day(y2, m2)))

    m = re.fullmatch(r"(?:(\d{4})年)?(\d{1,2})月?[~-](\d{1,2})月", s_core)
    if m:
        y = int(m.group(1)) if m.group(1) else doc_year
        if y:
            m1, m2 = int(m.group(2)), int(m.group(3))
            if 1 <= m1 <= 12 and 1 <= m2 <= 12:
                return (_fmt(y, m1, 1), _fmt(y, m2, _last_day(y, m2)))

    # 5. Year range: YYYY~YYYY年 or YYYY年~YYYY年
    m = re.fullmatch(r"(\d{4})年?[~-](\d{4})年?", s_core)
    if m:
        y1, y2 = int(m.group(1)), int(m.group(2))
        if 1800 <= y1 <= 2100 and 1800 <= y2 <= 2100:
            return (_fmt(y1, 1, 1), _fmt(y2, 12, 31))

    # 6. Exact single date: YYYY年M月D日 or YYYY-MM-DD or M月D日
    m = re.fullmatch(r"(\d{4})[年\-/.](\d{1,2})[月\-/.](\d{1,2})日?", s_core)
    if m:
        y, mo, d = map(int, m.groups())
        return (_fmt(y, mo, d), _fmt(y, mo, d))

    m = re.fullmatch(r"(\d{1,2})月(\d{1,2})日", s_core)
    if m and doc_year:
        mo, d = map(int, m.groups())
        return (_fmt(doc_year, mo, d), _fmt(doc_year, mo, d))

    # 7. Exact year-month: YYYY年M月 or YYYY-MM or M月
    m = re.fullmatch(r"(\d{4})[年\-/.](\d{1,2})月?", s_core)
    if m:
        y, mo = map(int, m.groups())
        if 1 <= mo <= 12:
            return (_fmt(y, mo, 1), _fmt(y, mo, _last_day(y, mo)))

    m = re.fullmatch(r"(\d{1,2})月", s_core)
    if m and doc_year:
        mo = int(m.group(1))
        if 1 <= mo <= 12:
            return (_fmt(doc_year, mo, 1), _fmt(doc_year, mo, _last_day(doc_year, mo)))

    # 8. "自YYYY年建库以来" / "YYYY年蓄水以来" / "YYYY年以来"
    m = re.search(r"((?:19|20)\d{2})年?(?:建库|蓄水|投运|试验性蓄水)?以来", s)
    if m:
        y1 = int(m.group(1))
        y2 = doc_year or y1
        return (_fmt(y1, 1, 1), _fmt(max(y1, y2), 12, 31))

    # 9. "截至YYYY年底" / "YYYY年底" / "YYYY年末"
    m = re.search(r"(?:(\d{4})年)?(?:年底|年末)", s)
    if m:
        y = int(m.group(1)) if m.group(1) else doc_year
        if y:
            return (_fmt(y, 12, 31), _fmt(y, 12, 31))

    # 10. "年初" / "汛初" / "汛末" / "汛期" / "汛前" / "汛后" / "枯水期" / "消落期" / "蓄水期" / "梅雨期" / "全年" / "今年"
    y_match = re.search(r"((?:19|20)\d{2})年?", s)
    y_ctx = int(y_match.group(1)) if y_match else doc_year

    if y_ctx:
        if "年初" in s or "岁首" in s:
            return (_fmt(y_ctx, 1, 1), _fmt(y_ctx, 1, 1))
        if "汛初" in s:
            return (_fmt(y_ctx, 5, 1), _fmt(y_ctx, 5, 1))
        if "汛末" in s:
            return (_fmt(y_ctx, 9, 30), _fmt(y_ctx, 9, 30))
        if "梅雨" in s:
            return (_fmt(y_ctx, 6, 1), _fmt(y_ctx, 7, 15))
        if "主汛期" in s:
            return (_fmt(y_ctx, 6, 1), _fmt(y_ctx, 8, 31))
        if "汛期" in s or "防汛期" in s:
            return (_fmt(y_ctx, 5, 1), _fmt(y_ctx, 9, 30))
        if "汛前" in s or "消落期" in s:
            return (_fmt(y_ctx, 1, 1), _fmt(y_ctx, 5, 31))
        if "汛后" in s or "蓄水期" in s:
            return (_fmt(y_ctx, 9, 10), _fmt(y_ctx, 11, 30))
        if "秋汛" in s:
            return (_fmt(y_ctx, 8, 20), _fmt(y_ctx, 10, 31))
        if "枯水期" in s:
            return (_fmt(y_ctx, 11, 1), _fmt(y_ctx, 12, 31))
        if "春季" in s:
            return (_fmt(y_ctx, 3, 1), _fmt(y_ctx, 5, 31))
        if "夏季" in s:
            return (_fmt(y_ctx, 6, 1), _fmt(y_ctx, 8, 31))
        if "秋季" in s:
            return (_fmt(y_ctx, 9, 1), _fmt(y_ctx, 11, 30))
        if "冬季" in s:
            return (_fmt(y_ctx, 12, 1), _fmt(y_ctx, 12, 31))

    # 11. Exact year: YYYY年 or YYYY
    m = re.fullmatch(r"(\d{4})年?", s_core)
    if m:
        y = int(m.group(1))
        if 1800 <= y <= 2100:
            return (_fmt(y, 1, 1), _fmt(y, 12, 31))

    # 12. Embedded date/month/year inside descriptive phrase (e.g. "2020年7月2日2号洪水" or "台风影响期间" with doc_year)
    m = re.search(r"((?:19|20)\d{2})[年\-/.](\d{1,2})[月\-/.](\d{1,2})日?", s)
    if m:
        y, mo, d = map(int, m.groups())
        return (_fmt(y, mo, d), _fmt(y, mo, d))

    m = re.search(r"((?:19|20)\d{2})[年\-/.](\d{1,2})月?", s)
    if m:
        y, mo = map(int, m.groups())
        if 1 <= mo <= 12:
            return (_fmt(y, mo, 1), _fmt(y, mo, _last_day(y, mo)))

    m = re.search(r"(\d{1,2})月(\d{1,2})日", s)
    if m and doc_year:
        mo, d = map(int, m.groups())
        return (_fmt(doc_year, mo, d), _fmt(doc_year, mo, d))

    m = re.search(r"(\d{1,2})月", s)
    if m and doc_year:
        mo = int(m.group(1))
        if 1 <= mo <= 12:
            return (_fmt(doc_year, mo, 1), _fmt(doc_year, mo, _last_day(doc_year, mo)))

    if y_ctx and (
        any(k in s for k in ("全年", "本年", "今年", "当期", "报告期", "累计", "截至目前", "影响期间", "调度期间", "试运行", "正常运行", "台风", "洪水"))
        or (allow_doc_year_fallback and y_match)
    ):
        return (_fmt(y_ctx, 1, 1), _fmt(y_ctx, 12, 31))

    # Fallback: if a year was mentioned anywhere in s
    if y_match:
        y = int(y_match.group(1))
        return (_fmt(y, 1, 1), _fmt(y, 12, 31))

    return (None, None)
