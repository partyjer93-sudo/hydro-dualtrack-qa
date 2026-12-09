# -*- coding: utf-8 -*-
"""Query analyzer: deterministic extraction of target time intervals, phase tags, and aggregation/abstention intents."""
from __future__ import annotations

import calendar
import re
import unicodedata
from typing import Any

PHASE_KEYWORDS: tuple[str, ...] = (
    "1号洪水", "2号洪水", "3号洪水", "4号洪水", "5号洪水",
    "第1场洪水", "第2场洪水", "第3场洪水", "第4场洪水", "第5场洪水",
    "编号洪水", "汛期", "主汛期", "秋汛", "梅雨", "枯水期", "消落期", "蓄水期",
    "汛前", "汛后", "汛初", "汛末", "年初", "年末",
    "引江济太", "生态调度", "沙峰调度", "补水调度", "岁修",
)

AGG_EXTREME_KWS: tuple[str, ...] = (
    "最高", "最低", "最大", "最小", "最多", "最少", "峰值", "极值", "之最", "哪一年最", "哪个月最", "排第几",
)
AGG_COMPARE_KWS: tuple[str, ...] = (
    "相差", "差值", "变化", "增加", "减少", "增减", "对比", "比较", "相比", "增幅", "降幅", "偏多", "偏少", "高于", "低于", "趋势", "逐年", "历年",
)
AGG_SUM_MEAN_KWS: tuple[str, ...] = (
    "累计", "总计", "合计", "总共", "之和", "总和", "平均", "均值", "年均", "共计",
)


def _fmt(y: int, m: int, d: int) -> str:
    m = max(1, min(12, m))
    last = calendar.monthrange(y, m)[1]
    d = max(1, min(last, d))
    return f"{y:04d}-{m:02d}-{d:02d}"


def extract_query_time_intervals(query: str) -> list[tuple[str, str]]:
    """Extract one or more closed intervals [YYYY-MM-DD, YYYY-MM-DD] mentioned in a query."""
    s = unicodedata.normalize("NFKC", query or "")
    s_clean = s.replace("—", "-").replace("–", "-").replace("－", "-").replace("～", "~").replace("至", "~").replace("到", "~")

    intervals: list[tuple[str, str]] = []
    used_spans: list[tuple[int, int]] = []

    def _overlaps(a: int, b: int) -> bool:
        return any(not (b <= u0 or a >= u1) for u0, u1 in used_spans)

    # 1. Year range like 2019~2021年 or 2019-2021年
    for m in re.finditer(r"((?:19|20)\d{2})\s*年?\s*[~-]\s*((?:19|20)\d{2})\s*年", s_clean):
        y1, y2 = int(m.group(1)), int(m.group(2))
        if y1 <= y2 and (y2 - y1) <= 30:
            intervals.append((_fmt(y1, 1, 1), _fmt(y2, 12, 31)))
            used_spans.append(m.span())

    # 2. Specific YYYY年M月D日
    for m in re.finditer(r"((?:19|20)\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", s_clean):
        if _overlaps(*m.span()):
            continue
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        intervals.append((_fmt(y, mo, d), _fmt(y, mo, d)))
        used_spans.append(m.span())

    # 3. Specific YYYY年M~M月 or YYYY年M月
    for m in re.finditer(r"((?:19|20)\d{2})\s*年\s*(\d{1,2})\s*[~-]\s*(\d{1,2})\s*月", s_clean):
        if _overlaps(*m.span()):
            continue
        y, m1, m2 = int(m.group(1)), int(m.group(2)), int(m.group(3))
        intervals.append((_fmt(y, m1, 1), _fmt(y, m2, calendar.monthrange(y, max(1, min(12, m2)))[1])))
        used_spans.append(m.span())

    for m in re.finditer(r"((?:19|20)\d{2})\s*年\s*(\d{1,2})\s*月", s_clean):
        if _overlaps(*m.span()):
            continue
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            intervals.append((_fmt(y, mo, 1), _fmt(y, mo, calendar.monthrange(y, mo)[1])))
            used_spans.append(m.span())

    # 4. Conjoined years like "2019、2020年" or "2023和2024年" or standalone "2020年"
    for m in re.finditer(r"((?:19|20)\d{2})(?:\s*[、和与及/]\s*((?:19|20)\d{2}))+\s*年?", s_clean):
        if _overlaps(*m.span()):
            continue
        yrs = [int(y) for y in re.findall(r"(?:19|20)\d{2}", m.group(0))]
        for y in yrs:
            intervals.append((_fmt(y, 1, 1), _fmt(y, 12, 31)))
        used_spans.append(m.span())

    for m in re.finditer(r"((?:19|20)\d{2})\s*年", s_clean):
        if _overlaps(*m.span()):
            continue
        y = int(m.group(1))
        # Refine if season keyword immediately follows that year
        tail = s_clean[m.end() : m.end() + 6]
        if tail.startswith("年初"):
            intervals.append((_fmt(y, 1, 1), _fmt(y, 1, 31)))
        elif tail.startswith(("年末", "年底")):
            intervals.append((_fmt(y, 12, 1), _fmt(y, 12, 31)))
        elif tail.startswith("汛初"):
            intervals.append((_fmt(y, 4, 15), _fmt(y, 6, 15)))
        elif tail.startswith("汛末"):
            intervals.append((_fmt(y, 9, 15), _fmt(y, 10, 31)))
        elif tail.startswith("汛期"):
            intervals.append((_fmt(y, 5, 1), _fmt(y, 10, 15)))
        else:
            intervals.append((_fmt(y, 1, 1), _fmt(y, 12, 31)))
        used_spans.append(m.span())

    # Deduplicate preserving order
    dedup: list[tuple[str, str]] = []
    for iv in intervals:
        if iv not in dedup:
            dedup.append(iv)
    return dedup


def date_str_to_year_float(d_str: str) -> float:
    """Convert YYYY-MM-DD into fractional year for smooth continuous temporal distance."""
    parts = d_str.split("-")
    y = int(parts[0])
    m = int(parts[1]) if len(parts) > 1 else 1
    d = int(parts[2]) if len(parts) > 2 else 1
    return y + (m - 1) / 12.0 + (d - 1) / 365.25


def analyze_query(query: str) -> dict[str, Any]:
    q_norm = unicodedata.normalize("NFKC", query or "").strip()
    intervals = extract_query_time_intervals(q_norm)
    explicit_years = sorted({int(y) for y in re.findall(r"(?:19|20)\d{2}", q_norm)})
    phase_tags = [kw for kw in PHASE_KEYWORDS if kw in q_norm]
    numbered_floods = re.findall(r"(?:(\d{4})年)?(?:长江)?([1-9]\d*号洪水|第[1-9]\d*场洪水)", q_norm)

    has_extreme = any(k in q_norm for k in AGG_EXTREME_KWS)
    has_compare = any(k in q_norm for k in AGG_COMPARE_KWS) or len(explicit_years) >= 2
    has_sum_mean = any(k in q_norm for k in AGG_SUM_MEAN_KWS)

    return {
        "query": q_norm,
        "time_intervals": intervals,
        "time_intervals_float": [(date_str_to_year_float(a), date_str_to_year_float(b)) for a, b in intervals],
        "explicit_years": explicit_years,
        "phase_tags": phase_tags,
        "numbered_floods": numbered_floods,
        "is_aggregation_or_compare": bool(has_extreme or has_compare or has_sum_mean),
        "intent_flags": {
            "extreme": has_extreme,
            "compare": has_compare,
            "sum_or_mean": has_sum_mean,
        },
    }

