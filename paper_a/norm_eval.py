# -*- coding: utf-8 -*-
"""Paper A 评测器与归一化核心（严格对齐 prereg_v0.3 §5, §6, §10）。

包含：
1. 两套严格隔离的归一化函数：norm_evidence / norm_numeric；
2. 单位标准化换算与 Decimal 精度追踪；
3. 容差判定：tol = max(0.005 * abs(gold), 0.5 * 10^(-d))；
4. 6 元组匹配键与一对一贪心匹配（忽略 is_total=true，分离 derived）；
5. 文档内事实汇总 F1（两文档等权）与按文档分层的成对 cluster bootstrap（>=5000 次）。
"""
from __future__ import annotations

import math
import random
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping, Sequence

SEP = "\x01"

# 基准单位换算表（对齐 结构库_v0.2 §2.6 与 prereg_v0.3 §5.2）
# key: 归一化后的单位字符串 -> (基准单位, 倍率 Decimal 字符串)
UNIT_CONVERSION: dict[str, tuple[str, str]] = {
    # 水量/蓄水量 -> 亿m³
    "亿m³": ("亿m³", "1"),
    "亿m3": ("亿m³", "1"),
    "亿立方米": ("亿m³", "1"),
    "万m³": ("亿m³", "0.0001"),
    "万m3": ("亿m³", "0.0001"),
    "万立方米": ("亿m³", "0.0001"),
    "m³": ("亿m³", "0.00000001"),
    "m3": ("亿m³", "0.00000001"),
    "立方米": ("亿m³", "0.00000001"),
    # 流量 -> m³/s
    "m³/s": ("m³/s", "1"),
    "m3/s": ("m³/s", "1"),
    "立方米每秒": ("m³/s", "1"),
    "立方米/秒": ("m³/s", "1"),
    "m³/h": ("m³/s", "0.0002777777777777778"),
    "m3/h": ("m³/s", "0.0002777777777777778"),
    # 水位/长度 -> m（注意降水在指标语义下以 mm 为基准，此处单位字面按结构库 §2.6）
    "m": ("m", "1"),
    "米": ("m", "1"),
    "cm": ("m", "0.01"),
    "厘米": ("m", "0.01"),
    "mm": ("mm", "1"),
    "毫米": ("mm", "1"),
    "km": ("km", "1"),
    "千米": ("km", "1"),
    "公里": ("km", "1"),
    # 电量 -> 亿kW·h
    "亿kw·h": ("亿kW·h", "1"),
    "亿kwh": ("亿kW·h", "1"),
    "亿千瓦时": ("亿kW·h", "1"),
    "万kw·h": ("亿kW·h", "0.0001"),
    "万kwh": ("亿kW·h", "0.0001"),
    "万千瓦时": ("亿kW·h", "0.0001"),
    "kw·h": ("亿kW·h", "0.00000001"),
    "kwh": ("亿kW·h", "0.00000001"),
    "千瓦时": ("亿kW·h", "0.00000001"),
    "mw": ("MW", "1"),
    "万kw": ("MW", "10"),
    # 沙量/重量 -> 亿t
    "亿t": ("亿t", "1"),
    "亿吨": ("亿t", "1"),
    "万t": ("亿t", "0.0001"),
    "万吨": ("亿t", "0.0001"),
    "t": ("亿t", "0.00000001"),
    "吨": ("亿t", "0.00000001"),
    # 占比 -> %
    "%": ("%", "1"),
    "成": ("%", "10"),
    # 温度 -> ℃
    "℃": ("℃", "1"),
    "°c": ("℃", "1"),
    # 时间长度 -> h
    "h": ("h", "1"),
    "小时": ("h", "1"),
    "d": ("h", "24"),
    "天": ("h", "24"),
    # 常见计数单位（不跨量纲换算，精确匹配用）
    "闸次": ("闸次", "1"),
    "艘次": ("艘次", "1"),
    "站次": ("站次", "1"),
    "次": ("次", "1"),
    "个": ("个", "1"),
    "座": ("座", "1"),
    "台": ("台", "1"),
    "期": ("期", "1"),
    "条": ("条", "1"),
    "万条": ("条", "10000"),
    "尾": ("尾", "1"),
    "万尾": ("尾", "10000"),
    "l/min": ("L/min", "1"),
    "m²": ("m²", "1"),
    "m2": ("m²", "1"),
    "平方米": ("m²", "1"),
}

COUNT_UNITS = {"闸次", "艘次", "站次", "次", "个", "座", "台", "期", "条", "尾", "扇次", "台次", "场", "处", "项", "座次"}
NON_QUANT_METRICS = {"台风编号", "编号", "序号"}

# 降水类指标在 cm 与 mm 之间以 mm 为基准（结构库 §2.6：降水基准 mm，1cm = 10mm）
PRECIP_UNIT_CONVERSION: dict[str, tuple[str, str]] = {
    "mm": ("mm", "1"),
    "毫米": ("mm", "1"),
    "cm": ("mm", "10"),
    "厘米": ("mm", "10"),
}


def norm_evidence(s: str) -> str:
    """证据定位用归一化：NFKC + 去除全部空白（含全角空格、换行、制表符）。"""
    s = unicodedata.normalize("NFKC", str(s or ""))
    return re.sub(r"\s+", "", s)


def norm_numeric(s: str) -> str:
    """数值比较用归一化：NFKC + 空白折叠为分隔符 SEP，保留原切分。"""
    s = unicodedata.normalize("NFKC", str(s or ""))
    return re.sub(r"\s+", SEP, s)


def _clean_unit_key(unit: Any) -> str:
    u = norm_evidence(str(unit or "")).lower()
    u = u.replace("·", "·").replace("•", "·").replace("／", "/")
    u = u.replace("m^3", "m³").replace("m^2", "m²")
    return u


def normalize_unit(unit: Any, metric: str = "") -> tuple[str, Decimal]:
    """将单位换算到基准单位并返回 (规范单位, 换算倍率)。"""
    raw = norm_evidence(str(unit or ""))
    if not raw:
        return "", Decimal("1")
    key = _clean_unit_key(raw)
    if metric and any(k in metric for k in ("降水", "雨量", "梅雨", "precipitation")):
        if key in PRECIP_UNIT_CONVERSION:
            canon, mult = PRECIP_UNIT_CONVERSION[key]
            return canon, Decimal(mult)
    if key in UNIT_CONVERSION:
        canon, mult = UNIT_CONVERSION[key]
        return canon, Decimal(mult)
    return raw, Decimal("1")


def parse_decimal_strict(val: Any) -> tuple[Decimal, int] | None:
    """用 norm_numeric 解析单个数值，禁止跨空白拼接（如 '4 54' 返回 None）。"""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, Decimal)):
        d = Decimal(str(val))
        exp = d.as_tuple().exponent
        dec_places = max(0, -exp) if isinstance(exp, int) else 0
        return d, dec_places
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return None
        d = Decimal(str(val))
        exp = d.as_tuple().exponent
        dec_places = max(0, -exp) if isinstance(exp, int) else 0
        return d, dec_places

    s = norm_numeric(str(val)).strip(SEP)
    if not s or SEP in s:
        # 含空白分隔符的多段数字（如 "4 54"）绝不合并成一个数
        return None
    s = s.replace(",", "")
    if s.endswith("%"):
        s = s[:-1]
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", s):
        return None
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None
    exp = d.as_tuple().exponent
    dec_places = max(0, -exp) if isinstance(exp, int) else 0
    return d, dec_places


def convert_numeric(val: Any, unit: Any, metric: str = "") -> tuple[Decimal, int, str] | None:
    """解析数值并换算到基准单位，返回 (Decimal值, 小数位数d, 基准单位)。"""
    parsed = parse_decimal_strict(val)
    if parsed is None:
        return None
    num, dec_places = parsed
    canon_unit, mult = normalize_unit(unit, metric=metric)
    if mult == Decimal("1"):
        return num, dec_places, canon_unit
    scaled = num * mult
    # 计算换算后精度小数位数
    if mult == Decimal("0.0001"):
        scaled_d = dec_places + 4
    elif mult == Decimal("0.00000001"):
        scaled_d = dec_places + 8
    elif mult == Decimal("0.01"):
        scaled_d = dec_places + 2
    elif mult == Decimal("10"):
        scaled_d = max(0, dec_places - 1)
    elif mult == Decimal("10000"):
        scaled_d = max(0, dec_places - 4)
    else:
        exp = scaled.normalize().as_tuple().exponent
        scaled_d = max(0, -exp) if isinstance(exp, int) else dec_places
    return scaled, scaled_d, canon_unit


def compute_tolerance(gold_dec: Decimal, gold_d: int, pred_d: int, is_count: bool = False) -> Decimal:
    """计算容差：max(0.005 * abs(gold), 0.5 * 10^(-d))，d 取较粗一方（min(gold_d, pred_d)）。"""
    if is_count:
        return Decimal("0")
    d = min(gold_d, pred_d)
    rel_tol = Decimal("0.005") * abs(gold_dec)
    half_ulp = Decimal("0.5") * (Decimal("10") ** (-d))
    return max(rel_tol, half_ulp)


def parse_range_strict(val: Any) -> tuple[Decimal, int, Decimal, int] | None:
    """解析区间值（如 '7%～69%'、'7~69'、'-0.79～1.14'），返回 (lo, lo_d, hi, hi_d)。"""
    s = norm_evidence(str(val or ""))
    if not s:
        return None
    s = s.replace("—", "~").replace("–", "~").replace("－", "~").replace("至", "~").replace("～", "~")
    if "~" not in s:
        return None
    parts = [p.strip().rstrip("%") for p in s.split("~")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    p1 = parse_decimal_strict(parts[0])
    p2 = parse_decimal_strict(parts[1])
    if p1 is None or p2 is None:
        return None
    return (p1[0], p1[1], p2[0], p2[1])


def values_match(
    gold_val: Any,
    gold_unit: Any,
    pred_val: Any,
    pred_unit: Any,
    metric: str = "",
    mode: str = "loose",
) -> tuple[bool, float]:
    """判断两数值+单位是否匹配（支持单值与区间值）；返回 (是否匹配, 归一化绝对差用于平局排序)。"""
    g_unit, g_mult = normalize_unit(gold_unit, metric=metric)
    p_unit, p_mult = normalize_unit(pred_unit, metric=metric)
    # 兼容值里自带 % 而 unit 为空或 % 的情况
    if not g_unit and "%" in str(gold_val or ""):
        g_unit, g_mult = "%", Decimal("1")
    if not p_unit and "%" in str(pred_val or ""):
        p_unit, p_mult = "%", Decimal("1")
    if g_unit != p_unit:
        return False, float("inf")

    g_rng = parse_range_strict(gold_val)
    p_rng = parse_range_strict(pred_val)
    if g_rng is not None and p_rng is not None:
        g_lo, g_lo_d, g_hi, g_hi_d = g_rng[0] * g_mult, g_rng[1], g_rng[2] * g_mult, g_rng[3]
        p_lo, p_lo_d, p_hi, p_hi_d = p_rng[0] * p_mult, p_rng[1], p_rng[2] * p_mult, p_rng[3]
        d_lo = abs(g_lo - p_lo)
        d_hi = abs(g_hi - p_hi)
        if mode == "strict":
            return (d_lo == 0 and d_hi == 0), float(d_lo + d_hi)
        tol_lo = compute_tolerance(g_lo, g_lo_d, p_lo_d, is_count=False)
        tol_hi = compute_tolerance(g_hi, g_hi_d, p_hi_d, is_count=False)
        return (d_lo <= tol_lo and d_hi <= tol_hi), float(d_lo + d_hi)

    g_conv = convert_numeric(gold_val, gold_unit, metric=metric)
    p_conv = convert_numeric(pred_val, pred_unit, metric=metric)
    if g_conv is None or p_conv is None:
        return False, float("inf")

    g_dec, g_d, g_u = g_conv
    p_dec, p_d, p_u = p_conv
    if g_u != p_u:
        return False, float("inf")

    diff = abs(g_dec - p_dec)
    if mode == "strict":
        return diff == Decimal("0"), float(diff)

    is_count = g_u in COUNT_UNITS and g_mult == Decimal("1") and p_mult == Decimal("1") and g_d == 0 and p_d == 0
    tol = compute_tolerance(g_dec, g_d, p_d, is_count=is_count)
    return diff <= tol, float(diff)


def _normalize_single_time(s: str, ctx_ym: tuple[str, str] | None = None) -> str:
    if re.fullmatch(r"月份=(\d{1,2})", s):
        s = re.sub(r"^月份=(\d{1,2})$", r"\1月", s)
    else:
        s = re.sub(r"^(?:月份|时间|年份|时段)=", "", s)
    m = re.fullmatch(r"(\d{4})年(\d{1,2})月(\d{1,2})日", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.fullmatch(r"(\d{4})年(\d{1,2})月", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"
    m = re.fullmatch(r"(\d{4})年", s)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.fullmatch(r"(\d{4})-(\d{1,2})", s)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}"
    if ctx_ym:
        y, mo = ctx_ym
        m = re.fullmatch(r"(\d{1,2})月(\d{1,2})日", s)
        if m and y:
            return f"{y}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
        m = re.fullmatch(r"(\d{1,2})月", s)
        if m and y:
            return f"{y}-{int(m.group(1)):02d}"
        m = re.fullmatch(r"(\d{1,2})日", s)
        if m and y and mo:
            return f"{y}-{mo}-{int(m.group(1)):02d}"
    return s


def normalize_time(t: Any) -> str:
    """时间规范化（评测器专用，模型侧保持原文）：YYYY / YYYY-MM / YYYY-MM-DD / start~end。"""
    s = norm_evidence(str(t or ""))
    if not s or s.lower() in {"null", "none", "unknown", "未知", "无"}:
        return ""
    s = s.replace("—", "~").replace("–", "~").replace("－", "~").replace("至", "~").replace("～", "~")
    if "~" in s:
        parts = [p for p in s.split("~") if p]
        if len(parts) == 2:
            left = _normalize_single_time(parts[0])
            m_ym = re.match(r"^(\d{4})(?:-(\d{2}))?", left)
            ctx = (m_ym.group(1), m_ym.group(2) or "") if m_ym else None
            right = _normalize_single_time(parts[1], ctx_ym=ctx)
            return f"{left}~{right}"
    return _normalize_single_time(s)


def normalize_field(val: Any, syn_map: Mapping[str, str] | None = None) -> str:
    s = norm_evidence(str(val or ""))
    if s.lower() in {"null", "none", "unknown"}:
        s = ""
    if syn_map and s in syn_map:
        s = norm_evidence(syn_map[s])
    return s


def fact_match_key(
    fact: Mapping[str, Any],
    synonym_tables: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[str, str, str, str, str]:
    """prereg_v0.3 §6.2 匹配键的字符部分：(subject, metric, qualifier, time, canonical_unit)。"""
    syn = synonym_tables or {}
    sub = normalize_field(fact.get("subject"), syn.get("subject"))
    met = normalize_field(fact.get("metric"), syn.get("metric"))
    qual = normalize_field(fact.get("qualifier"), syn.get("qualifier"))
    t = normalize_time(fact.get("time"))
    unit_canon, _ = normalize_unit(fact.get("unit"), metric=met)
    return (sub, met, qual, t, unit_canon)


def filter_quantitative_facts(facts: Sequence[Mapping[str, Any]], include_derived: bool = True) -> list[dict[str, Any]]:
    """过滤：双边忽略 is_total=true；只保留带可解析数值的定量事实（排除 qualitative）。"""
    out: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for f in facts:
        if bool(f.get("is_total", False)):
            continue
        if not include_derived and bool(f.get("derived", False)):
            continue
        if str(f.get("unit") or "").lower() == "qualitative":
            continue
        if norm_evidence(str(f.get("metric") or "")) in NON_QUANT_METRICS:
            continue
        if parse_decimal_strict(f.get("value")) is None and parse_range_strict(f.get("value")) is None:
            continue
        # 同一单元内正文与表格重复事实合并（prereg §2.1 #5）
        dedup_k = (
            fact_match_key(f),
            str(convert_numeric(f.get("value"), f.get("unit"), str(f.get("metric") or ""))),
        )
        if dedup_k in seen_keys:
            continue
        seen_keys.add(dedup_k)
        out.append(dict(f))
    return out


def match_facts_one_to_one(
    gold_facts: Sequence[Mapping[str, Any]],
    pred_facts: Sequence[Mapping[str, Any]],
    synonym_tables: Mapping[str, Mapping[str, str]] | None = None,
    mode: str = "loose",
    include_derived: bool = True,
) -> dict[str, Any]:
    """prereg_v0.3 §6.2 一对一贪心匹配（先键后值，防止一条预测吃掉多条金标）。"""
    g_list = filter_quantitative_facts(gold_facts, include_derived=include_derived)
    p_list = filter_quantitative_facts(pred_facts, include_derived=include_derived)

    candidates: list[tuple[float, int, int]] = []
    for pi, pred in enumerate(p_list):
        pk = fact_match_key(pred, synonym_tables)
        for gi, gold in enumerate(g_list):
            gk = fact_match_key(gold, synonym_tables)
            if pk != gk:
                continue
            ok, diff = values_match(
                gold.get("value"),
                gold.get("unit"),
                pred.get("value"),
                pred.get("unit"),
                metric=gk[1],
                mode=mode,
            )
            if ok:
                candidates.append((diff, pi, gi))

    # 优先匹配数值差最小的一对
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    matched_p: set[int] = set()
    matched_g: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for diff, pi, gi in candidates:
        if pi in matched_p or gi in matched_g:
            continue
        matched_p.add(pi)
        matched_g.add(gi)
        matches.append((pi, gi, diff))

    tp = len(matches)
    fp = len(p_list) - tp
    fn = len(g_list) - tp
    p = tp / len(p_list) if p_list else 0.0
    r = tp / len(g_list) if g_list else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gold_n": len(g_list),
        "pred_n": len(p_list),
        "precision": p,
        "recall": r,
        "f1": f1,
        "matches": matches,
        "fp_indices": [i for i in range(len(p_list)) if i not in matched_p],
        "fn_indices": [i for i in range(len(g_list)) if i not in matched_g],
    }


def evaluate_document_pooled(
    gold_by_unit: Mapping[str, Sequence[Mapping[str, Any]]],
    pred_by_unit: Mapping[str, Sequence[Mapping[str, Any]]],
    unit_ids: Sequence[str],
    synonym_tables: Mapping[str, Mapping[str, str]] | None = None,
    mode: str = "loose",
    include_derived: bool = True,
) -> dict[str, Any]:
    """prereg_v0.3 §10.1：按单元汇总事实，再按文档计算 pooled TP/FP/FN 与 F1。"""
    tp_sum = fp_sum = fn_sum = 0
    for uid in unit_ids:
        res = match_facts_one_to_one(
            gold_by_unit.get(uid, ()),
            pred_by_unit.get(uid, ()),
            synonym_tables=synonym_tables,
            mode=mode,
            include_derived=include_derived,
        )
        tp_sum += res["tp"]
        fp_sum += res["fp"]
        fn_sum += res["fn"]
    p = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    r = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    f1 = (2 * tp_sum) / (2 * tp_sum + fp_sum + fn_sum) if (2 * tp_sum + fp_sum + fn_sum) > 0 else 0.0
    return {"tp": tp_sum, "fp": fp_sum, "fn": fn_sum, "precision": p, "recall": r, "f1": f1}


def paired_stratified_cluster_bootstrap(
    unit_ids_by_doc: Mapping[str, Sequence[str]],
    gold_by_unit: Mapping[str, Sequence[Mapping[str, Any]]],
    pred_a_by_unit: Mapping[str, Sequence[Mapping[str, Any]]],
    pred_b_by_unit: Mapping[str, Sequence[Mapping[str, Any]]],
    synonym_tables: Mapping[str, Mapping[str, str]] | None = None,
    mode: str = "loose",
    n_boot: int = 5000,
    seed: int = 20261118,
) -> dict[str, Any]:
    """按文档分层、以单元为抽样单位的成对 cluster bootstrap（>=5000 次）。

    计算 B - A（例如 S3 - S2）两文档等权 F1 差值的点估计与 95% CI。
    """
    docs = sorted(unit_ids_by_doc.keys())
    if not docs:
        raise ValueError("unit_ids_by_doc cannot be empty")

    # 预计算每单元的 (tp, fp, fn)，使 5000 次 bootstrap 毫秒级完成
    counts_a: dict[str, tuple[int, int, int]] = {}
    counts_b: dict[str, tuple[int, int, int]] = {}
    for d in docs:
        for uid in unit_ids_by_doc[d]:
            ra = match_facts_one_to_one(gold_by_unit.get(uid, ()), pred_a_by_unit.get(uid, ()), synonym_tables, mode)
            rb = match_facts_one_to_one(gold_by_unit.get(uid, ()), pred_b_by_unit.get(uid, ()), synonym_tables, mode)
            counts_a[uid] = (ra["tp"], ra["fp"], ra["fn"])
            counts_b[uid] = (rb["tp"], rb["fp"], rb["fn"])

    def doc_f1(counts: Mapping[str, tuple[int, int, int]], sampled_uids: Sequence[str]) -> float:
        tp = sum(counts[u][0] for u in sampled_uids)
        fp = sum(counts[u][1] for u in sampled_uids)
        fn = sum(counts[u][2] for u in sampled_uids)
        denom = 2 * tp + fp + fn
        return (2 * tp / denom) if denom > 0 else 0.0

    per_doc_point: dict[str, dict[str, float]] = {}
    for d in docs:
        uids = unit_ids_by_doc[d]
        f1a = doc_f1(counts_a, uids)
        f1b = doc_f1(counts_b, uids)
        per_doc_point[d] = {"f1_a": f1a, "f1_b": f1b, "diff": f1b - f1a}

    point_diff = sum(v["diff"] for v in per_doc_point.values()) / len(docs)

    rng = random.Random(seed)
    boot_diffs: list[float] = []
    per_doc_boot: dict[str, list[float]] = {d: [] for d in docs}
    for _ in range(n_boot):
        doc_diffs = []
        for d in docs:
            uids = unit_ids_by_doc[d]
            k = len(uids)
            sample = [uids[rng.randrange(k)] for _ in range(k)]
            df = doc_f1(counts_b, sample) - doc_f1(counts_a, sample)
            per_doc_boot[d].append(df)
            doc_diffs.append(df)
        boot_diffs.append(sum(doc_diffs) / len(docs))

    boot_diffs.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))

    per_doc_ci = {}
    for d in docs:
        arr = sorted(per_doc_boot[d])
        per_doc_ci[d] = {
            **per_doc_point[d],
            "ci_low": arr[lo_idx],
            "ci_high": arr[hi_idx],
        }

    return {
        "n_boot": n_boot,
        "point_f1_a": sum(v["f1_a"] for v in per_doc_point.values()) / len(docs),
        "point_f1_b": sum(v["f1_b"] for v in per_doc_point.values()) / len(docs),
        "point_diff": point_diff,
        "ci_low": boot_diffs[lo_idx],
        "ci_high": boot_diffs[hi_idx],
        "per_doc": per_doc_ci,
    }


def evidence_spans_in_unit(quote: str, unit_text: str) -> list[tuple[int, int]]:
    """在 norm_evidence 空间定位 evidence_quote 的全部出现区间 [start, end)。"""
    nq = norm_evidence(quote)
    nu = norm_evidence(unit_text)
    if not nq or not nu:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = nu.find(nq, start)
        if idx < 0:
            break
        spans.append((idx, idx + len(nq)))
        start = idx + 1
    return spans


def evidence_overlap_coeff(quote_a: str, quote_b: str, unit_text: str) -> float:
    """计算两条 evidence_quote 在同一单元 norm_evidence 空间的包含重叠率（Overlap Coefficient）：
    |A ∩ B| / min(|A|, |B|)。支持“长句包短句”（如 80 字包含 28 字核心分句时重叠率为 1.0）。
    """
    spans_a = evidence_spans_in_unit(quote_a, unit_text)
    spans_b = evidence_spans_in_unit(quote_b, unit_text)
    if not spans_a or not spans_b:
        return 0.0
    best = 0.0
    for sa in spans_a:
        len_a = sa[1] - sa[0]
        for sb in spans_b:
            len_b = sb[1] - sb[0]
            inter = max(0, min(sa[1], sb[1]) - max(sa[0], sb[0]))
            denom = min(len_a, len_b)
            if denom > 0:
                best = max(best, inter / denom)
    return best


def aggregate_candidate_facts(
    model_outputs: Mapping[str, Sequence[Mapping[str, Any]]],
    unit_text: str,
    synonym_tables: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """B4 参考标注候选聚合：norm_evidence 逐字命中过滤 -> 包含重叠率 |A∩B|/min(|A|,|B|) >= 0.50 + 数值/单位一致聚类。

    返回 accepted (>=2 支持)、needs_adjudication (==1 支持)、conflicts (同键数值冲突)、drop_rate。
    """
    total_raw = 0
    dropped = 0
    dropped_non_numeric = 0
    valid_items: list[dict[str, Any]] = []

    for model_alias, facts in model_outputs.items():
        for f in facts:
            if not isinstance(f, Mapping):
                continue
            total_raw += 1
            if norm_evidence(str(f.get("metric") or "")) in NON_QUANT_METRICS:
                dropped_non_numeric += 1
                continue
            val = f.get("value")
            if parse_decimal_strict(val) is None and parse_range_strict(val) is None:
                dropped_non_numeric += 1
                continue
            ev = str(f.get("evidence_quote") or "")
            spans = evidence_spans_in_unit(ev, unit_text)
            if not spans:
                dropped += 1
                continue
            item = dict(f)
            item["_annotator"] = model_alias
            item["_span"] = spans[0]
            item["_key"] = fact_match_key(item, synonym_tables)
            valid_items.append(item)

    clusters: list[dict[str, Any]] = []
    for item in valid_items:
        placed = False
        for cl in clusters:
            rep = cl["rep"]
            ov = evidence_overlap_coeff(str(item.get("evidence_quote") or ""), str(rep.get("evidence_quote") or ""), unit_text)
            if ov < 0.50:
                continue
            # B4：证据包含重叠 >= 50% 且归一化数值与单位一致即聚为一类（不提前强求未同义词化的 subject/metric 字符相等）
            rk = rep["_key"]
            ok, _ = values_match(rep.get("value"), rep.get("unit"), item.get("value"), item.get("unit"), metric=rk[1], mode="loose")
            if ok:
                cl["supporters"].add(item["_annotator"])
                cl["items"].append(item)
                placed = True
                break
            # 若同一小句内完整键 (subject, metric, qualifier, time, unit) 一致但数值冲突，标记为 conflict
            ik = item["_key"]
            if ik == rk:
                cl["conflict"] = True
                cl["supporters"].add(item["_annotator"])
                cl["items"].append(item)
                placed = True
                break
        if not placed:
            clusters.append({"rep": item, "supporters": {item["_annotator"]}, "items": [item], "conflict": False})

    accepted, needs_adj, conflicts = [], [], []
    for cl in clusters:
        rec = {k: v for k, v in cl["rep"].items() if not k.startswith("_")}
        rec["support_count"] = len(cl["supporters"])
        if cl["conflict"]:
            rec["silver_status"] = "conflict"
            rec["variants"] = [{k: v for k, v in x.items() if not k.startswith("_")} for x in cl["items"]]
            conflicts.append(rec)
        elif len(cl["supporters"]) >= 2:
            rec["silver_status"] = "accepted"
            accepted.append(rec)
        else:
            rec["silver_status"] = "needs_adjudication"
            needs_adj.append(rec)

    return {
        "total_raw": total_raw,
        "dropped_no_evidence": dropped,
        "dropped_non_numeric": dropped_non_numeric,
        "drop_rate": (dropped / total_raw) if total_raw else 0.0,
        "accepted": accepted,
        "needs_adjudication": needs_adj,
        "conflicts": conflicts,
    }

