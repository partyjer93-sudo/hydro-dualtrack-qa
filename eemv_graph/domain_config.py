# -*- coding: utf-8 -*-
"""Domain configuration: entity pool, aliases, qualifier normalization, and synonym exclusion rules."""
from __future__ import annotations

import re
import unicodedata

# Unified entity aliases covering Three Gorges + Taihu Basin & Southeast Rivers
ENTITY_ALIASES: dict[str, str] = {
    "三峡枢纽": "三峡工程",
    "三峡水利枢纽": "三峡工程",
    "三峡水利枢纽工程": "三峡工程",
    "三峡": "三峡水库",
    "库区": "三峡库区",
    "三峡坝区": "三峡大坝",
    "大坝": "三峡大坝",
    "电站": "三峡电站",
    "三峡水电站": "三峡电站",
    "船闸": "三峡船闸",
    "升船机": "三峡升船机",
    "垂直升船机": "三峡升船机",
    "三峡集团": "中国长江三峡集团有限公司",
    "中国三峡集团": "中国长江三峡集团有限公司",
    "长江委": "长江水利委员会",
    "溪洛渡": "溪洛渡水库",
    "向家坝": "向家坝水库",
    "太湖片": "太湖流域片",
    "东南诸河区": "东南诸河",
    "太湖局": "太湖流域管理局",
    "引江济太": "引江济太调水",
}

CORE_ENTITIES: list[str] = [
    # Three Gorges & Yangtze
    "三峡工程", "三峡水库", "三峡电站", "三峡大坝", "三峡船闸", "三峡升船机",
    "茅坪溪防护坝", "三峡库区", "长江", "长江上游流域", "长江流域",
    "溪洛渡水库", "向家坝水库", "金沙江", "岷沱江", "嘉陵江", "乌江", "雅砻江",
    "黄陵庙站", "宜都江段", "沙市江段", "江津江段", "城陵矶", "寸滩", "清溪场", "万县",
    "中国长江三峡集团有限公司", "长江水利委员会",
    # Taihu Basin & Southeast Rivers
    "太湖流域", "太湖", "太湖流域片", "东南诸河", "太湖流域管理局",
    "望虞河", "太浦河", "黄浦江", "钱塘江", "闽江", "晋江", "九龙江", "瓯江",
    "椒江", "甬江", "飞云江", "鳌江", "交溪", "木兰溪",
    "望亭水利枢纽", "常熟水利枢纽", "太浦闸",
    "富春江水库", "新安江水库", "湖南镇水库", "紧水滩水库", "水口水库", "棉花滩水库", "珊溪水库",
    "浙江省", "江苏省", "安徽省", "福建省", "上海市", "黄山市",
]

# Antonym / caliber-incompatible pairs that MUST NEVER be linked by SYNONYM_OF
ANTONYM_PAIRS: list[tuple[str, str]] = [
    ("入库", "出库"),
    ("入库", "下泄"),
    ("进水", "下泄"),
    ("进水", "出水"),
    ("引水", "排水"),
    ("入湖", "出湖"),
    ("最高", "最低"),
    ("最大", "最小"),
    ("上游", "下游"),
    ("坝上", "坝下"),
    ("坝前", "坝下"),
    ("年初", "年末"),
    ("汛初", "汛末"),
    ("汛前", "汛后"),
    ("偏多", "偏少"),
    ("偏高", "偏低"),
    ("增加", "减少"),
    ("上升", "下降"),
    ("冲刷", "淤积"),
    ("常年", "建库以来"),
    ("初步设计", "建库以来"),
    ("累计", "年"),
    ("洪峰", "平均"),
    ("水量", "水位"),
    ("流量", "水位"),
    ("流量", "水量"),
    ("沙量", "含沙量"),
    ("水位", "潮位"),
    ("降水量", "蒸发量"),
    ("发电量", "装机容量"),
    ("日均", "年均"),
    ("月", "年"),
    ("排沙孔", "排漂孔"),
    ("排沙孔", "深孔"),
    ("排漂孔", "深孔"),
    ("表孔", "深孔"),
    ("表孔", "排沙孔"),
    ("砾卵石", "沙质"),
    ("科数", "株数"),
    ("科数", "种数"),
    ("种数", "株数"),
    ("站数", "站次"),
    ("干流", "支流"),
    ("变动回水区", "常年回水区"),
    ("北线", "南线"),
    ("左岸", "右岸"),
    ("汛期", "非汛期"),
    ("汛期", "全年"),
    ("接收", "发送"),
    ("水平", "垂直"),
    ("开工", "工期"),
    ("开闸", "关闸"),
    ("引江", "排江"),
]

# Qualifiers that represent distinct calibers and should be preserved on Event.qualifier
CALIBER_KEYWORDS: tuple[str, ...] = (
    "入库", "出库", "下泄", "泄洪", "坝前", "坝下", "坝顶", "坝基",
    "最高", "最低", "最大", "最小", "平均", "年均", "日均", "累计", "总",
    "较常年", "较历年", "较初步设计", "较建库以来", "同比", "距平",
    "年初", "年末", "汛初", "汛末", "汛期", "汛前", "汛后",
    "超警", "超保", "警戒", "保证", "设计", "批复",
)

BAD_ENTITY_SUBSTRINGS: tuple[str, ...] = (
    "显著提升", "进一步提高", "大幅减少", "未发生", "正常", "较好", "良好",
    "优美", "和谐稳定", "第1章", "第2章", "第3章", "第4章", "第5章", "第6章",
    "水库调度", "枢纽建筑物", "电站运行", "生态与环境",
)


def canonicalize_entity(name: str, doc_id: str = "") -> str:
    s = unicodedata.normalize("NFKC", str(name or "")).strip()
    s = re.sub(r"\s+", "", s)
    if not s:
        return ""
    if s in ENTITY_ALIASES:
        # Avoid mapping generic "大坝"/"水库" to Three Gorges if doc is Taihu
        if doc_id.startswith("WH-TH") and s in {"大坝", "电站", "船闸", "库区"}:
            return s
        return ENTITY_ALIASES[s]
    return s


def is_dirty_entity(name: str) -> bool:
    s = str(name or "").strip()
    if not s or len(s) < 2 or len(s) > 40:
        return True
    if s.lower() in {"null", "none", "unknown", "未知", "无", "其他"}:
        return True
    if any(b in s for b in BAD_ENTITY_SUBSTRINGS):
        return True
    if re.fullmatch(r"[\d.\-+~%]+", s):
        return True
    if "的" in s and len(s) > 12:
        return True
    return False


def has_antonym_conflict(text_a: str, text_b: str) -> bool:
    a = unicodedata.normalize("NFKC", text_a or "")
    b = unicodedata.normalize("NFKC", text_b or "")
    for w1, w2 in ANTONYM_PAIRS:
        if (w1 in a and w2 in b and w2 not in a and w1 not in b) or (
            w2 in a and w1 in b and w1 not in a and w2 not in b
        ):
            return True

    # Forbid linking absolute metrics with delta/comparison/anomaly metrics
    delta_cues = ("较", "同比", "环比", "距平", "增加", "减少", "增减", "变化", "变幅", "偏多", "偏少", "增幅", "降幅", "超出", "超警幅度", "超保幅度")
    da = any(k in a for k in delta_cues)
    db = any(k in b for k in delta_cues)
    if da != db:
        return True

    # Forbid linking absolute quantities with ratios/percentages/rates
    ratio_cues = ("比例", "占比", "百分比", "百分率", "水率", "排沙比", "削峰率", "合格率", "完好率", "通航率", "故障率", "保证率", "准确率", "成功率")
    ra = any(k in a for k in ratio_cues) or a.endswith("率")
    rb = any(k in b for k in ratio_cues) or b.endswith("率")
    if ra != rb:
        return True

    # Forbid linking different comparison baselines
    baselines = ("较年初", "较常年", "较历年", "较汛初", "较上年", "较20", "较初步设计", "较建库以来", "较多年", "较试验性")
    ba = {k for k in baselines if k in a}
    bb = {k for k in baselines if k in b}
    if ba != bb:
        return True

    # Forbid linking distinct physical dimensions / counting units / planned vs actual
    dim_groups = [
        ("淤厚", "厚度"),
        ("淤积量", "淤积泥沙", "蓄水量", "径流量", "沙量"),
        ("孔数", "台数", "站数", "座数", "人数", "艘数", "棵数", "尾数"),
        ("孔次", "台次", "站次", "座次", "人次", "艘次", "闸次", "厢次", "次数"),
        ("天数", "时长", "时间", "历时"),
    ]
    ga = {i for i, grp in enumerate(dim_groups) if any(k in a for k in grp)}
    gb = {i for i, grp in enumerate(dim_groups) if any(k in b for k in grp)}
    if ga != gb and (ga and gb):
        return True

    # Forbid linking extreme/mean/planned qualifiers when asymmetric
    for q in ("最低", "最小", "最高", "最大", "平均", "日均", "年均", "计划", "累计", "汛期", "汛前", "汛后", "消落期", "蓄水期", "枯水期", "年初", "年末", "汛初", "汛末"):
        if (q in a) != (q in b):
            return True

    # Forbid linking metrics with distinct explicit numbers or grades (e.g. 175m vs 145m, A级 vs C级)
    nums_a = re.findall(r"\d+(?:\.\d+)?", a)
    nums_b = re.findall(r"\d+(?:\.\d+)?", b)
    if nums_a != nums_b:
        return True

    grades_a = re.findall(r"[A-Z]级|[ⅠⅡⅢⅣⅤ]类", a)
    grades_b = re.findall(r"[A-Z]级|[ⅠⅡⅢⅣⅤ]类", b)
    if grades_a != grades_b:
        return True

    return False
