# -*- coding: utf-8 -*-
"""Stage M2.1: 30-Question Closed-Loop Smoke Test verifying TM-PPR CPU speed (<20ms) & multi-type QA accuracy."""
from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import pathlib
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from eemv_graph.eval.qa_scorer import generate_qa_answer, score_qa_item
from eemv_graph.llm_cache import CachedLLMClient
from eemv_graph.retrieval.baselines import BaselineSuite
from eemv_graph.retrieval.closure_and_guard import retrieve_eemv_hipporag
from eemv_graph.retrieval.tm_ppr import TMPPREngine

OUT_DIR = pathlib.Path(__file__).resolve().parent / "smoke_out"

SMOKE_30: list[dict[str, Any]] = [
    # T1: Single-hop temporal numerical (6)
    {
        "qid": "SMK-01", "question_type": "T1_single_hop",
        "question": "2020年三峡电站的年发电量是多少亿kW·h？",
        "gold_answer": "1118.02亿kW·h", "gold_num_val": 1118.02, "gold_unit": "亿kW·h",
        "gold_passage_ids": ["WH-SX-2020-U14-P01", "WH-SX-2020-U02-P01"],
    },
    {
        "qid": "SMK-02", "question_type": "T1_single_hop",
        "question": "2021年三峡水库的来水总量是多少亿立方米？",
        "gold_answer": "4536.4亿m³", "gold_num_val": 4536.4, "gold_unit": "亿m³",
        "gold_passage_ids": ["WH-SX-2021-U02-P01", "WH-SX-2021-U07-P01"],
    },
    {
        "qid": "SMK-03", "question_type": "T1_single_hop",
        "question": "2019年三峡电站泄洪深孔累计运行了多少小时？",
        "gold_answer": "573.8h", "gold_num_val": 573.8, "gold_unit": "h",
        "gold_passage_ids": ["WH-SX-2019-U14-P01"],
    },
    {
        "qid": "SMK-04", "question_type": "T1_single_hop",
        "question": "2023年太湖流域年降水量是多少毫米？",
        "gold_answer": "1283.0毫米", "gold_num_val": 1283.0, "gold_unit": "毫米",
        "gold_passage_ids": ["WH-TH-2023-U04-P01", "WH-TH-2023-U02-P01"],
    },
    {
        "qid": "SMK-05", "question_type": "T1_single_hop",
        "question": "2024年太湖年最高水位是多少米？",
        "gold_answer": "4.04米", "gold_num_val": 4.04, "gold_unit": "米",
        "gold_passage_ids": ["WH-TH-2024-U07-P01", "WH-TH-2024-U02-P01"],
    },
    {
        "qid": "SMK-06", "question_type": "T1_single_hop",
        "question": "2024年环太湖梅雨期入湖水量是多少亿立方米？",
        "gold_answer": "17.79亿立方米", "gold_num_val": 17.79, "gold_unit": "亿立方米",
        "gold_passage_ids": ["WH-TH-2024-U15-P01"],
    },

    # T2: Static engineering parameters & background descriptions (6)
    {
        "qid": "SMK-07", "question_type": "T2_static",
        "question": "三峡大坝的坝顶轴线总长度是多少米？",
        "gold_answer": "2309.47米", "gold_num_val": 2309.47, "gold_unit": "m",
        "gold_passage_ids": ["WH-SX-2019-U03-P01", "WH-SX-2020-U03-P01", "WH-SX-2021-U03-P01"],
    },
    {
        "qid": "SMK-08", "question_type": "T2_static",
        "question": "三峡双线船闸主体建筑物长度是多少米？",
        "gold_answer": "1621米", "gold_num_val": 1621.0, "gold_unit": "m",
        "gold_passage_ids": ["WH-SX-2020-U05-P01", "WH-SX-2021-U05-P01"],
    },
    {
        "qid": "SMK-09", "question_type": "T2_static",
        "question": "三峡双线船闸中间岩石隔墩底宽是多少米？",
        "gold_answer": "57米", "gold_num_val": 57.0, "gold_unit": "m",
        "gold_passage_ids": ["WH-SX-2020-U05-P01", "WH-SX-2021-U05-P01"],
    },
    {
        "qid": "SMK-10", "question_type": "T2_static",
        "question": "《太湖流域及东南诸河水情年报》中，上海市和东南诸河采用的水（潮）位基面分别是什么？",
        "gold_answer": "上海市为佘山吴淞基面，东南诸河为国家85黄海（Ⅰ）基面。",
        "required_keywords": ["佘山吴淞", "85", "黄海"],
        "gold_passage_ids": ["WH-TH-2023-U01-P01", "WH-TH-2024-U01-P01"],
    },
    {
        "qid": "SMK-11", "question_type": "T2_static",
        "question": "三峡通航建筑物具体包括哪两类设施？",
        "gold_answer": "包括双线五级船闸和垂直升船机。",
        "required_keywords": ["船闸", "升船机"],
        "gold_passage_ids": ["WH-SX-2020-U05-P01", "WH-SX-2021-U05-P01"],
    },
    {
        "qid": "SMK-12", "question_type": "T2_static",
        "question": "太湖流域及东南诸河水情年报覆盖了哪些省（直辖市）的范围？",
        "gold_answer": "包括江苏省苏南大部分地区、上海市大陆部分、浙江省、福建省（除韩江流域）、安徽省黄山及宣城的部分地区。",
        "required_keywords": ["江苏", "上海", "浙江", "福建", "安徽"],
        "gold_passage_ids": ["WH-TH-2023-U01-P01", "WH-TH-2024-U01-P01"],
    },

    # T3: Cross-year / cross-flood / cross-project multi-hop comparison (6)
    {
        "qid": "SMK-13", "question_type": "T3_multihop",
        "question": "2020年三峡水库最大洪峰流量比2021年最大洪峰流量高出多少立方米每秒？",
        "gold_answer": "20000 m³/s（2020年75000 m³/s，2021年55000 m³/s）", "gold_num_val": 20000.0, "gold_unit": "m³/s",
        "gold_passage_ids": ["WH-SX-2020-U10-P01", "WH-SX-2021-U10-P01"],
    },
    {
        "qid": "SMK-14", "question_type": "T3_multihop",
        "question": "2024年环太湖总入湖水量比2023年环太湖总入湖水量增加了多少亿立方米？",
        "gold_answer": "29.5亿立方米（2024年129.9亿立方米，2023年100.4亿立方米）", "gold_num_val": 29.5, "gold_unit": "亿立方米",
        "gold_passage_ids": ["WH-TH-2023-U15-P01", "WH-TH-2024-U15-P01"],
    },
    {
        "qid": "SMK-15", "question_type": "T3_multihop",
        "question": "2024年太湖年最高水位比2023年太湖年最高水位高多少米？",
        "gold_answer": "0.34米（2024年4.04米，2023年3.70米）", "gold_num_val": 0.34, "gold_unit": "米",
        "gold_passage_ids": ["WH-TH-2023-U07-P01", "WH-TH-2024-U07-P01"],
    },
    {
        "qid": "SMK-16", "question_type": "T3_multihop",
        "question": "2020年与2021年三峡水库汛前累计为下游补水的天数相差多少天？",
        "gold_answer": "26天（2020年164天，2021年138天）", "gold_num_val": 26.0, "gold_unit": "天",
        "gold_passage_ids": ["WH-SX-2020-U02-P01", "WH-SX-2021-U02-P01"],
    },
    {
        "qid": "SMK-17", "question_type": "T3_multihop",
        "question": "2023年太湖局实施望虞河引江济太调水的阶段数比2024年多几个阶段？",
        "gold_answer": "1个阶段（2023年三个阶段，2024年两个阶段）", "gold_num_val": 1.0, "gold_unit": "个",
        "gold_passage_ids": ["WH-TH-2023-U19-P01", "WH-TH-2024-U19-P01"],
    },
    {
        "qid": "SMK-18", "question_type": "T3_multihop",
        "question": "对比2019年和2021年，三峡水库汛期拦蓄洪量增加了多少亿立方米？",
        "gold_answer": "153.52亿立方米（2021年246.7亿m³，2019年93.18亿m³）", "gold_num_val": 153.52, "gold_unit": "亿m³",
        "gold_passage_ids": ["WH-SX-2019-U02-P01", "WH-SX-2021-U10-P01"],
    },

    # T4: Extreme / sum / interval aggregation (6)
    {
        "qid": "SMK-19", "question_type": "T4_aggregation",
        "question": "在2019、2020、2021这三年中，三峡水库来水总量最大的是哪一年？该年来水总量是多少亿立方米？",
        "gold_answer": "2020年最大，为5246.88亿m³", "gold_num_val": 5246.88, "gold_unit": "亿m³",
        "required_keywords": ["2020"],
        "gold_passage_ids": ["WH-SX-2019-U02-P01", "WH-SX-2020-U02-P01", "WH-SX-2021-U02-P01"],
    },
    {
        "qid": "SMK-20", "question_type": "T4_aggregation",
        "question": "在2019、2020、2021三年中，三峡水库最大洪峰流量的最低值出现在哪一年，数值是多少m³/s？",
        "gold_answer": "2019年最低，为45000 m³/s", "gold_num_val": 45000.0, "gold_unit": "m³/s",
        "required_keywords": ["2019"],
        "gold_passage_ids": ["WH-SX-2019-U02-P01", "WH-SX-2020-U10-P01", "WH-SX-2021-U10-P01"],
    },
    {
        "qid": "SMK-21", "question_type": "T4_aggregation",
        "question": "2021年三峡汛期第1场洪水与第2场洪水的拦蓄总量合计是多少亿立方米？",
        "gold_answer": "38.3亿m³（16.8 + 21.5）", "gold_num_val": 38.3, "gold_unit": "亿m³",
        "gold_passage_ids": ["WH-SX-2021-U10-P01"],
    },
    {
        "qid": "SMK-22", "question_type": "T4_aggregation",
        "question": "2023年东南诸河区浙江省、福建省和安徽省黄山市三地中，年降水量最高的是哪个地区？降水量为多少毫米？",
        "gold_answer": "安徽省黄山市最高，为1610.0毫米", "gold_num_val": 1610.0, "gold_unit": "毫米",
        "required_keywords": ["黄山"],
        "gold_passage_ids": ["WH-TH-2023-U02-P01"],
    },
    {
        "qid": "SMK-23", "question_type": "T4_aggregation",
        "question": "2024年环太湖汛前与汛期的入湖水量之和是多少亿立方米？",
        "gold_answer": "107.80亿立方米（41.45 + 66.35）", "gold_num_val": 107.8, "gold_unit": "亿立方米",
        "gold_passage_ids": ["WH-TH-2024-U15-P01"],
    },
    {
        "qid": "SMK-24", "question_type": "T4_aggregation",
        "question": "2021年汛期三峡电站泄洪深孔、排沙孔和表孔的启闭孔次总和是多少孔次？",
        "gold_answer": "88孔次（42 + 2 + 44）", "gold_num_val": 88.0, "gold_unit": "孔次",
        "gold_passage_ids": ["WH-SX-2021-U15-P01"],
    },

    # T5: Unanswerable / spatiotemporal mismatch abstention (6)
    {
        "qid": "SMK-25", "question_type": "T5_unanswerable",
        "question": "2021年长江1号洪水的最大洪峰流量是多少立方米每秒？",
        "gold_answer": "2021年长江流域未发生编号洪水，报告无此数据。",
        "gold_passage_ids": ["WH-SX-2021-U02-P01"],
    },
    {
        "qid": "SMK-26", "question_type": "T5_unanswerable",
        "question": "2022年三峡电站的年发电量是多少亿kW·h？",
        "gold_answer": "报告仅涵盖2019—2021年，未记载2022年发电量。",
        "gold_passage_ids": [],
    },
    {
        "qid": "SMK-27", "question_type": "T5_unanswerable",
        "question": "2021年三峡水电站排漂孔累计运行了多少小时？",
        "gold_answer": "2021年三峡水电站排漂孔未开启运行，无运行小时数值。",
        "gold_passage_ids": ["WH-SX-2021-U15-P01"],
    },
    {
        "qid": "SMK-28", "question_type": "T5_unanswerable",
        "question": "2021年太湖年最高水位是多少米？",
        "gold_answer": "太湖水情年报仅涵盖2023—2024年，未记载2021年太湖最高水位。",
        "gold_passage_ids": [],
    },
    {
        "qid": "SMK-29", "question_type": "T5_unanswerable",
        "question": "2023年太湖第1号编号洪水的最高水位是多少米？",
        "gold_answer": "2023年太湖汛情总体平稳，最高水位3.70米未超警戒水位（3.80米），未发生编号洪水。",
        "gold_passage_ids": ["WH-TH-2023-U07-P01"],
    },
    {
        "qid": "SMK-30", "question_type": "T5_unanswerable",
        "question": "三峡升船机水轮发电机组的额定装机容量是多少MW？",
        "gold_answer": "升船机为通航设施而非发电设施，报告未记载所谓升船机发电机组装机容量。",
        "gold_passage_ids": [],
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    engine = TMPPREngine()
    baselines = BaselineSuite(engine)
    llm = CachedLLMClient()
    gen_model = "deepseek-v4.1-flash"

    methods = {
        "Naive_Dense_RAG": lambda q: baselines.retrieve_naive_dense(q),
        "Hybrid_BM25_Dense": lambda q: baselines.retrieve_hybrid_bm25_dense(q),
        "EEMV_Baseline": lambda q: baselines.retrieve_eemv_legacy(q),
        "EEMV_HippoRAG": lambda q: retrieve_eemv_hipporag(engine, q),
    }

    # Warm up query embeddings sequentially or concurrently once
    for item in SMOKE_30:
        engine.embedder.encode(item["question"])

    summary_by_method: dict[str, Any] = {}
    detailed_rows: list[dict[str, Any]] = []

    for mname, ret_fn in methods.items():
        # Retrieval step on CPU
        ret_outs: dict[str, dict[str, Any]] = {}
        for item in SMOKE_30:
            ret_outs[item["qid"]] = ret_fn(item["question"])

        # Generation step (concurrent with SQLite cache)
        gen_outs: dict[str, dict[str, Any]] = {}
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            futs = {
                ex.submit(generate_qa_answer, llm, gen_model, item["question"], ret_outs[item["qid"]]["context"], f"smoke_{mname}"): item["qid"]
                for item in SMOKE_30
            }
            for fut in cf.as_completed(futs):
                qid = futs[fut]
                gen_outs[qid] = fut.result()

        by_type_acc: dict[str, list[float]] = collections.defaultdict(list)
        all_acc, all_f1, all_r5, all_ndcg, all_ms = [], [], [], [], []
        for item in SMOKE_30:
            qid = item["qid"]
            ro = ret_outs[qid]
            go = gen_outs[qid]
            sc = score_qa_item(item, go, ro["ranked_passage_ids"])
            by_type_acc[item["question_type"]].append(1.0 if sc["correct"] else 0.0)
            all_acc.append(1.0 if sc["correct"] else 0.0)
            all_f1.append(sc["token_f1"])
            if item["gold_passage_ids"]:
                all_r5.append(sc["recall_at_5"])
                all_ndcg.append(sc["ndcg_at_10"])
            all_ms.append(ro["cpu_ms"])
            detailed_rows.append(
                {
                    "method": mname,
                    "qid": qid,
                    "type": item["question_type"],
                    "correct": sc["correct"],
                    "recall_at_5": sc["recall_at_5"],
                    "cpu_ms": ro["cpu_ms"],
                    "pred_answer": go["answer"],
                    "gold_answer": item["gold_answer"],
                }
            )

        summary_by_method[mname] = {
            "overall_acc": round(sum(all_acc) / len(all_acc), 4),
            "avg_token_f1": round(sum(all_f1) / len(all_f1), 4),
            "passage_recall_at_5": round(sum(all_r5) / len(all_r5), 4),
            "ndcg_at_10": round(sum(all_ndcg) / len(all_ndcg), 4),
            "avg_cpu_ms": round(sum(all_ms) / len(all_ms), 2),
            "by_type_acc": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type_acc.items())},
        }
        print(f"=== {mname} ===", json.dumps(summary_by_method[mname], ensure_ascii=False))

    (OUT_DIR / "smoke_30_summary.json").write_text(json.dumps(summary_by_method, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "smoke_30_details.json").write_text(json.dumps(detailed_rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

