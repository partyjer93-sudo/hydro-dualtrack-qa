# Route 1 第二阶段完整实验汇总报告（Experiment A + Experiment B）

## 0. 隔离缓存账本审计（`cache/llm_cache_v4_4_route1.sqlite`）

| request_model | response_model | system_fingerprint | 缓存记录数 | 总输入 Token | 总输出 Token | 平均耗时 (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `deepseek-v4.1-flash` | `deepseek-v4.1-flash` | `None` | 100 | 1,444,834 | 7,164 | 1002.8 |
| `kimi-k3.1-pro` | `kimi-k3.1-pro` | `None` | 1600 | 6,032,732 | 130,217 | 2614.8 |
| `qwen3.7-flash` | `qwen3.7-flash` | `None` | 100 | 1,649,033 | 8,010 | 1121.2 |

## 1. 实验 A：北京 24 切片 Full-Context 基线（`19,951` 原文字符 / `21,221` 带出处头字符）

| 阅读器 | 配置 | Overall (`n=100`) | `T1+T2` (`30`) | `T3+T4` (`60`) | `T4` (`30`) | 跨切片 `T4` (`20`) | `T5` (`10`) | 均输入 Token | 均输出 Token | 耗时 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek-v4.1-flash` | **Full-Context (24 chunks)** | **92.00%** | 100.00% | 93.33% | 90.00% | 85.00% | 60.00% | 14,448.3 | 71.6 | 1002.8 |
| `qwen3.7-flash` | **Full-Context (24 chunks)** | **91.00%** | 100.00% | 85.00% | 70.00% | 55.00% | 100.00% | 16,490.3 | 80.1 | 1121.2 |
| `kimi-k3.1-pro` | **Full-Context (24 chunks)** | **91.00%** | 100.00% | 96.67% | 93.33% | 90.00% | 30.00% | 14,293.7 | 86.6 | 2715.3 |

### 实验 A 与 4,500 字符检索受控配对对比（`Ours`/`B8` 减 `Full-Context`）

| 底座 | 对比 (`4,500-char` vs `Full-Context`) | 子集 | 检索准确率 | 全文准确率 | 差值 (pp) | 95% CI (pp) | $n_{10}/n_{01}$ | raw $p$ | 3模型 Holm $p$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek-v4.1-flash` | `Ours_vs_FullContext` | Overall(100) | 95.00% | 92.00% | +3.00 | [-3.00, +9.00] | 6/3 | 0.50781 | 1.00000 |
| `deepseek-v4.1-flash` | `Ours_vs_FullContext` | T3+T4(60) | 95.00% | 93.33% | +1.67 | [-6.67, +10.00] | 4/3 | 1.00000 | — |
| `deepseek-v4.1-flash` | `Ours_vs_FullContext` | T4(30) | 96.67% | 90.00% | +6.67 | [-6.67, +20.00] | 3/1 | 0.62500 | — |
| `deepseek-v4.1-flash` | `B8_vs_FullContext` | Overall(100) | 96.00% | 92.00% | +4.00 | [-2.00, +10.00] | 8/4 | 0.38770 | 1.00000 |
| `deepseek-v4.1-flash` | `B8_vs_FullContext` | T3+T4(60) | 95.00% | 93.33% | +1.67 | [-6.67, +10.00] | 4/3 | 1.00000 | — |
| `deepseek-v4.1-flash` | `B8_vs_FullContext` | T4(30) | 90.00% | 90.00% | +0.00 | [-16.67, +16.67] | 3/3 | 1.00000 | — |
| `qwen3.7-flash` | `Ours_vs_FullContext` | Overall(100) | 90.00% | 91.00% | -1.00 | [-7.00, +5.00] | 5/6 | 1.00000 | 1.00000 |
| `qwen3.7-flash` | `Ours_vs_FullContext` | T3+T4(60) | 86.67% | 85.00% | +1.67 | [-8.33, +11.67] | 5/4 | 1.00000 | — |
| `qwen3.7-flash` | `Ours_vs_FullContext` | T4(30) | 80.00% | 70.00% | +10.00 | [-6.67, +26.67] | 5/2 | 0.45312 | — |
| `qwen3.7-flash` | `B8_vs_FullContext` | Overall(100) | 94.00% | 91.00% | +3.00 | [-2.00, +8.00] | 5/2 | 0.45312 | 1.00000 |
| `qwen3.7-flash` | `B8_vs_FullContext` | T3+T4(60) | 91.67% | 85.00% | +6.67 | [-1.67, +13.33] | 5/1 | 0.21875 | — |
| `qwen3.7-flash` | `B8_vs_FullContext` | T4(30) | 83.33% | 70.00% | +13.33 | [-3.33, +30.00] | 5/1 | 0.21875 | — |
| `kimi-k3.1-pro` | `Ours_vs_FullContext` | Overall(100) | 90.00% | 91.00% | -1.00 | [-8.00, +5.00] | 5/6 | 1.00000 | 1.00000 |
| `kimi-k3.1-pro` | `Ours_vs_FullContext` | T3+T4(60) | 91.67% | 96.67% | -5.00 | [-13.33, +3.33] | 2/5 | 0.45312 | — |
| `kimi-k3.1-pro` | `Ours_vs_FullContext` | T4(30) | 90.00% | 93.33% | -3.33 | [-16.67, +10.00] | 2/3 | 1.00000 | — |
| `kimi-k3.1-pro` | `B8_vs_FullContext` | Overall(100) | 93.00% | 91.00% | +2.00 | [-3.00, +7.00] | 5/3 | 0.72656 | 1.00000 |
| `kimi-k3.1-pro` | `B8_vs_FullContext` | T3+T4(60) | 96.67% | 96.67% | +0.00 | [-6.67, +6.67] | 2/2 | 1.00000 | — |
| `kimi-k3.1-pro` | `B8_vs_FullContext` | T4(30) | 93.33% | 93.33% | +0.00 | [-13.33, +13.33] | 2/2 | 1.00000 | — |

## 2. 实验 B：第三独立家族阅读器 `kimi-k3.1-pro`（复用冻结检索上下文）

| 基准 | 配置 | Overall | `T1` | `T2` | `T3` | `T4` | `T5` | `T1+T2` | `T3+T4` | 均输入 Token | JSON 解析率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Main-400 | `B3_Hybrid_BM25_Dense` | **81.50%** | 98.75% | 98.75% | 80.00% | 90.00% | 40.00% | 98.75% | **85.00%** | 2,855.0 | 100.0% |
| Main-400 | `B8_Flat_BM25_Dense_EEMV` | **89.25%** | 98.75% | 100.00% | 91.25% | 93.75% | 62.50% | 99.38% | **92.50%** | 3,132.1 | 100.0% |
| Main-400 | `Ours_EEMV_HippoRAG` | **86.00%** | 97.50% | 96.25% | 91.25% | 92.50% | 52.50% | 96.88% | **91.87%** | 3,189.2 | 100.0% |
| Beijing-100 | `B3_Hybrid_BM25_Dense` | **83.00%** | 100.00% | 93.33% | 96.67% | 70.00% | 40.00% | 96.67% | **83.33%** | 3,037.7 | 100.0% |
| Beijing-100 | `B8_Flat_BM25_Dense_EEMV` | **93.00%** | 100.00% | 93.33% | 100.00% | 93.33% | 60.00% | 96.67% | **96.67%** | 3,132.3 | 100.0% |
| Beijing-100 | `Ours_EEMV_HippoRAG` | **90.00%** | 100.00% | 100.00% | 93.33% | 90.00% | 50.00% | 100.00% | **91.67%** | 3,158.3 | 100.0% |

### 实验 B (`kimi-k3.1-pro`) 配对统计显著性检验

| 基准 | 子集 | 对比 | 左方 | 右方 | 差值 (pp) | 95% CI (pp) | $n_{10}/n_{01}$ | raw $p$ | 4项 Holm $p$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Main-400 | Overall(400) | `Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense` | 86.00% | 81.50% | +4.50 | [+1.25, +7.75] | 32/14 | 0.01135 | — |
| Main-400 | Overall(400) | `B8_Flat_BM25_Dense_EEMV_vs_B3_Hybrid_BM25_Dense` | 89.25% | 81.50% | +7.75 | [+5.00, +10.50] | 34/3 | 0.00000 | — |
| Main-400 | Overall(400) | `Ours_EEMV_HippoRAG_vs_B8_Flat_BM25_Dense_EEMV` | 86.00% | 89.25% | -3.25 | [-5.50, -1.00] | 5/18 | 0.01062 | — |
| Main-400 | Basic T1+T2(160) | `Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense` | 96.88% | 98.75% | -1.87 | [-5.00, +1.25] | 2/5 | 0.45312 | 0.90625 |
| Main-400 | Basic T1+T2(160) | `B8_Flat_BM25_Dense_EEMV_vs_B3_Hybrid_BM25_Dense` | 99.38% | 98.75% | +0.63 | [-1.25, +3.12] | 2/1 | 1.00000 | 1.00000 |
| Main-400 | Basic T1+T2(160) | `Ours_EEMV_HippoRAG_vs_B8_Flat_BM25_Dense_EEMV` | 96.88% | 99.38% | -2.50 | [-5.00, -0.63] | 0/4 | 0.12500 | — |
| Main-400 | Complex T3+T4(160) | `Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense` | 91.88% | 85.00% | +6.88 | [+2.50, +11.25] | 13/2 | 0.00739 | 0.02216 |
| Main-400 | Complex T3+T4(160) | `B8_Flat_BM25_Dense_EEMV_vs_B3_Hybrid_BM25_Dense` | 92.50% | 85.00% | +7.50 | [+3.12, +11.87] | 13/1 | 0.00183 | 0.00732 |
| Main-400 | Complex T3+T4(160) | `Ours_EEMV_HippoRAG_vs_B8_Flat_BM25_Dense_EEMV` | 91.88% | 92.50% | -0.63 | [-2.50, +1.25] | 1/2 | 1.00000 | — |
| Main-400 | T5 Unans(80) | `Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense` | 52.50% | 40.00% | +12.50 | [+1.25, +23.75] | 17/7 | 0.06391 | — |
| Main-400 | T5 Unans(80) | `B8_Flat_BM25_Dense_EEMV_vs_B3_Hybrid_BM25_Dense` | 62.50% | 40.00% | +22.50 | [+12.50, +32.50] | 19/1 | 0.00004 | — |
| Main-400 | T5 Unans(80) | `Ours_EEMV_HippoRAG_vs_B8_Flat_BM25_Dense_EEMV` | 52.50% | 62.50% | -10.00 | [-20.00, -1.25] | 4/12 | 0.07681 | — |
| Main-NonOverlap | Complex T3+T4(64) | `Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense` | 90.62% | 85.94% | +4.69 | [-1.56, +10.94] | 4/1 | 0.37500 | — |
| Main-NonOverlap | Complex T3+T4(64) | `B8_Flat_BM25_Dense_EEMV_vs_B3_Hybrid_BM25_Dense` | 92.19% | 85.94% | +6.25 | [+1.56, +12.50] | 4/0 | 0.12500 | — |
| Main-NonOverlap | Complex T3+T4(64) | `Ours_EEMV_HippoRAG_vs_B8_Flat_BM25_Dense_EEMV` | 90.62% | 92.19% | -1.56 | [-4.69, +0.00] | 0/1 | 1.00000 | — |
| Beijing-100 | Overall(100) | `Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense` | 90.00% | 83.00% | +7.00 | [-1.00, +15.00] | 12/5 | 0.14346 | — |
| Beijing-100 | Overall(100) | `B8_Flat_BM25_Dense_EEMV_vs_B3_Hybrid_BM25_Dense` | 93.00% | 83.00% | +10.00 | [+4.00, +16.00] | 11/1 | 0.00635 | — |
| Beijing-100 | Overall(100) | `Ours_EEMV_HippoRAG_vs_B8_Flat_BM25_Dense_EEMV` | 90.00% | 93.00% | -3.00 | [-9.00, +3.00] | 3/6 | 0.50781 | — |
| Beijing-100 | Complex T3+T4(60) | `Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense` | 91.67% | 83.33% | +8.33 | [-1.67, +20.00] | 9/4 | 0.26685 | — |
| Beijing-100 | Complex T3+T4(60) | `B8_Flat_BM25_Dense_EEMV_vs_B3_Hybrid_BM25_Dense` | 96.67% | 83.33% | +13.33 | [+5.00, +21.67] | 8/0 | 0.00781 | — |
| Beijing-100 | Complex T3+T4(60) | `Ours_EEMV_HippoRAG_vs_B8_Flat_BM25_Dense_EEMV` | 91.67% | 96.67% | -5.00 | [-11.67, +1.67] | 1/4 | 0.37500 | — |
| Beijing-100 | Aggregation T4(30) | `Ours_EEMV_HippoRAG_vs_B3_Hybrid_BM25_Dense` | 90.00% | 70.00% | +20.00 | [+0.00, +40.00] | 8/2 | 0.10938 | — |
| Beijing-100 | Aggregation T4(30) | `B8_Flat_BM25_Dense_EEMV_vs_B3_Hybrid_BM25_Dense` | 93.33% | 70.00% | +23.33 | [+10.00, +40.00] | 7/0 | 0.01562 | — |
| Beijing-100 | Aggregation T4(30) | `Ours_EEMV_HippoRAG_vs_B8_Flat_BM25_Dense_EEMV` | 90.00% | 93.33% | -3.33 | [-13.33, +6.67] | 1/2 | 1.00000 | — |

### 实验 B `kimi-k3.1-pro` 错因分布

- **main · `B3_Hybrid_BM25_Dense`** (`74` errs): by_type={'T1_single_hop': 1, 'T2_static': 1, 'T3_multihop': 16, 'T4_aggregation': 8, 'T5_unanswerable': 48} | by_reason={'abstained': 19, 'wrong_final_number_or_unit': 3, 'descriptive_mismatch': 2, 'missing_extrema_label:第三场拦蓄洪量': 1, 'wrong_number_or_unit': 1, 'fabricated_quantity': 48}
- **main · `B8_Flat_BM25_Dense_EEMV`** (`43` errs): by_type={'T1_single_hop': 1, 'T3_multihop': 7, 'T4_aggregation': 5, 'T5_unanswerable': 30} | by_reason={'abstained': 7, 'wrong_final_number_or_unit': 3, 'descriptive_mismatch': 2, 'missing_extrema_label:第三场拦蓄洪量': 1, 'fabricated_quantity': 30}
- **main · `Ours_EEMV_HippoRAG`** (`56` errs): by_type={'T1_single_hop': 2, 'T2_static': 3, 'T3_multihop': 7, 'T4_aggregation': 6, 'T5_unanswerable': 38} | by_reason={'abstained': 11, 'descriptive_mismatch': 4, 'missing_extrema_label:第三场拦蓄洪量': 1, 'wrong_final_number_or_unit': 2, 'fabricated_quantity': 38}
- **beijing · `B3_Hybrid_BM25_Dense`** (`17` errs): by_type={'T2_static': 1, 'T3_multihop': 1, 'T4_aggregation': 9, 'T5_unanswerable': 6} | by_reason={'descriptive_mismatch': 1, 'wrong_final_number_or_unit': 2, 'abstained': 8, 'fabricated_quantity': 6}
- **beijing · `B8_Flat_BM25_Dense_EEMV`** (`7` errs): by_type={'T2_static': 1, 'T4_aggregation': 2, 'T5_unanswerable': 4} | by_reason={'descriptive_mismatch': 1, 'wrong_final_number_or_unit': 1, 'abstained': 1, 'fabricated_quantity': 4}
- **beijing · `Ours_EEMV_HippoRAG`** (`10` errs): by_type={'T3_multihop': 2, 'T4_aggregation': 3, 'T5_unanswerable': 5} | by_reason={'abstained': 5, 'fabricated_quantity': 5}
