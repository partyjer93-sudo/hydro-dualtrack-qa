# Dual-Track Evidence Retrieval for Quantitative QA over Hydraulic Engineering Reports

Official code, benchmarks, frozen prediction caches, statistical/audit scripts, and W3C-aligned semantic interoperability examples for the manuscript:

> **Dual-Track Evidence Retrieval Combining Event-Centric Quantitative Facts and Source Passages for Question Answering over Hydraulic Engineering Reports** (submitted to *Earth Science Informatics*).

## Repository Structure

```text
hydro-dualtrack-qa-release/
├── data/
│   └── DATA_SOURCES.md                 # Official URLs & ISBNs for source reports (no raw PDFs)
├── eemv_graph/
│   ├── benchmark/                      # HydroMultiHop-500 v3 (100 dev / 400 test) + kappa audits
│   ├── eval/
│   │   ├── audit_scorer_sensitivity_offline.py  # Zero-API Strict-Final-Only & SFO+Sign audit
│   │   ├── qa_metrics_v2.py            # Strict v2 / ULP numeric + unit + label scorer
│   │   ├── route1_llm_client.py        # Isolated SQLite client preserving response metadata
│   │   ├── route_a_statistics.py       # Paired bootstrap, McNemar, and Holm correction
│   │   ├── run_beijing_full_context.py # Beijing 24-chunk full-context 3-reader evaluation
│   │   ├── run_kimi_third_family.py    # Third-family (kimi-k3.1-pro) frozen-context replication
│   │   ├── run_phase1_offline_audits.py # Zero-overlap Dev/Test audit, Ours vs B8 table & 100-item sample
│   │   ├── run_v3_closure.py           # Main v3 & 2x2 factorial evaluation pipeline
│   │   ├── strict_v3_ulp_scorer.py     # Canonical deterministic Strict v3+ULP & SFO scorer
│   │   ├── summarize_route1_experiments.py # Full summary & paired statistics for extended runs
│   │   └── results/                    # Frozen v3, supp_v4, and v4_3_audit receipts, CSVs & JSONs
│   ├── examples/
│   │   ├── export_eemv_jsonld.py       # Reproducible W3C JSON-LD exporter
│   │   └── eemv_semantic_examples.jsonld # SOSA/SSN, OWL-Time, QB, PROV-O, QUDT samples
│   ├── external_beijing/
│   │   ├── benchmark/                  # HydroExt-Beijing-100 (100 external cross-genre questions)
│   │   ├── extracted/                  # EEMV extracted facts (metadata & short quotes)
│   │   └── results/                    # DeepSeek, Qwen, Kimi & Beijing full-context JSON summaries
│   ├── extracted/                      # Main-corpus EEMV facts & extraction summary
│   ├── retrieval/                      # TM-PPR graph walk, B8 flat dual-track, R3 router, OpenIE
│   ├── domain_config.py                # Hydraulic entity aliases, calibers & antonym exclusions
│   └── extract_eemv.py                 # Two-stage EEMV extraction & 2-rule template supplement
├── paper_a/
│   └── norm_eval.py                    # Canonical decimal & unit conversion utilities
├── LICENSE                             # MIT (code) + CC-BY-4.0 (benchmarks & audit artifacts)
├── requirements.txt
└── SHA256SUMS.txt
```

## Quick Offline Reproduction (Zero API Cost)

Install minimal Python dependencies (`Python >= 3.10`):

```bash
pip install -r requirements.txt
```

### 1. Re-run Offline Scorer Sensitivity, Non-Overlap, & Human Validation Audits

```bash
python eemv_graph/eval/audit_scorer_sensitivity_offline.py
python eemv_graph/eval/run_phase1_offline_audits.py
```

Reads frozen prediction details under `eemv_graph/eval/results/` and `eemv_graph/external_beijing/results/`, verifying `Strict v2 → Strict-Final-Only`, Beijing `T3` sign-convention equivalence (`SFO+Sign`), the strictly non-overlapping Dev/Test subset (`n=212` / `n=64` complex), explicit `Ours` vs. `B8` paired contrasts, and `Strict v3+ULP` human validation statistics (`100` stratified items in `eval/results/v4_3_audit/scorer_human_validation_100.csv`, `90.00%` agreement, Cohen's kappa `0.7368`, zero false positives) without external LLM calls.

### 2. Re-score & Summarize Extended Three-Reader / Full-Context Results Offline

```bash
python eemv_graph/eval/summarize_route1_experiments.py
```

Aggregates deterministic `Strict v3+ULP` scores and paired McNemar/Holm statistics across the Beijing 24-chunk full-context runs (`deepseek-v4.1-flash`, `qwen3.7-flash`, `kimi-k3.1-pro`) and the third-family `kimi-k3.1-pro` frozen-context replication (`1,500` queries across `B3`, `B8`, and `Ours`).

### 2. Re-export W3C-Aligned Semantic Examples (JSON-LD)

```bash
python eemv_graph/examples/export_eemv_jsonld.py
```

Exports representative observations (Three Gorges 2020 sediment peak, Taihu 2023 water level, Beijing 2023 Haidian water consumption) aligned with `SOSA/SSN`, `OWL-Time`, `RDF Data Cube`, `PROV-O`, and `QUDT` to `eemv_graph/examples/eemv_semantic_examples.jsonld`.

## Note on Large Caches & Third-Party Texts

To respect third-party report copyrights and GitHub's 100 MB single-file limit, raw copyrighted report passages (`passages.jsonl` / `units.jsonl` / OCR pages) and large SQLite/NumPy embedding caches (`emb_cache.sqlite`, 132.2 MB; `openie_embeddings.npz`, 48.3 MB) are omitted from this lightweight Git repository; large frozen caches are archived separately in the Zenodo companion package upon acceptance.

## Citation

If you use these benchmarks or code, please cite both the present study and our prior schema-construction paper:

- Zhu, Q., & Zhu, X. (2026). Knowledge graph construction method for temporal indicators in hydraulic operation documents [in Chinese]. *Yangtze River*, Online First. https://doi.org/10.16232/j.rmcj.20260838
