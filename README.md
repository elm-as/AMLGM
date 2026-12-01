<div align="center">

# AMLGM - Anti-Money Laundering Graph & Motif Intelligence
### Causal Temporal GraphSAGE, Topological Laundering Motifs & Interactive Subgraph Explorer

<br/>

![Kaggle](https://img.shields.io/badge/Dataset-IBM%20AML%20HI--Small-0F2942?style=flat-square&logo=kaggle&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2BCpu%20GraphSAGE-0F766E?style=flat-square&logo=pytorch&logoColor=white)
![Circuits](https://img.shields.io/badge/Circuits-370%20Matched%20(0.7848%20PR--AUC)-0F766E?style=flat-square)
![Compliance](https://img.shields.io/badge/False%20Alerts--87.8%25%20vs%20Rules-B45309?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

**An institutional anti-money laundering graph intelligence system built to detect multi-hop *smurfing*, *fan-in / fan-out*, *scatter-gather*, and *layering* circuits without future-edge or synthetic-tail leakage.**  
From 5.08M raw inter-account transfers to causal 2–4 hop motif extraction, Directed Bidirectional GraphSAGE scoring, and interactive compliance case triage.

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>5,078,345</h2><sub>raw IBM AML transactions</sub></td>
<td align="center"><h2>370 / 370</h2><sub>laundering circuits preserved</sub></td>
<td align="center"><h2>0.8874</h2><sub>GraphSAGE Edge ROC-AUC</sub></td>
<td align="center"><h2>0.7848</h2><sub>Complete-Circuit PR-AUC (Mean)</sub></td>
<td align="center"><h2>-87.8%</h2><sub>false-alert volume vs rules</sub></td>
<td align="center"><h2>7.0x</h2><sub>precision lift @ 65% recall</sub></td>
</tr>
</table>

---

## Table of Contents

1. [AML Domain Context & Data-Trap Audit](#aml-domain-context--data-trap-audit)
2. [System Architecture](#system-architecture)
3. [Tech Stack & ELMAS.md Domain Structure](#tech-stack--elmasmd-domain-structure)
4. [Variable & Topological Motif Dictionary](#variable--topological-motif-dictionary)
5. [Out-of-Time Ablation Benchmark & Hyperparameters](#out-of-time-ablation-benchmark--hyperparameters)
6. [Complete-Circuit Topology Breakdown](#complete-circuit-topology-breakdown)
7. [Visual Evidence & Interactive Subgraph Explorer](#visual-evidence--interactive-subgraph-explorer)
8. [Quickstart & Reproduction](#quickstart--reproduction)
9. [Project Structure](#project-structure)
10. [Scientific Conclusion](#scientific-conclusion)

---

## AML Domain Context & Data-Trap Audit

Evaluating graph money-laundering detectors on `IBM Transactions for Anti-Money Laundering (HI-Small)` (`5,078,345` transfers, `518,581` accounts, `5,177` laundering edges) exposes four critical methodological traps if ingested naively:

| Pitfall | Naive Failure Mode | AMLGM Engineering Guard |
|---|---|---|
| **Duplicate CSV Header & Account Collisions** | Raw `HI-Small_Trans.csv` names both source and destination account columns `Account`, and `HI-Small_accounts.csv` has `8` cross-bank `Account Number` collisions (`518,573` vs `518,581`) | Explicit column normalization on read + composite `(bank_id, account_number)` node keying mapped to contiguous `int32` IDs |
| **Synthetic Post-Window Tail (`Sep 11–18`)** | Days `09/11–09/18` contain only `1,108` rows with a `59.12%` laundering rate (generator circuit-tail artifact), artificially inflating test PR-AUC | Chronological cut at `t_cut = 2022/09/06 00:00` with primary dense benchmark on `[09/06, 09/11)` (`2.75%` sampled prevalence) and separate full-tail reporting |
| **Cross-Currency Generator Shortcut** | `receiving_currency != payment_currency` occurs `72,170` times with `0` laundering rows (`0.00%`), inviting trivial generator memorization | Raw `is_cross_currency` excluded; all 15 currencies normalized to USD via an explicit fixed FX rate table |
| **Future-Edge & Self-Edge Leakage** | Computing static graph centrality or message-passing over the full transaction graph leaks future laundering hops backward in time | Strictly causal motif state (`t' <= t`) verified at `atol=0` invariance + causal daily snapshot GraphSAGE (`G_{< t_bucket}`) |

---

## System Architecture

### End-to-End 6-Layer Domain Pipeline

```mermaid
flowchart LR
    A["HI-Small CSV & Patterns.txt"] --> B["Composite Keying & Circuit-Preserving Sampler"]
    B --> C["Chronological Temporal Graph Builder"]
    C --> D["Causal AML Motif Extractor (t' <= t)"]
    D --> E["4-Tier Ablation (Rule, Raw MLP, Motif MLP, GraphSAGE)"]
    E --> F["Complete-Circuit PR-AUC & False-Alert Evaluator"]
    F --> G["300 DPI PNGs & Plotly Subgraph Explorer"]

    style A fill:#F1F5F9,stroke:#0F2942,color:#0F172A
    style B fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
    style D fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style E fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style G fill:#E0F2FE,stroke:#0F2942,color:#0F172A
```

### Zero-Leakage Causal Snapshot & Evaluation Sequence

```mermaid
sequenceDiagram
    participant Raw as HI-Small Raw Files
    participant Ing as Circuit-Preserving Sampler
    participant Mot as Causal Motif Extractor
    participant GNN as Directed GraphSAGE
    participant Eval as Circuit & Alert Evaluator

    Raw->>Ing: Parse 370 blocks (3,209 edges) & retain 100% of 5,177 positive edges
    Ing->>Mot: Build sorted edge stream (54,537 nodes, 285,177 edges)
    Mot->>Mot: Update 24h smurfing & 96h cycle/scatter state strictly after timestamp t
    Mot->>GNN: Fit scaler & train on [09/01, 09/05), validate on [09/05, 09/06)
    GNN->>Eval: Score [09/06, 09/11) dense window using strictly prior G_{< day} snapshots
    Eval->>Eval: Match 88 dense-only complete circuits vs 440 bidirectional-ego negative subgraphs
```

---

## Tech Stack & ELMAS.md Domain Structure

`AMLGM` strictly adheres to [`ELMAS.md`](ELMAS.md) with a unidirectional 6-layer DAG (`visualization -> evaluation -> modeling -> features -> ingestion -> core`), `<= 350` lines per file, `<= 3` parameters per function via frozen `@dataclass(frozen=True)` contracts, `<= 3` nesting levels, and zero catch-all folders:

| Domain Layer | Responsibility | Key Modules |
|---|---|---|
| `src/core/` | Frozen configs, FX table, typed domain contracts, `AmlDataError` | `aml_config.py`, `aml_contracts.py` |
| `src/ingestion/` | Targeted Kaggle CLI `-f` download, `Patterns.txt` parser, composite sampler | `ibm_aml_loader.py`, `pattern_circuit_parser.py` |
| `src/features/` | Chronological graph masks & strictly causal 24h/96h AML motif extraction | `temporal_graph_builder.py`, `aml_motif_extractor.py` |
| `src/modeling/` | Threshold rule baseline, PyTorch Edge-MLPs, causal Directed GraphSAGE | `threshold_rule_baseline.py`, `edge_graphsage_model.py`, `ablation_trainer.py` |
| `src/evaluation/` | Dense/full PR-AUC, size-matched circuit PR-AUC, false-alert reduction, cases | `circuit_metrics.py`, `subgraph_case_extractor.py` |
| `src/visualization/` | 300 DPI Matplotlib figures & `tabular-nums` Plotly HTML5 subgraph explorer | `aml_static_figures.py`, `aml_plotly_dashboard.py` |

---

## Variable & Topological Motif Dictionary

| Feature | Group | Window | Domain Definition & AML Signal |
|---|---|---|---|
| `log1p_usd` | Raw Edge | Instant | `log1p(amount_paid * fx_rate)` normalized across 15 currencies to USD |
| `hour_sin`, `hour_cos` | Raw Edge | Instant | Cyclical time-of-day encoding capturing automated vs manual settlement bursts |
| `is_self_loop` | Raw Edge | Instant | Self-transfer indicator (`src_id == dst_id`); isolates `Reinvestment` noise |
| `fmt_*` (7 flags) | Raw Edge | Instant | One-hot payment rail (`Cheque`, `Credit Card`, `ACH`, `Cash`, `Reinvestment`, `Wire`, `Bitcoin`) |
| `is_structuring_band` | Smurfing | Instant | Indicator for USD structuring bands (`$4,500–$5,000` or `$8,000–$10,000`, `2.64x` lift) |
| `src_24h_structuring_cnt` | Smurfing | `24h` causal | Count of structuring-band outflows from source `u` in `(t - 24h, t]` |
| `src_24h_burst_cnt`, `pair_24h_tx_cnt` | Velocity | `24h` causal | Outflow burst velocity per sender `u` and repeated `(u, v)` corridor |
| `src_out_deg_96h`, `dst_in_deg_96h` | Fan-In/Out | `96h` causal | Unique active counterparties paid by `u` and paying `v` over trailing 96 hours |
| `fan_out_in_asymmetry`, `dst_fan_in_ratio` | Fan-In/Out | `96h` causal | Funnel asymmetry `(out - in)/(out + in + 1)` and collector sink ratio |
| `scatter_gather_2hop` | Topology | `96h` causal | Active 2-hop split-reconverge paths `u -> w -> v` (`12.01x` laundering lift) |
| `cycle_2hop_return`, `cycle_3hop_return`, `cycle_4hop_return` | Layering | `96h` causal | Short return-path indicators `v -> u` (`40.39x` lift), `v -> w -> u` (`272.36x` lift), `v -> w1 -> w2 -> u` |
| `dwell_hours_since_in`, `pass_through_ratio` | Transit | `24h–96h` | Hours elapsed since last inflow to `u` and immediate pass-through amount ratio |

---

## Out-of-Time Ablation Benchmark & Hyperparameters

All models are trained strictly on `[2022/09/01, 2022/09/05)` (`138,776` fit edges), early-stopped on `[2022/09/05, 2022/09/06)` (`25,581` val edges), and evaluated out-of-time on the dense `[2022/09/06, 2022/09/11)` window (`119,836` edges, `2,523` laundering) and `88` strictly dense-window complete test circuits vs `440` bidirectional-ego size-matched background subgraphs:

| Model Tier | Edge PR-AUC (Dense) | Edge ROC-AUC | Circuit PR-AUC (Max) | Circuit PR-AUC (Mean) | False-Alert Reduction @ 65% Recall | Precision @ 65% Recall |
|---|---:|---:|---:|---:|---:|---:|
| **Threshold Rule Baseline** | 0.0305 | 0.5984 | 0.4473 | 0.5294 | +0.0% (ref) | 2.28% |
| **Raw Edge MLP** | 0.1728 | 0.8891 | 0.6313 | 0.7827 | +91.7% | 21.84% |
| **Topological Motif MLP** | **0.2761** | **0.9266** | 0.6178 | 0.6821 | **+92.0%** | **22.56%** |
| **Directed GraphSAGE + Motifs** | 0.2071 | 0.8874 | **0.7592** | **0.7848** | +87.8% | 16.03% |

| Hyperparameter | Value | Purpose |
|---|---|---|
| `hidden_dim` / `num_layers` | `32` / `2` | 2-hop bidirectional GraphSAGE (`self`, `in`, `out`) + residual skip |
| `dropout` / `weight_decay` | `0.20` / `1e-4` | Regularization against overfitting on pre-cut counterparties |
| `learning_rate` / `epochs` | `0.004` / `16` | `AdamW` optimization with per-bucket gradient accumulation & early stopping |
| `pos_weight_cap` | `35.0` | Class-imbalance weighting in `BCEWithLogitsLoss` |
| `snapshot_bucket_hours` | `24` | Daily causal message-passing snapshots preventing future-edge leakage |

---

## Complete-Circuit Topology Breakdown

| Laundering Topology | Test Circuits | Median Edges | Rule Circuit PR-AUC (1:5) | GraphSAGE Circuit PR-AUC (1:5) | Mean GNN Score |
|---|---:|---:|---:|---:|---:|
| `CYCLE` | 12 | 4.0 | 0.2518 | **0.8032** | 0.4946 |
| `GATHER-SCATTER` | 3 | 2.0 | 0.8333 | **1.0000** | 0.5139 |
| `BIPARTITE` | 14 | 2.5 | 0.3817 | **0.9139** | 0.5928 |
| `FAN-OUT` | 14 | 2.5 | 0.4942 | **0.8692** | 0.5652 |
| `SCATTER-GATHER` | 7 | 4.0 | 0.5039 | **0.8220** | 0.5633 |
| `STACK` | 14 | 3.0 | 0.5027 | **0.9028** | 0.5306 |
| `RANDOM` | 17 | 1.0 | 0.3623 | **0.7377** | 0.5905 |
| `FAN-IN` | 7 | 2.0 | 0.2663 | **0.8520** | 0.6568 |

---

## Visual Evidence & Interactive Subgraph Explorer

- **Interactive Plotly Subgraph Explorer**: Open [`artifacts/dashboard.html`](artifacts/dashboard.html) or [`artifacts/aml_subgraphs.html`](artifacts/aml_subgraphs.html) to inspect real detected `CYCLE`, `SCATTER-GATHER`, `FAN-IN`, and `FAN-OUT` subgraphs with per-edge USD amounts, payment formats, timestamps, and GraphSAGE risk scores.
- **Executed Walkthrough Notebook**: [`notebooks/amlgm_laundering_motif_graph_study.ipynb`](notebooks/amlgm_laundering_motif_graph_study.ipynb).

<div align="center">
  <img src="images/amlgm_motif_distribution.png" alt="Causal AML Motif Enrichment and Synthetic Tail Trap" width="96%"/>
  <br/>
  <sub>Figure 1: Causal laundering-to-background motif lift (left) and daily laundering prevalence highlighting the Sep 11–18 generator tail artifact (right).</sub>
</div>

<br/>

<div align="center">
  <img src="images/amlgm_ablation_pr_curves.png" alt="Edge Precision-Recall Ablation and Complete-Circuit PR-AUC" width="96%"/>
  <br/>
  <sub>Figure 2: Dense out-of-time Precision-Recall ablation (left) and per-topology complete-circuit PR-AUC vs threshold rules (right).</sub>
</div>

<br/>

<div align="center">
  <img src="images/amlgm_false_alert_reduction.png" alt="Compliance False-Alert Reduction and Alert Load Frontier" width="96%"/>
  <br/>
  <sub>Figure 3: 87.8%–92.0% compliance false-alert reduction at 65% recall (left) and false alerts per 10,000 transfers across the recall frontier (right).</sub>
</div>

<br/>

<div align="center">
  <img src="images/amlgm_suspicious_subgraphs.png" alt="Detected Out-of-Time Suspicious Laundering Circuits" width="96%"/>
  <br/>
  <sub>Figure 4: Multi-hop out-of-time laundering subgraphs detected by Directed GraphSAGE (CYCLE, SCATTER-GATHER, FAN-IN, FAN-OUT).</sub>
</div>

---

## Quickstart & Reproduction

```powershell
# 1. Configure Kaggle credentials directory (for fresh HI-Small download)
$env:KAGGLE_CONFIG_DIR = "..\PCCF"

# 2. Run the full end-to-end AMLGM pipeline (or pass --fast-smoke)
.\run.ps1

# 3. Execute the unit, causal-invariance, and ELMAS.md AST compliance test suite
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v

# 4. Re-execute the reproducible walkthrough notebook in place
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks\amlgm_laundering_motif_graph_study.ipynb
```

---

## Project Structure

```text
AMLGM/
├── .gitignore
├── ELMAS.md
├── README.md
├── pytest.ini
├── requirements.txt
├── main.py
├── run.ps1
├── artifacts/
│   ├── aml_subgraphs.html
│   ├── dashboard.html
│   └── results.json
├── data/
│   ├── processed/
│   └── raw/                    # HI-Small CSV/TXT excluded by .gitignore
├── images/
│   ├── amlgm_ablation_pr_curves.png
│   ├── amlgm_false_alert_reduction.png
│   ├── amlgm_motif_distribution.png
│   └── amlgm_suspicious_subgraphs.png
├── notebooks/
│   └── amlgm_laundering_motif_graph_study.ipynb
├── src/
│   ├── core/
│   │   ├── aml_config.py
│   │   └── aml_contracts.py
│   ├── ingestion/
│   │   ├── ibm_aml_loader.py
│   │   └── pattern_circuit_parser.py
│   ├── features/
│   │   ├── aml_motif_extractor.py
│   │   └── temporal_graph_builder.py
│   ├── modeling/
│   │   ├── ablation_trainer.py
│   │   ├── edge_graphsage_model.py
│   │   └── threshold_rule_baseline.py
│   ├── evaluation/
│   │   ├── circuit_metrics.py
│   │   └── subgraph_case_extractor.py
│   └── visualization/
│       ├── aml_plotly_dashboard.py
│       └── aml_static_figures.py
└── tests/
    ├── conftest.py
    ├── test_elmas_compliance.py
    ├── test_features_motifs_and_leakage.py
    ├── test_ingestion_and_patterns.py
    ├── test_modeling_and_evaluation.py
    └── test_visualization_pipeline.py
```

---

## Scientific Conclusion

> [!IMPORTANT]
> **Key Empirical Findings on `IBM AML HI-Small` (`t_cut = 2022/09/06`, strict dense-only circuits & bidirectional ego negatives)**:
> 1. **Causal GraphSAGE Leads Complete-Circuit Detection**: On `88` strictly dense-window laundering circuits vs `440` bidirectional-ego negative subgraphs, `Directed GraphSAGE + Motifs` achieves the highest complete-circuit PR-AUC (`0.7848` mean, `0.7592` max vs `0.5294`/`0.4473` for threshold rules), while `Topological Motif MLP` leads edge-level PR-AUC (`0.2761`, ROC-AUC `0.9266`).
> 2. **87.8%–92.0% Operational False-Alert Reduction**: At matched `65%` laundering recall, graph and motif models slash false-positive alert rates from `60.02%` (rules) down to `4.80%–7.32%`, lifting analyst precision **7.0x–9.9x** (`2.28% -> 16.03%–22.56%`).
> 3. **Leakage & Tail Hygiene Is Essential**: Resolving the 8 cross-bank `Account Number` collisions, excluding `is_cross_currency`, closing the 1-hop sampled subgraph, and restricting circuit evaluation strictly inside `[09/06, 09/11)` eliminate synthetic-tail and degree artifacts.

---

*Author: **Elmas** (`elm-as`) - ElmasCore Data Science Portfolio*
