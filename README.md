# Distributed Graph Mining & Temporal Anti-Money Laundering (AML) Analytics on Elliptic++

**Master's (M2) Capstone Project — *Graph Mining and Models for Big Data***

An end-to-end, reproducible, and horizontally scalable **Distributed Graph Mining and Graph Machine Learning** pipeline investigating illicit cryptocurrency money-laundering networks on the **Elliptic++ Heterogeneous Bitcoin Graph** (**1,026,711 vertices** and **4,332,940 unique directed edges** across **49 discrete blockchain windows**).

---

## 1. Research Problem & Graph Paradigm

Cryptocurrency money laundering leverages **peeling chains**, **smurfing consolidation hubs**, and **UTXO change-address recycling** across millions of pseudonymous wallets. Modeling Bitcoin solely as a homogeneous transaction graph fragments longitudinal actor behavior into disconnected temporal snapshots, whereas a wallet-only projection obscures multi-input/multi-output UTXO mixing structure.

We formulate the ledger as a **Heterogeneous Attributed Temporal Directed Multigraph**:
$$\mathcal{G} = (\mathcal{V}_{\text{tx}} \cup \mathcal{V}_{\text{addr}}, \; \mathcal{E}_{\text{tx}} \cup \mathcal{E}_{\text{in}} \cup \mathcal{E}_{\text{out}} \cup \mathcal{E}_{\text{addr}}, \; \mathbf{X}_{\text{tx}}, \; \mathbf{X}_{\text{addr}}, \; \mathbf{W}, \; \tau)$$

* **Vertices ($1,026,711$):** `203,769` attributed Bitcoin UTXO transactions ($182$ features, temporal index $\tau \in \{1,\dots,49\}$) and `822,942` persistent cryptographic wallet actors ($55$ behavioral trajectory features, consolidated from `1,268,260` temporal snapshots).
* **Directed Relations ($4,332,940$ unique edges from $4.42\text{M}+$ raw records):** `TX_FLOW` (`Transaction -> Transaction`), `FUNDS_INPUT` (`Wallet -> Transaction`), `FUNDS_OUTPUT` (`Transaction -> Wallet`), and `ACTOR_TRANSFER` (`Wallet -> Wallet`, preserving UTXO change self-loops and transfer multiplicity).

---

## 2. Repository Structure

```text
Graph_mining_and_data/
├── data/
│   ├── raw/                        # Automatically downloaded Elliptic++ CSV tables (1.50 GB)
│   ├── processed/                  # Validated, typed, columnar Parquet graph & feature tables
│   └── metrics/                    # JSON telemetry & quantitative evaluation logs across all stages
├── src/
│   ├── config.py                   # Paths, canonical chronological splits (t<=34 / 35..39 / 40..49), Spark JVM config
│   ├── ingestion/
│   │   ├── download.py             # Concurrent multi-stream HTTPS downloader with byte-size verification
│   │   └── preprocess.py           # Schema validation, leakage-free imputation, entity deduplication & Parquet export
│   ├── graph_model/
│   │   ├── schema.py               # Formal heterogeneous graph schema specification & academic justification
│   │   └── topology.py             # Multi-layer degree power-law MLE, WCC/SCC, Chiba-Nishizeki triangles & homophily
│   ├── distributed/
│   │   ├── spark_graphframes.py    # Apache Spark 3.5 + GraphFrames PageRank, AML Motif DSL, LPA, WCC & Bipartite Fusion
│   │   └── scalability_benchmark.py# Data-volume scaling (25%..100%), strong core scaling (1..8c) & engine comparison
│   ├── algorithms/
│   │   ├── centrality.py           # BTC-weighted PageRank, HITS, k-Core, 4-hop Betweenness/Closeness & Mann-Whitney tests
│   │   ├── community.py            # Louvain, Leiden (Modularity & CPM), Asynchronous LPA & cross-temporal ring discovery
│   │   └── fraud_ml_gnn.py         # Chronological Fraud ML ablation, Spectral SVD, PyTorch DirectionalGraphSAGE & Hybrid
│   └── visualization/
│       ├── plots.py                # 300-DPI publication PNGs + interactive Plotly HTML dashboards
│       ├── build_notebook.py       # Programmatic builder & nbclient executor for the narrated walkthrough notebook
│       └── generate_report.py      # Generates docs/REPORT.md and exportable docs/REPORT.html from verified JSON metrics
├── notebooks/
│   └── 01_ellipticpp_graph_mining_walkthrough.ipynb  # Fully executed narrative Jupyter Notebook
├── visualizations/                 # Static 300-DPI figures (.png) and interactive explorers (.html)
├── docs/
│   ├── REPORT.md                   # Comprehensive M2 Academic Technical Report
│   └── REPORT.html                 # Print/PDF-ready standalone HTML edition of the Technical Report
├── run_pipeline.py                 # Master end-to-end CLI orchestrator
├── requirements.txt                # Pinned pip virtual environment lockfile
└── environment.yml                 # Conda environment specification (with OpenJDK 21)
```

---

## 3. Reproducible Setup & Execution Instructions

### Prerequisites
* **Linux / macOS** (x86_64 or ARM64), **Python 3.11+**, and **Java 17 or 21** (`OpenJDK 21` recommended for Apache Spark 3.5).

### Option A: Python `venv` + `pip` (Recommended)
```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### Option B: Conda Environment
```bash
conda env create -f environment.yml
conda activate ellipticpp-graph-mining
```

### Running the Full End-to-End Pipeline
Execute every stage—automated download, validation, Parquet preprocessing, multi-layer topology analysis, distributed Spark `GraphFrames` analytics, scalability benchmarks, multi-centrality & community detection, `DirectionalGraphSAGE` + heterogeneous GBDT training, and visualization generation—via a single command:

```bash
.venv/bin/python run_pipeline.py
```

Or run individual modular stages independently:
```bash
.venv/bin/python -m src.ingestion.download
.venv/bin/python -m src.ingestion.preprocess
.venv/bin/python -m src.graph_model.topology
.venv/bin/python -m src.distributed.spark_graphframes
.venv/bin/python -m src.distributed.scalability_benchmark
.venv/bin/python -m src.algorithms.centrality
.venv/bin/python -m src.algorithms.community
.venv/bin/python -m src.algorithms.fraud_ml_gnn
.venv/bin/python -m src.visualization.plots
.venv/bin/python -m src.visualization.build_notebook
.venv/bin/python -m src.visualization.generate_report
```

---

## 4. Key Deliverables
* **M2 Defense Presentations (14 Widescreen Slides + Speaker Notes):**
  * PowerPoint Deck: [`docs/EllipticPP_M2_Presentation.pptx`](docs/EllipticPP_M2_Presentation.pptx)
  * PDF Slide Deck: [`docs/EllipticPP_M2_Presentation.pdf`](docs/EllipticPP_M2_Presentation.pdf)
  * Interactive HTML5 Slide Deck: [`docs/EllipticPP_M2_Presentation.html`](docs/EllipticPP_M2_Presentation.html) *(offline-ready; `←`/`→` navigate, `N` speaker notes, `F` fullscreen, `Print` to PDF)*
  * Marp Markdown Slide Deck: [`docs/PRESENTATION_SLIDES.md`](docs/PRESENTATION_SLIDES.md)
* **Technical Report (`Aleksandr Barseghyan`):**
  * Typeset Academic PDF: [`M2_GM_MBD_AleksandrBarseghyan.pdf`](M2_GM_MBD_AleksandrBarseghyan.pdf) and [`docs/M2_GM_MBD_AleksandrBarseghyan.pdf`](docs/M2_GM_MBD_AleksandrBarseghyan.pdf)
  * Markdown & HTML Editions: [`docs/REPORT.md`](docs/REPORT.md) and [`docs/REPORT.html`](docs/REPORT.html)
* **Executed Narrative Notebook:** [`notebooks/01_ellipticpp_graph_mining_walkthrough.ipynb`](notebooks/01_ellipticpp_graph_mining_walkthrough.ipynb)
* **Static & Interactive Visualizations:** [`visualizations/`](visualizations/) (`01`–`07` 300-DPI PNG figures + `07_interactive_illicit_network.html` & `08_interactive_aml_benchmark_dashboard.html`)
* **Audited Quantitative Telemetry:** [`data/metrics/`](data/metrics/)
