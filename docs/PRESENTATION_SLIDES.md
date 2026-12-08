---
marp: true
theme: default
paginate: true
size: 16:9
---


---

<!-- Slide 1 -->
###### Master 2 (M2) Capstone Defense — Graph Mining and Models for Big Data
# Scalable Heterogeneous Graph Mining & Temporal Fraud Analytics on the Elliptic++ Bitcoin Network

**End-to-End Distributed Apache Spark GraphFrames, Multi-Resolution Community Ring Discovery & Inductive Directional GraphSAGE**

- **1,026,711** — Unified Vertices (Tx + Wallets)
- **4,332,940** — Directed Weighted Flows
- **49 Windows** — ~2-Year Blockchain Horizon
- **0.6678 PR-AUC** — 11.7x Lift Over Random Prior

<!--
Speaker Notes:
Welcome to our M2 capstone presentation on Scalable Heterogeneous Graph Mining and Temporal Fraud Analytics on the Elliptic++ Bitcoin Network. We architected an end-to-end distributed pipeline processing over 1.02 million vertices and 4.33 million directed edges across 49 blockchain time steps using Apache Spark 3.5 GraphFrames and PyTorch.
-->

---

<!-- Slide 2 -->
###### 1. Motivation & Research Problem
# Cryptocurrency Anti-Money Laundering (AML) in UTXO Blockchains

### Topological Obfuscation in Bitcoin UTXO Flows
- **Peeling Chains (Layering):** High-value illicit funds traverse hundreds of sequential 1-input, 2-output hops (d⁻=1, d⁺=2), peeling micro-payments while cycling change.
- **Smurfing Fan-In Hubs:** Fragmented darknet/ransomware proceeds converge onto consolidation bottlenecks (d⁻≥10, d⁺≤2) prior to fiat off-ramping.
- **Change-Address Recycling:** UTXO protocols return unspent balances to sender-controlled change wallets, generating 8,707 self-loops in actor space.
- **Adversarial Concept Drift:** Law-enforcement takedowns (e.g., AlphaBay shutdown at t=43) abruptly shift illicit prevalence and graph topologies.

### Core M2 Research Questions (RQ1–RQ4)
- **RQ1 — Graph Representation:** How does coupling Transactions and Wallets into a Heterogeneous Multigraph alter connectivity vs. homogeneous projections?
- **RQ2 — Big Data Scalability:** How does Apache Spark GraphFrames scale across data volume (25%–100%) and worker cores (1–8) vs. NetworkX and igraph?
- **RQ3 — Structural & Ring Mining:** Can centrality hierarchies (PageRank, k-Core, Betweenness) and Leiden/Louvain clustering isolate persistent laundering syndicates?
- **RQ4 — Temporal Graph ML:** Do Spark cross-layer wallet features + DirectionalGraphSAGE improve chronological illicit detection under t=43 concept drift?

<!--
Speaker Notes:
Unlike account-based banking, Bitcoin uses Unspent Transaction Outputs (UTXOs). Money launderers exploit this via peeling chains and smurfing hubs. Homogeneous transaction graphs lose actor continuity across time windows, motivating our four research questions spanning graph modeling, Spark scalability, community ring detection, and temporal Graph ML.
-->

---

<!-- Slide 3 -->
###### 2. Data Engineering & Hygiene
# Elliptic++ Dataset (1.50 GB) & Leakage-Free Preprocessing Pipeline

| Parquet Asset | Raw Records | Validated Unique | Features / Weights | Illicit / Licit / Unknown |
| --- | --- | --- | --- | --- |
| tx_nodes.parquet | 203,769 | 203,769 V | 182 float32 feats | 4,545 / 42,019 / 157,205 |
| wallet_nodes.parquet | 1,268,260 | 822,942 V | 55 actor feats | 14,266 / 251,088 / 557,588 |
| tx_edges.parquet | 234,355 | 234,355 E | BTC flow + Δt | 0 dangling | 0 self-loops |
| addr_edges.parquet | 2,868,964 | 2,784,344 E | Multiplicity (≤1,453) | 8,707 UTXO change loops |
| bipartite_addr_tx / tx_addr | 1,314,241 | 1,314,241 E | Input / Output UTXO | Bridges Wallets <-> Txs |
| Unified Hetero Graph | 4,417,560 | 1,026,711 V / 4.33M E | 4 typed relations | 18,811 / 293,107 / 714,793 |

- **Actor Snapshot Consolidation:** Deduplicated 1,268,260 (address, time_step) rows into 822,942 canonical wallets; 273,268 actors span multiple 2-week windows.
- **Strict Leakage-Free Imputation:** Flagged 965 transactions with missing upstream BTC/fee cells via has_missing_feat and imputed medians fit ONLY on t ≤ 34.
- **Columnar Parquet Lake:** Float32 downcasting + Snappy Parquet compression cuts storage by >70% and enables zero-copy Spark predicate pushdown.

<!--
Speaker Notes:
Our ingestion pipeline downloads and audits 7 raw CSV tables totaling 1.50 GB. Crucially, 1.27 million temporal wallet rows consolidate into 822,942 unique cryptographic addresses. Rather than dropping the 965 transactions with missing upstream inputs—which would break UTXO chains—we add missingness flags and fit median imputation strictly on training timesteps t <= 34.
-->

---

<!-- Slide 4 -->
###### 3. Graph Model Design & Justification
# Heterogeneous Attributed Temporal Directed Multigraph Schema

### Formal Graph Definition: G = (V_tx ∪ V_addr, E, X, W, τ)
- **Vertex Domain 1 — Transaction (203,769):** UTXO settlement events indexed by τ ∈ {1..49} with 93 local, 72 1-hop aggregate, and 17 explicit BTC/fee/fan-IO attributes.
- **Vertex Domain 2 — Wallet (822,942):** Persistent Bitcoin actors carrying 55 longitudinal features (btc_transacted_total, lifetime_in_blocks, fees_as_share_mean).
- **4 Directed Edge Relations (4,332,940):** TX_FLOW (Tx→Tx, 234K), FUNDS_INPUT (Wallet→Tx, 477K), FUNDS_OUTPUT (Tx→Wallet, 837K), ACTOR_TRANSFER (Wallet→Wallet, 2.78M).

### Architectural Justification for AML Forensics
- **Solves Snapshot Discontinuity:** Homogeneous Tx graphs lose actor identity when criminals hold UTXOs across >2-week window boundaries.
- **Preserves Mixing & Peeling Structure:** Pure wallet projections collapse multi-party CoinJoin transactions into cliques; bipartite bridges preserve exact UTXO fan-in/out.
- **Retains Unlabeled Topological Bridges:** 714,793 'Unknown' vertices remain in the graph so message passing and community clustering traverse Illicit → Unknown → Illicit paths.
- **Domain-Meaningful Self-Loops:** Retaining 8,707 wallet self-loops captures UTXO change-address reuse—a primary forensic signature in peeling chains.

<!--
Speaker Notes:
Why model Elliptic++ as a heterogeneous directed multigraph? Because pure transaction graphs sever actor identity across 2-week windows, while pure wallet graphs erase multi-input/multi-output transaction mixing structure. Keeping both vertex layers connected by bipartite funding and settlement edges—and retaining unlabeled Unknown nodes in the topology—preserves complete UTXO lineage.
-->

---

<!-- Slide 5 -->
###### 3.2 Structural Topology Discovery (RQ1)
# Phase Transition: From 49 Isolated Snapshots to 1 Unified Giant Component

![bg right:48% fit](../visualizations/01_degree_distributions_powerlaw.png)

| Topology Metric | Tx Graph (G_tx) | Wallet Graph (G_addr) | Unified Hetero (G_het) |
| --- | --- | --- | --- |
| Vertices |V| / Edges |E| | 203,769 / 234,355 | 822,942 / 2,784,344 | 1,026,711 / 4,332,940 |
| Weakly Connected Comp. | 49 (isolated windows) | 2 | 1 (fully unified) |
| Giant WCC Coverage | 3.87% (7,880 V) | 100.00% (822,935 V) | 100.00% (1,026,711 V) |
| Giant Strongly Conn. (SCC) | 1 (strictly DAG) | 17,773 V | 44,842 V |
| Exact Closed Triangles | 8,623 | 525,626 | 3,639,181 |
| Power-Law MLE α_in / k_max | 2.303 / 473 | 1.840 / 22,996 | 2.386 / 23,008 |
| Labeled Edge Homophily | 95.37% | 99.13% | 99.02% |

<!--
Speaker Notes:
This table proves our central modeling hypothesis. The homogeneous transaction graph splits into exactly 49 disconnected components—one per 2-week crawl window—with Giant WCC covering just 3.87% of nodes and zero cycles (Giant SCC = 1). Introducing Wallet actors fuses all 49 snapshots into ONE single Giant Component (100.00% reachability) with 3.64 million triangles and 99.02% edge homophily.
-->

---

<!-- Slide 6 -->
###### 4. Distributed Big Data Engineering
# Apache Spark 3.5 + GraphFrames Distributed Analytics Architecture

### Distributed Engineering & Systems Optimizations
- **Hash-Partitioned GraphFrame:** 16 vertex partitions & 32 src-keyed edge partitions over 1.03M vertices and 4.33M edges on OpenJDK 21.
- **62-Bit Integral ID Indexing:** Pre-hashing string IDs via non-negative xxhash64 bypasses GraphX string-to-long shuffle joins, cutting 10-iter PageRank from 60.5s to 35.1s.
- **Lineage Checkpointing for WCC:** Large-Star/Small-Star pointer jumping (checkpointInterval=1) truncates O(4^k) Catalyst self-join plans, verifying 49 WCCs vs. linear Pregel stall.
- **Native Spark Parquet Materialization:** Bypasses Java 21 Arrow DirectByteBuffer limits via zero-copy distributed Parquet writes.

### Distributed AML Workloads & Cross-Layer Fusion
- **Pregel Distributed PageRank:** 10 supersteps (α=0.15) over all 4.33M edges in 35.05s, ranking global exchange hubs & illicit consolidators.
- **Declarative Cypher Motif DSL:** g.find('(a)-[e1]->(b); (b)-[e2]->(c)') with (b.inDegree=1, b.outDegree=2) uncovers 42,034 peeling-chain steps (366 confirmed illicit) in 5.9s.
- **Distributed Triangle & LPA:** GraphFrames TriangleCount (3.0s) and 5-step Synchronous LPA (51,115 communities in 8.7s).
- **20 Leakage-Free Bipartite Features:** Aggregates sender/recipient Wallet PageRank, degrees, block lifetime & fee-share onto all 203,769 transactions without using wallet labels.

<!--
Speaker Notes:
On the systems engineering side, we encountered and solved three real distributed graph challenges in Spark 3.5 + GraphFrames: first, pre-hashing IDs to positive 62-bit Longs cut PageRank runtime nearly in half; second, Bitcoin peeling chains exceed 1,000 hops, causing linear Pregel WCC to flood the scheduler whereas GraphFrames' logarithmic Large-Star/Small-Star with checkpointInterval=1 converges cleanly; third, Spark SQL fuses 20 leakage-free wallet features onto every transaction.
-->

---

<!-- Slide 7 -->
###### 5.1 Computational Scalability Analysis (RQ2)
# Spark GraphFrames Volume Scaling, Strong Speedup & Engine Crossover

![w:880](../visualizations/03_spark_scalability_benchmarks.png)

| 280.1K E/s | 2.53x Speedup | 24.60s vs 16.05s | 8.72s (igraph) |
| --- | --- | --- | --- |
| Peak Spark PageRank Throughput (100% / 4.33M E) | Strong Scaling local[1] (39.6s) → local[4] (15.6s) | Pure-Python NetworkX vs Distributed Spark (8c) | Fastest Single-Host C CSR (RAM-Bounded) |

<!--
Speaker Notes:
Our three-axis scalability benchmark reveals clear systems trade-offs. Across 25% to 100% data subsets, Spark's edge throughput more than doubles from 114K to 280K edges/sec as fixed Catalyst scheduling overhead amortizes. Across 1 to 8 threads on our 8-thread host, strong scaling reaches 2.53x at 4 physical cores before SMT memory-bandwidth saturation. Spark beats single-threaded NetworkX (24.6s) and scales horizontally beyond single-host RAM where C-based igraph (8.7s) eventually hits memory walls.
-->

---

<!-- Slide 8 -->
###### 5.2 Structural & Centrality Analysis (RQ3a)
# Core-Periphery Hierarchy & Mann–Whitney U Asymmetry

![bg left:52% fit](../visualizations/04_centrality_and_kcore_structure.png)

### Key Statistical Findings (203.8K Txs & 822.9K Wallets)
- **Peripheral Chain Evasion:** Illicit transactions occupy significantly shallower k-core shells (mean 1.19 vs 1.41, p = 1.34e-119) and lower out-degree (0.74 vs 1.19, p = 1.44e-118).
- **Near-Zero Illicit Clustering:** Illicit local clustering (0.00036) is 23x lower than licit commerce (0.00832, p = 1.10e-31), confirming tree/peeling avoidance of dense hubs.
- **4-Hop Betweenness Chokepoints:** Top-percentile illicit bridge nodes exhibit high 4-hop directed betweenness, pinpointing cash-out aggregation bottlenecks.
- **Deep Wallet Degeneracy:** The 822.9K-node Wallet Actor Graph reaches a maximum k-core shell of k = 101 inside ultra-dense exchange/mixing cores.

<!--
Speaker Notes:
Evaluating 10 centrality and coreness metrics in 13.2 seconds across both layers uncovers highly significant Mann-Whitney U asymmetry. Legitimate exchanges and merchant processors form dense high-degree cores (up to k=101 in the wallet graph), whereas illicit actors deliberately route funds through k=1 and k=2 peripheral chains with 23x lower local clustering—except at high-betweenness consolidation chokepoints.
-->

---

<!-- Slide 9 -->
###### 5.3 Community Detection & Ring Discovery (RQ3b)
# Overcoming Modularity Resolution Limits to Isolate Laundering Rings

![bg right:48% fit](../visualizations/05_community_detection_and_rings.png)

| Algorithm (Tx Graph) | Clusters | Modularity Q | Conductance ↓ | Class Purity ↑ | Illicit Ring Recall |
| --- | --- | --- | --- | --- | --- |
| WCC Baseline | 49 | 0.9758 | 0.0000 | 90.24% | 0 rings (0.0%) |
| Louvain Modularity | 314 | 0.9795 | 0.0034 | 90.86% | 4 rings (4.8%) |
| Leiden (Modularity) | 398 | 0.9802 | 0.0036 | 91.09% | 7 rings (4.5%) |
| Leiden (CPM γ=0.005) | 11,155 | 0.8691 | 0.1305 | 96.20% | 83 rings (30.7%) |
| Asynchronous LPA | 14,195 | 0.8581 | 0.1412 | 96.59% | 62 rings (28.4%) |

<!--
Speaker Notes:
Comparing five community detection algorithms illustrates a crucial graph mining lesson: Louvain and Leiden Modularity achieve near-perfect modularity Q = 0.9802, yet Modularity's resolution limit merges micro-laundering chains into coarse temporal clusters (capturing <5% of illicit nodes in high-purity rings). Switching to Leiden Constant Potts Model (CPM) elevates class purity to 96.2% and captures 30.7% of all illicit transactions inside 83 high-concentration laundering rings!
-->

---

<!-- Slide 10 -->
###### 5.3b Forensic Subgraph Case Study
# Anatomy of a Heterogeneous Illicit Money-Laundering Subgraph

![bg left:52% fit](../visualizations/07_illicit_peeling_chain_subgraph.png)

### Multi-Layer Forensic Interpretation
- **2-Hop Ego Expansion:** Extracted around top 4-hop betweenness illicit bridge transactions across TX_FLOW, FUNDS_INPUT, and FUNDS_OUTPUT relations.
- **Diamonds vs. Circles:** Red diamonds (Illicit UTXO Transactions) alternate with red/gray circles (Persistent Wallet Actors), exposing cross-transaction actor reuse.
- **Unlabeled Conduit Discovery:** Gray 'Unknown' wallet circles sit directly between confirmed red illicit settlements—demonstrating why pruning unlabeled nodes breaks forensic paths.
- **Interactive HTML Explorer:** Investigators can inspect individual BTC volumes, timestamps, and degrees in visualizations/07_interactive_illicit_network.html.

<!--
Speaker Notes:
Here we visualize an actual heterogeneous ego-network around our highest-betweenness illicit bridge transactions. Notice how red transaction diamonds link through wallet circles—including currently unlabeled gray 'Unknown' wallets that act as direct conduits between confirmed illicit settlements. We also provide an interactive Plotly HTML explorer for forensic drill-down.
-->

---

<!-- Slide 11 -->
###### 5.4 Predictive Graph Machine Learning Methodology
# Chronological Split, Spectral Diffusion & Inductive DirectionalGraphSAGE

### Strict Chronological & Leakage-Free Protocol
- **Temporal Train Split (t = 1..34):** 29,894 labeled txs (11.58% illicit); all StandardScaler, median imputer & TruncatedSVD parameters fit EXCLUSIVELY here.
- **Temporal Validation Split (t = 35..39):** 5,486 labeled txs (8.15% illicit); used for GraphSAGE early stopping, F1 threshold calibration & ensemble blending.
- **Held-Out Future Test Split (t = 40..49):** 11,184 labeled txs (5.69% illicit base rate) + 35,463 unlabeled Unknown txs across the t=43 AlphaBay shutdown shock.
- **Evaluation Rigor:** PR-AUC & ROC-AUC with 500-sample 95% Bootstrap CIs, Illicit F1, Precision@100/500, and Pre/Post-t=43 drift slices.

### Progressive 7-Model Ablation & GNN Design
- **Baselines (Models 0–3):** Naive Prior, Cost-Sensitive L2 Logistic Regression, Local Tabular GBDT, and Random Forest (Local + 1-Hop Features).
- **Multi-Hop Spectral Diffusion (Model 4):** 32-D TruncatedSVD over 1-hop & 2-hop random-walk diffused features [P·X || P²·X] fused with regularized GBDT.
- **DirectionalGraphSAGE (Model 5, PyTorch):** 2-layer inductive GNN aggregating incoming funders (A_in) and outgoing recipients (A_out) separately with residual GELU/BN skips.
- **Spark-Hetero + GraphSAGE Hybrid (Model 6):** Integrates Tx features + Centralities + Leiden community sizes + 20 Spark cross-layer Wallet features + 64-D GraphSAGE embeddings.

<!--
Speaker Notes:
For supervised illicit detection, random splits severely overestimate performance via temporal leakage. We enforce the strict chronological split: training on t=1..34, validating on t=35..39, and testing on future windows t=40..49 where illicit rate drops from 11.58% down to 5.69%. Our PyTorch DirectionalGraphSAGE preserves directed capital flow by learning separate incoming and outgoing aggregators.
-->

---

<!-- Slide 12 -->
###### 5.4b Quantitative Fraud Detection Results (RQ4a)
# Model Ablation & Spark Cross-Layer Wallet Feature Attribution

![bg right:48% fit](../visualizations/06_fraud_ml_evaluation_and_graphsage.png)

| Model (Test t=40..49) | PR-AUC [95% CI] | ROC-AUC | Illicit F1 | Precision | P@100 / P@500 |
| --- | --- | --- | --- | --- | --- |
| 0. Naive Prior Baseline | 0.0595 [0.053, 0.068] | 0.5010 | 0.1073 | 0.0569 | 0.110 / 0.074 |
| 1. Logistic Regression (Local) | 0.2161 [0.195, 0.238] | 0.8285 | 0.4237 | 0.3321 | 0.060 / 0.266 |
| 2. GBDT (Local Tabular Only) | 0.6518 [0.618, 0.683] | 0.8684 | 0.6747 | 0.8284 | 1.000 / 0.736 |
| 3. Random Forest (Tx + 1-Hop) | 0.6644 [0.632, 0.695] | 0.8789 | 0.7224 | 0.9658 | 1.000 / 0.756 |
| 4. Spectral Diffusion + GBDT | 0.6678 [0.635, 0.698] | 0.8875 | 0.7062 | 0.9520 | 1.000 / 0.754 |
| 5. DirectionalGraphSAGE (GNN) | 0.5676 [0.533, 0.601] | 0.8793 | 0.5120 | 0.8333 | 0.980 / 0.618 |
| 6. Spark-Hetero + GNN Hybrid | 0.6356 [0.604, 0.667] | 0.8772 | 0.6108 | 0.9660 | 1.000 / 0.732 |

<!--
Speaker Notes:
Across held-out future windows t=40..49, Multi-Hop Spectral Diffusion + GBDT achieves our top global PR-AUC of 0.6678 (an 11.7x lift over the 5.7% base rate) and ROC-AUC of 0.8875, with 100% precision on the top 100 alerts! Random Forest achieves peak thresholded F1 (0.7224), while our Spark-Heterogeneous + GraphSAGE Hybrid attains 96.60% overall alert precision. Notice Panel C: all top 12 engineered graph predictors come from our distributed Spark cross-layer wallet feature fusion!
-->

---

<!-- Slide 13 -->
###### 5.4c Temporal Concept Drift & Forensic Triage (RQ4b)
# Impact of the t = 43 AlphaBay Darknet Shutdown & Unlabeled Lead Discovery

![w:880](../visualizations/02_temporal_aml_dynamics_and_drift.png)

| 0.875 → 0.034 | < 2.0% Illicit | 1,441 Leads | 100% P@100 |
| --- | --- | --- | --- |
| Pre-Shutdown (t=40..42) vs Post-AlphaBay (t≥43) F1 | Post-Shutdown Labeled Illicit Base Rate Collapse | High-Confidence Suspicious Txs Flagged (4.06% of Unknown) | Zero False Positives in Top-100 Priority Investigator Queue |

<!--
Speaker Notes:
Why shouldn't AML models rely on a single static test score? Slice-based temporal analysis exposes a dramatic regime shift at time step 43, when law enforcement seized the AlphaBay darknet marketplace. Prior to t=43 (t=40..42), our graph-enhanced models achieve 0.85 to 0.875 F1. After t=43, illicit share plunges below 2% and migrating actors alter mixing topologies, proving the need for rolling online recalibration. Scoring 35,463 unlabeled test transactions surfaces 1,441 high-confidence investigative leads.
-->

---

<!-- Slide 14 -->
###### 6. Conclusions, Limitations & Future Work
# Synthesis of Contributions & Production Roadmap

### Summary of M2 Scientific & Engineering Contributions
- **Heterogeneous Unification:** Proved empirically that bridging 203.8K Txs with 822.9K Wallets collapses 49 isolated islands into 1 Giant WCC (100%) with 3.64M triangles & 99.02% homophily.
- **Scalable Spark GraphFrames ETL:** Engineered 62-bit ID indexing, logarithmic Star-WCC checkpointing, 42,034 peeling-chain motif queries & 20 cross-layer features (280K edges/s, 2.53x speedup).
- **Multi-Method AML Synergy:** Combined Mann–Whitney core-periphery asymmetry, Leiden-CPM micro-ring clustering (96.2% purity), Spectral Diffusion (0.668 PR-AUC) & DirectionalGraphSAGE.
- **100% Reproducible Deliverable:** Modular type-hinted Python codebase, executed narrative Jupyter notebook, interactive HTML dashboards & single-command CLI (python run_pipeline.py).

### Methodological Limitations & Next Frontiers
- **Positive-Unlabeled (PU) Learning:** Unlabeled 'Unknown' nodes contain unannotated illicit traffic; PU risk estimators & Graph Contrastive Pretraining (GraphCL) can unlock all 1.03M nodes.
- **Continuous-Time Dynamic GNNs:** Discretized 2-week windows mask intra-block flash laundering; Temporal Graph Networks (TGN / TGAT) on exact block timestamps can capture sub-hour velocity.
- **End-to-End Heterogeneous GNNs:** Extending Spark bipartite fusion to mini-batch Heterogeneous Graph Transformers (HGT) across all 4.33M edges on multi-GPU clusters.
- **Adaptive Drift Recalibration:** Active-learning human-in-the-loop feedback on top-K alerts to track post-takedown darknet migration in real time.

<!--
Speaker Notes:
In conclusion, unifying persistent wallet actors with UTXO transaction flows transforms Bitcoin from 49 disconnected snapshots into a single rich heterogeneous multigraph. Coupled with distributed Spark GraphFrames feature engineering, Leiden-CPM ring discovery, and multi-hop diffusion / DirectionalGraphSAGE models, our system delivers an end-to-end blueprint for scalable financial forensics. Thank you—we welcome your questions!
-->
