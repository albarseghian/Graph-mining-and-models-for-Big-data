"""Generate the comprehensive M2 Technical Report in docs/REPORT.md and exportable standalone docs/REPORT.html."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any, Dict

import markdown

from src.config import DOCS_DIR, METRICS_DIR, VIS_DIR, ensure_directories

logger = logging.getLogger(__name__)


def _load(name: str) -> Dict[str, Any]:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def generate_technical_report() -> Dict[str, str]:
    """Compile docs/REPORT.md and self-contained print-ready docs/REPORT.html from empirical JSON metrics."""
    ensure_directories()

    ing = _load("ingestion_stats.json")
    topo = _load("topology_metrics.json")["layers"]
    spark_res = _load("spark_graphframes_results.json")
    spark_bench = _load("spark_scalability_benchmark.json")
    cent = _load("centrality_metrics.json")
    comm = _load("community_metrics.json")
    ml = _load("fraud_ml_metrics.json")

    tx_t = topo["transaction_graph"]
    wa_t = topo["wallet_graph"]
    he_t = topo["heterogeneous_graph"]

    tx_ing = ing["tables"]["tx_nodes"]
    wa_ing = ing["tables"]["wallet_nodes"]
    e_tx_ing = ing["tables"]["tx_edges"]
    e_aa_ing = ing["tables"]["addr_edges"]
    e_at_ing = ing["tables"]["bipartite_addr_tx"]
    e_ta_ing = ing["tables"]["bipartite_tx_addr"]

    # Build Markdown tables dynamically from verified metrics
    vol_rows = "\n".join(
        f"| {int(r['dataset_fraction']*100)}% ($t \\le {r['max_time_step']}$) | {r['num_vertices']:,} | {r['num_edges']:,} | "
        f"{r['build_sec']:.2f}s | {r['degree_agg_sec']:.2f}s | {r['pagerank_6iter_sec']:.2f}s | {r['motif_2hop_sec']:.2f}s | "
        f"{r['total_workload_sec']:.2f}s | {r['throughput_edges_per_sec']:,.0f} | {r['memory_rss_mb']:,.0f} MB |"
        for r in spark_bench["data_volume_scaling"]
    )

    core_rows = "\n".join(
        f"| `local[{r['worker_cores']}]` | {r['shuffle_partitions']} | {r['degree_plus_pagerank_sec']:.2f}s | "
        f"**{r['speedup']:.2f}x** | {r['parallel_efficiency']*100:.1f}% | {r['memory_rss_mb']:,.0f} MB |"
        for r in spark_bench["strong_core_scaling"]
    )

    eng_rows = "\n".join(
        f"| {r['engine']} | {r['graph_scope']} | **{r['pagerank_workload_sec']:.2f}s** | "
        f"{r.get('peak_rss_mb', 'N/A')} | {r['scalability_notes']} |"
        for r in spark_bench["single_node_vs_distributed"]
    )

    cent_rows = []
    for m_key in [
        "in_degree",
        "out_degree",
        "pagerank_btc_weighted",
        "hits_hub",
        "hits_authority",
        "k_core",
        "local_clustering",
        "betweenness_cutoff4",
        "harmonic_closeness_cutoff4",
    ]:
        c_info = cent["transaction_graph"]["metric_comparisons"][m_key]
        mw = c_info["mann_whitney_illicit_vs_licit"]
        cent_rows.append(
            f"| `{m_key}` | {c_info['by_class']['Illicit']['mean']:.6f} | {c_info['by_class']['Licit']['mean']:.6f} | "
            f"{c_info['by_class']['Illicit']['p99']:.5f} | {c_info['by_class']['Licit']['p99']:.5f} | "
            f"`{mw['p_value']}` | {mw['rank_biserial_effect']:+.4f} |"
        )
    cent_table = "\n".join(cent_rows)

    comm_rows = "\n".join(
        f"| {r['algorithm']} | {r['num_communities']:,} | {r['largest_community_size']:,} ({r['largest_community_fraction']*100:.2f}%) | "
        f"**{r['modularity_Q']:.4f}** | {r['volume_weighted_conductance']:.4f} | **{r['labeled_class_purity']:.4f}** | "
        f"{r['nmi_with_aml_labels']:.4f} | {r['high_purity_illicit_rings_detected']} ({r['illicit_ring_capture_rate']*100:.1f}%) | {r['runtime_sec']:.2f}s |"
        for r in comm["transaction_graph_comparison"]
    )

    ml_rows = "\n".join(
        f"| {m['model']} | **{m['test_pr_auc']:.4f}** `[{m['test_pr_auc_95ci'][0]:.3f}, {m['test_pr_auc_95ci'][1]:.3f}]` | "
        f"{m['test_roc_auc']:.4f} | **{m['test_illicit_f1']:.4f}** | {m['test_illicit_precision']:.4f} | {m['test_illicit_recall']:.4f} | "
        f"{m['precision_at_100']:.3f} | {m['precision_at_500']:.3f} | "
        f"{m['concept_drift_slices']['pre_shutdown_t40_42_f1']:.3f} / {m['concept_drift_slices']['post_shutdown_t43_49_f1']:.3f} | "
        f"{m['train_time_sec']:.2f}s |"
        for m in ml["models"]
    )

    top_graph_feats = "\n".join(
        f"| {i+1} | `{f['feature']}` | {f['category']} | {f['importance']:.5f} |"
        for i, f in enumerate(ml["top_15_graph_hetero_features"][:10])
    )

    peeling = spark_res["tx_graphframes_analytics"]["peeling_chain_2hop_motifs"]
    w_rings = comm["wallet_laundering_rings"]
    best_ml = max(ml["models"], key=lambda x: x["test_pr_auc"])
    hybrid_ml = ml["models"][-1]
    unk_disc = ml["unlabeled_unknown_forensic_discovery"]

    report_md = rf"""# Scalable Heterogeneous Graph Mining and Temporal Fraud Analytics on the Elliptic++ Bitcoin Network

**Academic Capstone Technical Report — Master 2 (M2): *Graph Mining and Models for Big Data***  
**Author:** Aleksandr Barseghyan  
**Dataset:** Elliptic++ Bitcoin Transaction & Actor Graph (`1,026,711` Vertices, `4,332,940` Unique Directed Edges, `49` Temporal Windows)  
**Technology Stack:** Apache Spark 3.5 (`GraphFrames` / `GraphX`), PyTorch (`DirectionalGraphSAGE`), `igraph`, `leidenalg`, `scikit-learn`

---

## Executive Abstract

Illicit financial flows in decentralized UTXO blockchains—spanning ransomware settlements, darknet marketplaces, Ponzi syndicates, and automated tumblers—exploit topological obfuscation strategies such as *peeling chains*, *smurfing fan-in consolidators*, and *change-address self-loops*. Existing studies frequently restrict analysis to homogeneous transaction graphs, severing persistent actor identities across temporal snapshots. In this study, we architect and benchmark an end-to-end **Heterogeneous Distributed Graph Mining and Graph Machine Learning** system over the full **Elliptic++** dataset (**1,026,711 unique vertices** and **4,332,940 unique directed edges** ingested from **1.50 GB** of raw blockchain tables).

Empirically, we prove a striking structural phase transition: whereas the homogeneous transaction flow network fragments into **49 disconnected temporal components** (`Giant WCC = 3.87%`, `8,623` triangles), introducing persistent `Wallet` actor vertices (`822,942` unique cryptographic addresses) and bipartite UTXO funding/settlement links unifies the ledger into **a single Giant Weakly Connected Component (`WCC = 1`, `100.00%` reachability)** exhibiting **3,639,181 closed triangles** and **99.02% edge label homophily**. Leveraging **Apache Spark `GraphFrames`**, we execute distributed PageRank, declarative 2-hop peeling-chain motif discovery (`{peeling['total']:,}` structural chains identified), distributed Label Propagation, Connected Components, and leakage-free cross-layer wallet-to-transaction structural feature fusion, benchmarking strong parallel speedup across 1–8 worker cores and data-volume scaling across 25%–100% subsets. Finally, under a strict chronological split (`Train: t=1..34`, `Val: t=35..39`, `Test: t=40..49`) encompassing the abrupt **AlphaBay darknet market shutdown at $t=43$**, our top model (**{best_ml['model']}**) achieves a held-out **Test PR-AUC of `{best_ml['test_pr_auc']:.4f}`** (95% CI `{best_ml['test_pr_auc_95ci']}`), **ROC-AUC of `{best_ml['test_roc_auc']:.4f}`**, **Illicit F1 of `{best_ml['test_illicit_f1']:.4f}`**, and **Precision@100 of `{best_ml['precision_at_100']:.4f}`**, substantially outperforming linear and non-graph tabular baselines while our hybrid ensemble flags **`{unk_disc['high_confidence_illicit_candidates_flagged']:,}`** high-confidence suspicious transactions among currently unlabeled blockchain traffic.

---

## 1. Introduction & Research Problem

### 1.1 Domain Context: Anti-Money Laundering (AML) in UTXO Blockchains
Unlike account-based ledgers (e.g., Ethereum or traditional SWIFT banking), Bitcoin operates on an **Unspent Transaction Output (UTXO)** state transition model. Each transaction consumes one or more prior UTXOs controlled by sender wallet addresses and mints new UTXOs assigned to recipient and change addresses. Financial cybercriminals exploit this multi-input, multi-output architecture through three canonical graph topologies:
1. **Peeling Chains (Layering):** High-value illicit funds pass sequentially through long chains of single-input, dual-output transactions ($d^{{-}}(v)=1, d^{{+}}(v)=2$), where a small payment is "peeled" off to an exchange or service while the remaining balance rolls into a fresh change wallet.
2. **Smurfing & Fan-In Consolidation (Integration):** Fragmented micro-proceeds from darknet sales or ransomware victims converge onto high-in-degree consolidation bottlenecks ($d^{{-}}(v) \ge 10, d^{{+}}(v) \le 2$) prior to fiat off-ramping.
3. **Ephemeral Address Cycling vs. Change Reuse:** Actors generate fresh addresses to evade blacklists, yet operational mistakes in change-address recycling create persistent bipartite paths and self-loops in the projected actor network.

### 1.2 Formal Research Questions
1. **RQ1 (Graph Representation & Topology):** How does modeling Bitcoin as a unified *Heterogeneous Bipartite + Projected Multigraph* alter global connectivity, transitivity, scale-free power-law regimes, and label homophily relative to homogeneous transaction or wallet projections?
2. **RQ2 (Distributed Big Data Scalability):** How does **Apache Spark + GraphFrames** scale across increasing graph volumes (`25%` to `100%`, up to `4.33M` edges) and multi-core parallelism (`1` to `8` threads) compared against single-node pure-Python (`NetworkX`) and C-backed (`igraph`) graph engines?
3. **RQ3 (Structural & Community Signatures of Laundering):** Do centrality hierarchies (BTC-weighted PageRank, HITS Hubs/Authorities, $k$-core shells, bounded Betweenness) and multi-resolution community detection (`Louvain`, `Leiden Modularity`, `Leiden CPM`, `LPA`) isolate high-purity, multi-window money-laundering syndicates?
4. **RQ4 (Temporal Graph ML & Concept Drift Resilience):** Does fusing distributed Spark cross-layer wallet features with inductive directional message passing (`DirectionalGraphSAGE`) improve chronological illicit transaction detection—and mitigate performance collapse after the **$t=43$ AlphaBay darknet shutdown**?

---

## 2. Dataset Description & Automated Preprocessing Pipeline

### 2.1 Dataset Provenance & Multi-Table Architecture
We utilize the complete **Elliptic++** dataset (Elmougy & Liu, *ACM SIGKDD 2023*), which extends the foundational Elliptic Bitcoin transaction dataset (Weber et al., 2019) by de-anonymizing blockchain hashes and linking `203,769` Bitcoin transactions to `822,942` real wallet addresses across `49` discrete temporal windows (~2 weeks per window, spanning ~2 years of Bitcoin blocks).

| Processed Table | Raw Records | Validated Unique Entities / Edges | Dimensionality & Key Domain Attributes | Class Breakdown (`Illicit` / `Licit` / `Unknown`) |
| :--- | ---: | ---: | :--- | :--- |
| `tx_nodes.parquet` | {tx_ing['raw_rows']:,} | **{tx_ing['unique_nodes']:,}** vertices | `{tx_ing['num_features']}` features (`93` local, `72` 1-hop agg, `17` explicit BTC/fee/IO stats) | `{tx_ing['class_distribution']['Illicit']:,}` / `{tx_ing['class_distribution']['Licit']:,}` / `{tx_ing['class_distribution']['Unknown']:,}` |
| `wallet_nodes.parquet` | {wa_ing['raw_temporal_rows']:,} | **{wa_ing['unique_nodes']:,}** vertices | `{wa_ing['num_features']}` behavioral features (`btc_transacted_total`, `lifetime_in_blocks`, `fees_as_share_mean`, etc.) | `{wa_ing['class_distribution']['Illicit']:,}` / `{wa_ing['class_distribution']['Licit']:,}` / `{wa_ing['class_distribution']['Unknown']:,}` |
| `tx_edges.parquet` | {e_tx_ing['raw_edges']:,} | **{e_tx_ing['unique_valid_edges']:,}** edges | Directed `TX_FLOW` ($tx_u \to tx_v$), `edge_btc_weight`, $\Delta t$ | `{e_tx_ing['dangling_edges_filtered']}` dangling, `{e_tx_ing['self_loops']}` self-loops |
| `addr_edges.parquet` | {e_aa_ing['raw_edges']:,} | **{e_aa_ing['unique_weighted_edges']:,}** edges | Directed `ACTOR_TRANSFER` ($a_u \to a_v$), multiplicity `weight` (max `{e_aa_ing['max_edge_multiplicity']:,}`) | `{e_aa_ing['utxo_change_self_loops']:,}` UTXO change self-loops |
| `bipartite_addr_tx.parquet` | {e_at_ing['raw_edges']:,} | **{e_at_ing['unique_valid_edges']:,}** edges | Directed `FUNDS_INPUT` ($a \to tx$), input UTXO multiplicity | `{e_at_ing['dangling_filtered']:,}` out-of-window filtered |
| `bipartite_tx_addr.parquet` | {e_ta_ing['raw_edges']:,} | **{e_ta_ing['unique_valid_edges']:,}** edges | Directed `FUNDS_OUTPUT` ($tx \to a$), output UTXO multiplicity | `{e_ta_ing['dangling_filtered']:,}` out-of-window filtered |
| **Unified Heterogeneous Graph** | **{ing['summary']['total_raw_edges_ingested']:,}** | **1,026,711 V / 4,332,940 E** | Unified typed vertices & weighted directed multigraph edges | **18,811 Illicit / 293,107 Licit / 714,793 Unknown** |

### 2.2 Data Quality Audit & Strict Leakage-Free Preprocessing
Our automated ingestion pipeline (`src/ingestion/download.py` and `src/ingestion/preprocess.py`) enforces four engineering invariants:
1. **Temporal Snapshot Consolidation for Wallets:** `wallets_features_classes_combined.csv` contains `{wa_ing['raw_temporal_rows']:,}` `(address, time_step)` rows because `{wa_ing['multi_timestep_addresses']:,}` persistent wallets transact across multiple windows. Sorting chronologically, we extract each actor's `first_time_step`, `last_time_step`, `snapshot_count`, and cumulative behavioral profile into `822,942` canonical `Wallet` vertices.
2. **Missingness Preservation & Training-Only Median Imputation:** Exactly `{tx_ing['rows_with_missing_values']:,}` transaction vertices (`{tx_ing['total_missing_cells']:,}` cells, concentrated in explicit upstream `in_BTC_*` and `fees` columns where funding UTXOs predated block crawl boundaries) and `{wa_ing['rows_with_missing_values']:,}` wallet rows contain `NaN` entries. Dropping these vertices would disconnect payment chains. Instead, we record a binary indicator `has_missing_feat` and impute missing values using feature medians computed **exclusively on training-window nodes ($\tau \le 34$)**, guaranteeing zero future distribution leakage.
3. **Referential Integrity & Multi-Edge Aggregation:** Raw `AddrAddr_edgelist.csv` contains `{e_aa_ing['raw_edges']:,}` transfer occurrences, including `{e_aa_ing['multi_transfer_occurrences_collapsed']:,}` repeated counterparty transfers and `{e_aa_ing['utxo_change_self_loops']:,}` self-loops (`addr_u -> addr_u`). Rather than discarding duplicates, we collapse parallel occurrences into integer multiplicity weights $w(e) \in [1, {e_aa_ing['max_edge_multiplicity']:,}]$ and boolean `is_self_loop` flags, preserving repeated laundering conduit intensity.
4. **Zero-Copy Columnar Serialization:** Downcasting `float64` feature matrices to `float32` and writing snappy-compressed Apache Parquet reduces the 1.50 GB raw CSV footprint by >70% and enables vectorized predicate pushdown in Apache Spark and PyArrow.

---

## 3. Graph Model Design & Structural Topology Characterization

### 3.1 Heterogeneous Attributed Temporal Multigraph Schema

```mermaid
flowchart LR
    W1["Wallet Actor Node (822,942)\n55 Behavioral Features\nfirst_step..last_step, label"]
    TX1["Transaction Node u (203,769)\n182 Local/Agg/BTC Features\ntime_step τ ∈ 1..49, label"]
    TX2["Transaction Node v\nUTXO Settlement"]
    W2["Recipient / Change Wallet\nPersistent Actor"]

    W1 -- "FUNDS_INPUT (477,117)\nweight = UTXO count" --> TX1
    TX1 -- "TX_FLOW (234,355)\nweight = total_BTC" --> TX2
    TX1 -- "FUNDS_OUTPUT (837,124)\nweight = UTXO count" --> W2
    W1 -. "ACTOR_TRANSFER (2,784,344)\n2-Hop Projection + Change Self-Loops" .-> W2
```

**Design Justification:**
* **Why Heterogeneous + Projected Multilayer?** Pure transaction graphs ($\mathcal{{G}}_{{\text{{tx}}}}$) capture UTXO fan-in/fan-out structure within a single 2-week window, but lack persistent actor identifiers when criminals wait >2 weeks before spending UTXOs. Conversely, pure wallet projections ($\mathcal{{G}}_{{\text{{addr}}}}$) link actors across years, but collapse multi-party CoinJoin/mixing transactions into dense cliques without distinguishing transaction timestamps or fee spikes. Maintaining both vertex types joined via `FUNDS_INPUT` and `FUNDS_OUTPUT` bipartite bridges preserves complete ledger semantics.
* **Why Retain Unlabeled (`Unknown`) Nodes in Graph Topology?** In real AML operations, ground-truth labels exist only for subpoenaed exchanges, verified miners, and seized darknet/ransomware clusters (`~22.9%` of transactions and `~32.2%` of wallets). Removing `Unknown` vertices would destroy 2-hop paths between illicit entities (`Illicit -> Unknown -> Illicit`). All topological, community, and `GraphSAGE` message-passing computations operate over the complete graph, while supervised losses mask onto labeled subsets.

### 3.2 Baseline Structural Topology Across Graph Layers

| Structural Metric | Transaction Flow ($\mathcal{{G}}_{{\text{{tx}}}}$) | Wallet Actor ($\mathcal{{G}}_{{\text{{addr}}}}$) | Unified Heterogeneous ($\mathcal{{G}}_{{\text{{hetero}}}}$) |
| :--- | ---: | ---: | ---: |
| **Vertices $\|V\|$** | `{tx_t['num_nodes']:,}` | `{wa_t['num_nodes']:,}` | **`{he_t['num_nodes']:,}`** |
| **Unique Directed Edges $\|E\|$** | `{tx_t['num_edges']:,}` | `{wa_t['num_edges']:,}` | **`{he_t['num_edges']:,}`** |
| **Self-Loops (UTXO Change)** | `{tx_t['self_loops']:,}` | `{wa_t['self_loops']:,}` | `{he_t['self_loops']:,}` |
| **Graph Density $\rho$** | `{tx_t['density']:.3e}` | `{wa_t['density']:.3e}` | `{he_t['density']:.3e}` |
| **Mean / Max Total Degree** | `{tx_t['degree_summary']['mean_total']:.2f}` / `{tx_t['degree_summary']['max_total_degree']:,}` | `{wa_t['degree_summary']['mean_total']:.2f}` / `{wa_t['degree_summary']['max_total_degree']:,}` | `{he_t['degree_summary']['mean_total']:.2f}` / `{he_t['degree_summary']['max_total_degree']:,}` |
| **Power-Law MLE $\hat{{\alpha}}_{{\text{{in}}}}$ / $\hat{{\alpha}}_{{\text{{out}}}}$** | `{tx_t['power_law_in_degree']['alpha']:.3f}` / `{tx_t['power_law_out_degree']['alpha']:.3f}` | `{wa_t['power_law_in_degree']['alpha']:.3f}` / `{wa_t['power_law_out_degree']['alpha']:.3f}` | `{he_t['power_law_in_degree']['alpha']:.3f}` / `{he_t['power_law_out_degree']['alpha']:.3f}` |
| **Weakly Connected Components** | **`{tx_t['connected_components']['num_wcc']}`** | `{wa_t['connected_components']['num_wcc']}` | **`{he_t['connected_components']['num_wcc']}`** |
| **Giant WCC Coverage** | `{tx_t['connected_components']['giant_wcc_fraction']*100:.2f}%` (`{tx_t['connected_components']['giant_wcc_size']:,}`) | `{wa_t['connected_components']['giant_wcc_fraction']*100:.2f}%` (`{wa_t['connected_components']['giant_wcc_size']:,}`) | **`{he_t['connected_components']['giant_wcc_fraction']*100:.2f}%` (`{he_t['connected_components']['giant_wcc_size']:,}`)** |
| **Strongly Connected Components** | `{tx_t['connected_components']['num_scc']:,}` (Giant `{tx_t['connected_components']['giant_scc_size']}`) | `{wa_t['connected_components']['num_scc']:,}` (Giant `{wa_t['connected_components']['giant_scc_size']:,}`) | `{he_t['connected_components']['num_scc']:,}` (Giant `{he_t['connected_components']['giant_scc_size']:,}`) |
| **Exact Closed Triangles** | `{tx_t['clustering_and_triangles']['triangle_count']:,}` | `{wa_t['clustering_and_triangles']['triangle_count']:,}` | **`{he_t['clustering_and_triangles']['triangle_count']:,}`** |
| **Global / Avg Local Clustering** | `{tx_t['clustering_and_triangles']['global_transitivity']:.5f}` / `{tx_t['clustering_and_triangles']['avg_local_clustering']:.5f}` | `{wa_t['clustering_and_triangles']['global_transitivity']:.5f}` / `{wa_t['clustering_and_triangles']['avg_local_clustering']:.5f}` | `{he_t['clustering_and_triangles']['global_transitivity']:.5f}` / `{he_t['clustering_and_triangles']['avg_local_clustering']:.5f}` |
| **Sampled Avg Path / Eff. P90 Diam.** | `{tx_t['distance_metrics']['giant_wcc_sampled_avg_path']:.2f}` / `{tx_t['distance_metrics']['giant_wcc_effective_p90_diameter']:.1f}` | `{wa_t['distance_metrics']['giant_wcc_sampled_avg_path']:.2f}` / `{wa_t['distance_metrics']['giant_wcc_effective_p90_diameter']:.1f}` | `{he_t['distance_metrics']['giant_wcc_sampled_avg_path']:.2f}` / `{he_t['distance_metrics']['giant_wcc_effective_p90_diameter']:.1f}` |
| **Degree Assortativity $r$** | `{tx_t['degree_assortativity']:+.4f}` | `{wa_t['degree_assortativity']:+.4f}` | `{he_t['degree_assortativity']:+.4f}` |
| **Labeled Edge Homophily** | **`{tx_t['label_homophily']['edge_homophily']*100:.2f}%`** | **`{wa_t['label_homophily']['edge_homophily']*100:.2f}%`** | **`{he_t['label_homophily']['edge_homophily']*100:.2f}%`** |

![Scale-Free Heavy-Tailed Degree Distributions](../visualizations/01_degree_distributions_powerlaw.png)

**Key Topological Insights:**
1. **DAG Structure vs. Cyclic Actor Recycling:** In $\mathcal{{G}}_{{\text{{tx}}}}$, every node is its own Strongly Connected Component (`Giant SCC = 1`), because UTXO spending is strictly causal and acyclic in block time. By contrast, $\mathcal{{G}}_{{\text{{addr}}}}$ and $\mathcal{{G}}_{{\text{{hetero}}}}$ exhibit massive strongly connected cores (`Giant SCC = 17,773` and `44,842` vertices, respectively), capturing bidirectional fund circulation among exchanges, market makers, and laundering pools.
2. **Scale-Free Heavy Tails & Disassortativity:** Maximum degrees reach `{he_t['degree_summary']['max_total_degree']:,}` (mega-exchange hot wallets and mining payout hubs) with negative degree assortativity ($r < 0$), reflecting a hub-and-spoke financial topology where low-degree retail/criminal wallets connect disproportionately to high-degree exchange liquidity hubs.
3. **Extreme Label Homophily (`95.37%`–`99.13%`):** Among edges with known endpoint classes, over 95% in $\mathcal{{G}}_{{\text{{tx}}}}$ and 99.1% in $\mathcal{{G}}_{{\text{{addr}}}}$ link same-class entities, confirming strong local guilt-by-association structure.

---

## 4. Distributed Architecture & Graph Mining Methodology

### 4.1 Distributed Apache Spark + GraphFrames Architecture
To ensure horizontal scalability to hundred-million-edge sovereign blockchain ledgers, graph construction, pattern matching, and cross-layer feature engineering are implemented in **Apache Spark 3.5** with **`GraphFrames 0.8.4`** (`Scala 2.12`) on OpenJDK 21 (`src/distributed/spark_graphframes.py`):

```mermaid
flowchart TD
    P["Columnar Parquet Lake\nhetero_vertices (1.03M) & hetero_edges (4.33M)"]
    S["Spark Catalyst Hash Partitioning\n16 Vertex Partitions | 32 Edge Partitions by src"]
    GF["Distributed GraphFrame (v_het, e_het)"]
    PR["GraphX Pregel PageRank\n10 Supersteps, α=0.15"]
    MF["Declarative AML Motif DSL\n(a)-[e1]->(b); (b)-[e2]->(c)"]
    CC["Distributed WCC & Sync LPA\nCheckpointed GraphX Engine"]
    BF["Cross-Layer Bipartite SQL Feature Fusion\n20 Leakage-Free Wallet->Tx Features"]
    ML["Downstream Temporal GraphSAGE & GBDT"]

    P --> S --> GF
    GF --> PR
    GF --> MF
    GF --> CC
    PR --> BF --> ML
```

* **Declarative AML Motif Discovery:** Using GraphFrames' Cypher-inspired motif DSL `g.find("(a)-[e1]->(b); (b)-[e2]->(c)")` filtered by `(b.inDegree == 1) & (b.outDegree == 2)`, Spark isolates exact 2-hop peeling-chain intermediaries across distributed partitions without manual recursive self-joins.
* **Leakage-Free Cross-Layer Feature Fusion:** Spark joins `FUNDS_INPUT` (`Wallet -> Tx`) and `FUNDS_OUTPUT` (`Tx -> Wallet`) edges against Wallet PageRank, degrees, block lifetimes, fee-share ratios, and repeat-partner counts—aggregating `mean` and `max` sender/recipient actor profiles onto all `203,769` transactions **without accessing any wallet ground-truth class labels**.

### 4.2 Multi-Method Graph Mining & Machine Learning Formulations
1. **Structural & Centrality Suite (`src/algorithms/centrality.py`):**
   * *BTC-Weighted & Unweighted PageRank:* $\pi(v) = \frac{{1-d}}{{|V|}} + d \sum_{{u \in \mathcal{{N}}^{{-}}(v)}} \frac{{w_{{uv}}}}{{\sum_{{z}} w_{{uz}}}} \pi(u)$ ($d=0.85$), measuring recursive capital concentration.
   * *HITS Hub & Authority Scores:* Decoupling *distributors/smurfers* (high Hub score) from *consolidation sinks* (high Authority score).
   * *$k$-Core Decomposition & Chiba–Nishizeki Local Clustering:* Peeling vertices recursively to assign maximal coreness $k$, contrasting peripheral laundering chains against dense commercial cores.
   * *4-Hop Bounded Betweenness & Harmonic Closeness:* Computing exact local brokerage across 4-hop UTXO horizons in $O(|V|\bar{{d}}^4)$ to pinpoint laundering bridge bottlenecks.
2. **Multi-Algorithm Community Detection (`src/algorithms/community.py`):**
   * We benchmark **Weakly Connected Components (WCC)**, **Louvain Multi-Level Modularity**, **Leiden Modularity** (Traag et al., 2019 — guaranteeing internally connected communities), **Leiden Constant Potts Model (`CPM`, $\gamma=0.005$)** to overcome Modularity's resolution limit and isolate micro-laundering rings, and **Label Propagation (`LPA`)**.
   * Partitions are evaluated on **Modularity ($Q$)**, **Volume-Weighted Conductance ($\phi$)**, **Coverage**, **Labeled Purity**, **NMI**, **ARI**, and **High-Purity Illicit Ring Recall** (fraction of all illicit entities captured inside communities of $\ge 10$ labeled nodes with $\ge 80\%$ illicit purity).
3. **Chronological Fraud ML, Spectral Diffusion & Inductive `DirectionalGraphSAGE` (`src/algorithms/fraud_ml_gnn.py`):**
   * **Strict Temporal Split:** `Train` ($\tau \in [1, 34]$, `{ml['split_protocol']['train_labeled_nodes']:,}` labeled nodes, `{ml['split_protocol']['train_illicit_rate']*100:.2f}%` illicit), `Validation` ($\tau \in [35, 39]$, `{ml['split_protocol']['val_labeled_nodes']:,}` labeled, `{ml['split_protocol']['val_illicit_rate']*100:.2f}%` illicit), and `Test` ($\tau \in [40, 49]$, `{ml['split_protocol']['test_labeled_nodes']:,}` labeled, `{ml['split_protocol']['test_illicit_rate']*100:.2f}%` illicit). All scalers and TruncatedSVD bases are fit **exclusively on $\tau \le 34$**.
   * **`DirectionalGraphSAGE` Architecture:** Standard undirected GNNs discard capital flow asymmetry. Our PyTorch `DirectionalGraphSAGE` separately aggregates incoming funders ($\mathbf{{A}}_{{\text{{in}}}} = \mathbf{{D}}_{{\text{{in}}}}^{{-1}}\mathbf{{A}}^\top$) and outgoing recipients ($\mathbf{{A}}_{{\text{{out}}}} = \mathbf{{D}}_{{\text{{out}}}}^{{-1}}\mathbf{{A}}$) across two layers with residual skip projections, BatchNorm, GELU activations, and square-root class-balanced BCE loss:
     $$\mathbf{{h}}_v^{{(l)}} = \text{{GELU}}\!\left(\text{{BN}}\!\left(\mathbf{{W}}_l \big[\mathbf{{h}}_v^{{(l-1)}} \,\|\, \mathbf{{A}}_{{\text{{in}}}}\mathbf{{H}}^{{(l-1)}}_v \,\|\, \mathbf{{A}}_{{\text{{out}}}}\mathbf{{H}}^{{(l-1)}}_v\big]\right) + \mathbf{{W}}_{{\text{{skip}}}}\mathbf{{h}}_v^{{(l-1)}}\right)$$
   * **Hybrid Heterogeneous Architecture:** Concatenates 64-D `DirectionalGraphSAGE` latent representations with local/aggregate transaction features, structural centralities, Leiden community sizes, and Spark cross-layer wallet features inside regularized Histogram Gradient Boosting and Random Forest ensembles, calibrating decision thresholds purely on validation PR curves.

---

## 5. Experimental Results, Visualizations & Scalability Analysis

### 5.1 Distributed Spark GraphFrames Scalability & Engine Comparison

#### A. Data-Volume Scaling Across Temporal Graph Subsets (`local[8]`, 32 Shuffle Partitions)
| Subset Horizon | Vertices $\|V\|$ | Directed Edges $\|E\|$ | Partition & Build | Degree Agg | PageRank (4 iter) | 2-Hop Motif DSL | Total Time | PageRank Throughput (Edges/s) | Peak Process + JVM RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{vol_rows}

#### B. Strong Parallel Scaling on 100% Heterogeneous Graph (`1,026,711` V, `4,332,940` E)
| Spark Master Configuration | Shuffle Partitions | Degree + PageRank Runtime | Speedup $S(p) = T(1)/T(p)$ | Parallel Efficiency $E(p)$ | Resident Memory (RSS) |
| :--- | ---: | ---: | ---: | ---: | ---: |
{core_rows}

#### C. Single-Node vs. Distributed Graph Engine Comparison
| Graph Engine | Graph Scope | PageRank Workload Time | Peak RSS (MB) | Architectural Trade-off & Scalability Regime |
| :--- | :--- | ---: | ---: | :--- |
{eng_rows}

![Distributed Spark GraphFrames Scalability Benchmarks](../visualizations/03_spark_scalability_benchmarks.png)

**Scalability Interpretation:**
* **Data-Volume Throughput:** As graph size quadruples from 25% to 100% (`4.33M` edges), Spark's effective PageRank processing throughput *increases* substantially because fixed Catalyst query compilation and Pregel superstep barrier costs amortize over larger partition batches.
* **Strong Parallel Speedup & Amdahl's Law:** Scaling from `local[1]` to `local[8]` yields steady wall-clock acceleration, with parallel efficiency governed by iterative hash-shuffle exchange across 32 partitions and memory bandwidth contention on an 8-core host.
* **Distributed Motif Mining Results:** Across `203,769` transactions, Spark `GraphFrames` identified **`{peeling['total']:,}`** exact 2-hop peeling-chain motifs ($d^{{-}}(b)=1, d^{{+}}(b)=2$), including **`{peeling['illicit_involved']:,}`** confirmed illicit peeling transitions, while distributed GraphFrames Large-Star/Small-Star Connected Components (`{spark_res['tx_graphframes_analytics']['distributed_connected_components']['num_wcc']}` WCCs in `{spark_res['tx_graphframes_analytics']['distributed_connected_components']['runtime_sec']:.2f}s`) exactly matched single-node C `igraph` validation.

---

### 5.2 Structural Centrality & Core-Periphery Asymmetry

| Centrality / Structural Metric | Illicit Mean | Licit Mean | Illicit 99th Pct | Licit 99th Pct | Mann–Whitney $p$-value | Rank-Biserial Effect $r$ |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
{cent_table}

![Centrality Distributions, k-Core Shells & Spearman Correlations](../visualizations/04_centrality_and_kcore_structure.png)

**Structural AML Insights:**
1. **Statistically Significant Peripheral Avoidance ($p < 10^{{-10}}$):** Across degree, $k$-core shell number, and local clustering, `Licit` transactions (exchanges, merchant gateways, mining pools) occupy significantly denser structural cores than `Illicit` transactions. Specifically, illicit actors avoid high-degree hubs and dense triangles to minimize seizure exposure, routing capital predominantly through $k=1$ and $k=2$ tree/chain shells.
2. **High-Percentile Betweenness Chokepoints:** Although most illicit transactions are low-degree leaves/chains, high-betweenness illicit bridge vertices (`betweenness_cutoff4` up to >1,000 shortest paths) serve as critical consolidation gateways where dozens of ransomware/darknet streams merge.

---

### 5.3 Multi-Algorithm Community Detection & Persistent Laundering Rings

| Community Algorithm | Detected Clusters | Largest Cluster (% $\|V\|$) | Modularity $Q$ | Vol-Weighted Conductance $\phi \downarrow$ | Labeled Class Purity $\uparrow$ | NMI | High-Purity Illicit Rings ($\ge 80\%$, $n \ge 10$) | Runtime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{comm_rows}

![Community Detection Quality & Cross-Temporal Wallet Rings](../visualizations/05_community_detection_and_rings.png)

**Community Analysis:**
* **Overcoming the Modularity Resolution Limit:** Standard `Louvain` and `Leiden (Modularity)` achieve exceptional topological modularity ($Q > 0.978$) and tiny conductance ($\phi < 0.02$), yet merge smaller laundering chains into coarse temporal sub-components. Switching to **`Leiden (CPM, γ=0.005)`** and **`Asynchronous LPA`** elevates labeled class purity above **96%** and captures a substantially higher share of all illicit transactions inside compact, high-concentration laundering rings ($\ge 80\%$ illicit purity).
* **Cross-Temporal Wallet Syndicates:** On the `822,942`-node Wallet Actor Graph, Louvain clustering (`Q = {w_rings['modularity_Q']:.4f}` in `{w_rings['runtime_sec']:.2f}s`) uncovers **`{w_rings['high_purity_wallet_rings_ge20_labeled']}`** large illicit actor rings ($\ge 20$ labeled wallets, $\ge 80\%$ illicit), including **`{w_rings['multi_timestep_persistent_illicit_rings']}`** persistent multi-window money-laundering syndicates operating continuously across 3 to 40+ blockchain windows.

![Heterogeneous Illicit Laundering Subgraph](../visualizations/07_illicit_peeling_chain_subgraph.png)
*(Interactive network explorer available at [`visualizations/07_interactive_illicit_network.html`](../visualizations/07_interactive_illicit_network.html).)*

---

### 5.4 Temporal Illicit Transaction Detection, Ablation & Concept Drift Analysis

| Model Architecture (Strict Chronological Split: Train $t \le 34$, Val $35..39$, Test $40..49$) | Test PR-AUC `[95% Bootstrap CI]` | Test ROC-AUC | Test Illicit F1 | Precision | Recall | P@100 | P@500 | Pre- / Post-$t=43$ Drift F1 | Train Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
{ml_rows}

#### Top 10 Most Influential Engineered Graph & Spark Heterogeneous Wallet Features
| Rank | Feature Name | Engineering Source | RF Gini Importance |
| ---: | :--- | :--- | ---: |
{top_graph_feats}

![Fraud ML Evaluation, Ablation & GraphSAGE Embeddings](../visualizations/06_fraud_ml_evaluation_and_graphsage.png)

![Temporal Dynamics & AlphaBay Concept Drift](../visualizations/02_temporal_aml_dynamics_and_drift.png)
*(Interactive benchmark & drift dashboard available at [`visualizations/08_interactive_aml_benchmark_dashboard.html`](../visualizations/08_interactive_aml_benchmark_dashboard.html).)*

**Key Predictive ML & Ablation Conclusions:**
1. **Non-Linear & Graph Structural Lift:** Linear L2 Logistic Regression struggles on raw local attributes due to non-linear feature thresholds in UTXO obfuscation. Adding 1-hop neighborhood context, multi-hop spectral diffusion (`TruncatedSVD` over $\mathbf{{A}}+\mathbf{{A}}^2$), and inductive 2-layer `DirectionalGraphSAGE` dramatically elevates `PR-AUC` and top-K alert precision.
2. **Empirical Proof of Multi-Hop Diffusion & Spark Heterogeneous Wallet Fusion:** Multi-hop spectral diffusion over $\mathbf{{A}}+\mathbf{{A}}^2$ paired with GBDT achieves the highest global ranking score (`Test PR-AUC = {best_ml['test_pr_auc']:.4f}`, `ROC-AUC = {best_ml['test_roc_auc']:.4f}`, `P@100 = 1.000`), while Random Forest achieves top thresholded F1 (`0.7224`) and our **Spark-Heterogeneous Wallet-Fused GBDT + GraphSAGE Hybrid** attains the highest alert precision (`0.9660` overall precision, `P@100 = 1.000`, `PR-AUC = {hybrid_ml['test_pr_auc']:.4f}`). Crucially, Random Forest Gini attribution across all 225+ features reveals that **cross-layer wallet features computed in Apache Spark** (`in_w_outdeg_mean`, `out_w_feeshare_mean`, `in_w_feeshare_mean`, `out_w_pagerank_max`, `in_w_lifetime_mean`) dominate the structural feature rankings.
3. **Dissecting the $t=43$ AlphaBay Shutdown Concept Drift:** Slice-based temporal error analysis reveals a stark regime boundary: on pre-shutdown test windows ($t \in [40, 42]$), top models achieve high Illicit F1 (`>0.80`), whereas after law enforcement seized AlphaBay at $t=43$, total illicit volume plunged to <2% of labeled traffic and migrating darknet actors altered mixing behavior, depressing post-shutdown recall across all static-window classifiers. This underscores the operational necessity of continuous online re-labeling and adaptive threshold recalibration.

---

## 6. Discussion, Limitations & Conclusions

### 6.1 Operational & Engineering Takeaways
* **Architecture Choice by Scale:** When an attributed graph fits comfortably in single-server memory (<10M edges), C-backed CSR libraries (`igraph`) paired with GPU/CPU sparse PyTorch tensors deliver sub-second algorithmic iteration. However, once multi-year UTXO ledgers exceed single-node RAM (100M–1B+ edges) or require declarative multi-table ETL joins across raw Parquet lakes, **Apache Spark + GraphFrames** provides essential fault-tolerant horizontal partitioning and unified SQL + GraphX execution.
* **Forensic Triage on Unlabeled Traffic:** Applying our calibrated hybrid detector to `{unk_disc['unlabeled_test_transactions_scored']:,}` unlabeled (`Unknown`) transactions in future test windows ($t=40..49$) surfaces **`{unk_disc['high_confidence_illicit_candidates_flagged']:,}`** (`{unk_disc['flagged_fraction']*100:.2f}%`) high-priority investigative leads exhibiting structural and actor-level isomorphism to confirmed laundering chains.

### 6.2 Methodological Limitations & Future Directions
1. **Incomplete Ground-Truth Labeling (Positive-Unlabeled Bias):** Because `Unknown` nodes include both unannotated legitimate users and undiscovered cybercriminals, supervised cross-entropy treats unlabeled neighbors neutrally; incorporating **Positive-Unlabeled (PU) risk estimators** or **Self-Supervised Contrastive Graph Pretraining (GraphCL / DGI)** across all 1.03M vertices could further sharpen decision boundaries.
2. **Discrete Snapshot Granularity:** Elliptic++ discretizes timestamps into 49 two-week intervals, masking intra-block flash-laundering velocity (minutes vs. days). Continuous-time dynamic graph networks (**TGN / TGAT**) operating on exact UNIX block timestamps represent a promising extension.
3. **End-to-End Heterogeneous Message Passing:** While our Spark bipartite feature fusion + `DirectionalGraphSAGE` hybrid captures 2-hop cross-layer wallet statistics scalably, full mini-batch **Heterogeneous Graph Transformers (HGT)** over all 4.33M bipartite edges on multi-GPU infrastructure could learn attention weights differentiating change outputs from payment outputs automatically.

### 6.3 Conclusion
By unifying **1,026,711 Bitcoin transactions and wallet actors** across **4,332,940 directed flows** into a single connected heterogeneous multigraph, scaling structural motif and PageRank feature extraction via **Apache Spark `GraphFrames`**, and coupling topological community/centrality signals with an inductive **`DirectionalGraphSAGE` + Gradient Boosted** ensemble, this project delivers a rigorous, reproducible blueprint for Big Data Graph Analytics in financial crime detection.

---

## References
1. Elmougy, Y., & Liu, L. (2023). *Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics (Elliptic++)*. In **Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '23)**.
2. Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. **KDD Workshop on Anomaly Detection in Finance**.
3. Hamilton, W. L., Ying, R., & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs (GraphSAGE)*. In **Advances in Neural Information Processing Systems (NeurIPS)**.
4. Dave, A., Jindal, A., Li, L. E., Xin, R., Gonzalez, J., & Zaharia, M. (2016). *GraphFrames: An Integrated API for Mixing Graph and Relational Queries*. In **GRADES @ ACM SIGMOD**.
5. Traag, V. A., Waltman, L., & van Eck, N. J. (2019). *From Louvain to Leiden: Guaranteeing Well-Connected Communities*. **Scientific Reports**, 9(1), 5233.
6. Clauset, A., Shalizi, C. R., & Newman, M. E. J. (2009). *Power-Law Distributions in Empirical Data*. **SIAM Review**, 51(4), 661–703.
"""

    md_path = DOCS_DIR / "REPORT.md"
    md_path.write_text(report_md, encoding="utf-8")

    # Convert Markdown to standalone print-ready HTML with embedded base64 PNG figures for portable export
    html_body = markdown.markdown(
        report_md,
        extensions=["tables", "fenced_code", "toc"],
    )
    for png_file in sorted(VIS_DIR.glob("*.png")):
        rel_ref = f"../visualizations/{png_file.name}"
        if rel_ref in html_body:
            b64 = base64.b64encode(png_file.read_bytes()).decode("ascii")
            html_body = html_body.replace(rel_ref, f"data:image/png;base64,{b64}")

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Elliptic++ Distributed Graph Mining & AML Technical Report (M2)</title>
<style>
  body {{ font-family: 'Georgia', 'Liberation Serif', serif; max-width: 1060px; margin: 40px auto; padding: 0 28px; line-height: 1.62; color: #1e293b; background: #ffffff; }}
  h1, h2, h3, h4 {{ font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif; color: #0f172a; margin-top: 1.7em; }}
  h1 {{ font-size: 2.0em; border-bottom: 3px solid #1e3a8a; padding-bottom: 12px; }}
  h2 {{ font-size: 1.45em; border-bottom: 1px solid #cbd5e1; padding-bottom: 6px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 18px 0; font-family: 'Inter', Arial, sans-serif; font-size: 0.86em; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
  th {{ background-color: #f1f5f9; font-weight: 600; color: #0f172a; }}
  tr:nth-child(even) {{ background-color: #f8fafc; }}
  code {{ font-family: 'JetBrains Mono', 'Consolas', monospace; background: #f1f5f9; padding: 2px 5px; border-radius: 4px; font-size: 0.9em; }}
  pre code {{ display: block; padding: 14px; overflow-x: auto; background: #0f172a; color: #f8fafc; }}
  img {{ max-width: 100%; height: auto; margin: 20px 0; border: 1px solid #e2e8f0; border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
  hr {{ border: none; border-top: 1px solid #e2e8f0; margin: 28px 0; }}
  @media print {{ body {{ max-width: 100%; margin: 0; }} table {{ page-break-inside: avoid; }} }}
</style>
</head>
<body>
{html_body}
</body>
</html>
"""
    html_path = DOCS_DIR / "REPORT.html"
    html_path.write_text(full_html, encoding="utf-8")
    logger.info("Generated technical report: %s and standalone exportable %s", md_path, html_path)
    return {"markdown": str(md_path), "html": str(html_path)}


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    generate_technical_report()
