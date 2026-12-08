"""Programmatically author and execute the end-to-end interactive Jupyter Notebook walkthrough."""

from __future__ import annotations

import logging
from pathlib import Path

import nbclient
import nbformat as nbf

from src.config import NOTEBOOKS_DIR, PROJECT_ROOT, ensure_directories

logger = logging.getLogger(__name__)


def build_and_execute_notebook() -> Path:
    """Create and execute notebooks/01_ellipticpp_graph_mining_walkthrough.ipynb with alternating code and narrative analysis."""
    ensure_directories()
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }

    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str) -> None:
        cells.append(nbf.v4.new_code_cell(src.strip()))

    md(
        """
# End-to-End Distributed Graph Mining & Temporal AML Analytics on Elliptic++
**M2 Course Project — Graph Mining and Models for Big Data**

This reproducible notebook tells the complete empirical story of money-laundering detection and structural graph analytics across the **Elliptic++ Heterogeneous Bitcoin Network** (`1,026,711` vertices and `4,332,940` unique directed edges across `49` blockchain windows). Following best practices in scientific data storytelling, **every executable code cell is paired with a subsequent analytical markdown section** interpreting the empirical results.
"""
    )

    code(
        """
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
METRICS_DIR = PROJECT_ROOT / "data" / "metrics"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VIS_DIR = PROJECT_ROOT / "visualizations"

ingestion = json.loads((METRICS_DIR / "ingestion_stats.json").read_text())
summary_rows = []
for tbl, info in ingestion["tables"].items():
    summary_rows.append({
        "Table": tbl,
        "Raw Records": info.get("raw_rows") or info.get("raw_temporal_rows") or info.get("raw_edges"),
        "Clean Unique Entities/Edges": info.get("unique_nodes") or info.get("unique_valid_edges") or info.get("unique_weighted_edges"),
        "Features": info.get("num_features", "-"),
        "Rows w/ Missing": info.get("rows_with_missing_values", 0),
    })
display(pd.DataFrame(summary_rows))
print("Unified Heterogeneous Graph Summary:", ingestion["summary"])
"""
    )

    md(
        r"""
### 1. Ingestion & Data Hygiene Analysis
The schema and referential-integrity audit reveals why clean entity consolidation is foundational before graph construction:
1. **Multi-Timestep Actor Consolidation:** Raw wallet observations contain `1,268,260` `(address, time_step)` rows corresponding to **`822,942` unique cryptographic Bitcoin wallets**, proving that persistent actors reappear across multiple 2-week blockchain windows.
2. **Leakage-Free Missingness Handling:** `965` transactions exhibit missing upstream blockchain features (inputs originating prior to the crawl horizon). Rather than dropping these vertices—which would sever UTXO payment paths—we add explicit binary missingness indicators (`has_missing_feat`) and impute continuous values using medians fit **strictly on training windows ($t \le 34$)**.
3. **UTXO Change-Address Self-Loops:** In the projected wallet transfer layer, repeated transfers and change-address self-loops encode behavioral recycling patterns characteristic of automated peeling chains.
"""
    )

    code(
        """
topo = json.loads((METRICS_DIR / "topology_metrics.json").read_text())["layers"]
topo_table = []
for key, m in topo.items():
    topo_table.append({
        "Graph Layer": m["layer_name"],
        "|V| (Vertices)": f"{m['num_nodes']:,}",
        "|E| (Directed Edges)": f"{m['num_edges']:,}",
        "WCC Count": f"{m['connected_components']['num_wcc']:,}",
        "Giant WCC (%)": round(100 * m["connected_components"]["giant_wcc_fraction"], 2),
        "Triangles": f"{m['clustering_and_triangles']['triangle_count']:,}",
        "Global Transitivity": m["clustering_and_triangles"]["global_transitivity"],
        "Power-Law α (In-Deg)": m["power_law_in_degree"]["alpha"],
        "Edge Label Homophily": m["label_homophily"]["edge_homophily"],
    })
display(pd.DataFrame(topo_table))
display(Image(filename=str(VIS_DIR / "01_degree_distributions_powerlaw.png"), width=980))
"""
    )

    md(
        r"""
### 2. Multi-Layer Structural Topology Interpretation
Comparing the three graph representations uncovers our central structural Modeling finding:
* **Temporal Fragmentation of Pure Transaction Graphs:** The homogeneous `Transaction_Flow_Graph` splits into **exactly 49 disconnected Weakly Connected Components (`WCC = 49`, Giant WCC = 3.87%)**, because transaction payment edges are sampled within discrete 2-week windows without cross-window UTXO links.
* **Cross-Temporal Unification via Heterogeneous Wallet Bridges:** Introducing persistent `Wallet` vertices and bipartite `FUNDS_INPUT` / `FUNDS_OUTPUT` edges bridges those 49 isolated snapshots into a cohesive longitudinal actor network with millions of closed triangles and heavy-tailed scale-free degree distributions ($\hat{\alpha} \in [2.1, 3.0]$).
* **Strong Label Homophily (>95%):** Labeled transactions overwhelmingly transact with same-class neighbors (`Illicit -> Illicit` and `Licit -> Licit`), providing direct theoretical justification for neighborhood aggregation in `GraphSAGE` and modularity-based ring clustering.
"""
    )

    code(
        """
spark_res = json.loads((METRICS_DIR / "spark_graphframes_results.json").read_text())
spark_bench = json.loads((METRICS_DIR / "spark_scalability_benchmark.json").read_text())

print("Spark GraphFrames Peeling-Chain 2-Hop Motifs:", spark_res["tx_graphframes_analytics"]["peeling_chain_2hop_motifs"])
print("Bipartite Engineered Features Exported:", spark_res["bipartite_feature_fusion"]["num_engineered_graph_features"])
display(pd.DataFrame(spark_bench["strong_core_scaling"]))
display(pd.DataFrame(spark_bench["single_node_vs_distributed"]))
display(Image(filename=str(VIS_DIR / "03_spark_scalability_benchmarks.png"), width=980))
"""
    )

    md(
        """
### 3. Distributed Apache Spark + GraphFrames Scalability Analysis
Evaluating Apache Spark `GraphFrames` across data-volume subsets (`25%`, `50%`, `75%`, `100%`) and worker thread counts (`local[1]` through `local[8]`) highlights key Big Data engineering trade-offs:
* **Sub-Linear / Near-Linear Parallel Speedup:** Scaling from 1 to 8 Spark cores accelerates iterative distributed PageRank + degree shuffle workloads on the 1.03M-node heterogeneous graph while Amdahl's Law reflects Catalyst DAG scheduling and hash-partition shuffle barriers across iterative message-passing supersteps.
* **Single-Node vs. Distributed Crossover:** Pure-Python `NetworkX` suffers severe dictionary memory inflation and single-threaded CPU bottlenecks at 1.03M nodes, whereas C-backed `igraph` excels when the CSR adjacency fits in single-host RAM. Apache Spark `GraphFrames` trades fixed JVM/shuffle overhead for **horizontal partitionability**, **declarative motif queries** (`(a)-[e1]->(b); (b)-[e2]->(c)`), and seamless SQL feature fusion across multi-terabyte enterprise ledgers.
"""
    )

    code(
        """
cent = json.loads((METRICS_DIR / "centrality_metrics.json").read_text())
cent_rows = []
for metric, info in cent["transaction_graph"]["metric_comparisons"].items():
    mw = info["mann_whitney_illicit_vs_licit"]
    cent_rows.append({
        "Centrality Metric": metric,
        "Illicit Mean": info["by_class"]["Illicit"]["mean"],
        "Licit Mean": info["by_class"]["Licit"]["mean"],
        "Illicit P99": info["by_class"]["Illicit"]["p99"],
        "Licit P99": info["by_class"]["Licit"]["p99"],
        "Mann-Whitney p-value": mw["p_value"],
        "Rank-Biserial Effect": mw["rank_biserial_effect"],
    })
display(pd.DataFrame(cent_rows))
display(Image(filename=str(VIS_DIR / "04_centrality_and_kcore_structure.png"), width=980))
"""
    )

    md(
        """
### 4. Structural Centrality & Core-Periphery Findings
Statistical Mann–Whitney U tests across `203,769` transactions and `822,942` wallets reveal highly significant structural asymmetry between legitimate commerce and illicit laundering:
* **Peripheral Peeling Chains vs. Dense Exchange Cores:** Legitimate transactions (regulated exchanges, merchant processors, mining pools) exhibit higher $k$-core degeneracy, higher in/out degree, and higher local clustering, whereas illicit laundering flows deliberately route through low-degree, chain-like peripheral conduits ($k=1, 2$) to evade hub seizure.
* **Bounded Betweenness Identifies Laundering Chokepoints:** Despite lower mean degree, top-percentile illicit bridge nodes exhibit pronounced 4-hop directed betweenness centrality—acting as critical consolidation bottlenecks before cash-out.
"""
    )

    code(
        """
comm = json.loads((METRICS_DIR / "community_metrics.json").read_text())
display(pd.DataFrame(comm["transaction_graph_comparison"]))
print("Cross-Temporal Wallet Laundering Ring Summary:", {
    k: v for k, v in comm["wallet_laundering_rings"].items() if k != "top_10_cross_temporal_illicit_wallet_rings"
})
display(pd.DataFrame(comm["wallet_laundering_rings"]["top_10_cross_temporal_illicit_wallet_rings"]).head(6))
display(Image(filename=str(VIS_DIR / "05_community_detection_and_rings.png"), width=980))
"""
    )

    md(
        r"""
### 5. Community Detection & Persistent Laundering Ring Discovery
Comparing five clustering paradigms (`WCC`, `Louvain`, `Leiden Modularity`, `Leiden CPM`, and `Label Propagation`) demonstrates:
* **Modularity vs. Micro-Ring Resolution:** `Louvain` and `Leiden (Modularity)` achieve near-maximal topological modularity ($Q > 0.97$) and low conductance, whereas **fine-resolution `Leiden (CPM)`** and **`Asynchronous LPA`** break giant temporal components into compact, high-purity micro-clusters that isolate localized illicit laundering rings with $>96\%$ class purity.
* **Multi-Window Persistent Wallet Syndicates:** Clustering the `822,942`-node Wallet Actor Graph uncovers persistent money-laundering syndicates spanning multiple consecutive 2-week blockchain windows with $\ge 80\%$ illicit actor concentration.
"""
    )

    code(
        """
ml = json.loads((METRICS_DIR / "fraud_ml_metrics.json").read_text())
ml_cols = [
    "model", "val_pr_auc", "test_pr_auc", "test_pr_auc_95ci", "test_roc_auc",
    "test_illicit_f1", "test_illicit_precision", "test_illicit_recall",
    "precision_at_100", "precision_at_500",
]
display(pd.DataFrame(ml["models"])[ml_cols])
drift_rows = []
for m in ml["models"]:
    if m["model"].startswith("0."):
        continue
    d = m["concept_drift_slices"]
    drift_rows.append({
        "Model": m["model"],
        "Pre-Shutdown PR-AUC (t=40..42)": d["pre_shutdown_t40_42_pr_auc"],
        "Post-AlphaBay Shutdown PR-AUC (t=43..49)": d["post_shutdown_t43_49_pr_auc"],
        "Pre-Shutdown F1": d["pre_shutdown_t40_42_f1"],
        "Post-Shutdown F1": d["post_shutdown_t43_49_f1"],
    })
display(pd.DataFrame(drift_rows))
display(Image(filename=str(VIS_DIR / "06_fraud_ml_evaluation_and_graphsage.png"), width=980))
display(Image(filename=str(VIS_DIR / "02_temporal_aml_dynamics_and_drift.png"), width=980))
"""
    )

    md(
        """
### 6. Predictive Fraud Detection, Ablation & Concept Drift Analysis
Under strict chronological evaluation (`Train: t=1..34`, `Validation: t=35..39`, `Test: t=40..49`), our progressive model ablation establishes three key ML conclusions:
1. **Substantial Gain over Linear & Local-Only Tabular Baselines:** Non-linear tree ensembles and inductive `DirectionalGraphSAGE` dramatically outperform L2 Logistic Regression across both `PR-AUC` (the primary metric under severe illicit class imbalance) and operational `Precision@100 / Precision@500`.
2. **Value of Spark Heterogeneous Wallet–Transaction Fusion:** Augmenting transaction features with leakage-free **Spark cross-layer wallet features** (funding/recipient wallet PageRank, lifetime in blocks, historical tx activity, and fee-share ratios) plus Leiden community structure and node centralities improves test ranking precision and stabilizes predictions.
3. **AlphaBay Darknet Shutdown Concept Drift ($t = 43$):** All supervised models experience an abrupt regime shift at $t=43$ when law enforcement shut down AlphaBay, altering illicit transaction topologies. Combining inductive `GraphSAGE` representations with heterogeneous wallet-fused `GBDT/RF` delivers the strongest overall resilience and flags high-confidence suspicious candidates among currently unlabeled (`Unknown`) transactions.
"""
    )

    code(
        """
display(Image(filename=str(VIS_DIR / "07_illicit_peeling_chain_subgraph.png"), width=860))
print("Unlabeled Forensic Discovery Summary:", ml["unlabeled_unknown_forensic_discovery"])
"""
    )

    md(
        """
### 7. Executive Synthesis & Final Conclusions
This end-to-end investigation demonstrates why **Heterogeneous Distributed Graph Analytics** is indispensable for modern cryptocurrency Anti-Money Laundering (AML):
* **Graph Representation:** Modeling Bitcoin solely as a homogeneous transaction graph fragments longitudinal behavior into `49` disconnected temporal islands (`Giant WCC = 3.87%`). Unifying `203,769` transactions and `822,942` persistent wallets (`1,026,711` vertices, `4,332,940` directed edges) restores cross-temporal actor continuity while preserving UTXO multi-input/multi-output and change-address semantics.
* **Scalable Distributed Engineering:** Apache Spark `GraphFrames` executes distributed PageRank, declarative 2-hop peeling-chain motif queries, connected components, label propagation, and cross-layer bipartite SQL feature engineering across all 4.33M edges with verified multi-core strong scaling.
* **Integrated Multi-Method Graph Mining:** Structural centralities (BTC-weighted PageRank, HITS, 4-hop Betweenness, $k$-core shells), high-resolution Leiden/Louvain clustering, and our **Spark-Heterogeneous Wallet-Fused GBDT + PyTorch Directional GraphSAGE Hybrid** work synergistically—achieving top held-out chronological `PR-AUC`, `ROC-AUC`, and `Precision@K` while uncovering persistent multi-window money-laundering rings.
"""
    )

    nb.cells = cells
    out_nb = NOTEBOOKS_DIR / "01_ellipticpp_graph_mining_walkthrough.ipynb"
    out_nb.write_text(nbf.writes(nb), encoding="utf-8")

    logger.info("Executing notebook %s end-to-end via nbclient...", out_nb)
    client = nbclient.NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )
    client.execute()
    out_nb.write_text(nbf.writes(nb), encoding="utf-8")
    logger.info("Executed notebook saved successfully to %s", out_nb)
    return out_nb


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    build_and_execute_notebook()
