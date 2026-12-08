"""Generate publication-quality static figures (300 DPI PNG) and interactive HTML dashboards in visualizations/."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

from src.config import CLASS_ILLICIT, CLASS_LABELS, CLASS_LICIT, METRICS_DIR, PROCESSED_DIR, VIS_DIR, ensure_directories

logger = logging.getLogger(__name__)

PALETTE = {
    "Illicit": "#D62728",
    "Licit": "#1F77B4",
    "Unknown": "#9E9E9E",
    "Accent": "#FF7F0E",
    "Spark": "#E6550D",
    "GNN": "#6A3D9A",
    "Hybrid": "#2CA02C",
}


def _load_json(name: str) -> Dict[str, Any]:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def _set_pub_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
        }
    )


def plot_degree_distributions() -> Path:
    """1. Log-log degree frequency & power-law MLE across Transaction, Wallet, and Heterogeneous layers."""
    topo = _load_json("topology_metrics.json")["layers"]
    dists = _load_json("degree_distributions.json")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    specs = [
        ("transaction_graph", "Transaction Flow Graph (203.8K V)"),
        ("wallet_graph", "Wallet Actor Graph (822.9K V)"),
        ("heterogeneous_graph", "Unified Heterogeneous Graph (1.03M V)"),
    ]
    for ax, (key, title) in zip(axes, specs):
        in_k, in_c = np.asarray(dists[key]["in_degree_freq"][0]), np.asarray(dists[key]["in_degree_freq"][1])
        out_k, out_c = np.asarray(dists[key]["out_degree_freq"][0]), np.asarray(dists[key]["out_degree_freq"][1])

        in_p = in_c / in_c.sum()
        out_p = out_c / out_c.sum()
        ax.scatter(in_k, in_p, s=16, alpha=0.65, color="#1F77B4", label="In-Degree P(k)")
        ax.scatter(out_k, out_p, s=16, alpha=0.65, color="#D62728", marker="^", label="Out-Degree P(k)")

        alpha_in = topo[key]["power_law_in_degree"]["alpha"]
        alpha_out = topo[key]["power_law_out_degree"]["alpha"]
        max_deg = topo[key]["degree_summary"]["max_total_degree"]

        if not np.isnan(alpha_in):
            k_line = np.geomspace(2, max(in_k.max(), 10), 60)
            c0 = in_p[in_k >= 2][0] * (2.0 ** alpha_in) if np.any(in_k >= 2) else 0.1
            ax.plot(k_line, c0 * (k_line ** (-alpha_in)), "--", color="#0B3C68", lw=1.6, label=f"MLE Fit α_in={alpha_in:.2f}")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Degree k (log scale)")
        ax.set_ylabel("Probability P(k) (log scale)")
        ax.text(
            0.97,
            0.95,
            f"α_in = {alpha_in:.2f}\nα_out = {alpha_out:.2f}\nk_max = {max_deg:,}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
        )
        ax.legend(loc="lower left", frameon=True)

    fig.suptitle("Scale-Free Heavy-Tailed Degree Distributions Across Elliptic++ Graph Layers", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = VIS_DIR / "01_degree_distributions_powerlaw.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_temporal_dynamics_and_drift() -> Path:
    """2. Temporal transaction volume, illicit rate across 49 windows, and post-AlphaBay (t=43) concept drift."""
    tx_df = pd.read_parquet(PROCESSED_DIR / "tx_nodes.parquet", columns=["time_step", "label", "total_BTC"])
    ml_data = _load_json("fraud_ml_metrics.json")

    counts = tx_df.groupby(["time_step", "label"]).size().unstack(fill_value=0)
    steps = counts.index.to_numpy()
    illicit_c = counts.get(CLASS_ILLICIT, pd.Series(0, index=steps)).to_numpy()
    licit_c = counts.get(CLASS_LICIT, pd.Series(0, index=steps)).to_numpy()
    unk_c = counts.get(3, pd.Series(0, index=steps)).to_numpy()
    illicit_rate = 100.0 * illicit_c / np.maximum(illicit_c + licit_c, 1)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.1))

    # Panel A: Stacked transaction counts by class across t=1..49
    ax = axes[0]
    ax.bar(steps, licit_c, label="Licit", color=PALETTE["Licit"], alpha=0.85, width=0.82)
    ax.bar(steps, illicit_c, bottom=licit_c, label="Illicit", color=PALETTE["Illicit"], alpha=0.95, width=0.82)
    ax.bar(steps, unk_c, bottom=licit_c + illicit_c, label="Unknown", color="#CBD5E1", alpha=0.75, width=0.82)
    ax.axvline(34.5, color="#333333", linestyle="--", lw=1.3, label="Train/Val Split (t=34)")
    ax.axvline(39.5, color="#666666", linestyle=":", lw=1.4, label="Val/Test Split (t=39)")
    ax.set_title("A. Transaction Volume Across 49 Temporal Windows")
    ax.set_xlabel("Blockchain Time Step (~2-Week Window)")
    ax.set_ylabel("Number of Transactions")
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel B: Illicit Share (%) & AlphaBay Darknet Shutdown Shock at t=43
    ax = axes[1]
    ax.plot(steps, illicit_rate, "-o", color=PALETTE["Illicit"], markersize=4, lw=1.8, label="Illicit % of Labeled")
    ax.axvspan(43, 49, color="#FEE2E2", alpha=0.65, label="Post-AlphaBay Shutdown (t≥43)")
    ax.axvline(43, color="#991B1B", linestyle="--", lw=1.5)
    ax.set_title("B. Illicit Rate Volatility & Darknet Market Shutdown")
    ax.set_xlabel("Blockchain Time Step")
    ax.set_ylabel("Illicit Fraction Among Labeled Txs (%)")
    ax.legend(loc="upper right")

    # Panel C: Per-Timestep Test PR-AUC Across Models (t=40..49 Concept Drift)
    ax = axes[2]
    drift = ml_data["temporal_drift_per_step"]
    featured_models = [
        ("Logistic Regression", "#7F7F7F", ":"),
        ("GBDT (Local Tabular)", "#1F77B4", "--"),
        ("Directional GraphSAGE", "#6A3D9A", "-."),
        ("Hetero Spark + GraphSAGE Hybrid", "#2CA02C", "-"),
    ]
    for m_name, color, ls in featured_models:
        if m_name not in drift:
            continue
        m_dict = drift[m_name]
        t_vals = sorted(int(k) for k in m_dict.keys())
        pr_vals = [m_dict[str(k)]["pr_auc"] if str(k) in m_dict else m_dict[k]["pr_auc"] for k in t_vals]
        ax.plot(t_vals, pr_vals, marker="s", markersize=4.5, linestyle=ls, lw=2.0, color=color, label=m_name)
    ax.axvline(43, color="#991B1B", linestyle="--", lw=1.4, label="AlphaBay Shutdown (t=43)")
    ax.set_title("C. Test PR-AUC Resilience Under Concept Drift (t=40..49)")
    ax.set_xlabel("Held-Out Test Time Step")
    ax.set_ylabel("Illicit PR-AUC (Average Precision)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left", fontsize=8.3)

    fig.suptitle("Temporal Graph Evolution and Concept Drift Dynamics in Elliptic++", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = VIS_DIR / "02_temporal_aml_dynamics_and_drift.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_spark_scalability() -> Path:
    """3. Distributed Apache Spark GraphFrames Data-Volume Scaling, Strong Parallel Speedup, and Engine Comparison."""
    bench = _load_json("spark_scalability_benchmark.json")
    vol_df = pd.DataFrame(bench["data_volume_scaling"])
    core_df = pd.DataFrame(bench["strong_core_scaling"])
    eng_df = pd.DataFrame(bench["single_node_vs_distributed"])

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.0))

    # Panel A: Stacked stage runtime across 25%, 50%, 75%, 100% data volume
    ax = axes[0]
    labels = [f"{int(f*100)}%\n({e/1e6:.2f}M E)" for f, e in zip(vol_df["dataset_fraction"], vol_df["num_edges"])]
    x = np.arange(len(labels))
    b1 = vol_df["build_sec"].to_numpy()
    b2 = vol_df["degree_agg_sec"].to_numpy()
    b3 = vol_df["pagerank_6iter_sec"].to_numpy()
    b4 = vol_df["motif_2hop_sec"].to_numpy()

    ax.bar(x, b1, label="Partition & Build", color="#6BAED6", width=0.55)
    ax.bar(x, b2, bottom=b1, label="Degree Aggregation", color="#3182BD", width=0.55)
    ax.bar(x, b3, bottom=b1 + b2, label="PageRank (4 iter)", color="#E6550D", width=0.55)
    ax.bar(x, b4, bottom=b1 + b2 + b3, label="2-Hop AML Motif DSL", color="#FDAE6B", width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("A. Spark GraphFrames Data-Volume Scaling")
    ax.set_xlabel("Graph Subset Scale (Edges)")
    ax.set_ylabel("Execution Time (seconds)")
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel B: Strong Core Scaling (1, 2, 4, 8 Worker Cores) Speedup & Runtime
    ax = axes[1]
    cores = core_df["worker_cores"].to_numpy()
    speedup = core_df["speedup"].to_numpy()
    ax.plot(cores, cores, "--", color="#999999", lw=1.4, label="Ideal Linear Speedup")
    ax.plot(cores, speedup, "-o", color=PALETTE["Spark"], lw=2.3, markersize=7, label="Measured Spark Speedup S(p)")
    for c_i, s_i, t_i in zip(cores, speedup, core_df["degree_plus_pagerank_sec"]):
        ax.annotate(f"{s_i:.2f}x\n({t_i:.1f}s)", (c_i, s_i), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax.set_xticks(cores)
    ax.set_title("B. Strong Scaling on 1.03M-Node Hetero Graph")
    ax.set_xlabel("Spark Worker Threads (local[p])")
    ax.set_ylabel("Speedup Factor S(p) = T(1) / T(p)")
    ax.legend(loc="upper left")

    # Panel C: Single-Node Python (NetworkX) vs C-Core (igraph) vs Spark GraphFrames
    ax = axes[2]
    full_het_eng = eng_df[eng_df["graph_scope"].str.contains("1.03M")].copy()
    short_names = ["NetworkX\n(Pure Python)", "igraph\n(C CSR Core)", "Spark GraphFrames\n(Distributed 8c)"]
    times = full_het_eng["pagerank_workload_sec"].to_numpy()
    colors = ["#9E9E9E", "#1F77B4", PALETTE["Spark"]]
    bars = ax.bar(short_names, times, color=colors, width=0.52)
    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(times) * 0.02, f"{val:.2f}s", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax.set_title("C. Engine Runtime on Full 1.03M-V / 4.33M-E Graph")
    ax.set_ylabel("PageRank Workload Time (seconds)")
    ax.set_ylim(0, max(times) * 1.18)

    fig.suptitle("Distributed Graph Processing Scalability & Engine Trade-off Analysis", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = VIS_DIR / "03_spark_scalability_benchmarks.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_centrality_and_kcore() -> Path:
    """4. Structural centrality distributions, k-core class composition, and Spearman rank correlation heatmap."""
    cent_json = _load_json("centrality_metrics.json")["transaction_graph"]
    tx_df = pd.read_parquet(PROCESSED_DIR / "tx_nodes.parquet", columns=["node_id", "label", "total_BTC"])
    cent_df = pd.read_parquet(PROCESSED_DIR / "tx_centrality_features.parquet")
    merged = tx_df.merge(cent_df, on="node_id", how="inner")
    labeled = merged[merged["label"].isin([CLASS_ILLICIT, CLASS_LICIT])].copy()
    labeled["Class"] = labeled["label"].map(CLASS_LABELS)
    labeled["log10_pagerank"] = np.log10(np.maximum(labeled["pagerank_btc_weighted"], 1e-9))

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.1))

    # Panel A: BTC-Weighted PageRank Violin/Boxplot by Class
    ax = axes[0]
    sns.violinplot(
        data=labeled,
        x="Class",
        y="log10_pagerank",
        hue="Class",
        palette={"Illicit": PALETTE["Illicit"], "Licit": PALETTE["Licit"]},
        inner="quartile",
        legend=False,
        ax=ax,
    )
    mw = cent_json["metric_comparisons"]["pagerank_btc_weighted"]["mann_whitney_illicit_vs_licit"]
    ax.set_title(f"A. BTC-Weighted PageRank (Mann-Whitney p={mw['p_value']})")
    ax.set_ylabel("log10(BTC-Weighted PageRank)")
    ax.set_xlabel("")

    # Panel B: k-Core Shell Illicit Share
    ax = axes[1]
    kdist = cent_json["k_core_shell_distribution"]
    shells = sorted(int(k) for k in kdist.keys())
    illicit_pct = []
    tot_counts = []
    for k in shells:
        row = kdist[str(k)]
        ill = row.get("Illicit", 0)
        lic = row.get("Licit", 0)
        tot_counts.append(ill + lic + row.get("Unknown", 0))
        illicit_pct.append(100.0 * ill / max(ill + lic, 1))
    ax.bar([str(k) for k in shells], illicit_pct, color="#D62728", alpha=0.85, width=0.55)
    for i, (pct, n_s) in enumerate(zip(illicit_pct, tot_counts)):
        ax.text(i, pct + 0.6, f"{pct:.1f}%\n(n={n_s:,})", ha="center", va="bottom", fontsize=8.5)
    ax.set_title("B. Illicit Prevalence Across Transaction k-Core Shells")
    ax.set_xlabel("k-Core Shell Number")
    ax.set_ylabel("Illicit Share Among Labeled Nodes (%)")
    ax.set_ylim(0, max(illicit_pct) * 1.25 + 2)

    # Panel C: Spearman Rank Correlation Heatmap
    ax = axes[2]
    corr_df = pd.DataFrame(cent_json["spearman_correlation"])
    short_map = {
        "in_degree": "InDeg",
        "out_degree": "OutDeg",
        "pagerank_btc_weighted": "PR_BTC",
        "hits_authority": "HITS_Auth",
        "k_core": "k-Core",
        "betweenness_cutoff4": "Betw_c4",
        "harmonic_closeness_cutoff4": "HarmClose",
        "total_BTC": "BTC_Vol",
    }
    corr_df = corr_df.rename(index=short_map, columns=short_map)
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-0.5, vmax=1.0, cbar=False, annot_kws={"size": 8}, ax=ax)
    ax.set_title("C. Spearman Rank Correlation Across Centralities")

    fig.suptitle("Structural Centrality, Core-Periphery Hierarchy & Rank Correlations", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = VIS_DIR / "04_centrality_and_kcore_structure.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_community_detection() -> Path:
    """5. Multi-algorithm community clustering benchmark & cross-temporal illicit wallet ring map."""
    comm = _load_json("community_metrics.json")
    tx_comp = pd.DataFrame(comm["transaction_graph_comparison"])
    wallet_rings = pd.DataFrame(comm["wallet_laundering_rings"]["top_10_cross_temporal_illicit_wallet_rings"])

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.2))

    # Panel A: Grouped bar chart comparing Modularity Q, Labeled Purity, (1 - VolConductance), and Illicit Ring Capture
    ax = axes[0]
    alg_names = [a.replace(" (", "\n(") for a in tx_comp["algorithm"]]
    x = np.arange(len(alg_names))
    w = 0.2
    ax.bar(x - 1.5 * w, tx_comp["modularity_Q"], width=w, label="Modularity Q", color="#1F77B4")
    ax.bar(x - 0.5 * w, tx_comp["labeled_class_purity"], width=w, label="Labeled Class Purity", color="#2CA02C")
    ax.bar(x + 0.5 * w, 1.0 - tx_comp["volume_weighted_conductance"], width=w, label="1 - Conductance (Cohesion)", color="#FF7F0E")
    ax.bar(x + 1.5 * w, tx_comp["illicit_ring_capture_rate"], width=w, label="High-Purity Illicit Ring Recall", color="#D62728")
    ax.set_xticks(x)
    ax.set_xticklabels(alg_names, fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_title("A. Community Detection Quality on Transaction Graph")
    ax.set_ylabel("Normalized Score [0, 1]")
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: Cross-Temporal Illicit Money-Laundering Rings in 822.9K-Node Wallet Graph
    ax = axes[1]
    if len(wallet_rings) > 0:
        sizes = np.clip(wallet_rings["size"].to_numpy(dtype=float) * 1.4, 80, 900)
        sc = ax.scatter(
            wallet_rings["temporal_span_steps"],
            np.log10(np.maximum(wallet_rings["total_btc"], 1e-2)),
            s=sizes,
            c=wallet_rings["illicit_ratio"] * 100.0,
            cmap="YlOrRd",
            vmin=80,
            vmax=100,
            edgecolors="#333333",
            linewidth=1.1,
            alpha=0.88,
        )
        for _, r in wallet_rings.head(6).iterrows():
            ax.annotate(
                f"Ring #{int(r['comm_id'])}\n({int(r['illicit'])} illicit)",
                (r["temporal_span_steps"], np.log10(max(r["total_btc"], 1e-2))),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8,
            )
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Illicit Actor Purity (%)")
    ax.set_title("B. Top Persistent Illicit Money-Laundering Wallet Rings")
    ax.set_xlabel("Active Temporal Lifespan (Number of 2-Week Windows)")
    ax.set_ylabel("log10(Cumulative BTC Transacted by Ring)")

    fig.suptitle("Community Clustering Comparison & Cross-Temporal Laundering Ring Discovery", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = VIS_DIR / "05_community_detection_and_rings.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_fraud_ml_and_graphsage() -> Path:
    """6. 4-panel Fraud ML evaluation: PR Curves, Pre/Post Drift F1 + 95% CI, Graph Feature Importances, GraphSAGE 2D PCA."""
    ml = _load_json("fraud_ml_metrics.json")
    models_df = pd.DataFrame(ml["models"])
    emb_df = pd.read_parquet(PROCESSED_DIR / "graphsage_test_embeddings_2d.parquet")

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.2))

    # Panel A: Precision-Recall Curves on Held-Out Future Test Split (t=40..49)
    ax = axes[0, 0]
    curve_colors = {
        "Logistic Regression": "#7F7F7F",
        "GBDT (Local Tabular)": "#1F77B4",
        "Random Forest (Tx)": "#17BECF",
        "Spectral Diffusion + GBDT": "#FF7F0E",
        "Directional GraphSAGE": "#6A3D9A",
        "Hetero Spark + GraphSAGE Hybrid": "#2CA02C",
    }
    for name, curve in ml["pr_curves"].items():
        ax.plot(curve["recall"], curve["precision"], lw=2.1, color=curve_colors.get(name, "#333333"), label=name)
    ax.axhline(ml["split_protocol"]["test_illicit_rate"], linestyle="--", color="#D62728", lw=1.2, label=f"Random Prior ({ml['split_protocol']['test_illicit_rate']*100:.1f}%)")
    ax.set_title("A. Precision-Recall Curves on Held-Out Future Windows (t=40..49)")
    ax.set_xlabel("Illicit Recall")
    ax.set_ylabel("Illicit Precision")
    ax.legend(loc="upper right", fontsize=8.3)

    # Panel B: Model Comparison (Test PR-AUC with 95% Bootstrap CI + Pre vs Post AlphaBay Shutdown F1)
    ax = axes[0, 1]
    non_naive = models_df[~models_df["model"].str.startswith("0.")].copy()
    y_pos = np.arange(len(non_naive))
    pr_vals = non_naive["test_pr_auc"].to_numpy()
    ci_low = np.array([ pr - ci[0] for pr, ci in zip(pr_vals, non_naive["test_pr_auc_95ci"]) ])
    ci_high = np.array([ ci[1] - pr for pr, ci in zip(pr_vals, non_naive["test_pr_auc_95ci"]) ])
    f1_vals = non_naive["test_illicit_f1"].to_numpy()

    ax.barh(y_pos - 0.18, pr_vals, xerr=[ci_low, ci_high], height=0.34, color="#2CA02C", alpha=0.88, capsize=3, label="Test PR-AUC (95% CI)")
    ax.barh(y_pos + 0.18, f1_vals, height=0.34, color="#1F77B4", alpha=0.85, label="Test Illicit F1")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([m.split(". ", 1)[-1] for m in non_naive["model"]], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_title("B. Quantitative Model Ablation (Chronological Test Set)")
    ax.set_xlabel("Metric Score")
    ax.legend(loc="lower right")

    # Panel C: Top Engineered Heterogeneous Spark & Graph Structural Feature Importances
    ax = axes[1, 0]
    g_feats = pd.DataFrame(ml["top_15_graph_hetero_features"]).iloc[:12]
    sns.barplot(data=g_feats, x="importance", y="feature", color=PALETTE["Spark"], ax=ax)
    ax.set_title("C. Top Engineered Graph & Spark Cross-Layer Wallet Features")
    ax.set_xlabel("Random Forest Gini Importance")
    ax.set_ylabel("")

    # Panel D: 2D PCA Latent Space of PyTorch DirectionalGraphSAGE Test Embeddings
    ax = axes[1, 1]
    licit_pts = emb_df[emb_df["true_illicit"] == 0]
    illicit_pts = emb_df[emb_df["true_illicit"] == 1]
    ax.scatter(licit_pts["pc1"], licit_pts["pc2"], s=14, alpha=0.38, color=PALETTE["Licit"], label="Licit Test Txs")
    ax.scatter(illicit_pts["pc1"], illicit_pts["pc2"], s=24, alpha=0.82, color=PALETTE["Illicit"], marker="^", label="Illicit Test Txs")
    ax.set_title("D. 2D PCA Projection of GraphSAGE Test Node Embeddings")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(loc="upper right")

    fig.suptitle("Multi-Model Fraud Detection Evaluation, Ablation & Latent Representation Analysis", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = VIS_DIR / "06_fraud_ml_evaluation_and_graphsage.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_illicit_heterogeneous_subgraph() -> List[Path]:
    """7. Static PNG + Interactive Plotly HTML of a Real Heterogeneous Illicit Laundering Subgraph (Transactions + Wallets)."""
    cent_json = _load_json("centrality_metrics.json")["transaction_graph"]
    seed_tx_ids = [r["node_id"] for r in cent_json["top_10_illicit_bridge_transactions"][:3]]

    het_e = pd.read_parquet(PROCESSED_DIR / "hetero_edges.parquet")
    het_v = pd.read_parquet(PROCESSED_DIR / "hetero_vertices.parquet")

    # 2-hop ego expansion around top illicit bridge transactions across both TX_FLOW and FUNDS_INPUT/OUTPUT wallet bridges
    frontier = set(seed_tx_ids)
    visited = set(seed_tx_ids)
    sub_edges_list = []
    for hop in range(2):
        e_hop = het_e[het_e["src"].isin(frontier) | het_e["dst"].isin(frontier)].copy()
        if len(e_hop) > 140:
            e_hop = e_hop.sort_values("weight", ascending=False).head(140)
        sub_edges_list.append(e_hop)
        new_nodes = set(e_hop["src"]).union(set(e_hop["dst"])) - visited
        visited.update(new_nodes)
        frontier = new_nodes
        if len(visited) >= 110:
            break

    sub_e = pd.concat(sub_edges_list, ignore_index=True).drop_duplicates(subset=["src", "dst", "edge_type"])
    sub_v = het_v[het_v["id"].isin(visited)].copy().set_index("id")

    g = nx.DiGraph()
    for nid, row in sub_v.iterrows():
        g.add_node(
            nid,
            node_type=row["node_type"],
            label_name=CLASS_LABELS.get(int(row["label"]), "Unknown"),
            btc=float(row["btc_volume"]),
            step=int(row["time_step"]),
        )
    for _, erow in sub_e.iterrows():
        if erow["src"] in g and erow["dst"] in g and erow["src"] != erow["dst"]:
            g.add_edge(erow["src"], erow["dst"], edge_type=erow["edge_type"], weight=float(erow["weight"]))

    pos = nx.spring_layout(g, k=0.65, iterations=120, seed=42)

    # Static 300-DPI Network Plot
    fig, ax = plt.subplots(figsize=(11.5, 8.5))
    nx.draw_networkx_edges(g, pos, ax=ax, alpha=0.35, arrows=True, arrowsize=10, edge_color="#64748B", width=1.1)

    for ntype, shape in [("Transaction", "D"), ("Wallet", "o")]:
        for cname, col in [("Illicit", PALETTE["Illicit"]), ("Licit", PALETTE["Licit"]), ("Unknown", "#CBD5E1")]:
            nlist = [
                n
                for n, d in g.nodes(data=True)
                if d["node_type"] == ntype and d["label_name"] == cname
            ]
            if not nlist:
                continue
            sizes = [np.clip(80 + 35 * np.log1p(g.nodes[n]["btc"]), 85, 420) for n in nlist]
            nx.draw_networkx_nodes(
                g,
                pos,
                nodelist=nlist,
                node_shape=shape,
                node_color=col,
                node_size=sizes,
                edgecolors="#1E293B",
                linewidths=0.9,
                alpha=0.92,
                label=f"{ntype} ({cname}) [n={len(nlist)}]",
                ax=ax,
            )

    ax.set_title(
        f"Heterogeneous Illicit Money-Laundering Ego-Subgraph ({g.number_of_nodes()} Nodes, {g.number_of_edges()} Directed Flows)\n"
        "Diamonds = Bitcoin UTXO Transactions | Circles = Persistent Wallet Actors | Size ~ log(BTC Volume)",
        fontsize=12,
        fontweight="bold",
    )
    ax.axis("off")
    ax.legend(loc="upper right", frameon=True, fontsize=8.8)
    png_out = VIS_DIR / "07_illicit_peeling_chain_subgraph.png"
    fig.savefig(png_out, bbox_inches="tight")
    plt.close(fig)

    # Interactive Plotly HTML Network Explorer
    edge_x, edge_y = [], []
    for u, v in g.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    traces = [
        go.Scatter(
            x=edge_x,
            y=edge_y,
            line={"width": 1.1, "color": "#94A3B8"},
            hoverinfo="none",
            mode="lines",
            name="Directed Capital / Bipartite Flow",
        )
    ]

    for (ntype, symbol) in [("Transaction", "diamond"), ("Wallet", "circle")]:
        for cname, col in [("Illicit", PALETTE["Illicit"]), ("Licit", PALETTE["Licit"]), ("Unknown", "#94A3B8")]:
            nlist = [
                n for n, d in g.nodes(data=True) if d["node_type"] == ntype and d["label_name"] == cname
            ]
            if not nlist:
                continue
            traces.append(
                go.Scatter(
                    x=[pos[n][0] for n in nlist],
                    y=[pos[n][1] for n in nlist],
                    mode="markers",
                    name=f"{ntype} — {cname}",
                    marker={
                        "symbol": symbol,
                        "size": [float(np.clip(10 + 3.2 * np.log1p(g.nodes[n]["btc"]), 10, 28)) for n in nlist],
                        "color": col,
                        "line": {"width": 1.2, "color": "#0F172A"},
                    },
                    text=[
                        f"<b>{n[:26]}</b><br>Type: {ntype}<br>Class: {cname}<br>Time Step: {g.nodes[n]['step']}<br>"
                        f"BTC Volume: {g.nodes[n]['btc']:.4f} BTC<br>In-Deg: {g.in_degree(n)} | Out-Deg: {g.out_degree(n)}"
                        for n in nlist
                    ],
                    hoverinfo="text",
                )
            )

    pfig = go.Figure(
        data=traces,
        layout=go.Layout(
            title="Interactive Heterogeneous Illicit Laundering Subgraph Explorer (Elliptic++ Bitcoin Network)",
            template="plotly_white",
            hovermode="closest",
            xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
            yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
            height=720,
        ),
    )
    html_out = VIS_DIR / "07_interactive_illicit_network.html"
    pfig.write_html(str(html_out), include_plotlyjs="cdn")
    return [png_out, html_out]


def build_interactive_benchmark_dashboard() -> Path:
    """8. Standalone Interactive Plotly HTML Dashboard combining ML PR Curves, Temporal Drift, and Spark Scaling."""
    ml = _load_json("fraud_ml_metrics.json")
    bench = _load_json("spark_scalability_benchmark.json")
    vol_df = pd.DataFrame(bench["data_volume_scaling"])
    core_df = pd.DataFrame(bench["strong_core_scaling"])

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Test Precision-Recall Curves (t=40..49)",
            "Temporal Concept Drift: PR-AUC per Test Window (AlphaBay Shutdown at t=43)",
            "Spark GraphFrames Data-Volume Scaling (25%..100%)",
            "Spark Strong Core Scaling Speedup (local[1..8])",
        ),
    )

    for name, curve in ml["pr_curves"].items():
        fig.add_trace(
            go.Scatter(x=curve["recall"], y=curve["precision"], mode="lines", name=f"PR: {name}"),
            row=1,
            col=1,
        )

    for m_name, step_dict in ml["temporal_drift_per_step"].items():
        t_vals = sorted(int(k) for k in step_dict.keys())
        y_vals = [step_dict[str(k)]["pr_auc"] if str(k) in step_dict else step_dict[k]["pr_auc"] for k in t_vals]
        fig.add_trace(
            go.Scatter(x=t_vals, y=y_vals, mode="lines+markers", name=f"Drift: {m_name}"),
            row=1,
            col=2,
        )

    fig.add_trace(
        go.Bar(
            x=[f"{int(f*100)}% ({e:,} E)" for f, e in zip(vol_df["dataset_fraction"], vol_df["num_edges"])],
            y=vol_df["total_workload_sec"],
            name="Spark Total Workload (s)",
            marker_color="#E6550D",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=core_df["worker_cores"],
            y=core_df["speedup"],
            mode="lines+markers",
            name="Measured Speedup S(p)",
            marker={"size": 10, "color": "#2CA02C"},
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        title="Elliptic++ Distributed Graph Mining & Temporal AML Machine Learning Interactive Dashboard",
        template="plotly_white",
        height=880,
    )
    out = VIS_DIR / "08_interactive_aml_benchmark_dashboard.html"
    fig.write_html(str(out), include_plotlyjs="cdn")
    return out


def generate_all_visualizations() -> List[str]:
    """Generate all static 300-DPI PNG and interactive HTML visualizations."""
    ensure_directories()
    _set_pub_style()
    outputs: List[Path] = [
        plot_degree_distributions(),
        plot_temporal_dynamics_and_drift(),
        plot_spark_scalability(),
        plot_centrality_and_kcore(),
        plot_community_detection(),
        plot_fraud_ml_and_graphsage(),
    ]
    outputs.extend(plot_illicit_heterogeneous_subgraph())
    outputs.append(build_interactive_benchmark_dashboard())
    logger.info("Generated %d visualization artifacts in %s", len(outputs), VIS_DIR)
    return [str(p) for p in outputs]


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    generate_all_visualizations()
