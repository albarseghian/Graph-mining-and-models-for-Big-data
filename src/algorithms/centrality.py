"""Centrality, HITS Hub/Authority, Bounded Betweenness/Closeness, and k-Core Structural Analysis."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict

import igraph as ig
import numpy as np
import pandas as pd
from scipy import stats

from src.config import CLASS_ILLICIT, CLASS_LABELS, CLASS_LICIT, METRICS_DIR, PROCESSED_DIR, ensure_directories

logger = logging.getLogger(__name__)


def _class_comparison_stats(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Compare a structural metric across Illicit (1), Licit (2), and Unknown (3) with Mann-Whitney U test."""
    illicit_vals = df.loc[df["label"] == CLASS_ILLICIT, col].to_numpy(dtype=np.float64)
    licit_vals = df.loc[df["label"] == CLASS_LICIT, col].to_numpy(dtype=np.float64)

    summary_by_class = {}
    for cls_id, cls_name in CLASS_LABELS.items():
        arr = df.loc[df["label"] == cls_id, col].to_numpy(dtype=np.float64)
        if len(arr) == 0:
            continue
        summary_by_class[cls_name] = {
            "mean": round(float(np.mean(arr)), 6),
            "median": round(float(np.median(arr)), 6),
            "p90": round(float(np.percentile(arr, 90)), 6),
            "p99": round(float(np.percentile(arr, 99)), 6),
            "max": round(float(np.max(arr)), 6),
        }

    u_stat, p_val = stats.mannwhitneyu(illicit_vals, licit_vals, alternative="two-sided")
    # Rank-biserial correlation effect size: r = 1 - 2U / (n1 * n2)
    n1, n2 = len(illicit_vals), len(licit_vals)
    rank_biserial = 1.0 - (2.0 * float(u_stat)) / max(float(n1) * float(n2), 1.0)

    return {
        "by_class": summary_by_class,
        "mann_whitney_illicit_vs_licit": {
            "u_statistic": round(float(u_stat), 2),
            "p_value": float(f"{p_val:.4e}"),
            "rank_biserial_effect": round(float(rank_biserial), 4),
        },
    }


def run_centrality_analysis() -> Dict[str, Any]:
    """Compute PageRank, HITS Hubs/Authorities, k-Core, Bounded Betweenness & Closeness on Tx and Wallet graphs."""
    ensure_directories()
    t0 = time.perf_counter()
    results: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # 1. Transaction Flow Graph (203,769 nodes, 234,355 directed weighted edges)
    # -------------------------------------------------------------------------
    logger.info("Running multi-centrality & k-core suite on Transaction Flow Graph...")
    tx_df = pd.read_parquet(
        PROCESSED_DIR / "tx_nodes.parquet",
        columns=["node_id", "txId", "time_step", "label", "total_BTC", "fees"],
    )
    tx_edges = pd.read_parquet(
        PROCESSED_DIR / "tx_edges.parquet",
        columns=["src", "dst", "edge_btc_weight"],
    )

    n_tx = len(tx_df)
    id_to_idx = pd.Series(np.arange(n_tx, dtype=np.int32), index=tx_df["node_id"].to_numpy())
    src_idx = id_to_idx.reindex(tx_edges["src"].to_numpy()).to_numpy(dtype=np.int32)
    dst_idx = id_to_idx.reindex(tx_edges["dst"].to_numpy()).to_numpy(dtype=np.int32)
    weights = np.maximum(tx_edges["edge_btc_weight"].to_numpy(dtype=np.float64), 1e-6)

    g_tx = ig.Graph(n=n_tx, edges=list(zip(src_idx.tolist(), dst_idx.tolist())), directed=True)
    g_tx_undir = g_tx.as_undirected(mode="collapse").simplify(multiple=True, loops=True)

    t_alg = {}
    ts = time.perf_counter()
    tx_df["in_degree"] = np.asarray(g_tx.indegree(), dtype=np.float32)
    tx_df["out_degree"] = np.asarray(g_tx.outdegree(), dtype=np.float32)
    tx_df["pagerank_unweighted"] = np.asarray(g_tx.pagerank(damping=0.85), dtype=np.float32)
    tx_df["pagerank_btc_weighted"] = np.asarray(
        g_tx.pagerank(damping=0.85, weights=weights.tolist()), dtype=np.float32
    )
    t_alg["pagerank_sec"] = round(time.perf_counter() - ts, 3)

    ts = time.perf_counter()
    tx_df["hits_hub"] = np.asarray(g_tx.hub_score(scale=True), dtype=np.float32)
    tx_df["hits_authority"] = np.asarray(g_tx.authority_score(scale=True), dtype=np.float32)
    t_alg["hits_sec"] = round(time.perf_counter() - ts, 3)

    ts = time.perf_counter()
    tx_df["k_core"] = np.asarray(g_tx_undir.coreness(), dtype=np.float32)
    tx_df["local_clustering"] = np.asarray(
        g_tx_undir.transitivity_local_undirected(mode="zero"), dtype=np.float32
    )
    t_alg["kcore_clustering_sec"] = round(time.perf_counter() - ts, 3)

    ts = time.perf_counter()
    # Bounded-horizon betweenness (cutoff=4) & harmonic centrality (cutoff=4) capture multi-hop laundering bridges in O(|V|*d^4)
    tx_df["betweenness_cutoff4"] = np.asarray(
        g_tx.betweenness(directed=True, cutoff=4), dtype=np.float32
    )
    tx_df["harmonic_closeness_cutoff4"] = np.asarray(
        g_tx.harmonic_centrality(mode="out", cutoff=4), dtype=np.float32
    )
    t_alg["betweenness_harmonic_sec"] = round(time.perf_counter() - ts, 3)

    centrality_cols = [
        "in_degree",
        "out_degree",
        "pagerank_unweighted",
        "pagerank_btc_weighted",
        "hits_hub",
        "hits_authority",
        "k_core",
        "local_clustering",
        "betweenness_cutoff4",
        "harmonic_closeness_cutoff4",
    ]

    # Save enriched transaction centrality table for downstream Fraud ML & visualization
    tx_df[["node_id"] + centrality_cols].to_parquet(
        PROCESSED_DIR / "tx_centrality_features.parquet", index=False
    )

    tx_comparisons = {col: _class_comparison_stats(tx_df, col) for col in centrality_cols}

    # Spearman rank correlation matrix across structural centralities & BTC volume
    corr_cols = [
        "in_degree",
        "out_degree",
        "pagerank_btc_weighted",
        "hits_authority",
        "k_core",
        "betweenness_cutoff4",
        "harmonic_closeness_cutoff4",
        "total_BTC",
    ]
    spearman_mat = tx_df[corr_cols].corr(method="spearman").round(4).to_dict()

    kcore_dist = (
        tx_df.groupby(["k_core", "label"])
        .size()
        .unstack(fill_value=0)
        .rename(columns=CLASS_LABELS)
        .to_dict(orient="index")
    )
    kcore_dist_clean = {str(int(float(k))): { ck: int(cv) for ck, cv in v.items() } for k, v in kcore_dist.items()}

    top_betweenness_illicit = (
        tx_df[tx_df["label"] == CLASS_ILLICIT]
        .sort_values("betweenness_cutoff4", ascending=False)
        .head(10)[["node_id", "time_step", "total_BTC", "in_degree", "out_degree", "betweenness_cutoff4", "pagerank_btc_weighted", "k_core"]]
        .to_dict(orient="records")
    )

    results["transaction_graph"] = {
        "runtimes_sec": t_alg,
        "metric_comparisons": tx_comparisons,
        "spearman_correlation": spearman_mat,
        "k_core_shell_distribution": kcore_dist_clean,
        "top_10_illicit_bridge_transactions": top_betweenness_illicit,
    }
    logger.info("Transaction centrality suite finished: runtimes=%s", t_alg)

    # -------------------------------------------------------------------------
    # 2. Wallet Actor Graph (822,942 nodes, ~2.86M directed weighted edges)
    # -------------------------------------------------------------------------
    logger.info("Running PageRank, HITS, and k-Core decomposition on 822.9K-node Wallet Actor Graph...")
    t_w = time.perf_counter()
    w_df = pd.read_parquet(
        PROCESSED_DIR / "wallet_nodes.parquet",
        columns=["node_id", "address", "label", "btc_transacted_total", "total_txs", "lifetime_in_blocks"],
    )
    w_edges = pd.read_parquet(
        PROCESSED_DIR / "addr_edges.parquet",
        columns=["src", "dst", "weight"],
    )
    n_w = len(w_df)
    w_map = pd.Series(np.arange(n_w, dtype=np.int32), index=w_df["node_id"].to_numpy())
    ws = w_map.reindex(w_edges["src"].to_numpy()).to_numpy(dtype=np.int32)
    wd = w_map.reindex(w_edges["dst"].to_numpy()).to_numpy(dtype=np.int32)
    ww = w_edges["weight"].to_numpy(dtype=np.float64)

    g_w = ig.Graph(n=n_w, edges=np.column_stack((ws, wd)), directed=True)
    g_w_undir = g_w.as_undirected(mode="collapse").simplify(multiple=True, loops=True)

    w_df["in_degree"] = np.asarray(g_w.indegree(), dtype=np.float32)
    w_df["out_degree"] = np.asarray(g_w.outdegree(), dtype=np.float32)
    w_df["pagerank_weighted"] = np.asarray(
        g_w.pagerank(damping=0.85, weights=ww.tolist()), dtype=np.float32
    )
    w_df["k_core"] = np.asarray(g_w_undir.coreness(), dtype=np.float32)

    w_metrics = {
        col: _class_comparison_stats(w_df, col)
        for col in ("in_degree", "out_degree", "pagerank_weighted", "k_core")
    }
    max_w_kcore = int(w_df["k_core"].max())
    top_illicit_wallets = (
        w_df[w_df["label"] == CLASS_ILLICIT]
        .sort_values("pagerank_weighted", ascending=False)
        .head(10)[["address", "btc_transacted_total", "total_txs", "in_degree", "out_degree", "k_core", "pagerank_weighted"]]
        .to_dict(orient="records")
    )

    results["wallet_actor_graph"] = {
        "runtime_sec": round(time.perf_counter() - t_w, 3),
        "max_k_core_degeneracy": max_w_kcore,
        "metric_comparisons": w_metrics,
        "top_10_illicit_wallet_actors": top_illicit_wallets,
    }
    results["total_centrality_sec"] = round(time.perf_counter() - t0, 3)

    (METRICS_DIR / "centrality_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    logger.info(
        "Centrality analysis completed in %.2fs (Wallet max k-core=%d).",
        results["total_centrality_sec"],
        max_w_kcore,
    )
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_centrality_analysis()
