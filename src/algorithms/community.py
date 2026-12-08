"""Community Detection & Illicit Money-Laundering Ring Discovery (Louvain, Leiden, LPA, WCC)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.config import CLASS_ILLICIT, CLASS_LICIT, METRICS_DIR, PROCESSED_DIR, RANDOM_SEED, ensure_directories

logger = logging.getLogger(__name__)


def _evaluate_partition(
    name: str,
    g_undir: ig.Graph,
    membership: np.ndarray,
    labels: np.ndarray,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    runtime_sec: float,
) -> Dict[str, Any]:
    """Compute Modularity Q, Volume-Weighted Conductance, Coverage, Labeled Purity, NMI, and AML Ring Enrichment."""
    n_nodes = len(membership)
    modularity = float(g_undir.modularity(membership.tolist()))

    # Vectorized edge cut & volume conductance computation across all communities
    non_loop = src_idx != dst_idx
    u = src_idx[non_loop]
    v = dst_idx[non_loop]
    cu = membership[u]
    cv = membership[v]

    same_comm = cu == cv
    internal_edges = int(same_comm.sum())
    total_edges = max(len(u), 1)
    coverage = internal_edges / total_edges

    # Volume of each community = sum of undirected degrees of its members
    deg = np.asarray(g_undir.degree(), dtype=np.float64)
    total_vol = max(float(deg.sum()), 1.0)
    num_comms = int(membership.max()) + 1

    comm_sizes = np.bincount(membership, minlength=num_comms)
    comm_vols = np.bincount(membership, weights=deg, minlength=num_comms)

    # Boundary cut edges: undirected edge (u, v) crossing cu != cv contributes 1 cut to cu and 1 cut to cv
    cross_u = cu[~same_comm]
    cross_v = cv[~same_comm]
    cut_counts = np.bincount(cross_u, minlength=num_comms) + np.bincount(cross_v, minlength=num_comms)

    valid_c = (comm_sizes >= 2) & (comm_vols > 0) & ((total_vol - comm_vols) > 0)
    if int(valid_c.sum()) > 0:
        denom = np.minimum(comm_vols[valid_c], total_vol - comm_vols[valid_c])
        conductances = cut_counts[valid_c] / np.maximum(denom, 1.0)
        mean_conductance = float(np.mean(conductances))
        vol_weighted_conductance = float(
            np.average(conductances, weights=comm_vols[valid_c])
        )
    else:
        mean_conductance = 0.0
        vol_weighted_conductance = 0.0

    # Ground-truth evaluation on labeled subset (Illicit=1 vs Licit=2)
    known_mask = np.isin(labels, [CLASS_ILLICIT, CLASS_LICIT])
    c_known = membership[known_mask]
    y_known = labels[known_mask]

    illicit_per_comm = np.bincount(
        c_known[y_known == CLASS_ILLICIT], minlength=num_comms
    )
    licit_per_comm = np.bincount(
        c_known[y_known == CLASS_LICIT], minlength=num_comms
    )
    labeled_per_comm = illicit_per_comm + licit_per_comm
    majority_correct = np.maximum(illicit_per_comm, licit_per_comm).sum()
    labeled_purity = float(majority_correct / max(len(y_known), 1))

    nmi = float(normalized_mutual_info_score(y_known, c_known))
    ari = float(adjusted_rand_score(y_known, c_known))

    # High-risk laundering ring discovery: communities with >= 10 labeled nodes and >= 80% illicit concentration
    ring_mask = (labeled_per_comm >= 10) & (
        (illicit_per_comm / np.maximum(labeled_per_comm, 1)) >= 0.80
    )
    num_illicit_rings = int(ring_mask.sum())
    illicit_captured_in_rings = int(illicit_per_comm[ring_mask].sum())
    total_illicit = max(int((y_known == CLASS_ILLICIT).sum()), 1)
    ring_recall = illicit_captured_in_rings / total_illicit

    non_empty_sizes = comm_sizes[comm_sizes > 0]
    return {
        "algorithm": name,
        "runtime_sec": round(runtime_sec, 3),
        "num_communities": int(len(non_empty_sizes)),
        "communities_ge_10_nodes": int((non_empty_sizes >= 10).sum()),
        "largest_community_size": int(non_empty_sizes.max()),
        "largest_community_fraction": round(float(non_empty_sizes.max() / max(n_nodes, 1)), 5),
        "median_community_size": float(np.median(non_empty_sizes)),
        "modularity_Q": round(modularity, 5),
        "coverage": round(coverage, 5),
        "mean_conductance": round(mean_conductance, 5),
        "volume_weighted_conductance": round(vol_weighted_conductance, 5),
        "labeled_class_purity": round(labeled_purity, 5),
        "nmi_with_aml_labels": round(nmi, 5),
        "ari_with_aml_labels": round(ari, 5),
        "high_purity_illicit_rings_detected": num_illicit_rings,
        "illicit_nodes_in_high_purity_rings": illicit_captured_in_rings,
        "illicit_ring_capture_rate": round(ring_recall, 4),
    }


def run_community_detection() -> Dict[str, Any]:
    """Compare Louvain, Leiden (Modularity & CPM), Label Propagation, and WCC across Tx and Wallet networks."""
    ensure_directories()
    t0 = time.perf_counter()
    report: Dict[str, Any] = {"transaction_graph_comparison": [], "wallet_laundering_rings": {}}

    # -------------------------------------------------------------------------
    # 1. Multi-Algorithm Benchmark on Transaction Flow Graph (203,769 nodes)
    # -------------------------------------------------------------------------
    logger.info("Comparing Louvain, Leiden, LPA, and WCC on Transaction Flow Graph...")
    tx_df = pd.read_parquet(
        PROCESSED_DIR / "tx_nodes.parquet",
        columns=["node_id", "time_step", "label", "total_BTC"],
    )
    tx_edges = pd.read_parquet(
        PROCESSED_DIR / "tx_edges.parquet",
        columns=["src", "dst"],
    )
    n_tx = len(tx_df)
    labels = tx_df["label"].to_numpy(dtype=np.int8)
    id_map = pd.Series(np.arange(n_tx, dtype=np.int32), index=tx_df["node_id"].to_numpy())
    s_idx = id_map.reindex(tx_edges["src"].to_numpy()).to_numpy(dtype=np.int32)
    d_idx = id_map.reindex(tx_edges["dst"].to_numpy()).to_numpy(dtype=np.int32)

    g_dir = ig.Graph(n=n_tx, edges=list(zip(s_idx.tolist(), d_idx.tolist())), directed=True)
    g_undir = g_dir.as_undirected(mode="collapse").simplify(multiple=True, loops=True)
    undir_edges = np.asarray(g_undir.get_edgelist(), dtype=np.int32)
    u_src, u_dst = undir_edges[:, 0], undir_edges[:, 1]

    # Algorithm 1: Weakly Connected Components (Baseline topological partition = 49 temporal snapshots)
    ts = time.perf_counter()
    wcc_mem = np.asarray(g_undir.connected_components().membership, dtype=np.int32)
    report["transaction_graph_comparison"].append(
        _evaluate_partition("Connected Components (WCC Baseline)", g_undir, wcc_mem, labels, u_src, u_dst, time.perf_counter() - ts)
    )

    # Algorithm 2: Louvain Multi-Level Modularity
    ts = time.perf_counter()
    louvain_part = g_undir.community_multilevel()
    louvain_mem = np.asarray(louvain_part.membership, dtype=np.int32)
    report["transaction_graph_comparison"].append(
        _evaluate_partition("Louvain Modularity", g_undir, louvain_mem, labels, u_src, u_dst, time.perf_counter() - ts)
    )

    # Algorithm 3: Leiden Modularity Optimization
    ts = time.perf_counter()
    leiden_mod_part = leidenalg.find_partition(
        g_undir, leidenalg.ModularityVertexPartition, seed=RANDOM_SEED, n_iterations=10
    )
    leiden_mem = np.asarray(leiden_mod_part.membership, dtype=np.int32)
    report["transaction_graph_comparison"].append(
        _evaluate_partition("Leiden (Modularity)", g_undir, leiden_mem, labels, u_src, u_dst, time.perf_counter() - ts)
    )

    # Algorithm 4: Leiden Constant Potts Model (CPM, fine resolution gamma=0.005 for micro-laundering rings)
    ts = time.perf_counter()
    leiden_cpm_part = leidenalg.find_partition(
        g_undir,
        leidenalg.CPMVertexPartition,
        resolution_parameter=0.005,
        seed=RANDOM_SEED,
        n_iterations=8,
    )
    leiden_cpm_mem = np.asarray(leiden_cpm_part.membership, dtype=np.int32)
    report["transaction_graph_comparison"].append(
        _evaluate_partition("Leiden (CPM Fine-Ring Resolution)", g_undir, leiden_cpm_mem, labels, u_src, u_dst, time.perf_counter() - ts)
    )

    # Algorithm 5: Asynchronous Label Propagation (LPA)
    ts = time.perf_counter()
    lpa_part = g_undir.community_label_propagation()
    lpa_mem = np.asarray(lpa_part.membership, dtype=np.int32)
    report["transaction_graph_comparison"].append(
        _evaluate_partition("Label Propagation (Asynchronous LPA)", g_undir, lpa_mem, labels, u_src, u_dst, time.perf_counter() - ts)
    )

    # Export leakage-free community structural statistics (ONLY structural size & density of node's Leiden community — NEVER labels!)
    leiden_sizes = np.bincount(leiden_mem)
    cpm_sizes = np.bincount(leiden_cpm_mem)
    lpa_sizes = np.bincount(lpa_mem)

    tx_comm_df = pd.DataFrame(
        {
            "node_id": tx_df["node_id"],
            "leiden_comm_id": leiden_mem,
            "leiden_comm_size": leiden_sizes[leiden_mem].astype(np.float32),
            "leiden_cpm_comm_id": leiden_cpm_mem,
            "leiden_cpm_comm_size": cpm_sizes[leiden_cpm_mem].astype(np.float32),
            "lpa_comm_id": lpa_mem,
            "lpa_comm_size": lpa_sizes[lpa_mem].astype(np.float32),
        }
    )
    tx_comm_df.to_parquet(PROCESSED_DIR / "tx_communities.parquet", index=False)

    # Extract top 12 highest-risk Leiden communities for report & visualization
    tx_df["leiden_comm_id"] = leiden_mem
    comm_profile = (
        tx_df.groupby("leiden_comm_id")
        .agg(
            total_nodes=("node_id", "count"),
            illicit_nodes=("label", lambda s: int((s == CLASS_ILLICIT).sum())),
            licit_nodes=("label", lambda s: int((s == CLASS_LICIT).sum())),
            total_btc=("total_BTC", "sum"),
            dominant_time_step=("time_step", "median"),
        )
        .reset_index()
    )
    comm_profile["labeled_nodes"] = comm_profile["illicit_nodes"] + comm_profile["licit_nodes"]
    comm_profile["illicit_purity"] = comm_profile["illicit_nodes"] / np.maximum(
        comm_profile["labeled_nodes"], 1
    )
    top_illicit_tx_rings = (
        comm_profile[comm_profile["labeled_nodes"] >= 15]
        .sort_values(["illicit_purity", "illicit_nodes"], ascending=[False, False])
        .head(12)
        .round(4)
        .to_dict(orient="records")
    )
    report["top_12_illicit_tx_communities"] = top_illicit_tx_rings

    # -------------------------------------------------------------------------
    # 2. Cross-Timestep Laundering Ring Discovery on 822.9K-Node Wallet Graph
    # -------------------------------------------------------------------------
    logger.info("Running Louvain community clustering on 822.9K-node Wallet Actor Graph...")
    tw = time.perf_counter()
    w_df = pd.read_parquet(
        PROCESSED_DIR / "wallet_nodes.parquet",
        columns=["node_id", "address", "label", "first_time_step", "last_time_step", "btc_transacted_total"],
    )
    w_edges = pd.read_parquet(PROCESSED_DIR / "addr_edges.parquet", columns=["src", "dst"])
    nw = len(w_df)
    w_map = pd.Series(np.arange(nw, dtype=np.int32), index=w_df["node_id"].to_numpy())
    ws = w_map.reindex(w_edges["src"].to_numpy()).to_numpy(dtype=np.int32)
    wd = w_map.reindex(w_edges["dst"].to_numpy()).to_numpy(dtype=np.int32)

    gw = ig.Graph(n=nw, edges=np.column_stack((ws, wd)), directed=False).simplify(
        multiple=True, loops=True
    )
    w_louvain = gw.community_multilevel()
    w_mem = np.asarray(w_louvain.membership, dtype=np.int32)
    w_mod = float(gw.modularity(w_mem.tolist()))
    w_sec = round(time.perf_counter() - tw, 3)

    w_df["comm_id"] = w_mem
    w_comm_agg = (
        w_df.groupby("comm_id")
        .agg(
            size=("node_id", "count"),
            illicit=("label", lambda s: int((s == CLASS_ILLICIT).sum())),
            licit=("label", lambda s: int((s == CLASS_LICIT).sum())),
            min_step=("first_time_step", "min"),
            max_step=("last_time_step", "max"),
            total_btc=("btc_transacted_total", "sum"),
        )
        .reset_index()
    )
    w_comm_agg["labeled"] = w_comm_agg["illicit"] + w_comm_agg["licit"]
    w_comm_agg["illicit_ratio"] = w_comm_agg["illicit"] / np.maximum(w_comm_agg["labeled"], 1)
    w_comm_agg["temporal_span_steps"] = w_comm_agg["max_step"] - w_comm_agg["min_step"] + 1

    cross_step_rings = w_comm_agg[(w_comm_agg["labeled"] >= 20) & (w_comm_agg["illicit_ratio"] >= 0.80)]
    report["wallet_laundering_rings"] = {
        "algorithm": "Louvain Multilevel on 822.9K-Node Wallet Actor Graph",
        "runtime_sec": w_sec,
        "num_communities": int(len(w_comm_agg)),
        "modularity_Q": round(w_mod, 5),
        "high_purity_wallet_rings_ge20_labeled": int(len(cross_step_rings)),
        "multi_timestep_persistent_illicit_rings": int(
            (cross_step_rings["temporal_span_steps"] >= 3).sum()
        ),
        "top_10_cross_temporal_illicit_wallet_rings": (
            cross_step_rings.sort_values(["illicit", "temporal_span_steps"], ascending=[False, False])
            .head(10)
            .round(4)
            .to_dict(orient="records")
        ),
    }

    report["total_community_sec"] = round(time.perf_counter() - t0, 3)
    (METRICS_DIR / "community_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info(
        "Community detection completed in %.2fs | Wallet Modularity Q=%.4f.",
        report["total_community_sec"],
        w_mod,
    )
    return report


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_community_detection()
