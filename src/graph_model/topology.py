"""Baseline structural topology metrics across Transaction, Wallet, and Heterogeneous graph layers."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, Tuple

import igraph as ig
import numpy as np
import pandas as pd

from src.config import CLASS_ILLICIT, CLASS_LICIT, METRICS_DIR, PROCESSED_DIR, RANDOM_SEED, ensure_directories
from src.graph_model.schema import export_schema_spec

logger = logging.getLogger(__name__)


def _fit_power_law_mle(degrees: np.ndarray, k_min: int = 2) -> Dict[str, float]:
    """Estimate discrete power-law exponent alpha via Clauset-Shalizi-Newman continuous approximation MLE."""
    tail = degrees[degrees >= k_min].astype(np.float64)
    if len(tail) < 20:
        return {"alpha": float("nan"), "k_min": float(k_min), "tail_n": float(len(tail))}
    denom = np.sum(np.log(tail / (k_min - 0.5)))
    alpha = 1.0 + len(tail) / max(denom, 1e-12)
    sigma = (alpha - 1.0) / np.sqrt(len(tail))
    return {
        "alpha": round(float(alpha), 4),
        "std_err": round(float(sigma), 4),
        "k_min": int(k_min),
        "tail_n": int(len(tail)),
    }


def _sampled_path_metrics(g: ig.Graph, num_landmarks: int = 48, seed: int = RANDOM_SEED) -> Dict[str, float]:
    """Compute lower-bound effective diameter and average shortest path length on the Giant WCC via multi-source BFS."""
    wcc = g.connected_components(mode="weak")
    if len(wcc) == 0:
        return {"giant_wcc_sampled_avg_path": 0.0, "giant_wcc_effective_p90_diameter": 0.0, "giant_wcc_lower_bound_diameter": 0}

    giant = wcc.giant().as_undirected(mode="collapse")
    n_giant = giant.vcount()
    if n_giant <= 1:
        return {"giant_wcc_sampled_avg_path": 0.0, "giant_wcc_effective_p90_diameter": 0.0, "giant_wcc_lower_bound_diameter": 0}

    rng = np.random.default_rng(seed)
    k = min(num_landmarks, n_giant)
    sources = rng.choice(n_giant, size=k, replace=False).tolist()
    dist_matrix = np.asarray(giant.distances(source=sources), dtype=np.float64)
    finite_dists = dist_matrix[np.isfinite(dist_matrix) & (dist_matrix > 0)]

    if len(finite_dists) == 0:
        return {"giant_wcc_sampled_avg_path": 0.0, "giant_wcc_effective_p90_diameter": 0.0, "giant_wcc_lower_bound_diameter": 0}

    # Perform 2-step double-sweep from the farthest discovered node for tighter diameter lower bound
    max_flat_idx = int(np.argmax(np.where(np.isfinite(dist_matrix), dist_matrix, -1)))
    farthest_node = max_flat_idx % n_giant
    sweep_dists = np.asarray(giant.distances(source=[farthest_node])[0], dtype=np.float64)
    sweep_finite = sweep_dists[np.isfinite(sweep_dists)]
    lb_diam = int(np.max(sweep_finite)) if len(sweep_finite) > 0 else int(np.max(finite_dists))

    return {
        "giant_wcc_sampled_avg_path": round(float(np.mean(finite_dists)), 4),
        "giant_wcc_effective_p90_diameter": round(float(np.percentile(finite_dists, 90)), 4),
        "giant_wcc_lower_bound_diameter": lb_diam,
    }


def _compute_homophily(
    labels: np.ndarray,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
) -> Dict[str, Any]:
    """Compute label homophily and cross-class edge mixing on known Illicit (1) and Licit (2) endpoints."""
    src_lbl = labels[src_idx]
    dst_lbl = labels[dst_idx]
    non_loop = src_idx != dst_idx
    src_lbl = src_lbl[non_loop]
    dst_lbl = dst_lbl[non_loop]

    known_mask = np.isin(src_lbl, [CLASS_ILLICIT, CLASS_LICIT]) & np.isin(
        dst_lbl, [CLASS_ILLICIT, CLASS_LICIT]
    )
    if int(known_mask.sum()) == 0:
        return {"known_labeled_edges": 0, "edge_homophily": None}

    s_k = src_lbl[known_mask]
    d_k = dst_lbl[known_mask]
    same = int((s_k == d_k).sum())
    total_k = int(len(s_k))

    ii = int(((s_k == CLASS_ILLICIT) & (d_k == CLASS_ILLICIT)).sum())
    il = int(((s_k == CLASS_ILLICIT) & (d_k == CLASS_LICIT)).sum())
    li = int(((s_k == CLASS_LICIT) & (d_k == CLASS_ILLICIT)).sum())
    ll = int(((s_k == CLASS_LICIT) & (d_k == CLASS_LICIT)).sum())

    return {
        "known_labeled_edges": total_k,
        "edge_homophily": round(same / total_k, 4),
        "illicit_to_illicit": ii,
        "illicit_to_licit": il,
        "licit_to_illicit": li,
        "licit_to_licit": ll,
        "illicit_out_homophily": round(ii / max(ii + il, 1), 4),
    }


def _analyze_layer(
    name: str,
    node_ids: pd.Series,
    labels: np.ndarray,
    edges_src: pd.Series,
    edges_dst: pd.Series,
    num_landmarks: int = 36,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Construct igraph directed graph for a layer and extract rigorous structural metrics + degree histograms."""
    t0 = time.perf_counter()
    n_nodes = len(node_ids)
    id_to_idx = pd.Series(np.arange(n_nodes, dtype=np.int32), index=node_ids.to_numpy())

    src_idx = id_to_idx.reindex(edges_src.to_numpy()).to_numpy()
    dst_idx = id_to_idx.reindex(edges_dst.to_numpy()).to_numpy()
    valid = (~np.isnan(src_idx)) & (~np.isnan(dst_idx))
    src_idx = src_idx[valid].astype(np.int32)
    dst_idx = dst_idx[valid].astype(np.int32)

    edge_array = np.column_stack((src_idx, dst_idx))
    g = ig.Graph(n=n_nodes, edges=edge_array, directed=True)

    n_edges = g.ecount()
    self_loops = int((src_idx == dst_idx).sum())
    density = n_edges / max(n_nodes * (n_nodes - 1), 1)

    in_deg = np.asarray(g.indegree(), dtype=np.int32)
    out_deg = np.asarray(g.outdegree(), dtype=np.int32)
    tot_deg = in_deg + out_deg

    wcc = g.connected_components(mode="weak")
    scc = g.connected_components(mode="strong")
    wcc_sizes = np.asarray(wcc.sizes(), dtype=np.int32)
    scc_sizes = np.asarray(scc.sizes(), dtype=np.int32)

    # Undirected simple projection for exact Chiba-Nishizeki C-level triangle listing & vectorized clustering
    g_undir = g.as_undirected(mode="collapse")
    g_simple = g_undir.simplify(multiple=True, loops=True)
    deg_simple = np.asarray(g_simple.degree(), dtype=np.float64)
    wedges_per_node = 0.5 * deg_simple * (deg_simple - 1.0)
    total_wedges = float(np.sum(wedges_per_node))

    tris = g_simple.list_triangles()
    triangle_count = len(tris)
    global_clustering = (3.0 * triangle_count / total_wedges) if total_wedges > 0 else 0.0

    if triangle_count > 0:
        tri_flat = np.asarray(tris, dtype=np.int32).ravel()
        tri_per_node = np.bincount(tri_flat, minlength=n_nodes).astype(np.float64)
        local_cc = np.where(wedges_per_node > 0, tri_per_node / np.maximum(wedges_per_node, 1.0), 0.0)
        avg_local_clustering = float(np.mean(local_cc))
    else:
        avg_local_clustering = 0.0

    assortativity_deg = float(g_simple.assortativity_degree(directed=False))
    reciprocity = float(g.reciprocity(ignore_loops=True))
    path_stats = _sampled_path_metrics(g, num_landmarks=num_landmarks)
    homophily = _compute_homophily(labels, src_idx, dst_idx)

    metrics = {
        "layer_name": name,
        "num_nodes": int(n_nodes),
        "num_edges": int(n_edges),
        "self_loops": self_loops,
        "isolated_nodes": int((tot_deg == 0).sum()),
        "density": float(f"{density:.6e}"),
        "reciprocity": round(reciprocity, 5),
        "degree_assortativity": round(assortativity_deg, 5) if not np.isnan(assortativity_deg) else 0.0,
        "degree_summary": {
            "mean_in_out": round(float(in_deg.mean()), 4),
            "mean_total": round(float(tot_deg.mean()), 4),
            "median_total": float(np.median(tot_deg)),
            "p90_total": float(np.percentile(tot_deg, 90)),
            "p99_total": float(np.percentile(tot_deg, 99)),
            "max_in_degree": int(in_deg.max()),
            "max_out_degree": int(out_deg.max()),
            "max_total_degree": int(tot_deg.max()),
        },
        "power_law_in_degree": _fit_power_law_mle(in_deg, k_min=2),
        "power_law_out_degree": _fit_power_law_mle(out_deg, k_min=2),
        "power_law_total_degree": _fit_power_law_mle(tot_deg, k_min=2),
        "connected_components": {
            "num_wcc": int(len(wcc_sizes)),
            "giant_wcc_size": int(wcc_sizes.max()) if len(wcc_sizes) else 0,
            "giant_wcc_fraction": round(float(wcc_sizes.max() / max(n_nodes, 1)), 5),
            "median_wcc_size": float(np.median(wcc_sizes)) if len(wcc_sizes) else 0.0,
            "num_scc": int(len(scc_sizes)),
            "giant_scc_size": int(scc_sizes.max()) if len(scc_sizes) else 0,
            "non_trivial_scc_count": int((scc_sizes > 1).sum()),
        },
        "clustering_and_triangles": {
            "global_transitivity": round(global_clustering, 5),
            "avg_local_clustering": round(avg_local_clustering, 5),
            "triangle_count": triangle_count,
        },
        "distance_metrics": path_stats,
        "label_homophily": homophily,
        "analysis_time_sec": round(time.perf_counter() - t0, 3),
    }

    # Pre-aggregate compact degree frequency curves for visualization
    in_vals, in_counts = np.unique(in_deg[in_deg > 0], return_counts=True)
    out_vals, out_counts = np.unique(out_deg[out_deg > 0], return_counts=True)
    wcc_vals, wcc_counts = np.unique(wcc_sizes, return_counts=True)
    distributions = {
        "in_degree_freq": [in_vals.tolist(), in_counts.tolist()],
        "out_degree_freq": [out_vals.tolist(), out_counts.tolist()],
        "wcc_size_freq": [wcc_vals.tolist(), wcc_counts.tolist()],
    }

    logger.info(
        "Topology [%s]: |V|=%d, |E|=%d, WCC=%d (Giant=%.2f%%), Triangles=%d, Homophily=%s (%.2fs)",
        name,
        n_nodes,
        n_edges,
        len(wcc_sizes),
        100.0 * metrics["connected_components"]["giant_wcc_fraction"],
        triangle_count,
        homophily.get("edge_homophily"),
        metrics["analysis_time_sec"],
    )
    return metrics, distributions


def compute_all_topology_metrics() -> Dict[str, Any]:
    """Export formal graph schema and compute baseline structural topology across all 3 graph representations."""
    ensure_directories()
    export_schema_spec()

    tx_nodes = pd.read_parquet(PROCESSED_DIR / "tx_nodes.parquet", columns=["node_id", "label"])
    tx_edges = pd.read_parquet(PROCESSED_DIR / "tx_edges.parquet", columns=["src", "dst"])

    wallet_nodes = pd.read_parquet(PROCESSED_DIR / "wallet_nodes.parquet", columns=["node_id", "label"])
    addr_edges = pd.read_parquet(PROCESSED_DIR / "addr_edges.parquet", columns=["src", "dst"])

    hetero_v = pd.read_parquet(PROCESSED_DIR / "hetero_vertices.parquet", columns=["id", "label"])
    hetero_e = pd.read_parquet(PROCESSED_DIR / "hetero_edges.parquet", columns=["src", "dst"])

    tx_m, tx_dist = _analyze_layer(
        "Transaction_Flow_Graph",
        tx_nodes["node_id"],
        tx_nodes["label"].to_numpy(),
        tx_edges["src"],
        tx_edges["dst"],
        num_landmarks=64,
    )
    addr_m, addr_dist = _analyze_layer(
        "Wallet_Actor_Graph",
        wallet_nodes["node_id"],
        wallet_nodes["label"].to_numpy(),
        addr_edges["src"],
        addr_edges["dst"],
        num_landmarks=32,
    )
    het_m, het_dist = _analyze_layer(
        "Unified_Heterogeneous_Multigraph",
        hetero_v["id"],
        hetero_v["label"].to_numpy(),
        hetero_e["src"],
        hetero_e["dst"],
        num_landmarks=32,
    )

    report = {
        "layers": {
            "transaction_graph": tx_m,
            "wallet_graph": addr_m,
            "heterogeneous_graph": het_m,
        }
    }
    (METRICS_DIR / "topology_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (METRICS_DIR / "degree_distributions.json").write_text(
        json.dumps(
            {
                "transaction_graph": tx_dist,
                "wallet_graph": addr_dist,
                "heterogeneous_graph": het_dist,
            }
        ),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    compute_all_topology_metrics()
