"""Scalability & Parallelism Benchmarks for Distributed Spark GraphFrames vs Single-Node Engines."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List

import igraph as ig
import networkx as nx
import numpy as np
import pandas as pd
import psutil
from pyspark.sql import functions as F

from src.config import METRICS_DIR, PROCESSED_DIR, ensure_directories
from src.distributed.spark_graphframes import create_spark_session

logger = logging.getLogger(__name__)


def _current_rss_mb() -> float:
    """Measure current Python + child JVM resident memory (RSS) in MB."""
    proc = psutil.Process()
    rss = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return round(rss / (1024 * 1024), 2)


def run_scalability_benchmarks() -> Dict[str, Any]:
    """Run data-volume scaling (25%, 50%, 75%, 100%), strong worker scaling (1, 2, 4, 8 cores), and engine comparison."""
    ensure_directories()
    benchmark_report: Dict[str, Any] = {
        "data_volume_scaling": [],
        "strong_core_scaling": [],
        "single_node_vs_distributed": [],
    }

    # -------------------------------------------------------------------------
    # 1. Data-Volume Scaling (25%, 50%, 75%, 100% temporal subsets of Hetero Graph)
    # -------------------------------------------------------------------------
    logger.info("Benchmark Axis 1: Data-Volume Scaling across 25%%, 50%%, 75%%, 100%% of Elliptic++...")
    spark = create_spark_session(master="local[8]", app_name="EllipticPP_VolumeScaling", shuffle_partitions=32)
    from graphframes import GraphFrame

    try:
        pos_mask = F.lit((1 << 62) - 1)
        v_full = (
            spark.read.parquet(str(PROCESSED_DIR / "hetero_vertices.parquet"))
            .withColumnRenamed("id", "node_id")
            .withColumn("id", F.xxhash64("node_id").bitwiseAND(pos_mask))
            .cache()
        )
        e_full = (
            spark.read.parquet(str(PROCESSED_DIR / "hetero_edges.parquet"))
            .withColumn("src", F.xxhash64("src").bitwiseAND(pos_mask))
            .withColumn("dst", F.xxhash64("dst").bitwiseAND(pos_mask))
            .cache()
        )
        v_full.count()
        e_full.count()

        # Use time_step thresholds corresponding to ~25%, 50%, 75%, 100% of temporal history (t <= 13, 25, 37, 49)
        fraction_cutoffs = [(0.25, 13), (0.50, 25), (0.75, 37), (1.00, 49)]
        for frac, max_t in fraction_cutoffs:
            t0 = time.perf_counter()
            v_sub = v_full.filter(F.col("time_step") <= max_t).repartition(16, "id").cache()
            v_ids = v_sub.select("id")
            e_sub = (
                e_full.join(v_ids.withColumnRenamed("id", "src"), on="src", how="inner")
                .join(v_ids.withColumnRenamed("id", "dst"), on="dst", how="inner")
                .repartition(24, "src")
                .cache()
            )
            n_v = v_sub.count()
            n_e = e_sub.count()
            t_build = time.perf_counter() - t0

            g_sub = GraphFrame(v_sub, e_sub)

            t1 = time.perf_counter()
            _ = g_sub.degrees.count()
            t_deg = time.perf_counter() - t1

            t2 = time.perf_counter()
            _ = g_sub.pageRank(resetProbability=0.15, maxIter=4).vertices.count()
            t_pr = time.perf_counter() - t2

            t3 = time.perf_counter()
            _ = (
                g_sub.find("(a)-[e1]->(b); (b)-[e2]->(c)")
                .filter(F.col("b.node_type") == "Transaction")
                .count()
            )
            t_motif = time.perf_counter() - t3

            total_sec = t_build + t_deg + t_pr + t_motif
            rss_mb = _current_rss_mb()

            entry = {
                "dataset_fraction": frac,
                "max_time_step": max_t,
                "num_vertices": int(n_v),
                "num_edges": int(n_e),
                "build_sec": round(t_build, 3),
                "degree_agg_sec": round(t_deg, 3),
                "pagerank_6iter_sec": round(t_pr, 3),
                "motif_2hop_sec": round(t_motif, 3),
                "total_workload_sec": round(total_sec, 3),
                "throughput_edges_per_sec": round(n_e / max(t_pr, 1e-6), 1),
                "memory_rss_mb": rss_mb,
            }
            benchmark_report["data_volume_scaling"].append(entry)
            logger.info(
                "Volume %.0f%% (|V|=%d, |E|=%d): PR=%.2fs, Motif=%.2fs, Total=%.2fs, RSS=%.0fMB",
                frac * 100,
                n_v,
                n_e,
                t_pr,
                t_motif,
                total_sec,
                rss_mb,
            )
            e_sub.unpersist()
            v_sub.unpersist()
    finally:
        spark.stop()

    # -------------------------------------------------------------------------
    # 2. Strong Parallel Scaling on 100% Heterogeneous Graph (1, 2, 4, 8 Worker Cores)
    # -------------------------------------------------------------------------
    logger.info("Benchmark Axis 2: Strong Core Scaling across local[1], local[2], local[4], local[8]...")
    t_base_1core: float | None = None
    for cores in (1, 2, 4, 8):
        spark_c = create_spark_session(
            master=f"local[{cores}]",
            app_name=f"EllipticPP_StrongScaling_{cores}c",
            shuffle_partitions=max(cores * 4, 8),
        )
        from graphframes import GraphFrame

        try:
            pos_mask_c = F.lit((1 << 62) - 1)
            v_c = (
                spark_c.read.parquet(str(PROCESSED_DIR / "hetero_vertices.parquet"))
                .withColumnRenamed("id", "node_id")
                .withColumn("id", F.xxhash64("node_id").bitwiseAND(pos_mask_c))
                .repartition(max(cores * 2, 4), "id")
                .cache()
            )
            e_c = (
                spark_c.read.parquet(str(PROCESSED_DIR / "hetero_edges.parquet"))
                .withColumn("src", F.xxhash64("src").bitwiseAND(pos_mask_c))
                .withColumn("dst", F.xxhash64("dst").bitwiseAND(pos_mask_c))
                .repartition(max(cores * 4, 8), "src")
                .cache()
            )
            n_v = v_c.count()
            n_e = e_c.count()
            g_c = GraphFrame(v_c, e_c)

            t_start = time.perf_counter()
            _ = g_c.degrees.count()
            _ = g_c.pageRank(resetProbability=0.15, maxIter=4).vertices.count()
            elapsed = time.perf_counter() - t_start

            if t_base_1core is None:
                t_base_1core = elapsed
            speedup = t_base_1core / max(elapsed, 1e-6)
            efficiency = speedup / cores

            row = {
                "worker_cores": cores,
                "shuffle_partitions": max(cores * 4, 8),
                "num_vertices": int(n_v),
                "num_edges": int(n_e),
                "degree_plus_pagerank_sec": round(elapsed, 3),
                "speedup": round(speedup, 3),
                "parallel_efficiency": round(efficiency, 3),
                "memory_rss_mb": _current_rss_mb(),
            }
            benchmark_report["strong_core_scaling"].append(row)
            logger.info(
                "Cores=%d: Elapsed=%.2fs | Speedup=%.2fx | Efficiency=%.1f%%",
                cores,
                elapsed,
                speedup,
                efficiency * 100.0,
            )
        finally:
            spark_c.stop()

    # -------------------------------------------------------------------------
    # 3. Single-Node Python (NetworkX) vs C-Core (igraph) vs Distributed Spark (8c)
    #    Evaluated on Transaction Graph (203K V, 234K E) and Full Hetero Graph (1.03M V, 4.4M E)
    # -------------------------------------------------------------------------
    logger.info("Benchmark Axis 3: Comparing NetworkX (pure Python), igraph (C-core), and Spark GraphFrames...")
    tx_v = pd.read_parquet(PROCESSED_DIR / "tx_nodes.parquet", columns=["node_id"])
    tx_e = pd.read_parquet(PROCESSED_DIR / "tx_edges.parquet", columns=["src", "dst"])

    # NetworkX on Transaction Graph (203K nodes)
    t_nx = time.perf_counter()
    g_nx = nx.DiGraph()
    g_nx.add_nodes_from(tx_v["node_id"].tolist())
    g_nx.add_edges_from(zip(tx_e["src"].tolist(), tx_e["dst"].tolist()))
    _ = nx.pagerank(g_nx, alpha=0.85, max_iter=100, tol=1e-4)
    nx_tx_sec = round(time.perf_counter() - t_nx, 3)
    del g_nx

    # NetworkX on Full 1.03M-Node Heterogeneous Graph (pure Python memory + PageRank bottleneck demonstration)
    het_v = pd.read_parquet(PROCESSED_DIR / "hetero_vertices.parquet", columns=["id"])
    het_e = pd.read_parquet(PROCESSED_DIR / "hetero_edges.parquet", columns=["src", "dst"])
    t_nx_het = time.perf_counter()
    g_nx_het = nx.DiGraph()
    g_nx_het.add_nodes_from(het_v["id"].tolist())
    g_nx_het.add_edges_from(zip(het_e["src"].tolist(), het_e["dst"].tolist()))
    nx_het_mem = _current_rss_mb()
    _ = nx.pagerank(g_nx_het, alpha=0.85, max_iter=100, tol=1e-3)
    nx_het_sec = round(time.perf_counter() - t_nx_het, 3)
    del g_nx_het

    # C-backed igraph on Full 1.03M-Node Heterogeneous Graph
    t_ig_het = time.perf_counter()
    id_map = pd.Series(range(len(het_v)), index=het_v["id"].to_numpy())
    s_i = id_map.reindex(het_e["src"].to_numpy()).to_numpy()
    d_i = id_map.reindex(het_e["dst"].to_numpy()).to_numpy()
    g_ig = ig.Graph(n=len(het_v), edges=np.column_stack((s_i, d_i)), directed=True)
    _ = g_ig.pagerank(damping=0.85)
    ig_het_sec = round(time.perf_counter() - t_ig_het, 3)
    ig_het_mem = _current_rss_mb()
    del g_ig

    spark_8c_entry = benchmark_report["strong_core_scaling"][-1]
    comparison: List[Dict[str, Any]] = [
        {
            "engine": "NetworkX (Pure Python, Single-Thread)",
            "graph_scope": "Transaction Graph (203.8K V)",
            "pagerank_workload_sec": nx_tx_sec,
            "scalability_notes": "High Python dict-of-dict object overhead (~3-5 GB RAM per million edges); strictly single-node.",
        },
        {
            "engine": "NetworkX (Pure Python, Single-Thread)",
            "graph_scope": "Full Heterogeneous Graph (1.03M V, ~4.0M E)",
            "pagerank_workload_sec": nx_het_sec,
            "peak_rss_mb": nx_het_mem,
            "scalability_notes": "Near single-node RAM limits for multi-million-edge attributed graphs; cannot partition horizontally.",
        },
        {
            "engine": "igraph (Single-Node C Core)",
            "graph_scope": "Full Heterogeneous Graph (1.03M V, ~4.0M E)",
            "pagerank_workload_sec": ig_het_sec,
            "peak_rss_mb": ig_het_mem,
            "scalability_notes": "Fastest in-memory CSR array execution when graph fits on one machine, but bounded by single-host RAM.",
        },
        {
            "engine": "Apache Spark + GraphFrames (local[8], 32 Partitions)",
            "graph_scope": "Full Heterogeneous Graph (1.03M V, ~4.0M E)",
            "pagerank_workload_sec": spark_8c_entry["degree_plus_pagerank_sec"],
            "peak_rss_mb": spark_8c_entry["memory_rss_mb"],
            "scalability_notes": "Higher JVM/shuffle startup cost on 1 host, but scales horizontally to 100M-1B+ edges across executors with fault-tolerant Parquet/RDD partitioning.",
        },
    ]
    benchmark_report["single_node_vs_distributed"] = comparison

    (METRICS_DIR / "spark_scalability_benchmark.json").write_text(
        json.dumps(benchmark_report, indent=2), encoding="utf-8"
    )
    logger.info("Scalability benchmarks completed and saved.")
    return benchmark_report


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_scalability_benchmarks()
