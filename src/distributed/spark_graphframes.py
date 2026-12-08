"""Apache Spark + GraphFrames distributed pipeline on the 1.03M-node Elliptic++ Heterogeneous Multigraph."""

from __future__ import annotations

import glob
import json
import logging
import os
import sys
import time
from typing import Any, Dict

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.config import (
    CLASS_ILLICIT,
    CLASS_LICIT,
    METRICS_DIR,
    PROCESSED_DIR,
    SPARK_CHECKPOINT_DIR,
    SparkConfig,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def create_spark_session(
    master: str = "local[8]",
    app_name: str | None = None,
    shuffle_partitions: int | None = None,
) -> SparkSession:
    """Create or reconfigure a local/cluster SparkSession with GraphFrames JAR and OpenJDK 21 flags."""
    ensure_directories()
    cfg = SparkConfig()
    os.environ["PYSPARK_SUBMIT_ARGS"] = f"--packages {cfg.graphframes_package} pyspark-shell"

    active = SparkSession.getActiveSession()
    if active is not None:
        active.stop()

    spark = (
        SparkSession.builder.appName(app_name or cfg.app_name)
        .master(master)
        .config("spark.driver.memory", cfg.driver_memory)
        .config("spark.driver.extraJavaOptions", cfg.extra_java_options)
        .config("spark.executor.extraJavaOptions", cfg.extra_java_options)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions or cfg.shuffle_partitions))
        .config("spark.default.parallelism", str(cfg.default_parallelism))
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.setCheckpointDir(str(SPARK_CHECKPOINT_DIR))

    gf_jars = glob.glob(os.path.expanduser("~/.ivy2/jars/*graphframes*.jar"))
    if not gf_jars:
        raise RuntimeError("GraphFrames JAR not found in ~/.ivy2/jars after Spark initialization.")
    for jar in gf_jars:
        if jar not in sys.path:
            sys.path.insert(0, jar)
        spark.sparkContext.addPyFile(jar)

    return spark


def run_distributed_graphframes_pipeline() -> Dict[str, Any]:
    """Execute distributed PageRank, Motif AML pattern mining, Connected Components, LPA, and Cross-Layer Feature Fusion."""
    t_total = time.perf_counter()
    spark = create_spark_session(master="local[8]", app_name="EllipticPP_Distributed_Pipeline", shuffle_partitions=32)
    from graphframes import GraphFrame  # imported after JAR registration

    results: Dict[str, Any] = {}

    try:
        # ---------------------------------------------------------------------
        # 1. Load Unified 1.03M-Node Heterogeneous Multigraph into GraphFrames
        # ---------------------------------------------------------------------
        t0 = time.perf_counter()
        pos_mask = F.lit((1 << 62) - 1)
        v_het = (
            spark.read.parquet(str(PROCESSED_DIR / "hetero_vertices.parquet"))
            .withColumnRenamed("id", "node_id")
            .withColumn("id", F.xxhash64("node_id").bitwiseAND(pos_mask))
            .repartition(16, "id")
            .cache()
        )
        e_het = (
            spark.read.parquet(str(PROCESSED_DIR / "hetero_edges.parquet"))
            .withColumnRenamed("src", "src_node_id")
            .withColumnRenamed("dst", "dst_node_id")
            .withColumn("src", F.xxhash64("src_node_id").bitwiseAND(pos_mask))
            .withColumn("dst", F.xxhash64("dst_node_id").bitwiseAND(pos_mask))
            .repartition(32, "src")
            .cache()
        )

        n_v_het = v_het.count()
        n_e_het = e_het.count()
        g_het = GraphFrame(v_het, e_het)

        in_deg_df = g_het.inDegrees
        out_deg_df = g_het.outDegrees
        deg_joined = (
            v_het.join(in_deg_df, on="id", how="left")
            .join(out_deg_df, on="id", how="left")
            .fillna({"inDegree": 0, "outDegree": 0})
            .withColumn("totalDegree", F.col("inDegree") + F.col("outDegree"))
            .cache()
        )

        deg_by_type_class = (
            deg_joined.groupBy("node_type", "label")
            .agg(
                F.count("*").alias("count"),
                F.round(F.avg("inDegree"), 4).alias("avg_in_deg"),
                F.round(F.avg("outDegree"), 4).alias("avg_out_deg"),
                F.max("totalDegree").alias("max_total_deg"),
                F.round(F.avg("btc_volume"), 4).alias("avg_btc_volume"),
            )
            .orderBy("node_type", "label")
            .toPandas()
            .to_dict(orient="records")
        )
        results["hetero_construction"] = {
            "vertices": int(n_v_het),
            "edges": int(n_e_het),
            "load_and_degree_sec": round(time.perf_counter() - t0, 3),
            "degree_profile_by_type_and_label": deg_by_type_class,
        }
        logger.info("Heterogeneous GraphFrame ready: %d vertices, %d edges.", n_v_het, n_e_het)

        # ---------------------------------------------------------------------
        # 2. Distributed PageRank on 1.03M-Node Heterogeneous GraphFrame
        # ---------------------------------------------------------------------
        t_pr = time.perf_counter()
        logger.info("Running Distributed GraphFrames PageRank (maxIter=10, resetProb=0.15) on 1.03M nodes...")
        pr_graph = g_het.pageRank(resetProbability=0.15, maxIter=10)
        pr_vertices = pr_graph.vertices.select("id", "node_id", "node_type", "label", "btc_volume", "pagerank").cache()

        pr_summary = (
            pr_vertices.groupBy("node_type", "label")
            .agg(
                F.count("*").alias("n"),
                F.round(F.avg("pagerank"), 6).alias("mean_pagerank"),
                F.round(F.expr("percentile_approx(pagerank, 0.5)"), 6).alias("median_pagerank"),
                F.round(F.expr("percentile_approx(pagerank, 0.99)"), 6).alias("p99_pagerank"),
                F.round(F.max("pagerank"), 4).alias("max_pagerank"),
            )
            .orderBy("node_type", "label")
            .toPandas()
            .to_dict(orient="records")
        )

        top_illicit_hubs = (
            pr_vertices.filter(F.col("label") == CLASS_ILLICIT)
            .join(deg_joined.select("id", "inDegree", "outDegree"), on="id", how="left")
            .orderBy(F.desc("pagerank"))
            .limit(15)
            .toPandas()
            .to_dict(orient="records")
        )
        top_overall_hubs = (
            pr_vertices.join(deg_joined.select("id", "inDegree", "outDegree"), on="id", how="left")
            .orderBy(F.desc("pagerank"))
            .limit(15)
            .toPandas()
            .to_dict(orient="records")
        )
        pr_sec = round(time.perf_counter() - t_pr, 3)
        results["distributed_pagerank"] = {
            "runtime_sec": pr_sec,
            "summary_by_type_and_label": pr_summary,
            "top_15_illicit_hubs": top_illicit_hubs,
            "top_15_overall_hubs": top_overall_hubs,
        }
        logger.info("Distributed PageRank finished in %.2fs.", pr_sec)

        # ---------------------------------------------------------------------
        # 3. Distributed GraphFrames Motif Mining & Triangle Counting (Transaction Graph)
        # ---------------------------------------------------------------------
        t_motif = time.perf_counter()
        logger.info("Running Distributed AML Motif Discovery & Triangle Counting on Transaction GraphFrame...")
        v_tx = v_het.filter(F.col("node_type") == "Transaction").cache()
        e_tx = e_het.filter(F.col("edge_type") == "TX_FLOW").cache()
        g_tx = GraphFrame(v_tx, e_tx)

        tx_deg = (
            v_tx.join(g_tx.inDegrees, on="id", how="left")
            .join(g_tx.outDegrees, on="id", how="left")
            .fillna({"inDegree": 0, "outDegree": 0})
            .cache()
        )
        g_tx_deg = GraphFrame(tx_deg, e_tx)

        # AML Motif 1: Peeling Chain Step — (a)->(b)->(c) where intermediary b has inDegree=1 and outDegree=2 (1 payment + 1 change output)
        peeling_chains = (
            g_tx_deg.find("(a)-[e1]->(b); (b)-[e2]->(c)")
            .filter((F.col("b.inDegree") == 1) & (F.col("b.outDegree") == 2))
        )
        total_peeling_motifs = peeling_chains.count()
        illicit_peeling_motifs = peeling_chains.filter(
            (F.col("a.label") == CLASS_ILLICIT) | (F.col("b.label") == CLASS_ILLICIT)
        ).count()
        licit_peeling_motifs = peeling_chains.filter(
            (F.col("a.label") == CLASS_LICIT) & (F.col("b.label") == CLASS_LICIT)
        ).count()

        # AML Motif 2: Smurfing / Consolidation Fan-In — intermediary aggregator b has inDegree >= 10 and outDegree <= 2
        smurf_aggregators = tx_deg.filter((F.col("inDegree") >= 10) & (F.col("outDegree") <= 2))
        smurf_by_class = (
            smurf_aggregators.groupBy("label").count().orderBy("label").toPandas().to_dict(orient="records")
        )
        logger.info("Motif discovery complete: %d peeling chains (%d illicit).", total_peeling_motifs, illicit_peeling_motifs)

        # Distributed Triangle Count & Label Propagation & Connected Components on Transaction GraphFrame
        tri_df = g_tx.triangleCount().cache()
        tri_summary = (
            tri_df.groupBy("label")
            .agg(
                F.sum("count").alias("triangle_participations"),
                F.round(F.avg("count"), 5).alias("avg_triangles_per_node"),
                F.max("count").alias("max_triangles"),
            )
            .orderBy("label")
            .toPandas()
            .to_dict(orient="records")
        )
        logger.info("Distributed TriangleCount complete.")

        t_lpa = time.perf_counter()
        g_tx_lpa = GraphFrame(v_tx.withColumnRenamed("label", "gt_label"), e_tx)
        lpa_df = g_tx_lpa.labelPropagation(maxIter=5).cache()
        num_lpa_communities = lpa_df.select("label").distinct().count()
        lpa_sec = round(time.perf_counter() - t_lpa, 3)
        logger.info("Distributed LPA complete in %.2fs (%d communities).", lpa_sec, num_lpa_communities)

        lpa_eval = lpa_df.withColumnRenamed("label", "lpa_community")
        top_lpa_sizes = (
            lpa_eval.groupBy("lpa_community")
            .agg(
                F.count("*").alias("size"),
                F.sum(F.when(F.col("gt_label") == CLASS_ILLICIT, 1).otherwise(0)).alias("illicit_count"),
                F.sum(F.when(F.col("gt_label") == CLASS_LICIT, 1).otherwise(0)).alias("licit_count"),
            )
            .orderBy(F.desc("size"))
            .limit(10)
            .toPandas()
            .to_dict(orient="records")
        )

        t_cc = time.perf_counter()
        cc_df = g_tx.connectedComponents(
            algorithm="graphframes", checkpointInterval=1
        )
        num_spark_wcc = cc_df.select("component").distinct().count()
        cc_sec = round(time.perf_counter() - t_cc, 3)
        logger.info("Distributed ConnectedComponents complete in %.2fs (%d WCCs).", cc_sec, num_spark_wcc)

        results["tx_graphframes_analytics"] = {
            "motif_and_triangle_sec": round(time.perf_counter() - t_motif, 3),
            "peeling_chain_2hop_motifs": {
                "total": int(total_peeling_motifs),
                "illicit_involved": int(illicit_peeling_motifs),
                "pure_licit": int(licit_peeling_motifs),
            },
            "smurfing_fan_in_consolidators_by_label": smurf_by_class,
            "triangle_count_by_label": tri_summary,
            "distributed_lpa": {
                "runtime_sec": lpa_sec,
                "num_communities": int(num_lpa_communities),
                "top_10_communities": top_lpa_sizes,
            },
            "distributed_connected_components": {
                "runtime_sec": cc_sec,
                "num_wcc": int(num_spark_wcc),
            },
        }

        # ---------------------------------------------------------------------
        # 4. Cross-Layer Bipartite Structural Feature Fusion (Wallet <-> Tx)
        #    Strictly leakage-free: aggregates ONLY structural PageRank, degrees,
        #    and unlabeled behavioral wallet statistics (NO ground-truth labels!).
        # ---------------------------------------------------------------------
        t_fuse = time.perf_counter()
        logger.info("Computing Distributed Cross-Layer Bipartite Structural Features for ML/GNN...")

        wallets_spark = spark.read.parquet(str(PROCESSED_DIR / "wallet_nodes.parquet")).select(
            F.col("node_id").alias("w_id"),
            F.col("lifetime_in_blocks"),
            F.col("total_txs").alias("w_total_txs"),
            F.col("btc_transacted_total").alias("w_btc_total"),
            F.col("fees_as_share_mean").alias("w_fee_share"),
            F.col("num_addr_transacted_multiple").alias("w_repeat_partners"),
        )
        wallet_struct = (
            wallets_spark.join(
                pr_vertices.filter(F.col("node_type") == "Wallet").select(
                    F.col("node_id").alias("w_id"), F.col("pagerank").alias("w_pagerank")
                ),
                on="w_id",
                how="left",
            )
            .join(
                deg_joined.filter(F.col("node_type") == "Wallet").select(
                    F.col("node_id").alias("w_id"),
                    F.col("inDegree").alias("w_in_deg"),
                    F.col("outDegree").alias("w_out_deg"),
                ),
                on="w_id",
                how="left",
            )
            .fillna(0.0)
            .cache()
        )

        e_in = e_het.filter(F.col("edge_type") == "FUNDS_INPUT")  # src_node_id=addr_*, dst_node_id=tx_*
        e_out = e_het.filter(F.col("edge_type") == "FUNDS_OUTPUT")  # src_node_id=tx_*, dst_node_id=addr_*

        in_agg = (
            e_in.join(wallet_struct, e_in["src_node_id"] == wallet_struct["w_id"], how="inner")
            .groupBy(F.col("dst_node_id").alias("node_id"))
            .agg(
                F.mean("w_pagerank").alias("in_w_pagerank_mean"),
                F.max("w_pagerank").alias("in_w_pagerank_max"),
                F.mean("w_in_deg").alias("in_w_indeg_mean"),
                F.mean("w_out_deg").alias("in_w_outdeg_mean"),
                F.mean("lifetime_in_blocks").alias("in_w_lifetime_mean"),
                F.mean("w_total_txs").alias("in_w_totaltxs_mean"),
                F.mean("w_fee_share").alias("in_w_feeshare_mean"),
                F.mean("w_repeat_partners").alias("in_w_repeat_partners_mean"),
            )
        )

        out_agg = (
            e_out.join(wallet_struct, e_out["dst_node_id"] == wallet_struct["w_id"], how="inner")
            .groupBy(F.col("src_node_id").alias("node_id"))
            .agg(
                F.mean("w_pagerank").alias("out_w_pagerank_mean"),
                F.max("w_pagerank").alias("out_w_pagerank_max"),
                F.mean("w_in_deg").alias("out_w_indeg_mean"),
                F.mean("w_out_deg").alias("out_w_outdeg_mean"),
                F.mean("lifetime_in_blocks").alias("out_w_lifetime_mean"),
                F.mean("w_total_txs").alias("out_w_totaltxs_mean"),
                F.mean("w_fee_share").alias("out_w_feeshare_mean"),
                F.mean("w_repeat_partners").alias("out_w_repeat_partners_mean"),
            )
        )

        tx_own_struct = (
            pr_vertices.filter(F.col("node_type") == "Transaction")
            .select(F.col("node_id"), F.col("pagerank").alias("het_tx_pagerank"))
            .join(
                deg_joined.filter(F.col("node_type") == "Transaction").select(
                    F.col("node_id"),
                    F.col("inDegree").alias("het_tx_in_deg"),
                    F.col("outDegree").alias("het_tx_out_deg"),
                ),
                on="node_id",
                how="left",
            )
            .join(
                tri_df.select(F.col("node_id"), F.col("count").alias("tx_triangles")),
                on="node_id",
                how="left",
            )
        )

        fused_tx_features = (
            tx_own_struct.join(in_agg, on="node_id", how="left")
            .join(out_agg, on="node_id", how="left")
            .fillna(0.0)
        )

        tmp_fused_dir = PROCESSED_DIR / "_tmp_spark_tx_graph_features"
        fused_tx_features.write.mode("overwrite").parquet(str(tmp_fused_dir))
        fused_pd = pd.read_parquet(tmp_fused_dir)
        import shutil
        shutil.rmtree(tmp_fused_dir, ignore_errors=True)
        num_cols = [c for c in fused_pd.columns if c != "node_id"]
        fused_pd[num_cols] = fused_pd[num_cols].astype("float32")
        fused_pd.to_parquet(PROCESSED_DIR / "spark_tx_graph_features.parquet", index=False)

        fuse_sec = round(time.perf_counter() - t_fuse, 3)
        results["bipartite_feature_fusion"] = {
            "runtime_sec": fuse_sec,
            "num_transactions_enriched": int(len(fused_pd)),
            "num_engineered_graph_features": len(num_cols),
            "feature_names": num_cols,
        }
        results["total_pipeline_sec"] = round(time.perf_counter() - t_total, 3)

        (METRICS_DIR / "spark_graphframes_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        logger.info(
            "Spark GraphFrames distributed pipeline finished in %.2fs (%d graph features exported).",
            results["total_pipeline_sec"],
            len(num_cols),
        )
        return results
    finally:
        spark.stop()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_distributed_graphframes_pipeline()
