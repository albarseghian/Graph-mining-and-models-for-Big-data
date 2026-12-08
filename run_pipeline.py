"""Master End-to-End Orchestrator for the Elliptic++ Distributed Graph Mining & AML ML Pipeline."""

from __future__ import annotations

import argparse
import logging
import time

from src.algorithms.centrality import run_centrality_analysis
from src.algorithms.community import run_community_detection
from src.algorithms.fraud_ml_gnn import run_fraud_detection_benchmark
from src.distributed.scalability_benchmark import run_scalability_benchmarks
from src.distributed.spark_graphframes import run_distributed_graphframes_pipeline
from src.graph_model.topology import compute_all_topology_metrics
from src.ingestion.download import download_ellipticpp
from src.ingestion.preprocess import preprocess_ellipticpp
from src.visualization.build_notebook import build_and_execute_notebook
from src.visualization.generate_pdf_report import compile_academic_pdf_report
from src.visualization.generate_presentation import generate_all_presentations
from src.visualization.generate_report import generate_technical_report
from src.visualization.plots import generate_all_visualizations


def main() -> None:
    """Execute all or selected stages of the Elliptic++ Graph Mining & Big Data pipeline."""
    parser = argparse.ArgumentParser(
        description="Elliptic++ M2 Distributed Graph Mining & Temporal Fraud ML Pipeline"
    )
    parser.add_argument(
        "--skip-benchmarks",
        action="store_true",
        help="Skip multi-core Spark scalability sweep if cached benchmark results already exist.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    log = logging.getLogger("run_pipeline")
    t0 = time.perf_counter()

    log.info("=== Stage 1/7: Data Ingestion & Verification ===")
    download_ellipticpp()

    log.info("=== Stage 2/7: Data Validation, Cleaning & Parquet Serialization ===")
    preprocess_ellipticpp()

    log.info("=== Stage 3/7: Graph Schema Export & Multi-Layer Topology Metrics ===")
    compute_all_topology_metrics()

    log.info("=== Stage 4/7: Distributed Apache Spark + GraphFrames Pipeline ===")
    run_distributed_graphframes_pipeline()

    if not args.skip_benchmarks:
        log.info("=== Stage 5/7: Distributed Spark Scalability & Parallelism Benchmarks ===")
        run_scalability_benchmarks()

    log.info("=== Stage 6/7: Multi-Method Graph Mining (Centrality, Communities, Fraud ML & GraphSAGE) ===")
    run_centrality_analysis()
    run_community_detection()
    run_fraud_detection_benchmark()

    log.info("=== Stage 7/7: Publication Visualizations, Executed Notebook & Technical Report ===")
    generate_all_visualizations()
    build_and_execute_notebook()
    generate_technical_report()
    compile_academic_pdf_report()
    generate_all_presentations()

    log.info("All pipeline stages completed successfully in %.2f seconds.", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
