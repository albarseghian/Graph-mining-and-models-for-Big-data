"""Centralized configuration, paths, and temporal split constants for the Elliptic++ pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
METRICS_DIR: Path = DATA_DIR / "metrics"
SPARK_CHECKPOINT_DIR: Path = DATA_DIR / "spark_checkpoints"
VIS_DIR: Path = PROJECT_ROOT / "visualizations"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

HF_BASE_URL: str = "https://huggingface.co/datasets/AI4FinTech/ellipticpp/resolve/main"

ELLIPTICPP_FILES: Dict[str, int] = {
    "txs_edgelist.csv": 4_468_385,
    "txs_classes.csv": 2_359_027,
    "txs_features.csv": 694_787_897,
    "AddrTx_edgelist.csv": 21_244_885,
    "TxAddr_edgelist.csv": 36_703_901,
    "AddrAddr_edgelist.csv": 200_638_729,
    "wallets_features_classes_combined.csv": 609_001_542,
}

# Canonical Elliptic / Elliptic++ chronological split (49 ~2-week blockchain windows)
# Note: At t=43, AlphaBay darknet market shutdown induces severe temporal concept drift.
TRAIN_MAX_STEP: int = 34
VAL_MAX_STEP: int = 39
TEST_MAX_STEP: int = 49

# Class encoding in raw Elliptic++: 1 = Illicit, 2 = Licit, 3 = Unknown
CLASS_ILLICIT: int = 1
CLASS_LICIT: int = 2
CLASS_UNKNOWN: int = 3

CLASS_LABELS: Dict[int, str] = {
    1: "Illicit",
    2: "Licit",
    3: "Unknown",
}

RANDOM_SEED: int = 42

# Maven coordinate for GraphFrames compatible with Apache Spark 3.5 (Scala 2.12)
GRAPHFRAMES_PACKAGE: str = "graphframes:graphframes:0.8.4-spark3.5-s_2.12"


@dataclass(frozen=True)
class SparkConfig:
    """Configuration parameters for local/cluster PySpark + GraphFrames execution."""

    app_name: str = "EllipticPP_GraphMining_M2"
    driver_memory: str = "14g"
    shuffle_partitions: int = 32
    default_parallelism: int = 8
    graphframes_package: str = GRAPHFRAMES_PACKAGE
    extra_java_options: str = (
        "-XX:+UseG1GC "
        "--add-opens=java.base/java.lang=ALL-UNNAMED "
        "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED "
        "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED "
        "--add-opens=java.base/java.io=ALL-UNNAMED "
        "--add-opens=java.base/java.net=ALL-UNNAMED "
        "--add-opens=java.base/java.nio=ALL-UNNAMED "
        "--add-opens=java.base/java.util=ALL-UNNAMED "
        "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED "
        "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED "
        "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED "
        "--add-opens=java.base/sun.nio.cs=ALL-UNNAMED "
        "--add-opens=java.base/sun.security.action=ALL-UNNAMED "
        "--add-opens=java.base/sun.util.calendar=ALL-UNNAMED"
    )
    scalability_fractions: tuple[float, ...] = field(
        default_factory=lambda: (0.25, 0.50, 0.75, 1.00)
    )


def ensure_directories() -> None:
    """Create all project directories if they do not exist."""
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        METRICS_DIR,
        SPARK_CHECKPOINT_DIR,
        VIS_DIR,
        DOCS_DIR,
        NOTEBOOKS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
