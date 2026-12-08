"""Automated validation, cleaning, referential-integrity auditing, and Parquet serialization for Elliptic++."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import (
    CLASS_ILLICIT,
    CLASS_LABELS,
    CLASS_LICIT,
    CLASS_UNKNOWN,
    METRICS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    TRAIN_MAX_STEP,
    VAL_MAX_STEP,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def _normalize_class_series(series: pd.Series) -> pd.Series:
    """Normalize raw Elliptic++ class values ('1', '2', '3', 'unknown', floats) into {1, 2, 3} int8."""
    mapping = {
        "1": CLASS_ILLICIT,
        "1.0": CLASS_ILLICIT,
        1: CLASS_ILLICIT,
        "illicit": CLASS_ILLICIT,
        "2": CLASS_LICIT,
        "2.0": CLASS_LICIT,
        2: CLASS_LICIT,
        "licit": CLASS_LICIT,
        "3": CLASS_UNKNOWN,
        "3.0": CLASS_UNKNOWN,
        3: CLASS_UNKNOWN,
        "unknown": CLASS_UNKNOWN,
    }
    cleaned = series.astype(str).str.strip().str.lower().map(mapping)
    unmapped = int(cleaned.isna().sum())
    if unmapped > 0:
        logger.warning("Found %d unmapped class labels; coercing to Unknown (3).", unmapped)
        cleaned = cleaned.fillna(CLASS_UNKNOWN)
    return cleaned.astype(np.int8)


def _assign_split(time_steps: pd.Series) -> pd.Series:
    """Assign chronological split ('train': 1..34, 'val': 35..39, 'test': 40..49)."""
    splits = np.where(
        time_steps <= TRAIN_MAX_STEP,
        "train",
        np.where(time_steps <= VAL_MAX_STEP, "val", "test"),
    )
    return pd.Series(splits, index=time_steps.index, dtype="string")


def preprocess_ellipticpp() -> Dict[str, Any]:
    """Validate, clean, and serialize Elliptic++ tables to Parquet while logging comprehensive statistics."""
    ensure_directories()
    t0 = time.perf_counter()
    stats: Dict[str, Any] = {"tables": {}, "referential_integrity": {}, "summary": {}}

    # -------------------------------------------------------------------------
    # 1. Transactions: Features & Classes
    # -------------------------------------------------------------------------
    logger.info("Loading txs_classes.csv and txs_features.csv...")
    tx_classes = pd.read_csv(RAW_DIR / "txs_classes.csv")
    tx_classes["class"] = _normalize_class_series(tx_classes["class"])

    tx_features = pd.read_csv(RAW_DIR / "txs_features.csv")
    tx_features = tx_features.rename(columns={"Time step": "time_step"})
    tx_features["time_step"] = tx_features["time_step"].astype(np.int16)

    feat_cols: List[str] = [c for c in tx_features.columns if c not in ("txId", "time_step")]

    # Downcast float64 -> float32 and inspect missing / inf values BEFORE imputation
    tx_feat_mat = tx_features[feat_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    tx_missing_per_col = tx_feat_mat.isna().sum()
    tx_rows_with_missing = int(tx_feat_mat.isna().any(axis=1).sum())
    tx_total_missing_cells = int(tx_missing_per_col.sum())

    # Merge classes onto features
    tx_df = pd.concat(
        [
            tx_features[["txId", "time_step"]],
            pd.Series(tx_feat_mat.isna().any(axis=1).astype(np.int8), name="has_missing_feat"),
            tx_feat_mat,
        ],
        axis=1,
    )
    tx_df = tx_df.merge(tx_classes[["txId", "class"]], on="txId", how="left")
    tx_df["class"] = tx_df["class"].fillna(CLASS_UNKNOWN).astype(np.int8)
    tx_df = tx_df.rename(columns={"class": "label"})
    tx_df[" duplicate_flag"] = tx_df.duplicated(subset=["txId"])
    dup_tx_count = int(tx_df[" duplicate_flag"].sum())
    if dup_tx_count > 0:
        tx_df = tx_df.drop_duplicates(subset=["txId"], keep="first")
    tx_df = tx_df.drop(columns=[" duplicate_flag"])

    tx_df["split"] = _assign_split(tx_df["time_step"])
    tx_df["node_id"] = "tx_" + tx_df["txId"].astype(str)

    # Fit median imputation STRICTLY on training timesteps (t <= 34) to prevent temporal leakage
    train_mask_tx = tx_df["time_step"] <= TRAIN_MAX_STEP
    train_medians_tx = tx_df.loc[train_mask_tx, feat_cols].median(axis=0).fillna(0.0)
    tx_df[feat_cols] = tx_df[feat_cols].fillna(train_medians_tx).astype(np.float32)

    tx_class_counts = {
        CLASS_LABELS[int(k)]: int(v)
        for k, v in tx_df["label"].value_counts().sort_index().items()
    }
    tx_split_counts = {str(k): int(v) for k, v in tx_df["split"].value_counts().items()}

    stats["tables"]["tx_nodes"] = {
        "raw_rows": int(len(tx_features)),
        "unique_nodes": int(len(tx_df)),
        "duplicate_ids_removed": dup_tx_count,
        "num_features": len(feat_cols),
        "time_step_range": [int(tx_df["time_step"].min()), int(tx_df["time_step"].max())],
        "rows_with_missing_values": tx_rows_with_missing,
        "total_missing_cells": tx_total_missing_cells,
        "top_missing_columns": {
            str(k): int(v)
            for k, v in tx_missing_per_col[tx_missing_per_col > 0]
            .sort_values(ascending=False)
            .head(10)
            .items()
        },
        "class_distribution": tx_class_counts,
        "split_distribution": tx_split_counts,
        "btc_volume_summary": {
            "mean_btc": float(tx_df["total_BTC"].mean()),
            "median_btc": float(tx_df["total_BTC"].median()),
            "p95_btc": float(tx_df["total_BTC"].quantile(0.95)),
            "max_btc": float(tx_df["total_BTC"].max()),
        },
    }
    logger.info(
        "Processed tx_nodes: %d unique transactions | classes=%s | rows_with_missing=%d",
        len(tx_df),
        tx_class_counts,
        tx_rows_with_missing,
    )
    tx_df.to_parquet(PROCESSED_DIR / "tx_nodes.parquet", index=False)

    # Keep lightweight lookup tables for edge enrichment
    tx_lookup = tx_df.set_index("txId")[["time_step", "total_BTC", "fees", "label"]]

    # -------------------------------------------------------------------------
    # 2. Wallet Actor Nodes: Deduplicating Multi-Timestep Snapshots
    # -------------------------------------------------------------------------
    logger.info("Loading wallets_features_classes_combined.csv...")
    wallets_raw = pd.read_csv(RAW_DIR / "wallets_features_classes_combined.csv")
    wallets_raw = wallets_raw.rename(
        columns={
            "Time step": "time_step",
            "num_txs_as receiver": "num_txs_as_receiver",
        }
    )
    wallets_raw["time_step"] = wallets_raw["time_step"].astype(np.int16)
    wallets_raw["class"] = _normalize_class_series(wallets_raw["class"])

    raw_wallet_rows = int(len(wallets_raw))
    wallet_feat_cols = [
        c for c in wallets_raw.columns if c not in ("address", "time_step", "class")
    ]
    wallets_raw[wallet_feat_cols] = (
        wallets_raw[wallet_feat_cols].replace([np.inf, -np.inf], np.nan).astype(np.float32)
    )
    wallet_missing_per_col = wallets_raw[wallet_feat_cols].isna().sum()
    wallet_rows_with_missing = int(wallets_raw[wallet_feat_cols].isna().any(axis=1).sum())
    wallet_total_missing_cells = int(wallet_missing_per_col.sum())

    wallets_raw["has_missing_feat"] = (
        wallets_raw[wallet_feat_cols].isna().any(axis=1).astype(np.int8)
    )

    # Sort chronologically so we capture earliest appearance & latest cumulative actor profile
    wallets_raw = wallets_raw.sort_values(["address", "time_step"], kind="mergesort")

    first_steps = wallets_raw.groupby("address", sort=False)["time_step"].min().rename("first_time_step")
    snapshot_counts = wallets_raw.groupby("address", sort=False)["time_step"].size().rename("snapshot_count")
    # If an address ever received a known label (1 or 2), preserve the most specific label (1 > 2 > 3)
    min_label = wallets_raw.groupby("address", sort=False)["class"].min().rename("label")

    wallets_unique = wallets_raw.drop_duplicates(subset=["address"], keep="last").copy()
    wallets_unique = wallets_unique.drop(columns=["class"]).rename(
        columns={"time_step": "last_time_step"}
    )
    wallets_unique = wallets_unique.merge(first_steps, on="address", how="left")
    wallets_unique = wallets_unique.merge(snapshot_counts, on="address", how="left")
    wallets_unique = wallets_unique.merge(min_label, on="address", how="left")
    wallets_unique["split"] = _assign_split(wallets_unique["first_time_step"])
    wallets_unique["node_id"] = "addr_" + wallets_unique["address"].astype(str)

    train_mask_w = wallets_unique["first_time_step"] <= TRAIN_MAX_STEP
    train_medians_w = (
        wallets_unique.loc[train_mask_w, wallet_feat_cols].median(axis=0).fillna(0.0)
    )
    wallets_unique[wallet_feat_cols] = (
        wallets_unique[wallet_feat_cols].fillna(train_medians_w).astype(np.float32)
    )

    wallet_class_counts = {
        CLASS_LABELS[int(k)]: int(v)
        for k, v in wallets_unique["label"].value_counts().sort_index().items()
    }
    wallet_split_counts = {
        str(k): int(v) for k, v in wallets_unique["split"].value_counts().items()
    }

    stats["tables"]["wallet_nodes"] = {
        "raw_temporal_rows": raw_wallet_rows,
        "unique_nodes": int(len(wallets_unique)),
        "multi_timestep_addresses": int((wallets_unique["snapshot_count"] > 1).sum()),
        "num_features": len(wallet_feat_cols),
        "time_step_range": [
            int(wallets_unique["first_time_step"].min()),
            int(wallets_unique["last_time_step"].max()),
        ],
        "rows_with_missing_values": wallet_rows_with_missing,
        "total_missing_cells": wallet_total_missing_cells,
        "top_missing_columns": {
            str(k): int(v)
            for k, v in wallet_missing_per_col[wallet_missing_per_col > 0]
            .sort_values(ascending=False)
            .head(10)
            .items()
        },
        "class_distribution": wallet_class_counts,
        "split_distribution": wallet_split_counts,
        "btc_transacted_summary": {
            "mean_btc": float(wallets_unique["btc_transacted_total"].mean()),
            "median_btc": float(wallets_unique["btc_transacted_total"].median()),
            "p95_btc": float(wallets_unique["btc_transacted_total"].quantile(0.95)),
            "max_btc": float(wallets_unique["btc_transacted_total"].max()),
        },
    }
    logger.info(
        "Processed wallet_nodes: %d unique wallets (from %d temporal snapshots) | classes=%s",
        len(wallets_unique),
        raw_wallet_rows,
        wallet_class_counts,
    )
    wallets_unique.to_parquet(PROCESSED_DIR / "wallet_nodes.parquet", index=False)

    valid_tx_ids = set(tx_df["txId"].tolist())
    valid_addrs = set(wallets_unique["address"].tolist())

    # -------------------------------------------------------------------------
    # 3. Transaction-to-Transaction Payment Flows (txs_edgelist.csv)
    # -------------------------------------------------------------------------
    logger.info("Processing txs_edgelist.csv...")
    tx_edges_raw = pd.read_csv(RAW_DIR / "txs_edgelist.csv")
    raw_tx_edge_count = int(len(tx_edges_raw))
    tx_self_loops = int((tx_edges_raw["txId1"] == tx_edges_raw["txId2"]).sum())

    in_domain_tx = tx_edges_raw["txId1"].isin(valid_tx_ids) & tx_edges_raw["txId2"].isin(valid_tx_ids)
    dangling_tx_edges = int((~in_domain_tx).sum())
    tx_edges_clean = tx_edges_raw[in_domain_tx].copy()

    tx_edges_agg = (
        tx_edges_clean.groupby(["txId1", "txId2"], as_index=False)
        .size()
        .rename(columns={"txId1": "src_tx", "txId2": "dst_tx", "size": "multiplicity"})
    )
    tx_edges_agg["src_time_step"] = tx_edges_agg["src_tx"].map(tx_lookup["time_step"]).astype(np.int16)
    tx_edges_agg["dst_time_step"] = tx_edges_agg["dst_tx"].map(tx_lookup["time_step"]).astype(np.int16)
    tx_edges_agg["delta_t"] = (tx_edges_agg["dst_time_step"] - tx_edges_agg["src_time_step"]).astype(np.int16)
    tx_edges_agg["edge_btc_weight"] = (
        tx_edges_agg["src_tx"].map(tx_lookup["total_BTC"]).fillna(0.0).astype(np.float32)
    )
    tx_edges_agg["src"] = "tx_" + tx_edges_agg["src_tx"].astype(str)
    tx_edges_agg["dst"] = "tx_" + tx_edges_agg["dst_tx"].astype(str)
    tx_edges_agg.to_parquet(PROCESSED_DIR / "tx_edges.parquet", index=False)

    stats["tables"]["tx_edges"] = {
        "raw_edges": raw_tx_edge_count,
        "unique_valid_edges": int(len(tx_edges_agg)),
        "duplicate_multi_edges": int(raw_tx_edge_count - dangling_tx_edges - len(tx_edges_agg)),
        "dangling_edges_filtered": dangling_tx_edges,
        "self_loops": tx_self_loops,
        "cross_timestep_edges": int((tx_edges_agg["delta_t"] != 0).sum()),
    }

    # -------------------------------------------------------------------------
    # 4. Wallet-to-Wallet Projected Actor Transfers (AddrAddr_edgelist.csv)
    # -------------------------------------------------------------------------
    logger.info("Processing AddrAddr_edgelist.csv...")
    addr_edges_raw = pd.read_csv(RAW_DIR / "AddrAddr_edgelist.csv")
    raw_addr_edge_count = int(len(addr_edges_raw))
    in_domain_addr = (
        addr_edges_raw["input_address"].isin(valid_addrs)
        & addr_edges_raw["output_address"].isin(valid_addrs)
    )
    dangling_addr_edges = int((~in_domain_addr).sum())
    addr_edges_clean = addr_edges_raw[in_domain_addr]

    addr_edges_agg = (
        addr_edges_clean.groupby(["input_address", "output_address"], as_index=False)
        .size()
        .rename(
            columns={
                "input_address": "src_addr",
                "output_address": "dst_addr",
                "size": "weight",
            }
        )
    )
    addr_edges_agg["weight"] = addr_edges_agg["weight"].astype(np.int32)
    addr_edges_agg["is_self_loop"] = addr_edges_agg["src_addr"] == addr_edges_agg["dst_addr"]
    addr_self_loops = int(addr_edges_agg["is_self_loop"].sum())
    addr_edges_agg["src"] = "addr_" + addr_edges_agg["src_addr"].astype(str)
    addr_edges_agg["dst"] = "addr_" + addr_edges_agg["dst_addr"].astype(str)
    addr_edges_agg.to_parquet(PROCESSED_DIR / "addr_edges.parquet", index=False)

    stats["tables"]["addr_edges"] = {
        "raw_edges": raw_addr_edge_count,
        "unique_weighted_edges": int(len(addr_edges_agg)),
        "multi_transfer_occurrences_collapsed": int(
            raw_addr_edge_count - dangling_addr_edges - len(addr_edges_agg)
        ),
        "dangling_edges_filtered": dangling_addr_edges,
        "utxo_change_self_loops": addr_self_loops,
        "max_edge_multiplicity": int(addr_edges_agg["weight"].max()),
    }

    # -------------------------------------------------------------------------
    # 5. Bipartite Wallet <-> Transaction Links (AddrTx & TxAddr)
    # -------------------------------------------------------------------------
    logger.info("Processing bipartite AddrTx_edgelist.csv and TxAddr_edgelist.csv...")
    addr_tx_raw = pd.read_csv(RAW_DIR / "AddrTx_edgelist.csv")
    raw_addr_tx_count = int(len(addr_tx_raw))
    valid_at = addr_tx_raw["input_address"].isin(valid_addrs) & addr_tx_raw["txId"].isin(valid_tx_ids)
    addr_tx_agg = (
        addr_tx_raw[valid_at]
        .groupby(["input_address", "txId"], as_index=False)
        .size()
        .rename(columns={"size": "weight"})
    )
    addr_tx_agg["weight"] = addr_tx_agg["weight"].astype(np.int32)
    addr_tx_agg["src"] = "addr_" + addr_tx_agg["input_address"].astype(str)
    addr_tx_agg["dst"] = "tx_" + addr_tx_agg["txId"].astype(str)
    addr_tx_agg.to_parquet(PROCESSED_DIR / "bipartite_addr_tx.parquet", index=False)

    tx_addr_raw = pd.read_csv(RAW_DIR / "TxAddr_edgelist.csv")
    raw_tx_addr_count = int(len(tx_addr_raw))
    valid_ta = tx_addr_raw["txId"].isin(valid_tx_ids) & tx_addr_raw["output_address"].isin(valid_addrs)
    tx_addr_agg = (
        tx_addr_raw[valid_ta]
        .groupby(["txId", "output_address"], as_index=False)
        .size()
        .rename(columns={"size": "weight"})
    )
    tx_addr_agg["weight"] = tx_addr_agg["weight"].astype(np.int32)
    tx_addr_agg["src"] = "tx_" + tx_addr_agg["txId"].astype(str)
    tx_addr_agg["dst"] = "addr_" + tx_addr_agg["output_address"].astype(str)
    tx_addr_agg.to_parquet(PROCESSED_DIR / "bipartite_tx_addr.parquet", index=False)

    stats["tables"]["bipartite_addr_tx"] = {
        "raw_edges": raw_addr_tx_count,
        "unique_valid_edges": int(len(addr_tx_agg)),
        "dangling_filtered": int((~valid_at).sum()),
    }
    stats["tables"]["bipartite_tx_addr"] = {
        "raw_edges": raw_tx_addr_count,
        "unique_valid_edges": int(len(tx_addr_agg)),
        "dangling_filtered": int((~valid_ta).sum()),
    }

    # -------------------------------------------------------------------------
    # 6. Unified Heterogeneous Multigraph Tables for Spark GraphFrames
    # -------------------------------------------------------------------------
    logger.info("Building unified heterogeneous vertices and edges Parquet tables...")
    v_tx = pd.DataFrame(
        {
            "id": tx_df["node_id"],
            "node_type": "Transaction",
            "label": tx_df["label"].astype(np.int8),
            "time_step": tx_df["time_step"].astype(np.int16),
            "btc_volume": tx_df["total_BTC"].astype(np.float32),
            "fee_volume": tx_df["fees"].astype(np.float32),
            "activity_count": (
                tx_df["num_input_addresses"] + tx_df["num_output_addresses"]
            ).astype(np.float32),
        }
    )
    v_addr = pd.DataFrame(
        {
            "id": wallets_unique["node_id"],
            "node_type": "Wallet",
            "label": wallets_unique["label"].astype(np.int8),
            "time_step": wallets_unique["first_time_step"].astype(np.int16),
            "btc_volume": wallets_unique["btc_transacted_total"].astype(np.float32),
            "fee_volume": wallets_unique["fees_total"].astype(np.float32),
            "activity_count": wallets_unique["total_txs"].astype(np.float32),
        }
    )
    hetero_vertices = pd.concat([v_tx, v_addr], ignore_index=True)
    hetero_vertices.to_parquet(PROCESSED_DIR / "hetero_vertices.parquet", index=False)

    e_tx = pd.DataFrame(
        {
            "src": tx_edges_agg["src"],
            "dst": tx_edges_agg["dst"],
            "edge_type": "TX_FLOW",
            "weight": np.maximum(tx_edges_agg["edge_btc_weight"], np.float32(1e-6)),
            "multiplicity": tx_edges_agg["multiplicity"].astype(np.int32),
            "is_self_loop": tx_edges_agg["src"] == tx_edges_agg["dst"],
        }
    )
    e_at = pd.DataFrame(
        {
            "src": addr_tx_agg["src"],
            "dst": addr_tx_agg["dst"],
            "edge_type": "FUNDS_INPUT",
            "weight": addr_tx_agg["weight"].astype(np.float32),
            "multiplicity": addr_tx_agg["weight"].astype(np.int32),
            "is_self_loop": False,
        }
    )
    e_ta = pd.DataFrame(
        {
            "src": tx_addr_agg["src"],
            "dst": tx_addr_agg["dst"],
            "edge_type": "FUNDS_OUTPUT",
            "weight": tx_addr_agg["weight"].astype(np.float32),
            "multiplicity": tx_addr_agg["weight"].astype(np.int32),
            "is_self_loop": False,
        }
    )
    e_aa = pd.DataFrame(
        {
            "src": addr_edges_agg["src"],
            "dst": addr_edges_agg["dst"],
            "edge_type": "ACTOR_TRANSFER",
            "weight": addr_edges_agg["weight"].astype(np.float32),
            "multiplicity": addr_edges_agg["weight"].astype(np.int32),
            "is_self_loop": addr_edges_agg["is_self_loop"],
        }
    )
    hetero_edges = pd.concat([e_tx, e_at, e_ta, e_aa], ignore_index=True)
    hetero_edges.to_parquet(PROCESSED_DIR / "hetero_edges.parquet", index=False)

    elapsed = round(time.perf_counter() - t0, 3)
    stats["summary"] = {
        "total_hetero_vertices": int(len(hetero_vertices)),
        "total_hetero_unique_edges": int(len(hetero_edges)),
        "total_raw_edges_ingested": int(
            raw_tx_edge_count + raw_addr_edge_count + raw_addr_tx_count + raw_tx_addr_count
        ),
        "preprocessing_time_sec": elapsed,
    }

    out_json = METRICS_DIR / "ingestion_stats.json"
    out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info(
        "Preprocessing completed in %.2fs | Hetero Graph: %d vertices, %d unique edges.",
        elapsed,
        len(hetero_vertices),
        len(hetero_edges),
    )
    return stats


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    preprocess_ellipticpp()
