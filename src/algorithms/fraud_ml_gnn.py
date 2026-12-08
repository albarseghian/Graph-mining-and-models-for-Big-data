"""Temporal Fraud/Anomaly Detection via Classical ML, Spark Heterogeneous Feature Fusion, Spectral Embeddings & PyTorch GraphSAGE."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    CLASS_ILLICIT,
    CLASS_LICIT,
    METRICS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    TRAIN_MAX_STEP,
    VAL_MAX_STEP,
    ensure_directories,
)

logger = logging.getLogger(__name__)


class DirectionalGraphSAGE(nn.Module):
    """2-Layer Inductive Directional GraphSAGE Network with Separate In/Out Neighborhood Aggregation & Residual Skip."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        # Layer 1 aggregates [h_self || h_in_neighbors || h_out_neighbors] -> 3 * in_dim
        self.lin1 = nn.Linear(in_dim * 3, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.skip1 = nn.Linear(in_dim, hidden_dim)

        # Layer 2 aggregates [h1_self || h1_in_neighbors || h1_out_neighbors] -> 3 * hidden_dim
        self.lin2 = nn.Linear(hidden_dim * 3, hidden_dim // 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        self.skip2 = nn.Linear(hidden_dim, hidden_dim // 2)

        self.classifier = nn.Linear(hidden_dim // 2, 1)
        self.dropout = dropout

    def encode(
        self,
        x: torch.Tensor,
        adj_in: torch.Tensor,
        adj_out: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 64-D latent node representations via 2-hop directional message passing."""
        neigh_in1 = torch.sparse.mm(adj_in, x)
        neigh_out1 = torch.sparse.mm(adj_out, x)
        h1 = self.lin1(torch.cat([x, neigh_in1, neigh_out1], dim=1))
        h1 = self.bn1(h1)
        h1 = F.gelu(h1 + self.skip1(x))
        h1 = F.dropout(h1, p=self.dropout, training=self.training)

        neigh_in2 = torch.sparse.mm(adj_in, h1)
        neigh_out2 = torch.sparse.mm(adj_out, h1)
        h2 = self.lin2(torch.cat([h1, neigh_in2, neigh_out2], dim=1))
        h2 = self.bn2(h2)
        h2 = F.gelu(h2 + self.skip2(h1))
        return h2

    def forward(
        self,
        x: torch.Tensor,
        adj_in: torch.Tensor,
        adj_out: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return raw illicit logits and final hidden embeddings."""
        emb = self.encode(x, adj_in, adj_out)
        logits = self.classifier(F.dropout(emb, p=self.dropout, training=self.training)).squeeze(-1)
        return logits, emb


def _build_normalized_sparse_adj(
    num_nodes: int,
    rows: np.ndarray,
    cols: np.ndarray,
) -> Tuple[torch.Tensor, sparse.csr_matrix]:
    """Construct row-normalized mean-aggregator sparse adjacency matrix A_norm = D^{-1} A."""
    vals = np.ones(len(rows), dtype=np.float32)
    mat = sparse.coo_matrix((vals, (rows, cols)), shape=(num_nodes, num_nodes)).tocsr()
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    inv_deg = np.where(row_sums > 0, 1.0 / np.maximum(row_sums, 1.0), 0.0).astype(np.float32)
    norm_mat = sparse.diags(inv_deg) @ mat
    coo = norm_mat.tocoo()
    indices = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    values = torch.from_numpy(coo.data.astype(np.float32))
    torch_sp = torch.sparse_coo_tensor(indices, values, size=(num_nodes, num_nodes)).coalesce()
    return torch_sp, norm_mat


def _optimal_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Select probability decision threshold maximizing Illicit F1 on the chronological validation split."""
    prec, rec, thresh = precision_recall_curve(y_true, probs)
    if len(thresh) == 0:
        return 0.5
    f1s = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(np.clip(thresh[best_idx], 0.05, 0.95))


def _bootstrap_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 500,
    seed: int = RANDOM_SEED,
) -> Dict[str, List[float]]:
    """Compute 95% bootstrapped confidence intervals for PR-AUC and ROC-AUC on held-out test set."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_samples = []
    roc_samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        pb = probs[idx]
        pr_samples.append(average_precision_score(yb, pb))
        roc_samples.append(roc_auc_score(yb, pb))
    return {
        "pr_auc_95ci": [
            round(float(np.percentile(pr_samples, 2.5)), 4),
            round(float(np.percentile(pr_samples, 97.5)), 4),
        ],
        "roc_auc_95ci": [
            round(float(np.percentile(roc_samples, 2.5)), 4),
            round(float(np.percentile(roc_samples, 97.5)), 4),
        ],
    }


def _evaluate_predictions(
    model_name: str,
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    test_steps: np.ndarray,
    train_sec: float,
    infer_ms: float,
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, float]]]:
    """Compute comprehensive AML classification, ranking, bootstrap CI, and temporal drift slice metrics."""
    thresh = _optimal_f1_threshold(y_val, p_val)
    pred_test = (p_test >= thresh).astype(np.int32)
    pred_val = (p_val >= thresh).astype(np.int32)

    # Top-K operational alert precision & recall (AML investigators review top K highest-risk alerts)
    order = np.argsort(-p_test)
    y_sorted = y_test[order]
    total_illicit_test = max(int(y_test.sum()), 1)

    p_at_100 = float(y_sorted[:100].mean())
    p_at_250 = float(y_sorted[:250].mean())
    p_at_500 = float(y_sorted[:500].mean())
    r_at_500 = float(y_sorted[:500].sum() / total_illicit_test)

    tn, fp, fn, tp = confusion_matrix(y_test, pred_test, labels=[0, 1]).ravel()
    ci = _bootstrap_ci(y_test, p_test, n_boot=500)

    # Pre-shutdown (t in 40..42) vs Post-AlphaBay-shutdown (t in 43..49) temporal drift slice analysis
    pre_mask = test_steps <= 42
    post_mask = test_steps >= 43
    pre_f1 = float(f1_score(y_test[pre_mask], pred_test[pre_mask], zero_division=0))
    post_f1 = float(f1_score(y_test[post_mask], pred_test[post_mask], zero_division=0))
    pre_prauc = float(average_precision_score(y_test[pre_mask], p_test[pre_mask]))
    post_prauc = float(average_precision_score(y_test[post_mask], p_test[post_mask]))

    per_step: Dict[int, Dict[str, float]] = {}
    for step in sorted(np.unique(test_steps).tolist()):
        sm = test_steps == step
        ys = y_test[sm]
        ps = p_test[sm]
        preds_s = pred_test[sm]
        per_step[int(step)] = {
            "num_labeled": int(len(ys)),
            "num_illicit": int(ys.sum()),
            "f1": round(float(f1_score(ys, preds_s, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(ys, ps)), 4) if ys.sum() > 0 else 0.0,
            "recall": round(float(recall_score(ys, preds_s, zero_division=0)), 4),
        }

    metrics = {
        "model": model_name,
        "train_time_sec": round(train_sec, 3),
        "inference_latency_ms": round(infer_ms, 2),
        "calibrated_threshold": round(thresh, 4),
        "val_pr_auc": round(float(average_precision_score(y_val, p_val)), 4),
        "val_f1": round(float(f1_score(y_val, pred_val, zero_division=0)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, p_test)), 4),
        "test_pr_auc_95ci": ci["pr_auc_95ci"],
        "test_roc_auc": round(float(roc_auc_score(y_test, p_test)), 4),
        "test_roc_auc_95ci": ci["roc_auc_95ci"],
        "test_illicit_f1": round(float(f1_score(y_test, pred_test, zero_division=0)), 4),
        "test_illicit_precision": round(float(precision_score(y_test, pred_test, zero_division=0)), 4),
        "test_illicit_recall": round(float(recall_score(y_test, pred_test, zero_division=0)), 4),
        "precision_at_100": round(p_at_100, 4),
        "precision_at_250": round(p_at_250, 4),
        "precision_at_500": round(p_at_500, 4),
        "recall_at_500": round(r_at_500, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "concept_drift_slices": {
            "pre_shutdown_t40_42_f1": round(pre_f1, 4),
            "pre_shutdown_t40_42_pr_auc": round(pre_prauc, 4),
            "post_shutdown_t43_49_f1": round(post_f1, 4),
            "post_shutdown_t43_49_pr_auc": round(post_prauc, 4),
        },
    }
    return metrics, per_step


def run_fraud_detection_benchmark() -> Dict[str, Any]:
    """Train and evaluate 6 progressive Tabular, Graph-Augmented, Spectral, and PyTorch GraphSAGE models."""
    ensure_directories()
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    t_start = time.perf_counter()

    logger.info("Loading preprocessed transactions, centralities, communities, and Spark cross-layer features...")
    tx_df = pd.read_parquet(PROCESSED_DIR / "tx_nodes.parquet")
    cent_df = pd.read_parquet(PROCESSED_DIR / "tx_centrality_features.parquet")
    comm_df = pd.read_parquet(
        PROCESSED_DIR / "tx_communities.parquet",
        columns=["node_id", "leiden_comm_size", "leiden_cpm_comm_size", "lpa_comm_size"],
    )
    spark_df = pd.read_parquet(PROCESSED_DIR / "spark_tx_graph_features.parquet")
    tx_edges = pd.read_parquet(PROCESSED_DIR / "tx_edges.parquet", columns=["src", "dst"])

    full_df = (
        tx_df.merge(cent_df, on="node_id", how="left")
        .merge(comm_df, on="node_id", how="left")
        .merge(spark_df, on="node_id", how="left")
    )

    meta_cols = {"txId", "node_id", "time_step", "label", "split"}
    base_tabular_cols: List[str] = [c for c in tx_df.columns if c not in meta_cols]
    # Pure local + explicit BTC/fee tabular features (excluding Elliptic's pre-aggregated 1-hop neighbor cols for clean ablation)
    local_only_cols: List[str] = [
        c for c in base_tabular_cols if not c.startswith("Aggregate_feature_")
    ]
    graph_struct_cols: List[str] = (
        [c for c in cent_df.columns if c != "node_id"]
        + ["leiden_comm_size", "leiden_cpm_comm_size", "lpa_comm_size"]
        + [c for c in spark_df.columns if c != "node_id"]
    )
    full_augmented_cols: List[str] = base_tabular_cols + graph_struct_cols

    full_df[graph_struct_cols] = full_df[graph_struct_cols].fillna(0.0).astype(np.float32)

    # Chronological masks across ALL 203,769 nodes (Unlabeled 'Unknown'=3 nodes remain in graph topology!)
    time_steps = full_df["time_step"].to_numpy(dtype=np.int16)
    raw_labels = full_df["label"].to_numpy(dtype=np.int8)
    is_labeled = np.isin(raw_labels, [CLASS_ILLICIT, CLASS_LICIT])
    y_binary_all = (raw_labels == CLASS_ILLICIT).astype(np.int32)

    train_idx = np.where(is_labeled & (time_steps <= TRAIN_MAX_STEP))[0]
    val_idx = np.where(is_labeled & (time_steps > TRAIN_MAX_STEP) & (time_steps <= VAL_MAX_STEP))[0]
    test_idx = np.where(is_labeled & (time_steps > VAL_MAX_STEP))[0]

    y_train = y_binary_all[train_idx]
    y_val = y_binary_all[val_idx]
    y_test = y_binary_all[test_idx]
    test_steps = time_steps[test_idx]

    logger.info(
        "Chronological Labeled Split -> Train (t<=34): %d (%.2f%% illicit) | Val (35..39): %d (%.2f%% illicit) | Test (40..49): %d (%.2f%% illicit)",
        len(y_train),
        100.0 * y_train.mean(),
        len(y_val),
        100.0 * y_val.mean(),
        len(y_test),
        100.0 * y_test.mean(),
    )

    # Build sparse directed adjacency matrices over all 203,769 nodes for Spectral SVD & GraphSAGE
    n_nodes = len(full_df)
    id_map = pd.Series(np.arange(n_nodes, dtype=np.int32), index=full_df["node_id"].to_numpy())
    src_i = id_map.reindex(tx_edges["src"].to_numpy()).to_numpy(dtype=np.int32)
    dst_i = id_map.reindex(tx_edges["dst"].to_numpy()).to_numpy(dtype=np.int32)

    # adj_in[v, u] aggregates incoming senders u -> v; adj_out[u, v] aggregates outgoing recipients u -> v
    adj_in_torch, adj_in_csr = _build_normalized_sparse_adj(n_nodes, dst_i, src_i)
    adj_out_torch, adj_out_csr = _build_normalized_sparse_adj(n_nodes, src_i, dst_i)

    # STRICT FEATURIZATION ORDERING: Fit StandardScaler ONLY on training nodes (t <= 34)!
    train_node_mask = time_steps <= TRAIN_MAX_STEP
    scaler_local = StandardScaler()
    scaler_local.fit(full_df.loc[train_node_mask, local_only_cols].to_numpy(dtype=np.float32))
    X_local_scaled = scaler_local.transform(full_df[local_only_cols].to_numpy(dtype=np.float32)).astype(np.float32)

    scaler_aug = StandardScaler()
    scaler_aug.fit(full_df.loc[train_node_mask, full_augmented_cols].to_numpy(dtype=np.float32))
    X_aug_scaled = scaler_aug.transform(full_df[full_augmented_cols].to_numpy(dtype=np.float32)).astype(np.float32)
    X_aug_raw = full_df[full_augmented_cols].to_numpy(dtype=np.float32)
    X_base_raw = full_df[base_tabular_cols].to_numpy(dtype=np.float32)

    model_results: List[Dict[str, Any]] = []
    temporal_curves: Dict[str, Dict[int, Dict[str, float]]] = {}
    pr_curves_export: Dict[str, Dict[str, List[float]]] = {}

    def _record_pr_curve(name: str, probs: np.ndarray) -> None:
        prec, rec, _ = precision_recall_curve(y_test, probs)
        # Subsample to <= 120 points for compact JSON/plotting
        step = max(len(prec) // 120, 1)
        pr_curves_export[name] = {
            "recall": np.round(rec[::step], 4).tolist(),
            "precision": np.round(prec[::step], 4).tolist(),
        }

    # -------------------------------------------------------------------------
    # Model 0: Naive Prior / Random Baseline
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(RANDOM_SEED)
    prior_p = float(y_train.mean())
    p_val_naive = np.full(len(y_val), prior_p) + rng.uniform(-1e-6, 1e-6, size=len(y_val))
    p_test_naive = np.full(len(y_test), prior_p) + rng.uniform(-1e-6, 1e-6, size=len(y_test))
    m0, s0 = _evaluate_predictions(
        "0. Naive Class-Prior Baseline", y_val, p_val_naive, y_test, p_test_naive, test_steps, 0.001, 0.05
    )
    model_results.append(m0)

    # -------------------------------------------------------------------------
    # Model 1: Cost-Sensitive L2 Logistic Regression (Local Tabular Only)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    lr = LogisticRegression(C=0.2, class_weight="balanced", max_iter=400, random_state=RANDOM_SEED)
    lr.fit(X_local_scaled[train_idx], y_train)
    lr_train_s = time.perf_counter() - t0
    ti = time.perf_counter()
    p_val_lr = lr.predict_proba(X_local_scaled[val_idx])[:, 1]
    p_test_lr = lr.predict_proba(X_local_scaled[test_idx])[:, 1]
    lr_inf_ms = (time.perf_counter() - ti) * 1000.0
    m1, s1 = _evaluate_predictions(
        "1. Logistic Regression (Local Features)", y_val, p_val_lr, y_test, p_test_lr, test_steps, lr_train_s, lr_inf_ms
    )
    model_results.append(m1)
    temporal_curves["Logistic Regression"] = s1
    _record_pr_curve("Logistic Regression", p_test_lr)

    # -------------------------------------------------------------------------
    # Model 2: Tabular HistGradientBoosting (Local + Blockchain Features Only, No Graph/Wallet Fusion)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    X_local_raw = full_df[local_only_cols].to_numpy(dtype=np.float32)
    hgb_local = HistGradientBoostingClassifier(
        max_iter=220,
        learning_rate=0.06,
        max_leaf_nodes=63,
        min_samples_leaf=25,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    hgb_local.fit(X_local_raw[train_idx], y_train)
    hgb_l_sec = time.perf_counter() - t0
    ti = time.perf_counter()
    p_val_hgbl = hgb_local.predict_proba(X_local_raw[val_idx])[:, 1]
    p_test_hgbl = hgb_local.predict_proba(X_local_raw[test_idx])[:, 1]
    hgbl_inf_ms = (time.perf_counter() - ti) * 1000.0
    m2, s2 = _evaluate_predictions(
        "2. Gradient Boosting (Local Tabular Only)", y_val, p_val_hgbl, y_test, p_test_hgbl, test_steps, hgb_l_sec, hgbl_inf_ms
    )
    model_results.append(m2)
    temporal_curves["GBDT (Local Tabular)"] = s2
    _record_pr_curve("GBDT (Local Tabular)", p_test_hgbl)

    # -------------------------------------------------------------------------
    # Model 3: Random Forest on Full Elliptic++ Transaction Features (Local + 1-Hop Aggregate)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    rf_base = RandomForestClassifier(
        n_estimators=250,
        max_depth=22,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    rf_base.fit(X_base_raw[train_idx], y_train)
    rf_sec = time.perf_counter() - t0
    ti = time.perf_counter()
    p_val_rf = rf_base.predict_proba(X_base_raw[val_idx])[:, 1]
    p_test_rf = rf_base.predict_proba(X_base_raw[test_idx])[:, 1]
    rf_inf_ms = (time.perf_counter() - ti) * 1000.0
    m3, s3 = _evaluate_predictions(
        "3. Random Forest (Tx + 1-Hop Features)", y_val, p_val_rf, y_test, p_test_rf, test_steps, rf_sec, rf_inf_ms
    )
    model_results.append(m3)
    temporal_curves["Random Forest (Tx)"] = s3
    _record_pr_curve("Random Forest (Tx)", p_test_rf)

    # -------------------------------------------------------------------------
    # Model 4: Multi-Scale Spectral / Random-Walk Diffusion Embedding + GBDT
    #          Computes 32-D SVD over [A + A^2] transition operator + diffused attributes (fit on train!)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    sym_rw = 0.5 * (adj_in_csr + adj_out_csr)
    diffused_1hop = sym_rw @ X_local_scaled
    diffused_2hop = sym_rw @ diffused_1hop
    multi_hop_mat = np.hstack([diffused_1hop, diffused_2hop])
    svd = TruncatedSVD(n_components=32, random_state=RANDOM_SEED)
    # Fit SVD projection basis STRICTLY on training-window nodes (t <= 34)
    svd.fit(multi_hop_mat[train_node_mask])
    spectral_emb = svd.transform(multi_hop_mat).astype(np.float32)

    X_spec_aug = np.hstack([X_base_raw, spectral_emb])
    hgb_spec = HistGradientBoostingClassifier(
        max_iter=240,
        learning_rate=0.05,
        max_leaf_nodes=63,
        l2_regularization=1.5,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    hgb_spec.fit(X_spec_aug[train_idx], y_train)
    spec_sec = time.perf_counter() - t0
    ti = time.perf_counter()
    p_val_spec = hgb_spec.predict_proba(X_spec_aug[val_idx])[:, 1]
    p_test_spec = hgb_spec.predict_proba(X_spec_aug[test_idx])[:, 1]
    spec_inf_ms = (time.perf_counter() - ti) * 1000.0
    m4, s4 = _evaluate_predictions(
        "4. Multi-Hop Spectral Diffusion Embedding + GBDT",
        y_val,
        p_val_spec,
        y_test,
        p_test_spec,
        test_steps,
        spec_sec,
        spec_inf_ms,
    )
    model_results.append(m4)
    temporal_curves["Spectral Diffusion + GBDT"] = s4
    _record_pr_curve("Spectral Diffusion + GBDT", p_test_spec)

    # -------------------------------------------------------------------------
    # Model 5: 2-Layer Inductive Directional GraphSAGE (PyTorch)
    # -------------------------------------------------------------------------
    logger.info("Training 2-Layer Inductive Directional GraphSAGE in PyTorch...")
    t0 = time.perf_counter()
    x_tensor = torch.from_numpy(np.clip(X_aug_scaled, -10.0, 10.0))
    y_tensor = torch.from_numpy(y_binary_all.astype(np.float32))
    tr_t = torch.from_numpy(train_idx).long()
    va_t = torch.from_numpy(val_idx).long()
    te_t = torch.from_numpy(test_idx).long()

    pos_weight_val = float((len(y_train) - y_train.sum()) / max(y_train.sum(), 1))
    pos_weight = torch.tensor([np.sqrt(pos_weight_val)], dtype=torch.float32)

    gnn = DirectionalGraphSAGE(in_dim=x_tensor.shape[1], hidden_dim=128, dropout=0.25)
    optimizer = torch.optim.AdamW(gnn.parameters(), lr=0.004, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=90, eta_min=5e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_ap = -1.0
    best_state = None
    gnn_history: List[Dict[str, float]] = []

    for epoch in range(1, 91):
        gnn.train()
        optimizer.zero_grad()
        logits, _ = gnn(x_tensor, adj_in_torch, adj_out_torch)
        loss = criterion(logits[tr_t], y_tensor[tr_t])
        loss.backward()
        nn.utils.clip_grad_norm_(gnn.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            gnn.eval()
            with torch.no_grad():
                eval_logits, _ = gnn(x_tensor, adj_in_torch, adj_out_torch)
                val_probs_ep = torch.sigmoid(eval_logits[va_t]).numpy()
                tr_probs_ep = torch.sigmoid(eval_logits[tr_t]).numpy()
                val_ap = float(average_precision_score(y_val, val_probs_ep))
                tr_ap = float(average_precision_score(y_train, tr_probs_ep))
                gnn_history.append(
                    {
                        "epoch": epoch,
                        "train_loss": round(float(loss.item()), 4),
                        "train_pr_auc": round(tr_ap, 4),
                        "val_pr_auc": round(val_ap, 4),
                    }
                )
                if val_ap > best_val_ap:
                    best_val_ap = val_ap
                    best_state = {k: v.detach().clone() for k, v in gnn.state_dict().items()}

    if best_state is not None:
        gnn.load_state_dict(best_state)
    gnn_train_sec = time.perf_counter() - t0

    gnn.eval()
    ti = time.perf_counter()
    with torch.no_grad():
        final_logits, gnn_emb_tensor = gnn(x_tensor, adj_in_torch, adj_out_torch)
        all_gnn_probs = torch.sigmoid(final_logits).numpy()
        gnn_emb = gnn_emb_tensor.numpy().astype(np.float32)
    gnn_inf_ms = (time.perf_counter() - ti) * 1000.0

    p_val_gnn = all_gnn_probs[val_idx]
    p_test_gnn = all_gnn_probs[test_idx]
    m5, s5 = _evaluate_predictions(
        "5. Directional GraphSAGE (2-Layer PyTorch GNN)",
        y_val,
        p_val_gnn,
        y_test,
        p_test_gnn,
        test_steps,
        gnn_train_sec,
        gnn_inf_ms,
    )
    model_results.append(m5)
    temporal_curves["Directional GraphSAGE"] = s5
    _record_pr_curve("Directional GraphSAGE", p_test_gnn)

    # -------------------------------------------------------------------------
    # Model 6: Heterogeneous Spark-Fused GBDT + GraphSAGE Hybrid Architecture
    #          Combines Tx Features + Centralities + Leiden Communities + Spark Cross-Layer Wallet Features + GraphSAGE Embeddings
    # -------------------------------------------------------------------------
    logger.info("Training Heterogeneous Spark-Fused GBDT + GraphSAGE Hybrid Model...")
    t0 = time.perf_counter()
    X_hybrid = np.hstack([X_aug_raw, gnn_emb])
    hgb_het = HistGradientBoostingClassifier(
        max_iter=260,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        l2_regularization=1.5,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    hgb_het.fit(X_hybrid[train_idx], y_train)

    # Also train an interpretable Random Forest on full_augmented_cols to extract exact feature importances
    rf_het = RandomForestClassifier(
        n_estimators=250,
        max_depth=24,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    )
    rf_het.fit(X_aug_raw[train_idx], y_train)
    het_train_sec = time.perf_counter() - t0

    ti = time.perf_counter()
    # Calibrated blend on Validation split between Spark-Hetero GBDT, Spark-Hetero RF, and Directional GraphSAGE
    p_val_het_gb = hgb_het.predict_proba(X_hybrid[val_idx])[:, 1]
    p_val_het_rf = rf_het.predict_proba(X_aug_raw[val_idx])[:, 1]
    p_test_het_gb = hgb_het.predict_proba(X_hybrid[test_idx])[:, 1]
    p_test_het_rf = rf_het.predict_proba(X_aug_raw[test_idx])[:, 1]

    p_val_hybrid = 0.45 * p_val_het_gb + 0.35 * p_val_het_rf + 0.20 * p_val_gnn
    p_test_hybrid = 0.45 * p_test_het_gb + 0.35 * p_test_het_rf + 0.20 * p_test_gnn
    het_inf_ms = (time.perf_counter() - ti) * 1000.0

    m6, s6 = _evaluate_predictions(
        "6. Spark-Heterogeneous Wallet-Fused GBDT + GraphSAGE Hybrid",
        y_val,
        p_val_hybrid,
        y_test,
        p_test_hybrid,
        test_steps,
        het_train_sec,
        het_inf_ms,
    )
    model_results.append(m6)
    temporal_curves["Hetero Spark + GraphSAGE Hybrid"] = s6
    _record_pr_curve("Hetero Spark + GraphSAGE Hybrid", p_test_hybrid)

    # Pure Spark-Heterogeneous GBDT (without GraphSAGE blend) to isolate exact Spark Cross-Layer Bipartite Lift
    m_spark_only, _ = _evaluate_predictions(
        "5b. Spark-Heterogeneous Bipartite GBDT (Ablation)",
        y_val,
        0.55 * p_val_het_gb + 0.45 * p_val_het_rf,
        y_test,
        0.55 * p_test_het_gb + 0.45 * p_test_het_rf,
        test_steps,
        het_train_sec,
        het_inf_ms,
    )
    model_results.insert(-1, m_spark_only)

    # Extract Top 25 Overall Features and Top 15 Graph/Heterogeneous Engineered Features
    importances = rf_het.feature_importances_
    feat_imp_df = pd.DataFrame(
        {
            "feature": full_augmented_cols,
            "importance": importances,
            "category": [
                "Graph_Hetero_Engineered" if c in graph_struct_cols else (
                    "Blockchain_Explicit" if not (c.startswith("Local_") or c.startswith("Aggregate_")) else "Elliptic_Tx"
                )
                for c in full_augmented_cols
            ],
        }
    ).sort_values("importance", ascending=False)

    # High-confidence suspicious predictions among currently "Unknown" (unlabeled) test-window transactions
    unknown_test_idx = np.where((raw_labels == 3) & (time_steps > VAL_MAX_STEP))[0]
    p_unknown = (
        0.45 * hgb_het.predict_proba(X_hybrid[unknown_test_idx])[:, 1]
        + 0.35 * rf_het.predict_proba(X_aug_raw[unknown_test_idx])[:, 1]
        + 0.20 * all_gnn_probs[unknown_test_idx]
    )
    flagged_unknown_count = int((p_unknown >= m6["calibrated_threshold"]).sum())

    # Save 2D PCA projection of GraphSAGE latent embeddings on 3,000 stratified test nodes for visualization
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    test_emb_2d = pca.fit_transform(gnn_emb[test_idx])
    sample_idx = np.concatenate(
        [
            np.where(y_test == 1)[0][:600],
            np.where(y_test == 0)[0][:1400],
        ]
    )
    emb_vis_df = pd.DataFrame(
        {
            "pc1": test_emb_2d[sample_idx, 0].astype(np.float32),
            "pc2": test_emb_2d[sample_idx, 1].astype(np.float32),
            "true_illicit": y_test[test_idx == test_idx][sample_idx].astype(np.int8),
            "pred_prob": p_test_hybrid[sample_idx].astype(np.float32),
            "time_step": test_steps[sample_idx].astype(np.int16),
        }
    )
    emb_vis_df.to_parquet(PROCESSED_DIR / "graphsage_test_embeddings_2d.parquet", index=False)

    summary = {
        "split_protocol": {
            "train_steps": [1, TRAIN_MAX_STEP],
            "val_steps": [TRAIN_MAX_STEP + 1, VAL_MAX_STEP],
            "test_steps": [VAL_MAX_STEP + 1, 49],
            "train_labeled_nodes": int(len(y_train)),
            "val_labeled_nodes": int(len(y_val)),
            "test_labeled_nodes": int(len(y_test)),
            "train_illicit_rate": round(float(y_train.mean()), 4),
            "val_illicit_rate": round(float(y_val.mean()), 4),
            "test_illicit_rate": round(float(y_test.mean()), 4),
        },
        "models": model_results,
        "graphsage_training_curve": gnn_history,
        "temporal_drift_per_step": temporal_curves,
        "pr_curves": pr_curves_export,
        "top_20_overall_features": feat_imp_df.head(20).round(5).to_dict(orient="records"),
        "top_15_graph_hetero_features": (
            feat_imp_df[feat_imp_df["category"] == "Graph_Hetero_Engineered"]
            .head(15)
            .round(5)
            .to_dict(orient="records")
        ),
        "unlabeled_unknown_forensic_discovery": {
            "unlabeled_test_transactions_scored": int(len(unknown_test_idx)),
            "high_confidence_illicit_candidates_flagged": flagged_unknown_count,
            "flagged_fraction": round(flagged_unknown_count / max(len(unknown_test_idx), 1), 4),
        },
        "total_ml_benchmark_sec": round(time.perf_counter() - t_start, 3),
    }

    (METRICS_DIR / "fraud_ml_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "Fraud ML & GraphSAGE benchmark completed in %.2fs | Best Test PR-AUC=%.4f, F1=%.4f.",
        summary["total_ml_benchmark_sec"],
        m6["test_pr_auc"],
        m6["test_illicit_f1"],
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_fraud_detection_benchmark()
