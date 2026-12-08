"""Formal Heterogeneous Attributed Temporal Graph Schema for Elliptic++ AML Analytics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Dict, List

from src.config import METRICS_DIR, ensure_directories


@dataclass(frozen=True)
class NodeTypeSpec:
    """Formal specification of a vertex domain in the heterogeneous graph."""

    name: str
    id_prefix: str
    primary_key: str
    feature_dimensionality: int
    temporal_attribute: str
    label_attribute: str
    key_domain_attributes: List[str]
    description: str


@dataclass(frozen=True)
class EdgeTypeSpec:
    """Formal specification of a directed relation in the heterogeneous multigraph."""

    name: str
    source_type: str
    target_type: str
    directed: bool
    weight_attribute: str
    temporal_semantics: str
    allows_self_loops: bool
    description: str


def get_ellipticpp_schema() -> Dict[str, object]:
    """Return the formal heterogeneous temporal attributed multigraph schema specification."""
    node_types = [
        NodeTypeSpec(
            name="Transaction",
            id_prefix="tx_",
            primary_key="txId",
            feature_dimensionality=182,
            temporal_attribute="time_step (1..49, ~2-week Bitcoin block intervals)",
            label_attribute="label (1=Illicit, 2=Licit, 3=Unknown)",
            key_domain_attributes=[
                "total_BTC",
                "fees",
                "size",
                "num_input_addresses",
                "num_output_addresses",
                "in_BTC_mean",
                "out_BTC_mean",
                "Local_feature_1..93",
                "Aggregate_feature_1..72",
            ],
            description=(
                "Bitcoin UTXO settlement event consuming one or more input UTXOs and "
                "creating output UTXOs within a single block."
            ),
        ),
        NodeTypeSpec(
            name="Wallet",
            id_prefix="addr_",
            primary_key="address",
            feature_dimensionality=55,
            temporal_attribute="first_time_step..last_time_step (active block span)",
            label_attribute="label (1=Illicit, 2=Licit, 3=Unknown)",
            key_domain_attributes=[
                "btc_transacted_total",
                "btc_sent_total",
                "btc_received_total",
                "fees_total",
                "fees_as_share_mean",
                "lifetime_in_blocks",
                "total_txs",
                "num_txs_as_sender",
                "num_txs_as_receiver",
                "num_addr_transacted_multiple",
            ],
            description=(
                "Persistent cryptographic Bitcoin actor address aggregated across all "
                "active temporal windows while preserving behavioral trajectory statistics."
            ),
        ),
    ]

    edge_types = [
        EdgeTypeSpec(
            name="TX_FLOW",
            source_type="Transaction",
            target_type="Transaction",
            directed=True,
            weight_attribute="edge_btc_weight (BTC volume of funding transaction)",
            temporal_semantics="Causal UTXO spending lineage within or across time steps (delta_t >= 0)",
            allows_self_loops=False,
            description="Directed payment flow where an output UTXO of src_tx is spent as an input of dst_tx.",
        ),
        EdgeTypeSpec(
            name="FUNDS_INPUT",
            source_type="Wallet",
            target_type="Transaction",
            directed=True,
            weight_attribute="weight (input UTXO multiplicity)",
            temporal_semantics="Instantaneous signing/funding event at transaction block height",
            allows_self_loops=False,
            description="Bipartite edge linking a sender wallet address to the transaction it funds.",
        ),
        EdgeTypeSpec(
            name="FUNDS_OUTPUT",
            source_type="Transaction",
            target_type="Wallet",
            directed=True,
            weight_attribute="weight (output UTXO multiplicity)",
            temporal_semantics="Instantaneous settlement crediting recipient or change wallet",
            allows_self_loops=False,
            description="Bipartite edge linking a transaction to a recipient or change wallet address.",
        ),
        EdgeTypeSpec(
            name="ACTOR_TRANSFER",
            source_type="Wallet",
            target_type="Wallet",
            directed=True,
            weight_attribute="weight (historical co-transaction transfer multiplicity)",
            temporal_semantics="Projected cumulative directed money flow between Bitcoin actors",
            allows_self_loops=True,
            description=(
                "Projected 2-hop bipartite flow (Wallet -> Transaction -> Wallet). "
                "Self-loops explicitly encode UTXO change-address recycling, a key behavioral signal in peeling chains."
            ),
        ),
    ]

    schema = {
        "graph_paradigm": "Heterogeneous Attributed Temporal Directed Multigraph",
        "formal_notation": "G = (V_tx U V_addr, E_tx U E_in U E_out U E_addr, X_tx, X_addr, W, tau)",
        "design_justification": [
            "Heterogeneous Bipartite + Projected Coupling: Pure transaction graphs lose persistent actor identity across peeling chains, whereas pure wallet graphs collapse multi-input/multi-output (coinjoin/mixing) transaction structure. Maintaining both Transaction and Wallet layers with bipartite FUNDS_INPUT/FUNDS_OUTPUT bridges preserves complete UTXO semantics.",
            "Directed Weighted Edges: Illicit laundering pathways (layering, smurfing, peeling chains) are inherently asymmetric; edge direction encodes capital flow while BTC volume and transfer multiplicity distinguish high-frequency automated laundering conduits from incidental one-off transfers.",
            "Explicit Self-Loop Retention in Wallet Layer: Unlike social graphs where self-loops are noise, Bitcoin UTXO protocols return unspent change to sender addresses; retaining self-loop multiplicity captures change-address reuse vs. ephemeral obfuscation.",
            "Strict Temporal Partitioning (tau in 1..49): Prevents temporal data leakage during ML/GNN training and enables empirical evaluation of concept drift following the AlphaBay darknet market shutdown at t=43.",
        ],
        "node_types": [asdict(nt) for nt in node_types],
        "edge_types": [asdict(et) for et in edge_types],
    }
    return schema


def export_schema_spec() -> Dict[str, object]:
    """Write the formal graph schema specification JSON to data/metrics/graph_schema_spec.json."""
    ensure_directories()
    schema = get_ellipticpp_schema()
    out_path = METRICS_DIR / "graph_schema_spec.json"
    out_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return schema
