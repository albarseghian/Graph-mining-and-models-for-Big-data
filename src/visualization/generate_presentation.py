"""Generate M2 Defense Presentation in PowerPoint (.pptx), Interactive HTML5 (.html), and Marp Markdown (.md)."""

from __future__ import annotations

import base64
import html
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.config import DOCS_DIR, METRICS_DIR, VIS_DIR, ensure_directories

logger = logging.getLogger(__name__)

# Theme Palette
C_NAVY = RGBColor(15, 23, 42)       # #0F172A
C_ROYAL = RGBColor(30, 58, 138)     # #1E3A8A
C_CYAN = RGBColor(56, 189, 248)     # #38BDF8
C_BG = RGBColor(248, 250, 252)      # #F8FAFC
C_WHITE = RGBColor(255, 255, 255)   # #FFFFFF
C_BORDER = RGBColor(203, 213, 225)  # #CBD5E1
C_TEXT = RGBColor(30, 41, 59)       # #1E293B
C_MUTED = RGBColor(100, 116, 139)   # #64748B
C_RED = RGBColor(214, 39, 40)       # #D62728
C_GREEN = RGBColor(22, 163, 74)     # #16A34A
C_ORANGE = RGBColor(230, 85, 13)    # #E6550D
C_ROW_ALT = RGBColor(241, 245, 249) # #F1F5F9


def _load_metric(name: str) -> Dict[str, Any]:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def _set_slide_bg(slide: Any, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header_footer(
    slide: Any,
    kicker: str,
    title: str,
    slide_num: int,
    total_slides: int,
) -> None:
    """Render standardized executive navy header banner and subtle academic footer."""
    banner = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.08)
    )
    banner.fill.solid()
    banner.fill.fore_color.rgb = C_NAVY
    banner.line.fill.background()

    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.05)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = C_CYAN
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.10), Inches(12.3), Inches(0.92))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    p0.text = kicker.upper()
    p0.font.size = Pt(10)
    p0.font.bold = True
    p0.font.color.rgb = C_CYAN
    p0.font.name = "Calibri"

    p1 = tf.add_paragraph()
    p1.text = title
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = C_WHITE
    p1.font.name = "Calibri"

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.15), Inches(12.333), Inches(0.28))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.text = f"M2 Graph Mining & Models for Big Data  |  Elliptic++ Heterogeneous Bitcoin AML Analytics          Slide {slide_num} / {total_slides}"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = C_MUTED
    fp.font.name = "Calibri"


def _add_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    title: Optional[str] = None,
    bullets: Optional[Sequence[Tuple[str, str]]] = None,
    font_pt: float = 12.5,
) -> Any:
    """Add a clean white bordered card with optional bold-lead bullet points."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = C_WHITE
    card.line.color.rgb = C_BORDER
    card.line.width = Pt(1.0)

    if title or bullets:
        tb = slide.shapes.add_textbox(
            Inches(left + 0.18),
            Inches(top + 0.14),
            Inches(width - 0.36),
            Inches(height - 0.24),
        )
        tf = tb.text_frame
        tf.word_wrap = True
        first_used = False

        if title:
            p = tf.paragraphs[0]
            first_used = True
            p.text = title
            p.font.size = Pt(font_pt + 2)
            p.font.bold = True
            p.font.color.rgb = C_ROYAL
            p.font.name = "Calibri"
            p.space_after = Pt(6)

        if bullets:
            for lead, body in bullets:
                p = tf.add_paragraph() if first_used else tf.paragraphs[0]
                first_used = True
                p.space_after = Pt(5.5)
                p.line_spacing = 1.12
                r1 = p.add_run()
                r1.text = f"▸ {lead}: " if lead else "▸ "
                r1.font.bold = True
                r1.font.size = Pt(font_pt)
                r1.font.color.rgb = C_NAVY
                r1.font.name = "Calibri"

                r2 = p.add_run()
                r2.text = body
                r2.font.bold = False
                r2.font.size = Pt(font_pt)
                r2.font.color.rgb = C_TEXT
                r2.font.name = "Calibri"
    return card


def _add_kpi_badge(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    accent_color: RGBColor = C_ROYAL,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    box.adjustments[0] = 0.06
    box.fill.solid()
    box.fill.fore_color.rgb = C_WHITE
    box.line.color.rgb = accent_color
    box.line.width = Pt(1.75)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.1), Inches(top + 0.08), Inches(width - 0.2), Inches(height - 0.14)
    )
    tf = tb.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.text = value
    p0.font.size = Pt(20)
    p0.font.bold = True
    p0.font.color.rgb = accent_color
    p0.font.name = "Calibri"

    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    p1.text = label
    p1.font.size = Pt(10.5)
    p1.font.color.rgb = C_TEXT
    p1.font.name = "Calibri"


def _add_fitted_image(
    slide: Any,
    img_path: Path,
    box_left: float,
    box_top: float,
    box_width: float,
    box_height: float,
) -> None:
    """Embed a high-DPI PNG centered inside a bounding box while strictly preserving aspect ratio."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / max(h_px, 1)
    box_aspect = box_width / max(box_height, 1e-6)

    if aspect >= box_aspect:
        final_w = box_width
        final_h = box_width / aspect
    else:
        final_h = box_height
        final_w = box_height * aspect

    left_centered = box_left + (box_width - final_w) / 2.0
    top_centered = box_top + (box_height - final_h) / 2.0
    slide.shapes.add_picture(
        str(img_path),
        Inches(left_centered),
        Inches(top_centered),
        width=Inches(final_w),
        height=Inches(final_h),
    )


def _add_styled_table(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    font_pt: float = 10.5,
) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = shape.table

    for j, h_text in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.font.size = Pt(font_pt)
        p.font.bold = True
        p.font.color.rgb = C_WHITE
        p.font.name = "Calibri"
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT

    for i, row in enumerate(rows, start=1):
        bg_col = C_WHITE if i % 2 == 1 else C_ROW_ALT
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_col
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_pt - 0.5)
            p.font.bold = j == 0
            p.font.color.rgb = C_NAVY if j == 0 else C_TEXT
            p.font.name = "Calibri"
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT


def _set_notes(slide: Any, notes_text: str) -> None:
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = notes_text.strip()


def build_slide_specifications() -> List[Dict[str, Any]]:
    """Compile verified empirical metrics into a unified 14-slide presentation specification."""
    ing = _load_metric("ingestion_stats.json")
    topo = _load_metric("topology_metrics.json")["layers"]
    spark_res = _load_metric("spark_graphframes_results.json")
    spark_bench = _load_metric("spark_scalability_benchmark.json")
    cent = _load_metric("centrality_metrics.json")
    comm = _load_metric("community_metrics.json")
    ml = _load_metric("fraud_ml_metrics.json")

    tx_t = topo["transaction_graph"]
    wa_t = topo["wallet_graph"]
    he_t = topo["heterogeneous_graph"]
    peeling = spark_res["tx_graphframes_analytics"]["peeling_chain_2hop_motifs"]
    best_ml = max(ml["models"], key=lambda x: x["test_pr_auc"])
    rf_ml = next(m for m in ml["models"] if m["model"].startswith("3."))
    hyb_ml = ml["models"][-1]
    unk = ml["unlabeled_unknown_forensic_discovery"]

    slides: List[Dict[str, Any]] = [
        {
            "id": 1,
            "layout": "title",
            "kicker": "Master 2 (M2) Capstone Defense — Graph Mining and Models for Big Data",
            "title": "Scalable Heterogeneous Graph Mining & Temporal Fraud Analytics on the Elliptic++ Bitcoin Network",
            "subtitle": "End-to-End Distributed Apache Spark GraphFrames, Multi-Resolution Community Ring Discovery & Inductive Directional GraphSAGE",
            "kpis": [
                ("1,026,711", "Unified Vertices (Tx + Wallets)"),
                ("4,332,940", "Directed Weighted Flows"),
                ("49 Windows", "~2-Year Blockchain Horizon"),
                ("0.6678 PR-AUC", "11.7x Lift Over Random Prior"),
            ],
            "notes": (
                "Welcome to our M2 capstone presentation on Scalable Heterogeneous Graph Mining and Temporal Fraud Analytics "
                "on the Elliptic++ Bitcoin Network. We architected an end-to-end distributed pipeline processing over 1.02 million "
                "vertices and 4.33 million directed edges across 49 blockchain time steps using Apache Spark 3.5 GraphFrames and PyTorch."
            ),
        },
        {
            "id": 2,
            "layout": "two_col",
            "kicker": "1. Motivation & Research Problem",
            "title": "Cryptocurrency Anti-Money Laundering (AML) in UTXO Blockchains",
            "left_title": "Topological Obfuscation in Bitcoin UTXO Flows",
            "left_bullets": [
                ("Peeling Chains (Layering)", "High-value illicit funds traverse hundreds of sequential 1-input, 2-output hops (d⁻=1, d⁺=2), peeling micro-payments while cycling change."),
                ("Smurfing Fan-In Hubs", "Fragmented darknet/ransomware proceeds converge onto consolidation bottlenecks (d⁻≥10, d⁺≤2) prior to fiat off-ramping."),
                ("Change-Address Recycling", "UTXO protocols return unspent balances to sender-controlled change wallets, generating 8,707 self-loops in actor space."),
                ("Adversarial Concept Drift", "Law-enforcement takedowns (e.g., AlphaBay shutdown at t=43) abruptly shift illicit prevalence and graph topologies."),
            ],
            "right_title": "Core M2 Research Questions (RQ1–RQ4)",
            "right_bullets": [
                ("RQ1 — Graph Representation", "How does coupling Transactions and Wallets into a Heterogeneous Multigraph alter connectivity vs. homogeneous projections?"),
                ("RQ2 — Big Data Scalability", "How does Apache Spark GraphFrames scale across data volume (25%–100%) and worker cores (1–8) vs. NetworkX and igraph?"),
                ("RQ3 — Structural & Ring Mining", "Can centrality hierarchies (PageRank, k-Core, Betweenness) and Leiden/Louvain clustering isolate persistent laundering syndicates?"),
                ("RQ4 — Temporal Graph ML", "Do Spark cross-layer wallet features + DirectionalGraphSAGE improve chronological illicit detection under t=43 concept drift?"),
            ],
            "notes": (
                "Unlike account-based banking, Bitcoin uses Unspent Transaction Outputs (UTXOs). Money launderers exploit this via "
                "peeling chains and smurfing hubs. Homogeneous transaction graphs lose actor continuity across time windows, motivating "
                "our four research questions spanning graph modeling, Spark scalability, community ring detection, and temporal Graph ML."
            ),
        },
        {
            "id": 3,
            "layout": "table_and_cards",
            "kicker": "2. Data Engineering & Hygiene",
            "title": "Elliptic++ Dataset (1.50 GB) & Leakage-Free Preprocessing Pipeline",
            "table_headers": ["Parquet Asset", "Raw Records", "Validated Unique", "Features / Weights", "Illicit / Licit / Unknown"],
            "table_rows": [
                ["tx_nodes.parquet", "203,769", "203,769 V", "182 float32 feats", "4,545 / 42,019 / 157,205"],
                ["wallet_nodes.parquet", "1,268,260", "822,942 V", "55 actor feats", "14,266 / 251,088 / 557,588"],
                ["tx_edges.parquet", "234,355", "234,355 E", "BTC flow + Δt", "0 dangling | 0 self-loops"],
                ["addr_edges.parquet", "2,868,964", "2,784,344 E", "Multiplicity (≤1,453)", "8,707 UTXO change loops"],
                ["bipartite_addr_tx / tx_addr", "1,314,241", "1,314,241 E", "Input / Output UTXO", "Bridges Wallets <-> Txs"],
                ["Unified Hetero Graph", "4,417,560", "1,026,711 V / 4.33M E", "4 typed relations", "18,811 / 293,107 / 714,793"],
            ],
            "bottom_bullets": [
                ("Actor Snapshot Consolidation", "Deduplicated 1,268,260 (address, time_step) rows into 822,942 canonical wallets; 273,268 actors span multiple 2-week windows."),
                ("Strict Leakage-Free Imputation", "Flagged 965 transactions with missing upstream BTC/fee cells via has_missing_feat and imputed medians fit ONLY on t ≤ 34."),
                ("Columnar Parquet Lake", "Float32 downcasting + Snappy Parquet compression cuts storage by >70% and enables zero-copy Spark predicate pushdown."),
            ],
            "notes": (
                "Our ingestion pipeline downloads and audits 7 raw CSV tables totaling 1.50 GB. Crucially, 1.27 million temporal wallet rows "
                "consolidate into 822,942 unique cryptographic addresses. Rather than dropping the 965 transactions with missing upstream inputs—"
                "which would break UTXO chains—we add missingness flags and fit median imputation strictly on training timesteps t <= 34."
            ),
        },
        {
            "id": 4,
            "layout": "two_col",
            "kicker": "3. Graph Model Design & Justification",
            "title": "Heterogeneous Attributed Temporal Directed Multigraph Schema",
            "left_title": "Formal Graph Definition: G = (V_tx ∪ V_addr, E, X, W, τ)",
            "left_bullets": [
                ("Vertex Domain 1 — Transaction (203,769)", "UTXO settlement events indexed by τ ∈ {1..49} with 93 local, 72 1-hop aggregate, and 17 explicit BTC/fee/fan-IO attributes."),
                ("Vertex Domain 2 — Wallet (822,942)", "Persistent Bitcoin actors carrying 55 longitudinal features (btc_transacted_total, lifetime_in_blocks, fees_as_share_mean)."),
                ("4 Directed Edge Relations (4,332,940)", "TX_FLOW (Tx→Tx, 234K), FUNDS_INPUT (Wallet→Tx, 477K), FUNDS_OUTPUT (Tx→Wallet, 837K), ACTOR_TRANSFER (Wallet→Wallet, 2.78M)."),
            ],
            "right_title": "Architectural Justification for AML Forensics",
            "right_bullets": [
                ("Solves Snapshot Discontinuity", "Homogeneous Tx graphs lose actor identity when criminals hold UTXOs across >2-week window boundaries."),
                ("Preserves Mixing & Peeling Structure", "Pure wallet projections collapse multi-party CoinJoin transactions into cliques; bipartite bridges preserve exact UTXO fan-in/out."),
                ("Retains Unlabeled Topological Bridges", "714,793 'Unknown' vertices remain in the graph so message passing and community clustering traverse Illicit → Unknown → Illicit paths."),
                ("Domain-Meaningful Self-Loops", "Retaining 8,707 wallet self-loops captures UTXO change-address reuse—a primary forensic signature in peeling chains."),
            ],
            "notes": (
                "Why model Elliptic++ as a heterogeneous directed multigraph? Because pure transaction graphs sever actor identity across "
                "2-week windows, while pure wallet graphs erase multi-input/multi-output transaction mixing structure. Keeping both vertex layers "
                "connected by bipartite funding and settlement edges—and retaining unlabeled Unknown nodes in the topology—preserves complete UTXO lineage."
            ),
        },
        {
            "id": 5,
            "layout": "image_and_table",
            "kicker": "3.2 Structural Topology Discovery (RQ1)",
            "title": "Phase Transition: From 49 Isolated Snapshots to 1 Unified Giant Component",
            "image": VIS_DIR / "01_degree_distributions_powerlaw.png",
            "table_headers": ["Topology Metric", "Tx Graph (G_tx)", "Wallet Graph (G_addr)", "Unified Hetero (G_het)"],
            "table_rows": [
                ["Vertices |V| / Edges |E|", "203,769 / 234,355", "822,942 / 2,784,344", "1,026,711 / 4,332,940"],
                ["Weakly Connected Comp.", "49 (isolated windows)", "2", "1 (fully unified)"],
                ["Giant WCC Coverage", "3.87% (7,880 V)", "100.00% (822,935 V)", "100.00% (1,026,711 V)"],
                ["Giant Strongly Conn. (SCC)", "1 (strictly DAG)", "17,773 V", "44,842 V"],
                ["Exact Closed Triangles", "8,623", "525,626", "3,639,181"],
                ["Power-Law MLE α_in / k_max", "2.303 / 473", "1.840 / 22,996", "2.386 / 23,008"],
                ["Labeled Edge Homophily", f"{tx_t['label_homophily']['edge_homophily']*100:.2f}%", f"{wa_t['label_homophily']['edge_homophily']*100:.2f}%", f"{he_t['label_homophily']['edge_homophily']*100:.2f}%"],
            ],
            "notes": (
                "This table proves our central modeling hypothesis. The homogeneous transaction graph splits into exactly 49 disconnected "
                "components—one per 2-week crawl window—with Giant WCC covering just 3.87% of nodes and zero cycles (Giant SCC = 1). "
                "Introducing Wallet actors fuses all 49 snapshots into ONE single Giant Component (100.00% reachability) with 3.64 million "
                "triangles and 99.02% edge homophily."
            ),
        },
        {
            "id": 6,
            "layout": "two_col",
            "kicker": "4. Distributed Big Data Engineering",
            "title": "Apache Spark 3.5 + GraphFrames Distributed Analytics Architecture",
            "left_title": "Distributed Engineering & Systems Optimizations",
            "left_bullets": [
                ("Hash-Partitioned GraphFrame", "16 vertex partitions & 32 src-keyed edge partitions over 1.03M vertices and 4.33M edges on OpenJDK 21."),
                ("62-Bit Integral ID Indexing", "Pre-hashing string IDs via non-negative xxhash64 bypasses GraphX string-to-long shuffle joins, cutting 10-iter PageRank from 60.5s to 35.1s."),
                ("Lineage Checkpointing for WCC", "Large-Star/Small-Star pointer jumping (checkpointInterval=1) truncates O(4^k) Catalyst self-join plans, verifying 49 WCCs vs. linear Pregel stall."),
                ("Native Spark Parquet Materialization", "Bypasses Java 21 Arrow DirectByteBuffer limits via zero-copy distributed Parquet writes."),
            ],
            "right_title": "Distributed AML Workloads & Cross-Layer Fusion",
            "right_bullets": [
                ("Pregel Distributed PageRank", "10 supersteps (α=0.15) over all 4.33M edges in 35.05s, ranking global exchange hubs & illicit consolidators."),
                ("Declarative Cypher Motif DSL", "g.find('(a)-[e1]->(b); (b)-[e2]->(c)') with (b.inDegree=1, b.outDegree=2) uncovers 42,034 peeling-chain steps (366 confirmed illicit) in 5.9s."),
                ("Distributed Triangle & LPA", "GraphFrames TriangleCount (3.0s) and 5-step Synchronous LPA (51,115 communities in 8.7s)."),
                ("20 Leakage-Free Bipartite Features", "Aggregates sender/recipient Wallet PageRank, degrees, block lifetime & fee-share onto all 203,769 transactions without using wallet labels."),
            ],
            "notes": (
                "On the systems engineering side, we encountered and solved three real distributed graph challenges in Spark 3.5 + GraphFrames: "
                "first, pre-hashing IDs to positive 62-bit Longs cut PageRank runtime nearly in half; second, Bitcoin peeling chains exceed 1,000 hops, "
                "causing linear Pregel WCC to flood the scheduler whereas GraphFrames' logarithmic Large-Star/Small-Star with checkpointInterval=1 "
                "converges cleanly; third, Spark SQL fuses 20 leakage-free wallet features onto every transaction."
            ),
        },
        {
            "id": 7,
            "layout": "image_top_kpis",
            "kicker": "5.1 Computational Scalability Analysis (RQ2)",
            "title": "Spark GraphFrames Volume Scaling, Strong Speedup & Engine Crossover",
            "image": VIS_DIR / "03_spark_scalability_benchmarks.png",
            "kpis": [
                ("280.1K E/s", "Peak Spark PageRank Throughput (100% / 4.33M E)"),
                ("2.53x Speedup", "Strong Scaling local[1] (39.6s) → local[4] (15.6s)"),
                ("24.60s vs 16.05s", "Pure-Python NetworkX vs Distributed Spark (8c)"),
                ("8.72s (igraph)", "Fastest Single-Host C CSR (RAM-Bounded)"),
            ],
            "notes": (
                "Our three-axis scalability benchmark reveals clear systems trade-offs. Across 25% to 100% data subsets, Spark's edge throughput "
                "more than doubles from 114K to 280K edges/sec as fixed Catalyst scheduling overhead amortizes. Across 1 to 8 threads on our 8-thread host, "
                "strong scaling reaches 2.53x at 4 physical cores before SMT memory-bandwidth saturation. Spark beats single-threaded NetworkX (24.6s) "
                "and scales horizontally beyond single-host RAM where C-based igraph (8.7s) eventually hits memory walls."
            ),
        },
        {
            "id": 8,
            "layout": "image_and_bullets",
            "kicker": "5.2 Structural & Centrality Analysis (RQ3a)",
            "title": "Core-Periphery Hierarchy & Mann–Whitney U Asymmetry",
            "image": VIS_DIR / "04_centrality_and_kcore_structure.png",
            "side_title": "Key Statistical Findings (203.8K Txs & 822.9K Wallets)",
            "side_bullets": [
                ("Peripheral Chain Evasion", "Illicit transactions occupy significantly shallower k-core shells (mean 1.19 vs 1.41, p = 1.34e-119) and lower out-degree (0.74 vs 1.19, p = 1.44e-118)."),
                ("Near-Zero Illicit Clustering", "Illicit local clustering (0.00036) is 23x lower than licit commerce (0.00832, p = 1.10e-31), confirming tree/peeling avoidance of dense hubs."),
                ("4-Hop Betweenness Chokepoints", "Top-percentile illicit bridge nodes exhibit high 4-hop directed betweenness, pinpointing cash-out aggregation bottlenecks."),
                ("Deep Wallet Degeneracy", "The 822.9K-node Wallet Actor Graph reaches a maximum k-core shell of k = 101 inside ultra-dense exchange/mixing cores."),
            ],
            "notes": (
                "Evaluating 10 centrality and coreness metrics in 13.2 seconds across both layers uncovers highly significant Mann-Whitney U "
                "asymmetry. Legitimate exchanges and merchant processors form dense high-degree cores (up to k=101 in the wallet graph), whereas "
                "illicit actors deliberately route funds through k=1 and k=2 peripheral chains with 23x lower local clustering—except at high-betweenness "
                "consolidation chokepoints."
            ),
        },
        {
            "id": 9,
            "layout": "image_and_table",
            "kicker": "5.3 Community Detection & Ring Discovery (RQ3b)",
            "title": "Overcoming Modularity Resolution Limits to Isolate Laundering Rings",
            "image": VIS_DIR / "05_community_detection_and_rings.png",
            "table_headers": ["Algorithm (Tx Graph)", "Clusters", "Modularity Q", "Conductance ↓", "Class Purity ↑", "Illicit Ring Recall"],
            "table_rows": [
                ["WCC Baseline", "49", "0.9758", "0.0000", "90.24%", "0 rings (0.0%)"],
                ["Louvain Modularity", "314", "0.9795", "0.0034", "90.86%", "4 rings (4.8%)"],
                ["Leiden (Modularity)", "398", "0.9802", "0.0036", "91.09%", "7 rings (4.5%)"],
                ["Leiden (CPM γ=0.005)", "11,155", "0.8691", "0.1305", "96.20%", "83 rings (30.7%)"],
                ["Asynchronous LPA", "14,195", "0.8581", "0.1412", "96.59%", "62 rings (28.4%)"],
            ],
            "notes": (
                "Comparing five community detection algorithms illustrates a crucial graph mining lesson: Louvain and Leiden Modularity achieve "
                "near-perfect modularity Q = 0.9802, yet Modularity's resolution limit merges micro-laundering chains into coarse temporal clusters "
                "(capturing <5% of illicit nodes in high-purity rings). Switching to Leiden Constant Potts Model (CPM) elevates class purity to 96.2% "
                "and captures 30.7% of all illicit transactions inside 83 high-concentration laundering rings!"
            ),
        },
        {
            "id": 10,
            "layout": "image_and_bullets",
            "kicker": "5.3b Forensic Subgraph Case Study",
            "title": "Anatomy of a Heterogeneous Illicit Money-Laundering Subgraph",
            "image": VIS_DIR / "07_illicit_peeling_chain_subgraph.png",
            "side_title": "Multi-Layer Forensic Interpretation",
            "side_bullets": [
                ("2-Hop Ego Expansion", "Extracted around top 4-hop betweenness illicit bridge transactions across TX_FLOW, FUNDS_INPUT, and FUNDS_OUTPUT relations."),
                ("Diamonds vs. Circles", "Red diamonds (Illicit UTXO Transactions) alternate with red/gray circles (Persistent Wallet Actors), exposing cross-transaction actor reuse."),
                ("Unlabeled Conduit Discovery", "Gray 'Unknown' wallet circles sit directly between confirmed red illicit settlements—demonstrating why pruning unlabeled nodes breaks forensic paths."),
                ("Interactive HTML Explorer", "Investigators can inspect individual BTC volumes, timestamps, and degrees in visualizations/07_interactive_illicit_network.html."),
            ],
            "notes": (
                "Here we visualize an actual heterogeneous ego-network around our highest-betweenness illicit bridge transactions. Notice how "
                "red transaction diamonds link through wallet circles—including currently unlabeled gray 'Unknown' wallets that act as direct "
                "conduits between confirmed illicit settlements. We also provide an interactive Plotly HTML explorer for forensic drill-down."
            ),
        },
        {
            "id": 11,
            "layout": "two_col",
            "kicker": "5.4 Predictive Graph Machine Learning Methodology",
            "title": "Chronological Split, Spectral Diffusion & Inductive DirectionalGraphSAGE",
            "left_title": "Strict Chronological & Leakage-Free Protocol",
            "left_bullets": [
                ("Temporal Train Split (t = 1..34)", "29,894 labeled txs (11.58% illicit); all StandardScaler, median imputer & TruncatedSVD parameters fit EXCLUSIVELY here."),
                ("Temporal Validation Split (t = 35..39)", "5,486 labeled txs (8.15% illicit); used for GraphSAGE early stopping, F1 threshold calibration & ensemble blending."),
                ("Held-Out Future Test Split (t = 40..49)", "11,184 labeled txs (5.69% illicit base rate) + 35,463 unlabeled Unknown txs across the t=43 AlphaBay shutdown shock."),
                ("Evaluation Rigor", "PR-AUC & ROC-AUC with 500-sample 95% Bootstrap CIs, Illicit F1, Precision@100/500, and Pre/Post-t=43 drift slices."),
            ],
            "right_title": "Progressive 7-Model Ablation & GNN Design",
            "right_bullets": [
                ("Baselines (Models 0–3)", "Naive Prior, Cost-Sensitive L2 Logistic Regression, Local Tabular GBDT, and Random Forest (Local + 1-Hop Features)."),
                ("Multi-Hop Spectral Diffusion (Model 4)", "32-D TruncatedSVD over 1-hop & 2-hop random-walk diffused features [P·X || P²·X] fused with regularized GBDT."),
                ("DirectionalGraphSAGE (Model 5, PyTorch)", "2-layer inductive GNN aggregating incoming funders (A_in) and outgoing recipients (A_out) separately with residual GELU/BN skips."),
                ("Spark-Hetero + GraphSAGE Hybrid (Model 6)", "Integrates Tx features + Centralities + Leiden community sizes + 20 Spark cross-layer Wallet features + 64-D GraphSAGE embeddings."),
            ],
            "notes": (
                "For supervised illicit detection, random splits severely overestimate performance via temporal leakage. We enforce the strict "
                "chronological split: training on t=1..34, validating on t=35..39, and testing on future windows t=40..49 where illicit rate drops "
                "from 11.58% down to 5.69%. Our PyTorch DirectionalGraphSAGE preserves directed capital flow by learning separate incoming and outgoing aggregators."
            ),
        },
        {
            "id": 12,
            "layout": "image_and_table",
            "kicker": "5.4b Quantitative Fraud Detection Results (RQ4a)",
            "title": "Model Ablation & Spark Cross-Layer Wallet Feature Attribution",
            "image": VIS_DIR / "06_fraud_ml_evaluation_and_graphsage.png",
            "table_headers": ["Model (Test t=40..49)", "PR-AUC [95% CI]", "ROC-AUC", "Illicit F1", "Precision", "P@100 / P@500"],
            "table_rows": [
                ["0. Naive Prior Baseline", "0.0595 [0.053, 0.068]", "0.5010", "0.1073", "0.0569", "0.110 / 0.074"],
                ["1. Logistic Regression (Local)", "0.2161 [0.195, 0.238]", "0.8285", "0.4237", "0.3321", "0.060 / 0.266"],
                ["2. GBDT (Local Tabular Only)", "0.6518 [0.618, 0.683]", "0.8684", "0.6747", "0.8284", "1.000 / 0.736"],
                ["3. Random Forest (Tx + 1-Hop)", f"{rf_ml['test_pr_auc']:.4f} [{rf_ml['test_pr_auc_95ci'][0]:.3f}, {rf_ml['test_pr_auc_95ci'][1]:.3f}]", f"{rf_ml['test_roc_auc']:.4f}", f"{rf_ml['test_illicit_f1']:.4f}", f"{rf_ml['test_illicit_precision']:.4f}", f"{rf_ml['precision_at_100']:.3f} / {rf_ml['precision_at_500']:.3f}"],
                ["4. Spectral Diffusion + GBDT", f"{best_ml['test_pr_auc']:.4f} [{best_ml['test_pr_auc_95ci'][0]:.3f}, {best_ml['test_pr_auc_95ci'][1]:.3f}]", f"{best_ml['test_roc_auc']:.4f}", f"{best_ml['test_illicit_f1']:.4f}", f"{best_ml['test_illicit_precision']:.4f}", f"{best_ml['precision_at_100']:.3f} / {best_ml['precision_at_500']:.3f}"],
                ["5. DirectionalGraphSAGE (GNN)", "0.5676 [0.533, 0.601]", "0.8793", "0.5120", "0.8333", "0.980 / 0.618"],
                ["6. Spark-Hetero + GNN Hybrid", f"{hyb_ml['test_pr_auc']:.4f} [{hyb_ml['test_pr_auc_95ci'][0]:.3f}, {hyb_ml['test_pr_auc_95ci'][1]:.3f}]", f"{hyb_ml['test_roc_auc']:.4f}", f"{hyb_ml['test_illicit_f1']:.4f}", f"{hyb_ml['test_illicit_precision']:.4f}", f"{hyb_ml['precision_at_100']:.3f} / {hyb_ml['precision_at_500']:.3f}"],
            ],
            "notes": (
                "Across held-out future windows t=40..49, Multi-Hop Spectral Diffusion + GBDT achieves our top global PR-AUC of 0.6678 "
                "(an 11.7x lift over the 5.7% base rate) and ROC-AUC of 0.8875, with 100% precision on the top 100 alerts! Random Forest achieves "
                "peak thresholded F1 (0.7224), while our Spark-Heterogeneous + GraphSAGE Hybrid attains 96.60% overall alert precision. Notice Panel C: "
                "all top 12 engineered graph predictors come from our distributed Spark cross-layer wallet feature fusion!"
            ),
        },
        {
            "id": 13,
            "layout": "image_top_kpis",
            "kicker": "5.4c Temporal Concept Drift & Forensic Triage (RQ4b)",
            "title": "Impact of the t = 43 AlphaBay Darknet Shutdown & Unlabeled Lead Discovery",
            "image": VIS_DIR / "02_temporal_aml_dynamics_and_drift.png",
            "kpis": [
                ("0.875 → 0.034", "Pre-Shutdown (t=40..42) vs Post-AlphaBay (t≥43) F1"),
                ("< 2.0% Illicit", "Post-Shutdown Labeled Illicit Base Rate Collapse"),
                (f"{unk['high_confidence_illicit_candidates_flagged']:,} Leads", f"High-Confidence Suspicious Txs Flagged ({unk['flagged_fraction']*100:.2f}% of Unknown)"),
                ("100% P@100", "Zero False Positives in Top-100 Priority Investigator Queue"),
            ],
            "notes": (
                "Why shouldn't AML models rely on a single static test score? Slice-based temporal analysis exposes a dramatic regime shift at "
                "time step 43, when law enforcement seized the AlphaBay darknet marketplace. Prior to t=43 (t=40..42), our graph-enhanced models "
                "achieve 0.85 to 0.875 F1. After t=43, illicit share plunges below 2% and migrating actors alter mixing topologies, proving the need "
                "for rolling online recalibration. Scoring 35,463 unlabeled test transactions surfaces 1,441 high-confidence investigative leads."
            ),
        },
        {
            "id": 14,
            "layout": "two_col",
            "kicker": "6. Conclusions, Limitations & Future Work",
            "title": "Synthesis of Contributions & Production Roadmap",
            "left_title": "Summary of M2 Scientific & Engineering Contributions",
            "left_bullets": [
                ("Heterogeneous Unification", "Proved empirically that bridging 203.8K Txs with 822.9K Wallets collapses 49 isolated islands into 1 Giant WCC (100%) with 3.64M triangles & 99.02% homophily."),
                ("Scalable Spark GraphFrames ETL", "Engineered 62-bit ID indexing, logarithmic Star-WCC checkpointing, 42,034 peeling-chain motif queries & 20 cross-layer features (280K edges/s, 2.53x speedup)."),
                ("Multi-Method AML Synergy", "Combined Mann–Whitney core-periphery asymmetry, Leiden-CPM micro-ring clustering (96.2% purity), Spectral Diffusion (0.668 PR-AUC) & DirectionalGraphSAGE."),
                ("100% Reproducible Deliverable", "Modular type-hinted Python codebase, executed narrative Jupyter notebook, interactive HTML dashboards & single-command CLI (python run_pipeline.py)."),
            ],
            "right_title": "Methodological Limitations & Next Frontiers",
            "right_bullets": [
                ("Positive-Unlabeled (PU) Learning", "Unlabeled 'Unknown' nodes contain unannotated illicit traffic; PU risk estimators & Graph Contrastive Pretraining (GraphCL) can unlock all 1.03M nodes."),
                ("Continuous-Time Dynamic GNNs", "Discretized 2-week windows mask intra-block flash laundering; Temporal Graph Networks (TGN / TGAT) on exact block timestamps can capture sub-hour velocity."),
                ("End-to-End Heterogeneous GNNs", "Extending Spark bipartite fusion to mini-batch Heterogeneous Graph Transformers (HGT) across all 4.33M edges on multi-GPU clusters."),
                ("Adaptive Drift Recalibration", "Active-learning human-in-the-loop feedback on top-K alerts to track post-takedown darknet migration in real time."),
            ],
            "notes": (
                "In conclusion, unifying persistent wallet actors with UTXO transaction flows transforms Bitcoin from 49 disconnected snapshots "
                "into a single rich heterogeneous multigraph. Coupled with distributed Spark GraphFrames feature engineering, Leiden-CPM ring discovery, "
                "and multi-hop diffusion / DirectionalGraphSAGE models, our system delivers an end-to-end blueprint for scalable financial forensics. "
                "Thank you—we welcome your questions!"
            ),
        },
    ]
    return slides


def generate_pptx(slides_spec: List[Dict[str, Any]], out_path: Path) -> Path:
    """Render 16:9 PowerPoint (.pptx) presentation with custom executive styling and speaker notes."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    total = len(slides_spec)

    for spec in slides_spec:
        slide = prs.slides.add_slide(blank_layout)
        layout = spec["layout"]

        if layout == "title":
            _set_slide_bg(slide, C_NAVY)
            accent_bar = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(1.15), Inches(1.6), Inches(0.08)
            )
            accent_bar.fill.solid()
            accent_bar.fill.fore_color.rgb = C_CYAN
            accent_bar.line.fill.background()

            tb = slide.shapes.add_textbox(Inches(0.75), Inches(1.38), Inches(11.8), Inches(3.2))
            tf = tb.text_frame
            tf.word_wrap = True

            p0 = tf.paragraphs[0]
            p0.text = spec["kicker"].upper()
            p0.font.size = Pt(12)
            p0.font.bold = True
            p0.font.color.rgb = C_CYAN
            p0.font.name = "Calibri"
            p0.space_after = Pt(12)

            p1 = tf.add_paragraph()
            p1.text = spec["title"]
            p1.font.size = Pt(31)
            p1.font.bold = True
            p1.font.color.rgb = C_WHITE
            p1.font.name = "Calibri"
            p1.space_after = Pt(14)

            p2 = tf.add_paragraph()
            p2.text = spec["subtitle"]
            p2.font.size = Pt(16)
            p2.font.color.rgb = RGBColor(203, 213, 225)
            p2.font.name = "Calibri"

            for idx, (val, lbl) in enumerate(spec["kpis"]):
                _add_kpi_badge(
                    slide,
                    left=0.75 + idx * 3.02,
                    top=5.05,
                    width=2.82,
                    height=1.22,
                    value=val,
                    label=lbl,
                    accent_color=C_CYAN if idx % 2 == 0 else C_ORANGE,
                )

            ft = slide.shapes.add_textbox(Inches(0.75), Inches(6.75), Inches(11.8), Inches(0.4))
            fp = ft.text_frame.paragraphs[0]
            fp.text = "Apache Spark 3.5 (GraphFrames)  •  PyTorch (DirectionalGraphSAGE)  •  igraph & Leiden  •  Reproducible End-to-End Pipeline"
            fp.font.size = Pt(11)
            fp.font.color.rgb = RGBColor(148, 163, 184)
            fp.font.name = "Calibri"

        else:
            _set_slide_bg(slide, C_BG)
            _add_header_footer(slide, spec["kicker"], spec["title"], spec["id"], total)

            if layout == "two_col":
                _add_card(
                    slide,
                    left=0.5,
                    top=1.32,
                    width=6.05,
                    height=5.65,
                    title=spec["left_title"],
                    bullets=spec["left_bullets"],
                    font_pt=12.5,
                )
                _add_card(
                    slide,
                    left=6.78,
                    top=1.32,
                    width=6.05,
                    height=5.65,
                    title=spec["right_title"],
                    bullets=spec["right_bullets"],
                    font_pt=12.5,
                )

            elif layout == "table_and_cards":
                _add_styled_table(
                    slide,
                    left=0.5,
                    top=1.28,
                    width=12.33,
                    height=3.35,
                    headers=spec["table_headers"],
                    rows=spec["table_rows"],
                    font_pt=10.5,
                )
                _add_card(
                    slide,
                    left=0.5,
                    top=4.78,
                    width=12.33,
                    height=2.20,
                    title="Engineering & Statistical Hygiene Guarantees",
                    bullets=spec["bottom_bullets"],
                    font_pt=12.0,
                )

            elif layout == "image_and_table":
                _add_card(slide, left=0.5, top=1.25, width=12.33, height=3.12)
                _add_fitted_image(
                    slide,
                    spec["image"],
                    box_left=0.62,
                    box_top=1.32,
                    box_width=12.08,
                    box_height=2.98,
                )
                _add_styled_table(
                    slide,
                    left=0.5,
                    top=4.48,
                    width=12.33,
                    height=2.55,
                    headers=spec["table_headers"],
                    rows=spec["table_rows"],
                    font_pt=10.0,
                )

            elif layout == "image_top_kpis":
                _add_card(slide, left=0.5, top=1.26, width=12.33, height=4.35)
                _add_fitted_image(
                    slide,
                    spec["image"],
                    box_left=0.65,
                    box_top=1.35,
                    box_width=12.03,
                    box_height=4.17,
                )
                cols_accent = [C_ROYAL, C_ORANGE, C_RED, C_GREEN]
                for idx, (val, lbl) in enumerate(spec["kpis"]):
                    _add_kpi_badge(
                        slide,
                        left=0.5 + idx * 3.12,
                        top=5.76,
                        width=2.96,
                        height=1.22,
                        value=val,
                        label=lbl,
                        accent_color=cols_accent[idx % len(cols_accent)],
                    )

            elif layout == "image_and_bullets":
                _add_card(slide, left=0.5, top=1.28, width=7.55, height=5.68)
                _add_fitted_image(
                    slide,
                    spec["image"],
                    box_left=0.62,
                    box_top=1.38,
                    box_width=7.31,
                    box_height=5.48,
                )
                _add_card(
                    slide,
                    left=8.22,
                    top=1.28,
                    width=4.61,
                    height=5.68,
                    title=spec["side_title"],
                    bullets=spec["side_bullets"],
                    font_pt=11.5,
                )

        _set_notes(slide, spec["notes"])

    prs.save(str(out_path))
    logger.info("Saved 16:9 PowerPoint presentation (%d slides) to %s", total, out_path)
    return out_path


def _img_to_b64_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_html_deck(slides_spec: List[Dict[str, Any]], out_path: Path) -> Path:
    """Render standalone offline-capable interactive HTML5 Widescreen Slide Deck with keyboard nav & speaker notes."""
    total = len(slides_spec)
    slide_sections: List[str] = []

    def _render_bullets(items: Sequence[Tuple[str, str]]) -> str:
        lis = "".join(
            f"<li><strong>{html.escape(lead)}:</strong> {html.escape(body)}</li>"
            for lead, body in items
        )
        return f"<ul class='deck-list'>{lis}</ul>"

    def _render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
        ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        trs = []
        for r in rows:
            tds = "".join(f"<td>{html.escape(str(c))}</td>" for c in r)
            trs.append(f"<tr>{tds}</tr>")
        return f"<table class='deck-table'><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"

    for idx, spec in enumerate(slides_spec):
        active_cls = " active" if idx == 0 else ""
        layout = spec["layout"]

        if layout == "title":
            kpis_html = "".join(
                f"<div class='kpi-card dark-kpi'><div class='kpi-val'>{html.escape(v)}</div><div class='kpi-lbl'>{html.escape(l)}</div></div>"
                for v, l in spec["kpis"]
            )
            inner = f"""
            <div class="title-slide-wrap">
              <div class="title-kicker">{html.escape(spec['kicker'])}</div>
              <h1>{html.escape(spec['title'])}</h1>
              <p class="title-sub">{html.escape(spec['subtitle'])}</p>
              <div class="kpi-grid">{kpis_html}</div>
              <div class="title-tech">Apache Spark 3.5 (GraphFrames) &bull; PyTorch (DirectionalGraphSAGE) &bull; igraph &amp; Leiden &bull; Reproducible End-to-End Pipeline</div>
            </div>
            """
            sec_cls = f"slide title-bg{active_cls}"
        else:
            sec_cls = f"slide{active_cls}"
            header = f"""
            <header class="slide-hdr">
              <div class="hdr-kicker">{html.escape(spec['kicker'])}</div>
              <h2>{html.escape(spec['title'])}</h2>
            </header>
            """
            if layout == "two_col":
                body = f"""
                <div class="two-col">
                  <div class="card"><h3>{html.escape(spec['left_title'])}</h3>{_render_bullets(spec['left_bullets'])}</div>
                  <div class="card"><h3>{html.escape(spec['right_title'])}</h3>{_render_bullets(spec['right_bullets'])}</div>
                </div>
                """
            elif layout == "table_and_cards":
                body = f"""
                <div class="stack-col">
                  <div class="card compact">{_render_table(spec['table_headers'], spec['table_rows'])}</div>
                  <div class="card compact"><h3>Engineering &amp; Statistical Hygiene Guarantees</h3>{_render_bullets(spec['bottom_bullets'])}</div>
                </div>
                """
            elif layout == "image_and_table":
                uri = _img_to_b64_uri(spec["image"])
                body = f"""
                <div class="stack-col">
                  <div class="card img-card"><img src="{uri}" alt="{html.escape(spec['title'])}"/></div>
                  <div class="card compact">{_render_table(spec['table_headers'], spec['table_rows'])}</div>
                </div>
                """
            elif layout == "image_top_kpis":
                uri = _img_to_b64_uri(spec["image"])
                kpis_html = "".join(
                    f"<div class='kpi-card'><div class='kpi-val'>{html.escape(v)}</div><div class='kpi-lbl'>{html.escape(l)}</div></div>"
                    for v, l in spec["kpis"]
                )
                body = f"""
                <div class="stack-col">
                  <div class="card img-card-tall"><img src="{uri}" alt="{html.escape(spec['title'])}"/></div>
                  <div class="kpi-grid">{kpis_html}</div>
                </div>
                """
            elif layout == "image_and_bullets":
                uri = _img_to_b64_uri(spec["image"])
                body = f"""
                <div class="split-img-col">
                  <div class="card img-side"><img src="{uri}" alt="{html.escape(spec['title'])}"/></div>
                  <div class="card"><h3>{html.escape(spec['side_title'])}</h3>{_render_bullets(spec['side_bullets'])}</div>
                </div>
                """
            else:
                body = ""

            footer = f"""
            <footer class="slide-ftr">
              <span>M2 Graph Mining &amp; Models for Big Data &nbsp;|&nbsp; Elliptic++ Heterogeneous Bitcoin AML Analytics</span>
              <span>Slide {spec['id']} / {total}</span>
            </footer>
            """
            inner = header + f"<main class='slide-body'>{body}</main>" + footer

        notes_attr = html.escape(spec["notes"])
        slide_sections.append(
            f"<section class='{sec_cls}' data-index='{idx}' data-notes=\"{notes_attr}\">{inner}</section>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Elliptic++ M2 Graph Mining &amp; Big Data Defense Presentation</title>
<style>
  :root {{
    --navy: #0f172a; --royal: #1e3a8a; --cyan: #38bdf8; --bg: #f8fafc;
    --card: #ffffff; --border: #cbd5e1; --text: #1e293b; --muted: #64748b;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: #020617; color: var(--text); overflow: hidden; height: 100vh;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
  }}
  #deck-viewport {{
    width: min(96vw, calc(92vh * 16 / 9));
    height: min(92vh, calc(96vw * 9 / 16));
    position: relative; background: var(--bg); border-radius: 10px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.65); overflow: hidden;
  }}
  .slide {{
    display: none; width: 100%; height: 100%; flex-direction: column; justify-content: space-between;
    background: var(--bg);
  }}
  .slide.active {{ display: flex; }}
  .slide.title-bg {{
    background: radial-gradient(circle at 85% 15%, #1e3a8a 0%, #0f172a 62%, #020617 100%);
    color: #ffffff; padding: 5.5% 6%;
  }}
  .title-slide-wrap {{ display: flex; flex-direction: column; justify-content: center; height: 100%; gap: 1.4rem; }}
  .title-kicker {{ color: var(--cyan); font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.95rem; }}
  .title-slide-wrap h1 {{ font-size: clamp(1.8rem, 2.9vw, 2.85rem); line-height: 1.18; font-weight: 800; max-width: 94%; }}
  .title-sub {{ font-size: clamp(1.0rem, 1.4vw, 1.32rem); color: #cbd5e1; max-width: 88%; line-height: 1.45; }}
  .title-tech {{ margin-top: 0.8rem; font-size: 0.88rem; color: #94a3b8; }}
  .slide-hdr {{
    background: var(--navy); color: #ffffff; padding: 1.05rem 2.2rem;
    border-bottom: 4px solid var(--cyan); flex-shrink: 0;
  }}
  .hdr-kicker {{ color: var(--cyan); font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; }}
  .slide-hdr h2 {{ font-size: clamp(1.15rem, 1.75vw, 1.68rem); margin-top: 0.18rem; font-weight: 700; }}
  .slide-body {{ flex: 1; padding: 1.1rem 2.0rem; overflow: hidden; display: flex; flex-direction: column; justify-content: center; }}
  .slide-ftr {{
    padding: 0.45rem 2.2rem; font-size: 0.76rem; color: var(--muted); border-top: 1px solid #e2e8f0;
    display: flex; justify-content: space-between; background: #ffffff; flex-shrink: 0;
  }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.2rem; height: 100%; }}
  .split-img-col {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 1.15rem; height: 100%; }}
  .stack-col {{ display: flex; flex-direction: column; gap: 0.85rem; height: 100%; justify-content: space-between; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 8px;
    padding: 1.05rem 1.25rem; box-shadow: 0 2px 6px rgba(15,23,42,0.04); overflow: auto;
  }}
  .card.compact {{ padding: 0.7rem 1.0rem; }}
  .card h3 {{ color: var(--royal); font-size: 1.04rem; margin-bottom: 0.65rem; border-bottom: 1px solid #e2e8f0; padding-bottom: 0.35rem; }}
  .deck-list {{ list-style: none; display: flex; flex-direction: column; gap: 0.58rem; font-size: clamp(0.8rem, 1.04vw, 0.98rem); line-height: 1.42; }}
  .deck-list li {{ position: relative; padding-left: 1.05rem; }}
  .deck-list li::before {{ content: "▸"; position: absolute; left: 0; color: var(--royal); font-weight: bold; }}
  .img-card {{ flex: 1.15; display: flex; align-items: center; justify-content: center; padding: 0.45rem; overflow: hidden; }}
  .img-card-tall {{ flex: 1.6; display: flex; align-items: center; justify-content: center; padding: 0.5rem; overflow: hidden; }}
  .img-side {{ display: flex; align-items: center; justify-content: center; padding: 0.5rem; overflow: hidden; }}
  .card img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .deck-table {{ width: 100%; border-collapse: collapse; font-size: clamp(0.73rem, 0.92vw, 0.88rem); }}
  .deck-table th {{ background: var(--navy); color: #ffffff; padding: 0.44rem 0.65rem; text-align: right; font-weight: 600; }}
  .deck-table th:first-child, .deck-table td:first-child {{ text-align: left; font-weight: 600; }}
  .deck-table td {{ padding: 0.38rem 0.65rem; border-bottom: 1px solid #e2e8f0; text-align: right; }}
  .deck-table tbody tr:nth-child(even) {{ background: #f1f5f9; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.9rem; flex-shrink: 0; }}
  .kpi-card {{
    background: #ffffff; border: 2px solid var(--royal); border-radius: 8px;
    padding: 0.65rem 0.75rem; text-align: center;
  }}
  .kpi-card.dark-kpi {{ background: rgba(255,255,255,0.07); border-color: var(--cyan); backdrop-filter: blur(6px); }}
  .kpi-val {{ font-size: clamp(1.05rem, 1.55vw, 1.5rem); font-weight: 800; color: var(--royal); }}
  .dark-kpi .kpi-val {{ color: var(--cyan); }}
  .kpi-lbl {{ font-size: 0.76rem; color: var(--text); margin-top: 0.2rem; }}
  .dark-kpi .kpi-lbl {{ color: #e2e8f0; }}
  #controls {{
    margin-top: 0.55rem; display: flex; gap: 0.8rem; align-items: center; color: #cbd5e1; font-size: 0.82rem;
  }}
  #controls button {{
    background: #1e293b; color: #f8fafc; border: 1px solid #475569; border-radius: 5px;
    padding: 0.3rem 0.75rem; cursor: pointer; font-size: 0.8rem;
  }}
  #controls button:hover {{ background: #334155; }}
  #progress-bar {{ position: absolute; bottom: 0; left: 0; height: 4px; background: var(--cyan); transition: width 0.2s ease; }}
  #notes-drawer {{
    display: none; position: fixed; bottom: 3.1rem; width: min(92vw, 980px);
    background: rgba(15,23,42,0.96); color: #f8fafc; border: 1px solid var(--cyan);
    border-radius: 8px; padding: 0.9rem 1.2rem; font-size: 0.9rem; line-height: 1.5; z-index: 50;
  }}
  #notes-drawer.open {{ display: block; }}
  @media print {{
    body {{ background: #ffffff; overflow: visible; height: auto; display: block; }}
    #deck-viewport {{ width: 100%; height: auto; box-shadow: none; }}
    .slide {{ display: flex !important; page-break-after: always; height: 100vh; width: 100vw; }}
    #controls, #notes-drawer, #progress-bar {{ display: none !important; }}
  }}
</style>
</head>
<body>
  <div id="deck-viewport">
    {''.join(slide_sections)}
    <div id="progress-bar"></div>
  </div>
  <div id="notes-drawer"></div>
  <div id="controls">
    <button onclick="move(-1)">&#9664; Prev</button>
    <span id="slide-indicator">1 / {total}</span>
    <button onclick="move(1)">Next &#9654;</button>
    <button onclick="toggleNotes()">Speaker Notes (N)</button>
    <button onclick="toggleFS()">Fullscreen (F)</button>
    <button onclick="window.print()">Print / PDF</button>
  </div>
<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  const indicator = document.getElementById('slide-indicator');
  const pbar = document.getElementById('progress-bar');
  const notesDrawer = document.getElementById('notes-drawer');
  let cur = 0;

  function render() {{
    slides.forEach((s, i) => s.classList.toggle('active', i === cur));
    indicator.textContent = (cur + 1) + ' / ' + slides.length;
    pbar.style.width = (((cur + 1) / slides.length) * 100) + '%';
    notesDrawer.innerHTML = '<strong>Speaker Notes:</strong> ' + (slides[cur].dataset.notes || '');
  }}
  function move(delta) {{
    cur = Math.max(0, Math.min(slides.length - 1, cur + delta));
    render();
  }}
  function toggleNotes() {{ notesDrawer.classList.toggle('open'); }}
  function toggleFS() {{
    if (!document.fullscreenElement) document.getElementById('deck-viewport').requestFullscreen();
    else document.exitFullscreen();
  }}
  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); move(1); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); move(-1); }}
    else if (e.key === 'n' || e.key === 'N') toggleNotes();
    else if (e.key === 'f' || e.key === 'F') toggleFS();
  }});
  render();
</script>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    logger.info("Saved interactive HTML5 presentation (%d slides) to %s", total, out_path)
    return out_path


def generate_markdown_deck(slides_spec: List[Dict[str, Any]], out_path: Path) -> Path:
    """Render Marp-compatible Markdown presentation with embedded figure links and oral defense script."""
    blocks: List[str] = [
        "---\nmarp: true\ntheme: default\npaginate: true\nsize: 16:9\n---\n"
    ]

    for spec in slides_spec:
        lines: List[str] = []
        lines.append(f"<!-- Slide {spec['id']} -->")
        lines.append(f"###### {spec['kicker']}")
        lines.append(f"# {spec['title']}\n")

        layout = spec["layout"]
        if layout == "title":
            lines.append(f"**{spec['subtitle']}**\n")
            for val, lbl in spec["kpis"]:
                lines.append(f"- **{val}** — {lbl}")
        elif layout == "two_col":
            lines.append(f"### {spec['left_title']}")
            for lead, body in spec["left_bullets"]:
                lines.append(f"- **{lead}:** {body}")
            lines.append(f"\n### {spec['right_title']}")
            for lead, body in spec["right_bullets"]:
                lines.append(f"- **{lead}:** {body}")
        elif layout in ("table_and_cards", "image_and_table"):
            if "image" in spec:
                lines.append(f"![bg right:48% fit](../visualizations/{spec['image'].name})\n")
            hdr = "| " + " | ".join(spec["table_headers"]) + " |"
            sep = "| " + " | ".join(["---"] * len(spec["table_headers"])) + " |"
            lines.append(hdr)
            lines.append(sep)
            for row in spec["table_rows"]:
                lines.append("| " + " | ".join(str(x) for x in row) + " |")
            if "bottom_bullets" in spec:
                lines.append("")
                for lead, body in spec["bottom_bullets"]:
                    lines.append(f"- **{lead}:** {body}")
        elif layout == "image_top_kpis":
            lines.append(f"![w:880](../visualizations/{spec['image'].name})\n")
            lines.append("| " + " | ".join(v for v, _ in spec["kpis"]) + " |")
            lines.append("| " + " | ".join(["---"] * len(spec["kpis"])) + " |")
            lines.append("| " + " | ".join(l for _, l in spec["kpis"]) + " |")
        elif layout == "image_and_bullets":
            lines.append(f"![bg left:52% fit](../visualizations/{spec['image'].name})\n")
            lines.append(f"### {spec['side_title']}")
            for lead, body in spec["side_bullets"]:
                lines.append(f"- **{lead}:** {body}")

        lines.append(f"\n<!--\nSpeaker Notes:\n{spec['notes']}\n-->")
        blocks.append("\n".join(lines))

    out_path.write_text("\n\n---\n\n".join(blocks) + "\n", encoding="utf-8")
    logger.info("Saved Marp Markdown slide deck to %s", out_path)
    return out_path


def generate_all_presentations() -> Dict[str, str]:
    """Generate PowerPoint (.pptx), PDF (.pdf), Interactive HTML5 (.html), and Marp Markdown (.md) slide decks."""
    import shutil
    import subprocess

    ensure_directories()
    spec = build_slide_specifications()
    pptx_out = generate_pptx(spec, DOCS_DIR / "EllipticPP_M2_Presentation.pptx")
    html_out = generate_html_deck(spec, DOCS_DIR / "EllipticPP_M2_Presentation.html")
    md_out = generate_markdown_deck(spec, DOCS_DIR / "PRESENTATION_SLIDES.md")
    pdf_out = DOCS_DIR / "EllipticPP_M2_Presentation.pdf"
    if shutil.which("libreoffice"):
        subprocess.run(
            ["libreoffice", "--headless", "--convert-to", "pdf", str(pptx_out), "--outdir", str(DOCS_DIR)],
            check=False,
        )
    return {
        "pptx": str(pptx_out),
        "pdf": str(pdf_out) if pdf_out.exists() else "",
        "html": str(html_out),
        "markdown": str(md_out),
        "num_slides": str(len(spec)),
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    generate_all_presentations()
