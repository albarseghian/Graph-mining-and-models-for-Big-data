"""Compile publication-grade academic PDF report M2_GM_MBD_AleksandrBarseghyan.pdf via WeasyPrint."""

from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path
import shutil
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import weasyprint

from src.config import DOCS_DIR, METRICS_DIR, PROJECT_ROOT, VIS_DIR, ensure_directories

logger = logging.getLogger(__name__)

REPORT_FILENAME = "M2_GM_MBD_AleksandrBarseghyan.pdf"


def _load(name: str) -> Dict[str, Any]:
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def _img_b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _tex_eq_b64(latex_expr: str, fontsize: float = 12.5, fig_h: float = 0.52) -> str:
    """Render a display mathematical equation via Matplotlib mathtext to a crisp 300-DPI transparent PNG URI."""
    fig = plt.figure(figsize=(7.6, fig_h), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        f"${latex_expr}$",
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#0f172a",
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _schema_svg() -> str:
    """Vector SVG diagram of the Elliptic++ Heterogeneous Attributed Temporal Multigraph Schema."""
    return """
    <svg viewBox="0 0 860 220" xmlns="http://www.w3.org/2000/svg" style="width:100%; height:auto; display:block; margin:6px auto;">
      <defs>
        <marker id="arrBlue" markerWidth="9" markerHeight="7" refX="8" refY="3.5" orient="auto">
          <polygon points="0 0, 9 3.5, 0 7" fill="#1e3a8a"/>
        </marker>
        <marker id="arrRed" markerWidth="9" markerHeight="7" refX="8" refY="3.5" orient="auto">
          <polygon points="0 0, 9 3.5, 0 7" fill="#d62728"/>
        </marker>
        <marker id="arrOrange" markerWidth="9" markerHeight="7" refX="8" refY="3.5" orient="auto">
          <polygon points="0 0, 9 3.5, 0 7" fill="#e6550d"/>
        </marker>
      </defs>
      <rect x="8" y="8" width="844" height="204" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>

      <!-- Wallet Sender -->
      <rect x="24" y="42" width="182" height="92" rx="8" fill="#eff6ff" stroke="#1e3a8a" stroke-width="1.8"/>
      <text x="115" y="64" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="#0f172a">Sender Wallet Node</text>
      <text x="115" y="82" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="#1e3a8a">|V_addr| = 822,942 Actors</text>
      <text x="115" y="99" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">55 Behavioral Attributes</text>
      <text x="115" y="115" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">first_step..last_step, label</text>

      <!-- Tx u -->
      <rect x="284" y="42" width="178" height="92" rx="8" fill="#fef2f2" stroke="#d62728" stroke-width="1.8"/>
      <text x="373" y="64" text-anchor="middle" font-family="sans-serif" font-size="12" font-weight="bold" fill="#0f172a">Transaction Node u</text>
      <text x="373" y="82" text-anchor="middle" font-family="sans-serif" font-size="10.5" fill="#d62728">|V_tx| = 203,769 Txs</text>
      <text x="373" y="99" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">182 Local/Agg/BTC Feats</text>
      <text x="373" y="115" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">time_step τ ∈ {1..49}</text>

      <!-- Tx v -->
      <rect x="536" y="42" width="120" height="92" rx="8" fill="#fef2f2" stroke="#d62728" stroke-width="1.6"/>
      <text x="596" y="70" text-anchor="middle" font-family="sans-serif" font-size="11.5" font-weight="bold" fill="#0f172a">Tx Node v</text>
      <text x="596" y="89" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Downstream</text>
      <text x="596" y="105" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">UTXO Spend</text>

      <!-- Wallet Recipient -->
      <rect x="720" y="42" width="118" height="92" rx="8" fill="#eff6ff" stroke="#1e3a8a" stroke-width="1.8"/>
      <text x="779" y="67" text-anchor="middle" font-family="sans-serif" font-size="11.5" font-weight="bold" fill="#0f172a">Output Wallet</text>
      <text x="779" y="86" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Recipient or</text>
      <text x="779" y="102" text-anchor="middle" font-family="sans-serif" font-size="9.5" fill="#475569">Change Actor</text>

      <!-- Edges -->
      <line x1="206" y1="88" x2="279" y2="88" stroke="#1e3a8a" stroke-width="2" marker-end="url(#arrBlue)"/>
      <text x="243" y="79" text-anchor="middle" font-family="sans-serif" font-size="8.8" font-weight="bold" fill="#1e3a8a">FUNDS_INPUT</text>
      <text x="243" y="103" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#475569">(477,117 E)</text>

      <line x1="462" y1="88" x2="531" y2="88" stroke="#d62728" stroke-width="2" marker-end="url(#arrRed)"/>
      <text x="497" y="79" text-anchor="middle" font-family="sans-serif" font-size="8.8" font-weight="bold" fill="#d62728">TX_FLOW</text>
      <text x="497" y="103" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#475569">(234,355 E)</text>

      <line x1="656" y1="88" x2="715" y2="88" stroke="#1e3a8a" stroke-width="2" marker-end="url(#arrBlue)"/>
      <text x="686" y="79" text-anchor="middle" font-family="sans-serif" font-size="8.5" font-weight="bold" fill="#1e3a8a">FUNDS_OUT</text>
      <text x="686" y="103" text-anchor="middle" font-family="sans-serif" font-size="8.5" fill="#475569">(837,124 E)</text>

      <!-- Curved Projected Actor Transfer -->
      <path d="M 115 135 Q 445 205 775 136" fill="none" stroke="#e6550d" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#arrOrange)"/>
      <text x="445" y="186" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="bold" fill="#e6550d">
        ACTOR_TRANSFER (2,784,344 Projected Weighted Edges + 8,707 UTXO Change Self-Loops)
      </text>
    </svg>
    """


def _spark_svg() -> str:
    """Vector SVG diagram of the Distributed Apache Spark 3.5 + GraphFrames Architecture."""
    return """
    <svg viewBox="0 0 860 175" xmlns="http://www.w3.org/2000/svg" style="width:100%; height:auto; display:block; margin:6px auto;">
      <defs>
        <marker id="arrDark" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
          <polygon points="0 0, 8 3, 0 6" fill="#334155"/>
        </marker>
      </defs>
      <rect x="8" y="8" width="844" height="159" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>

      <rect x="20" y="45" width="150" height="84" rx="7" fill="#ffffff" stroke="#1e3a8a" stroke-width="1.6"/>
      <text x="95" y="70" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#0f172a">1. Parquet Data Lake</text>
      <text x="95" y="87" text-anchor="middle" font-family="sans-serif" font-size="9.2" fill="#475569">1.03M Vertices (float32)</text>
      <text x="95" y="102" text-anchor="middle" font-family="sans-serif" font-size="9.2" fill="#475569">4.33M Directed Edges</text>
      <text x="95" y="117" text-anchor="middle" font-family="sans-serif" font-size="8.8" fill="#1e3a8a">Snappy Columnar I/O</text>

      <rect x="198" y="45" width="156" height="84" rx="7" fill="#ffffff" stroke="#e6550d" stroke-width="1.6"/>
      <text x="276" y="70" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#0f172a">2. Catalyst Partitioning</text>
      <text x="276" y="87" text-anchor="middle" font-family="sans-serif" font-size="9.2" fill="#475569">62-bit Positive xxhash64</text>
      <text x="276" y="102" text-anchor="middle" font-family="sans-serif" font-size="9.2" fill="#475569">16 V / 32 src-E Partitions</text>
      <text x="276" y="117" text-anchor="middle" font-family="sans-serif" font-size="8.8" fill="#e6550d">Zero String-Index Shuffle</text>

      <rect x="382" y="22" width="235" height="130" rx="7" fill="#fff7ed" stroke="#e6550d" stroke-width="1.8"/>
      <text x="500" y="43" text-anchor="middle" font-family="sans-serif" font-size="11" font-weight="bold" fill="#9a3412">3. Spark 3.5 GraphFrames Engine</text>
      <text x="500" y="63" text-anchor="middle" font-family="sans-serif" font-size="9.3" fill="#1e293b">• Pregel PageRank (10 iter, 35.1s, 280K E/s)</text>
      <text x="500" y="81" text-anchor="middle" font-family="sans-serif" font-size="9.3" fill="#1e293b">• Cypher Motif DSL: 42,034 Peeling Chains</text>
      <text x="500" y="99" text-anchor="middle" font-family="sans-serif" font-size="9.3" fill="#1e293b">• TriangleCount (3.0s) &amp; Sync LPA (8.7s)</text>
      <text x="500" y="117" text-anchor="middle" font-family="sans-serif" font-size="9.3" fill="#1e293b">• Star Pointer-Jumping WCC (49 WCCs)</text>
      <text x="500" y="136" text-anchor="middle" font-family="sans-serif" font-size="8.8" font-weight="bold" fill="#e6550d">checkpointInterval=1 Lineage Truncation</text>

      <rect x="645" y="45" width="192" height="84" rx="7" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.6"/>
      <text x="741" y="69" text-anchor="middle" font-family="sans-serif" font-size="10.5" font-weight="bold" fill="#0f172a">4. Cross-Layer SQL Fusion</text>
      <text x="741" y="86" text-anchor="middle" font-family="sans-serif" font-size="9.2" fill="#475569">20 Leakage-Free Wallet→Tx</text>
      <text x="741" y="101" text-anchor="middle" font-family="sans-serif" font-size="9.2" fill="#475569">Structural Features Exported</text>
      <text x="741" y="117" text-anchor="middle" font-family="sans-serif" font-size="8.8" font-weight="bold" fill="#16a34a">→ DirectionalGraphSAGE &amp; GBDT</text>

      <line x1="170" y1="87" x2="193" y2="87" stroke="#334155" stroke-width="1.8" marker-end="url(#arrDark)"/>
      <line x1="354" y1="87" x2="377" y2="87" stroke="#334155" stroke-width="1.8" marker-end="url(#arrDark)"/>
      <line x1="617" y1="87" x2="640" y2="87" stroke="#334155" stroke-width="1.8" marker-end="url(#arrDark)"/>
    </svg>
    """


def compile_academic_pdf_report() -> Dict[str, str]:
    """Compile M2_GM_MBD_AleksandrBarseghyan.pdf in project root and docs/."""
    ensure_directories()

    ing = _load("ingestion_stats.json")
    topo = _load("topology_metrics.json")["layers"]
    spark_res = _load("spark_graphframes_results.json")
    spark_bench = _load("spark_scalability_benchmark.json")
    cent = _load("centrality_metrics.json")
    comm = _load("community_metrics.json")
    ml = _load("fraud_ml_metrics.json")

    tx_t = topo["transaction_graph"]
    wa_t = topo["wallet_graph"]
    he_t = topo["heterogeneous_graph"]

    tx_ing = ing["tables"]["tx_nodes"]
    wa_ing = ing["tables"]["wallet_nodes"]
    e_tx_ing = ing["tables"]["tx_edges"]
    e_aa_ing = ing["tables"]["addr_edges"]
    e_at_ing = ing["tables"]["bipartite_addr_tx"]
    e_ta_ing = ing["tables"]["bipartite_tx_addr"]

    peeling = spark_res["tx_graphframes_analytics"]["peeling_chain_2hop_motifs"]
    w_rings = comm["wallet_laundering_rings"]
    best_ml = max(ml["models"], key=lambda x: x["test_pr_auc"])
    rf_ml = next(m for m in ml["models"] if m["model"].startswith("3."))
    hybrid_ml = ml["models"][-1]
    unk_disc = ml["unlabeled_unknown_forensic_discovery"]

    # Render genuine TeX equations via Matplotlib mathtext
    eq1 = _tex_eq_b64(
        r"\mathcal{G} = (\mathcal{V}_{\mathrm{tx}} \cup \mathcal{V}_{\mathrm{addr}},\; "
        r"\mathcal{E}_{\mathrm{tx}} \cup \mathcal{E}_{\mathrm{in}} \cup \mathcal{E}_{\mathrm{out}} \cup \mathcal{E}_{\mathrm{addr}},\; "
        r"\mathbf{X}_{\mathrm{tx}},\; \mathbf{X}_{\mathrm{addr}},\; \mathbf{W},\; \tau)",
        fontsize=11.8,
        fig_h=0.45,
    )
    eq2 = _tex_eq_b64(
        r"\hat{\alpha} = 1 + n \left[ \sum_{i=1}^{n} \ln\!\left(\frac{k_i}{k_{\min} - 0.5}\right) \right]^{-1}, "
        r"\qquad \sigma_{\hat{\alpha}} = \frac{\hat{\alpha} - 1}{\sqrt{n}}",
        fontsize=11.8,
        fig_h=0.58,
    )
    eq3 = _tex_eq_b64(
        r"\pi(v) = \frac{1 - d}{|\mathcal{V}|} + d \sum_{u \in \mathcal{N}^{-}(v)} \frac{w_{uv}}{\sum_{z \in \mathcal{N}^{+}(u)} w_{uz}}\, \pi(u), "
        r"\qquad \phi(S) = \frac{\mathrm{cut}(S, \bar{S})}{\min(\mathrm{vol}(S),\, \mathrm{vol}(\bar{S}))}",
        fontsize=11.5,
        fig_h=0.62,
    )
    eq4 = _tex_eq_b64(
        r"\mathbf{h}_v^{(l)} = \mathrm{GELU}\!\left(\mathrm{BN}\!\left(\mathbf{W}_l \left[\mathbf{h}_v^{(l-1)} \,\|\, "
        r"\mathbf{D}_{\mathrm{in}}^{-1}\mathbf{A}^{\top}\mathbf{H}_v^{(l-1)} \,\|\, "
        r"\mathbf{D}_{\mathrm{out}}^{-1}\mathbf{A}\mathbf{H}_v^{(l-1)}\right]\right) + \mathbf{W}_{\mathrm{skip}}\mathbf{h}_v^{(l-1)}\right)",
        fontsize=10.8,
        fig_h=0.55,
    )

    # Dynamic HTML Table Rows
    vol_rows_html = "".join(
        f"<tr><td>{int(r['dataset_fraction']*100)}% (<i>t</i> &le; {r['max_time_step']})</td>"
        f"<td class='num'>{r['num_vertices']:,}</td><td class='num'>{r['num_edges']:,}</td>"
        f"<td class='num'>{r['build_sec']:.2f}s</td><td class='num'>{r['degree_agg_sec']:.2f}s</td>"
        f"<td class='num'>{r['pagerank_6iter_sec']:.2f}s</td><td class='num'>{r['motif_2hop_sec']:.2f}s</td>"
        f"<td class='num'><b>{r['total_workload_sec']:.2f}s</b></td>"
        f"<td class='num'>{r['throughput_edges_per_sec']:,.0f}</td>"
        f"<td class='num'>{r['memory_rss_mb']:,.0f} MB</td></tr>"
        for r in spark_bench["data_volume_scaling"]
    )

    core_rows_html = "".join(
        f"<tr><td><code>local[{r['worker_cores']}]</code></td>"
        f"<td class='num'>{r['shuffle_partitions']}</td>"
        f"<td class='num'>{r['degree_plus_pagerank_sec']:.2f}s</td>"
        f"<td class='num'><b>{r['speedup']:.2f}&times;</b></td>"
        f"<td class='num'>{r['parallel_efficiency']*100:.1f}%</td>"
        f"<td class='num'>{r['memory_rss_mb']:,.0f} MB</td></tr>"
        for r in spark_bench["strong_core_scaling"]
    )

    eng_rows_html = "".join(
        f"<tr><td><b>{r['engine']}</b></td><td>{r['graph_scope']}</td>"
        f"<td class='num'><b>{r['pagerank_workload_sec']:.2f}s</b></td>"
        f"<td class='num'>{r.get('peak_rss_mb', 'N/A')}</td>"
        f"<td>{r['scalability_notes']}</td></tr>"
        for r in spark_bench["single_node_vs_distributed"]
    )

    cent_rows_html = ""
    for m_key in [
        "in_degree",
        "out_degree",
        "pagerank_btc_weighted",
        "hits_hub",
        "hits_authority",
        "k_core",
        "local_clustering",
        "betweenness_cutoff4",
        "harmonic_closeness_cutoff4",
    ]:
        ci = cent["transaction_graph"]["metric_comparisons"][m_key]
        mw = ci["mann_whitney_illicit_vs_licit"]
        cent_rows_html += (
            f"<tr><td><code>{m_key}</code></td>"
            f"<td class='num'>{ci['by_class']['Illicit']['mean']:.6f}</td>"
            f"<td class='num'>{ci['by_class']['Licit']['mean']:.6f}</td>"
            f"<td class='num'>{ci['by_class']['Illicit']['p99']:.5f}</td>"
            f"<td class='num'>{ci['by_class']['Licit']['p99']:.5f}</td>"
            f"<td class='num'><code>{mw['p_value']}</code></td>"
            f"<td class='num'>{mw['rank_biserial_effect']:+.4f}</td></tr>"
        )

    comm_rows_html = "".join(
        f"<tr><td><b>{r['algorithm']}</b></td>"
        f"<td class='num'>{r['num_communities']:,}</td>"
        f"<td class='num'>{r['largest_community_size']:,} ({r['largest_community_fraction']*100:.2f}%)</td>"
        f"<td class='num'><b>{r['modularity_Q']:.4f}</b></td>"
        f"<td class='num'>{r['volume_weighted_conductance']:.4f}</td>"
        f"<td class='num'><b>{r['labeled_class_purity']*100:.2f}%</b></td>"
        f"<td class='num'>{r['nmi_with_aml_labels']:.4f}</td>"
        f"<td class='num'>{r['high_purity_illicit_rings_detected']} ({r['illicit_ring_capture_rate']*100:.1f}%)</td>"
        f"<td class='num'>{r['runtime_sec']:.2f}s</td></tr>"
        for r in comm["transaction_graph_comparison"]
    )

    ml_rows_html = "".join(
        f"<tr><td><b>{m['model']}</b></td>"
        f"<td class='num'><b>{m['test_pr_auc']:.4f}</b> <span class='ci'>[{m['test_pr_auc_95ci'][0]:.3f}, {m['test_pr_auc_95ci'][1]:.3f}]</span></td>"
        f"<td class='num'>{m['test_roc_auc']:.4f}</td>"
        f"<td class='num'><b>{m['test_illicit_f1']:.4f}</b></td>"
        f"<td class='num'>{m['test_illicit_precision']:.4f}</td>"
        f"<td class='num'>{m['test_illicit_recall']:.4f}</td>"
        f"<td class='num'>{m['precision_at_100']:.3f}</td>"
        f"<td class='num'>{m['precision_at_500']:.3f}</td>"
        f"<td class='num'>{m['concept_drift_slices']['pre_shutdown_t40_42_f1']:.3f} / {m['concept_drift_slices']['post_shutdown_t43_49_f1']:.3f}</td>"
        f"<td class='num'>{m['train_time_sec']:.2f}s</td></tr>"
        for m in ml["models"]
    )

    feat_rows_html = "".join(
        f"<tr><td class='num'>{i+1}</td><td><code>{f['feature']}</code></td>"
        f"<td>{f['category']}</td><td class='num'><b>{f['importance']:.5f}</b></td></tr>"
        for i, f in enumerate(ml["top_15_graph_hetero_features"][:10])
    )

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>M2 Graph Mining &amp; Models for Big Data — Aleksandr Barseghyan</title>
<style>
  @page {{
    size: A4;
    margin: 19mm 15mm 20mm 15mm;
    @top-left {{
      content: "M2 Graph Mining & Models for Big Data — Elliptic++ Bitcoin AML Analytics";
      font-family: 'Liberation Sans', 'Helvetica Neue', Arial, sans-serif;
      font-size: 7.8pt;
      color: #64748b;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 3pt;
    }}
    @top-right {{
      content: "Aleksandr Barseghyan";
      font-family: 'Liberation Sans', 'Helvetica Neue', Arial, sans-serif;
      font-size: 7.8pt;
      font-weight: bold;
      color: #334155;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 3pt;
    }}
    @bottom-left {{
      content: "Master 2 (M2) Capstone Technical Report • December 2026";
      font-family: 'Liberation Sans', 'Helvetica Neue', Arial, sans-serif;
      font-size: 7.8pt;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Liberation Sans', 'Helvetica Neue', Arial, sans-serif;
      font-size: 7.8pt;
      font-weight: bold;
      color: #334155;
    }}
  }}
  @page :first {{
    margin-top: 15mm;
    @top-left {{ content: none; border: none; }}
    @top-right {{ content: none; border: none; }}
  }}
  body {{
    font-family: 'Liberation Serif', 'Georgia', 'Times New Roman', serif;
    font-size: 9.8pt;
    line-height: 1.48;
    color: #1e293b;
    text-align: justify;
    hyphens: auto;
  }}
  .title-banner {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
    color: #ffffff;
    padding: 18pt 20pt;
    border-radius: 6pt;
    border-bottom: 3.5pt solid #38bdf8;
    margin-bottom: 12pt;
    text-align: left;
  }}
  .course-tag {{
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 8.5pt;
    font-weight: bold;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 5pt;
  }}
  .report-title {{
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 17.5pt;
    font-weight: 800;
    line-height: 1.2;
    margin: 0 0 6pt 0;
    color: #ffffff;
  }}
  .report-subtitle {{
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 9.8pt;
    color: #e2e8f0;
    line-height: 1.35;
    margin: 0 0 11pt 0;
  }}
  .meta-grid {{
    display: table;
    width: 100%;
    border-top: 0.8pt solid rgba(255,255,255,0.22);
    padding-top: 8pt;
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 8.6pt;
    color: #f8fafc;
  }}
  .meta-cell {{ display: table-cell; width: 33.3%; }}
  .abstract-box {{
    background: #f8fafc;
    border: 0.8pt solid #cbd5e1;
    border-left: 3.5pt solid #1e3a8a;
    border-radius: 4pt;
    padding: 10pt 13pt;
    margin-bottom: 12pt;
    font-size: 9.2pt;
    line-height: 1.44;
  }}
  .abstract-title {{
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 9.5pt;
    font-weight: bold;
    text-transform: uppercase;
    color: #1e3a8a;
    margin-bottom: 4pt;
    letter-spacing: 0.04em;
  }}
  .keywords {{
    margin-top: 6pt;
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 8.4pt;
    color: #334155;
  }}
  h2 {{
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 12.8pt;
    font-weight: 700;
    color: #0f172a;
    border-bottom: 1.2pt solid #1e3a8a;
    padding-bottom: 3pt;
    margin-top: 15pt;
    margin-bottom: 7pt;
    break-after: avoid;
    page-break-after: avoid;
    text-align: left;
  }}
  h3 {{
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 10.6pt;
    font-weight: 700;
    color: #1e3a8a;
    margin-top: 10pt;
    margin-bottom: 4pt;
    break-after: avoid;
    page-break-after: avoid;
    text-align: left;
  }}
  p {{ margin: 0 0 6.5pt 0; }}
  ul, ol {{ margin: 3pt 0 8pt 16pt; padding: 0; }}
  li {{ margin-bottom: 3.5pt; }}
  code {{
    font-family: 'Liberation Mono', 'Courier New', monospace;
    font-size: 8.4pt;
    background: #f1f5f9;
    padding: 1pt 3pt;
    border-radius: 2.5pt;
    color: #0f172a;
  }}
  .eq-row {{
    display: table;
    width: 100%;
    margin: 6pt 0;
    background: #f8fafc;
    border: 0.6pt solid #e2e8f0;
    border-radius: 4pt;
    padding: 4pt 8pt;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .eq-img {{ display: table-cell; text-align: center; vertical-align: middle; width: 93%; }}
  .eq-img img {{ max-width: 98%; max-height: 36pt; height: auto; }}
  .eq-num {{
    display: table-cell; text-align: right; vertical-align: middle; width: 7%;
    font-family: 'Liberation Sans', Arial, sans-serif; font-size: 8.6pt; font-weight: bold; color: #475569;
  }}
  .fig-box {{
    margin: 9pt 0 11pt 0;
    padding: 6pt 8pt;
    background: #ffffff;
    border: 0.7pt solid #cbd5e1;
    border-radius: 4pt;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .fig-box img {{
    max-width: 100%;
    max-height: 225pt;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .fig-box.tall img {{ max-height: 290pt; }}
  .fig-caption {{
    margin-top: 5pt;
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 8.2pt;
    color: #334155;
    text-align: left;
    line-height: 1.35;
  }}
  .tbl-wrap {{
    margin: 8pt 0 10pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .tbl-caption {{
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 8.4pt;
    font-weight: bold;
    color: #0f172a;
    margin-bottom: 3.5pt;
    text-align: left;
  }}
  table.data-tbl {{
    width: 100%;
    border-collapse: collapse;
    font-family: 'Liberation Sans', Arial, sans-serif;
    font-size: 7.5pt;
    line-height: 1.28;
  }}
  table.data-tbl th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 700;
    padding: 4pt 4.5pt;
    border: 0.5pt solid #0f172a;
    text-align: left;
  }}
  table.data-tbl th.num, table.data-tbl td.num {{ text-align: right; }}
  table.data-tbl td {{
    padding: 3.4pt 4.5pt;
    border: 0.5pt solid #cbd5e1;
    vertical-align: middle;
    text-align: left;
  }}
  table.data-tbl tbody tr:nth-child(even) {{ background: #f8fafc; }}
  .ci {{ color: #64748b; font-size: 6.9pt; font-weight: normal; }}
  .callout {{
    background: #eff6ff;
    border-left: 3pt solid #1e3a8a;
    padding: 6.5pt 10pt;
    margin: 7pt 0;
    font-size: 9.0pt;
    border-radius: 0 3pt 3pt 0;
    break-inside: avoid;
  }}
  .refs ol {{ font-size: 8.6pt; line-height: 1.38; }}
</style>
</head>
<body>

  <div class="title-banner">
    <div class="course-tag">Master 2 (M2) Capstone Research Report &bull; Graph Mining and Models for Big Data</div>
    <h1 class="report-title">Scalable Heterogeneous Graph Mining and Temporal Fraud Analytics on the Elliptic++ Bitcoin Network</h1>
    <div class="report-subtitle">Distributed Apache Spark GraphFrames Processing, Multi-Resolution Laundering Ring Discovery, and Inductive Directional GraphSAGE Classification under Temporal Concept Drift</div>
    <div class="meta-grid">
      <div class="meta-cell"><strong>Author:</strong> Aleksandr Barseghyan</div>
      <div class="meta-cell"><strong>Scale:</strong> 1,026,711 Vertices &bull; 4,332,940 Edges</div>
      <div class="meta-cell"><strong>Stack:</strong> Spark 3.5 &bull; GraphFrames &bull; PyTorch &bull; Leiden</div>
    </div>
  </div>

  <div class="abstract-box">
    <div class="abstract-title">Executive Abstract</div>
    Illicit financial flows in decentralized Unspent Transaction Output (UTXO) blockchains—spanning ransomware settlements, darknet marketplaces, Ponzi syndicates, and automated mixers—exploit topological obfuscation strategies including <em>peeling chains</em>, <em>smurfing fan-in consolidators</em>, and <em>change-address self-loops</em>. Prior literature predominantly analyzes homogeneous transaction graphs, severing persistent actor identities across temporal windows. In this report, we architect, benchmark, and evaluate an end-to-end, reproducible <strong>Heterogeneous Distributed Graph Mining and Graph Machine Learning</strong> system over the complete <strong>Elliptic++</strong> dataset (<strong>1,026,711 unique vertices</strong> and <strong>4,332,940 unique directed edges</strong> ingested from <strong>1.50 GB</strong> of raw blockchain tables across 49 two-week windows). Empirically, we uncover a fundamental structural phase transition: whereas the homogeneous transaction network fragments into <strong>49 disconnected temporal islands</strong> (<code>Giant WCC = 3.87%</code>, <code>8,623</code> triangles), introducing persistent <code>Wallet</code> actor vertices (<code>822,942</code> unique addresses) and bipartite UTXO funding/settlement links unifies the entire ledger into <strong>a single Giant Weakly Connected Component (<code>WCC = 1</code>, <code>100.00%</code> reachability)</strong> containing <strong>3,639,181 closed triangles</strong> and <strong>99.02% edge label homophily</strong>. Using <strong>Apache Spark 3.5 + GraphFrames</strong>, we execute Pregel PageRank (<code>280.1K</code> edges/s peak throughput, <code>2.53&times;</code> multi-core speedup), declarative 2-hop peeling-chain motif discovery (<code>{peeling['total']:,}</code> chains), Large-Star/Small-Star Connected Components, and leakage-free cross-layer wallet-to-transaction feature fusion. Under a strict chronological split (<code>Train: t=1..34</code>, <code>Val: t=35..39</code>, <code>Test: t=40..49</code>) spanning the abrupt <strong>AlphaBay darknet shutdown at <i>t</i> = 43</strong>, <strong>Multi-Hop Spectral Diffusion + GBDT</strong> achieves a held-out <strong>Test PR-AUC of {best_ml['test_pr_auc']:.4f}</strong> (<code>11.7&times;</code> over the 5.69% illicit base rate; <code>ROC-AUC = {best_ml['test_roc_auc']:.4f}</code>, <code>Precision@100 = 1.000</code>), <strong>Random Forest</strong> achieves <strong>Illicit F1 = {rf_ml['test_illicit_f1']:.4f}</strong>, and our <strong>Spark-Heterogeneous Wallet-Fused GBDT + PyTorch DirectionalGraphSAGE Hybrid</strong> reaches <strong>{hybrid_ml['test_illicit_precision']*100:.2f}% alert precision</strong> while surfacing <strong>{unk_disc['high_confidence_illicit_candidates_flagged']:,}</strong> high-confidence suspicious leads among 35,463 unlabeled test transactions.
    <div class="keywords"><strong>Keywords:</strong> Heterogeneous Graph Mining &bull; Cryptocurrency Anti-Money Laundering (AML) &bull; Apache Spark GraphFrames &bull; Leiden CPM Clustering &bull; Directional GraphSAGE &bull; Temporal Concept Drift</div>
  </div>

  <h2>1. Introduction &amp; Research Problem</h2>
  <h3>1.1 Anti-Money Laundering (AML) in UTXO Blockchains</h3>
  <p>Unlike account-based financial ledgers (such as Ethereum or SWIFT wire networks), Bitcoin operates on an <strong>Unspent Transaction Output (UTXO)</strong> state transition model. Each transaction consumes one or more prior UTXOs controlled by sender wallet addresses and mints new UTXOs assigned to recipient and sender-controlled change addresses. Financial cybercriminals weaponize this multi-input, multi-output topology through three structural mechanisms:</p>
  <ol>
    <li><strong>Peeling Chains (Layering):</strong> Large illicit reserves traverse hundreds of sequential single-input, dual-output transactions (<i>d</i><sup>&minus;</sup>(<i>v</i>) = 1, <i>d</i><sup>+</sup>(<i>v</i>) = 2), where minor payments are "peeled" off to exchanges while the remaining balance rolls into freshly generated change wallets.</li>
    <li><strong>Smurfing &amp; Fan-In Consolidation (Integration):</strong> Dispersed darknet market revenues or ransomware extortions converge onto high-in-degree consolidation bottlenecks (<i>d</i><sup>&minus;</sup>(<i>v</i>) &ge; 10, <i>d</i><sup>+</sup>(<i>v</i>) &le; 2) prior to fiat conversion.</li>
    <li><strong>Change-Address Recycling vs. Ephemeral Cycling:</strong> Although launderers rotate addresses to evade static blacklists, operational reuse of UTXO change outputs creates persistent bipartite paths and self-loops in actor space.</li>
  </ol>

  <h3>1.2 Formal Research Questions</h3>
  <ul>
    <li><strong>RQ1 (Heterogeneous Representation &amp; Topology):</strong> How does coupling Bitcoin transactions and persistent wallets into a unified heterogeneous multigraph alter global connectivity, transitivity, scale-free power-law exponents, and label homophily compared against homogeneous projections?</li>
    <li><strong>RQ2 (Distributed Big Data Scalability):</strong> How does <strong>Apache Spark + GraphFrames</strong> scale across graph volume subsets (25%–100%, up to 4.33M edges) and multi-core parallelism (1–8 worker threads) relative to single-node pure-Python (<code>NetworkX</code>) and C-backed CSR (<code>igraph</code>) engines?</li>
    <li><strong>RQ3 (Centrality &amp; Laundering Ring Structure):</strong> Do structural centralities (BTC-weighted PageRank, HITS, <i>k</i>-core shells, 4-hop bounded Betweenness) and multi-resolution community algorithms (<code>Louvain</code>, <code>Leiden Modularity</code>, <code>Leiden CPM</code>, <code>LPA</code>) isolate high-purity, multi-window criminal syndicates?</li>
    <li><strong>RQ4 (Chronological Graph ML &amp; Concept Drift):</strong> Does fusing distributed Spark cross-layer wallet features with multi-hop diffusion and inductive <code>DirectionalGraphSAGE</code> improve held-out illicit transaction detection and quantify resilience to the <strong><i>t</i> = 43 AlphaBay darknet shutdown</strong>?</li>
  </ul>

  <h2>2. Dataset Description &amp; Leakage-Free Preprocessing Pipeline</h2>
  <p>We analyze the full <strong>Elliptic++</strong> dataset (Elmougy &amp; Liu, <em>ACM SIGKDD 2023</em>), which extends the Elliptic transaction benchmark (Weber et al., 2019) by linking <code>203,769</code> de-anonymized Bitcoin UTXO transactions to <code>822,942</code> cryptographic wallet actors across <code>49</code> discrete temporal windows (~2 weeks per window, spanning ~2 years of blockchain history). Our automated ingestion suite (<code>src/ingestion/download.py</code> and <code>src/ingestion/preprocess.py</code>) validates byte integrity across 1.50 GB of raw CSV tables and serializes clean Snappy-compressed Parquet assets.</p>

  <div class="tbl-wrap">
    <div class="tbl-caption">Table 1: Audited Elliptic++ Multi-Table Inventory, Feature Dimensionality, and Class Distribution</div>
    <table class="data-tbl">
      <thead>
        <tr>
          <th>Processed Parquet Table</th>
          <th class="num">Raw Rows</th>
          <th class="num">Unique Entities / Edges</th>
          <th>Attributes &amp; Edge Weights</th>
          <th class="num">Illicit / Licit / Unknown</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><code>tx_nodes.parquet</code></td><td class="num">{tx_ing['raw_rows']:,}</td><td class="num"><b>{tx_ing['unique_nodes']:,} V</b></td><td>182 float32 feats (93 local, 72 1-hop agg, 17 BTC/fee/IO)</td><td class="num">{tx_ing['class_distribution']['Illicit']:,} / {tx_ing['class_distribution']['Licit']:,} / {tx_ing['class_distribution']['Unknown']:,}</td></tr>
        <tr><td><code>wallet_nodes.parquet</code></td><td class="num">{wa_ing['raw_temporal_rows']:,}</td><td class="num"><b>{wa_ing['unique_nodes']:,} V</b></td><td>55 behavioral feats (BTC totals, block lifetime, fee share)</td><td class="num">{wa_ing['class_distribution']['Illicit']:,} / {wa_ing['class_distribution']['Licit']:,} / {wa_ing['class_distribution']['Unknown']:,}</td></tr>
        <tr><td><code>tx_edges.parquet</code></td><td class="num">{e_tx_ing['raw_edges']:,}</td><td class="num"><b>{e_tx_ing['unique_valid_edges']:,} E</b></td><td>Directed <code>TX_FLOW</code> (<i>tx<sub>u</sub> &rarr; tx<sub>v</sub></i>), BTC weight, &Delta;<i>t</i></td><td class="num">0 dangling | 0 self-loops</td></tr>
        <tr><td><code>addr_edges.parquet</code></td><td class="num">{e_aa_ing['raw_edges']:,}</td><td class="num"><b>{e_aa_ing['unique_weighted_edges']:,} E</b></td><td>Directed <code>ACTOR_TRANSFER</code>, multiplicity &le; {e_aa_ing['max_edge_multiplicity']:,}</td><td class="num">{e_aa_ing['utxo_change_self_loops']:,} UTXO change loops</td></tr>
        <tr><td><code>bipartite_addr_tx.parquet</code></td><td class="num">{e_at_ing['raw_edges']:,}</td><td class="num"><b>{e_at_ing['unique_valid_edges']:,} E</b></td><td>Directed <code>FUNDS_INPUT</code> (<i>addr &rarr; tx</i>), input UTXO count</td><td class="num">0 dangling filtered</td></tr>
        <tr><td><code>bipartite_tx_addr.parquet</code></td><td class="num">{e_ta_ing['raw_edges']:,}</td><td class="num"><b>{e_ta_ing['unique_valid_edges']:,} E</b></td><td>Directed <code>FUNDS_OUTPUT</code> (<i>tx &rarr; addr</i>), output UTXO count</td><td class="num">0 dangling filtered</td></tr>
        <tr><td><b>Unified Heterogeneous Graph</b></td><td class="num"><b>{ing['summary']['total_raw_edges_ingested']:,}</b></td><td class="num"><b>1,026,711 V / 4,332,940 E</b></td><td>2 vertex domains &amp; 4 weighted directed edge relations</td><td class="num"><b>18,811 / 293,107 / 714,793</b></td></tr>
      </tbody>
    </table>
  </div>

  <p><strong>Statistical Hygiene &amp; Temporal Leakage Prevention:</strong> (1) <em>Multi-Window Actor Consolidation:</em> Raw wallet observations comprise <code>{wa_ing['raw_temporal_rows']:,}</code> <code>(address, time_step)</code> snapshots because <code>{wa_ing['multi_timestep_addresses']:,}</code> persistent wallets reappear across multiple windows; sorting chronologically extracts each wallet's <code>first_time_step</code>, <code>last_time_step</code>, <code>snapshot_count</code>, and cumulative actor profile. (2) <em>Principled Missing-Data Handling:</em> Exactly <code>{tx_ing['rows_with_missing_values']:,}</code> transactions (<code>{tx_ing['total_missing_cells']:,}</code> cells in explicit upstream <code>in_BTC_*</code> and <code>fees</code> attributes where funding UTXOs predated block crawl boundaries) contain missing entries. Dropping these vertices would sever payment chains; instead, we record a binary <code>has_missing_feat</code> indicator and fit median imputation <strong>exclusively on training-split vertices (&tau; &le; 34)</strong>. (3) <em>Multi-Edge &amp; Self-Loop Aggregation:</em> Collapsing <code>{e_aa_ing['multi_transfer_occurrences_collapsed']:,}</code> repeated actor transfers into multiplicity weights while retaining <code>{e_aa_ing['utxo_change_self_loops']:,}</code> self-loops preserves UTXO change-recycling intensity.</p>

  <h2>3. Graph Model Design &amp; Structural Topology Characterization</h2>
  <h3>3.1 Heterogeneous Attributed Temporal Multigraph Formulation</h3>
  <p>We model the blockchain ledger as a formal heterogeneous attributed temporal directed multigraph:</p>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq1}" alt="Heterogeneous Graph Equation"/></div>
    <div class="eq-num">(1)</div>
  </div>

  <div class="fig-box">
    {_schema_svg()}
    <div class="fig-caption"><strong>Figure 1 (Architecture Schema):</strong> Heterogeneous Attributed Temporal Directed Multigraph coupling 822,942 persistent <code>Wallet</code> actors and 203,769 UTXO <code>Transaction</code> events across bipartite funding (<code>FUNDS_INPUT</code>), settlement (<code>FUNDS_OUTPUT</code>), causal spending (<code>TX_FLOW</code>), and projected actor transfer (<code>ACTOR_TRANSFER</code>) layers.</div>
  </div>

  <p><strong>Model Justification:</strong> Pure transaction graphs capture intra-window fan-in/fan-out UTXO structure but lose actor continuity whenever funds rest in a wallet across a 2-week boundary. Conversely, pure wallet projections connect actors longitudinally across years but collapse multi-party CoinJoin/mixing transactions into dense cliques that obscure per-transaction fee anomalies and timestamps. Maintaining both vertex types joined by bipartite edges—and retaining all <code>714,793</code> unlabeled (<code>Unknown</code>) vertices in the graph topology so 2-hop paths (<code>Illicit &rarr; Unknown &rarr; Illicit</code>) remain intact—preserves complete UTXO forensic semantics.</p>

  <h3>3.2 Multi-Layer Baseline Topology &amp; Scale-Free Power-Law Regimes</h3>
  <p>Across all three graph layers, discrete tail degree distributions are characterized via the Clauset–Shalizi–Newman Maximum Likelihood Estimator (MLE) for <i>k</i> &ge; <i>k</i><sub>min</sub> = 2, while exact triangle counts and clustering coefficients on the 1.03M-node graph are computed in 1.66 seconds via Chiba–Nishizeki degree-ordered triangle listing:</p>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq2}" alt="Power Law MLE Equation"/></div>
    <div class="eq-num">(2)</div>
  </div>

  <div class="tbl-wrap">
    <div class="tbl-caption">Table 2: Baseline Structural Topology Comparison Across Transaction, Wallet, and Unified Heterogeneous Layers</div>
    <table class="data-tbl">
      <thead>
        <tr>
          <th>Structural Topology Metric</th>
          <th class="num">Transaction Flow (G_tx)</th>
          <th class="num">Wallet Actor (G_addr)</th>
          <th class="num">Unified Heterogeneous (G_hetero)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Vertices |V| / Directed Edges |E|</td><td class="num">{tx_t['num_nodes']:,} / {tx_t['num_edges']:,}</td><td class="num">{wa_t['num_nodes']:,} / {wa_t['num_edges']:,}</td><td class="num"><b>{he_t['num_nodes']:,} / {he_t['num_edges']:,}</b></td></tr>
        <tr><td>UTXO Change Self-Loops</td><td class="num">{tx_t['self_loops']:,}</td><td class="num">{wa_t['self_loops']:,}</td><td class="num">{he_t['self_loops']:,}</td></tr>
        <tr><td>Graph Density &rho;</td><td class="num">{tx_t['density']:.3e}</td><td class="num">{wa_t['density']:.3e}</td><td class="num">{he_t['density']:.3e}</td></tr>
        <tr><td>Mean / Max Total Degree</td><td class="num">{tx_t['degree_summary']['mean_total']:.2f} / {tx_t['degree_summary']['max_total_degree']:,}</td><td class="num">{wa_t['degree_summary']['mean_total']:.2f} / {wa_t['degree_summary']['max_total_degree']:,}</td><td class="num">{he_t['degree_summary']['mean_total']:.2f} / {he_t['degree_summary']['max_total_degree']:,}</td></tr>
        <tr><td>Power-Law MLE &alpha;<sub>in</sub> / &alpha;<sub>out</sub></td><td class="num">{tx_t['power_law_in_degree']['alpha']:.3f} / {tx_t['power_law_out_degree']['alpha']:.3f}</td><td class="num">{wa_t['power_law_in_degree']['alpha']:.3f} / {wa_t['power_law_out_degree']['alpha']:.3f}</td><td class="num">{he_t['power_law_in_degree']['alpha']:.3f} / {he_t['power_law_out_degree']['alpha']:.3f}</td></tr>
        <tr><td>Weakly Connected Components (WCC)</td><td class="num"><b>{tx_t['connected_components']['num_wcc']} (isolated snapshots)</b></td><td class="num">{wa_t['connected_components']['num_wcc']}</td><td class="num"><b>{he_t['connected_components']['num_wcc']} (fully unified)</b></td></tr>
        <tr><td>Giant WCC Size (% of |V|)</td><td class="num">{tx_t['connected_components']['giant_wcc_size']:,} (<b>{tx_t['connected_components']['giant_wcc_fraction']*100:.2f}%</b>)</td><td class="num">{wa_t['connected_components']['giant_wcc_size']:,} ({wa_t['connected_components']['giant_wcc_fraction']*100:.2f}%)</td><td class="num"><b>{he_t['connected_components']['giant_wcc_size']:,} ({he_t['connected_components']['giant_wcc_fraction']*100:.2f}%)</b></td></tr>
        <tr><td>Strongly Connected Components (Giant SCC)</td><td class="num">{tx_t['connected_components']['num_scc']:,} (Giant = {tx_t['connected_components']['giant_scc_size']})</td><td class="num">{wa_t['connected_components']['num_scc']:,} (Giant = {wa_t['connected_components']['giant_scc_size']:,})</td><td class="num">{he_t['connected_components']['num_scc']:,} (Giant = {he_t['connected_components']['giant_scc_size']:,})</td></tr>
        <tr><td>Exact Closed Triangles</td><td class="num">{tx_t['clustering_and_triangles']['triangle_count']:,}</td><td class="num">{wa_t['clustering_and_triangles']['triangle_count']:,}</td><td class="num"><b>{he_t['clustering_and_triangles']['triangle_count']:,}</b></td></tr>
        <tr><td>Global / Average Local Clustering</td><td class="num">{tx_t['clustering_and_triangles']['global_transitivity']:.5f} / {tx_t['clustering_and_triangles']['avg_local_clustering']:.5f}</td><td class="num">{wa_t['clustering_and_triangles']['global_transitivity']:.5f} / {wa_t['clustering_and_triangles']['avg_local_clustering']:.5f}</td><td class="num">{he_t['clustering_and_triangles']['global_transitivity']:.5f} / {he_t['clustering_and_triangles']['avg_local_clustering']:.5f}</td></tr>
        <tr><td>Sampled Avg Path / Eff. P90 Diameter</td><td class="num">{tx_t['distance_metrics']['giant_wcc_sampled_avg_path']:.2f} / {tx_t['distance_metrics']['giant_wcc_effective_p90_diameter']:.1f}</td><td class="num">{wa_t['distance_metrics']['giant_wcc_sampled_avg_path']:.2f} / {wa_t['distance_metrics']['giant_wcc_effective_p90_diameter']:.1f}</td><td class="num">{he_t['distance_metrics']['giant_wcc_sampled_avg_path']:.2f} / {he_t['distance_metrics']['giant_wcc_effective_p90_diameter']:.1f}</td></tr>
        <tr><td>Degree Assortativity <i>r</i></td><td class="num">{tx_t['degree_assortativity']:+.4f}</td><td class="num">{wa_t['degree_assortativity']:+.4f}</td><td class="num">{he_t['degree_assortativity']:+.4f}</td></tr>
        <tr><td>Labeled Edge Homophily</td><td class="num"><b>{tx_t['label_homophily']['edge_homophily']*100:.2f}%</b></td><td class="num"><b>{wa_t['label_homophily']['edge_homophily']*100:.2f}%</b></td><td class="num"><b>{he_t['label_homophily']['edge_homophily']*100:.2f}%</b></td></tr>
      </tbody>
    </table>
  </div>

  <div class="fig-box">
    <img src="{_img_b64(VIS_DIR / '01_degree_distributions_powerlaw.png')}" alt="Degree Distributions"/>
    <div class="fig-caption"><strong>Figure 2:</strong> Log–log in-degree and out-degree probability distributions across Transaction, Wallet, and Unified Heterogeneous layers with Clauset–Shalizi–Newman MLE power-law fits (&alpha;<sub>in</sub> &isin; [1.84, 2.39], maximum exchange hub degree <i>k</i><sub>max</sub> = 23,008).</div>
  </div>

  <div class="callout">
    <strong>Empirical Proof of Heterogeneous Unification (RQ1):</strong> Because UTXO spending is strictly causal within discrete 2-week crawl windows, <code>G_tx</code> is a fragmented collection of <strong>49 disconnected DAGs</strong> (<code>Giant WCC = 3.87%</code>, <code>Giant SCC = 1</code>). Bridging transactions through persistent <code>Wallet</code> actors collapses all 49 islands into <strong>one universal connected component (100.00% of 1,026,711 vertices)</strong> with a <code>44,842</code>-vertex cyclic strongly connected core, <code>3.64M</code> triangles, negative hub-and-spoke degree assortativity (<i>r</i> = &minus;0.0415), and <strong>99.02% edge homophily</strong>.
  </div>

  <h2>4. Distributed Spark Architecture &amp; Multi-Method Graph Mining</h2>
  <h3>4.1 Distributed Apache Spark 3.5 + GraphFrames Engineering</h3>
  <p>To support horizontal scale-out across multi-hundred-million-edge ledgers, distributed graph construction, Pregel centrality, motif discovery, and cross-layer feature engineering are implemented in <strong>Apache Spark 3.5.4</strong> with <strong>GraphFrames 0.8.4</strong> (Scala 2.12) on OpenJDK 21 (<code>src/distributed/spark_graphframes.py</code>).</p>

  <div class="fig-box">
    {_spark_svg()}
    <div class="fig-caption"><strong>Figure 3 (Distributed Pipeline):</strong> End-to-end Apache Spark + GraphFrames architecture featuring 62-bit non-negative <code>xxhash64</code> integral ID indexing, hash-partitionedPregel/DataFrame graph analytics, and leakage-free cross-layer SQL feature fusion.</div>
  </div>

  <p>Three key distributed systems optimizations proved decisive at the 4.33M-edge scale: (1) <strong>62-Bit Non-Negative Integral Vertex Hashing:</strong> GraphFrames triggers expensive distributed <code>zipWithUniqueId</code> string-to-long shuffle joins whenever vertex <code>id</code> is <code>StringType</code>, while signed 64-bit hashes collide with negative sentinel checks; mapping IDs via <code>xxhash64(id) &amp; (2<sup>62</sup>&minus;1)</code> reduced 10-superstep distributed PageRank runtime nearly in half (from 60.5s to <strong>35.05s</strong>). (2) <strong>Logarithmic Star Pointer-Jumping &amp; Catalyst Lineage Truncation:</strong> Because Bitcoin peeling chains span &gt;1,000 sequential hops, linear-depth GraphX Pregel Connected Components floods the DAG scheduler; switching to GraphFrames' logarithmic Large-Star/Small-Star algorithm with <code>checkpointInterval=1</code> prevented <i>O</i>(4<sup><i>k</i></sup>) Catalyst self-join plan blowup and verified all 49 WCCs cleanly. (3) <strong>Leakage-Free Bipartite SQL Fusion:</strong> Spark joins <code>FUNDS_INPUT</code> and <code>FUNDS_OUTPUT</code> edges against unlabeled Wallet PageRank, degrees, block lifetimes, and fee-share statistics to materialize 20 cross-layer actor features per transaction via native Parquet I/O.</p>

  <h3>4.2 Multi-Method Graph Mining &amp; Machine Learning Formulations</h3>
  <p>We implement and evaluate three complementary methodological families:</p>
  <ol>
    <li><strong>Centrality &amp; Core-Periphery Suite (<code>centrality.py</code>):</strong> Evaluates unweighted and BTC-weighted PageRank &pi;(<i>v</i>), HITS Hub/Authority scores, undirected <i>k</i>-core shell degeneracy, local transitivity, and 4-hop bounded Betweenness and Harmonic Closeness centralities, tested via two-sided Mann–Whitney U statistics and rank-biserial effect sizes.</li>
    <li><strong>Multi-Resolution Community Detection (<code>community.py</code>):</strong> Benchmarks WCC, Louvain, Leiden Modularity, fine-resolution <strong>Leiden Constant Potts Model</strong> (<code>CPM</code>, &gamma; = 0.005) to overcome Modularity's resolution limit, and Asynchronous LPA using Modularity <i>Q</i>, Volume-Weighted Conductance &phi;(<i>S</i>), Labeled Purity, NMI, and High-Purity Illicit Ring Recall (&ge;80% illicit concentration, <i>n</i> &ge; 10):</li>
  </ol>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq3}" alt="PageRank and Conductance Equations"/></div>
    <div class="eq-num">(3)</div>
  </div>
  <ol start="3">
    <li><strong>Chronological Fraud ML, Spectral Diffusion &amp; PyTorch <code>DirectionalGraphSAGE</code> (<code>fraud_ml_gnn.py</code>):</strong> Enforces a strict chronological split—<strong>Train</strong> (&tau; &isin; [1, 34], <code>29,894</code> labeled txs, <code>11.58%</code> illicit), <strong>Validation</strong> (&tau; &isin; [35, 39], <code>5,486</code> labeled, <code>8.15%</code> illicit), and <strong>Test</strong> (&tau; &isin; [40, 49], <code>11,184</code> labeled, <code>5.69%</code> illicit)—fitting all scalers and 32-D <code>TruncatedSVD</code> multi-hop random-walk diffusion bases ([<strong>P X</strong> || <strong>P</strong><sup>2</sup><strong>X</strong>]) exclusively on &tau; &le; 34. Our 2-layer inductive PyTorch <code>DirectionalGraphSAGE</code> preserves directed capital-flow asymmetry by separately aggregating incoming funders and outgoing recipients with residual skip connections:</li>
  </ol>
  <div class="eq-row">
    <div class="eq-img"><img src="{eq4}" alt="DirectionalGraphSAGE Equation"/></div>
    <div class="eq-num">(4)</div>
  </div>

  <h2>5. Experimental Results, Visualizations &amp; Scalability Analysis</h2>
  <h3>5.1 Distributed Spark GraphFrames Scalability &amp; Engine Crossover (RQ2)</h3>

  <div class="tbl-wrap">
    <div class="tbl-caption">Table 3: Spark GraphFrames Data-Volume Scaling Across Temporal Subsets (local[8], 32 Shuffle Partitions)</div>
    <table class="data-tbl">
      <thead>
        <tr>
          <th>Subset Scale</th><th class="num">Vertices |V|</th><th class="num">Edges |E|</th>
          <th class="num">Build</th><th class="num">Degrees</th><th class="num">PageRank (4 it)</th>
          <th class="num">2-Hop Motif</th><th class="num">Total Time</th>
          <th class="num">PR Edges/s</th><th class="num">Peak RSS</th>
        </tr>
      </thead>
      <tbody>{vol_rows_html}</tbody>
    </table>
  </div>

  <div class="tbl-wrap">
    <div class="tbl-caption">Table 4: Strong Parallel Scaling (100% Hetero Graph: 1.03M V, 4.33M E) &amp; Single-Node vs. Distributed Comparison</div>
    <table class="data-tbl" style="margin-bottom:6pt;">
      <thead>
        <tr>
          <th>Spark Worker Config</th><th class="num">Shuffle Partitions</th>
          <th class="num">Degree + PageRank Time</th><th class="num">Speedup S(p)</th>
          <th class="num">Parallel Efficiency E(p)</th><th class="num">Process + JVM RSS</th>
        </tr>
      </thead>
      <tbody>{core_rows_html}</tbody>
    </table>
    <table class="data-tbl">
      <thead>
        <tr>
          <th>Graph Processing Engine</th><th>Evaluated Graph Scope</th>
          <th class="num">Workload Time</th><th class="num">Peak RSS (MB)</th>
          <th>Architectural Trade-off &amp; Scalability Regime</th>
        </tr>
      </thead>
      <tbody>{eng_rows_html}</tbody>
    </table>
  </div>

  <div class="fig-box">
    <img src="{_img_b64(VIS_DIR / '03_spark_scalability_benchmarks.png')}" alt="Spark Scalability Benchmarks"/>
    <div class="fig-caption"><strong>Figure 4:</strong> Distributed Spark GraphFrames scalability telemetry: (A) stage-wise runtime from 25% (1.34M E) to 100% (4.33M E); (B) multi-core strong speedup reaching 2.53&times; at 4 physical cores prior to SMT memory-bus saturation; (C) full-graph runtime comparison against pure-Python NetworkX and C-backed igraph.</div>
  </div>

  <p>As dataset volume expands 3.2&times; from 1.34M to 4.33M edges, Spark's PageRank throughput more than doubles from <code>114.5K</code> to <strong><code>280.1K</code> edges/sec</strong> due to Catalyst query-compilation amortization. Furthermore, Spark declarative motif queries uncovered <strong><code>{peeling['total']:,}</code></strong> exact 2-hop peeling-chain transitions (<i>d</i><sup>&minus;</sup>(<i>b</i>)=1, <i>d</i><sup>+</sup>(<i>b</i>)=2), including <strong><code>{peeling['illicit_involved']:,}</code></strong> confirmed illicit layering steps, in 5.9 seconds.</p>

  <h3>5.2 Structural Centrality &amp; Core-Periphery Asymmetry (RQ3a)</h3>
  <div class="tbl-wrap">
    <div class="tbl-caption">Table 5: Transaction Centrality &amp; k-Core Statistical Comparison (Two-Sided Mann–Whitney U Hypothesis Tests)</div>
    <table class="data-tbl">
      <thead>
        <tr>
          <th>Structural Metric</th><th class="num">Illicit Mean</th><th class="num">Licit Mean</th>
          <th class="num">Illicit P99</th><th class="num">Licit P99</th>
          <th class="num">Mann–Whitney p-value</th><th class="num">Rank-Biserial r</th>
        </tr>
      </thead>
      <tbody>{cent_rows_html}</tbody>
    </table>
  </div>

  <div class="fig-box">
    <img src="{_img_b64(VIS_DIR / '04_centrality_and_kcore_structure.png')}" alt="Centrality and k-Core"/>
    <div class="fig-caption"><strong>Figure 5:</strong> (A) BTC-weighted PageRank distributions; (B) declining illicit concentration across deeper transaction <i>k</i>-core shells (12.6% in <i>k</i>=1 vs. 0.7% in <i>k</i>=3); (C) Spearman rank correlation matrix across 8 structural and volume metrics.</div>
  </div>

  <p>Mann–Whitney U tests confirm highly significant topological divergence: legitimate commerce clusters inside dense exchange/merchant cores (reaching degeneracy <strong><i>k</i> = 101</strong> on the 822.9K-node Wallet Actor Graph), whereas illicit actors exhibit <strong>23&times; lower local clustering</strong> (<code>0.000356</code> vs. <code>0.008320</code>, <i>p</i> = 1.10&times;10<sup>&minus;31</sup>) and shallow coreness (<i>p</i> = 1.34&times;10<sup>&minus;119</sup>), routing funds along tree-like peeling chains punctuated by high 4-hop betweenness cash-out bottlenecks.</p>

  <h3>5.3 Community Detection &amp; Cross-Temporal Laundering Rings (RQ3b)</h3>
  <div class="tbl-wrap">
    <div class="tbl-caption">Table 6: Multi-Algorithm Community Detection Benchmark on Transaction Flow Graph (203,769 Vertices)</div>
    <table class="data-tbl">
      <thead>
        <tr>
          <th>Clustering Algorithm</th><th class="num">Clusters</th><th class="num">Largest (% |V|)</th>
          <th class="num">Modularity Q</th><th class="num">Conductance &phi; &darr;</th>
          <th class="num">Class Purity &uarr;</th><th class="num">NMI</th>
          <th class="num">Illicit Rings (Recall)</th><th class="num">Time</th>
        </tr>
      </thead>
      <tbody>{comm_rows_html}</tbody>
    </table>
  </div>

  <div class="fig-box">
    <img src="{_img_b64(VIS_DIR / '05_community_detection_and_rings.png')}" alt="Community Detection"/>
    <div class="fig-caption"><strong>Figure 6:</strong> (A) Trade-off between global Modularity <i>Q</i> and high-purity micro-ring recall across 5 clustering algorithms; (B) persistent multi-window illicit wallet syndicates discovered on the 822.9K-node Wallet Actor Graph (Louvain <i>Q</i> = {w_rings['modularity_Q']:.4f}).</div>
  </div>

  <p>While <code>Leiden (Modularity)</code> achieves maximal global modularity (<strong><i>Q</i> = 0.9802</strong>, conductance <code>0.0036</code>), Modularity's well-known resolution limit merges localized laundering chains into broad temporal clusters (4.5% illicit ring recall). Fine-resolution <strong><code>Leiden (CPM, &gamma;=0.005)</code></strong> resolves this bottleneck, achieving <strong>96.20% class purity</strong> and isolating <strong>30.7% of all illicit transactions</strong> within 83 compact, high-concentration laundering rings (&ge;80% illicit). On the 822.9K-node Wallet Graph, clustering uncovers persistent criminal syndicates spanning &gt;40 consecutive two-week windows (e.g., Ring #91 comprising 492 confirmed illicit wallets).</p>

  <div class="fig-box">
    <img src="{_img_b64(VIS_DIR / '07_illicit_peeling_chain_subgraph.png')}" alt="Illicit Subgraph"/>
    <div class="fig-caption"><strong>Figure 7:</strong> Forensic 2-hop heterogeneous ego-subgraph (143 nodes, 140 directed flows) around top 4-hop betweenness illicit bridge transactions, illustrating alternating UTXO transaction diamonds and persistent wallet circles—including unlabeled gray conduit nodes linking confirmed illicit settlements.</div>
  </div>

  <h3>5.4 Chronological Fraud Detection, Ablation &amp; AlphaBay Drift Analysis (RQ4)</h3>
  <div class="tbl-wrap">
    <div class="tbl-caption">Table 7: Chronological Fraud Detection Benchmark on Held-Out Future Windows (Test t = 40..49; 5.69% Illicit Base Rate)</div>
    <table class="data-tbl">
      <thead>
        <tr>
          <th>Model Architecture (Train t&le;34, Val 35..39)</th>
          <th class="num">Test PR-AUC [95% CI]</th><th class="num">ROC-AUC</th>
          <th class="num">Illicit F1</th><th class="num">Precision</th><th class="num">Recall</th>
          <th class="num">P@100</th><th class="num">P@500</th>
          <th class="num">Pre/Post-t43 F1</th><th class="num">Train</th>
        </tr>
      </thead>
      <tbody>{ml_rows_html}</tbody>
    </table>
  </div>

  <div class="tbl-wrap">
    <div class="tbl-caption">Table 8: Top 10 Engineered Graph &amp; Distributed Spark Cross-Layer Wallet Predictors (Random Forest Gini Attribution)</div>
    <table class="data-tbl">
      <thead>
        <tr><th class="num">Rank</th><th>Engineered Feature Name</th><th>Pipeline Source</th><th class="num">RF Gini Importance</th></tr>
      </thead>
      <tbody>{feat_rows_html}</tbody>
    </table>
  </div>

  <div class="fig-box tall">
    <img src="{_img_b64(VIS_DIR / '06_fraud_ml_evaluation_and_graphsage.png')}" alt="Fraud ML and GraphSAGE"/>
    <div class="fig-caption"><strong>Figure 8:</strong> (A) Held-out Test Precision–Recall curves (<i>t</i> = 40..49); (B) model ablation with 500-resample 95% bootstrap confidence intervals; (C) top engineered graph features dominated by Spark cross-layer wallet metrics; (D) 2D PCA projection of learned 64-D <code>DirectionalGraphSAGE</code> test embeddings showing clean manifold separation of illicit flows.</div>
  </div>

  <div class="fig-box">
    <img src="{_img_b64(VIS_DIR / '02_temporal_aml_dynamics_and_drift.png')}" alt="Temporal Concept Drift"/>
    <div class="fig-caption"><strong>Figure 9:</strong> Temporal evolution across 49 blockchain windows: (A) stacked class volumes; (B) abrupt illicit base-rate collapse following the <i>t</i> = 43 AlphaBay darknet market takedown; (C) per-window Test PR-AUC resilience across model families.</div>
  </div>

  <p><strong>Predictive Ablation &amp; Drift Conclusions:</strong> (1) <em>11.7&times; Ranking Lift &amp; Zero-False-Positive Top-100 Triage:</em> Linear Logistic Regression achieves only <code>0.2161</code> PR-AUC, whereas <strong>Multi-Hop Spectral Diffusion + GBDT</strong> reaches <strong><code>0.6678</code> PR-AUC</strong> (<code>0.8875</code> ROC-AUC), <strong>Random Forest (Tx + 1-Hop)</strong> reaches <strong><code>0.7224</code> Illicit F1</strong>, and our <strong>Spark-Heterogeneous Wallet-Fused GBDT + GraphSAGE Hybrid</strong> achieves <strong><code>96.60%</code> alert precision</strong>—all delivering <strong><code>100.0%</code> Precision@100</strong> for AML investigator queues. (2) <em>Dominance of Spark Cross-Layer Wallet Features:</em> All top 10 structural predictors in Table 8 originate from our Spark bipartite fusion (sender wallet out-degree <code>in_w_outdeg_mean</code>, recipient/sender fee-share habits, wallet PageRank, and wallet block lifetime). (3) <em>AlphaBay Shutdown Regime Shift (t = 43):</em> Slice evaluation demonstrates strong pre-shutdown generalization (<code>F1 = 0.875</code> on <i>t</i> &isin; [40, 42]) followed by sharp recall compression post-<i>t</i> = 43 as darknet seizure drove illicit share below 2% and shifted laundering topologies.</p>

  <h2>6. Discussion, Limitations &amp; Conclusions</h2>
  <p><strong>Operational Takeaways &amp; Forensic Triage:</strong> Our benchmarks clarify the architectural boundary between single-host C engines (<code>igraph</code>, optimal below ~10M edges in single-server RAM) and distributed <strong>Apache Spark + GraphFrames</strong>, which provides fault-tolerant horizontal partitioning, declarative motif queries, and unified SQL + Pregel ETL for sovereign-scale ledgers. Scoring the <code>{unk_disc['unlabeled_test_transactions_scored']:,}</code> unlabeled (<code>Unknown</code>) test transactions with our calibrated hybrid model flags <strong><code>{unk_disc['high_confidence_illicit_candidates_flagged']:,}</code> (<code>{unk_disc['flagged_fraction']*100:.2f}%</code>)</strong> high-priority investigative leads structurally isomorphic to confirmed laundering rings.</p>

  <p><strong>Methodological Limitations &amp; Future Research:</strong> (1) <em>Positive-Unlabeled (PU) Bias:</em> Because <code>Unknown</code> nodes contain unannotated criminal traffic, integrating PU risk estimators and self-supervised Graph Contrastive Learning (GraphCL) across all 1.03M vertices can mitigate false-negative label noise. (2) <em>Snapshot Granularity:</em> Discretized 2-week windows obscure intra-block flash laundering, motivating Continuous-Time Dynamic GNNs (TGN / TGAT) over exact block timestamps. (3) <em>End-to-End Heterogeneous Attention:</em> Extending Spark bipartite feature fusion to mini-batch Heterogeneous Graph Transformers (HGT) with online active-learning threshold recalibration will strengthen post-takedown drift adaptation.</p>

  <p><strong>Conclusion:</strong> Unifying <strong>1,026,711 Bitcoin transactions and wallet actors</strong> across <strong>4,332,940 directed flows</strong> transforms an otherwise fragmented 49-component transaction ledger into a single, richly connected heterogeneous multigraph—enabling scalable Spark GraphFrames motif/PageRank engineering, high-purity Leiden-CPM ring discovery, and high-precision chronological fraud detection.</p>

  <div class="refs">
    <h2>References</h2>
    <ol>
      <li>Elmougy, Y., &amp; Liu, L. (2023). Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for Financial Forensics (Elliptic++). In <em>Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '23)</em>, 3979–3990.</li>
      <li>Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., &amp; Leiserson, C. E. (2019). Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics. <em>KDD Workshop on Anomaly Detection in Finance</em>.</li>
      <li>Hamilton, W. L., Ying, R., &amp; Leskovec, J. (2017). Inductive Representation Learning on Large Graphs (GraphSAGE). In <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, 30, 1024–1034.</li>
      <li>Dave, A., Jindal, A., Li, L. E., Xin, R., Gonzalez, J., &amp; Zaharia, M. (2016). GraphFrames: An Integrated API for Mixing Graph and Relational Queries. In <em>GRADES @ ACM SIGMOD</em>, 1–8.</li>
      <li>Traag, V. A., Waltman, L., &amp; van Eck, N. J. (2019). From Louvain to Leiden: Guaranteeing Well-Connected Communities. <em>Scientific Reports</em>, 9(1), 5233.</li>
      <li>Clauset, A., Shalizi, C. R., &amp; Newman, M. E. J. (2009). Power-Law Distributions in Empirical Data. <em>SIAM Review</em>, 51(4), 661–703.</li>
    </ol>
  </div>

</body>
</html>
"""

    root_pdf = PROJECT_ROOT / REPORT_FILENAME
    docs_pdf = DOCS_DIR / REPORT_FILENAME

    logger.info("Rendering academic PDF via WeasyPrint to %s ...", root_pdf)
    weasyprint.HTML(string=html_content, base_url=str(PROJECT_ROOT)).write_pdf(str(root_pdf))
    shutil.copy2(root_pdf, docs_pdf)
    logger.info("Saved %s (%.2f MB) and copy in %s", root_pdf, root_pdf.stat().st_size / (1024 * 1024), docs_pdf)
    return {"root_pdf": str(root_pdf), "docs_pdf": str(docs_pdf)}


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    compile_academic_pdf_report()
