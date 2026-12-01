"""Interactive Plotly HTML5 suspicious subgraph explorer and KPI dashboard for AMLGM."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import plotly.graph_objects as go
from plotly.io import to_html
from plotly.subplots import make_subplots

from src.core.aml_config import PlotThemeConfig
from src.core.aml_contracts import AmlVisualizationPayload, SubgraphCase


def _build_case_traces(case: SubgraphCase, theme: PlotThemeConfig) -> list[go.Scatter]:
    """Build directed edge-midpoint hover traces and node traces for one circuit."""
    dg = nx.DiGraph()
    for edge in case.edges:
        dg.add_edge(edge.src_id, edge.dst_id)
    pos = nx.kamada_kawai_layout(dg) if len(dg.nodes()) >= 4 else nx.spring_layout(dg, seed=42, k=1.2)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    mid_x: list[float] = []
    mid_y: list[float] = []
    mid_text: list[str] = []
    mid_scores: list[float] = []

    for edge in case.edges:
        x0, y0 = pos[edge.src_id]
        x1, y1 = pos[edge.dst_id]
        edge_x.extend([float(x0), float(x1), None])
        edge_y.extend([float(y0), float(y1), None])
        mid_x.append(0.5 * float(x0 + x1))
        mid_y.append(0.5 * float(y0 + y1))
        mid_scores.append(edge.gnn_score)
        mid_text.append(
            f"<b>{case.pattern_type} (CID #{case.circuit_id})</b><br>"
            f"Account {edge.src_id} &rarr; Account {edge.dst_id}<br>"
            f"Amount: ${edge.amount_usd:,.2f}<br>"
            f"Format: {edge.payment_format}<br>"
            f"Timestamp: +{edge.timestamp_min} min<br>"
            f"GraphSAGE Risk: {edge.gnn_score:.4f}"
        )

    line_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line={"width": 2.0, "color": theme.slate},
        hoverinfo="skip",
        showlegend=False,
    )
    edge_hover_trace = go.Scatter(
        x=mid_x,
        y=mid_y,
        mode="markers",
        marker={
            "size": 9,
            "color": mid_scores,
            "colorscale": [[0.0, theme.teal], [0.5, theme.amber], [1.0, theme.crimson]],
            "cmin": 0.0,
            "cmax": 1.0,
            "symbol": "triangle-right",
        },
        text=mid_text,
        hoverinfo="text",
        showlegend=False,
    )
    node_x = [float(pos[n][0]) for n in dg.nodes()]
    node_y = [float(pos[n][1]) for n in dg.nodes()]
    node_txt = [
        f"Account ID: {n}<br>In-degree: {dg.in_degree(n)} | Out-degree: {dg.out_degree(n)}"
        for n in dg.nodes()
    ]
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[f"A{n % 1000}" for n in dg.nodes()],
        textposition="top center",
        marker={"size": 16, "color": theme.navy, "line": {"width": 1.5, "color": "#FFFFFF"}},
        hovertext=node_txt,
        hoverinfo="text",
        showlegend=False,
    )
    return [line_trace, edge_hover_trace, node_trace]


def _build_interactive_subgraph_explorer(
    cases: tuple[SubgraphCase, ...],
    theme: PlotThemeConfig,
) -> str:
    """Create dropdown-selectable Plotly HTML fragment inspecting real AML subgraphs."""
    fig = go.Figure()
    if not cases:
        return to_html(fig, full_html=False, include_plotlyjs="cdn", div_id="amlgm-subgraph-explorer")

    buttons: list[dict[str, object]] = []
    traces_per_case = 3
    total_traces = len(cases) * traces_per_case
    for idx, case in enumerate(cases):
        case_traces = _build_case_traces(case, theme)
        for tr in case_traces:
            tr.visible = idx == 0
            fig.add_trace(tr)
        vis_mask = [False] * total_traces
        start = idx * traces_per_case
        vis_mask[start : start + traces_per_case] = [True] * traces_per_case
        buttons.append(
            {
                "label": f"{case.pattern_type} #{case.circuit_id} (${case.total_usd:,.0f})",
                "method": "update",
                "args": [
                    {"visible": vis_mask},
                    {
                        "title": (
                            f"Circuit #{case.circuit_id} — {case.pattern_type} | "
                            f"Mean GNN Score: {case.mean_gnn_score:.4f} | "
                            f"Edges: {len(case.edges)} | Duration: {case.duration_hours:.1f}h"
                        )
                    },
                ],
            }
        )

    first = cases[0]
    fig.update_layout(
        template="plotly_white",
        height=490,
        title=(
            f"Circuit #{first.circuit_id} — {first.pattern_type} | "
            f"Mean GNN Score: {first.mean_gnn_score:.4f} | "
            f"Edges: {len(first.edges)} | Duration: {first.duration_hours:.1f}h"
        ),
        updatemenus=[{"buttons": buttons, "direction": "down", "x": 0.01, "y": 1.15, "showactive": True}],
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        margin={"t": 90, "b": 20, "l": 20, "r": 20},
    )
    return to_html(fig, full_html=False, include_plotlyjs="cdn", div_id="amlgm-subgraph-explorer")


def _build_ablation_plotly_chart(payload: AmlVisualizationPayload, theme: PlotThemeConfig) -> str:
    """Build interactive ablation and per-pattern circuit PR-AUC Plotly figure."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Edge & Complete-Circuit PR-AUC Ablation",
            "Complete-Circuit PR-AUC by AML Pattern",
        ),
        horizontal_spacing=0.12,
    )
    ab_rows = payload.evaluation.ablation_rows
    fig.add_trace(
        go.Bar(
            name="Edge PR-AUC (Dense)",
            x=[r.model_name for r in ab_rows],
            y=[r.edge_pr_auc_dense for r in ab_rows],
            marker_color=theme.navy,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Circuit PR-AUC (Max)",
            x=[r.model_name for r in ab_rows],
            y=[r.circuit_pr_auc_max for r in ab_rows],
            marker_color=theme.teal,
        ),
        row=1,
        col=1,
    )
    p_rows = payload.evaluation.pattern_rows
    fig.add_trace(
        go.Bar(
            name="Rule Baseline (Pattern)",
            x=[r.pattern_type for r in p_rows],
            y=[r.rule_circuit_pr_auc for r in p_rows],
            marker_color=theme.slate,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="GraphSAGE (Pattern)",
            x=[r.pattern_type for r in p_rows],
            y=[r.gnn_circuit_pr_auc for r in p_rows],
            marker_color=theme.amber,
        ),
        row=1,
        col=2,
    )
    fig.update_layout(template="plotly_white", height=420, barmode="group", margin={"t": 55, "b": 60, "l": 50, "r": 25})
    return to_html(fig, full_html=False, include_plotlyjs=False, div_id="amlgm-ablation-chart")


def _format_ablation_table_rows(payload: AmlVisualizationPayload) -> str:
    """Format ablation metrics table rows with tabular-nums styling."""
    rows: list[str] = []
    for r in payload.evaluation.ablation_rows:
        rows.append(
            "<tr>"
            f"<td><strong>{r.model_name}</strong></td>"
            f"<td class='num'>{r.edge_pr_auc_dense:.4f}</td>"
            f"<td class='num'>{r.edge_roc_auc_dense:.4f}</td>"
            f"<td class='num'>{r.circuit_pr_auc_max:.4f}</td>"
            f"<td class='num'>{r.circuit_pr_auc_mean:.4f}</td>"
            f"<td class='num'>{r.false_alert_reduction_pct:+.1f}%</td>"
            f"<td class='num'>{r.precision_at_matched_recall*100:.2f}%</td>"
            "</tr>"
        )
    return "\n".join(rows)


def generate_aml_dashboard(
    payload: AmlVisualizationPayload,
    theme: PlotThemeConfig,
    output_paths: tuple[Path, Path],
) -> tuple[Path, Path]:
    """Generate standalone HTML5 Plotly suspicious subgraph explorer and KPI report.

    Inputs:
        payload: Immutable ``AmlVisualizationPayload``.
        theme: Institutional ``PlotThemeConfig``.
        output_paths: Tuple of ``(dashboard_html_path, subgraphs_html_path)``.

    Returns:
        Tuple of written HTML file paths.
    """
    gnn_row = payload.evaluation.ablation_rows[-1]
    explorer_html = _build_interactive_subgraph_explorer(payload.evaluation.subgraph_cases, theme)
    ablation_html = _build_ablation_plotly_chart(payload, theme)
    table_rows = _format_ablation_table_rows(payload)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AMLGM — Anti-Money Laundering Graph &amp; Motif Intelligence</title>
<style>
  :root {{
    --bg: #F7F8FA; --surface: #FFFFFF; --border: #CBD5E1; --ink: #0F172A;
    --muted: #475569; --navy: #0F2942; --teal: #0F766E; --amber: #B45309; --crimson: #B91C1C;
  }}
  body {{ margin: 0; padding: 24px 32px; background: var(--bg); color: var(--ink);
    font-family: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif; font-variant-numeric: tabular-nums; }}
  header {{ border-bottom: 2px solid var(--navy); padding-bottom: 14px; margin-bottom: 22px; }}
  h1 {{ margin: 0; font-size: 1.55rem; color: var(--navy); }}
  .subtitle {{ margin-top: 4px; color: var(--muted); font-size: 0.92rem; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(6, minmax(140px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .kpi-card {{ background: var(--surface); border: 1px solid var(--border); border-top: 3px solid var(--navy); padding: 12px 14px; border-radius: 4px; }}
  .kpi-card.teal {{ border-top-color: var(--teal); }}
  .kpi-card.crimson {{ border-top-color: var(--crimson); }}
  .kpi-value {{ font-size: 1.35rem; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; }}
  .kpi-label {{ font-size: 0.78rem; color: var(--muted); margin-top: 4px; text-transform: uppercase; }}
  .panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 4px; padding: 16px; margin-bottom: 20px; }}
  h2 {{ margin: 0 0 12px 0; font-size: 1.05rem; color: var(--navy); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid #E2E8F0; text-align: left; }}
  th {{ background: #F1F5F9; color: var(--navy); font-weight: 600; }}
  td.num {{ text-align: right; font-family: "JetBrains Mono", Consolas, monospace; font-variant-numeric: tabular-nums; }}
</style>
</head>
<body>
<header>
  <h1>AMLGM — Anti-Money Laundering Graph &amp; Motif Intelligence</h1>
  <div class="subtitle">Causal Temporal GraphSAGE, Topological Motif Extraction &amp; Suspicious Circuit Explorer</div>
</header>
<section class="kpi-grid">
  <div class="kpi-card"><div class="kpi-value">{payload.audit.total_raw_rows:,}</div><div class="kpi-label">Raw IBM Transactions</div></div>
  <div class="kpi-card"><div class="kpi-value">{payload.audit.total_circuits:,}</div><div class="kpi-label">Laundering Circuits</div></div>
  <div class="kpi-card"><div class="kpi-value">{payload.audit.cross_bank_collisions}</div><div class="kpi-label">Bank Key Collisions Fixed</div></div>
  <div class="kpi-card teal"><div class="kpi-value">{gnn_row.edge_pr_auc_dense:.4f}</div><div class="kpi-label">GraphSAGE Edge PR-AUC</div></div>
  <div class="kpi-card teal"><div class="kpi-value">{gnn_row.circuit_pr_auc_max:.4f}</div><div class="kpi-label">Circuit PR-AUC (Max)</div></div>
  <div class="kpi-card crimson"><div class="kpi-value">{gnn_row.false_alert_reduction_pct:+.1f}%</div><div class="kpi-label">False-Alert Reduction</div></div>
</section>
<section class="panel"><h2>Interactive Suspicious Laundering Subgraph Explorer</h2>{explorer_html}</section>
<section class="panel">{ablation_html}</section>
<section class="panel">
  <h2>Out-of-Time Model Ablation Benchmark (Dense Window Sep 06-10)</h2>
  <table>
    <thead><tr><th>Model</th><th>Edge PR-AUC</th><th>Edge ROC-AUC</th><th>Circuit PR-AUC (Max)</th><th>Circuit PR-AUC (Mean)</th><th>False-Alert Reduction</th><th>Precision @ Recall</th></tr></thead>
    <tbody>{table_rows}</tbody>
  </table>
</section>
</body>
</html>
"""
    for out_path in output_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(html, encoding="utf-8")
    return output_paths
