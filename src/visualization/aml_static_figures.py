"""300 DPI institutional Matplotlib figures for AMLGM."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.metrics import precision_recall_curve

from src.core.aml_config import PlotThemeConfig
from src.core.aml_contracts import AmlVisualizationPayload, SubgraphCase

FIGURE_FILES: tuple[str, ...] = (
    "amlgm_motif_distribution.png",
    "amlgm_ablation_pr_curves.png",
    "amlgm_false_alert_reduction.png",
    "amlgm_suspicious_subgraphs.png",
)


def _apply_clean_axes(ax: plt.Axes) -> None:
    """Apply crisp institutional styling to a Matplotlib axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="both", linestyle="--", alpha=0.30, color="#CBD5E1")
    ax.set_facecolor("#FFFFFF")


def _render_motif_and_temporal_figure(
    payload: AmlVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Figure 1: Causal motif lift (laundering vs background) and daily prevalence trap."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=theme.dpi)
    fig.patch.set_facecolor(theme.page_bg)

    key_motifs = (
        "scatter_gather_2hop",
        "cycle_2hop_return",
        "cycle_3hop_return",
        "is_structuring_band",
        "src_24h_burst_cnt",
        "pass_through_ratio",
    )
    name_to_idx = {name: i for i, name in enumerate(payload.motifs.motif_names)}
    y_lbl = payload.graph.edge_label
    pos_mask = y_lbl == 1
    neg_mask = y_lbl == 0
    lifts: list[float] = []
    for name in key_motifs:
        col = payload.motifs.motif_matrix[:, name_to_idx[name]]
        pos_mean = float(col[pos_mask].mean()) if np.any(pos_mask) else 0.0
        neg_mean = float(col[neg_mask].mean()) if np.any(neg_mask) else 1e-6
        lifts.append(pos_mean / max(neg_mean, 1e-4))

    ax0 = axes[0]
    _apply_clean_axes(ax0)
    y_pos = np.arange(len(key_motifs))
    colors = [theme.teal if val >= 1.5 else theme.navy for val in lifts]
    ax0.barh(y_pos, lifts, color=colors, height=0.58)
    ax0.axvline(1.0, color=theme.slate, linestyle="--", linewidth=1.1)
    ax0.set_yticks(y_pos, [m.replace("_", " ") for m in key_motifs], fontsize=9)
    ax0.set_xlabel("Mean Ratio (Laundering / Background)", fontsize=9.5)
    ax0.set_title("Causal AML Motif Enrichment (t' <= t)", fontsize=11, fontweight="bold", color=theme.navy)
    for idx, val in enumerate(lifts):
        ax0.text(val + 0.08, idx, f"{val:.2f}x", va="center", fontsize=8.5, color=theme.navy)

    ax1 = axes[1]
    _apply_clean_axes(ax1)
    day_idx = payload.graph.edge_ts_min // 1440
    unique_days = np.arange(int(day_idx.max()) + 1)
    rates = [
        100.0 * float(y_lbl[day_idx == d].mean()) if np.any(day_idx == d) else 0.0
        for d in unique_days
    ]
    bar_cols = [theme.crimson if d >= 10 else (theme.teal if d >= 5 else theme.navy) for d in unique_days]
    ax1.bar(unique_days + 1, rates, color=bar_cols, width=0.72)
    ax1.axvline(5.5, color=theme.amber, linestyle="--", linewidth=1.6, label="t_cut (Sep 06)")
    ax1.axvspan(10.5, len(unique_days) + 0.6, color=theme.crimson, alpha=0.10, label="Tail Artifact (Sep 11-18)")
    ax1.set_xlabel("September 2022 Day Index", fontsize=9.5)
    ax1.set_ylabel("Laundering Rate (%)", fontsize=9.5)
    ax1.set_title("Daily Laundering Rate & Synthetic Tail Trap", fontsize=11, fontweight="bold", color=theme.navy)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _render_ablation_and_pattern_figure(
    payload: AmlVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Figure 2: Dense-window Precision-Recall curves and per-pattern circuit PR-AUC."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=theme.dpi)
    fig.patch.set_facecolor(theme.page_bg)

    palette = [theme.slate, theme.amber, theme.navy, theme.teal]
    y_dense = payload.graph.edge_label[payload.graph.test_dense_mask]
    ax0 = axes[0]
    _apply_clean_axes(ax0)
    for pred, color, row in zip(payload.predictions, palette, payload.evaluation.ablation_rows):
        prec, rec, _ = precision_recall_curve(y_dense, pred.test_dense_scores)
        ax0.plot(
            rec,
            prec,
            color=color,
            linewidth=2.1,
            label=f"{pred.model_name} (PR-AUC={row.edge_pr_auc_dense:.4f})",
        )
    ax0.set_xlabel("Recall (Dense Test Sep 06-10)", fontsize=9.5)
    ax0.set_ylabel("Precision", fontsize=9.5)
    ax0.set_title("Edge-Level Precision-Recall Ablation", fontsize=11, fontweight="bold", color=theme.navy)
    ax0.legend(frameon=False, fontsize=8.2, loc="upper right")

    ax1 = axes[1]
    _apply_clean_axes(ax1)
    p_rows = payload.evaluation.pattern_rows
    x_pos = np.arange(len(p_rows))
    width = 0.36
    ax1.bar(
        x_pos - width / 2,
        [r.rule_circuit_pr_auc for r in p_rows],
        width=width,
        color=theme.slate,
        label="Rule Baseline",
    )
    ax1.bar(
        x_pos + width / 2,
        [r.gnn_circuit_pr_auc for r in p_rows],
        width=width,
        color=theme.teal,
        label="Directed GraphSAGE + Motifs",
    )
    ax1.set_xticks(x_pos, [r.pattern_type for r in p_rows], rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylabel("Complete-Circuit PR-AUC", fontsize=9.5)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_title("Complete Laundering Circuit PR-AUC by Topology", fontsize=11, fontweight="bold", color=theme.navy)
    ax1.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _render_false_alert_figure(
    payload: AmlVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Figure 3: False-alert reduction (%) and alert-volume vs recall operational curve."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=theme.dpi)
    fig.patch.set_facecolor(theme.page_bg)

    rows = payload.evaluation.ablation_rows
    names = [r.model_name for r in rows]
    fars = [r.false_alert_reduction_pct for r in rows]
    colors = [theme.slate, theme.amber, theme.navy, theme.teal]

    ax0 = axes[0]
    _apply_clean_axes(ax0)
    y_pos = np.arange(len(names))
    ax0.barh(y_pos, fars, color=colors, height=0.55)
    ax0.axvline(0.0, color=theme.slate, linewidth=1.0)
    ax0.set_yticks(y_pos, names, fontsize=9)
    ax0.set_xlabel(f"False-Alert Reduction vs Rule Baseline (%) @ {payload.evaluation.matched_recall_target*100:.0f}% Recall", fontsize=9)
    ax0.set_title("Compliance False-Alert Reduction", fontsize=11, fontweight="bold", color=theme.navy)
    for idx, val in enumerate(fars):
        ax0.text(val + (1.0 if val >= 0 else -5.0), idx, f"{val:+.1f}%", va="center", fontsize=8.5, color=theme.navy)

    ax1 = axes[1]
    _apply_clean_axes(ax1)
    y_dense = payload.graph.edge_label[payload.graph.test_dense_mask]
    n_neg = max(1, int((y_dense == 0).sum()))
    for pred, color in zip(payload.predictions, colors):
        prec, rec, _ = precision_recall_curve(y_dense, pred.test_dense_scores)
        fp_per_10k = 10000.0 * ((1.0 - prec) / np.maximum(prec, 1e-6)) * (float(y_dense.sum()) * rec / n_neg)
        ax1.plot(rec[:-1], fp_per_10k[:-1], color=color, linewidth=2.0, label=pred.model_name)
    ax1.set_xlim(0.10, 0.95)
    ax1.set_ylim(0.0, min(500.0, float(ax1.get_ylim()[1])))
    ax1.set_xlabel("Laundering Recall", fontsize=9.5)
    ax1.set_ylabel("False Alerts per 10,000 Non-Laundering Edges", fontsize=9.5)
    ax1.set_title("Operational Alert Load vs Recall Frontier", fontsize=11, fontweight="bold", color=theme.navy)
    ax1.legend(frameon=False, fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _draw_single_subgraph_panel(
    ax: plt.Axes,
    case: SubgraphCase,
    theme: PlotThemeConfig,
) -> None:
    """Draw one directed laundering circuit subgraph on a Matplotlib axis."""
    dg = nx.DiGraph()
    for edge in case.edges:
        dg.add_edge(edge.src_id, edge.dst_id, score=edge.gnn_score, usd=edge.amount_usd)
    pos = nx.kamada_kawai_layout(dg) if len(dg.nodes()) >= 4 else nx.spring_layout(dg, seed=42, k=1.15)
    node_colors = [theme.navy for _ in dg.nodes()]
    edge_scores = [dg[u][v]["score"] for u, v in dg.edges()]
    edge_colors = [theme.crimson if s >= 0.7 else (theme.amber if s >= 0.4 else theme.teal) for s in edge_scores]

    nx.draw_networkx_nodes(dg, pos, ax=ax, node_color=node_colors, node_size=280, alpha=0.93)
    nx.draw_networkx_edges(
        dg,
        pos,
        ax=ax,
        edge_color=edge_colors,
        width=1.9,
        arrows=True,
        arrowsize=13,
        connectionstyle="arc3,rad=0.10",
    )
    short_labels = {n: f"A{n % 1000}" for n in dg.nodes()}
    nx.draw_networkx_labels(dg, pos, labels=short_labels, ax=ax, font_size=6.8, font_color="#FFFFFF")
    ax.set_title(
        f"{case.pattern_type} (CID #{case.circuit_id}) | {len(case.edges)} edges | Score={case.mean_gnn_score:.3f} | ${case.total_usd:,.0f}",
        fontsize=9.2,
        fontweight="bold",
        color=theme.navy,
    )
    ax.margins(0.16)
    ax.set_facecolor("#FFFFFF")
    ax.axis("off")


def _render_subgraph_gallery_figure(
    payload: AmlVisualizationPayload,
    theme: PlotThemeConfig,
    out_path: Path,
) -> None:
    """Figure 4: 2x2 gallery of top detected test laundering topologies."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=theme.dpi)
    fig.patch.set_facecolor(theme.page_bg)
    flat_axes = axes.flatten()
    seen_types: set[str] = set()
    chosen_cases: list[SubgraphCase] = []
    for case in payload.evaluation.subgraph_cases:
        if case.pattern_type not in seen_types:
            seen_types.add(case.pattern_type)
            chosen_cases.append(case)
        if len(chosen_cases) == 4:
            break
    for idx, ax in enumerate(flat_axes):
        if idx < len(chosen_cases):
            _draw_single_subgraph_panel(ax, chosen_cases[idx], theme)
        else:
            ax.axis("off")
    fig.suptitle(
        "Detected Out-of-Time Laundering Circuits (Color = GraphSAGE Risk Intensity)",
        fontsize=12.5,
        fontweight="bold",
        color=theme.navy,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def render_amlgm_figures(
    payload: AmlVisualizationPayload,
    theme: PlotThemeConfig,
    images_dir: Path,
) -> tuple[Path, ...]:
    """Render all four 300 DPI AMLGM PNG figures into images_dir.

    Inputs:
        payload: Immutable ``AmlVisualizationPayload``.
        theme: Institutional ``PlotThemeConfig``.
        images_dir: Destination directory (``AMLGM/images``).

    Returns:
        Tuple of written PNG file paths.
    """
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = (
        images_dir / FIGURE_FILES[0],
        images_dir / FIGURE_FILES[1],
        images_dir / FIGURE_FILES[2],
        images_dir / FIGURE_FILES[3],
    )
    _render_motif_and_temporal_figure(payload, theme, paths[0])
    _render_ablation_and_pattern_figure(payload, theme, paths[1])
    _render_false_alert_figure(payload, theme, paths[2])
    _render_subgraph_gallery_figure(payload, theme, paths[3])
    return paths
