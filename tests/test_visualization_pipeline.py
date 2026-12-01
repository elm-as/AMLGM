"""Smoke tests for 300 DPI PNG generation and institutional Plotly HTML dashboard."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from src.core.aml_config import AmlPipelineConfig
from src.core.aml_contracts import AmlVisualizationPayload, DatasetAuditSummary
from src.evaluation.circuit_metrics import evaluate_aml_models
from src.features.aml_motif_extractor import extract_causal_aml_motifs
from src.features.temporal_graph_builder import build_temporal_graph
from src.modeling.ablation_trainer import run_ablation_suite
from src.visualization.aml_plotly_dashboard import generate_aml_dashboard
from src.visualization.aml_static_figures import render_amlgm_figures
from tests.test_modeling_and_evaluation import _build_synthetic_graph_df


def test_visualization_outputs_and_institutional_theme(tmp_path: Path) -> None:
    """Generate 300 DPI PNGs and HTML5 dashboards without AI-indigo styling."""
    cfg = AmlPipelineConfig.create_default(tmp_path)
    cfg = replace(cfg, hyperparams=replace(cfg.hyperparams, epochs=4, hidden_dim=16))

    df = _build_synthetic_graph_df()
    graph = build_temporal_graph(df, cfg.split, node_count=55)
    motifs = extract_causal_aml_motifs(graph, cfg.split)
    preds = run_ablation_suite(graph, motifs, cfg)
    report = evaluate_aml_models(graph, preds, recall_target=0.60)

    audit = DatasetAuditSummary(
        total_raw_rows=len(df),
        total_raw_laundering=int(df["is_laundering"].sum()),
        total_accounts=55,
        cross_bank_collisions=0,
        cross_currency_total=0,
        cross_currency_laundering=0,
        total_circuits=8,
        matched_pattern_edges=20,
        sampled_nodes=55,
        sampled_edges=len(df),
        sampled_laundering_edges=int(df["is_laundering"].sum()),
    )
    payload = AmlVisualizationPayload(
        audit=audit,
        graph=graph,
        motifs=motifs,
        predictions=preds,
        evaluation=report,
    )
    pngs = render_amlgm_figures(payload, cfg.theme, cfg.paths.images_dir)
    assert len(pngs) == 4
    for png in pngs:
        assert png.exists() and png.stat().st_size > 1024

    html_paths = generate_aml_dashboard(
        payload,
        cfg.theme,
        (cfg.paths.dashboard_html_path, cfg.paths.subgraphs_html_path),
    )
    for html_path in html_paths:
        text = html_path.read_text(encoding="utf-8")
        assert "tabular-nums" in text
        assert "plotly" in text.lower()
        assert "#6366F1" not in text
        assert "bg-indigo" not in text
