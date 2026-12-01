"""End-to-end synthetic tests for GraphSAGE, ablation training, and circuit evaluation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.aml_config import AmlPipelineConfig
from src.evaluation.circuit_metrics import evaluate_aml_models
from src.features.aml_motif_extractor import extract_causal_aml_motifs
from src.features.temporal_graph_builder import build_temporal_graph
from src.modeling.ablation_trainer import run_ablation_suite


def _build_synthetic_graph_df() -> pd.DataFrame:
    """Generate synthetic pre-cut/val/test graph with positive circuits and background traffic."""
    rng = np.random.default_rng(7)
    rows: list[tuple[int, int, int, float, str, int, int, str]] = []
    # Fit window (< 5760), Val window (5760..7199), Test dense (7200..14399)
    for day_min, cid_base in [(1000, 0), (6000, 2), (8000, 4), (9500, 6)]:
        rows.append((0, 1, day_min, 8900.0, "ACH", 1, cid_base, "CYCLE"))
        rows.append((1, 2, day_min + 30, 8800.0, "ACH", 1, cid_base, "CYCLE"))
        rows.append((2, 0, day_min + 60, 8700.0, "ACH", 1, cid_base, "CYCLE"))
        rows.append((3, 4, day_min + 10, 4800.0, "Wire", 1, cid_base + 1, "FAN-OUT"))
        rows.append((3, 5, day_min + 20, 4900.0, "Wire", 1, cid_base + 1, "FAN-OUT"))

    for idx in range(240):
        u = int(rng.integers(10, 50))
        v = int(rng.integers(10, 50))
        ts = int(rng.integers(0, 14000))
        amt = float(rng.uniform(20.0, 1800.0))
        rows.append((u, v, ts, amt, "Cheque", 0, -1, "NONE"))

    return pd.DataFrame(
        rows,
        columns=[
            "src_id",
            "dst_id",
            "ts_min",
            "usd_amount",
            "payment_format",
            "is_laundering",
            "circuit_id",
            "pattern_type",
        ],
    )


def test_ablation_and_circuit_evaluation_outputs(tmp_path: Path) -> None:
    """Train all 4 ablation models and verify finite probabilities and circuit metrics."""
    cfg = AmlPipelineConfig.create_default(tmp_path)
    fast_hp = replace(cfg.hyperparams, epochs=6, hidden_dim=16)
    cfg = replace(cfg, hyperparams=fast_hp)

    df = _build_synthetic_graph_df()
    graph = build_temporal_graph(df, cfg.split, node_count=55)
    motifs = extract_causal_aml_motifs(graph, cfg.split)
    preds = run_ablation_suite(graph, motifs, cfg)

    assert len(preds) == 4
    for pred in preds:
        assert np.all(np.isfinite(pred.test_dense_scores))
        assert float(pred.test_dense_scores.min()) >= 0.0
        assert float(pred.test_dense_scores.max()) <= 1.0

    report = evaluate_aml_models(graph, preds, recall_target=0.60)
    assert report.leakage_check_passed
    assert report.test_complete_circuits == 4
    assert len(report.ablation_rows) == 4
    assert report.ablation_rows[0].false_alert_reduction_pct == 0.0
    assert len(report.subgraph_cases) >= 2


def test_graphsage_validation_invariant_to_future_test_edges(tmp_path: Path) -> None:
    """Corrupting test edges (ts >= t_cut) must leave val predictions bit-for-bit identical."""
    cfg = AmlPipelineConfig.create_default(tmp_path)
    cfg = replace(cfg, hyperparams=replace(cfg.hyperparams, epochs=4, hidden_dim=16))

    df_orig = _build_synthetic_graph_df()
    df_pert = df_orig.copy(deep=True)
    future_mask = df_pert["ts_min"] >= 7200
    df_pert.loc[future_mask, "usd_amount"] = 123456.0
    df_pert.loc[future_mask, "is_laundering"] = 1

    g_orig = build_temporal_graph(df_orig, cfg.split, node_count=55)
    g_pert = build_temporal_graph(df_pert, cfg.split, node_count=55)
    m_orig = extract_causal_aml_motifs(g_orig, cfg.split)
    m_pert = extract_causal_aml_motifs(g_pert, cfg.split)

    p_orig = run_ablation_suite(g_orig, m_orig, cfg)
    p_pert = run_ablation_suite(g_pert, m_pert, cfg)
    for orig_model, pert_model in zip(p_orig, p_pert):
        np.testing.assert_array_equal(orig_model.val_scores, pert_model.val_scores)
