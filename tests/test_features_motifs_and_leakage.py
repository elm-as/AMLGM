"""Tests for pure transformations, causal AML motifs, and zero-future-edge invariance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.aml_config import TemporalSplitConfig
from src.features.aml_motif_extractor import extract_causal_aml_motifs
from src.features.temporal_graph_builder import build_temporal_graph, is_leak_free_temporal_graph


def _make_synthetic_transactions() -> pd.DataFrame:
    """Build deterministic transactions containing smurfing, scatter-gather, and 3-hop cycle."""
    rows = [
        # Pre-cut edges (t < 7200 min = 2022/09/06 00:00)
        (0, 1, 100, 8900.0, "ACH", 1, 0, "CYCLE"),
        (1, 2, 200, 8800.0, "ACH", 1, 0, "CYCLE"),
        (2, 0, 300, 8700.0, "ACH", 1, 0, "CYCLE"),  # closes 3-hop cycle 0->1->2->0
        (3, 4, 400, 4800.0, "Wire", 0, -1, "NONE"),
        (3, 5, 450, 4900.0, "Wire", 0, -1, "NONE"),
        (4, 6, 500, 4700.0, "Wire", 0, -1, "NONE"),
        (5, 6, 550, 4600.0, "Wire", 0, -1, "NONE"),
        (3, 6, 600, 9100.0, "Wire", 1, 1, "SCATTER-GATHER"),  # 2-hop scatter-gather 3->{4,5}->6
        # Post-cut test edges (t >= 7200 min)
        (7, 8, 7300, 9500.0, "Cash", 1, 2, "FAN-IN"),
        (8, 7, 7400, 9400.0, "Cash", 1, 2, "FAN-IN"),  # 2-hop cycle 7<->8
        (9, 10, 7500, 250.0, "Cheque", 0, -1, "NONE"),
    ]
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


def test_motif_extraction_is_pure_and_detects_topologies() -> None:
    """Verify input DataFrame immutability and exact detection of cycle/scatter/smurf motifs."""
    df = _make_synthetic_transactions()
    snapshot = df.copy(deep=True)
    split_cfg = TemporalSplitConfig()
    graph = build_temporal_graph(df, split_cfg, node_count=12)
    pd.testing.assert_frame_equal(df, snapshot)
    assert is_leak_free_temporal_graph(graph)

    motifs = extract_causal_aml_motifs(graph, split_cfg)
    idx_map = {name: i for i, name in enumerate(motifs.motif_names)}

    # Edge idx 2 (2->0 at t=300) closes 3-hop cycle (0->1->2->0 => 2->0 sees path 0->1->2)
    assert motifs.motif_matrix[2, idx_map["cycle_3hop_return"]] >= 1.0
    # Edge idx 7 (3->6 at t=600) has 2 intermediate scatter-gather nodes {4, 5}
    assert motifs.motif_matrix[7, idx_map["scatter_gather_2hop"]] == 2.0
    # Edge idx 9 (8->7 at t=7400) sees 2-hop return 7->8
    assert motifs.motif_matrix[9, idx_map["cycle_2hop_return"]] == 1.0
    # Structuring band detection ($8,000-$10,000 or $4,500-$5,000)
    assert motifs.motif_matrix[0, idx_map["is_structuring_band"]] == 1.0
    assert motifs.motif_matrix[10, idx_map["is_structuring_band"]] == 0.0


def test_zero_future_edge_causal_invariance() -> None:
    """Perturbing all edges strictly after t_probe must leave features <= t_probe identical (atol=0)."""
    df_orig = _make_synthetic_transactions()
    df_pert = df_orig.copy(deep=True)
    # Corrupt amounts, endpoints, and labels strictly after t_probe = 600 min
    future_mask = df_pert["ts_min"] > 600
    df_pert.loc[future_mask, "usd_amount"] = 999999.0
    df_pert.loc[future_mask, "src_id"] = 0
    df_pert.loc[future_mask, "dst_id"] = 6
    df_pert.loc[future_mask, "is_laundering"] = 1

    split_cfg = TemporalSplitConfig()
    g_orig = build_temporal_graph(df_orig, split_cfg, node_count=12)
    g_pert = build_temporal_graph(df_pert, split_cfg, node_count=12)
    m_orig = extract_causal_aml_motifs(g_orig, split_cfg)
    m_pert = extract_causal_aml_motifs(g_pert, split_cfg)

    prefix_orig = g_orig.edge_ts_min <= 600
    prefix_pert = g_pert.edge_ts_min <= 600
    np.testing.assert_array_equal(m_orig.combined_matrix[prefix_orig], m_pert.combined_matrix[prefix_pert])
