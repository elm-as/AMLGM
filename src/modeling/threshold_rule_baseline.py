"""Classic AML compliance threshold and structuring rule baseline."""

from __future__ import annotations

import time

import numpy as np

from src.core.aml_config import RuleBaselineConfig
from src.core.aml_contracts import ModelPredictions, MotifFeatureMatrix, TemporalGraphBundle


def compute_rule_risk_scores(
    graph: TemporalGraphBundle,
    motifs: MotifFeatureMatrix,
    rules: RuleBaselineConfig,
) -> np.ndarray:
    """Compute interpretable AML compliance threshold rule risk scores in [0, 1].

    Inputs:
        graph: Immutable ``TemporalGraphBundle``.
        motifs: Causal ``MotifFeatureMatrix`` aligned to ``graph`` edges.
        rules: Threshold parameters for high-value wires, structuring, and pass-through.

    Returns:
        Float32 risk score array in ``[0.0, 1.0]`` of length ``n_edges``.
    """
    m = motifs.motif_matrix
    col_idx = {name: i for i, name in enumerate(motifs.motif_names)}

    high_value = (graph.edge_usd >= rules.high_value_usd).astype(np.float32)
    structuring_burst = (
        (m[:, col_idx["is_structuring_band"]] > 0.5)
        & (m[:, col_idx["src_24h_burst_cnt"]] >= rules.burst_min_count)
    ).astype(np.float32)
    rapid_passthrough = (
        (m[:, col_idx["dwell_hours_since_in"]] <= rules.rapid_dwell_hours)
        & (m[:, col_idx["pass_through_ratio"]] >= rules.pass_through_min_ratio)
    ).astype(np.float32)
    fan_burst = (m[:, col_idx["src_24h_burst_cnt"]] >= (rules.burst_min_count + 2)).astype(
        np.float32
    )
    cycle_hit = (
        (m[:, col_idx["cycle_2hop_return"]] > 0.0)
        | (m[:, col_idx["cycle_3hop_return"]] > 0.0)
        | (m[:, col_idx["scatter_gather_2hop"]] > 0.0)
    ).astype(np.float32)
    amount_tie = np.clip(np.log1p(np.maximum(graph.edge_usd, 0.0)) / 16.0, 0.0, 1.0).astype(np.float32)
    burst_tie = np.clip(m[:, col_idx["src_24h_burst_cnt"]] / 12.0, 0.0, 1.0).astype(np.float32)

    raw_score = (
        0.22 * high_value
        + 0.30 * structuring_burst
        + 0.22 * rapid_passthrough
        + 0.12 * fan_burst
        + 0.22 * cycle_hit
        + 0.08 * amount_tie
        + 0.08 * burst_tie
    )
    continuous = 1.0 - np.exp(-1.5 * raw_score)
    return np.clip(continuous, 0.0, 1.0).astype(np.float32)


def run_threshold_rule_baseline(
    graph: TemporalGraphBundle,
    motifs: MotifFeatureMatrix,
    rules: RuleBaselineConfig,
) -> ModelPredictions:
    """Evaluate classic AML threshold baseline on validation and test windows.

    Inputs:
        graph: Chronological ``TemporalGraphBundle``.
        motifs: Causal ``MotifFeatureMatrix``.
        rules: ``RuleBaselineConfig`` thresholds.

    Returns:
        ``ModelPredictions`` for ``Threshold Rule Baseline``.
    """
    t0 = time.perf_counter()
    scores = compute_rule_risk_scores(graph, motifs, rules)
    elapsed = time.perf_counter() - t0
    return ModelPredictions(
        model_name="Threshold Rule Baseline",
        val_scores=scores[graph.val_mask],
        test_dense_scores=scores[graph.test_dense_mask],
        test_full_scores=scores[graph.test_full_mask],
        train_seconds=round(elapsed, 4),
    )
