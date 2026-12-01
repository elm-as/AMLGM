"""Frozen domain data contracts and explicit exceptions for AMLGM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class AmlDataError(RuntimeError):
    """Raised when IBM AML dataset acquisition, schema, or alignment fails."""


@dataclass(frozen=True)
class LaunderingCircuit:
    """Single parsed laundering circuit block from HI-Small_Patterns.txt."""

    circuit_id: int
    pattern_type: str
    edge_count: int
    t_min_min: int
    t_max_min: int
    total_usd: float


@dataclass(frozen=True)
class DatasetAuditSummary:
    """Verified raw dataset, collision, and circuit-preserving sampling counts."""

    total_raw_rows: int
    total_raw_laundering: int
    total_accounts: int
    cross_bank_collisions: int
    cross_currency_total: int
    cross_currency_laundering: int
    total_circuits: int
    matched_pattern_edges: int
    sampled_nodes: int
    sampled_edges: int
    sampled_laundering_edges: int


@dataclass(frozen=True)
class RawTransactionBundle:
    """Validated sampled transaction table paired with parsed laundering circuits."""

    transactions: pd.DataFrame
    circuits: tuple[LaunderingCircuit, ...]
    node_count: int
    audit: DatasetAuditSummary


@dataclass(frozen=True)
class TemporalGraphBundle:
    """Chronologically sorted directed graph arrays and leak-free temporal masks."""

    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_ts_min: np.ndarray
    edge_usd: np.ndarray
    edge_label: np.ndarray
    edge_circuit_id: np.ndarray
    edge_pattern_type: tuple[str, ...]
    edge_format_id: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_dense_mask: np.ndarray
    test_full_mask: np.ndarray
    node_count: int
    t_val_min: int
    t_cut_min: int
    t_dense_end_min: int


@dataclass(frozen=True)
class MotifFeatureMatrix:
    """Aligned raw, topological-motif, and combined edge feature matrices."""

    raw_matrix: np.ndarray
    motif_matrix: np.ndarray
    combined_matrix: np.ndarray
    raw_names: tuple[str, ...]
    motif_names: tuple[str, ...]
    combined_names: tuple[str, ...]


@dataclass(frozen=True)
class ModelPredictions:
    """Out-of-time predicted laundering probabilities for a single model."""

    model_name: str
    val_scores: np.ndarray
    test_dense_scores: np.ndarray
    test_full_scores: np.ndarray
    train_seconds: float


@dataclass(frozen=True)
class AblationMetricRow:
    """Edge-level, circuit-level, and false-alert reduction metrics per model."""

    model_name: str
    edge_pr_auc_dense: float
    edge_roc_auc_dense: float
    edge_pr_auc_full: float
    circuit_pr_auc_max: float
    circuit_pr_auc_mean: float
    false_alert_reduction_pct: float
    precision_at_matched_recall: float
    matched_recall: float
    fpr_at_matched_recall: float
    train_seconds: float


@dataclass(frozen=True)
class PatternBreakdownRow:
    """Circuit-level PR-AUC broken down by money-laundering topology class."""

    pattern_type: str
    test_circuit_count: int
    median_edges: float
    gnn_circuit_pr_auc: float
    rule_circuit_pr_auc: float
    gnn_mean_score: float


@dataclass(frozen=True)
class SubgraphEdgeDetail:
    """Single directed transaction edge inside a suspicious subgraph case."""

    src_id: int
    dst_id: int
    amount_usd: float
    timestamp_min: int
    payment_format: str
    is_laundering: int
    gnn_score: float


@dataclass(frozen=True)
class SubgraphCase:
    """Detected laundering circuit case for interactive subgraph inspection."""

    circuit_id: int
    pattern_type: str
    mean_gnn_score: float
    max_gnn_score: float
    total_usd: float
    duration_hours: float
    edges: tuple[SubgraphEdgeDetail, ...]


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation benchmark, pattern breakdown, and case studies."""

    ablation_rows: tuple[AblationMetricRow, ...]
    pattern_rows: tuple[PatternBreakdownRow, ...]
    subgraph_cases: tuple[SubgraphCase, ...]
    matched_recall_target: float
    test_complete_circuits: int
    test_matched_neg_subgraphs: int
    leakage_check_passed: bool


@dataclass(frozen=True)
class AmlVisualizationPayload:
    """Immutable payload consumed by static PNG and interactive HTML renderers."""

    audit: DatasetAuditSummary
    graph: TemporalGraphBundle
    motifs: MotifFeatureMatrix
    predictions: tuple[ModelPredictions, ...]
    evaluation: EvaluationReport
