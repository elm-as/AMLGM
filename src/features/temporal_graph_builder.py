"""Causal temporal graph construction and zero-future-edge leakage guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.core.aml_config import PAYMENT_FORMATS, TemporalSplitConfig
from src.core.aml_contracts import AmlDataError, TemporalGraphBundle

FORMAT_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(PAYMENT_FORMATS)}
REQUIRED_GRAPH_COLUMNS: tuple[str, ...] = (
    "src_id",
    "dst_id",
    "ts_min",
    "usd_amount",
    "payment_format",
    "is_laundering",
    "circuit_id",
    "pattern_type",
)


def _compute_minutes_cutoff(target_ts: str, origin_ts: str) -> int:
    """Convert timestamp cutoff string into integer minutes since origin."""
    delta = pd.Timestamp(target_ts) - pd.Timestamp(origin_ts)
    return int(delta.total_seconds() // 60)


def build_temporal_graph(
    transactions: pd.DataFrame,
    split_cfg: TemporalSplitConfig,
    node_count: int,
) -> TemporalGraphBundle:
    """Build chronologically sorted directed graph arrays and temporal split masks.

    Inputs:
        transactions: Sampled transaction DataFrame (never mutated).
        split_cfg: Temporal split cutoff configuration.
        node_count: Total contiguous account nodes ``0..node_count - 1``.

    Returns:
        Immutable ``TemporalGraphBundle`` with disjoint train/val/test masks.
    """
    missing = [col for col in REQUIRED_GRAPH_COLUMNS if col not in transactions.columns]
    if missing:
        raise AmlDataError(f"Missing required graph columns: {missing}")

    ordered = transactions.sort_values(
        ["ts_min", "src_id", "dst_id", "usd_amount"], kind="mergesort"
    ).reset_index(drop=True)

    t_val_min = _compute_minutes_cutoff(split_cfg.val_cut_ts, split_cfg.origin_ts)
    t_cut_min = _compute_minutes_cutoff(split_cfg.t_cut_ts, split_cfg.origin_ts)
    t_dense_end_min = _compute_minutes_cutoff(split_cfg.dense_end_ts, split_cfg.origin_ts)

    ts_arr = ordered["ts_min"].to_numpy(dtype=np.int32)
    fmt_ids = ordered["payment_format"].astype(str).map(lambda f: FORMAT_INDEX.get(f, 0))

    train_mask = ts_arr < t_cut_min
    val_mask = (ts_arr >= t_val_min) & (ts_arr < t_cut_min)
    test_dense_mask = (ts_arr >= t_cut_min) & (ts_arr < t_dense_end_min)
    test_full_mask = ts_arr >= t_cut_min

    return TemporalGraphBundle(
        edge_src=ordered["src_id"].to_numpy(dtype=np.int32),
        edge_dst=ordered["dst_id"].to_numpy(dtype=np.int32),
        edge_ts_min=ts_arr,
        edge_usd=ordered["usd_amount"].to_numpy(dtype=np.float64),
        edge_label=ordered["is_laundering"].to_numpy(dtype=np.int8),
        edge_circuit_id=ordered["circuit_id"].to_numpy(dtype=np.int32),
        edge_pattern_type=tuple(ordered["pattern_type"].astype(str).tolist()),
        edge_format_id=fmt_ids.to_numpy(dtype=np.int16),
        train_mask=train_mask,
        val_mask=val_mask,
        test_dense_mask=test_dense_mask,
        test_full_mask=test_full_mask,
        node_count=int(node_count),
        t_val_min=t_val_min,
        t_cut_min=t_cut_min,
        t_dense_end_min=t_dense_end_min,
    )


def build_causal_adjacency(graph: TemporalGraphBundle, max_ts_min: int) -> csr_matrix:
    """Construct directed weighted CSR adjacency strictly from edges with ts <= max_ts_min.

    Inputs:
        graph: Immutable ``TemporalGraphBundle``.
        max_ts_min: Inclusive causal upper time bound in minutes since origin.

    Returns:
        ``scipy.sparse.csr_matrix`` of shape ``(node_count, node_count)``.
    """
    mask = graph.edge_ts_min <= max_ts_min
    src = graph.edge_src[mask]
    dst = graph.edge_dst[mask]
    weights = np.log1p(np.maximum(graph.edge_usd[mask], 0.0)).astype(np.float32)
    shape = (graph.node_count, graph.node_count)
    return csr_matrix((weights, (src, dst)), shape=shape, dtype=np.float32)


def is_leak_free_temporal_graph(graph: TemporalGraphBundle) -> bool:
    """Verify chronological sorting and strict temporal isolation between train and test.

    Inputs:
        graph: ``TemporalGraphBundle`` to validate.

    Returns:
        True when timestamps are non-decreasing and train/test windows are disjoint.
    """
    if len(graph.edge_ts_min) == 0:
        return False
    is_sorted = bool(np.all(np.diff(graph.edge_ts_min) >= 0))
    train_ok = bool(np.all(graph.edge_ts_min[graph.train_mask] < graph.t_cut_min))
    test_ok = bool(np.all(graph.edge_ts_min[graph.test_full_mask] >= graph.t_cut_min))
    disjoint = not bool(np.any(graph.train_mask & graph.test_full_mask))
    return is_sorted and train_ok and test_ok and disjoint
