"""Strictly causal topological and temporal AML motif feature extraction."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math

import numpy as np

from src.core.aml_config import PAYMENT_FORMATS, TemporalSplitConfig
from src.core.aml_contracts import MotifFeatureMatrix, TemporalGraphBundle

RAW_FEATURE_NAMES: tuple[str, ...] = (
    "log1p_usd",
    "hour_sin",
    "hour_cos",
    "is_self_loop",
    "fmt_cheque",
    "fmt_credit_card",
    "fmt_ach",
    "fmt_cash",
    "fmt_reinvestment",
    "fmt_wire",
    "fmt_bitcoin",
)

MOTIF_FEATURE_NAMES: tuple[str, ...] = (
    "is_structuring_band",
    "src_24h_structuring_cnt",
    "src_24h_burst_cnt",
    "pair_24h_tx_cnt",
    "src_out_deg_96h",
    "src_in_deg_96h",
    "dst_in_deg_96h",
    "dst_out_deg_96h",
    "fan_out_in_asymmetry",
    "dst_fan_in_ratio",
    "scatter_gather_2hop",
    "cycle_2hop_return",
    "cycle_3hop_return",
    "cycle_4hop_return",
    "dwell_hours_since_in",
    "pass_through_ratio",
)


@dataclass
class _CausalGraphState:
    """Causal sliding-window state updated strictly monotonically in time."""

    smurf_win_min: int
    motif_win_min: int
    src_out_q: dict[int, deque[tuple[int, int]]] = field(default_factory=lambda: defaultdict(deque))
    pair_q: dict[tuple[int, int], deque[int]] = field(default_factory=lambda: defaultdict(deque))
    inflow_q: dict[int, deque[tuple[int, float]]] = field(default_factory=lambda: defaultdict(deque))
    inflow_sum: dict[int, float] = field(default_factory=lambda: defaultdict(float))
    last_in_ts: dict[int, int] = field(default_factory=dict)
    recent_out: dict[int, dict[int, int]] = field(default_factory=lambda: defaultdict(dict))
    recent_in: dict[int, dict[int, int]] = field(default_factory=lambda: defaultdict(dict))


def _is_structuring_amount(usd_amt: float) -> int:
    """Detect common smurfing/structuring bands just below reporting thresholds."""
    band_5k = 4500.0 <= usd_amt <= 5000.0
    band_10k = 8000.0 <= usd_amt < 10000.0
    return 1 if (band_5k or band_10k) else 0


def _prune_window_queues(state: _CausalGraphState, edge_args: tuple[int, int, int]) -> None:
    """Evict expired entries strictly older than causal trailing windows."""
    u, v, ts = edge_args
    cutoff_24h = ts - state.smurf_win_min
    uq = state.src_out_q[u]
    while uq and uq[0][0] < cutoff_24h:
        uq.popleft()
    pq = state.pair_q[(u, v)]
    while pq and pq[0] < cutoff_24h:
        pq.popleft()
    iq = state.inflow_q[u]
    while iq and iq[0][0] < cutoff_24h:
        _, old_amt = iq.popleft()
        state.inflow_sum[u] = max(0.0, state.inflow_sum[u] - old_amt)


def _prune_neighbor_dict(nbr_map: dict[int, int], cutoff_ts: int) -> None:
    """Prune stale neighbor edges when map grows beyond compact threshold."""
    if len(nbr_map) <= 28:
        return
    stale = [nbr for nbr, last_ts in nbr_map.items() if last_ts < cutoff_ts]
    for nbr in stale:
        del nbr_map[nbr]


def _active_neighbors(nbr_map: dict[int, int], cutoff_ts: int) -> set[int]:
    """Return active neighbor IDs within the causal 96h window."""
    return {nbr for nbr, last_ts in nbr_map.items() if last_ts >= cutoff_ts}


def _count_four_hop_cycles(
    state: _CausalGraphState,
    edge_uv: tuple[int, int],
    cutoff_96h: int,
) -> float:
    """Count short 4-hop return paths v -> w1 -> w2 -> u active within 96h."""
    u, v = edge_uv
    if u == v:
        return 0.0
    in_u = _active_neighbors(state.recent_in[u], cutoff_96h)
    if not in_u:
        return 0.0
    v_nbrs = state.recent_out[v]
    candidates = [w1 for w1, ts1 in v_nbrs.items() if ts1 >= cutoff_96h and w1 != u and w1 != v]
    total = 0
    for w1 in candidates[:12]:
        w1_out = _active_neighbors(state.recent_out[w1], cutoff_96h)
        total += len(w1_out & in_u)
        if total >= 10:
            return 10.0
    return float(total)


def _compute_single_edge_motifs(
    state: _CausalGraphState,
    edge_tuple: tuple[int, int, int, float],
) -> np.ndarray:
    """Compute 16 causal AML motif features for one directed edge using history <= ts."""
    u, v, ts, usd = edge_tuple
    _prune_window_queues(state, (u, v, ts))
    cutoff_96h = ts - state.motif_win_min

    is_smurf = _is_structuring_amount(usd)
    uq = state.src_out_q[u]
    src_smurf_cnt = float(sum(flag for _, flag in uq) + is_smurf)
    src_burst_cnt = float(len(uq) + 1)
    pair_cnt = float(len(state.pair_q[(u, v)]) + 1)

    out_u = _active_neighbors(state.recent_out[u], cutoff_96h)
    in_u = _active_neighbors(state.recent_in[u], cutoff_96h)
    in_v = _active_neighbors(state.recent_in[v], cutoff_96h)
    out_v = _active_neighbors(state.recent_out[v], cutoff_96h)

    s_out = float(len(out_u))
    s_in = float(len(in_u))
    d_in = float(len(in_v))
    d_out = float(len(out_v))
    asym = (s_out - s_in) / (s_out + s_in + 1.0)
    fan_in_ratio = d_in / (d_out + 1.0)

    sg_2hop = float(len(out_u & in_v)) if u != v else 0.0
    cyc_2 = 1.0 if (u != v and u in out_v) else 0.0
    cyc_3 = float(len(out_v & in_u)) if u != v else 0.0
    cyc_4 = _count_four_hop_cycles(state, (u, v), cutoff_96h)

    prev_in = state.last_in_ts.get(u)
    dwell_h = min(96.0, max(0.0, (ts - prev_in) / 60.0)) if prev_in is not None else 96.0
    inflow_24h = state.inflow_sum.get(u, 0.0)
    pass_ratio = min(10.0, usd / (inflow_24h + 1.0))

    return np.array(
        [
            float(is_smurf),
            src_smurf_cnt,
            src_burst_cnt,
            pair_cnt,
            s_out,
            s_in,
            d_in,
            d_out,
            asym,
            fan_in_ratio,
            sg_2hop,
            cyc_2,
            cyc_3,
            cyc_4,
            dwell_h,
            pass_ratio,
        ],
        dtype=np.float32,
    )


def _update_causal_state(state: _CausalGraphState, edge_tuple: tuple[int, int, int, float]) -> None:
    """Record edge into causal state after computing its pre-edge motif vector."""
    u, v, ts, usd = edge_tuple
    cutoff_96h = ts - state.motif_win_min
    is_smurf = _is_structuring_amount(usd)
    state.src_out_q[u].append((ts, is_smurf))
    state.pair_q[(u, v)].append(ts)
    state.inflow_q[v].append((ts, usd))
    state.inflow_sum[v] = state.inflow_sum[v] + usd
    state.last_in_ts[v] = ts
    if u != v:
        state.recent_out[u][v] = ts
        state.recent_in[v][u] = ts
        _prune_neighbor_dict(state.recent_out[u], cutoff_96h)
        _prune_neighbor_dict(state.recent_in[v], cutoff_96h)


def _build_raw_edge_features(graph: TemporalGraphBundle) -> np.ndarray:
    """Build 11-column currency-normalized raw edge matrix without cross-currency shortcut."""
    n_edges = len(graph.edge_usd)
    raw = np.zeros((n_edges, len(RAW_FEATURE_NAMES)), dtype=np.float32)
    raw[:, 0] = np.log1p(np.maximum(graph.edge_usd, 0.0)).astype(np.float32)
    tod_rad = (2.0 * math.pi) * (graph.edge_ts_min % 1440) / 1440.0
    raw[:, 1] = np.sin(tod_rad).astype(np.float32)
    raw[:, 2] = np.cos(tod_rad).astype(np.float32)
    raw[:, 3] = (graph.edge_src == graph.edge_dst).astype(np.float32)
    n_fmt = len(PAYMENT_FORMATS)
    clipped_fmt = np.clip(graph.edge_format_id, 0, n_fmt - 1)
    raw[np.arange(n_edges), 4 + clipped_fmt] = 1.0
    return raw


def extract_causal_aml_motifs(
    graph: TemporalGraphBundle,
    split_cfg: TemporalSplitConfig,
) -> MotifFeatureMatrix:
    """Extract strictly causal topological & temporal AML motif features.

    Inputs:
        graph: Chronologically sorted ``TemporalGraphBundle``.
        split_cfg: Window configuration for smurfing (24h) and topology (96h).

    Returns:
        ``MotifFeatureMatrix`` containing raw, motif, and combined float32 arrays.
    """
    raw_mat = _build_raw_edge_features(graph)
    n_edges = len(graph.edge_src)
    motif_mat = np.zeros((n_edges, len(MOTIF_FEATURE_NAMES)), dtype=np.float32)
    state = _CausalGraphState(
        smurf_win_min=int(split_cfg.smurf_window_hours * 60),
        motif_win_min=int(split_cfg.motif_window_hours * 60),
    )

    src_list = graph.edge_src.tolist()
    dst_list = graph.edge_dst.tolist()
    ts_list = graph.edge_ts_min.tolist()
    usd_list = graph.edge_usd.tolist()

    batch_start = 0
    while batch_start < n_edges:
        curr_ts = ts_list[batch_start]
        batch_end = batch_start + 1
        while batch_end < n_edges and ts_list[batch_end] == curr_ts:
            batch_end += 1
        for idx in range(batch_start, batch_end):
            et = (src_list[idx], dst_list[idx], curr_ts, usd_list[idx])
            motif_mat[idx] = _compute_single_edge_motifs(state, et)
        for idx in range(batch_start, batch_end):
            et = (src_list[idx], dst_list[idx], curr_ts, usd_list[idx])
            _update_causal_state(state, et)
        batch_start = batch_end

    combined_mat = np.hstack([raw_mat, motif_mat]).astype(np.float32)
    return MotifFeatureMatrix(
        raw_matrix=raw_mat,
        motif_matrix=motif_mat,
        combined_matrix=combined_mat,
        raw_names=RAW_FEATURE_NAMES,
        motif_names=MOTIF_FEATURE_NAMES,
        combined_names=RAW_FEATURE_NAMES + MOTIF_FEATURE_NAMES,
    )
