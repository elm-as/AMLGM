"""Suspicious laundering circuit case extraction for interactive subgraph exploration."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.core.aml_config import PAYMENT_FORMATS
from src.core.aml_contracts import SubgraphCase, SubgraphEdgeDetail, TemporalGraphBundle

PRIORITY_PATTERNS: tuple[str, ...] = (
    "CYCLE",
    "SCATTER-GATHER",
    "FAN-IN",
    "FAN-OUT",
    "GATHER-SCATTER",
    "BIPARTITE",
)


def _build_subgraph_case(
    circuit_spec: tuple[int, list[int]],
    graph: TemporalGraphBundle,
    gnn_scores_full: np.ndarray,
) -> SubgraphCase:
    """Assemble immutable SubgraphCase with edge details and GNN scores."""
    cid, edge_indices = circuit_spec
    details: list[SubgraphEdgeDetail] = []
    total_usd = 0.0
    ts_vals: list[int] = []
    score_vals: list[float] = []
    ptype = graph.edge_pattern_type[edge_indices[0]]

    for idx in edge_indices:
        fmt_idx = int(graph.edge_format_id[idx])
        fmt_name = PAYMENT_FORMATS[fmt_idx] if 0 <= fmt_idx < len(PAYMENT_FORMATS) else "Other"
        amt = float(graph.edge_usd[idx])
        ts_val = int(graph.edge_ts_min[idx])
        sc = float(gnn_scores_full[idx])
        total_usd += amt
        ts_vals.append(ts_val)
        score_vals.append(sc)
        details.append(
            SubgraphEdgeDetail(
                src_id=int(graph.edge_src[idx]),
                dst_id=int(graph.edge_dst[idx]),
                amount_usd=round(amt, 2),
                timestamp_min=ts_val,
                payment_format=fmt_name,
                is_laundering=int(graph.edge_label[idx]),
                gnn_score=round(sc, 4),
            )
        )

    duration_h = (max(ts_vals) - min(ts_vals)) / 60.0 if ts_vals else 0.0
    return SubgraphCase(
        circuit_id=cid,
        pattern_type=ptype,
        mean_gnn_score=round(float(np.mean(score_vals)), 4),
        max_gnn_score=round(float(np.max(score_vals)), 4),
        total_usd=round(total_usd, 2),
        duration_hours=round(duration_h, 2),
        edges=tuple(details),
    )


def extract_suspicious_subgraph_cases(
    graph: TemporalGraphBundle,
    gnn_scores_full: np.ndarray,
    cases_per_pattern: int = 2,
) -> tuple[SubgraphCase, ...]:
    """Select top-ranked complete test laundering circuits across core AML topologies.

    Inputs:
        graph: Immutable ``TemporalGraphBundle``.
        gnn_scores_full: Edge scores aligned to all edges in ``graph``.
        cases_per_pattern: Maximum circuits extracted per priority pattern class.

    Returns:
        Tuple of ``SubgraphCase`` objects sorted by pattern priority and GNN score.
    """
    c_edges: dict[int, list[int]] = defaultdict(list)
    c_min_ts: dict[int, int] = {}
    for idx in range(len(graph.edge_circuit_id)):
        cid = int(graph.edge_circuit_id[idx])
        if cid < 0:
            continue
        ts_val = int(graph.edge_ts_min[idx])
        if cid not in c_min_ts or ts_val < c_min_ts[cid]:
            c_min_ts[cid] = ts_val
        c_edges[cid].append(idx)

    by_pattern: dict[str, list[SubgraphCase]] = defaultdict(list)
    for cid, edge_list in c_edges.items():
        if c_min_ts[cid] < graph.t_cut_min:
            continue
        if len(edge_list) < 2 or len(edge_list) > 24:
            continue
        case = _build_subgraph_case((cid, edge_list), graph, gnn_scores_full)
        by_pattern[case.pattern_type].append(case)

    selected: list[SubgraphCase] = []
    for ptype in PRIORITY_PATTERNS:
        ranked = sorted(
            by_pattern.get(ptype, []),
            key=lambda c: (len(c.edges) >= 4, round(c.mean_gnn_score, 2), len(c.edges)),
            reverse=True,
        )
        selected.extend(ranked[:cases_per_pattern])
    return tuple(selected)
