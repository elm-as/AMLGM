"""Edge-level, complete-circuit, and false-alert reduction evaluation metrics."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.core.aml_config import PATTERN_TYPES
from src.core.aml_contracts import (
    AblationMetricRow,
    EvaluationReport,
    ModelPredictions,
    PatternBreakdownRow,
    TemporalGraphBundle,
)
from src.features.temporal_graph_builder import is_leak_free_temporal_graph
from src.evaluation.subgraph_case_extractor import extract_suspicious_subgraph_cases


def _collect_test_positive_circuits(
    graph: TemporalGraphBundle,
) -> tuple[dict[int, list[int]], dict[int, str]]:
    """Collect complete laundering circuits strictly within the test_dense window."""
    dense_indices = np.flatnonzero(graph.test_dense_mask)
    c_edges: dict[int, list[int]] = defaultdict(list)
    c_types: dict[int, str] = {}
    all_bounds: dict[int, list[int]] = {}

    for idx in range(len(graph.edge_circuit_id)):
        cid = int(graph.edge_circuit_id[idx])
        if cid < 0:
            continue
        ts_val = int(graph.edge_ts_min[idx])
        if cid not in all_bounds:
            all_bounds[cid] = [ts_val, ts_val]
        else:
            all_bounds[cid][0] = min(all_bounds[cid][0], ts_val)
            all_bounds[cid][1] = max(all_bounds[cid][1], ts_val)

    for idx in dense_indices.tolist():
        cid = int(graph.edge_circuit_id[idx])
        bounds = all_bounds.get(cid)
        if cid < 0 or bounds is None:
            continue
        # Exclude circuits starting before t_cut or spilling into the sparse synthetic tail.
        if bounds[0] < graph.t_cut_min or bounds[1] >= graph.t_dense_end_min:
            continue
        c_edges[cid].append(idx)
        c_types[cid] = graph.edge_pattern_type[idx]
    return dict(c_edges), c_types


def _build_node_incident_map(
    edge_indices: np.ndarray,
    graph: TemporalGraphBundle,
) -> dict[int, list[int]]:
    """Map each node to incident background test edge indices."""
    adj: dict[int, list[int]] = defaultdict(list)
    for idx in edge_indices.tolist():
        if graph.edge_label[idx] != 0:
            continue
        adj[int(graph.edge_src[idx])].append(idx)
        adj[int(graph.edge_dst[idx])].append(idx)
    return adj


def _grow_negative_ego_subgraph(
    seed_spec: tuple[int, int],
    adj: dict[int, list[int]],
    graph: TemporalGraphBundle,
) -> list[int]:
    """Grow a connected background subgraph of matched edge count from seed_node."""
    seed_node, target_size = seed_spec
    chosen: list[int] = []
    seen_edges: set[int] = set()
    frontier: list[int] = [seed_node]
    visited_nodes: set[int] = {seed_node}

    while frontier and len(chosen) < target_size:
        curr = frontier.pop(0)
        for edge_idx in adj.get(curr, []):
            if edge_idx in seen_edges:
                continue
            seen_edges.add(edge_idx)
            chosen.append(edge_idx)
            src_node = int(graph.edge_src[edge_idx])
            dst_node = int(graph.edge_dst[edge_idx])
            nbr = dst_node if src_node == curr else src_node
            if nbr not in visited_nodes:
                visited_nodes.add(nbr)
                frontier.append(nbr)
            if len(chosen) >= target_size:
                break
    return chosen


def _sample_matched_negative_subgraphs(
    graph: TemporalGraphBundle,
    pos_sizes: list[int],
    seed: int = 42,
) -> list[list[int]]:
    """Sample 5x size-matched negative subgraphs on test_dense background edges."""
    if not pos_sizes:
        return []
    rng = np.random.default_rng(seed)
    dense_idx = np.flatnonzero(graph.test_dense_mask & (graph.edge_label == 0))
    adj = _build_node_incident_map(dense_idx, graph)
    rich_nodes = [n for n, edges in adj.items() if len(edges) >= 2]
    pool = rich_nodes if rich_nodes else sorted(adj.keys())
    candidate_nodes = np.array(sorted(pool), dtype=np.int32)
    if len(candidate_nodes) == 0:
        return []

    target_sizes = [sz for sz in pos_sizes for _ in range(5)]
    neg_groups: list[list[int]] = []
    picks = rng.choice(candidate_nodes, size=len(target_sizes) * 12, replace=True)
    pick_ptr = 0
    for target_sz in target_sizes:
        group: list[int] = []
        while pick_ptr < len(picks) and len(group) == 0:
            cand = _grow_negative_ego_subgraph((int(picks[pick_ptr]), target_sz), adj, graph)
            pick_ptr += 1
            if len(cand) >= max(1, target_sz // 2):
                group = cand
        if group:
            neg_groups.append(group)
    return neg_groups


def _score_circuit_groups(
    full_scores: np.ndarray,
    pos_groups: list[list[int]],
    neg_groups: list[list[int]],
) -> tuple[float, float]:
    """Compute circuit-level PR-AUC using both max and mean edge scores."""
    if not pos_groups or not neg_groups:
        return 0.0, 0.0
    y_true = np.array([1] * len(pos_groups) + [0] * len(neg_groups), dtype=np.int8)
    max_scores = np.array(
        [float(full_scores[g].max()) for g in pos_groups + neg_groups], dtype=np.float64
    )
    mean_scores = np.array(
        [float(full_scores[g].mean()) for g in pos_groups + neg_groups], dtype=np.float64
    )
    return (
        float(average_precision_score(y_true, max_scores)),
        float(average_precision_score(y_true, mean_scores)),
    )


def _compute_operating_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    recall_target: float,
) -> tuple[int, float, float, float]:
    """Find false positives, precision, recall, and FPR at target recall."""
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0, 0.0, 0.0, 0.0

    order = np.argsort(-scores, kind="mergesort")
    sorted_y = y_true[order]
    sorted_s = scores[order]
    tp_cum = np.cumsum(sorted_y)
    needed_tp = max(1, int(np.ceil(recall_target * n_pos)))
    hit_indices = np.flatnonzero(tp_cum >= needed_tp)
    cutoff_pos = int(hit_indices[0]) if len(hit_indices) > 0 else len(sorted_y) - 1

    cutoff_score = float(sorted_s[cutoff_pos])
    alert_mask = scores >= cutoff_score
    tp = int((alert_mask & (y_true == 1)).sum())
    fp = int((alert_mask & (y_true == 0)).sum())
    precision = float(tp / max(tp + fp, 1))
    achieved_recall = float(tp / n_pos)
    fpr = float(fp / n_neg)
    return fp, precision, achieved_recall, fpr


def _safe_binary_metrics(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Compute (PR-AUC, ROC-AUC) safely when a split is empty or single-class."""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.0, 0.0
    return float(average_precision_score(y_true, scores)), float(roc_auc_score(y_true, scores))


def _build_pattern_breakdown(
    circuit_meta: tuple[dict[int, list[int]], dict[int, str]],
    neg_groups: list[list[int]],
    model_scores: tuple[np.ndarray, np.ndarray],
) -> tuple[PatternBreakdownRow, ...]:
    """Compute prevalence-matched (1:5) per-pattern circuit PR-AUC."""
    pos_groups, c_types = circuit_meta
    gnn_full, rule_full = model_scores
    rows: list[PatternBreakdownRow] = []
    for ptype in PATTERN_TYPES:
        p_cids = [cid for cid, pt in c_types.items() if pt == ptype]
        if not p_cids:
            continue
        p_groups = [pos_groups[cid] for cid in p_cids]
        matched_n = min(len(neg_groups), max(5, len(p_groups) * 5))
        matched_negs = neg_groups[:matched_n]
        gnn_pr, _ = _score_circuit_groups(gnn_full, p_groups, matched_negs)
        rule_pr, _ = _score_circuit_groups(rule_full, p_groups, matched_negs)
        med_edges = float(np.median([len(g) for g in p_groups]))
        mean_score = float(np.mean([float(gnn_full[g].mean()) for g in p_groups]))
        rows.append(
            PatternBreakdownRow(
                pattern_type=ptype,
                test_circuit_count=len(p_cids),
                median_edges=med_edges,
                gnn_circuit_pr_auc=round(gnn_pr, 4),
                rule_circuit_pr_auc=round(rule_pr, 4),
                gnn_mean_score=round(mean_score, 4),
            )
        )
    return tuple(rows)


def evaluate_aml_models(
    graph: TemporalGraphBundle,
    predictions: tuple[ModelPredictions, ...],
    recall_target: float = 0.65,
) -> EvaluationReport:
    """Evaluate edge PR-AUC, complete circuit PR-AUC, and false-alert reduction.

    Inputs:
        graph: Immutable ``TemporalGraphBundle``.
        predictions: Ordered tuple of ``ModelPredictions`` starting with rule baseline.
        recall_target: Matched edge recall level for false-alert reduction comparison.

    Returns:
        Frozen ``EvaluationReport`` with ablation rows, pattern metrics, and cases.
    """
    y_dense = graph.edge_label[graph.test_dense_mask]
    y_full = graph.edge_label[graph.test_full_mask]
    pos_map, c_types = _collect_test_positive_circuits(graph)
    pos_groups = list(pos_map.values())
    neg_groups = _sample_matched_negative_subgraphs(graph, [len(g) for g in pos_groups])

    test_offset_full = np.flatnonzero(graph.test_full_mask)
    baseline_fp, _, _, _ = _compute_operating_metrics(
        y_dense, predictions[0].test_dense_scores, recall_target
    )

    ablation_rows: list[AblationMetricRow] = []
    full_score_map: dict[str, np.ndarray] = {}
    for pred in predictions:
        full_arr = np.zeros(len(graph.edge_src), dtype=np.float32)
        full_arr[test_offset_full] = pred.test_full_scores
        full_score_map[pred.model_name] = full_arr

        edge_pr_dense, edge_roc_dense = _safe_binary_metrics(y_dense, pred.test_dense_scores)
        edge_pr_full, _ = _safe_binary_metrics(y_full, pred.test_full_scores)
        c_pr_max, c_pr_mean = _score_circuit_groups(full_arr, pos_groups, neg_groups)

        fp, prec, rec, fpr = _compute_operating_metrics(y_dense, pred.test_dense_scores, recall_target)
        far_pct = 100.0 * (baseline_fp - fp) / max(baseline_fp, 1)
        ablation_rows.append(
            AblationMetricRow(
                model_name=pred.model_name,
                edge_pr_auc_dense=round(edge_pr_dense, 4),
                edge_roc_auc_dense=round(edge_roc_dense, 4),
                edge_pr_auc_full=round(edge_pr_full, 4),
                circuit_pr_auc_max=round(c_pr_max, 4),
                circuit_pr_auc_mean=round(c_pr_mean, 4),
                false_alert_reduction_pct=round(far_pct, 2),
                precision_at_matched_recall=round(prec, 4),
                matched_recall=round(rec, 4),
                fpr_at_matched_recall=round(fpr, 4),
                train_seconds=pred.train_seconds,
            )
        )

    gnn_full = full_score_map[predictions[-1].model_name]
    rule_full = full_score_map[predictions[0].model_name]
    pattern_rows = _build_pattern_breakdown((pos_map, c_types), neg_groups, (gnn_full, rule_full))
    cases = extract_suspicious_subgraph_cases(graph, gnn_full)

    return EvaluationReport(
        ablation_rows=tuple(ablation_rows),
        pattern_rows=pattern_rows,
        subgraph_cases=cases,
        matched_recall_target=recall_target,
        test_complete_circuits=len(pos_groups),
        test_matched_neg_subgraphs=len(neg_groups),
        leakage_check_passed=is_leak_free_temporal_graph(graph),
    )
