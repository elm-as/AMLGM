"""Pure PyTorch CPU Directed Bidirectional GraphSAGE and Edge-MLP models."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from src.core.aml_config import GnnHyperparamsConfig
from src.core.aml_contracts import AmlDataError, ModelPredictions, MotifFeatureMatrix, TemporalGraphBundle

NODE_STAT_DIM = 6


class DirectedSageLayer(nn.Module):
    """Bidirectional directed GraphSAGE layer with mean aggregation and residual projection."""

    def __init__(self, dims: tuple[int, int], dropout: float) -> None:
        super().__init__()
        in_dim, out_dim = dims
        self.self_proj = nn.Linear(in_dim, out_dim)
        self.in_proj = nn.Linear(in_dim, out_dim)
        self.out_proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate incoming and outgoing neighbor representations over directed edges."""
        n_nodes = node_x.size(0)
        if edge_index.numel() == 0:
            out = self.self_proj(node_x)
            return self.drop(self.act(self.norm(out)))

        src = edge_index[0]
        dst = edge_index[1]
        in_agg = torch.zeros_like(node_x)
        out_agg = torch.zeros_like(node_x)
        in_deg = torch.ones((n_nodes, 1), dtype=node_x.dtype, device=node_x.device)
        out_deg = torch.ones((n_nodes, 1), dtype=node_x.dtype, device=node_x.device)

        in_agg.index_add_(0, dst, node_x[src])
        out_agg.index_add_(0, src, node_x[dst])
        ones = torch.ones((src.size(0), 1), dtype=node_x.dtype, device=node_x.device)
        in_deg.index_add_(0, dst, ones)
        out_deg.index_add_(0, src, ones)

        combined = self.self_proj(node_x) + self.in_proj(in_agg / in_deg) + self.out_proj(out_agg / out_deg)
        return self.drop(self.act(self.norm(combined)))


class DirectedEdgeGraphSage(nn.Module):
    """2-layer Directed Bidirectional GraphSAGE coupled with an edge-motif classifier head."""

    def __init__(self, node_dim: int, model_dims: tuple[int, int]) -> None:
        super().__init__()
        edge_dim, hidden_dim = model_dims
        self.node_stem = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU())
        self.sage_one = DirectedSageLayer((hidden_dim, hidden_dim), dropout=0.20)
        self.sage_two = DirectedSageLayer((hidden_dim, hidden_dim), dropout=0.20)
        head_in = 4 * hidden_dim + edge_dim
        self.edge_head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, 1),
        )
        self.edge_skip = nn.Linear(edge_dim, 1)

    def encode_nodes(self, node_x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute inductive 2-hop node embeddings on a causal directed graph snapshot."""
        h0 = self.node_stem(node_x)
        h1 = h0 + self.sage_one(h0, edge_index)
        return h1 + self.sage_two(h1, edge_index)

    def score_edges(
        self,
        node_emb: torch.Tensor,
        edge_inputs: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Predict edge laundering logits from endpoint embeddings and edge/motif features."""
        edge_pairs, edge_feats = edge_inputs
        h_src = node_emb[edge_pairs[0]]
        h_dst = node_emb[edge_pairs[1]]
        pair_repr = torch.cat([h_src, h_dst, torch.abs(h_src - h_dst), h_src * h_dst, edge_feats], dim=1)
        return self.edge_head(pair_repr).squeeze(-1) + self.edge_skip(edge_feats).squeeze(-1)


def _compute_causal_node_stats(
    graph: TemporalGraphBundle,
    motifs: MotifFeatureMatrix,
    hist_mask: np.ndarray,
) -> torch.Tensor:
    """Build strictly causal 6-dim inductive node statistics from edges prior to bucket."""
    stats = np.zeros((graph.node_count, NODE_STAT_DIM), dtype=np.float32)
    if not np.any(hist_mask):
        return torch.from_numpy(stats)
    src = graph.edge_src[hist_mask]
    dst = graph.edge_dst[hist_mask]
    log_usd = np.log1p(np.maximum(graph.edge_usd[hist_mask], 0.0)).astype(np.float32)
    smurf_flag = motifs.motif_matrix[hist_mask, 0].astype(np.float32)

    out_cnt = np.bincount(src, minlength=graph.node_count).astype(np.float32)
    in_cnt = np.bincount(dst, minlength=graph.node_count).astype(np.float32)
    out_usd = np.bincount(src, weights=log_usd, minlength=graph.node_count).astype(np.float32)
    in_usd = np.bincount(dst, weights=log_usd, minlength=graph.node_count).astype(np.float32)
    smurf_cnt = np.bincount(src, weights=smurf_flag, minlength=graph.node_count).astype(np.float32)

    stats[:, 0] = np.log1p(out_cnt)
    stats[:, 1] = np.log1p(in_cnt)
    stats[:, 2] = out_usd / np.maximum(out_cnt, 1.0)
    stats[:, 3] = in_usd / np.maximum(in_cnt, 1.0)
    stats[:, 4] = smurf_cnt / np.maximum(out_cnt, 1.0)
    stats[:, 5] = (out_cnt - in_cnt) / (out_cnt + in_cnt + 1.0)
    return torch.from_numpy(stats)


def _build_snapshot_buckets(
    graph: TemporalGraphBundle,
    motifs: MotifFeatureMatrix,
    bucket_min: int,
) -> list[tuple[np.ndarray, torch.Tensor, torch.Tensor]]:
    """Precompute causal snapshot edges and node stats for each time bucket."""
    buckets: list[tuple[np.ndarray, torch.Tensor, torch.Tensor]] = []
    if len(graph.edge_ts_min) == 0:
        return buckets
    min_ts = min(0, int(graph.edge_ts_min.min()))
    max_ts = int(graph.edge_ts_min.max())
    for b_start in range(min_ts, max_ts + 1, bucket_min):
        b_end = b_start + bucket_min
        target_idx = np.flatnonzero((graph.edge_ts_min >= b_start) & (graph.edge_ts_min < b_end))
        if len(target_idx) == 0:
            continue
        hist_mask = graph.edge_ts_min < b_start
        hist_src = graph.edge_src[hist_mask]
        hist_dst = graph.edge_dst[hist_mask]
        edge_idx = (
            torch.from_numpy(np.vstack([hist_src, hist_dst]).astype(np.int64))
            if len(hist_src) > 0
            else torch.empty((2, 0), dtype=torch.int64)
        )
        node_x = _compute_causal_node_stats(graph, motifs, hist_mask)
        buckets.append((target_idx, edge_idx, node_x))
    return buckets


def _evaluate_buckets(
    model: DirectedEdgeGraphSage,
    buckets: list[tuple[np.ndarray, torch.Tensor, torch.Tensor]],
    eval_inputs: tuple[TemporalGraphBundle, torch.Tensor],
) -> np.ndarray:
    """Score all edges causally using strictly prior snapshot graphs."""
    graph, scaled_feats = eval_inputs
    scores = np.zeros(len(graph.edge_src), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for target_idx, hist_edges, node_x in buckets:
            node_emb = model.encode_nodes(node_x, hist_edges)
            pairs = torch.from_numpy(
                np.vstack([graph.edge_src[target_idx], graph.edge_dst[target_idx]]).astype(np.int64)
            )
            logits = model.score_edges(node_emb, (pairs, scaled_feats[target_idx]))
            scores[target_idx] = torch.sigmoid(logits).cpu().numpy()
    return scores


def _compute_fast_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute average precision without importing sklearn in inner loop."""
    if y_true.sum() == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    sorted_y = y_true[order]
    tp = np.cumsum(sorted_y)
    precision = tp / np.arange(1, len(sorted_y) + 1)
    return float((precision * sorted_y).sum() / sorted_y.sum())


def _train_one_epoch(
    model: DirectedEdgeGraphSage,
    train_context: tuple[list[tuple[np.ndarray, torch.Tensor, torch.Tensor]], TemporalGraphBundle],
    tensors: tuple[torch.Tensor, torch.Tensor, torch.optim.Optimizer, nn.Module],
) -> None:
    """Run one causal-snapshot training epoch with per-bucket gradient accumulation."""
    fit_buckets, graph = train_context
    scaled_feats, labels_t, optimizer, loss_fn = tensors
    total_edges = sum(len(b[0]) for b in fit_buckets)
    if total_edges == 0:
        return
    model.train()
    optimizer.zero_grad()
    for target_idx, hist_edges, node_x in fit_buckets:
        node_emb = model.encode_nodes(node_x, hist_edges)
        pairs = torch.from_numpy(
            np.vstack([graph.edge_src[target_idx], graph.edge_dst[target_idx]]).astype(np.int64)
        )
        logits = model.score_edges(node_emb, (pairs, scaled_feats[target_idx]))
        weight = float(len(target_idx)) / float(total_edges)
        (loss_fn(logits, labels_t[target_idx]) * weight).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    optimizer.step()


def train_directed_graphsage(
    graph: TemporalGraphBundle,
    motifs: MotifFeatureMatrix,
    hp: GnnHyperparamsConfig,
) -> ModelPredictions:
    """Train causal-snapshot Directed Bidirectional GraphSAGE + Edge-Motif head on CPU.

    Inputs:
        graph: Immutable ``TemporalGraphBundle``.
        motifs: Causal ``MotifFeatureMatrix``.
        hp: Frozen ``GnnHyperparamsConfig`` hyperparameters.

    Returns:
        ``ModelPredictions`` on validation, dense test, and full test windows.
    """
    t0 = time.perf_counter()
    if len(graph.edge_src) == 0:
        raise AmlDataError("Cannot train GraphSAGE on an empty temporal graph.")
    torch.manual_seed(hp.seed)
    np.random.seed(hp.seed)

    fit_mask = graph.edge_ts_min < graph.t_val_min
    if not np.any(fit_mask):
        raise AmlDataError("Cannot train GraphSAGE: no training edges precede t_val_min.")
    feats = motifs.combined_matrix
    mean = feats[fit_mask].mean(axis=0, keepdims=True)
    std = np.maximum(feats[fit_mask].std(axis=0, keepdims=True), 1e-4)
    scaled_feats = torch.from_numpy(((feats - mean) / std).astype(np.float32))
    labels_t = torch.from_numpy(graph.edge_label.astype(np.float32))

    bucket_min = hp.snapshot_bucket_hours * 60
    all_buckets = _build_snapshot_buckets(graph, motifs, bucket_min)
    fit_buckets = [b for b in all_buckets if int(graph.edge_ts_min[b[0][0]]) < graph.t_val_min]
    val_buckets = [
        b
        for b in all_buckets
        if graph.t_val_min <= int(graph.edge_ts_min[b[0][0]]) < graph.t_cut_min
    ]

    pos_n = max(1.0, float(graph.edge_label[fit_mask].sum()))
    neg_n = float(fit_mask.sum()) - pos_n
    pos_w = min(hp.pos_weight_cap, neg_n / pos_n)

    model = DirectedEdgeGraphSage(NODE_STAT_DIM, (feats.shape[1], hp.hidden_dim))
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp.learning_rate, weight_decay=hp.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32))

    best_val_ap = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, hp.epochs + 1):
        _train_one_epoch(model, (fit_buckets, graph), (scaled_feats, labels_t, optimizer, loss_fn))
        if epoch % 5 == 0 or epoch == hp.epochs:
            val_preds = _evaluate_buckets(model, val_buckets, (graph, scaled_feats))
            val_ap = _compute_fast_pr_auc(graph.edge_label[graph.val_mask], val_preds[graph.val_mask])
            if val_ap >= best_val_ap:
                best_val_ap = val_ap
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    all_scores = _evaluate_buckets(model, all_buckets, (graph, scaled_feats))
    elapsed = time.perf_counter() - t0
    return ModelPredictions(
        model_name="Directed GraphSAGE + Motifs",
        val_scores=all_scores[graph.val_mask],
        test_dense_scores=all_scores[graph.test_dense_mask],
        test_full_scores=all_scores[graph.test_full_mask],
        train_seconds=round(elapsed, 4),
    )
