"""PyTorch Edge-MLP ablation models and unified 4-tier ablation runner."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from src.core.aml_config import AmlPipelineConfig, GnnHyperparamsConfig
from src.core.aml_contracts import ModelPredictions, MotifFeatureMatrix, TemporalGraphBundle
from src.modeling.edge_graphsage_model import train_directed_graphsage
from src.modeling.threshold_rule_baseline import run_threshold_rule_baseline


class EdgeClassifierMlp(nn.Module):
    """Regularized 2-hidden-layer PyTorch Edge MLP for ablation comparisons."""

    def __init__(self, in_dim: int, hp: GnnHyperparamsConfig) -> None:
        super().__init__()
        hidden_dim, dropout = hp.hidden_dim, hp.dropout
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Compute raw laundering logits for edge feature rows."""
        return self.net(features).squeeze(-1)


def _compute_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact average precision for validation early stopping."""
    if y_true.sum() == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    sorted_y = y_true[order]
    tp = np.cumsum(sorted_y)
    precision = tp / np.arange(1, len(sorted_y) + 1)
    return float((precision * sorted_y).sum() / sorted_y.sum())


def _predict_in_chunks(model: EdgeClassifierMlp, x_tensor: torch.Tensor) -> np.ndarray:
    """Predict calibrated sigmoid scores without excessive peak tensor memory."""
    model.eval()
    outputs: list[np.ndarray] = []
    chunk = 65536
    with torch.no_grad():
        for start in range(0, x_tensor.size(0), chunk):
            probs = torch.sigmoid(model(x_tensor[start : start + chunk])).cpu().numpy()
            outputs.append(probs)
    return np.concatenate(outputs).astype(np.float32)


def train_edge_mlp(
    graph: TemporalGraphBundle,
    feature_matrix: np.ndarray,
    model_spec: tuple[str, GnnHyperparamsConfig],
) -> ModelPredictions:
    """Train a PyTorch Edge MLP on strictly pre-cut fit edges with val early stopping.

    Inputs:
        graph: Immutable ``TemporalGraphBundle``.
        feature_matrix: Edge feature matrix aligned with ``graph``.
        model_spec: Tuple of ``(model_name, GnnHyperparamsConfig)``.

    Returns:
        ``ModelPredictions`` across validation, dense test, and full test windows.
    """
    model_name, hp = model_spec
    t0 = time.perf_counter()
    torch.manual_seed(hp.seed)

    fit_mask = graph.edge_ts_min < graph.t_val_min
    mean = feature_matrix[fit_mask].mean(axis=0, keepdims=True)
    std = np.maximum(feature_matrix[fit_mask].std(axis=0, keepdims=True), 1e-4)
    x_all = torch.from_numpy(((feature_matrix - mean) / std).astype(np.float32))
    x_fit = x_all[fit_mask]
    y_fit = torch.from_numpy(graph.edge_label[fit_mask].astype(np.float32))

    pos_n = max(1.0, float(graph.edge_label[fit_mask].sum()))
    pos_w = min(hp.pos_weight_cap, (float(fit_mask.sum()) - pos_n) / pos_n)
    model = EdgeClassifierMlp(feature_matrix.shape[1], hp)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp.learning_rate, weight_decay=hp.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32))

    best_ap = -1.0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, hp.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(x_fit), y_fit)
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0 or epoch == hp.epochs:
            val_probs = _predict_in_chunks(model, x_all[graph.val_mask])
            val_ap = _compute_average_precision(graph.edge_label[graph.val_mask], val_probs)
            if val_ap >= best_ap:
                best_ap = val_ap
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    all_probs = _predict_in_chunks(model, x_all)
    elapsed = time.perf_counter() - t0
    return ModelPredictions(
        model_name=model_name,
        val_scores=all_probs[graph.val_mask],
        test_dense_scores=all_probs[graph.test_dense_mask],
        test_full_scores=all_probs[graph.test_full_mask],
        train_seconds=round(elapsed, 4),
    )


def run_ablation_suite(
    graph: TemporalGraphBundle,
    motifs: MotifFeatureMatrix,
    config: AmlPipelineConfig,
) -> tuple[ModelPredictions, ...]:
    """Run all four AMLGM ablation tiers on identical leak-free temporal splits.

    Inputs:
        graph: Chronological ``TemporalGraphBundle``.
        motifs: Causal ``MotifFeatureMatrix``.
        config: Master ``AmlPipelineConfig``.

    Returns:
        Ordered tuple of ``ModelPredictions`` from baseline to GraphSAGE.
    """
    hp = config.hyperparams
    rule_pred = run_threshold_rule_baseline(graph, motifs, config.rules)
    raw_pred = train_edge_mlp(graph, motifs.raw_matrix, ("Raw Edge MLP", hp))
    motif_pred = train_edge_mlp(graph, motifs.combined_matrix, ("Topological Motif MLP", hp))
    gnn_pred = train_directed_graphsage(graph, motifs, hp)
    return (rule_pred, raw_pred, motif_pred, gnn_pred)
