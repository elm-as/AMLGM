"""End-to-end CLI orchestrator for AMLGM: Anti-Money Laundering Graph & Motif Intelligence."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch  # Import torch first on Windows CPU environments before scientific libraries.

from src.core.aml_config import AmlPipelineConfig
from src.core.aml_contracts import AmlVisualizationPayload
from src.evaluation.circuit_metrics import evaluate_aml_models
from src.features.aml_motif_extractor import extract_causal_aml_motifs
from src.features.temporal_graph_builder import build_temporal_graph
from src.ingestion.ibm_aml_loader import load_and_sample_aml_data
from src.modeling.ablation_trainer import run_ablation_suite
from src.visualization.aml_plotly_dashboard import generate_aml_dashboard
from src.visualization.aml_static_figures import FIGURE_FILES, render_amlgm_figures


def _build_results_dictionary(payload: AmlVisualizationPayload, config: AmlPipelineConfig) -> dict:
    """Serialize domain audit, split bounds, ablation KPIs, and pattern metrics to JSON."""
    graph = payload.graph
    eval_rep = payload.evaluation
    rule_row = eval_rep.ablation_rows[0]
    best_row = max(
        eval_rep.ablation_rows,
        key=lambda r: (r.circuit_pr_auc_mean, r.edge_pr_auc_dense),
    )
    gnn_row = eval_rep.ablation_rows[-1]
    return {
        "project": "AMLGM",
        "dataset": {
            "source": "IBM Transactions for Anti-Money Laundering (HI-Small)",
            **asdict(payload.audit),
        },
        "temporal_split": {
            "val_cut_ts": config.split.val_cut_ts,
            "t_cut_ts": config.split.t_cut_ts,
            "dense_end_ts": config.split.dense_end_ts,
            "train_edges": int(graph.train_mask.sum()),
            "val_edges": int(graph.val_mask.sum()),
            "test_dense_edges": int(graph.test_dense_mask.sum()),
            "test_full_edges": int(graph.test_full_mask.sum()),
            "test_dense_laundering": int(graph.edge_label[graph.test_dense_mask].sum()),
            "test_full_laundering": int(graph.edge_label[graph.test_full_mask].sum()),
            "test_complete_circuits": eval_rep.test_complete_circuits,
            "test_matched_neg_subgraphs": eval_rep.test_matched_neg_subgraphs,
            "leakage_check_passed": eval_rep.leakage_check_passed,
        },
        "primary_kpis": {
            "best_model": best_row.model_name,
            "edge_pr_auc_dense": best_row.edge_pr_auc_dense,
            "edge_roc_auc_dense": best_row.edge_roc_auc_dense,
            "edge_pr_auc_full": best_row.edge_pr_auc_full,
            "circuit_pr_auc_max": best_row.circuit_pr_auc_max,
            "circuit_pr_auc_mean": best_row.circuit_pr_auc_mean,
            "gnn_circuit_pr_auc_mean": gnn_row.circuit_pr_auc_mean,
            "rule_circuit_pr_auc_max": rule_row.circuit_pr_auc_max,
            "false_alert_reduction_pct": best_row.false_alert_reduction_pct,
            "matched_recall_target": eval_rep.matched_recall_target,
            "best_precision_at_matched_recall": best_row.precision_at_matched_recall,
            "gnn_precision_at_matched_recall": gnn_row.precision_at_matched_recall,
            "rule_precision_at_matched_recall": rule_row.precision_at_matched_recall,
        },
        "ablation_benchmark": [asdict(row) for row in eval_rep.ablation_rows],
        "pattern_breakdown": [asdict(row) for row in eval_rep.pattern_rows],
        "hyperparameters": asdict(config.hyperparams),
        "torch_version": torch.__version__,
        "figures": list(FIGURE_FILES),
    }


def _apply_smoke_overrides(config: AmlPipelineConfig) -> AmlPipelineConfig:
    """Apply lightweight sampling and epoch overrides for --fast-smoke runs."""
    fast_hp = replace(config.hyperparams, epochs=config.hyperparams.smoke_epochs)
    return replace(config, hyperparams=fast_hp, fast_smoke=True)


def execute_amlgm_pipeline(config: AmlPipelineConfig) -> dict:
    """Run all six AMLGM pipeline stages and export JSON, PNG, and HTML artifacts.

    Inputs:
        config: Master frozen ``AmlPipelineConfig``.

    Returns:
        Serialized results summary written to ``artifacts/results.json``.
    """
    print("[1/6] Acquiring HI-Small dataset, resolving composite nodes, and parsing circuits...")
    raw_bundle = load_and_sample_aml_data(config)

    print("[2/6] Building chronological temporal graph & strictly causal AML motif matrix...")
    graph = build_temporal_graph(raw_bundle.transactions, config.split, raw_bundle.node_count)
    motifs = extract_causal_aml_motifs(graph, config.split)

    print("[3/6] Training 4-tier ablation (Rule Baseline -> Raw MLP -> Motif MLP -> GraphSAGE)...")
    predictions = run_ablation_suite(graph, motifs, config)

    print("[4/6] Evaluating edge PR-AUC, complete-circuit PR-AUC & false-alert reduction...")
    eval_report = evaluate_aml_models(graph, predictions, recall_target=0.65)

    print("[5/6] Rendering 300 DPI PNGs and interactive Plotly subgraph explorer...")
    payload = AmlVisualizationPayload(
        audit=raw_bundle.audit,
        graph=graph,
        motifs=motifs,
        predictions=predictions,
        evaluation=eval_report,
    )
    render_amlgm_figures(payload, config.theme, config.paths.images_dir)
    generate_aml_dashboard(
        payload,
        config.theme,
        (config.paths.dashboard_html_path, config.paths.subgraphs_html_path),
    )

    print("[6/6] Serializing artifacts/results.json...")
    results_dict = _build_results_dictionary(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(
        json.dumps(results_dict, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return results_dict


def main() -> None:
    """Parse CLI arguments and run the AMLGM pipeline end-to-end."""
    parser = argparse.ArgumentParser(description="AMLGM: Anti-Money Laundering Graph & Motif Intelligence")
    parser.add_argument("--fast-smoke", action="store_true", help="Run reduced sampling and epoch budget.")
    args = parser.parse_args()
    config = AmlPipelineConfig.create_default(Path(__file__).resolve().parent)
    if args.fast_smoke:
        config = _apply_smoke_overrides(config)
    summary = execute_amlgm_pipeline(config)
    kpis = summary["primary_kpis"]
    print(
        f"Completed AMLGM | Best={kpis['best_model']} | Edge PR-AUC={kpis['edge_pr_auc_dense']:.4f} "
        f"| Circuit PR-AUC(max)={kpis['circuit_pr_auc_max']:.4f} "
        f"| False-Alert Reduction={kpis['false_alert_reduction_pct']:+.1f}%"
    )


if __name__ == "__main__":
    main()
