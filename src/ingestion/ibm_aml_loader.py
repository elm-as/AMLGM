"""Kaggle HI-Small AML dataset acquisition, schema validation, and circuit-preserving sampling."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from src.core.aml_config import (
    KAGGLE_DATASET_SLUG,
    KAGGLE_EXECUTABLE,
    RAW_TRANS_COLUMNS,
    USD_FX_RATES,
    AmlPathConfig,
    AmlPipelineConfig,
)
from src.core.aml_contracts import AmlDataError, DatasetAuditSummary, RawTransactionBundle
from src.ingestion.pattern_circuit_parser import attach_circuit_labels, parse_patterns_file

REQUIRED_FILES: tuple[str, ...] = (
    "HI-Small_Patterns.txt",
    "HI-Small_accounts.csv",
    "HI-Small_Trans.csv",
)


def _download_single_kaggle_file(filename: str, paths: AmlPathConfig) -> None:
    """Download one raw file from Kaggle using targeted -f flag."""
    env = os.environ.copy()
    if paths.kaggle_config_dir.exists():
        env["KAGGLE_CONFIG_DIR"] = str(paths.kaggle_config_dir)
    cmd = [
        KAGGLE_EXECUTABLE,
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET_SLUG,
        "-f",
        filename,
        "-p",
        str(paths.raw_dir),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AmlDataError(f"Kaggle download failed for {filename}: {proc.stderr.strip()}")


def ensure_hi_small_files(paths: AmlPathConfig) -> None:
    """Ensure HI-Small_Trans.csv, HI-Small_Patterns.txt, and HI-Small_accounts.csv exist locally.

    Inputs:
        paths: Frozen filesystem configuration.
    """
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_FILES:
        target = paths.raw_dir / filename
        if target.exists() and target.stat().st_size > 0:
            continue
        _download_single_kaggle_file(filename, paths)
        if not target.exists() or target.stat().st_size == 0:
            raise AmlDataError(f"Expected file missing after Kaggle download: {target}")


def _build_account_directory(accounts_path: Path) -> tuple[dict[tuple[int, str], int], int, int]:
    """Load HI-Small_accounts.csv keyed strictly by composite (bank_id, account_number)."""
    acc_df = pd.read_csv(
        accounts_path,
        usecols=["Bank ID", "Account Number"],
        dtype={"Bank ID": "int32", "Account Number": "string"},
    )
    total_accounts = int(len(acc_df))
    collisions = int(total_accounts - acc_df["Account Number"].nunique())
    keys = zip(acc_df["Bank ID"].tolist(), acc_df["Account Number"].str.strip().tolist())
    node_map: dict[tuple[int, str], int] = {
        (int(bank_id), str(acc_num)): idx for idx, (bank_id, acc_num) in enumerate(keys)
    }
    return node_map, total_accounts, collisions


def _map_transaction_endpoints(
    df: pd.DataFrame,
    node_map: dict[tuple[int, str], int],
) -> tuple[np.ndarray, np.ndarray]:
    """Map composite (bank_id, account_number) endpoints to deterministic int32 node IDs."""
    local_map = dict(node_map)
    next_id = len(local_map)
    src_ids = np.empty(len(df), dtype=np.int32)
    dst_ids = np.empty(len(df), dtype=np.int32)
    src_pairs = zip(df["from_bank"].tolist(), df["from_account"].tolist())
    dst_pairs = zip(df["to_bank"].tolist(), df["to_account"].tolist())
    for idx, (f_pair, t_pair) in enumerate(zip(src_pairs, dst_pairs)):
        f_key = (int(f_pair[0]), str(f_pair[1]))
        if f_key not in local_map:
            local_map[f_key] = next_id
            next_id += 1
        t_key = (int(t_pair[0]), str(t_pair[1]))
        if t_key not in local_map:
            local_map[t_key] = next_id
            next_id += 1
        src_ids[idx] = local_map[f_key]
        dst_ids[idx] = local_map[t_key]
    return src_ids, dst_ids


def _select_incident_background(
    bg_df: pd.DataFrame,
    launder_nodes: set[int],
    max_per_node: int,
) -> np.ndarray:
    """Select deterministic 1-hop background edges incident to laundering nodes with hub cap."""
    src_vals = bg_df["src_id"].to_numpy()
    dst_vals = bg_df["dst_id"].to_numpy()
    counts: dict[int, int] = {}
    keep_indices: list[int] = []
    for pos, (u, v) in enumerate(zip(src_vals.tolist(), dst_vals.tolist())):
        touch_u = u in launder_nodes and counts.get(u, 0) < max_per_node
        touch_v = v in launder_nodes and counts.get(v, 0) < max_per_node
        if not (touch_u or touch_v):
            continue
        keep_indices.append(pos)
        if touch_u:
            counts[u] = counts.get(u, 0) + 1
        if touch_v:
            counts[v] = counts.get(v, 0) + 1
    return np.asarray(keep_indices, dtype=np.int64)


def _sample_background_subset(
    bg_df: pd.DataFrame,
    launder_nodes: set[int],
    config: AmlPipelineConfig,
) -> pd.DataFrame:
    """Sample deterministic 1-hop + active background subgraph preserving graph density."""
    sampling = config.sampling
    n_accounts = sampling.smoke_bg_accounts if config.fast_smoke else sampling.target_bg_accounts
    max_edges = sampling.smoke_max_bg_edges if config.fast_smoke else sampling.max_bg_edges
    rng = np.random.default_rng(sampling.seed)

    inc_pos = _select_incident_background(bg_df, launder_nodes, sampling.max_incident_bg_per_node)
    inc_nodes = np.unique(
        np.concatenate([bg_df["src_id"].to_numpy()[inc_pos], bg_df["dst_id"].to_numpy()[inc_pos]])
    ) if len(inc_pos) > 0 else np.empty(0, dtype=np.int32)
    all_nodes = np.unique(np.concatenate([bg_df["src_id"].to_numpy(), bg_df["dst_id"].to_numpy()]))
    non_launder = all_nodes[~np.isin(all_nodes, list(launder_nodes))]
    pick_n = min(n_accounts, len(non_launder))
    chosen_bg = rng.choice(non_launder, size=pick_n, replace=False)
    allowed_nodes = np.unique(
        np.concatenate([chosen_bg, inc_nodes, np.fromiter(launder_nodes, dtype=np.int32)])
    )

    # Induce a closed subgraph over allowed_nodes so 1-hop neighbors also retain their own context edges.
    in_sub = np.isin(bg_df["src_id"].to_numpy(), allowed_nodes) & np.isin(
        bg_df["dst_id"].to_numpy(), allowed_nodes
    )
    combined_pos = np.flatnonzero(in_sub)
    if len(combined_pos) > max_edges:
        chosen = rng.choice(combined_pos, size=max_edges, replace=False)
        combined_pos = np.sort(chosen)
    return bg_df.iloc[combined_pos].copy()


def _compact_node_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Re-index node IDs in the sampled subgraph into contiguous 0..M-1 integers."""
    out = df.copy()
    unique_nodes = np.unique(np.concatenate([out["src_id"].to_numpy(), out["dst_id"].to_numpy()]))
    out["src_id"] = np.searchsorted(unique_nodes, out["src_id"].to_numpy()).astype(np.int32)
    out["dst_id"] = np.searchsorted(unique_nodes, out["dst_id"].to_numpy()).astype(np.int32)
    return out, int(len(unique_nodes))


def load_and_sample_aml_data(config: AmlPipelineConfig) -> RawTransactionBundle:
    """Load HI-Small CSV/Patterns, resolve composite nodes, and sample circuit-preserving graph.

    Inputs:
        config: Master frozen ``AmlPipelineConfig``.

    Returns:
        ``RawTransactionBundle`` containing all laundering circuits plus sampled background edges.
    """
    ensure_hi_small_files(config.paths)
    node_map, total_accounts, collisions = _build_account_directory(config.paths.accounts_csv_path)
    circuits, edge_lookup = parse_patterns_file(
        config.paths.patterns_txt_path, config.split.origin_ts
    )

    df = pd.read_csv(
        config.paths.trans_csv_path,
        header=0,
        names=list(RAW_TRANS_COLUMNS),
        dtype={
            "from_bank": "int32",
            "from_account": "string",
            "to_bank": "int32",
            "to_account": "string",
            "amount_received": "float64",
            "receiving_currency": "string",
            "amount_paid": "float64",
            "payment_currency": "string",
            "payment_format": "string",
            "is_laundering": "int8",
        },
    )
    df["from_account"] = df["from_account"].str.strip()
    df["to_account"] = df["to_account"].str.strip()
    cross_cur_mask = df["receiving_currency"] != df["payment_currency"]
    cross_currency_total = int(cross_cur_mask.sum())
    cross_currency_laundering = int((cross_cur_mask & (df["is_laundering"] == 1)).sum())

    src_ids, dst_ids = _map_transaction_endpoints(df, node_map)
    df["src_id"] = src_ids
    df["dst_id"] = dst_ids
    origin_dt = pd.Timestamp(config.split.origin_ts)
    ts_series = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    df["ts_min"] = ((ts_series - origin_dt).dt.total_seconds() // 60).astype(np.int32)
    fx_series = df["payment_currency"].astype(str).map(lambda c: USD_FX_RATES.get(c, 1.0))
    df["usd_amount"] = (df["amount_paid"] * fx_series.to_numpy(dtype=np.float64)).astype(np.float64)

    launder_raw = df[df["is_laundering"] == 1]
    launder_df, matched_edges = attach_circuit_labels(launder_raw, edge_lookup)
    launder_nodes = set(launder_df["src_id"].tolist()) | set(launder_df["dst_id"].tolist())

    bg_raw = df[df["is_laundering"] == 0]
    bg_sampled = _sample_background_subset(bg_raw, launder_nodes, config)
    bg_sampled["circuit_id"] = np.int32(-1)
    bg_sampled["pattern_type"] = "NONE"

    combined = pd.concat([launder_df, bg_sampled], ignore_index=True)
    combined = combined.sort_values(["ts_min", "is_laundering", "src_id", "dst_id"], kind="mergesort")
    combined = combined.reset_index(drop=True)
    compacted, sampled_nodes = _compact_node_ids(combined)

    audit = DatasetAuditSummary(
        total_raw_rows=int(len(df)),
        total_raw_laundering=int(len(launder_raw)),
        total_accounts=total_accounts,
        cross_bank_collisions=collisions,
        cross_currency_total=cross_currency_total,
        cross_currency_laundering=cross_currency_laundering,
        total_circuits=len(circuits),
        matched_pattern_edges=matched_edges,
        sampled_nodes=sampled_nodes,
        sampled_edges=int(len(compacted)),
        sampled_laundering_edges=int(len(launder_df)),
    )
    return RawTransactionBundle(
        transactions=compacted,
        circuits=circuits,
        node_count=sampled_nodes,
        audit=audit,
    )
