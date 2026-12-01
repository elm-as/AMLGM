"""Parser for HI-Small_Patterns.txt laundering circuit blocks."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.core.aml_config import resolve_fx_rate
from src.core.aml_contracts import AmlDataError, LaunderingCircuit


@dataclass
class _ParserAccumulator:
    """Mutable internal state while streaming pattern blocks."""

    origin_dt: datetime
    circuits: list[LaunderingCircuit]
    edge_lookup: dict[tuple[object, ...], list[tuple[int, str]]]
    active_cid: int = -1
    active_type: str = "NONE"
    active_edges: int = 0
    active_tmin: int = 10**9
    active_tmax: int = -1
    active_usd: float = 0.0


def _to_epoch_minutes(ts_text: str, origin_dt: datetime) -> int:
    """Convert YYYY/MM/DD HH:MM string to integer minutes since origin."""
    dt = datetime.strptime(ts_text.strip(), "%Y/%m/%d %H:%M")
    return int((dt - origin_dt).total_seconds() // 60)


def _extract_pattern_type(header_line: str) -> str:
    """Extract canonical pattern label from BEGIN LAUNDERING ATTEMPT line."""
    suffix = header_line.split("BEGIN LAUNDERING ATTEMPT -", maxsplit=1)[1].strip()
    return suffix.split(":", maxsplit=1)[0].strip()


def _finalize_active_circuit(state: _ParserAccumulator) -> None:
    """Close the current laundering circuit block and append immutable record."""
    if state.active_cid < 0 or state.active_edges == 0:
        state.active_cid = -1
        return
    state.circuits.append(
        LaunderingCircuit(
            circuit_id=state.active_cid,
            pattern_type=state.active_type,
            edge_count=state.active_edges,
            t_min_min=state.active_tmin,
            t_max_min=state.active_tmax,
            total_usd=round(state.active_usd, 2),
        )
    )
    state.active_cid = -1
    state.active_type = "NONE"


def _consume_transaction_line(line: str, state: _ParserAccumulator) -> None:
    """Parse one CSV line inside an active laundering block."""
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 11:
        return
    ts_min = _to_epoch_minutes(parts[0], state.origin_dt)
    amt_rec = float(parts[5])
    amt_paid = float(parts[7])
    usd_val = amt_paid * resolve_fx_rate(parts[8])
    key = (parts[0], int(parts[1]), parts[2], int(parts[3]), parts[4], round(amt_rec, 2), parts[9])
    state.edge_lookup[key].append((state.active_cid, state.active_type))
    state.active_edges += 1
    state.active_tmin = min(state.active_tmin, ts_min)
    state.active_tmax = max(state.active_tmax, ts_min)
    state.active_usd += usd_val


def _dispatch_pattern_line(line: str, state: _ParserAccumulator) -> None:
    """Route one line from HI-Small_Patterns.txt to block open, close, or edge."""
    stripped = line.strip()
    if not stripped:
        return
    if stripped.startswith("BEGIN LAUNDERING ATTEMPT"):
        state.active_cid = len(state.circuits)
        state.active_type = _extract_pattern_type(stripped)
        state.active_edges = 0
        state.active_tmin = 10**9
        state.active_tmax = -1
        state.active_usd = 0.0
        return
    if stripped.startswith("END LAUNDERING ATTEMPT"):
        _finalize_active_circuit(state)
        return
    if state.active_cid >= 0:
        _consume_transaction_line(stripped, state)


def parse_patterns_file(
    patterns_path: Path,
    origin_ts: str,
) -> tuple[tuple[LaunderingCircuit, ...], dict[tuple[object, ...], list[tuple[int, str]]]]:
    """Parse HI-Small_Patterns.txt into LaunderingCircuit records and edge key map.

    Inputs:
        patterns_path: Path to HI-Small_Patterns.txt.
        origin_ts: Reference origin timestamp string (YYYY/MM/DD HH:MM).

    Returns:
        Tuple of parsed LaunderingCircuit tuple and edge-match lookup dictionary.
    """
    if not patterns_path.exists():
        raise AmlDataError(f"Missing patterns file: {patterns_path}")
    origin_dt = datetime.strptime(origin_ts, "%Y/%m/%d %H:%M")
    state = _ParserAccumulator(
        origin_dt=origin_dt,
        circuits=[],
        edge_lookup=defaultdict(list),
    )
    lines = patterns_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        _dispatch_pattern_line(line, state)
    _finalize_active_circuit(state)
    return tuple(state.circuits), dict(state.edge_lookup)


def attach_circuit_labels(
    laundering_df: pd.DataFrame,
    edge_lookup: dict[tuple[object, ...], list[tuple[int, str]]],
) -> tuple[pd.DataFrame, int]:
    """Match laundering transaction rows to parsed circuit IDs and pattern types.

    Inputs:
        laundering_df: Subset DataFrame where is_laundering == 1 (not mutated).
        edge_lookup: Lookup produced by ``parse_patterns_file``.

    Returns:
        New DataFrame copy with ``circuit_id`` and ``pattern_type`` columns plus matched count.
    """
    out_df = laundering_df.copy()
    usage_counts: dict[tuple[object, ...], int] = defaultdict(int)
    circuit_ids: list[int] = []
    pattern_types: list[str] = []
    matched = 0
    zipped = zip(
        out_df["timestamp"].tolist(),
        out_df["from_bank"].tolist(),
        out_df["from_account"].tolist(),
        out_df["to_bank"].tolist(),
        out_df["to_account"].tolist(),
        out_df["amount_received"].tolist(),
        out_df["payment_format"].tolist(),
    )
    for ts, fb, fa, tb, ta, amt, fmt in zipped:
        key = (str(ts), int(fb), str(fa), int(tb), str(ta), round(float(amt), 2), str(fmt))
        idx = usage_counts[key]
        usage_counts[key] = idx + 1
        candidates = edge_lookup.get(key)
        if candidates and idx < len(candidates):
            cid, ctype = candidates[idx]
            matched += 1
        else:
            cid, ctype = -1, "UNGROUPED"
        circuit_ids.append(cid)
        pattern_types.append(ctype)
    out_df["circuit_id"] = circuit_ids
    out_df["pattern_type"] = pattern_types
    return out_df, matched
