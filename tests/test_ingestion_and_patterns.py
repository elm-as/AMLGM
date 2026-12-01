"""Tests for pattern block parsing, schema validation, and composite account keys."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.core.aml_config import TemporalSplitConfig
from src.core.aml_contracts import AmlDataError
from src.features.temporal_graph_builder import build_temporal_graph
from src.ingestion.pattern_circuit_parser import attach_circuit_labels, parse_patterns_file


def test_parse_patterns_file_and_attach_labels(tmp_path: Path) -> None:
    """Parse synthetic CYCLE and FAN-IN blocks and match 100% of transaction lines."""
    patterns_text = (
        "BEGIN LAUNDERING ATTEMPT - CYCLE: Max 3 hops\n"
        "2022/09/06 01:00,010,ACC1,020,ACC2,9500.00,US Dollar,9500.00,US Dollar,ACH,1\n"
        "2022/09/06 02:00,020,ACC2,010,ACC1,9400.00,US Dollar,9400.00,US Dollar,ACH,1\n"
        "END LAUNDERING ATTEMPT - CYCLE\n"
        "BEGIN LAUNDERING ATTEMPT - FAN-IN\n"
        "2022/09/07 03:00,030,ACC3,040,ACC4,4800.00,US Dollar,4800.00,US Dollar,Wire,1\n"
        "END LAUNDERING ATTEMPT - FAN-IN\n"
    )
    p_file = tmp_path / "HI-Small_Patterns.txt"
    p_file.write_text(patterns_text, encoding="utf-8")

    circuits, lookup = parse_patterns_file(p_file, "2022/09/01 00:00")
    assert len(circuits) == 2
    assert circuits[0].pattern_type == "CYCLE"
    assert circuits[0].edge_count == 2
    assert circuits[1].pattern_type == "FAN-IN"

    launder_df = pd.DataFrame(
        [
            ("2022/09/06 01:00", 10, "ACC1", 20, "ACC2", 9500.0, "ACH"),
            ("2022/09/06 02:00", 20, "ACC2", 10, "ACC1", 9400.0, "ACH"),
            ("2022/09/07 03:00", 30, "ACC3", 40, "ACC4", 4800.0, "Wire"),
        ],
        columns=[
            "timestamp",
            "from_bank",
            "from_account",
            "to_bank",
            "to_account",
            "amount_received",
            "payment_format",
        ],
    )
    labeled, matched = attach_circuit_labels(launder_df, lookup)
    assert matched == 3
    assert list(labeled["circuit_id"]) == [0, 0, 1]
    assert list(labeled["pattern_type"]) == ["CYCLE", "CYCLE", "FAN-IN"]
    assert "circuit_id" not in launder_df.columns


def test_parse_missing_patterns_raises_aml_data_error(tmp_path: Path) -> None:
    """Missing HI-Small_Patterns.txt raises explicit AmlDataError."""
    with pytest.raises(AmlDataError):
        parse_patterns_file(tmp_path / "missing.txt", "2022/09/01 00:00")


def test_build_temporal_graph_rejects_missing_columns() -> None:
    """Missing required transaction columns fail loudly with AmlDataError."""
    bad_df = pd.DataFrame({"src_id": [0], "dst_id": [1]})
    with pytest.raises(AmlDataError):
        build_temporal_graph(bad_df, TemporalSplitConfig(), node_count=2)
