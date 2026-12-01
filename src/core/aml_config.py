"""Frozen configuration dataclasses and domain constants for AMLGM."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

RAW_TRANS_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
)

PAYMENT_FORMATS: tuple[str, ...] = (
    "Cheque",
    "Credit Card",
    "ACH",
    "Cash",
    "Reinvestment",
    "Wire",
    "Bitcoin",
)

PATTERN_TYPES: tuple[str, ...] = (
    "CYCLE",
    "GATHER-SCATTER",
    "BIPARTITE",
    "FAN-OUT",
    "SCATTER-GATHER",
    "STACK",
    "RANDOM",
    "FAN-IN",
)

USD_FX_RATES: dict[str, float] = {
    "US Dollar": 1.0,
    "Euro": 1.08,
    "UK Pound": 1.27,
    "Swiss Franc": 1.12,
    "Canadian Dollar": 0.74,
    "Australian Dollar": 0.66,
    "Yen": 0.0067,
    "Yuan": 0.14,
    "Rupee": 0.012,
    "Ruble": 0.011,
    "Brazil Real": 0.20,
    "Mexican Peso": 0.058,
    "Saudi Riyal": 0.2666,
    "Shekel": 0.27,
    "Bitcoin": 20000.0,
}

KAGGLE_DATASET_SLUG = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
KAGGLE_EXECUTABLE = r"C:\Users\elmas\AppData\Local\Programs\Python\Python310\Scripts\kaggle.exe"


def resolve_fx_rate(currency_name: str) -> float:
    """Return fixed USD conversion rate for an IBM AML currency string."""
    return USD_FX_RATES.get(currency_name, 1.0)


@dataclass(frozen=True)
class AmlPathConfig:
    """Filesystem paths for raw Kaggle inputs, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    processed_dir: Path
    artifacts_dir: Path
    images_dir: Path
    trans_csv_path: Path
    patterns_txt_path: Path
    accounts_csv_path: Path
    results_json_path: Path
    dashboard_html_path: Path
    subgraphs_html_path: Path
    kaggle_config_dir: Path


@dataclass(frozen=True)
class GraphSamplingConfig:
    """Deterministic circuit-preserving subgraph sampling parameters."""

    seed: int = 42
    max_incident_bg_per_node: int = 40
    target_bg_accounts: int = 45000
    max_bg_edges: int = 280000
    smoke_bg_accounts: int = 5000
    smoke_max_bg_edges: int = 32000


@dataclass(frozen=True)
class TemporalSplitConfig:
    """Chronological cutoffs avoiding the 09/11-09/18 synthetic tail."""

    origin_ts: str = "2022/09/01 00:00"
    val_cut_ts: str = "2022/09/05 00:00"
    t_cut_ts: str = "2022/09/06 00:00"
    dense_end_ts: str = "2022/09/11 00:00"
    smurf_window_hours: float = 24.0
    motif_window_hours: float = 96.0


@dataclass(frozen=True)
class GnnHyperparamsConfig:
    """PyTorch CPU GraphSAGE and Edge-MLP optimization hyperparameters."""

    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.20
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 32
    smoke_epochs: int = 10
    pos_weight_cap: float = 35.0
    snapshot_bucket_hours: int = 24
    seed: int = 42


@dataclass(frozen=True)
class RuleBaselineConfig:
    """Classic AML threshold and structuring rule parameters."""

    high_value_usd: float = 10000.0
    structuring_low_usd: float = 4500.0
    structuring_high_usd: float = 10000.0
    burst_min_count: int = 3
    rapid_dwell_hours: float = 4.0
    pass_through_min_ratio: float = 0.80


@dataclass(frozen=True)
class PlotThemeConfig:
    """Institutional banking visual palette (no AI indigo)."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class AmlPipelineConfig:
    """Master immutable pipeline configuration for AMLGM."""

    paths: AmlPathConfig
    sampling: GraphSamplingConfig
    split: TemporalSplitConfig
    hyperparams: GnnHyperparamsConfig
    rules: RuleBaselineConfig
    theme: PlotThemeConfig
    fast_smoke: bool = False

    @classmethod
    def create_default(cls, root_dir: Path) -> AmlPipelineConfig:
        """Build default immutable configuration anchored at project root."""
        resolved_root = root_dir.resolve()
        raw_dir = resolved_root / "data" / "raw"
        processed_dir = resolved_root / "data" / "processed"
        artifacts_dir = resolved_root / "artifacts"
        images_dir = resolved_root / "images"
        kaggle_env = os.environ.get("KAGGLE_CONFIG_DIR")
        kaggle_dir = Path(kaggle_env) if kaggle_env else resolved_root.parent / "PCCF"
        paths = AmlPathConfig(
            project_root=resolved_root,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            artifacts_dir=artifacts_dir,
            images_dir=images_dir,
            trans_csv_path=raw_dir / "HI-Small_Trans.csv",
            patterns_txt_path=raw_dir / "HI-Small_Patterns.txt",
            accounts_csv_path=raw_dir / "HI-Small_accounts.csv",
            results_json_path=artifacts_dir / "results.json",
            dashboard_html_path=artifacts_dir / "dashboard.html",
            subgraphs_html_path=artifacts_dir / "aml_subgraphs.html",
            kaggle_config_dir=kaggle_dir,
        )
        return cls(
            paths=paths,
            sampling=GraphSamplingConfig(),
            split=TemporalSplitConfig(),
            hyperparams=GnnHyperparamsConfig(),
            rules=RuleBaselineConfig(),
            theme=PlotThemeConfig(),
            fast_smoke=False,
        )
