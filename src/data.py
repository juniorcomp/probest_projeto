from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "ndt_tests_corrigido.csv"
PROCESSED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "ndt_tests_clean.csv"

METRIC_COLUMNS: tuple[str, ...] = (
    "download_throughput_bps",
    "upload_throughput_bps",
    "rtt_download_sec",
    "rtt_upload_sec",
    "packet_loss_percent",
)

SELECTED_CLIENTS: tuple[str, str] = ("client13", "client10")

SI_UNITS: dict[str, str] = {
    "download_throughput_bps": "bps",
    "upload_throughput_bps": "bps",
    "rtt_download_sec": "s",
    "rtt_upload_sec": "s",
    "packet_loss_percent": "%",
}

DISPLAY_UNIT_SPECS: dict[str, dict[str, float | str]] = {
    "download_throughput_bps": {
        "factor": 1e-6,
        "unit": "Mbps",
        "label": "Throughput de Download (Mbps)",
    },
    "upload_throughput_bps": {
        "factor": 1e-6,
        "unit": "Mbps",
        "label": "Throughput de Upload (Mbps)",
    },
    "rtt_download_sec": {
        "factor": 1e3,
        "unit": "ms",
        "label": "RTT de Download (ms)",
    },
    "rtt_upload_sec": {
        "factor": 1e3,
        "unit": "ms",
        "label": "RTT de Upload (ms)",
    },
    "packet_loss_percent": {
        "factor": 1.0,
        "unit": "%",
        "label": "Perda de Pacotes (%)",
    },
}


def load_raw_data(path: Path | str = RAW_CSV_PATH) -> pd.DataFrame:
    """Load the immutable raw NDT CSV file."""
    return pd.read_csv(path)


def clean_ndt_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean negative sentinels per metric, convert loss to fraction, and sort UTC chronologically."""
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)

    sentinel_counts: dict[str, int] = {}
    any_sentinel = pd.Series(False, index=out.index)

    for col in METRIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")
        neg_mask = out[col] < 0
        sentinel_counts[col] = int(neg_mask.sum())
        any_sentinel = any_sentinel | neg_mask
        out.loc[neg_mask, col] = np.nan

    sentinel_counts["total_rows_with_sentinel"] = int(any_sentinel.sum())

    # Raw packet_loss_percent is in [0, 100]; convert to [0, 1] for Beta-Binomial.
    out["packet_loss_frac"] = out["packet_loss_percent"] / 100.0
    valid_loss = out["packet_loss_frac"].dropna()
    if not valid_loss.between(0.0, 1.0).all():
        raise ValueError("packet_loss_frac out of [0, 1] bounds after scaling.")

    sort_cols = [c for c in ("timestamp", "client", "server") if c in out.columns]
    out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return out, sentinel_counts


def prepare_clean_dataset(
    raw_path: Path | str = RAW_CSV_PATH,
    out_path: Path | str | None = PROCESSED_CSV_PATH,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load raw NDT data, clean and sort it, and optionally persist to CSV."""
    clean_df, sentinel_counts = clean_ndt_dataframe(load_raw_data(raw_path))
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(target, index=False)
    return clean_df, sentinel_counts


def temporal_train_test_split(
    df: pd.DataFrame,
    train_frac: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort chronologically by timestamp and split into train and test slices."""
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be strictly between 0 and 1.")
    if len(df) < 2:
        raise ValueError("Need at least 2 rows to split into train and test.")

    ordered = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    cut = int(len(ordered) * train_frac)
    cut = max(1, min(cut, len(ordered) - 1))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()
