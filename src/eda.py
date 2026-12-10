from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (
    DISPLAY_UNIT_SPECS,
    METRIC_COLUMNS,
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    RAW_CSV_PATH,
    SI_UNITS,
    prepare_clean_dataset,
)

EDA_QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def _quantile_col(q: float) -> str:
    return f"p{round(q * 100):02d}"


def compute_series_stats(
    values: pd.Series | np.ndarray,
    quantiles: Sequence[float] = EDA_QUANTILES,
) -> dict[str, float]:
    """Compute sample descriptive statistics (ddof=1) and quantiles, dropping NaNs."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = int(arr.size)
    q_keys = [_quantile_col(q) for q in quantiles]

    if n == 0:
        out: dict[str, float] = {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "var": np.nan,
            "std": np.nan,
            "min": np.nan,
        }
        for key in q_keys:
            out[key] = np.nan
        out["max"] = np.nan
        return out

    q_vals = np.quantile(arr, quantiles)
    out = {
        "n": n,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "var": float(np.var(arr, ddof=1)) if n > 1 else np.nan,
        "std": float(np.std(arr, ddof=1)) if n > 1 else np.nan,
        "min": float(np.min(arr)),
    }
    for key, val in zip(q_keys, q_vals):
        out[key] = float(val)
    out["max"] = float(np.max(arr))
    return out


def _metric_row(
    df: pd.DataFrame,
    metric: str,
    quantiles: Sequence[float],
    display_units: bool,
) -> dict[str, float | str]:
    factor = float(DISPLAY_UNIT_SPECS[metric]["factor"]) if display_units else 1.0
    unit = (
        str(DISPLAY_UNIT_SPECS[metric]["unit"]) if display_units else SI_UNITS[metric]
    )
    stats = compute_series_stats(df[metric] * factor, quantiles=quantiles)
    return {"metric": metric, "unit": unit, **stats}


def summarize_overall(
    df: pd.DataFrame,
    metrics: Sequence[str] = METRIC_COLUMNS,
    quantiles: Sequence[float] = EDA_QUANTILES,
    display_units: bool = False,
) -> pd.DataFrame:
    """Summarize all metrics across the full cleaned dataset."""
    rows = [_metric_row(df, metric, quantiles, display_units) for metric in metrics]
    return pd.DataFrame(rows)


def summarize_by_group(
    df: pd.DataFrame,
    group_col: str,
    metrics: Sequence[str] = METRIC_COLUMNS,
    quantiles: Sequence[float] = EDA_QUANTILES,
    display_units: bool = False,
) -> pd.DataFrame:
    """Summarize each metric grouped by client or server."""
    rows: list[dict[str, float | str]] = []
    for group_val, sub_df in df.groupby(group_col, sort=True):
        for metric in metrics:
            row = _metric_row(sub_df, metric, quantiles, display_units)
            rows.append({group_col: group_val, **row})
    return pd.DataFrame(rows)


def run_eda_tables(
    raw_path: Path | str = RAW_CSV_PATH,
    processed_path: Path | str = PROCESSED_CSV_PATH,
    tables_dir: Path | str = PROJECT_ROOT / "reports" / "tables",
) -> dict[str, pd.DataFrame]:
    """Generate the clean dataset and export all Section 3.1 EDA summary CSVs."""
    clean_df, sentinel_counts = prepare_clean_dataset(
        raw_path=raw_path, out_path=processed_path
    )
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_rows = len(clean_df)
    audit_rows = [
        {
            "item": key,
            "count": count,
            "percent_of_rows": round(100.0 * count / total_rows, 4),
        }
        for key, count in sentinel_counts.items()
    ]
    tables: dict[str, pd.DataFrame] = {
        "eda_cleaning_audit": pd.DataFrame(audit_rows),
        "eda_overall_si": summarize_overall(clean_df, display_units=False),
        "eda_overall_display": summarize_overall(clean_df, display_units=True),
        "eda_by_client_si": summarize_by_group(clean_df, "client", display_units=False),
        "eda_by_client_display": summarize_by_group(
            clean_df, "client", display_units=True
        ),
        "eda_by_server_si": summarize_by_group(clean_df, "server", display_units=False),
        "eda_by_server_display": summarize_by_group(
            clean_df, "server", display_units=True
        ),
    }

    for name, table_df in tables.items():
        table_df.to_csv(out_dir / f"{name}.csv", index=False)

    return tables


if __name__ == "__main__":
    exported = run_eda_tables()
    for table_name, table_df in exported.items():
        print(f"Exported {table_name}.csv ({len(table_df)} rows)")
