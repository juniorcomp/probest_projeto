from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data import (
    DISPLAY_UNIT_SPECS,
    METRIC_COLUMNS,
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    RAW_CSV_PATH,
    SELECTED_CLIENTS,
    SI_UNITS,
    prepare_clean_dataset,
    temporal_train_test_split,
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


def summarize_client_server(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize sample counts and mean download throughput (Mbps) / RTT (ms) per (client, server)."""
    dl_factor = float(DISPLAY_UNIT_SPECS["download_throughput_bps"]["factor"])
    rtt_factor = float(DISPLAY_UNIT_SPECS["rtt_download_sec"]["factor"])
    rows: list[dict[str, float | int | str]] = []
    for (client, server), sub_df in df.groupby(["client", "server"], sort=True):
        dl_vals = (
            pd.to_numeric(sub_df["download_throughput_bps"], errors="coerce").dropna()
            * dl_factor
        )
        rtt_vals = (
            pd.to_numeric(sub_df["rtt_download_sec"], errors="coerce").dropna()
            * rtt_factor
        )
        rows.append(
            {
                "client": str(client),
                "server": str(server),
                "n_rows": len(sub_df),
                "dl_mean_mbps": float(dl_vals.mean()) if not dl_vals.empty else np.nan,
                "rtt_dl_mean_ms": float(rtt_vals.mean())
                if not rtt_vals.empty
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize_temporal_split(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    metrics: Sequence[str] = METRIC_COLUMNS,
    train_frac: float = 0.7,
) -> pd.DataFrame:
    """Compare train (first 70%) vs. test (last 30%) means and medians in display units."""
    rows: list[dict[str, float | int | str]] = []
    for client in clients:
        sub_df = df.loc[df["client"] == client]
        if sub_df.empty:
            raise ValueError(f"Client '{client}' not found in DataFrame.")
        train_df, test_df = temporal_train_test_split(sub_df, train_frac=train_frac)
        for metric in metrics:
            factor = float(DISPLAY_UNIT_SPECS[metric]["factor"])
            unit = str(DISPLAY_UNIT_SPECS[metric]["unit"])
            tr_vals = pd.to_numeric(train_df[metric], errors="coerce").dropna() * factor
            te_vals = pd.to_numeric(test_df[metric], errors="coerce").dropna() * factor
            tr_mean = float(tr_vals.mean()) if not tr_vals.empty else np.nan
            te_mean = float(te_vals.mean()) if not te_vals.empty else np.nan
            tr_med = float(tr_vals.median()) if not tr_vals.empty else np.nan
            te_med = float(te_vals.median()) if not te_vals.empty else np.nan
            mean_delta = (
                100.0 * (te_mean - tr_mean) / tr_mean
                if np.isfinite(tr_mean) and tr_mean != 0.0
                else np.nan
            )
            med_delta = (
                100.0 * (te_med - tr_med) / tr_med
                if np.isfinite(tr_med) and tr_med != 0.0
                else np.nan
            )
            rows.append(
                {
                    "client": client,
                    "metric": metric,
                    "unit": unit,
                    "n_train": int(tr_vals.size),
                    "n_test": int(te_vals.size),
                    "train_mean": tr_mean,
                    "test_mean": te_mean,
                    "mean_delta_pct": float(mean_delta),
                    "train_median": tr_med,
                    "test_median": te_med,
                    "median_delta_pct": float(med_delta),
                }
            )
    return pd.DataFrame(rows)


def summarize_spearman_dl_rtt(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
) -> pd.DataFrame:
    """Compute Spearman rank correlation between download RTT and download throughput per client."""
    rows: list[dict[str, float | int | str]] = []
    for client in clients:
        sub_df = df.loc[
            df["client"] == client,
            ["rtt_download_sec", "download_throughput_bps"],
        ].copy()
        if sub_df.empty:
            raise ValueError(f"Client '{client}' not found in DataFrame.")
        sub_df["rtt_download_sec"] = pd.to_numeric(
            sub_df["rtt_download_sec"], errors="coerce"
        )
        sub_df["download_throughput_bps"] = pd.to_numeric(
            sub_df["download_throughput_bps"], errors="coerce"
        )
        valid = sub_df.dropna(subset=["rtt_download_sec", "download_throughput_bps"])
        if len(valid) < 2:
            rho, p_val = np.nan, np.nan
        else:
            res = stats.spearmanr(
                valid["rtt_download_sec"], valid["download_throughput_bps"]
            )
            rho = float(res.statistic)
            p_val = float(res.pvalue)
        rows.append(
            {
                "client": client,
                "n": len(valid),
                "spearman_rho": rho,
                "p_value": p_val,
            }
        )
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
        "eda_client_server_summary": summarize_client_server(clean_df),
        "eda_temporal_split_selected": summarize_temporal_split(clean_df),
        "eda_spearman_selected": summarize_spearman_dl_rtt(clean_df),
    }

    for name, table_df in tables.items():
        table_df.to_csv(out_dir / f"{name}.csv", index=False)

    return tables


if __name__ == "__main__":
    exported = run_eda_tables()
    for table_name, table_df in exported.items():
        print(f"Exported {table_name}.csv ({len(table_df)} rows)")
