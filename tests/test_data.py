from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import (
    METRIC_COLUMNS,
    clean_ndt_dataframe,
    prepare_clean_dataset,
    temporal_train_test_split,
)


def _synthetic_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timestamp": "2025-08-05 10:00:00.000 +0000",
                "download_throughput_bps": 500_000_000.0,
                "rtt_download_sec": 0.015,
                "upload_throughput_bps": -1.0,
                "rtt_upload_sec": -1.0,
                "packet_loss_percent": 0.0,
                "client": "client01",
                "server": "server01",
            },
            {
                "timestamp": "2025-08-01 08:00:00.000 +0000",
                "download_throughput_bps": -1.0,
                "rtt_download_sec": -0.001,
                "upload_throughput_bps": 250_000_000.0,
                "rtt_upload_sec": 0.012,
                "packet_loss_percent": -1.0,
                "client": "client02",
                "server": "server02",
            },
            {
                "timestamp": "2025-08-03 12:00:00.000 +0000",
                "download_throughput_bps": 800_000_000.0,
                "rtt_download_sec": 0.010,
                "upload_throughput_bps": 400_000_000.0,
                "rtt_upload_sec": 0.011,
                "packet_loss_percent": 2.5,
                "client": "client01",
                "server": "server02",
            },
        ]
    )


def test_clean_replaces_negative_sentinels_per_column_and_preserves_valid_direction() -> (
    None
):
    clean_df, sentinel_counts = clean_ndt_dataframe(_synthetic_raw_df())

    assert len(clean_df) == 3

    row_aug05 = clean_df.loc[
        clean_df["timestamp"] == pd.Timestamp("2025-08-05 10:00:00+00:00")
    ].iloc[0]
    assert row_aug05["download_throughput_bps"] == pytest.approx(500_000_000.0)
    assert row_aug05["rtt_download_sec"] == pytest.approx(0.015)
    assert np.isnan(row_aug05["upload_throughput_bps"])
    assert np.isnan(row_aug05["rtt_upload_sec"])
    assert row_aug05["packet_loss_percent"] == pytest.approx(0.0)
    assert row_aug05["packet_loss_frac"] == pytest.approx(0.0)

    row_aug01 = clean_df.loc[
        clean_df["timestamp"] == pd.Timestamp("2025-08-01 08:00:00+00:00")
    ].iloc[0]
    assert np.isnan(row_aug01["download_throughput_bps"])
    assert np.isnan(row_aug01["rtt_download_sec"])
    assert np.isnan(row_aug01["packet_loss_percent"])
    assert np.isnan(row_aug01["packet_loss_frac"])
    assert row_aug01["upload_throughput_bps"] == pytest.approx(250_000_000.0)
    assert row_aug01["rtt_upload_sec"] == pytest.approx(0.012)

    row_aug03 = clean_df.loc[
        clean_df["timestamp"] == pd.Timestamp("2025-08-03 12:00:00+00:00")
    ].iloc[0]
    assert row_aug03["packet_loss_frac"] == pytest.approx(0.025)

    assert sentinel_counts == {
        "download_throughput_bps": 1,
        "rtt_download_sec": 1,
        "upload_throughput_bps": 1,
        "rtt_upload_sec": 1,
        "packet_loss_percent": 1,
        "total_rows_with_sentinel": 2,
    }


def test_clean_sorts_chronologically_utc() -> None:
    clean_df, _ = clean_ndt_dataframe(_synthetic_raw_df())
    assert isinstance(clean_df["timestamp"].dtype, pd.DatetimeTZDtype)
    assert str(clean_df["timestamp"].dt.tz) == "UTC"
    assert clean_df["timestamp"].is_monotonic_increasing
    assert list(clean_df["client"]) == ["client02", "client01", "client01"]


def test_temporal_train_test_split_sorts_and_respects_ratio() -> None:
    timestamps = pd.date_range("2025-08-01", periods=10, freq="D", tz="UTC")
    shuffled = pd.DataFrame(
        {
            "timestamp": timestamps[[5, 0, 9, 2, 7, 1, 8, 3, 6, 4]],
            "val": np.arange(10, dtype=float),
        }
    )

    train_df, test_df = temporal_train_test_split(shuffled, train_frac=0.7)

    assert len(train_df) == 7
    assert len(test_df) == 3
    assert train_df["timestamp"].is_monotonic_increasing
    assert test_df["timestamp"].is_monotonic_increasing
    assert train_df["timestamp"].max() < test_df["timestamp"].min()
    combined = sorted(list(train_df["timestamp"]) + list(test_df["timestamp"]))
    assert combined == sorted(timestamps)


def test_prepare_clean_dataset_real_csv_smoke(tmp_path) -> None:
    out_csv = tmp_path / "ndt_tests_clean.csv"
    clean_df, sentinel_counts = prepare_clean_dataset(out_path=out_csv)

    assert out_csv.is_file()
    assert len(clean_df) == 7087
    assert clean_df["client"].nunique() == 13
    assert clean_df["server"].nunique() == 7
    assert clean_df["timestamp"].is_monotonic_increasing
    assert sentinel_counts == {
        "download_throughput_bps": 5,
        "rtt_download_sec": 5,
        "upload_throughput_bps": 2,
        "rtt_upload_sec": 2,
        "packet_loss_percent": 5,
        "total_rows_with_sentinel": 7,
    }
    for col in METRIC_COLUMNS:
        assert (clean_df[col].dropna() >= 0.0).all()
    assert clean_df["packet_loss_frac"].dropna().between(0.0, 1.0).all()
