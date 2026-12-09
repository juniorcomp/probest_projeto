from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eda import compute_series_stats, summarize_by_group


def test_compute_series_stats_exact_values_and_ddof1() -> None:
    arr = pd.Series([10.0, 20.0, 30.0, 40.0, np.nan])
    stats = compute_series_stats(arr)

    assert stats["n"] == 4
    assert stats["mean"] == pytest.approx(25.0)
    assert stats["median"] == pytest.approx(25.0)
    # Sample variance (ddof=1): ((15^2 + 5^2 + 5^2 + 15^2) / 3) = 500/3, not 125
    assert stats["var"] == pytest.approx(500.0 / 3.0)
    assert stats["std"] == pytest.approx(np.sqrt(500.0 / 3.0))
    assert stats["min"] == pytest.approx(10.0)
    assert stats["max"] == pytest.approx(40.0)

    clean = np.array([10.0, 20.0, 30.0, 40.0])
    for q in (0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99):
        key = f"p{int(round(q * 100)):02d}"
        assert stats[key] == pytest.approx(float(np.quantile(clean, q)))


def test_compute_series_stats_empty() -> None:
    stats = compute_series_stats(pd.Series([np.nan, np.nan]))
    assert stats["n"] == 0
    assert np.isnan(stats["mean"])
    assert np.isnan(stats["var"])
    assert np.isnan(stats["p99"])


def test_summarize_by_group_unit_scaling_invariants() -> None:
    df = pd.DataFrame(
        {
            "client": ["c1", "c1", "c1", "c2", "c2", "c2"],
            "download_throughput_bps": [100e6, 200e6, 300e6, 400e6, 500e6, 600e6],
            "upload_throughput_bps": [50e6, 100e6, 150e6, 200e6, 250e6, 300e6],
            "rtt_download_sec": [0.010, 0.020, 0.030, 0.040, 0.050, 0.060],
            "rtt_upload_sec": [0.011, 0.021, 0.031, 0.041, 0.051, 0.061],
            "packet_loss_percent": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )

    si_df = summarize_by_group(df, group_col="client", display_units=False)
    disp_df = summarize_by_group(df, group_col="client", display_units=True)

    assert len(si_df) == 10
    assert len(disp_df) == 10

    merged = si_df.merge(disp_df, on=["client", "metric"], suffixes=("_si", "_disp"))

    dl_rows = merged[merged["metric"] == "download_throughput_bps"]
    assert (dl_rows["unit_si"] == "bps").all()
    assert (dl_rows["unit_disp"] == "Mbps").all()
    assert np.allclose(dl_rows["mean_disp"], dl_rows["mean_si"] * 1e-6)
    assert np.allclose(dl_rows["std_disp"], dl_rows["std_si"] * 1e-6)
    assert np.allclose(dl_rows["var_disp"], dl_rows["var_si"] * 1e-12)

    rtt_rows = merged[merged["metric"] == "rtt_download_sec"]
    assert (rtt_rows["unit_si"] == "s").all()
    assert (rtt_rows["unit_disp"] == "ms").all()
    assert np.allclose(rtt_rows["mean_disp"], rtt_rows["mean_si"] * 1e3)
    assert np.allclose(rtt_rows["std_disp"], rtt_rows["std_si"] * 1e3)
    assert np.allclose(rtt_rows["var_disp"], rtt_rows["var_si"] * 1e6)

    loss_rows = merged[merged["metric"] == "packet_loss_percent"]
    assert (loss_rows["unit_si"] == "%").all()
    assert (loss_rows["unit_disp"] == "%").all()
    assert np.allclose(loss_rows["mean_disp"], loss_rows["mean_si"])
    assert np.allclose(loss_rows["var_disp"], loss_rows["var_si"])
