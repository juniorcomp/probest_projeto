from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.plots import generate_eda_figures, plot_eda_boxplots_selected


def _make_synthetic_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    servers = ["server01", "server04", "server07"]
    for client in ("client01", "client10", "client13"):
        for idx in range(18):
            server = servers[idx % len(servers)]
            rows.append(
                {
                    "timestamp": f"2025-08-{(idx % 28) + 1:02d}T12:00:00Z",
                    "client": client,
                    "server": server,
                    "download_throughput_bps": float(rng.gamma(4.0, 120e6)),
                    "upload_throughput_bps": float(rng.gamma(3.5, 60e6)),
                    "rtt_download_sec": max(0.002, float(rng.normal(0.04, 0.01))),
                    "rtt_upload_sec": max(0.002, float(rng.normal(0.03, 0.01))),
                    "packet_loss_percent": float(rng.uniform(0.0, 8.0))
                    if idx % 3
                    else 0.0,
                }
            )
    df = pd.DataFrame(rows)
    # Include a missing observation to confirm NaN handling matches D01.
    df.loc[0, "rtt_download_sec"] = np.nan
    return df


def test_generate_eda_figures_outputs_and_immutability(tmp_path: Path) -> None:
    df = _make_synthetic_df()
    df_before = df.copy(deep=True)

    outputs = generate_eda_figures(df, figures_dir=tmp_path)

    assert len(outputs) == 6
    for path in outputs.values():
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 1000

    pd.testing.assert_frame_equal(df, df_before)


def test_plots_raise_on_missing_client(tmp_path: Path) -> None:
    df = _make_synthetic_df()
    df_only_c13 = df[df["client"] == "client13"].copy()

    with pytest.raises(ValueError, match="client10"):
        plot_eda_boxplots_selected(df_only_c13, out_path=tmp_path / "fail.png")
