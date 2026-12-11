from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.plots import (
    generate_bayes_figures,
    generate_eda_figures,
    generate_lrt_figures,
    generate_mle_figures,
    plot_eda_boxplots_overview,
    plot_eda_boxplots_selected,
    plot_eda_histograms_packet_loss,
    plot_eda_histograms_rtt,
    plot_eda_histograms_throughput,
    plot_eda_scatter_throughput_vs_rtt,
    plot_mle_diagnostics_variable,
)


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
    # Inject NaNs directly into selected clients so every plot function exercises NaN filtering.
    c13_idx = df.index[df["client"] == "client13"]
    c10_idx = df.index[df["client"] == "client10"]
    df.loc[c13_idx[0], "rtt_download_sec"] = np.nan
    df.loc[c13_idx[1], "download_throughput_bps"] = np.nan
    df.loc[c10_idx[0], "rtt_upload_sec"] = np.nan
    df.loc[c10_idx[1], "packet_loss_percent"] = np.nan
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


def test_plots_custom_clients_and_disjoint_clusters(tmp_path: Path) -> None:
    df = _make_synthetic_df()
    custom = ("client01", "client13")

    for idx, fn in enumerate(
        (
            plot_eda_histograms_throughput,
            plot_eda_histograms_rtt,
            plot_eda_histograms_packet_loss,
            plot_eda_boxplots_selected,
        )
    ):
        out = fn(df, clients=custom, out_path=tmp_path / f"custom_{idx}.png")
        assert out.exists() and out.stat().st_size > 1000

    overview_out = plot_eda_boxplots_overview(
        df, highlight_clients=(), out_path=tmp_path / "overview_none.png"
    )
    assert overview_out.exists() and overview_out.stat().st_size > 1000

    # Ensure scatter legend handles all clusters even when client01 only visits server01
    # and client10 only visits server04.
    disjoint = df[
        ((df["client"] == "client01") & (df["server"] == "server01"))
        | ((df["client"] == "client10") & (df["server"] == "server04"))
    ].copy()
    scatter_out = plot_eda_scatter_throughput_vs_rtt(
        disjoint,
        clients=("client01", "client10"),
        out_path=tmp_path / "disjoint_scatter.png",
    )
    assert scatter_out.exists() and scatter_out.stat().st_size > 1000


def test_plots_edge_case_validation(tmp_path: Path) -> None:
    df = _make_synthetic_df()

    with pytest.raises(ValueError, match="client10"):
        plot_eda_boxplots_selected(
            df[df["client"] == "client13"].copy(), out_path=tmp_path / "missing.png"
        )

    with pytest.raises(ValueError, match="exactly 2 clients"):
        plot_eda_boxplots_selected(
            df, clients=("client13",), out_path=tmp_path / "one_client.png"
        )

    with pytest.raises(ValueError, match="Missing required column"):
        plot_eda_histograms_packet_loss(
            df.drop(columns=["packet_loss_percent"]), out_path=tmp_path / "no_col.png"
        )

    all_nan = df.copy()
    all_nan.loc[all_nan["client"] == "client13", "rtt_download_sec"] = np.nan
    with pytest.raises(ValueError, match="No finite observations"):
        plot_eda_histograms_rtt(all_nan, out_path=tmp_path / "all_nan.png")


def test_generate_mle_figures_outputs_and_immutability(tmp_path: Path) -> None:
    df = _make_synthetic_df()
    df_before = df.copy(deep=True)

    outputs = generate_mle_figures(df, figures_dir=tmp_path)

    assert len(outputs) == 5
    for path in outputs.values():
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 1000

    pd.testing.assert_frame_equal(df, df_before)


def test_mle_plot_validation_errors(tmp_path: Path) -> None:
    df = _make_synthetic_df()

    with pytest.raises(ValueError, match="Unsupported metric"):
        plot_mle_diagnostics_variable(
            df, metric="unknown_metric", out_path=tmp_path / "bad_metric.png"
        )

    with pytest.raises(ValueError, match="cannot be empty"):
        plot_mle_diagnostics_variable(
            df,
            metric="download_throughput_bps",
            clients=(),
            out_path=tmp_path / "empty_clients.png",
        )

    with pytest.raises(ValueError, match="Missing required column"):
        plot_mle_diagnostics_variable(
            df.drop(columns=["rtt_download_sec"]),
            metric="rtt_download_sec",
            out_path=tmp_path / "missing_metric_col.png",
        )


def test_mle_plot_single_client_custom_pair_and_zero_binomial(tmp_path: Path) -> None:
    df = _make_synthetic_df()

    single = plot_mle_diagnostics_variable(
        df,
        metric="rtt_download_sec",
        clients=("client13",),
        out_path=tmp_path / "single_client.png",
    )
    assert single.exists() and single.stat().st_size > 1000

    custom = plot_mle_diagnostics_variable(
        df,
        metric="upload_throughput_bps",
        clients=("client01", "client13"),
        out_path=tmp_path / "custom_pair.png",
    )
    assert custom.exists() and custom.stat().st_size > 1000

    all_zero = df.copy()
    all_zero["packet_loss_percent"] = 0.0
    zero_bin = plot_mle_diagnostics_variable(
        all_zero,
        metric="packet_loss_percent",
        clients=("client13", "client10"),
        out_path=tmp_path / "zero_binomial.png",
    )
    assert zero_bin.exists() and zero_bin.stat().st_size > 1000


def test_generate_bayes_figures_outputs_and_immutability(tmp_path: Path) -> None:
    df = _make_synthetic_df()
    df_before = df.copy(deep=True)

    outputs = generate_bayes_figures(df, figures_dir=tmp_path)

    assert len(outputs) == 5
    for path in outputs.values():
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 1000

    pd.testing.assert_frame_equal(df, df_before)


def test_generate_lrt_figures_outputs_and_immutability(tmp_path: Path) -> None:
    df = _make_synthetic_df()
    df_before = df.copy(deep=True)

    outputs = generate_lrt_figures(df, figures_dir=tmp_path)

    assert len(outputs) == 2
    for path in outputs.values():
        assert path.exists()
        assert path.suffix == ".png"
        assert path.stat().st_size > 1000

    pd.testing.assert_frame_equal(df, df_before)
