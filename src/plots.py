from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

from src.bayes import (
    BAYES_PRIORS_DISPLAY,
    DEFAULT_TRAIN_FRAC,
    fit_beta_binomial_bayes,
    fit_gamma_gamma_bayes,
    fit_normal_normal_bayes,
)
from src.data import (
    DISPLAY_UNIT_SPECS,
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    SELECTED_CLIENTS,
    temporal_train_test_split,
)
from src.lrt import (
    DEFAULT_ALPHA,
    LRT_TEST_SPECS,
    fit_lrt_table,
    lrt_gamma_throughput,
    lrt_normal_rtt,
)
from src.mle import (
    BINOMIAL_N_T,
    MLE_MODEL_SPECS,
    fit_binomial_mle,
    fit_gamma_mle,
    fit_normal_mle,
    loss_percent_to_counts,
)

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#E69F00",
    "gray": "#666666",
    "dark": "#222222",
    "neutral": "#D0D7DE",
}

_CLIENT_ACCENT_COLORS: tuple[str, ...] = (
    OKABE_ITO["blue"],
    OKABE_ITO["orange"],
    OKABE_ITO["green"],
    OKABE_ITO["purple"],
)

_CLUSTER_DRAW_ORDER: tuple[str, ...] = (
    "Misto (server07)",
    "Locais (server01–03)",
    "Remotos (server04–06)",
)

SERVER_CLUSTERS: dict[str, str] = {
    "server01": "Locais (server01–03)",
    "server02": "Locais (server01–03)",
    "server03": "Locais (server01–03)",
    "server04": "Remotos (server04–06)",
    "server05": "Remotos (server04–06)",
    "server06": "Remotos (server04–06)",
    "server07": "Misto (server07)",
}

_CLUSTER_STYLE: dict[str, tuple[str, str]] = {
    "Locais (server01–03)": (OKABE_ITO["green"], "o"),
    "Remotos (server04–06)": (OKABE_ITO["purple"], "s"),
    "Misto (server07)": (OKABE_ITO["sky"], "^"),
}


def apply_publication_style() -> None:
    """Configure consistent publication-grade matplotlib typography and grid styling."""
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
        }
    )


def _save_figure(fig: plt.Figure, out_path: Path | str) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return target


def _extract_client_series(
    df: pd.DataFrame,
    client: str,
    metric: str,
    display_units: bool = True,
) -> np.ndarray:
    """Extract finite values for a client and metric without mutating the source DataFrame."""
    if "client" not in df.columns or metric not in df.columns:
        raise ValueError(
            f"Missing required column(s) for client={client}, metric={metric}."
        )
    sub = df.loc[df["client"] == client, metric]
    if sub.empty:
        raise ValueError(f"Client '{client}' not found in DataFrame.")
    factor = float(DISPLAY_UNIT_SPECS[metric]["factor"]) if display_units else 1.0
    arr = pd.to_numeric(sub, errors="coerce").to_numpy(dtype=float) * factor
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError(
            f"No finite observations for client='{client}', metric='{metric}'."
        )
    return arr


def _metric_label(metric: str) -> str:
    return str(DISPLAY_UNIT_SPECS[metric]["label"])


def _plot_hist_panel(
    ax: plt.Axes,
    values: np.ndarray,
    title: str,
    xlabel: str,
    bar_color: str,
    show_p99: bool = False,
) -> None:
    ax.hist(
        values, bins=30, color=bar_color, alpha=0.72, edgecolor="white", linewidth=0.6
    )
    mean_val = float(np.mean(values))
    median_val = float(np.median(values))
    p99_val = float(np.quantile(values, 0.99)) if show_p99 else None

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequência")
    _, y_top = ax.get_ylim()
    ax.set_ylim(0, y_top * 1.24)

    # Cap vertical lines below the top legend band for clean typography.
    ax.axvline(
        mean_val,
        ymax=0.80,
        color=OKABE_ITO["dark"],
        linestyle="--",
        linewidth=1.8,
        label=f"Média: {mean_val:.2f}",
    )
    ax.axvline(
        median_val,
        ymax=0.80,
        color=OKABE_ITO["green"],
        linestyle="-",
        linewidth=1.8,
        label=f"Mediana: {median_val:.2f}",
    )
    if p99_val is not None:
        ax.axvline(
            p99_val,
            ymax=0.80,
            color=OKABE_ITO["purple"],
            linestyle=":",
            linewidth=2.0,
            label=f"P99: {p99_val:.2f}",
        )
    ax.legend(
        loc="upper center",
        ncol=3 if show_p99 else 2,
        frameon=True,
        framealpha=0.94,
    )

    v_min = float(np.min(values))
    v_max = float(np.max(values))
    p01, p99_core = np.quantile(values, [0.01, 0.99])
    if (
        values.size >= 10
        and v_max > v_min
        and p99_core > p01
        and (p99_core - p01) < 0.40 * (v_max - v_min)
    ):
        core = values[(values >= p01) & (values <= p99_core)]
        if core.size >= 5:
            bounds = (
                [0.12, 0.22, 0.48, 0.48]
                if median_val > 0.5 * (v_min + v_max)
                else [0.44, 0.22, 0.50, 0.48]
            )
            inset_ax = ax.inset_axes(bounds)
            inset_ax.hist(
                core,
                bins=20,
                color=bar_color,
                alpha=0.80,
                edgecolor="white",
                linewidth=0.5,
            )
            if p01 <= mean_val <= p99_core:
                inset_ax.axvline(
                    mean_val, color=OKABE_ITO["dark"], linestyle="--", linewidth=1.4
                )
            if p01 <= median_val <= p99_core:
                inset_ax.axvline(
                    median_val, color=OKABE_ITO["green"], linestyle="-", linewidth=1.4
                )
            inset_ax.set_title("Zoom P01–P99", fontsize=9, fontweight="bold")
            inset_ax.tick_params(labelsize=8.5)
            inset_ax.set_facecolor("white")
            inset_ax.grid(True, linestyle="--", alpha=0.3)
            for spine in inset_ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#888888")
                spine.set_linewidth(0.8)


def plot_eda_histograms_throughput(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    out_path: Path | str = FIGURES_DIR / "eda_hist_throughput_client13_vs_client10.png",
) -> Path:
    """Plot 2xN download/upload throughput histograms (Mbps) for the selected clients."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    apply_publication_style()
    metrics = (
        ("download_throughput_bps", "Download"),
        ("upload_throughput_bps", "Upload"),
    )
    fig, axes = plt.subplots(
        2, len(clients), figsize=(11.5, 7.6), constrained_layout=True
    )
    axes_2d = np.atleast_2d(axes)

    for row_idx, (metric, short_name) in enumerate(metrics):
        xlabel = _metric_label(metric)
        for col_idx, client in enumerate(clients):
            vals = _extract_client_series(df, client, metric, display_units=True)
            color = _CLIENT_ACCENT_COLORS[col_idx % len(_CLIENT_ACCENT_COLORS)]
            _plot_hist_panel(
                axes_2d[row_idx, col_idx],
                vals,
                title=f"{client} — Throughput de {short_name} (n={vals.size})",
                xlabel=xlabel,
                bar_color=color,
            )

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Distribuição Empírica de Throughput (Mbps): {clients_label}", fontsize=13
    )
    return _save_figure(fig, out_path)


def plot_eda_histograms_rtt(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    out_path: Path | str = FIGURES_DIR / "eda_hist_rtt_client13_vs_client10.png",
) -> Path:
    """Plot 2xN download/upload RTT histograms (ms) with mean, median, and P99 markers."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    apply_publication_style()
    metrics = (
        ("rtt_download_sec", "RTT Download"),
        ("rtt_upload_sec", "RTT Upload"),
    )
    fig, axes = plt.subplots(
        2, len(clients), figsize=(11.5, 7.6), constrained_layout=True
    )
    axes_2d = np.atleast_2d(axes)

    for row_idx, (metric, short_name) in enumerate(metrics):
        xlabel = _metric_label(metric)
        for col_idx, client in enumerate(clients):
            vals = _extract_client_series(df, client, metric, display_units=True)
            color = _CLIENT_ACCENT_COLORS[col_idx % len(_CLIENT_ACCENT_COLORS)]
            _plot_hist_panel(
                axes_2d[row_idx, col_idx],
                vals,
                title=f"{client} — {short_name} (n={vals.size})",
                xlabel=xlabel,
                bar_color=color,
                show_p99=True,
            )

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Distribuição Empírica de RTT (ms) e Cauda P99: {clients_label}",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def plot_eda_histograms_packet_loss(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    out_path: Path | str = FIGURES_DIR
    / "eda_hist_packet_loss_client13_vs_client10.png",
) -> Path:
    """Plot side-by-side packet loss histograms (%) for the selected clients."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    apply_publication_style()
    fig, axes = plt.subplots(
        1, len(clients), figsize=(11.5, 4.4), constrained_layout=True
    )
    axes_1d = np.atleast_1d(axes)
    xlabel = _metric_label("packet_loss_percent")

    for idx, client in enumerate(clients):
        ax = axes_1d[idx]
        vals = _extract_client_series(
            df, client, "packet_loss_percent", display_units=True
        )
        zero_pct = float((vals == 0.0).mean() * 100.0)
        _plot_hist_panel(
            ax,
            vals,
            title=f"{client} — Perda de Pacotes (n={vals.size}, zeros: {zero_pct:.1f}%)",
            xlabel=xlabel,
            bar_color=_CLIENT_ACCENT_COLORS[idx % len(_CLIENT_ACCENT_COLORS)],
        )

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Distribuição Empírica da Perda de Pacotes (%): {clients_label}",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def plot_eda_boxplots_selected(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    out_path: Path | str = FIGURES_DIR / "eda_box_metrics_client13_vs_client10.png",
) -> Path:
    """Plot comparative boxplots across all 5 metrics for the selected clients."""
    if len(clients) != 2:
        raise ValueError("plot_eda_boxplots_selected expects exactly 2 clients.")
    apply_publication_style()
    c_a, c_b = clients[0], clients[1]
    colors = (OKABE_ITO["blue"], OKABE_ITO["orange"])

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8), constrained_layout=True)

    panels = [
        (
            axes[0],
            "Throughput (Mbps)",
            "Throughput (Mbps)",
            [
                _extract_client_series(df, c_a, "download_throughput_bps"),
                _extract_client_series(df, c_b, "download_throughput_bps"),
                _extract_client_series(df, c_a, "upload_throughput_bps"),
                _extract_client_series(df, c_b, "upload_throughput_bps"),
            ],
            [1.0, 1.75, 3.1, 3.85],
            [1.375, 3.475],
            ["Download", "Upload"],
        ),
        (
            axes[1],
            "RTT (ms)",
            "RTT (ms)",
            [
                _extract_client_series(df, c_a, "rtt_download_sec"),
                _extract_client_series(df, c_b, "rtt_download_sec"),
                _extract_client_series(df, c_a, "rtt_upload_sec"),
                _extract_client_series(df, c_b, "rtt_upload_sec"),
            ],
            [1.0, 1.75, 3.1, 3.85],
            [1.375, 3.475],
            ["Download", "Upload"],
        ),
        (
            axes[2],
            "Perda de Pacotes (%)",
            "Perda de Pacotes (%)",
            [
                _extract_client_series(df, c_a, "packet_loss_percent"),
                _extract_client_series(df, c_b, "packet_loss_percent"),
            ],
            [1.0, 1.8],
            [1.4],
            ["Perda de Pacotes"],
        ),
    ]

    for ax, title, ylabel, series_list, positions, tick_pos, tick_labels in panels:
        bp = ax.boxplot(
            series_list,
            positions=positions,
            widths=0.58,
            patch_artist=True,
            flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.45},
            medianprops={"color": "#111111", "linewidth": 1.6},
        )
        for idx, box in enumerate(bp["boxes"]):
            box.set_facecolor(colors[idx % 2])
            box.set_alpha(0.75)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels)
        ax.grid(axis="x", visible=False)

    legend_handles = [
        Patch(facecolor=colors[0], alpha=0.75, edgecolor="#222222", label=c_a),
        Patch(facecolor=colors[1], alpha=0.75, edgecolor="#222222", label=c_b),
    ]
    axes[0].legend(
        handles=legend_handles, loc="upper right", frameon=True, framealpha=0.92
    )
    fig.suptitle(
        f"Comparação por Boxplot das 5 Variáveis: {c_a} vs. {c_b}", fontsize=13
    )
    return _save_figure(fig, out_path)


def plot_eda_boxplots_overview(
    df: pd.DataFrame,
    highlight_clients: Sequence[str] = SELECTED_CLIENTS,
    out_path: Path | str = FIGURES_DIR / "eda_box_overview_clientes_servidores.png",
) -> Path:
    """Plot 2x2 overview boxplots for download throughput and RTT across all clients and servers."""
    apply_publication_style()
    clients = sorted(df["client"].dropna().unique().tolist())
    servers = sorted(df["server"].dropna().unique().tolist())

    highlight_colors = {
        client: _CLIENT_ACCENT_COLORS[idx % len(_CLIENT_ACCENT_COLORS)]
        for idx, client in enumerate(highlight_clients)
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), constrained_layout=True)

    overview_specs = [
        (
            0,
            0,
            "client",
            clients,
            "download_throughput_bps",
            "Throughput de Download por Cliente",
        ),
        (
            0,
            1,
            "server",
            servers,
            "download_throughput_bps",
            "Throughput de Download por Servidor",
        ),
        (1, 0, "client", clients, "rtt_download_sec", "RTT de Download por Cliente"),
        (1, 1, "server", servers, "rtt_download_sec", "RTT de Download por Servidor"),
    ]

    for row, col, group_col, labels, metric, title in overview_specs:
        ax = axes[row, col]
        factor = float(DISPLAY_UNIT_SPECS[metric]["factor"])
        data = [
            pd.to_numeric(df.loc[df[group_col] == name, metric], errors="coerce")
            .dropna()
            .to_numpy(dtype=float)
            * factor
            for name in labels
        ]
        bp = ax.boxplot(
            data,
            tick_labels=labels,
            patch_artist=True,
            flierprops={"marker": ".", "markersize": 3.0, "alpha": 0.35},
            medianprops={"color": "#111111", "linewidth": 1.4},
        )
        for name, box in zip(labels, bp["boxes"]):
            if group_col == "client":
                box.set_facecolor(highlight_colors.get(name, OKABE_ITO["neutral"]))
                box.set_alpha(0.88 if name in highlight_colors else 0.7)
            else:
                cluster = SERVER_CLUSTERS.get(name, "Misto (server07)")
                box.set_facecolor(_CLUSTER_STYLE[cluster][0])
                box.set_alpha(0.75)

        ax.set_title(title)
        ax.set_ylabel(_metric_label(metric))
        ax.tick_params(axis="x", rotation=40)
        for tick in ax.get_xticklabels():
            tick.set_horizontalalignment("right")
        ax.grid(axis="x", visible=False)

    if highlight_colors:
        client_handles = [
            Patch(
                facecolor=color,
                alpha=0.88,
                edgecolor="#222222",
                label=f"{client} (selecionado)",
            )
            for client, color in highlight_colors.items()
        ]
        client_handles.append(
            Patch(
                facecolor=OKABE_ITO["neutral"],
                alpha=0.7,
                edgecolor="#222222",
                label="Demais clientes",
            )
        )
    else:
        client_handles = [
            Patch(
                facecolor=OKABE_ITO["neutral"],
                alpha=0.7,
                edgecolor="#222222",
                label="Todos os clientes",
            )
        ]

    y_min_c, y_max_c = axes[0, 0].get_ylim()
    y_span_c = max(y_max_c - y_min_c, 1.0)
    axes[0, 0].set_ylim(y_min_c - 0.03 * y_span_c, y_max_c + 0.24 * y_span_c)
    axes[0, 0].legend(
        handles=client_handles,
        loc="upper center",
        ncol=len(client_handles),
        frameon=True,
        framealpha=0.94,
    )

    server_handles = [
        Patch(facecolor=color, alpha=0.75, edgecolor="#222222", label=cluster)
        for cluster, (color, _) in _CLUSTER_STYLE.items()
    ]
    y_min_s, y_max_s = axes[0, 1].get_ylim()
    y_span_s = max(y_max_s - y_min_s, 1.0)
    axes[0, 1].set_ylim(y_min_s - 0.03 * y_span_s, y_max_s + 0.24 * y_span_s)
    axes[0, 1].legend(
        handles=server_handles,
        loc="upper center",
        ncol=len(server_handles),
        frameon=True,
        framealpha=0.94,
    )

    fig.suptitle(
        "Panorama Geral entre os 13 Clientes e 7 Servidores (Download e Latência)",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def plot_eda_scatter_throughput_vs_rtt(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    out_path: Path | str = FIGURES_DIR
    / "eda_scatter_throughput_vs_rtt_client13_vs_client10.png",
) -> Path:
    """Plot download throughput (Mbps) vs download RTT (ms) colored by server cluster."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    apply_publication_style()
    fig, axes = plt.subplots(
        1, len(clients), figsize=(12.2, 5.0), constrained_layout=True
    )
    axes_1d = np.atleast_1d(axes)

    dl_factor = float(DISPLAY_UNIT_SPECS["download_throughput_bps"]["factor"])
    rtt_factor = float(DISPLAY_UNIT_SPECS["rtt_download_sec"]["factor"])

    for idx, client in enumerate(clients):
        ax = axes_1d[idx]
        sub = df.loc[
            df["client"] == client,
            ["rtt_download_sec", "download_throughput_bps", "server"],
        ].copy()
        if sub.empty:
            raise ValueError(f"Client '{client}' not found in DataFrame.")
        sub["rtt_ms"] = (
            pd.to_numeric(sub["rtt_download_sec"], errors="coerce") * rtt_factor
        )
        sub["dl_mbps"] = (
            pd.to_numeric(sub["download_throughput_bps"], errors="coerce") * dl_factor
        )
        sub = sub.dropna(subset=["rtt_ms", "dl_mbps"])
        if sub.empty:
            raise ValueError(f"No valid (RTT, throughput) pairs for client='{client}'.")

        sub["cluster"] = sub["server"].map(SERVER_CLUSTERS).fillna("Misto (server07)")
        for draw_idx, cluster_name in enumerate(_CLUSTER_DRAW_ORDER):
            color, marker = _CLUSTER_STYLE[cluster_name]
            part = sub[sub["cluster"] == cluster_name]
            if not part.empty:
                ax.scatter(
                    part["rtt_ms"],
                    part["dl_mbps"],
                    c=color,
                    marker=marker,
                    s=26,
                    alpha=0.65,
                    edgecolors="white",
                    linewidths=0.35,
                    zorder=2 + draw_idx,
                )

        rho, _ = stats.spearmanr(sub["rtt_ms"], sub["dl_mbps"])
        ax.text(
            0.97,
            0.96,
            f"n = {len(sub)}\nSpearman ρ = {rho:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9.5,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "#CCCCCC",
            },
        )
        ax.set_title(f"{client} — Throughput vs. RTT de Download")
        ax.set_xlabel(_metric_label("rtt_download_sec"))
        ax.set_ylabel(_metric_label("download_throughput_bps"))

    cluster_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color="w",
            markerfacecolor=color,
            markeredgecolor="white",
            markersize=7.5,
            label=cluster_name,
        )
        for cluster_name, (color, marker) in _CLUSTER_STYLE.items()
    ]
    fig.legend(
        handles=cluster_handles,
        loc="outside lower center",
        ncol=len(cluster_handles),
        frameon=True,
        framealpha=0.94,
    )
    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Relação Throughput vs. RTT de Download por Cluster de Servidor: {clients_label}",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def generate_eda_figures(
    df: pd.DataFrame | None = None,
    clean_path: Path | str = PROCESSED_CSV_PATH,
    figures_dir: Path | str = FIGURES_DIR,
) -> dict[str, Path]:
    """Generate all Section 3.1 exploratory figures into reports/figures/."""
    source_df = pd.read_csv(clean_path) if df is None else df
    out_dir = Path(figures_dir)
    return {
        "hist_throughput": plot_eda_histograms_throughput(
            source_df,
            out_path=out_dir / "eda_hist_throughput_client13_vs_client10.png",
        ),
        "hist_rtt": plot_eda_histograms_rtt(
            source_df,
            out_path=out_dir / "eda_hist_rtt_client13_vs_client10.png",
        ),
        "hist_packet_loss": plot_eda_histograms_packet_loss(
            source_df,
            out_path=out_dir / "eda_hist_packet_loss_client13_vs_client10.png",
        ),
        "box_selected": plot_eda_boxplots_selected(
            source_df,
            out_path=out_dir / "eda_box_metrics_client13_vs_client10.png",
        ),
        "box_overview": plot_eda_boxplots_overview(
            source_df,
            out_path=out_dir / "eda_box_overview_clientes_servidores.png",
        ),
        "scatter_dl_rtt": plot_eda_scatter_throughput_vs_rtt(
            source_df,
            out_path=out_dir / "eda_scatter_throughput_vs_rtt_client13_vs_client10.png",
        ),
    }


_MLE_METRIC_TITLES: dict[str, tuple[str, str, str]] = {
    "download_throughput_bps": (
        "diag_download_throughput",
        "Throughput de Download",
        "Gamma(k, β)",
    ),
    "upload_throughput_bps": (
        "diag_upload_throughput",
        "Throughput de Upload",
        "Gamma(k, β)",
    ),
    "rtt_download_sec": ("diag_rtt_download", "RTT de Download", "Normal(μ, σ²)"),
    "rtt_upload_sec": ("diag_rtt_upload", "RTT de Upload", "Normal(μ, σ²)"),
    "packet_loss_percent": (
        "diag_packet_loss",
        "Perda de Pacotes",
        "Binomial(n_t, p)",
    ),
}


def _add_mle_zoom_inset(
    ax: plt.Axes,
    values: np.ndarray,
    pdf_fn: Callable[[np.ndarray], np.ndarray],
    bar_color: str,
    right_bounds: tuple[float, float, float, float] = (0.44, 0.22, 0.50, 0.48),
) -> None:
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    p01, p99_core = np.quantile(values, [0.01, 0.99])
    if (
        values.size < 10
        or v_max <= v_min
        or p99_core <= p01
        or (p99_core - p01) >= 0.40 * (v_max - v_min)
    ):
        return
    core = values[(values >= p01) & (values <= p99_core)]
    if core.size < 5:
        return
    median_val = float(np.median(values))
    bounds = (
        [0.12, 0.22, 0.48, 0.48]
        if median_val > 0.5 * (v_min + v_max)
        else list(right_bounds)
    )
    edges = np.linspace(float(p01), float(p99_core), 21)
    bin_width = float(edges[1] - edges[0])
    weights = np.full(core.size, 1.0 / (values.size * bin_width))

    inset_ax = ax.inset_axes(bounds)
    inset_ax.hist(
        core,
        bins=edges,
        weights=weights,
        color=bar_color,
        alpha=0.75,
        edgecolor="white",
        linewidth=0.5,
    )
    x_core = np.linspace(float(p01), float(p99_core), 200)
    inset_ax.plot(x_core, pdf_fn(x_core), color=OKABE_ITO["dark"], linewidth=1.6)
    inset_ax.set_title("Zoom P01–P99", fontsize=9, fontweight="bold")
    inset_ax.tick_params(labelsize=8.5)
    inset_ax.set_facecolor("white")
    inset_ax.grid(True, linestyle="--", alpha=0.3)
    for spine in inset_ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#888888")
        spine.set_linewidth(0.8)


def _plot_continuous_mle_hist(
    ax_hist: plt.Axes,
    vals: np.ndarray,
    x_grid: np.ndarray,
    pdf_fn: Callable[[np.ndarray], np.ndarray],
    bar_color: str,
    curve_label: str,
    xlabel: str,
) -> None:
    ax_hist.hist(
        vals,
        bins=30,
        density=True,
        color=bar_color,
        alpha=0.70,
        edgecolor="white",
        linewidth=0.6,
        label="Empírico",
    )
    ax_hist.plot(
        x_grid,
        pdf_fn(x_grid),
        color=OKABE_ITO["dark"],
        linewidth=2.0,
        label=curve_label,
    )
    ax_hist.set_xlabel(xlabel)
    ax_hist.set_ylabel("Densidade")
    _, y_top = ax_hist.get_ylim()
    ax_hist.set_ylim(0, y_top * 1.24)
    ax_hist.legend(loc="upper center", frameon=True, framealpha=0.94)
    _add_mle_zoom_inset(ax_hist, vals, pdf_fn, bar_color)


def _add_binomial_zero_zoom_inset(
    ax: plt.Axes,
    counts: np.ndarray,
    n_t: int,
    p_hat: float,
    bar_color: str,
    zoom_max: int = 35,
) -> None:
    zoom_core = counts[counts <= zoom_max]
    if zoom_core.size == 0:
        return
    zoom_edges = np.arange(-0.5, zoom_max + 1.5, 1.0)
    zoom_weights = np.full(zoom_core.size, 1.0 / counts.size)
    inset_ax = ax.inset_axes([0.44, 0.22, 0.52, 0.50])
    inset_ax.hist(
        zoom_core,
        bins=zoom_edges,
        weights=zoom_weights,
        color=bar_color,
        alpha=0.78,
        edgecolor="white",
        linewidth=0.4,
    )
    k_zoom = np.arange(0, zoom_max + 1)
    inset_ax.plot(
        k_zoom,
        stats.binom.pmf(k_zoom, n=n_t, p=p_hat),
        color=OKABE_ITO["dark"],
        linewidth=1.5,
        drawstyle="steps-mid",
        marker="o",
        markersize=2.5,
    )
    inset_ax.set_xlim(-0.8, zoom_max + 0.8)
    inset_ax.set_title(f"Zoom x_t ∈ [0, {zoom_max}]", fontsize=9, fontweight="bold")
    inset_ax.tick_params(labelsize=8.5)
    inset_ax.set_facecolor("white")
    inset_ax.grid(True, linestyle="--", alpha=0.3)
    for spine in inset_ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#888888")
        spine.set_linewidth(0.8)


def plot_mle_diagnostics_variable(
    df: pd.DataFrame,
    metric: str,
    clients: Sequence[str] = SELECTED_CLIENTS,
    n_t: int = BINOMIAL_N_T,
    out_path: Path | str | None = None,
) -> Path:
    """Plot len(clients)x2 MLE diagnostics (Hist+PDF/PMF and QQ-plot) for one metric."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    if metric not in MLE_MODEL_SPECS:
        raise ValueError(f"Unsupported metric for MLE diagnostics: '{metric}'.")
    if "client" not in df.columns or metric not in df.columns:
        raise ValueError(f"Missing required column(s) for metric='{metric}'.")

    apply_publication_style()
    model_kind = MLE_MODEL_SPECS[metric]
    slug, display_name, model_label = _MLE_METRIC_TITLES[metric]
    clients_slug = "_vs_".join(clients)
    target_path = (
        Path(out_path)
        if out_path is not None
        else FIGURES_DIR / f"mle_{slug}_{clients_slug}.png"
    )

    fig, axes = plt.subplots(
        len(clients),
        2,
        figsize=(12.0, 3.8 * len(clients)),
        constrained_layout=True,
    )
    axes_2d = np.atleast_2d(axes)

    for row_idx, client in enumerate(clients):
        ax_hist = axes_2d[row_idx, 0]
        ax_qq = axes_2d[row_idx, 1]
        color = _CLIENT_ACCENT_COLORS[row_idx % len(_CLIENT_ACCENT_COLORS)]

        if model_kind == "gamma":
            vals = _extract_client_series(df, client, metric, display_units=True)
            unit = str(DISPLAY_UNIT_SPECS[metric]["unit"])
            xlabel = _metric_label(metric)
            res = fit_gamma_mle(vals, unit=unit)
            x_grid = np.linspace(
                max(float(vals.min()) * 0.92, 1e-9), float(vals.max()) * 1.03, 300
            )

            def gamma_pdf(
                x: np.ndarray, a: float = res.k, sc: float = res.scale
            ) -> np.ndarray:
                return stats.gamma.pdf(x, a=a, loc=0.0, scale=sc)

            curve_label = f"Gamma MLE (k={res.k:.2f}, β={res.beta:.4f} 1/{unit})"
            _plot_continuous_mle_hist(
                ax_hist, vals, x_grid, gamma_pdf, color, curve_label, xlabel
            )

            probs = (np.arange(1, vals.size + 1) - 0.5) / vals.size
            emp_q = np.sort(vals)
            theo_q = stats.gamma.ppf(probs, a=res.k, loc=0.0, scale=res.scale)
            qq_xlabel = f"Quantis Teóricos — Gamma ({unit})"
            qq_ylabel = f"Quantis Empíricos ({unit})"

        elif model_kind == "normal":
            vals = _extract_client_series(df, client, metric, display_units=True)
            unit = str(DISPLAY_UNIT_SPECS[metric]["unit"])
            xlabel = _metric_label(metric)
            res_n = fit_normal_mle(vals, unit=unit)
            x_lo = min(0.0, float(vals.min()))
            x_hi = float(vals.max()) * 1.05
            x_grid = np.linspace(x_lo, x_hi, 300)

            def normal_pdf(
                x: np.ndarray, mu: float = res_n.mu, sg: float = res_n.sigma
            ) -> np.ndarray:
                return stats.norm.pdf(x, loc=mu, scale=sg)

            curve_label = f"Normal MLE (μ={res_n.mu:.2f}, σ={res_n.sigma:.2f} {unit})"
            _plot_continuous_mle_hist(
                ax_hist, vals, x_grid, normal_pdf, color, curve_label, xlabel
            )

            probs = (np.arange(1, vals.size + 1) - 0.5) / vals.size
            emp_q = np.sort(vals)
            theo_q = stats.norm.ppf(probs, loc=res_n.mu, scale=res_n.sigma)
            qq_xlabel = f"Quantis Teóricos — Normal ({unit})"
            qq_ylabel = f"Quantis Empíricos ({unit})"

        else:
            raw_pct = _extract_client_series(df, client, metric, display_units=True)
            res_b = fit_binomial_mle(raw_pct / 100.0, n_t=n_t)
            counts = loss_percent_to_counts(raw_pct, n_t=n_t)
            ppf_999 = stats.binom.ppf(0.999, n_t, res_b.p_hat)
            k_max = max(
                int(counts.max()),
                int(ppf_999) if np.isfinite(ppf_999) else 0,
                1,
            )
            step = max(1, math.ceil((k_max + 1) / 40))
            bin_edges = np.arange(-0.5, k_max + step + 0.5, step)
            k_grid = np.arange(0, k_max + 1)
            pmf = stats.binom.pmf(k_grid, n=n_t, p=res_b.p_hat)
            curve_label = f"Binomial MLE (p̂={res_b.p_hat:.4f}, n_t={n_t})"
            ax_hist.hist(
                counts,
                bins=bin_edges,
                density=True,
                color=color,
                alpha=0.70,
                edgecolor="white",
                linewidth=0.6,
                label="Empírico",
            )
            pmf_kwargs: dict[str, object] = {
                "color": OKABE_ITO["dark"],
                "linewidth": 2.0,
                "drawstyle": "steps-mid",
                "label": curve_label,
            }
            if k_max <= 40:
                pmf_kwargs["marker"] = "o"
                pmf_kwargs["markersize"] = 3.5
            ax_hist.plot(k_grid, pmf, **pmf_kwargs)
            ax_hist.set_xlabel(f"Contagem de Pacotes Perdidos x_t (n_t = {n_t})")
            ax_hist.set_ylabel("Probabilidade / Densidade")
            _, y_top = ax_hist.get_ylim()
            ax_hist.set_ylim(0, y_top * 1.24)
            ax_hist.legend(loc="upper center", frameon=True, framealpha=0.94)
            if float((counts == 0).mean()) >= 0.10 and k_max > 40:
                _add_binomial_zero_zoom_inset(
                    ax_hist, counts, n_t=n_t, p_hat=res_b.p_hat, bar_color=color
                )

            probs = (np.arange(1, counts.size + 1) - 0.5) / counts.size
            emp_q = np.sort(counts.astype(float))
            theo_q = stats.binom.ppf(probs, n=n_t, p=res_b.p_hat)
            qq_xlabel = f"Quantis Teóricos — Binomial (contagem, n_t={n_t})"
            qq_ylabel = f"Quantis Empíricos (contagem, n_t={n_t})"

        n_obs = emp_q.size
        ax_hist.set_title(f"{client} — Ajuste {model_label} (n={n_obs})")

        ax_qq.scatter(
            theo_q,
            emp_q,
            color=color,
            s=18,
            alpha=0.65,
            edgecolors="white",
            linewidths=0.35,
            label="Dados empíricos",
        )
        lo = min(float(theo_q.min()), float(emp_q.min()))
        hi = max(float(theo_q.max()), float(emp_q.max()))
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        ax_qq.plot(
            [lo, hi],
            [lo, hi],
            color=OKABE_ITO["dark"],
            linestyle="--",
            linewidth=1.6,
            label="Identidade (y = x)",
        )
        y_lo, y_hi = ax_qq.get_ylim()
        y_span = max(y_hi - y_lo, 1.0)
        ax_qq.set_ylim(y_lo, y_hi + 0.22 * y_span)
        ax_qq.set_title(f"{client} — QQ-plot {model_label}")
        ax_qq.set_xlabel(qq_xlabel)
        ax_qq.set_ylabel(qq_ylabel)
        ax_qq.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94)

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Diagnóstico MLE ({model_label}) — {display_name}: {clients_label}",
        fontsize=13,
    )
    return _save_figure(fig, target_path)


def generate_mle_figures(
    df: pd.DataFrame | None = None,
    clean_path: Path | str = PROCESSED_CSV_PATH,
    figures_dir: Path | str = FIGURES_DIR,
    clients: Sequence[str] = SELECTED_CLIENTS,
    n_t: int = BINOMIAL_N_T,
) -> dict[str, Path]:
    """Generate all Section 3.2 MLE diagnostic figures into reports/figures/."""
    source_df = pd.read_csv(clean_path) if df is None else df
    out_dir = Path(figures_dir)
    clients_slug = "_vs_".join(clients)
    exported: dict[str, Path] = {}
    for metric, (slug, _, _) in _MLE_METRIC_TITLES.items():
        exported[slug] = plot_mle_diagnostics_variable(
            source_df,
            metric=metric,
            clients=clients,
            n_t=n_t,
            out_path=out_dir / f"mle_{slug}_{clients_slug}.png",
        )
    return exported


def _bayes_split_client(
    df: pd.DataFrame,
    client: str,
    train_frac: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if "client" not in df.columns or "timestamp" not in df.columns:
        raise ValueError("DataFrame must contain 'client' and 'timestamp' columns.")
    sub_df = df.loc[df["client"] == client]
    if sub_df.empty:
        raise ValueError(f"Client '{client}' not found in DataFrame.")
    ordered = sub_df.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], utc=True)
    return temporal_train_test_split(ordered, train_frac=train_frac)


def _plot_posterior_comparison_panel(
    ax: plt.Axes,
    x_grid: np.ndarray,
    pdf_weak: np.ndarray,
    pdf_inf: np.ndarray,
    mle_val: float,
    weak_mean: float,
    inf_mean: float,
    color_weak: str,
    title: str,
    xlabel: str,
    param_symbol: str,
    fmt: str = ".2f",
) -> None:
    ax.plot(
        x_grid,
        pdf_weak,
        color=color_weak,
        linewidth=2.1,
        label=f"Posterior fraca ({param_symbol}={weak_mean:{fmt}})",
    )
    ax.plot(
        x_grid,
        pdf_inf,
        color=OKABE_ITO["purple"],
        linestyle="--",
        linewidth=2.0,
        label=f"Posterior informativa ({param_symbol}={inf_mean:{fmt}})",
    )
    ax.axvline(
        mle_val,
        color=OKABE_ITO["dark"],
        linestyle=":",
        linewidth=1.8,
        ymax=0.82,
        label=f"MLE treino ({param_symbol}̂={mle_val:{fmt}})",
    )
    _, y_top = ax.get_ylim()
    ax.set_ylim(0.0, y_top * 1.30)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Densidade a Posteriori")
    ax.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=8.8)


def plot_bayes_posterior_rtt_loss(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    n_t: int = BINOMIAL_N_T,
    out_path: Path | str = FIGURES_DIR
    / "bayes_posterior_rtt_loss_client13_vs_client10.png",
) -> Path:
    """Plot weak vs. informative posteriors for RTT mean (ms) and packet loss p."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    apply_publication_style()
    fig, axes = plt.subplots(
        3, len(clients), figsize=(11.8, 10.6), constrained_layout=True
    )
    axes_2d = np.atleast_2d(axes)

    rtt_metrics = (
        ("rtt_download_sec", "RTT Download — μ (ms)"),
        ("rtt_upload_sec", "RTT Upload — μ (ms)"),
    )
    for col_idx, client in enumerate(clients):
        train_df, test_df = _bayes_split_client(df, client, train_frac)
        color = _CLIENT_ACCENT_COLORS[col_idx % len(_CLIENT_ACCENT_COLORS)]

        for row_idx, (metric, label) in enumerate(rtt_metrics):
            factor = float(DISPLAY_UNIT_SPECS[metric]["factor"])
            tr_vals = pd.to_numeric(train_df[metric], errors="raise") * factor
            te_vals = pd.to_numeric(test_df[metric], errors="raise") * factor
            p_w = BAYES_PRIORS_DISPLAY["weak"]["normal"]
            p_i = BAYES_PRIORS_DISPLAY["informative"]["normal"]
            res_w = fit_normal_normal_bayes(
                tr_vals,
                te_vals,
                p_w["mu_0"],
                p_w["tau0_2"],
                unit="ms",
                prior_regime="weak",
            )
            res_i = fit_normal_normal_bayes(
                tr_vals,
                te_vals,
                p_i["mu_0"],
                p_i["tau0_2"],
                unit="ms",
                prior_regime="informative",
            )
            std_w = math.sqrt(res_w.tau_n2)
            std_i = math.sqrt(res_i.tau_n2)
            lo = min(res_w.mu_n - 4.0 * std_w, res_i.mu_n - 4.0 * std_i)
            hi = max(res_w.mu_n + 4.0 * std_w, res_i.mu_n + 4.0 * std_i)
            x_grid = np.linspace(lo, hi, 400)
            _plot_posterior_comparison_panel(
                axes_2d[row_idx, col_idx],
                x_grid,
                stats.norm.pdf(x_grid, loc=res_w.mu_n, scale=std_w),
                stats.norm.pdf(x_grid, loc=res_i.mu_n, scale=std_i),
                mle_val=res_w.mle_train_mu,
                weak_mean=res_w.mu_n,
                inf_mean=res_i.mu_n,
                color_weak=color,
                title=f"{client} — Posterior {label.split('—')[0].strip()} (n_treino={res_w.n_train})",
                xlabel=f"Parâmetro {label}",
                param_symbol="μ",
                fmt=".2f",
            )

        tr_loss = pd.to_numeric(train_df["packet_loss_percent"], errors="raise") / 100.0
        te_loss = pd.to_numeric(test_df["packet_loss_percent"], errors="raise") / 100.0
        b_w = BAYES_PRIORS_DISPLAY["weak"]["binomial"]
        b_i = BAYES_PRIORS_DISPLAY["informative"]["binomial"]
        res_bw = fit_beta_binomial_bayes(
            tr_loss, te_loss, b_w["a_0"], b_w["b_0"], n_t=n_t, prior_regime="weak"
        )
        res_bi = fit_beta_binomial_bayes(
            tr_loss,
            te_loss,
            b_i["a_0"],
            b_i["b_0"],
            n_t=n_t,
            prior_regime="informative",
        )
        std_bw = math.sqrt(res_bw.post_var)
        std_bi = math.sqrt(res_bi.post_var)
        lo_p = max(
            0.0, min(res_bw.post_mean - 4.0 * std_bw, res_bi.post_mean - 4.0 * std_bi)
        )
        hi_p = min(
            1.0, max(res_bw.post_mean + 4.0 * std_bw, res_bi.post_mean + 4.0 * std_bi)
        )
        x_p = np.linspace(lo_p, hi_p, 400)
        _plot_posterior_comparison_panel(
            axes_2d[2, col_idx],
            x_p,
            stats.beta.pdf(x_p, a=res_bw.a_n, b=res_bw.b_n),
            stats.beta.pdf(x_p, a=res_bi.a_n, b=res_bi.b_n),
            mle_val=res_bw.mle_train_p,
            weak_mean=res_bw.post_mean,
            inf_mean=res_bi.post_mean,
            color_weak=color,
            title=f"{client} — Posterior Perda p (n_tot={res_bw.n_tot:,})",
            xlabel="Probabilidade de Perda p (fração [0, 1])",
            param_symbol="p",
            fmt=".4f",
        )

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Sensibilidade da Posterior (Prior Fraca vs. Informativa) — RTT e Perda: {clients_label}",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def plot_bayes_posterior_throughput(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    out_path: Path | str = FIGURES_DIR
    / "bayes_posterior_throughput_client13_vs_client10.png",
) -> Path:
    """Plot weak vs. informative Gamma posteriors for throughput rate beta (Mbps^-1)."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    apply_publication_style()
    fig, axes = plt.subplots(
        2, len(clients), figsize=(11.8, 7.6), constrained_layout=True
    )
    axes_2d = np.atleast_2d(axes)

    tp_metrics = (
        ("download_throughput_bps", "Download"),
        ("upload_throughput_bps", "Upload"),
    )
    g_w = BAYES_PRIORS_DISPLAY["weak"]["gamma"]
    g_i = BAYES_PRIORS_DISPLAY["informative"]["gamma"]

    for col_idx, client in enumerate(clients):
        train_df, test_df = _bayes_split_client(df, client, train_frac)
        color = _CLIENT_ACCENT_COLORS[col_idx % len(_CLIENT_ACCENT_COLORS)]

        for row_idx, (metric, short_name) in enumerate(tp_metrics):
            factor = float(DISPLAY_UNIT_SPECS[metric]["factor"])
            tr_vals = pd.to_numeric(train_df[metric], errors="raise") * factor
            te_vals = pd.to_numeric(test_df[metric], errors="raise") * factor
            res_w = fit_gamma_gamma_bayes(
                tr_vals,
                te_vals,
                g_w["a_0"],
                g_w["b_0"],
                unit="Mbps",
                prior_regime="weak",
            )
            res_i = fit_gamma_gamma_bayes(
                tr_vals,
                te_vals,
                g_i["a_0"],
                g_i["b_0"],
                unit="Mbps",
                prior_regime="informative",
            )
            std_w = math.sqrt(res_w.post_beta_var)
            std_i = math.sqrt(res_i.post_beta_var)
            lo = max(
                1e-9,
                min(
                    res_w.post_beta_mean - 4.0 * std_w,
                    res_i.post_beta_mean - 4.0 * std_i,
                ),
            )
            hi = max(
                res_w.post_beta_mean + 4.0 * std_w, res_i.post_beta_mean + 4.0 * std_i
            )
            x_grid = np.linspace(lo, hi, 400)
            _plot_posterior_comparison_panel(
                axes_2d[row_idx, col_idx],
                x_grid,
                stats.gamma.pdf(x_grid, a=res_w.a_n, loc=0.0, scale=1.0 / res_w.b_n),
                stats.gamma.pdf(x_grid, a=res_i.a_n, loc=0.0, scale=1.0 / res_i.b_n),
                mle_val=res_w.mle_train_beta,
                weak_mean=res_w.post_beta_mean,
                inf_mean=res_i.post_beta_mean,
                color_weak=color,
                title=f"{client} — Posterior β ({short_name}, k={res_w.k_fixed:.2f})",
                xlabel="Taxa β (Mbps⁻¹)",
                param_symbol="β",
                fmt=".4f",
            )

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Sensibilidade da Posterior Gamma para Taxa β (Mbps⁻¹): {clients_label}",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def _plot_continuous_predictive_panel(
    ax: plt.Axes,
    test_vals: np.ndarray,
    x_grid: np.ndarray,
    pred_pdf_fn: Callable[[np.ndarray], np.ndarray],
    pred_mean: float,
    pred_std: float,
    test_mean: float,
    test_std: float,
    bar_color: str,
    title: str,
    xlabel: str,
    curve_label: str,
    unit: str,
) -> None:
    ax.hist(
        test_vals,
        bins=25,
        density=True,
        color=bar_color,
        alpha=0.68,
        edgecolor="white",
        linewidth=0.6,
        label="Dados de teste (30%)",
    )
    ax.plot(
        x_grid,
        pred_pdf_fn(x_grid),
        color=OKABE_ITO["dark"],
        linewidth=2.0,
        label=curve_label,
    )
    ax.axvline(
        pred_mean,
        color=OKABE_ITO["dark"],
        linestyle="--",
        linewidth=1.5,
        ymax=0.80,
        label=f"E[novo|D]={pred_mean:.2f}",
    )
    ax.axvline(
        test_mean,
        color=OKABE_ITO["green"],
        linestyle="-",
        linewidth=1.6,
        ymax=0.80,
        label=f"Média teste={test_mean:.2f}",
    )
    _, y_top = ax.get_ylim()
    ax.set_ylim(0.0, y_top * 1.28)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Densidade")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=8.4)
    _add_mle_zoom_inset(
        ax,
        test_vals,
        pred_pdf_fn,
        bar_color,
        right_bounds=(0.44, 0.13, 0.51, 0.40),
    )

    stats_text = (
        f"Pred: {pred_mean:.2f} ± {pred_std:.2f} {unit}\n"
        f"Teste: {test_mean:.2f} ± {test_std:.2f} {unit}"
    )
    ax.text(
        0.97,
        0.78,
        stats_text,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "white",
            "alpha": 0.90,
            "edgecolor": "#CCCCCC",
        },
    )


def plot_bayes_predictive_throughput(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    out_path: Path | str = FIGURES_DIR
    / "bayes_pred_throughput_client13_vs_client10.png",
) -> Path:
    """Plot Gamma-Gamma Beta-prime posterior predictive vs. 30% chronological test data."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    apply_publication_style()
    fig, axes = plt.subplots(
        2, len(clients), figsize=(12.0, 7.8), constrained_layout=True
    )
    axes_2d = np.atleast_2d(axes)

    tp_metrics = (
        ("download_throughput_bps", "Download"),
        ("upload_throughput_bps", "Upload"),
    )
    g_w = BAYES_PRIORS_DISPLAY["weak"]["gamma"]

    for col_idx, client in enumerate(clients):
        train_df, test_df = _bayes_split_client(df, client, train_frac)
        color = _CLIENT_ACCENT_COLORS[col_idx % len(_CLIENT_ACCENT_COLORS)]

        for row_idx, (metric, short_name) in enumerate(tp_metrics):
            factor = float(DISPLAY_UNIT_SPECS[metric]["factor"])
            tr_vals = pd.to_numeric(train_df[metric], errors="raise") * factor
            te_vals = (
                pd.to_numeric(test_df[metric], errors="raise")
                .dropna()
                .to_numpy(dtype=float)
                * factor
            )
            res = fit_gamma_gamma_bayes(
                tr_vals,
                te_vals,
                g_w["a_0"],
                g_w["b_0"],
                unit="Mbps",
                prior_regime="weak",
            )
            x_grid = np.linspace(
                max(float(te_vals.min()) * 0.90, 1e-6),
                float(te_vals.max()) * 1.05,
                320,
            )

            def betaprime_pdf(
                x: np.ndarray,
                k_val: float = res.k_fixed,
                a_val: float = res.a_n,
                b_val: float = res.b_n,
            ) -> np.ndarray:
                return stats.betaprime.pdf(x, a=k_val, b=a_val, scale=b_val)

            _plot_continuous_predictive_panel(
                axes_2d[row_idx, col_idx],
                te_vals,
                x_grid,
                betaprime_pdf,
                pred_mean=res.pred_mean,
                pred_std=math.sqrt(res.pred_var),
                test_mean=res.test_mean,
                test_std=math.sqrt(res.test_var),
                bar_color=color,
                title=f"{client} — Preditiva {short_name} (n_teste={res.n_test})",
                xlabel=_metric_label(metric),
                curve_label="Preditiva Beta-prime",
                unit="Mbps",
            )

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Posterior Predictive (Gama–Gama) vs. Teste 30% — Throughput: {clients_label}",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def plot_bayes_predictive_rtt(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    out_path: Path | str = FIGURES_DIR / "bayes_pred_rtt_client13_vs_client10.png",
) -> Path:
    """Plot Normal-Normal posterior predictive vs. 30% chronological test data."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    apply_publication_style()
    fig, axes = plt.subplots(
        2, len(clients), figsize=(12.0, 7.8), constrained_layout=True
    )
    axes_2d = np.atleast_2d(axes)

    rtt_metrics = (
        ("rtt_download_sec", "RTT Download"),
        ("rtt_upload_sec", "RTT Upload"),
    )
    n_w = BAYES_PRIORS_DISPLAY["weak"]["normal"]

    for col_idx, client in enumerate(clients):
        train_df, test_df = _bayes_split_client(df, client, train_frac)
        color = _CLIENT_ACCENT_COLORS[col_idx % len(_CLIENT_ACCENT_COLORS)]

        for row_idx, (metric, short_name) in enumerate(rtt_metrics):
            factor = float(DISPLAY_UNIT_SPECS[metric]["factor"])
            tr_vals = pd.to_numeric(train_df[metric], errors="raise") * factor
            te_vals = (
                pd.to_numeric(test_df[metric], errors="raise")
                .dropna()
                .to_numpy(dtype=float)
                * factor
            )
            res = fit_normal_normal_bayes(
                tr_vals,
                te_vals,
                n_w["mu_0"],
                n_w["tau0_2"],
                unit="ms",
                prior_regime="weak",
            )
            pred_std = math.sqrt(res.pred_var)
            x_grid = np.linspace(
                min(0.0, float(te_vals.min())), float(te_vals.max()) * 1.05, 320
            )

            def norm_pred_pdf(
                x: np.ndarray, m: float = res.pred_mean, s: float = pred_std
            ) -> np.ndarray:
                return stats.norm.pdf(x, loc=m, scale=s)

            _plot_continuous_predictive_panel(
                axes_2d[row_idx, col_idx],
                te_vals,
                x_grid,
                norm_pred_pdf,
                pred_mean=res.pred_mean,
                pred_std=pred_std,
                test_mean=res.test_mean,
                test_std=math.sqrt(res.test_var),
                bar_color=color,
                title=f"{client} — Preditiva {short_name} (n_teste={res.n_test})",
                xlabel=_metric_label(metric),
                curve_label="Preditiva Normal",
                unit="ms",
            )

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Posterior Predictive (Normal–Normal) vs. Teste 30% — RTT: {clients_label}",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def plot_bayes_predictive_packet_loss(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    n_t: int = BINOMIAL_N_T,
    out_path: Path | str = FIGURES_DIR
    / "bayes_pred_packet_loss_client13_vs_client10.png",
) -> Path:
    """Plot Beta-Binomial posterior predictive PMF vs. 30% chronological test counts."""
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    apply_publication_style()
    fig, axes = plt.subplots(
        1, len(clients), figsize=(12.0, 4.9), constrained_layout=True
    )
    axes_1d = np.atleast_1d(axes)
    b_w = BAYES_PRIORS_DISPLAY["weak"]["binomial"]

    for idx, client in enumerate(clients):
        ax = axes_1d[idx]
        train_df, test_df = _bayes_split_client(df, client, train_frac)
        tr_frac = pd.to_numeric(train_df["packet_loss_percent"], errors="raise") / 100.0
        te_pct = (
            pd.to_numeric(test_df["packet_loss_percent"], errors="raise")
            .dropna()
            .to_numpy(dtype=float)
        )
        res = fit_beta_binomial_bayes(
            tr_frac,
            te_pct / 100.0,
            b_w["a_0"],
            b_w["b_0"],
            n_t=n_t,
            prior_regime="weak",
        )
        counts = loss_percent_to_counts(te_pct, n_t=n_t)
        color = _CLIENT_ACCENT_COLORS[idx % len(_CLIENT_ACCENT_COLORS)]

        ppf_999 = stats.betabinom.ppf(0.999, n_t, res.a_n, res.b_n)
        k_max = max(
            int(counts.max()),
            int(ppf_999) if np.isfinite(ppf_999) else 0,
            1,
        )
        step = max(1, math.ceil((k_max + 1) / 35))
        bin_edges = np.arange(-0.5, k_max + step + 0.5, step)
        k_grid = np.arange(0, k_max + 1)
        pmf = stats.betabinom.pmf(k_grid, n=n_t, a=res.a_n, b=res.b_n)

        ax.hist(
            counts,
            bins=bin_edges,
            density=True,
            color=color,
            alpha=0.68,
            edgecolor="white",
            linewidth=0.6,
            label="Dados de teste (30%)",
        )
        ax.plot(
            k_grid,
            pmf,
            color=OKABE_ITO["dark"],
            linewidth=2.0,
            drawstyle="steps-mid",
            label="Preditiva Beta–Binomial",
        )
        ax.axvline(
            res.pred_count_mean,
            color=OKABE_ITO["dark"],
            linestyle="--",
            linewidth=1.5,
            ymax=0.78,
            label=f"E[X_novo|D]={res.pred_count_mean:.1f}",
        )
        ax.axvline(
            res.test_count_mean,
            color=OKABE_ITO["green"],
            linestyle="-",
            linewidth=1.6,
            ymax=0.78,
            label=f"Média teste={res.test_count_mean:.1f}",
        )
        _, y_top = ax.get_ylim()
        ax.set_ylim(0.0, y_top * 1.28)
        ax.set_title(f"{client} — Preditiva Perda (n_teste={res.n_test}, n_t={n_t})")
        ax.set_xlabel(f"Contagem de Pacotes Perdidos X_t (n_t = {n_t})")
        ax.set_ylabel("Probabilidade / Densidade")
        ax.legend(
            loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=8.4
        )

        pred_std = math.sqrt(res.pred_count_var)
        test_std = math.sqrt(res.test_count_var)
        stats_text = (
            f"Pred: {res.pred_count_mean:.1f} ± {pred_std:.1f} ({100 * res.pred_frac_mean:.2f}%)\n"
            f"Teste: {res.test_count_mean:.1f} ± {test_std:.1f} ({100 * res.test_frac_mean:.2f}%)"
        )
        ax.text(
            0.97,
            0.73,
            stats_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "white",
                "alpha": 0.90,
                "edgecolor": "#CCCCCC",
            },
        )

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Posterior Predictive (Beta–Binomial, n_t={n_t}) vs. Teste 30%: {clients_label}",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def generate_bayes_figures(
    df: pd.DataFrame | None = None,
    clean_path: Path | str = PROCESSED_CSV_PATH,
    figures_dir: Path | str = FIGURES_DIR,
    clients: Sequence[str] = SELECTED_CLIENTS,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    n_t: int = BINOMIAL_N_T,
) -> dict[str, Path]:
    """Generate all Section 3.3 Bayesian posterior and predictive figures into reports/figures/."""
    source_df = pd.read_csv(clean_path) if df is None else df
    out_dir = Path(figures_dir)
    clients_slug = "_vs_".join(clients)
    return {
        "bayes_posterior_rtt_loss": plot_bayes_posterior_rtt_loss(
            source_df,
            clients=clients,
            train_frac=train_frac,
            n_t=n_t,
            out_path=out_dir / f"bayes_posterior_rtt_loss_{clients_slug}.png",
        ),
        "bayes_posterior_throughput": plot_bayes_posterior_throughput(
            source_df,
            clients=clients,
            train_frac=train_frac,
            out_path=out_dir / f"bayes_posterior_throughput_{clients_slug}.png",
        ),
        "bayes_pred_throughput": plot_bayes_predictive_throughput(
            source_df,
            clients=clients,
            train_frac=train_frac,
            out_path=out_dir / f"bayes_pred_throughput_{clients_slug}.png",
        ),
        "bayes_pred_rtt": plot_bayes_predictive_rtt(
            source_df,
            clients=clients,
            train_frac=train_frac,
            out_path=out_dir / f"bayes_pred_rtt_{clients_slug}.png",
        ),
        "bayes_pred_packet_loss": plot_bayes_predictive_packet_loss(
            source_df,
            clients=clients,
            train_frac=train_frac,
            n_t=n_t,
            out_path=out_dir / f"bayes_pred_packet_loss_{clients_slug}.png",
        ),
    }


def plot_lrt_group_comparison(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    alpha: float = DEFAULT_ALPHA,
    out_path: Path | str = FIGURES_DIR
    / "lrt_group_comparison_client13_vs_client10.png",
) -> Path:
    """Plot 2x2 H0 (pooled) vs H1 (per-client) LRT fits for throughput and RTT."""
    if len(clients) != 2:
        raise ValueError(
            f"Expected exactly 2 clients for LRT plot, got {len(clients)}."
        )
    apply_publication_style()
    client_a, client_b = clients[0], clients[1]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    panel_titles = {
        "download_throughput_bps": "Throughput Download (Principal)",
        "rtt_download_sec": "RTT Download (Principal)",
        "upload_throughput_bps": "Throughput Upload (Complementar)",
        "rtt_upload_sec": "RTT Upload (Complementar)",
    }

    for idx, (metric, model_kind, _role) in enumerate(LRT_TEST_SPECS):
        ax = axes[idx // 2, idx % 2]
        vals_a = _extract_client_series(df, client_a, metric, display_units=True)
        vals_b = _extract_client_series(df, client_b, metric, display_units=True)
        unit = str(DISPLAY_UNIT_SPECS[metric]["unit"])
        vals_pool = np.concatenate([vals_a, vals_b])

        if model_kind == "gamma":
            res = lrt_gamma_throughput(vals_a, vals_b, alpha=alpha, unit=unit)
            x_min = max(float(np.min(vals_pool)) * 0.90, 1e-6)
            x_max = float(np.max(vals_pool)) * 1.04
            x_grid = np.linspace(x_min, x_max, 350)
            pdf_a = stats.gamma.pdf(
                x_grid, a=res.k_used, loc=0.0, scale=1.0 / res.beta_hat_a
            )
            pdf_b = stats.gamma.pdf(
                x_grid, a=res.k_used, loc=0.0, scale=1.0 / res.beta_hat_b
            )
            pdf_h0 = stats.gamma.pdf(
                x_grid, a=res.k_used, loc=0.0, scale=1.0 / res.beta_hat_h0
            )
        else:
            res_n = lrt_normal_rtt(vals_a, vals_b, alpha=alpha, unit=unit)
            sigma = math.sqrt(res_n.sigma2_used)
            x_min = min(0.0, float(np.min(vals_pool)))
            x_max = float(np.max(vals_pool)) * 1.05
            x_grid = np.linspace(x_min, x_max, 350)
            pdf_a = stats.norm.pdf(x_grid, loc=res_n.mean_a, scale=sigma)
            pdf_b = stats.norm.pdf(x_grid, loc=res_n.mean_b, scale=sigma)
            pdf_h0 = stats.norm.pdf(x_grid, loc=res_n.mean_pooled, scale=sigma)
            res = res_n

        edges = np.linspace(float(np.min(vals_pool)), float(np.max(vals_pool)), 29)
        ax.hist(
            vals_a,
            bins=edges,
            density=True,
            color=OKABE_ITO["blue"],
            alpha=0.35,
            edgecolor="white",
            linewidth=0.4,
            label=f"{client_a} (H₁)",
        )
        ax.hist(
            vals_b,
            bins=edges,
            density=True,
            color=OKABE_ITO["orange"],
            alpha=0.35,
            edgecolor="white",
            linewidth=0.4,
            label=f"{client_b} (H₁)",
        )
        ax.plot(x_grid, pdf_a, color=OKABE_ITO["blue"], linewidth=1.9)
        ax.plot(x_grid, pdf_b, color=OKABE_ITO["orange"], linewidth=1.9)
        ax.plot(
            x_grid,
            pdf_h0,
            color=OKABE_ITO["dark"],
            linestyle="--",
            linewidth=1.8,
            label="Modelo H₀ (combinado)",
        )

        _, y_top = ax.get_ylim()
        ax.set_ylim(0.0, y_top * 1.28)
        ax.set_title(panel_titles[metric])
        ax.set_xlabel(_metric_label(metric))
        ax.set_ylabel("Densidade")
        ax.legend(
            loc="upper center", ncol=3, frameon=True, framealpha=0.94, fontsize=8.3
        )

        p_str = f"{res.p_value:.2e}" if res.p_value < 1e-4 else f"{res.p_value:.4f}"
        verdict = "Rejeita H₀" if res.reject_h0 else "Não rejeita H₀"
        box_text = (
            f"W_obs = {res.w_obs:.2f}\n"
            f"χ²(1, {1 - alpha:.2f}) = {res.chi2_crit:.2f}\n"
            f"p = {p_str} ({verdict})"
        )
        box_x = 0.50 if model_kind == "gamma" else 0.97
        box_ha = "center" if model_kind == "gamma" else "right"
        ax.text(
            box_x,
            0.73,
            box_text,
            transform=ax.transAxes,
            ha=box_ha,
            va="top",
            fontsize=8.5,
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "white",
                "alpha": 0.92,
                "edgecolor": "#CCCCCC",
            },
        )

    fig.suptitle(
        f"Comparação LRT Sob H₀ vs. H₁ — {client_a} vs. {client_b} (α = {alpha:.2f})",
        fontsize=13,
    )
    return _save_figure(fig, out_path)


def plot_lrt_chi2_summary(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    alpha: float = DEFAULT_ALPHA,
    out_path: Path | str = FIGURES_DIR / "lrt_chi2_summary_client13_vs_client10.png",
) -> Path:
    """Plot chi2_1 critical region alongside observed LRT statistics on log scale."""
    lrt_df = fit_lrt_table(df, clients=clients, alpha=alpha, display_units=True)
    apply_publication_style()
    fig, (ax_pdf, ax_bar) = plt.subplots(
        1, 2, figsize=(12.2, 4.8), constrained_layout=True
    )

    chi2_crit = float(lrt_df["chi2_crit"].iloc[0])
    x_grid = np.linspace(0.05, 14.0, 400)
    y_pdf = stats.chi2.pdf(x_grid, df=1)
    ax_pdf.plot(
        x_grid, y_pdf, color=OKABE_ITO["blue"], linewidth=2.1, label="Densidade χ²₁"
    )
    crit_mask = x_grid >= chi2_crit
    ax_pdf.fill_between(
        x_grid[crit_mask],
        0.0,
        y_pdf[crit_mask],
        color=OKABE_ITO["orange"],
        alpha=0.35,
        label=f"Região crítica (α = {alpha:.2f})",
    )
    ax_pdf.axvline(
        chi2_crit,
        color=OKABE_ITO["dark"],
        linestyle="--",
        linewidth=1.8,
        label=f"χ²(1, {1 - alpha:.2f}) = {chi2_crit:.2f}",
    )
    ax_pdf.set_xlim(0.0, 14.0)
    ax_pdf.set_ylim(0.0, float(np.max(y_pdf)) * 1.15)
    ax_pdf.set_title("Distribuição Assintótica Sob H₀ (χ²₁)")
    ax_pdf.set_xlabel("Estatística W = -2 log Λ")
    ax_pdf.set_ylabel("Densidade")
    ax_pdf.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.8)

    short_names = {
        "download_throughput_bps": "Throughput DL\n(Gamma)",
        "rtt_download_sec": "RTT DL\n(Normal)",
        "upload_throughput_bps": "Throughput UL\n(Gamma)",
        "rtt_upload_sec": "RTT UL\n(Normal)",
    }
    labels = [short_names[m] for m in lrt_df["metric"]]
    w_vals = lrt_df["w_obs"].to_numpy(dtype=float)
    p_vals = lrt_df["p_value"].to_numpy(dtype=float)
    bar_colors = [
        OKABE_ITO["blue"] if m.endswith("bps") else OKABE_ITO["purple"]
        for m in lrt_df["metric"]
    ]

    y_pos = np.arange(len(labels))
    ax_bar.barh(
        y_pos,
        np.maximum(w_vals, 1e-6),
        color=bar_colors,
        alpha=0.85,
        edgecolor="white",
        height=0.55,
    )
    ax_bar.axvline(
        chi2_crit,
        color=OKABE_ITO["dark"],
        linestyle="--",
        linewidth=1.8,
        label=f"Limiar crítico = {chi2_crit:.2f}",
    )
    ax_bar.set_xscale("log")
    x_hi = max(float(np.max(w_vals)) * 120.0, chi2_crit * 20.0)
    ax_bar.set_xlim(0.5, x_hi)
    ax_bar.set_yticks(y_pos, labels)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Estatística W_obs (escala log)")
    ax_bar.set_title("Valores Observados vs. Limiar Crítico")
    ax_bar.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.8)

    for idx, (w_val, p_val) in enumerate(zip(w_vals, p_vals)):
        p_txt = f"{p_val:.1e}" if p_val < 1e-4 else f"{p_val:.4f}"
        ax_bar.text(
            max(w_val, 0.6) * 1.25,
            idx,
            f"W = {w_val:.1f} (p = {p_txt})",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=OKABE_ITO["dark"],
        )

    clients_label = " vs. ".join(clients)
    fig.suptitle(
        f"Decisão Estatística dos Testes LRT (df = 1): {clients_label}", fontsize=13
    )
    return _save_figure(fig, out_path)


def generate_lrt_figures(
    df: pd.DataFrame | None = None,
    clean_path: Path | str = PROCESSED_CSV_PATH,
    figures_dir: Path | str = FIGURES_DIR,
    clients: Sequence[str] = SELECTED_CLIENTS,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Path]:
    """Generate all Section 6 LRT comparison and summary figures into reports/figures/."""
    source_df = pd.read_csv(clean_path) if df is None else df
    out_dir = Path(figures_dir)
    clients_slug = "_vs_".join(clients)
    return {
        "lrt_group_comparison": plot_lrt_group_comparison(
            source_df,
            clients=clients,
            alpha=alpha,
            out_path=out_dir / f"lrt_group_comparison_{clients_slug}.png",
        ),
        "lrt_chi2_summary": plot_lrt_chi2_summary(
            source_df,
            clients=clients,
            alpha=alpha,
            out_path=out_dir / f"lrt_chi2_summary_{clients_slug}.png",
        ),
    }


if __name__ == "__main__":
    eda_exported = generate_eda_figures()
    mle_exported = generate_mle_figures()
    bayes_exported = generate_bayes_figures()
    lrt_exported = generate_lrt_figures()
    for name, fig_path in {
        **eda_exported,
        **mle_exported,
        **bayes_exported,
        **lrt_exported,
    }.items():
        print(f"Exported {name}: {fig_path}")
