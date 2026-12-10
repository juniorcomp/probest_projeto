from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

from src.data import (
    DISPLAY_UNIT_SPECS,
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    SELECTED_CLIENTS,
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


if __name__ == "__main__":
    exported = generate_eda_figures()
    for name, fig_path in exported.items():
        print(f"Exported {name}: {fig_path}")
