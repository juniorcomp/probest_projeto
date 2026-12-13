from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from src.data import PROJECT_ROOT, SELECTED_CLIENTS

TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

_METRIC_SHORT: dict[str, str] = {
    "download_throughput_bps": "Throughput DL",
    "upload_throughput_bps": "Throughput UL",
    "rtt_download_sec": "RTT DL",
    "rtt_upload_sec": "RTT UL",
    "packet_loss_percent": "Perda",
}

_DIRECTION_SHORT: dict[str, str] = {
    "download_throughput_bps": "Download",
    "upload_throughput_bps": "Upload",
}

_UNIT_TEX: dict[str, str] = {
    "Mbps": "Mbps",
    "ms": "ms",
    "%": r"\%",
    "contagem (n_t=1000)": "cont.",
}


def _escape_tex(text: str) -> str:
    """Escape LaTeX special characters in plain text cells."""
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
    )
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def _fmt_int_pt(val: float) -> str:
    """Format an integer with pt-BR dot thousands separator."""
    return f"{round(float(val)):,}".replace(",", ".")


def _fmt_pt(val: float, decimals: int = 2) -> str:
    """Format a finite float in pt-BR style (dot thousands, comma decimal)."""
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Cannot format non-finite float in LaTeX table: {val!r}")
    if abs(round(num, decimals)) == 0.0:
        num = 0.0
    formatted = f"{num:,.{decimals}f}"
    return formatted.replace(",", "_").replace(".", ",").replace("_", ".")


def _fmt_pt_math(val: float, decimals: int = 2) -> str:
    """Format a finite float in pt-BR style safe for LaTeX math mode."""
    return _fmt_pt(val, decimals).replace(",", "{,}")


def _fmt_signed_pct(val: float, decimals: int = 1) -> str:
    """Format a percentage delta with explicit sign in pt-BR style."""
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Cannot format non-finite percentage: {val!r}")
    if abs(round(num, decimals)) == 0.0:
        return f"{_fmt_pt(0.0, decimals)}\\%"
    sign = "+" if num > 0 else ""
    return f"{sign}{_fmt_pt(num, decimals)}\\%"


def _fmt_sci_tex(val: float, decimals: int = 2) -> str:
    """Format positive/negative numbers compactly, using scientific notation for extremes."""
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"Cannot format non-finite value: {val!r}")
    if num == 0.0:
        return "0"
    abs_num = abs(num)
    if 1e-3 <= abs_num < 1e5:
        if abs_num < 0.01:
            return _fmt_pt(num, max(decimals, 4))
        return _fmt_pt(num, decimals)
    exp = math.floor(math.log10(abs_num))
    mant = num / (10.0**exp)
    mant_str = _fmt_pt(mant, decimals).replace(",", "{,}")
    return f"${mant_str} \\times 10^{{{exp}}}$"


def _fmt_pvalue_tex(val: float, decimals: int = 2) -> str:
    """Format p-values safely, guarding against underflow to 0.0."""
    num = float(val)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise ValueError(f"Invalid p-value for LaTeX formatting: {val!r}")
    if num == 0.0:
        return r"$< 10^{-300}$"
    return _fmt_sci_tex(num, decimals)


def _fmt_var_tex(val: float) -> str:
    """Format sample variance compactly while preserving readability for small values."""
    num = float(val)
    if abs(num) >= 1000.0:
        return _fmt_pt(num, 1)
    return _fmt_pt(num, 2)


def _fmt_adaptive(val: float, metric: str) -> str:
    """Format metric summary values keeping small loss medians informative."""
    num = float(val)
    if metric == "packet_loss_percent" and 0.0 < abs(num) < 0.05:
        return _fmt_pt(num, 3)
    return _fmt_pt(num, 2)


def _fmt_model_tex(model: str) -> str:
    mapping = {
        "Gamma(k, beta)": r"$\text{Gamma}(k, \beta)$",
        "Normal(mu, sigma2)": r"$\mathcal{N}(\mu, \sigma^2)$",
        "Binomial(n_t, p)": r"$\text{Bin}(n_t, p)$",
        "Gamma-Gamma": "Gama--Gama",
        "Normal-Normal": "Normal--Normal",
        "Beta-Binomial": "Beta--Binomial",
    }
    return mapping.get(model, _escape_tex(model))


def _wrap_tabular(
    colspec: str,
    header: str,
    body_lines: list[str],
    tabcolsep_pt: float = 4.0,
    font_cmd: str = r"\small",
    fit_width: bool = True,
) -> str:
    """Wrap rows inside a booktabs tabular fragment ready for \\input."""
    lines = [
        "% Generated automatically by src/report_tables.py — do not edit manually.",
        "{",
        font_cmd,
        f"\\setlength{{\\tabcolsep}}{{{tabcolsep_pt}pt}}",
    ]
    if fit_width:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.extend(
        [
            f"\\begin{{tabular}}{{{colspec}}}",
            r"\toprule",
            header + r" \\",
            r"\midrule",
            *body_lines,
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    if fit_width:
        lines.append("}%")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _write_tex(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _build_eda_overall_tex(tables_dir: Path) -> str:
    df = pd.read_csv(tables_dir / "eda_overall_display.csv")
    rows: list[str] = []
    for _, r in df.iterrows():
        m = str(r["metric"])
        rng = f"{_fmt_pt(r['min'], 2)} -- {_fmt_pt(r['max'], 2)}"
        cells = [
            _METRIC_SHORT[m],
            _UNIT_TEX[str(r["unit"])],
            _fmt_int_pt(r["n"]),
            _fmt_adaptive(r["mean"], m),
            _fmt_adaptive(r["median"], m),
            _fmt_var_tex(r["var"]),
            _fmt_pt(r["std"], 2),
            _fmt_adaptive(r["p10"], m),
            _fmt_adaptive(r["p90"], m),
            _fmt_adaptive(r["p95"], m),
            _fmt_adaptive(r["p99"], m),
            rng,
        ]
        rows.append(" & ".join(cells) + r" \\")
    header = (
        r"Variável & Unid. & $n$ & Média & Mediana & Var. & DP & "
        r"$P_{10}$ & $P_{90}$ & $P_{95}$ & $P_{99}$ & Mín -- Máx"
    )
    return _wrap_tabular("llrrrrrrrrrr", header, rows, tabcolsep_pt=3.6)


def _build_group_throughput_tex(
    df: pd.DataFrame, group_col: str, group_title: str
) -> str:
    sub = df.loc[
        df["metric"].isin(["download_throughput_bps", "upload_throughput_bps"])
    ].copy()
    groups = list(dict.fromkeys(sub[group_col].astype(str)))
    rows: list[str] = []
    for idx, grp in enumerate(groups):
        grp_df = sub.loc[sub[group_col] == grp]
        for j, (_, r) in enumerate(grp_df.iterrows()):
            grp_cell = f"\\texttt{{{_escape_tex(grp)}}}" if j == 0 else ""
            cells = [
                grp_cell,
                _DIRECTION_SHORT[str(r["metric"])],
                _fmt_int_pt(r["n"]),
                _fmt_pt(r["mean"], 2),
                _fmt_pt(r["median"], 2),
                _fmt_var_tex(r["var"]),
                _fmt_pt(r["std"], 2),
                _fmt_pt(r["p10"], 2),
                _fmt_pt(r["p90"], 2),
            ]
            rows.append(" & ".join(cells) + r" \\")
        if idx < len(groups) - 1:
            rows.append(r"\addlinespace[2pt]")
    header = (
        f"{group_title} & Sentido & $n$ & Média (Mbps) & Mediana & Var. & DP & "
        r"$P_{10}$ & $P_{90}$"
    )
    font_cmd = r"\footnotesize" if group_col == "client" else r"\small"
    return _wrap_tabular(
        "llrrrrrrr",
        header,
        rows,
        tabcolsep_pt=4.0,
        font_cmd=font_cmd,
        fit_width=True,
    )


def _build_group_rtt_loss_tex(
    df: pd.DataFrame, group_col: str, group_title: str
) -> str:
    metrics_order = ["rtt_download_sec", "rtt_upload_sec", "packet_loss_percent"]
    sub = df.loc[df["metric"].isin(metrics_order)].copy()
    groups = list(dict.fromkeys(sub[group_col].astype(str)))
    rows: list[str] = []
    for idx, grp in enumerate(groups):
        grp_df = sub.loc[sub[group_col] == grp]
        for j, (_, r) in enumerate(grp_df.iterrows()):
            m = str(r["metric"])
            grp_cell = f"\\texttt{{{_escape_tex(grp)}}}" if j == 0 else ""
            cells = [
                grp_cell,
                _METRIC_SHORT[m],
                _UNIT_TEX[str(r["unit"])],
                _fmt_adaptive(r["mean"], m),
                _fmt_adaptive(r["median"], m),
                _fmt_var_tex(r["var"]),
                _fmt_pt(r["std"], 2),
                _fmt_adaptive(r["p90"], m),
                _fmt_adaptive(r["p99"], m),
            ]
            rows.append(" & ".join(cells) + r" \\")
        if idx < len(groups) - 1:
            space = "1pt" if group_col == "client" else "2pt"
            rows.append(f"\\addlinespace[{space}]")
    header = (
        f"{group_title} & Variável & Unid. & Média & Mediana & Var. & DP & "
        r"$P_{90}$ & $P_{99}$"
    )
    font_cmd = (
        r"\scriptsize\renewcommand{\arraystretch}{0.92}"
        if group_col == "client"
        else r"\small"
    )
    return _wrap_tabular(
        "lllrrrrrr",
        header,
        rows,
        tabcolsep_pt=3.8,
        font_cmd=font_cmd,
        fit_width=True,
    )


def _build_eda_selected_tex(tables_dir: Path) -> str:
    df = pd.read_csv(tables_dir / "eda_by_client_display.csv")
    clients = list(SELECTED_CLIENTS)
    rows: list[str] = []
    for idx, client in enumerate(clients):
        sub = df.loc[df["client"] == client]
        for j, (_, r) in enumerate(sub.iterrows()):
            m = str(r["metric"])
            cli_cell = f"\\texttt{{{_escape_tex(client)}}}" if j == 0 else ""
            cells = [
                cli_cell,
                _METRIC_SHORT[m],
                _UNIT_TEX[str(r["unit"])],
                _fmt_int_pt(r["n"]),
                _fmt_adaptive(r["mean"], m),
                _fmt_adaptive(r["median"], m),
                _fmt_var_tex(r["var"]),
                _fmt_pt(r["std"], 2),
                _fmt_adaptive(r["p10"], m),
                _fmt_adaptive(r["p90"], m),
                _fmt_adaptive(r["p99"], m),
            ]
            rows.append(" & ".join(cells) + r" \\")
        if idx < len(clients) - 1:
            rows.append(r"\midrule")
    header = (
        r"Cliente & Variável & Unid. & $n$ & Média & Mediana & Var. & DP & "
        r"$P_{10}$ & $P_{90}$ & $P_{99}$"
    )
    return _wrap_tabular("lllrrrrrrrr", header, rows, tabcolsep_pt=3.6)


def _build_eda_temporal_split_tex(tables_dir: Path) -> str:
    df = pd.read_csv(tables_dir / "eda_temporal_split_selected.csv")
    clients = list(SELECTED_CLIENTS)
    rows: list[str] = []
    for idx, client in enumerate(clients):
        sub = df.loc[df["client"] == client]
        for j, (_, r) in enumerate(sub.iterrows()):
            m = str(r["metric"])
            cli_cell = f"\\texttt{{{_escape_tex(client)}}}" if j == 0 else ""
            mean_pair = (
                f"{_fmt_adaptive(r['train_mean'], m)} / "
                f"{_fmt_adaptive(r['test_mean'], m)} "
                f"({_fmt_signed_pct(r['mean_delta_pct'], 1)})"
            )
            med_pair = (
                f"{_fmt_adaptive(r['train_median'], m)} / "
                f"{_fmt_adaptive(r['test_median'], m)} "
                f"({_fmt_signed_pct(r['median_delta_pct'], 1)})"
            )
            cells = [
                cli_cell,
                _METRIC_SHORT[m],
                _UNIT_TEX[str(r["unit"])],
                f"{_fmt_int_pt(r['n_train'])} / {_fmt_int_pt(r['n_test'])}",
                mean_pair,
                med_pair,
            ]
            rows.append(" & ".join(cells) + r" \\")
        if idx < len(clients) - 1:
            rows.append(r"\midrule")
    header = (
        r"Cliente & Variável & Unid. & $n_{\text{tr}} / n_{\text{te}}$ & "
        r"Média Tr. / Te. ($\Delta\%$) & Mediana Tr. / Te. ($\Delta\%$)"
    )
    return _wrap_tabular("lllccc", header, rows, tabcolsep_pt=4.5)


def _build_mle_estimates_tex(tables_dir: Path) -> str:
    df = pd.read_csv(tables_dir / "mle_estimates_display.csv")
    clients = list(SELECTED_CLIENTS)
    rows: list[str] = []
    for idx, client in enumerate(clients):
        sub = df.loc[df["client"] == client]
        for j, (_, r) in enumerate(sub.iterrows()):
            m = str(r["metric"])
            p1_name = str(r["param1_name"])
            p1_val = float(r["param1_value"])
            p2_val = float(r["param2_value"])
            if p1_name == "k":
                p1_str = f"$k = {_fmt_pt_math(p1_val, 2)}$"
                p2_str = f"$\\beta = {_fmt_pt_math(p2_val, 4)}$"
            elif p1_name == "mu":
                p1_str = f"$\\mu = {_fmt_pt_math(p1_val, 2)}$"
                p2_str = f"$\\sigma^2 = {_fmt_pt_math(p2_val, 2)}$"
            else:
                p1_str = f"$p = {_fmt_pt_math(p1_val, 6)}$"
                p2_str = f"$n_t = {_fmt_int_pt(p2_val)}$"
            cli_cell = f"\\texttt{{{_escape_tex(client)}}}" if j == 0 else ""
            mean_pair = f"{_fmt_pt(r['fitted_mean'], 2)} / {_fmt_pt(r['obs_mean'], 2)}"
            var_pair = f"{_fmt_pt(r['fitted_var'], 2)} / {_fmt_pt(r['obs_var'], 2)}"
            cells = [
                cli_cell,
                _METRIC_SHORT[m],
                _fmt_model_tex(str(r["model"])),
                _UNIT_TEX[str(r["unit"])],
                _fmt_int_pt(r["n"]),
                p1_str,
                p2_str,
                mean_pair,
                var_pair,
                _fmt_pt(r["loglik"], 2),
            ]
            rows.append(" & ".join(cells) + r" \\")
        if idx < len(clients) - 1:
            rows.append(r"\midrule")
    header = (
        r"Cliente & Variável & Modelo & Unid. & $n$ & $\hat{\theta}_1$ & "
        r"$\hat{\theta}_2$ & Média Aj./Obs. & Var. Aj./Obs. & $\ell(\hat{\theta})$"
    )
    return _wrap_tabular("llllrllccr", header, rows, tabcolsep_pt=3.8)


def _format_bayes_param(val: float, target: str) -> str:
    if target == "beta" and abs(val) < 0.05:
        return _fmt_pt(val, 5)
    if target == "p":
        return _fmt_pt(val, 5)
    if target == "beta":
        return _fmt_pt(val, 4)
    return _fmt_pt(val, 2)


def _build_bayes_posterior_weak_tex(tables_dir: Path) -> str:
    df = pd.read_csv(tables_dir / "bayes_posterior_display.csv")
    weak = df.loc[df["prior_regime"] == "weak"].copy()
    clients = list(SELECTED_CLIENTS)
    rows: list[str] = []
    for idx, client in enumerate(clients):
        sub = weak.loc[weak["client"] == client]
        for j, (_, r) in enumerate(sub.iterrows()):
            m = str(r["metric"])
            model = str(r["model"])
            target = str(r["target_param_name"])
            if model == "Gamma-Gamma":
                params_str = (
                    f"$k={_fmt_pt_math(r['fixed_param'], 2)}$; "
                    f"$a_n={_fmt_pt_math(r['post_param1'], 1)}$; "
                    f"$b_n={_fmt_pt_math(r['post_param2'], 1)}$"
                )
            elif model == "Normal-Normal":
                params_str = (
                    f"$\\sigma^2={_fmt_pt_math(r['fixed_param'], 2)}$; "
                    f"$\\mu_n={_fmt_pt_math(r['post_param1'], 2)}$; "
                    f"$\\tau_n^2={_fmt_pt_math(r['post_param2'], 3)}$"
                )
            else:
                params_str = (
                    f"$n_t={_fmt_int_pt(r['fixed_param'])}$; "
                    f"$a_n={_fmt_int_pt(r['post_param1'])}$; "
                    f"$b_n={_fmt_int_pt(r['post_param2'])}$"
                )
            post_vs_mle = (
                f"{_format_bayes_param(r['post_param_mean'], target)} / "
                f"{_format_bayes_param(r['mle_train_param'], target)}"
            )
            pred_pair = (
                f"{_fmt_pt(r['pred_mean'], 2)} $\\pm$ {_fmt_pt(r['pred_std'], 2)}"
            )
            test_pair = (
                f"{_fmt_pt(r['test_mean'], 2)} $\\pm$ {_fmt_pt(r['test_std'], 2)}"
            )
            var_pair = f"{_fmt_pt(r['pred_var'], 2)} / {_fmt_pt(r['test_var'], 2)}"
            cli_cell = f"\\texttt{{{_escape_tex(client)}}}" if j == 0 else ""
            cells = [
                cli_cell,
                _METRIC_SHORT[m],
                _fmt_model_tex(model),
                params_str,
                post_vs_mle,
                pred_pair,
                test_pair,
                var_pair,
            ]
            rows.append(" & ".join(cells) + r" \\")
        if idx < len(clients) - 1:
            rows.append(r"\midrule")
    header = (
        r"Cliente & Variável & Modelo & Parâmetros Fixos e da \textit{Posterior} & "
        r"$\mathbb{E}[\theta\mid D]$ / MLE & Preditiva ($\pm$ DP) & "
        r"Teste 30\% ($\pm$ DP) & Var. Pred. / Teste"
    )
    return _wrap_tabular("llllcccc", header, rows, tabcolsep_pt=3.5)


def _build_bayes_sensitivity_tex(tables_dir: Path) -> str:
    df = pd.read_csv(tables_dir / "bayes_sensitivity_summary.csv")
    clients = list(SELECTED_CLIENTS)
    rows: list[str] = []
    for idx, client in enumerate(clients):
        sub = df.loc[df["client"] == client]
        for j, (_, r) in enumerate(sub.iterrows()):
            m = str(r["metric"])
            target = str(r["target_param"])
            target_tex = {
                "beta": r"$\beta$",
                "mu": r"$\mu$",
                "p": r"$p$",
            }[target]
            weak_cell = (
                f"{_format_bayes_param(r['bayes_weak_param'], target)} "
                f"({_fmt_signed_pct(r['delta_weak_vs_mle_pct'], 3)})"
            )
            inf_cell = (
                f"{_format_bayes_param(r['bayes_inf_param'], target)} "
                f"({_fmt_signed_pct(r['delta_inf_vs_mle_pct'], 2)})"
            )
            cli_cell = f"\\texttt{{{_escape_tex(client)}}}" if j == 0 else ""
            cells = [
                cli_cell,
                _METRIC_SHORT[m],
                target_tex,
                _format_bayes_param(r["mle_train_param"], target),
                weak_cell,
                inf_cell,
                _fmt_pt(r["pred_mean_weak"], 2),
                _fmt_pt(r["pred_mean_inf"], 2),
                _fmt_pt(r["test_mean"], 2),
            ]
            rows.append(" & ".join(cells) + r" \\")
        if idx < len(clients) - 1:
            rows.append(r"\midrule")
    header = (
        r"Cliente & Variável & Parâm. & MLE Treino & \textit{Prior} Fraca ($\Delta\%$) & "
        r"\textit{Prior} Info. ($\Delta\%$) & Pred. Fraca & Pred. Info. & Média Teste"
    )
    return _wrap_tabular("llcrccrrr", header, rows, tabcolsep_pt=3.8)


def _build_lrt_results_tex(tables_dir: Path) -> str:
    df = pd.read_csv(tables_dir / "lrt_results_display.csv")
    rows: list[str] = []
    for _, r in df.iterrows():
        role_tex = "Principal" if str(r["role"]) == "primary" else "Complementar"
        m = str(r["metric"])
        nuis_name = str(r["nuisance_param_name"])
        nuis_val = float(r["nuisance_param_value"])
        if nuis_name == "k":
            nuis_str = f"$k = {_fmt_pt_math(nuis_val, 4)}$"
        else:
            nuis_str = f"$\\sigma^2 = {_fmt_pt_math(nuis_val, 2)}$"
        means_str = (
            f"{_fmt_pt(r['mean_a'], 2)} / {_fmt_pt(r['mean_b'], 2)} / "
            f"{_fmt_pt(r['mean_pooled'], 2)}"
        )
        decision = (
            r"\textbf{Rejeita $H_0$}" if bool(r["reject_h0"]) else r"Não rejeita $H_0$"
        )
        cells = [
            role_tex,
            _METRIC_SHORT[m],
            _fmt_model_tex(str(r["model"])),
            _UNIT_TEX[str(r["unit"])],
            nuis_str,
            means_str,
            _fmt_pt(r["log_l0"], 2),
            _fmt_pt(r["log_l1"], 2),
            f"\\textbf{{{_fmt_pt(r['w_obs'], 2)}}}",
            _fmt_pvalue_tex(float(r["p_value"]), 2),
            decision,
        ]
        rows.append(" & ".join(cells) + r" \\")
    header = (
        r"Papel & Variável & Modelo & Unid. & Parâm. $A\cup B$ & "
        r"$\bar{Y}_A / \bar{Y}_B / \bar{Y}$ & $\log L_0$ & $\log L_1$ & "
        r"$W_{\text{obs}}$ & $p$-valor & Decisão"
    )
    return _wrap_tabular("llllccrrccc", header, rows, tabcolsep_pt=3.6)


def export_latex_tables(
    tables_dir: Path | str = TABLES_DIR,
    latex_tables_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Generate clean booktabs LaTeX table fragments from exported CSV summaries."""
    csv_dir = Path(tables_dir)
    tex_dir = Path(latex_tables_dir) if latex_tables_dir else csv_dir / "latex"
    tex_dir.mkdir(parents=True, exist_ok=True)

    by_server = pd.read_csv(csv_dir / "eda_by_server_display.csv")
    by_client = pd.read_csv(csv_dir / "eda_by_client_display.csv")

    contents: dict[str, str] = {
        "tab_eda_overall": _build_eda_overall_tex(csv_dir),
        "tab_eda_servers_throughput": _build_group_throughput_tex(
            by_server, "server", "Servidor"
        ),
        "tab_eda_servers_rtt_loss": _build_group_rtt_loss_tex(
            by_server, "server", "Servidor"
        ),
        "tab_eda_clients_throughput": _build_group_throughput_tex(
            by_client, "client", "Cliente"
        ),
        "tab_eda_clients_rtt_loss": _build_group_rtt_loss_tex(
            by_client, "client", "Cliente"
        ),
        "tab_eda_selected": _build_eda_selected_tex(csv_dir),
        "tab_eda_temporal_split": _build_eda_temporal_split_tex(csv_dir),
        "tab_mle_estimates": _build_mle_estimates_tex(csv_dir),
        "tab_bayes_posterior_weak": _build_bayes_posterior_weak_tex(csv_dir),
        "tab_bayes_sensitivity": _build_bayes_sensitivity_tex(csv_dir),
        "tab_lrt_results": _build_lrt_results_tex(csv_dir),
    }

    exported: dict[str, Path] = {}
    for name, tex in contents.items():
        exported[name] = _write_tex(tex_dir / f"{name}.tex", tex)
    return exported


if __name__ == "__main__":
    generated = export_latex_tables()
    for table_name, table_path in generated.items():
        print(f"Exported {table_name}: {table_path}")
