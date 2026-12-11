from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data import (
    DISPLAY_UNIT_SPECS,
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    SELECTED_CLIENTS,
    SI_UNITS,
)
from src.mle import fit_gamma_mle, fit_normal_mle

DEFAULT_ALPHA: float = 0.05
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

LRT_TEST_SPECS: tuple[tuple[str, str, str], ...] = (
    ("download_throughput_bps", "gamma", "primary"),
    ("rtt_download_sec", "normal", "primary"),
    ("upload_throughput_bps", "gamma", "complementary"),
    ("rtt_upload_sec", "normal", "complementary"),
)


@dataclass(frozen=True)
class GammaLRTResult:
    """Two-sample Gamma Likelihood Ratio Test result (known shape k, H0: beta_A == beta_B)."""

    n_a: int
    n_b: int
    n_total: int
    unit: str
    alpha: float
    k_used: float
    k_source: str
    mean_a: float
    mean_b: float
    mean_pooled: float
    beta_hat_h0: float
    beta_hat_a: float
    beta_hat_b: float
    log_l0: float
    log_l1: float
    w_obs: float
    chi2_crit: float
    p_value: float
    reject_h0: bool


@dataclass(frozen=True)
class NormalLRTResult:
    """Two-sample Normal Likelihood Ratio Test result (known variance sigma^2, H0: mu_A == mu_B)."""

    n_a: int
    n_b: int
    n_total: int
    unit: str
    alpha: float
    sigma2_used: float
    sigma2_source: str
    mean_a: float
    mean_b: float
    mean_pooled: float
    log_l0: float
    log_l1: float
    w_obs: float
    chi2_crit: float
    p_value: float
    reject_h0: bool


def _validate_alpha(alpha: float) -> float:
    if not (0.0 < alpha < 1.0) or not np.isfinite(alpha):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    return float(alpha)


def _clean_finite_1d(values: pd.Series | np.ndarray, context: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if np.any(np.isinf(arr)):
        raise ValueError(f"{context} contains non-finite (+/-inf) values.")
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError(f"{context} has no finite non-NaN observations.")
    return arr


def lrt_gamma_throughput(
    values_a: pd.Series | np.ndarray,
    values_b: pd.Series | np.ndarray,
    k: float | None = None,
    alpha: float = DEFAULT_ALPHA,
    unit: str = "Mbps",
) -> GammaLRTResult:
    """Compute Gamma LRT for H0: beta_A == beta_B (shape k known or pooled MLE)."""
    alpha_val = _validate_alpha(alpha)
    y_a = _clean_finite_1d(values_a, "Gamma LRT values_a")
    y_b = _clean_finite_1d(values_b, "Gamma LRT values_b")
    if not (np.all(y_a > 0.0) and np.all(y_b > 0.0)):
        raise ValueError("Gamma LRT requires strictly positive observations (y > 0).")

    y_pool = np.concatenate([y_a, y_b])
    if k is None:
        k_used = fit_gamma_mle(y_pool, unit=unit).k
        k_source = "pooled_mle"
    else:
        k_used = float(k)
        if k_used <= 0.0 or not np.isfinite(k_used):
            raise ValueError(f"k must be strictly positive and finite, got {k!r}.")
        k_source = "fixed"

    n_a = int(y_a.size)
    n_b = int(y_b.size)
    n_total = n_a + n_b
    mean_a = float(np.mean(y_a))
    mean_b = float(np.mean(y_b))
    mean_pooled = float(np.mean(y_pool))

    beta_hat_h0 = float(k_used / mean_pooled)
    beta_hat_a = float(k_used / mean_a)
    beta_hat_b = float(k_used / mean_b)

    log_l0 = float(
        np.sum(stats.gamma.logpdf(y_pool, a=k_used, loc=0.0, scale=1.0 / beta_hat_h0))
    )
    log_l1 = float(
        np.sum(stats.gamma.logpdf(y_a, a=k_used, loc=0.0, scale=1.0 / beta_hat_a))
        + np.sum(stats.gamma.logpdf(y_b, a=k_used, loc=0.0, scale=1.0 / beta_hat_b))
    )

    w_raw = (
        2.0
        * k_used
        * (n_a * np.log(mean_pooled / mean_a) + n_b * np.log(mean_pooled / mean_b))
    )
    w_obs = float(max(0.0, w_raw))
    chi2_crit = float(stats.chi2.ppf(1.0 - alpha_val, df=1))
    p_value = float(stats.chi2.sf(w_obs, df=1))
    reject_h0 = bool(w_obs > chi2_crit)

    return GammaLRTResult(
        n_a=n_a,
        n_b=n_b,
        n_total=n_total,
        unit=unit,
        alpha=alpha_val,
        k_used=k_used,
        k_source=k_source,
        mean_a=mean_a,
        mean_b=mean_b,
        mean_pooled=mean_pooled,
        beta_hat_h0=beta_hat_h0,
        beta_hat_a=beta_hat_a,
        beta_hat_b=beta_hat_b,
        log_l0=log_l0,
        log_l1=log_l1,
        w_obs=w_obs,
        chi2_crit=chi2_crit,
        p_value=p_value,
        reject_h0=reject_h0,
    )


def lrt_normal_rtt(
    values_a: pd.Series | np.ndarray,
    values_b: pd.Series | np.ndarray,
    sigma2: float | None = None,
    alpha: float = DEFAULT_ALPHA,
    unit: str = "ms",
) -> NormalLRTResult:
    """Compute Normal LRT for H0: mu_A == mu_B (variance sigma^2 known or pooled MLE ddof=0)."""
    alpha_val = _validate_alpha(alpha)
    y_a = _clean_finite_1d(values_a, "Normal LRT values_a")
    y_b = _clean_finite_1d(values_b, "Normal LRT values_b")

    y_pool = np.concatenate([y_a, y_b])
    if sigma2 is None:
        sigma2_used = fit_normal_mle(y_pool, unit=unit).sigma2
        sigma2_source = "pooled_mle"
    else:
        sigma2_used = float(sigma2)
        if sigma2_used <= 0.0 or not np.isfinite(sigma2_used):
            raise ValueError(
                f"sigma2 must be strictly positive and finite, got {sigma2!r}."
            )
        sigma2_source = "fixed"

    sigma_used = math.sqrt(sigma2_used)
    n_a = int(y_a.size)
    n_b = int(y_b.size)
    n_total = n_a + n_b
    mean_a = float(np.mean(y_a))
    mean_b = float(np.mean(y_b))
    mean_pooled = float(np.mean(y_pool))

    log_l0 = float(np.sum(stats.norm.logpdf(y_pool, loc=mean_pooled, scale=sigma_used)))
    log_l1 = float(
        np.sum(stats.norm.logpdf(y_a, loc=mean_a, scale=sigma_used))
        + np.sum(stats.norm.logpdf(y_b, loc=mean_b, scale=sigma_used))
    )

    w_obs = float(
        (1.0 / sigma2_used) * ((n_a * n_b) / n_total) * ((mean_a - mean_b) ** 2)
    )
    chi2_crit = float(stats.chi2.ppf(1.0 - alpha_val, df=1))
    p_value = float(stats.chi2.sf(w_obs, df=1))
    reject_h0 = bool(w_obs > chi2_crit)

    return NormalLRTResult(
        n_a=n_a,
        n_b=n_b,
        n_total=n_total,
        unit=unit,
        alpha=alpha_val,
        sigma2_used=sigma2_used,
        sigma2_source=sigma2_source,
        mean_a=mean_a,
        mean_b=mean_b,
        mean_pooled=mean_pooled,
        log_l0=log_l0,
        log_l1=log_l1,
        w_obs=w_obs,
        chi2_crit=chi2_crit,
        p_value=p_value,
        reject_h0=reject_h0,
    )


def fit_lrt_table(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    alpha: float = DEFAULT_ALPHA,
    display_units: bool = True,
) -> pd.DataFrame:
    """Run all Section 6 Gamma and Normal LRTs between two clients without mutating df."""
    if len(clients) != 2:
        raise ValueError(f"Expected exactly 2 clients for LRT, got {len(clients)}.")
    _validate_alpha(alpha)

    client_a, client_b = clients[0], clients[1]
    required = {"client", *(spec[0] for spec in LRT_TEST_SPECS)}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")

    df_a = df.loc[df["client"] == client_a]
    df_b = df.loc[df["client"] == client_b]
    if df_a.empty:
        raise ValueError(f"Client '{client_a}' not found in DataFrame.")
    if df_b.empty:
        raise ValueError(f"Client '{client_b}' not found in DataFrame.")

    rows: list[dict[str, float | int | str | bool]] = []
    for metric, model_kind, role in LRT_TEST_SPECS:
        factor = float(DISPLAY_UNIT_SPECS[metric]["factor"]) if display_units else 1.0
        unit = (
            str(DISPLAY_UNIT_SPECS[metric]["unit"])
            if display_units
            else SI_UNITS[metric]
        )
        vals_a = pd.to_numeric(df_a[metric], errors="raise") * factor
        vals_b = pd.to_numeric(df_b[metric], errors="raise") * factor

        if model_kind == "gamma":
            res_g = lrt_gamma_throughput(vals_a, vals_b, alpha=alpha, unit=unit)
            rows.append(
                {
                    "role": role,
                    "client_a": client_a,
                    "client_b": client_b,
                    "metric": metric,
                    "model": "Gamma(k, beta)",
                    "unit": res_g.unit,
                    "n_a": res_g.n_a,
                    "n_b": res_g.n_b,
                    "n_total": res_g.n_total,
                    "nuisance_param_name": "k",
                    "nuisance_param_value": res_g.k_used,
                    "nuisance_source": res_g.k_source,
                    "mean_a": res_g.mean_a,
                    "mean_b": res_g.mean_b,
                    "mean_pooled": res_g.mean_pooled,
                    "param_h0": res_g.beta_hat_h0,
                    "param_a_h1": res_g.beta_hat_a,
                    "param_b_h1": res_g.beta_hat_b,
                    "log_l0": res_g.log_l0,
                    "log_l1": res_g.log_l1,
                    "w_obs": res_g.w_obs,
                    "alpha": res_g.alpha,
                    "chi2_crit": res_g.chi2_crit,
                    "p_value": res_g.p_value,
                    "reject_h0": res_g.reject_h0,
                }
            )
        else:
            res_n = lrt_normal_rtt(vals_a, vals_b, alpha=alpha, unit=unit)
            rows.append(
                {
                    "role": role,
                    "client_a": client_a,
                    "client_b": client_b,
                    "metric": metric,
                    "model": "Normal(mu, sigma2)",
                    "unit": res_n.unit,
                    "n_a": res_n.n_a,
                    "n_b": res_n.n_b,
                    "n_total": res_n.n_total,
                    "nuisance_param_name": "sigma2",
                    "nuisance_param_value": res_n.sigma2_used,
                    "nuisance_source": res_n.sigma2_source,
                    "mean_a": res_n.mean_a,
                    "mean_b": res_n.mean_b,
                    "mean_pooled": res_n.mean_pooled,
                    "param_h0": res_n.mean_pooled,
                    "param_a_h1": res_n.mean_a,
                    "param_b_h1": res_n.mean_b,
                    "log_l0": res_n.log_l0,
                    "log_l1": res_n.log_l1,
                    "w_obs": res_n.w_obs,
                    "alpha": res_n.alpha,
                    "chi2_crit": res_n.chi2_crit,
                    "p_value": res_n.p_value,
                    "reject_h0": res_n.reject_h0,
                }
            )

    return pd.DataFrame(rows)


def run_lrt_tables(
    clean_path: Path | str = PROCESSED_CSV_PATH,
    tables_dir: Path | str = TABLES_DIR,
    clients: Sequence[str] = SELECTED_CLIENTS,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, pd.DataFrame]:
    """Compute and export Section 6 LRT results in display and SI units."""
    clean_df = pd.read_csv(clean_path)
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "lrt_results_display": fit_lrt_table(
            clean_df, clients=clients, alpha=alpha, display_units=True
        ),
        "lrt_results_si": fit_lrt_table(
            clean_df, clients=clients, alpha=alpha, display_units=False
        ),
    }
    for name, table_df in tables.items():
        table_df.to_csv(out_dir / f"{name}.csv", index=False)

    return tables


if __name__ == "__main__":
    exported = run_lrt_tables()
    for table_name, table_df in exported.items():
        print(f"Exported {table_name}.csv ({len(table_df)} rows)")
