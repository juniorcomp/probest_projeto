from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data import (
    DISPLAY_UNIT_SPECS,
    METRIC_COLUMNS,
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    SELECTED_CLIENTS,
    SI_UNITS,
)

BINOMIAL_N_T: int = 1000
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"

MLE_MODEL_SPECS: dict[str, str] = {
    "download_throughput_bps": "gamma",
    "upload_throughput_bps": "gamma",
    "rtt_download_sec": "normal",
    "rtt_upload_sec": "normal",
    "packet_loss_percent": "binomial",
}


@dataclass(frozen=True)
class GammaMLEResult:
    """MLE fit summary for Gamma(k, beta) under shape-rate parameterization."""

    n: int
    k: float
    beta: float
    scale: float
    mean: float
    var: float
    loglik: float
    unit: str


@dataclass(frozen=True)
class NormalMLEResult:
    """MLE fit summary for Normal(mu, sigma2) using ddof=0 for variance."""

    n: int
    mu: float
    sigma2: float
    sigma: float
    loglik: float
    unit: str


@dataclass(frozen=True)
class BinomialMLEResult:
    """MLE fit summary for Binomial(n_t, p) from packet loss fractions in [0, 1]."""

    n_obs: int
    n_t: int
    x_tot: int
    n_tot: int
    p_hat: float
    count_mean: float
    count_var_theo: float
    count_var_obs: float
    loglik: float
    unit: str


def _clean_finite_1d(values: pd.Series | np.ndarray, context: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if np.any(np.isinf(arr)):
        raise ValueError(f"{context} contains non-finite (+/-inf) values.")
    return arr[~np.isnan(arr)]


def _validate_n_t(n_t: int) -> int:
    if isinstance(n_t, bool) or not isinstance(n_t, (int, np.integer)) or int(n_t) < 1:
        raise ValueError(f"n_t must be a positive integer, got {n_t!r}.")
    return int(n_t)


def loss_percent_to_counts(
    values: pd.Series | np.ndarray,
    n_t: int = BINOMIAL_N_T,
) -> np.ndarray:
    """Convert packet loss percentage [0, 100] to integer failure counts in [0, n_t]."""
    n_trials = _validate_n_t(n_t)
    arr = _clean_finite_1d(values, "packet_loss_percent")
    if arr.size == 0:
        raise ValueError("No finite observations in packet_loss_percent.")
    if not np.all((arr >= 0.0) & (arr <= 100.0)):
        raise ValueError("packet_loss_percent must be within [0, 100].")
    frac = arr / 100.0
    counts = np.rint(frac * n_trials).astype(int)
    return np.clip(counts, 0, n_trials)


def fit_gamma_mle(
    values: pd.Series | np.ndarray,
    unit: str = "bps",
) -> GammaMLEResult:
    """Fit Gamma(k, beta) by MLE with loc=0; beta = 1 / scale (scipy uses scale)."""
    arr = _clean_finite_1d(values, "Gamma sample")
    if arr.size < 2:
        raise ValueError("Gamma MLE requires at least 2 finite observations.")
    if not np.all(arr > 0.0):
        raise ValueError("Gamma MLE requires strictly positive observations (y > 0).")
    if np.ptp(arr) == 0.0:
        raise ValueError("Gamma MLE requires non-zero sample variance.")

    k_hat, _loc, scale_hat = stats.gamma.fit(arr, floc=0.0)
    k = float(k_hat)
    scale = float(scale_hat)
    beta = 1.0 / scale
    mean = k / beta
    var = k / (beta**2)
    loglik = float(np.sum(stats.gamma.logpdf(arr, a=k, loc=0.0, scale=scale)))
    return GammaMLEResult(
        n=int(arr.size),
        k=k,
        beta=beta,
        scale=scale,
        mean=mean,
        var=var,
        loglik=loglik,
        unit=unit,
    )


def fit_normal_mle(
    values: pd.Series | np.ndarray,
    unit: str = "s",
) -> NormalMLEResult:
    """Fit Normal(mu, sigma2) by MLE using ddof=0 for sigma2_MLE."""
    arr = _clean_finite_1d(values, "Normal sample")
    if arr.size < 2:
        raise ValueError("Normal MLE requires at least 2 finite observations.")
    mu = float(np.mean(arr))
    sigma2 = float(np.var(arr, ddof=0))
    if sigma2 <= 0.0:
        raise ValueError("Normal MLE requires strictly positive sample variance.")
    sigma = float(np.sqrt(sigma2))
    loglik = float(np.sum(stats.norm.logpdf(arr, loc=mu, scale=sigma)))
    return NormalMLEResult(
        n=int(arr.size),
        mu=mu,
        sigma2=sigma2,
        sigma=sigma,
        loglik=loglik,
        unit=unit,
    )


def fit_binomial_mle(
    loss_frac: pd.Series | np.ndarray,
    n_t: int = BINOMIAL_N_T,
) -> BinomialMLEResult:
    """Fit Binomial(n_t, p) by MLE from packet loss fractions in [0, 1]."""
    n_trials = _validate_n_t(n_t)
    arr = _clean_finite_1d(loss_frac, "loss_frac")
    n_obs = int(arr.size)
    if n_obs < 1:
        raise ValueError("Binomial MLE requires at least 1 finite observation.")
    if not np.all((arr >= 0.0) & (arr <= 1.0)):
        raise ValueError("loss_frac must be within [0, 1].")

    x_t = np.clip(np.rint(arr * n_trials).astype(int), 0, n_trials)
    x_tot = int(np.sum(x_t))
    n_tot = int(n_obs * n_trials)
    p_hat = float(x_tot / n_tot)
    count_mean = float(n_trials * p_hat)
    count_var_theo = float(n_trials * p_hat * (1.0 - p_hat))
    count_var_obs = float(np.var(x_t, ddof=1)) if n_obs > 1 else float("nan")
    loglik = float(np.sum(stats.binom.logpmf(x_t, n=n_trials, p=p_hat)))
    return BinomialMLEResult(
        n_obs=n_obs,
        n_t=n_trials,
        x_tot=x_tot,
        n_tot=n_tot,
        p_hat=p_hat,
        count_mean=count_mean,
        count_var_theo=count_var_theo,
        count_var_obs=count_var_obs,
        loglik=loglik,
        unit=f"contagem (n_t={n_trials})",
    )


def fit_mle_table(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    n_t: int = BINOMIAL_N_T,
    display_units: bool = False,
) -> pd.DataFrame:
    """Fit MLEs for all 5 candidate models across selected clients without mutating df."""
    if "client" not in df.columns:
        raise ValueError("Missing required 'client' column in DataFrame.")
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    _validate_n_t(n_t)

    rows: list[dict[str, float | int | str]] = []
    for client in clients:
        client_df = df.loc[df["client"] == client]
        if client_df.empty:
            raise ValueError(f"Client '{client}' not found in DataFrame.")

        for metric in METRIC_COLUMNS:
            model = MLE_MODEL_SPECS[metric]
            if model == "gamma":
                if metric not in df.columns:
                    raise ValueError(
                        f"Missing required column '{metric}' in DataFrame."
                    )
                factor = (
                    float(DISPLAY_UNIT_SPECS[metric]["factor"])
                    if display_units
                    else 1.0
                )
                unit = (
                    str(DISPLAY_UNIT_SPECS[metric]["unit"])
                    if display_units
                    else SI_UNITS[metric]
                )
                vals = (
                    pd.to_numeric(client_df[metric], errors="raise")
                    .dropna()
                    .to_numpy(dtype=float)
                    * factor
                )
                res = fit_gamma_mle(vals, unit=unit)
                rows.append(
                    {
                        "client": client,
                        "metric": metric,
                        "model": "Gamma(k, beta)",
                        "unit": res.unit,
                        "n": res.n,
                        "param1_name": "k",
                        "param1_value": res.k,
                        "param2_name": "beta",
                        "param2_value": res.beta,
                        "fitted_mean": res.mean,
                        "fitted_var": res.var,
                        "obs_mean": float(np.mean(vals)),
                        "obs_var": float(np.var(vals, ddof=1)),
                        "loglik": res.loglik,
                        "n_t": np.nan,
                        "x_tot": np.nan,
                        "n_tot": np.nan,
                    }
                )
            elif model == "normal":
                if metric not in df.columns:
                    raise ValueError(
                        f"Missing required column '{metric}' in DataFrame."
                    )
                factor = (
                    float(DISPLAY_UNIT_SPECS[metric]["factor"])
                    if display_units
                    else 1.0
                )
                unit = (
                    str(DISPLAY_UNIT_SPECS[metric]["unit"])
                    if display_units
                    else SI_UNITS[metric]
                )
                vals = (
                    pd.to_numeric(client_df[metric], errors="raise")
                    .dropna()
                    .to_numpy(dtype=float)
                    * factor
                )
                res_n = fit_normal_mle(vals, unit=unit)
                rows.append(
                    {
                        "client": client,
                        "metric": metric,
                        "model": "Normal(mu, sigma2)",
                        "unit": res_n.unit,
                        "n": res_n.n,
                        "param1_name": "mu",
                        "param1_value": res_n.mu,
                        "param2_name": "sigma2",
                        "param2_value": res_n.sigma2,
                        "fitted_mean": res_n.mu,
                        "fitted_var": res_n.sigma2,
                        "obs_mean": float(np.mean(vals)),
                        "obs_var": float(np.var(vals, ddof=1)),
                        "loglik": res_n.loglik,
                        "n_t": np.nan,
                        "x_tot": np.nan,
                        "n_tot": np.nan,
                    }
                )
            else:
                if "packet_loss_frac" in client_df.columns:
                    loss_frac = (
                        pd.to_numeric(client_df["packet_loss_frac"], errors="raise")
                        .dropna()
                        .to_numpy(dtype=float)
                    )
                elif metric in client_df.columns:
                    loss_frac = (
                        pd.to_numeric(client_df[metric], errors="raise")
                        .dropna()
                        .to_numpy(dtype=float)
                        / 100.0
                    )
                else:
                    raise ValueError(
                        f"Missing required column '{metric}' (or 'packet_loss_frac') in DataFrame."
                    )
                res_b = fit_binomial_mle(loss_frac, n_t=n_t)
                rows.append(
                    {
                        "client": client,
                        "metric": metric,
                        "model": "Binomial(n_t, p)",
                        "unit": res_b.unit,
                        "n": res_b.n_obs,
                        "param1_name": "p",
                        "param1_value": res_b.p_hat,
                        "param2_name": "n_t",
                        "param2_value": float(res_b.n_t),
                        "fitted_mean": res_b.count_mean,
                        "fitted_var": res_b.count_var_theo,
                        "obs_mean": float(res_b.x_tot / res_b.n_obs),
                        "obs_var": res_b.count_var_obs,
                        "loglik": res_b.loglik,
                        "n_t": res_b.n_t,
                        "x_tot": res_b.x_tot,
                        "n_tot": res_b.n_tot,
                    }
                )
    return pd.DataFrame(rows)


def run_mle_tables(
    clean_path: Path | str = PROCESSED_CSV_PATH,
    tables_dir: Path | str = TABLES_DIR,
    clients: Sequence[str] = SELECTED_CLIENTS,
    n_t: int = BINOMIAL_N_T,
) -> dict[str, pd.DataFrame]:
    """Load clean NDT data and export Section 3.2 MLE estimate CSVs (SI and display)."""
    clean_df = pd.read_csv(clean_path)
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "mle_estimates_si": fit_mle_table(
            clean_df, clients=clients, n_t=n_t, display_units=False
        ),
        "mle_estimates_display": fit_mle_table(
            clean_df, clients=clients, n_t=n_t, display_units=True
        ),
    }
    for name, table_df in tables.items():
        table_df.to_csv(out_dir / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    exported = run_mle_tables()
    for table_name, table_df in exported.items():
        print(f"Exported {table_name}.csv ({len(table_df)} rows)")
