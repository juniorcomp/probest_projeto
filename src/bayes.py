from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (
    DISPLAY_UNIT_SPECS,
    METRIC_COLUMNS,
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    SELECTED_CLIENTS,
    SI_UNITS,
    temporal_train_test_split,
)
from src.mle import BINOMIAL_N_T, MLE_MODEL_SPECS, fit_gamma_mle, fit_normal_mle

TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
DEFAULT_TRAIN_FRAC: float = 0.7

# Prior hyperparameters per model family under display units (Mbps, ms, fraction [0, 1])
# and SI units (bps, s, fraction [0, 1]), matching decision D05.
BAYES_PRIORS_DISPLAY: dict[str, dict[str, dict[str, float]]] = {
    "weak": {
        "normal": {"mu_0": 50.0, "tau0_2": 10000.0},
        "binomial": {"a_0": 1.0, "b_0": 1.0},
        "gamma": {"a_0": 1.0, "b_0": 1.0},
    },
    "informative": {
        "normal": {"mu_0": 20.0, "tau0_2": 25.0},
        "binomial": {"a_0": 500.0, "b_0": 99500.0},
        "gamma": {"a_0": 200.0, "b_0": 20000.0},
    },
}

BAYES_PRIORS_SI: dict[str, dict[str, dict[str, float]]] = {
    "weak": {
        "normal": {"mu_0": 0.05, "tau0_2": 0.01},
        "binomial": {"a_0": 1.0, "b_0": 1.0},
        "gamma": {"a_0": 1.0, "b_0": 1e6},
    },
    "informative": {
        "normal": {"mu_0": 0.02, "tau0_2": 2.5e-5},
        "binomial": {"a_0": 500.0, "b_0": 99500.0},
        "gamma": {"a_0": 200.0, "b_0": 2e10},
    },
}


@dataclass(frozen=True)
class NormalNormalResult:
    """Conjugate Normal-Normal posterior and posterior predictive summary."""

    n_train: int
    n_test: int
    unit: str
    prior_regime: str
    mu_0: float
    tau0_2: float
    sigma2_fixed: float
    mu_n: float
    tau_n2: float
    mle_train_mu: float
    pred_mean: float
    pred_var: float
    test_mean: float
    test_var: float


@dataclass(frozen=True)
class BetaBinomialResult:
    """Conjugate Beta-Binomial posterior and posterior predictive summary."""

    n_train: int
    n_test: int
    n_t: int
    n_star: int
    prior_regime: str
    a_0: float
    b_0: float
    x_tot: int
    n_tot: int
    a_n: float
    b_n: float
    post_mean: float
    post_var: float
    mle_train_p: float
    pred_count_mean: float
    pred_count_var: float
    pred_frac_mean: float
    pred_frac_var: float
    test_count_mean: float
    test_count_var: float
    test_frac_mean: float
    test_frac_var: float


@dataclass(frozen=True)
class GammaGammaResult:
    """Conjugate Gamma-Gamma (known shape k, unknown rate beta) summary."""

    n_train: int
    n_test: int
    unit: str
    prior_regime: str
    a_0: float
    b_0: float
    k_fixed: float
    a_n: float
    b_n: float
    post_beta_mean: float
    post_beta_var: float
    mle_train_beta: float
    mle_train_mean: float
    pred_mean: float
    pred_var: float
    test_mean: float
    test_var: float


def _rel_diff_pct(estimate: float, ref: float) -> float:
    return float(100.0 * (estimate - ref) / ref) if ref != 0.0 else float("nan")


def _clean_finite_1d(values: pd.Series | np.ndarray, context: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if np.any(np.isinf(arr)):
        raise ValueError(f"{context} contains non-finite (+/-inf) values.")
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError(f"{context} has no finite non-NaN observations.")
    return arr


def _validate_positive_int(value: int, name: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < 1
    ):
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def fit_normal_normal_bayes(
    train_values: pd.Series | np.ndarray,
    test_values: pd.Series | np.ndarray,
    mu_0: float,
    tau0_2: float,
    sigma2: float | None = None,
    unit: str = "ms",
    prior_regime: str = "weak",
) -> NormalNormalResult:
    """Compute Normal-Normal conjugate posterior and predictive (Eqs. 3-6)."""
    if tau0_2 <= 0.0 or not np.isfinite(tau0_2):
        raise ValueError(
            f"tau0_2 must be strictly positive and finite, got {tau0_2!r}."
        )
    if not np.isfinite(mu_0):
        raise ValueError(f"mu_0 must be finite, got {mu_0!r}.")

    train_arr = _clean_finite_1d(train_values, "Normal-Normal train_values")
    test_arr = _clean_finite_1d(test_values, "Normal-Normal test_values")
    n_train = int(train_arr.size)
    n_test = int(test_arr.size)

    r_bar = float(np.mean(train_arr))
    if sigma2 is None:
        sigma2_fixed = fit_normal_mle(train_arr, unit=unit).sigma2
    else:
        sigma2_fixed = float(sigma2)
        if sigma2_fixed <= 0.0 or not np.isfinite(sigma2_fixed):
            raise ValueError(
                f"sigma2 must be strictly positive and finite, got {sigma2!r}."
            )

    precision_0 = 1.0 / float(tau0_2)
    precision_data = n_train / sigma2_fixed
    tau_n2 = 1.0 / (precision_0 + precision_data)
    mu_n = tau_n2 * (float(mu_0) * precision_0 + r_bar * precision_data)

    pred_mean = float(mu_n)
    pred_var = float(sigma2_fixed + tau_n2)
    test_mean = float(np.mean(test_arr))
    test_var = float(np.var(test_arr, ddof=1)) if n_test > 1 else float("nan")

    return NormalNormalResult(
        n_train=n_train,
        n_test=n_test,
        unit=unit,
        prior_regime=prior_regime,
        mu_0=float(mu_0),
        tau0_2=float(tau0_2),
        sigma2_fixed=sigma2_fixed,
        mu_n=float(mu_n),
        tau_n2=float(tau_n2),
        mle_train_mu=r_bar,
        pred_mean=pred_mean,
        pred_var=pred_var,
        test_mean=test_mean,
        test_var=test_var,
    )


def fit_beta_binomial_bayes(
    train_loss_frac: pd.Series | np.ndarray,
    test_loss_frac: pd.Series | np.ndarray,
    a_0: float,
    b_0: float,
    n_t: int = BINOMIAL_N_T,
    n_star: int | None = None,
    prior_regime: str = "weak",
) -> BetaBinomialResult:
    """Compute Beta-Binomial conjugate posterior and predictive (Eqs. 9-15)."""
    if a_0 <= 0.0 or b_0 <= 0.0 or not (np.isfinite(a_0) and np.isfinite(b_0)):
        raise ValueError(
            f"a_0 and b_0 must be positive and finite, got ({a_0}, {b_0})."
        )
    n_trials = _validate_positive_int(n_t, "n_t")
    n_pred = n_trials if n_star is None else _validate_positive_int(n_star, "n_star")

    train_arr = _clean_finite_1d(train_loss_frac, "Beta-Binomial train_loss_frac")
    test_arr = _clean_finite_1d(test_loss_frac, "Beta-Binomial test_loss_frac")
    if not np.all((train_arr >= 0.0) & (train_arr <= 1.0)):
        raise ValueError("train_loss_frac values must lie in [0, 1].")
    if not np.all((test_arr >= 0.0) & (test_arr <= 1.0)):
        raise ValueError("test_loss_frac values must lie in [0, 1].")

    x_train = np.rint(train_arr * n_trials).astype(int)
    if not np.all((x_train >= 0) & (x_train <= n_trials)):
        raise ValueError("Converted training counts fall outside [0, n_t].")
    x_test = np.rint(test_arr * n_pred).astype(int)

    n_train = int(x_train.size)
    n_test = int(x_test.size)
    x_tot = int(np.sum(x_train))
    n_tot = int(n_train * n_trials)
    mle_train_p = float(x_tot / n_tot)

    a_n = float(a_0) + x_tot
    b_n = float(b_0) + (n_tot - x_tot)
    ab = a_n + b_n
    post_mean = a_n / ab
    post_var = (a_n * b_n) / ((ab**2) * (ab + 1.0))

    pred_count_mean = float(n_pred * post_mean)
    pred_count_var = float(
        n_pred * (a_n * b_n * (ab + n_pred)) / ((ab**2) * (ab + 1.0))
    )
    pred_frac_mean = float(post_mean)
    pred_frac_var = float(pred_count_var / (n_pred**2))

    test_count_mean = float(np.mean(x_test))
    test_count_var = float(np.var(x_test, ddof=1)) if n_test > 1 else float("nan")
    test_frac_mean = float(np.mean(test_arr))
    test_frac_var = float(np.var(test_arr, ddof=1)) if n_test > 1 else float("nan")

    return BetaBinomialResult(
        n_train=n_train,
        n_test=n_test,
        n_t=n_trials,
        n_star=n_pred,
        prior_regime=prior_regime,
        a_0=float(a_0),
        b_0=float(b_0),
        x_tot=x_tot,
        n_tot=n_tot,
        a_n=a_n,
        b_n=b_n,
        post_mean=float(post_mean),
        post_var=float(post_var),
        mle_train_p=mle_train_p,
        pred_count_mean=pred_count_mean,
        pred_count_var=pred_count_var,
        pred_frac_mean=pred_frac_mean,
        pred_frac_var=pred_frac_var,
        test_count_mean=test_count_mean,
        test_count_var=test_count_var,
        test_frac_mean=test_frac_mean,
        test_frac_var=test_frac_var,
    )


def fit_gamma_gamma_bayes(
    train_values: pd.Series | np.ndarray,
    test_values: pd.Series | np.ndarray,
    a_0: float,
    b_0: float,
    k: float | None = None,
    unit: str = "Mbps",
    prior_regime: str = "weak",
) -> GammaGammaResult:
    """Compute Gamma-Gamma (shape k fixed, rate beta unknown) posterior and predictive (Eqs. 19-25)."""
    if a_0 <= 0.0 or b_0 <= 0.0 or not (np.isfinite(a_0) and np.isfinite(b_0)):
        raise ValueError(
            f"a_0 and b_0 must be positive and finite, got ({a_0}, {b_0})."
        )

    train_arr = _clean_finite_1d(train_values, "Gamma-Gamma train_values")
    test_arr = _clean_finite_1d(test_values, "Gamma-Gamma test_values")
    if not np.all(train_arr > 0.0):
        raise ValueError("Gamma-Gamma requires strictly positive train_values (y > 0).")
    if not np.all(test_arr > 0.0):
        raise ValueError("Gamma-Gamma requires strictly positive test_values (y > 0).")

    n_train = int(train_arr.size)
    n_test = int(test_arr.size)
    if k is None:
        mle_fit = fit_gamma_mle(train_arr, unit=unit)
        k_fixed = mle_fit.k
        mle_train_beta = mle_fit.beta
        mle_train_mean = mle_fit.mean
    else:
        k_fixed = float(k)
        if k_fixed <= 0.0 or not np.isfinite(k_fixed):
            raise ValueError(f"k must be strictly positive and finite, got {k!r}.")
        mle_train_mean = float(np.mean(train_arr))
        mle_train_beta = k_fixed / mle_train_mean

    a_n = float(a_0) + n_train * k_fixed
    b_n = float(b_0) + float(np.sum(train_arr))
    post_beta_mean = a_n / b_n
    post_beta_var = a_n / (b_n**2)

    # Existence conditions from Eqs. (24)-(25): mean requires a_n > 1; variance requires a_n > 2.
    pred_mean = (k_fixed * b_n) / (a_n - 1.0) if a_n > 1.0 else float("nan")
    pred_var = (
        (k_fixed * (k_fixed + a_n - 1.0) * (b_n**2))
        / (((a_n - 1.0) ** 2) * (a_n - 2.0))
        if a_n > 2.0
        else float("nan")
    )

    test_mean = float(np.mean(test_arr))
    test_var = float(np.var(test_arr, ddof=1)) if n_test > 1 else float("nan")

    return GammaGammaResult(
        n_train=n_train,
        n_test=n_test,
        unit=unit,
        prior_regime=prior_regime,
        a_0=float(a_0),
        b_0=float(b_0),
        k_fixed=k_fixed,
        a_n=a_n,
        b_n=b_n,
        post_beta_mean=float(post_beta_mean),
        post_beta_var=float(post_beta_var),
        mle_train_beta=float(mle_train_beta),
        mle_train_mean=float(mle_train_mean),
        pred_mean=float(pred_mean),
        pred_var=float(pred_var),
        test_mean=test_mean,
        test_var=test_var,
    )


def fit_bayes_table(
    df: pd.DataFrame,
    clients: Sequence[str] = SELECTED_CLIENTS,
    prior_regimes: Sequence[str] = ("weak", "informative"),
    train_frac: float = DEFAULT_TRAIN_FRAC,
    n_t: int = BINOMIAL_N_T,
    display_units: bool = True,
) -> pd.DataFrame:
    """Run leakage-free temporal 70/30 Bayesian inference across selected clients and metrics."""
    required = {"client", "timestamp", *METRIC_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")
    if not clients:
        raise ValueError("clients sequence cannot be empty.")
    n_trials = _validate_positive_int(n_t, "n_t")

    priors_map = BAYES_PRIORS_DISPLAY if display_units else BAYES_PRIORS_SI
    for regime in prior_regimes:
        if regime not in priors_map:
            raise ValueError(
                f"Unknown prior regime '{regime}'. Expected {sorted(priors_map)}."
            )

    rows: list[dict[str, float | int | str]] = []
    for client in clients:
        client_df = df.loc[df["client"] == client]
        if client_df.empty:
            raise ValueError(f"Client '{client}' not found in DataFrame.")
        train_df, test_df = temporal_train_test_split(client_df, train_frac=train_frac)

        for metric in METRIC_COLUMNS:
            model_family = MLE_MODEL_SPECS[metric]
            factor = (
                float(DISPLAY_UNIT_SPECS[metric]["factor"]) if display_units else 1.0
            )
            unit = (
                str(DISPLAY_UNIT_SPECS[metric]["unit"])
                if display_units
                else SI_UNITS[metric]
            )

            for regime in prior_regimes:
                p_cfg = priors_map[regime][model_family]

                if model_family == "normal":
                    tr_vals = pd.to_numeric(train_df[metric], errors="raise") * factor
                    te_vals = pd.to_numeric(test_df[metric], errors="raise") * factor
                    res = fit_normal_normal_bayes(
                        tr_vals,
                        te_vals,
                        mu_0=p_cfg["mu_0"],
                        tau0_2=p_cfg["tau0_2"],
                        unit=unit,
                        prior_regime=regime,
                    )
                    rel_diff = _rel_diff_pct(res.mu_n, res.mle_train_mu)
                    rows.append(
                        {
                            "client": client,
                            "metric": metric,
                            "model": "Normal-Normal",
                            "prior_regime": regime,
                            "unit": unit,
                            "n_train": res.n_train,
                            "n_test": res.n_test,
                            "prior_param1_name": "mu_0",
                            "prior_param1": res.mu_0,
                            "prior_param2_name": "tau0_2",
                            "prior_param2": res.tau0_2,
                            "fixed_param_name": "sigma2_mle_train",
                            "fixed_param": res.sigma2_fixed,
                            "post_param1_name": "mu_n",
                            "post_param1": res.mu_n,
                            "post_param2_name": "tau_n2",
                            "post_param2": res.tau_n2,
                            "target_param_name": "mu",
                            "post_param_mean": res.mu_n,
                            "post_param_std": float(np.sqrt(res.tau_n2)),
                            "mle_train_param": res.mle_train_mu,
                            "rel_diff_mle_pct": float(rel_diff),
                            "pred_mean": res.pred_mean,
                            "pred_var": res.pred_var,
                            "pred_std": float(np.sqrt(res.pred_var)),
                            "test_mean": res.test_mean,
                            "test_var": res.test_var,
                            "test_std": float(np.sqrt(res.test_var))
                            if np.isfinite(res.test_var)
                            else float("nan"),
                            "pred_frac_mean": np.nan,
                            "pred_frac_var": np.nan,
                            "test_frac_mean": np.nan,
                            "test_frac_var": np.nan,
                        }
                    )
                elif model_family == "gamma":
                    tr_vals = pd.to_numeric(train_df[metric], errors="raise") * factor
                    te_vals = pd.to_numeric(test_df[metric], errors="raise") * factor
                    res_g = fit_gamma_gamma_bayes(
                        tr_vals,
                        te_vals,
                        a_0=p_cfg["a_0"],
                        b_0=p_cfg["b_0"],
                        unit=unit,
                        prior_regime=regime,
                    )
                    rel_diff = _rel_diff_pct(res_g.post_beta_mean, res_g.mle_train_beta)
                    rows.append(
                        {
                            "client": client,
                            "metric": metric,
                            "model": "Gamma-Gamma",
                            "prior_regime": regime,
                            "unit": unit,
                            "n_train": res_g.n_train,
                            "n_test": res_g.n_test,
                            "prior_param1_name": "a_0",
                            "prior_param1": res_g.a_0,
                            "prior_param2_name": "b_0",
                            "prior_param2": res_g.b_0,
                            "fixed_param_name": "k_mle_train",
                            "fixed_param": res_g.k_fixed,
                            "post_param1_name": "a_n",
                            "post_param1": res_g.a_n,
                            "post_param2_name": "b_n",
                            "post_param2": res_g.b_n,
                            "target_param_name": "beta",
                            "post_param_mean": res_g.post_beta_mean,
                            "post_param_std": float(np.sqrt(res_g.post_beta_var)),
                            "mle_train_param": res_g.mle_train_beta,
                            "rel_diff_mle_pct": float(rel_diff),
                            "pred_mean": res_g.pred_mean,
                            "pred_var": res_g.pred_var,
                            "pred_std": float(np.sqrt(res_g.pred_var))
                            if np.isfinite(res_g.pred_var)
                            else float("nan"),
                            "test_mean": res_g.test_mean,
                            "test_var": res_g.test_var,
                            "test_std": float(np.sqrt(res_g.test_var))
                            if np.isfinite(res_g.test_var)
                            else float("nan"),
                            "pred_frac_mean": np.nan,
                            "pred_frac_var": np.nan,
                            "test_frac_mean": np.nan,
                            "test_frac_var": np.nan,
                        }
                    )
                else:
                    tr_frac = pd.to_numeric(train_df[metric], errors="raise") / 100.0
                    te_frac = pd.to_numeric(test_df[metric], errors="raise") / 100.0
                    res_b = fit_beta_binomial_bayes(
                        tr_frac,
                        te_frac,
                        a_0=p_cfg["a_0"],
                        b_0=p_cfg["b_0"],
                        n_t=n_trials,
                        prior_regime=regime,
                    )
                    rel_diff = _rel_diff_pct(res_b.post_mean, res_b.mle_train_p)
                    rows.append(
                        {
                            "client": client,
                            "metric": metric,
                            "model": "Beta-Binomial",
                            "prior_regime": regime,
                            "unit": f"contagem (n_t={n_trials})",
                            "n_train": res_b.n_train,
                            "n_test": res_b.n_test,
                            "prior_param1_name": "a_0",
                            "prior_param1": res_b.a_0,
                            "prior_param2_name": "b_0",
                            "prior_param2": res_b.b_0,
                            "fixed_param_name": "n_t",
                            "fixed_param": float(res_b.n_t),
                            "post_param1_name": "a_n",
                            "post_param1": res_b.a_n,
                            "post_param2_name": "b_n",
                            "post_param2": res_b.b_n,
                            "target_param_name": "p",
                            "post_param_mean": res_b.post_mean,
                            "post_param_std": float(np.sqrt(res_b.post_var)),
                            "mle_train_param": res_b.mle_train_p,
                            "rel_diff_mle_pct": float(rel_diff),
                            "pred_mean": res_b.pred_count_mean,
                            "pred_var": res_b.pred_count_var,
                            "pred_std": float(np.sqrt(res_b.pred_count_var)),
                            "test_mean": res_b.test_count_mean,
                            "test_var": res_b.test_count_var,
                            "test_std": float(np.sqrt(res_b.test_count_var))
                            if np.isfinite(res_b.test_count_var)
                            else float("nan"),
                            "pred_frac_mean": res_b.pred_frac_mean,
                            "pred_frac_var": res_b.pred_frac_var,
                            "test_frac_mean": res_b.test_frac_mean,
                            "test_frac_var": res_b.test_frac_var,
                        }
                    )

    return pd.DataFrame(rows)


def summarize_prior_sensitivity(bayes_df: pd.DataFrame) -> pd.DataFrame:
    """Compare weak vs. informative prior posteriors and predictions side by side."""
    weak_df = bayes_df.loc[bayes_df["prior_regime"] == "weak"].copy()
    inf_df = bayes_df.loc[bayes_df["prior_regime"] == "informative"].copy()
    if weak_df.empty or inf_df.empty:
        raise ValueError(
            "bayes_df must contain both 'weak' and 'informative' prior regimes."
        )

    merged = weak_df.merge(
        inf_df,
        on=["client", "metric", "model", "unit", "target_param_name"],
        suffixes=("_weak", "_inf"),
    )
    return pd.DataFrame(
        {
            "client": merged["client"],
            "metric": merged["metric"],
            "model": merged["model"],
            "unit": merged["unit"],
            "target_param": merged["target_param_name"],
            "mle_train_param": merged["mle_train_param_weak"],
            "bayes_weak_param": merged["post_param_mean_weak"],
            "bayes_inf_param": merged["post_param_mean_inf"],
            "delta_weak_vs_mle_pct": merged["rel_diff_mle_pct_weak"],
            "delta_inf_vs_mle_pct": merged["rel_diff_mle_pct_inf"],
            "pred_mean_weak": merged["pred_mean_weak"],
            "pred_mean_inf": merged["pred_mean_inf"],
            "test_mean": merged["test_mean_weak"],
            "pred_std_weak": merged["pred_std_weak"],
            "test_std": merged["test_std_weak"],
        }
    )


def run_bayes_tables(
    clean_path: Path | str = PROCESSED_CSV_PATH,
    tables_dir: Path | str = TABLES_DIR,
    train_frac: float = DEFAULT_TRAIN_FRAC,
    n_t: int = BINOMIAL_N_T,
) -> dict[str, pd.DataFrame]:
    """Generate and export Section 3.3 Bayesian inference and sensitivity tables."""
    clean_df = pd.read_csv(clean_path)
    clean_df["timestamp"] = pd.to_datetime(clean_df["timestamp"], utc=True)

    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    disp_df = fit_bayes_table(
        clean_df, train_frac=train_frac, n_t=n_t, display_units=True
    )
    si_df = fit_bayes_table(
        clean_df, train_frac=train_frac, n_t=n_t, display_units=False
    )
    sens_df = summarize_prior_sensitivity(disp_df)

    tables = {
        "bayes_posterior_display": disp_df,
        "bayes_posterior_si": si_df,
        "bayes_sensitivity_summary": sens_df,
    }
    for name, table_df in tables.items():
        table_df.to_csv(out_dir / f"{name}.csv", index=False)

    return tables


if __name__ == "__main__":
    exported = run_bayes_tables()
    for table_name, table_df in exported.items():
        print(f"Exported {table_name}.csv ({len(table_df)} rows)")
