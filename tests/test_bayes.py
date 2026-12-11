from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.bayes import (
    fit_bayes_table,
    fit_beta_binomial_bayes,
    fit_gamma_gamma_bayes,
    fit_normal_normal_bayes,
    run_bayes_tables,
    summarize_prior_sensitivity,
)
from src.data import PROCESSED_CSV_PATH, SELECTED_CLIENTS, temporal_train_test_split
from src.mle import BINOMIAL_N_T

SEED = 42


def test_normal_normal_conjugate_exact_and_large_prior_limit() -> None:
    train = np.array([10.0, 20.0, 30.0, 40.0])
    test = np.array([22.0, 28.0])

    # Explicit hand-computed Normal-Normal case: sigma2=25.0, n=4, r_bar=25.0, mu_0=5.0, tau0_2=100.0
    res = fit_normal_normal_bayes(
        train, test, mu_0=5.0, tau0_2=100.0, sigma2=25.0, unit="ms"
    )
    expected_tau_n2 = 1.0 / (1.0 / 100.0 + 4.0 / 25.0)
    expected_mu_n = expected_tau_n2 * (5.0 / 100.0 + 4.0 * 25.0 / 25.0)
    assert res.tau_n2 == pytest.approx(expected_tau_n2)
    assert res.mu_n == pytest.approx(expected_mu_n)
    assert res.pred_mean == pytest.approx(expected_mu_n)
    assert res.pred_var == pytest.approx(25.0 + expected_tau_n2)
    assert res.test_mean == pytest.approx(25.0)
    assert res.test_var == pytest.approx(18.0)

    # Large prior variance limit: posterior mean -> sample mean r_bar, predictive variance -> sigma2 + sigma2/n
    rng = np.random.default_rng(SEED)
    syn_train = rng.normal(loc=15.0, scale=3.0, size=500)
    syn_test = rng.normal(loc=15.0, scale=3.0, size=200)
    res_weak = fit_normal_normal_bayes(
        syn_train, syn_test, mu_0=100.0, tau0_2=1e9, unit="ms"
    )
    assert res_weak.mu_n == pytest.approx(float(np.mean(syn_train)), rel=1e-6)
    assert res_weak.pred_mean == pytest.approx(15.0, abs=0.35)


def test_beta_binomial_conjugate_and_betabinom_crosscheck() -> None:
    train_frac = np.array([0.02, 0.04, 0.06, np.nan])
    test_frac = np.array([0.03, 0.05])
    res = fit_beta_binomial_bayes(
        train_frac, test_frac, a_0=2.0, b_0=3.0, n_t=1000, n_star=500
    )

    # x_train = [20, 40, 60] => x_tot = 120, n_tot = 3000 => a_n=122, b_n=2883
    assert res.x_tot == 120
    assert res.n_tot == 3000
    assert res.a_n == pytest.approx(122.0)
    assert res.b_n == pytest.approx(2883.0)

    theo_mean, theo_var = stats.betabinom.stats(500, res.a_n, res.b_n, moments="mv")
    assert res.pred_count_mean == pytest.approx(float(theo_mean))
    assert res.pred_count_var == pytest.approx(float(theo_var))
    assert res.pred_frac_mean == pytest.approx(res.a_n / (res.a_n + res.b_n))
    assert res.pred_frac_var == pytest.approx(res.pred_count_var / (500.0**2))

    # Boundary 0% and 100% loss
    res_zero = fit_beta_binomial_bayes(
        np.array([0.0, 0.0]), np.array([0.0, 0.0]), a_0=1.0, b_0=1.0, n_t=100
    )
    assert res_zero.x_tot == 0
    assert res_zero.a_n == pytest.approx(1.0)
    assert res_zero.b_n == pytest.approx(201.0)

    res_full = fit_beta_binomial_bayes(
        np.array([1.0, 1.0]), np.array([1.0, 1.0]), a_0=1.0, b_0=1.0, n_t=100
    )
    assert res_full.x_tot == 200
    assert res_full.a_n == pytest.approx(201.0)
    assert res_full.b_n == pytest.approx(1.0)


def test_gamma_gamma_conjugate_betaprime_and_existence_guards() -> None:
    rng = np.random.default_rng(SEED)
    train = rng.gamma(shape=4.0, scale=20.0, size=300)
    test = rng.gamma(shape=4.0, scale=20.0, size=100)
    res = fit_gamma_gamma_bayes(train, test, a_0=1.0, b_0=1.0, k=4.0, unit="Mbps")

    assert res.a_n == pytest.approx(1.0 + 300 * 4.0)
    assert res.b_n == pytest.approx(1.0 + float(np.sum(train)))

    theo_mean, theo_var = stats.betaprime.stats(
        res.k_fixed, res.a_n, scale=res.b_n, moments="mv"
    )
    assert res.pred_mean == pytest.approx(float(theo_mean))
    assert res.pred_var == pytest.approx(float(theo_var))

    # Existence guard: a_n <= 1 => neither predictive mean nor variance exists
    low_an = fit_gamma_gamma_bayes(
        np.array([10.0, 20.0]), np.array([15.0]), a_0=0.2, b_0=1.0, k=0.3
    )
    assert low_an.a_n == pytest.approx(0.8)
    assert np.isnan(low_an.pred_mean)
    assert np.isnan(low_an.pred_var)

    # Existence guard: 1 < a_n <= 2 => finite mean, NaN variance
    mid_an = fit_gamma_gamma_bayes(
        np.array([10.0, 20.0]), np.array([15.0]), a_0=0.5, b_0=1.0, k=0.5
    )
    assert mid_an.a_n == pytest.approx(1.5)
    assert np.isfinite(mid_an.pred_mean)
    assert np.isnan(mid_an.pred_var)


def test_zero_data_leakage_and_unit_scaling_invariants() -> None:
    clean_df = pd.read_csv(PROCESSED_CSV_PATH)
    clean_df["timestamp"] = pd.to_datetime(clean_df["timestamp"], utc=True)

    c13 = clean_df.loc[clean_df["client"] == "client13"].copy()
    _tr_c13, te_c13 = temporal_train_test_split(c13, train_frac=0.7)

    # Corrupt test-set metrics in a cloned DataFrame; training posteriors and predictive must NOT change.
    leaked_df = clean_df.copy()
    test_mask = (leaked_df["client"] == "client13") & (
        leaked_df["timestamp"] >= te_c13["timestamp"].min()
    )
    for col in (
        "download_throughput_bps",
        "upload_throughput_bps",
        "rtt_download_sec",
        "rtt_upload_sec",
    ):
        leaked_df.loc[test_mask, col] = leaked_df.loc[test_mask, col] * 5.0
    leaked_df.loc[test_mask, "packet_loss_percent"] = 99.0

    orig_tbl = fit_bayes_table(clean_df, clients=("client13",), display_units=True)
    leak_tbl = fit_bayes_table(leaked_df, clients=("client13",), display_units=True)

    unchanged_cols = [
        "n_train",
        "fixed_param",
        "post_param1",
        "post_param2",
        "post_param_mean",
        "post_param_std",
        "mle_train_param",
        "pred_mean",
        "pred_var",
    ]
    pd.testing.assert_frame_equal(orig_tbl[unchanged_cols], leak_tbl[unchanged_cols])
    assert not np.allclose(orig_tbl["test_mean"], leak_tbl["test_mean"])

    # Verify SI vs display unit scaling on real data
    disp_tbl = fit_bayes_table(clean_df, clients=SELECTED_CLIENTS, display_units=True)
    si_tbl = fit_bayes_table(clean_df, clients=SELECTED_CLIENTS, display_units=False)
    merged = disp_tbl.merge(
        si_tbl, on=["client", "metric", "prior_regime"], suffixes=("_d", "_si")
    )

    nn = merged[merged["model_d"] == "Normal-Normal"]
    assert np.allclose(nn["post_param_mean_d"], nn["post_param_mean_si"] * 1e3)
    assert np.allclose(nn["pred_var_d"], nn["pred_var_si"] * 1e6)

    gg = merged[merged["model_d"] == "Gamma-Gamma"]
    assert np.allclose(gg["fixed_param_d"], gg["fixed_param_si"], rtol=1e-6)
    assert np.allclose(
        gg["post_param_mean_d"], gg["post_param_mean_si"] * 1e6, rtol=1e-6
    )
    assert np.allclose(gg["pred_mean_d"], gg["pred_mean_si"] * 1e-6, rtol=1e-6)


def test_bayes_validation_errors_and_real_csv_smoke(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="tau0_2"):
        fit_normal_normal_bayes([1.0, 2.0], [3.0], mu_0=0.0, tau0_2=0.0)

    with pytest.raises(ValueError, match="a_0 and b_0"):
        fit_beta_binomial_bayes([0.1, 0.2], [0.1], a_0=0.0, b_0=1.0)

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fit_beta_binomial_bayes([1.5, 0.2], [0.1], a_0=1.0, b_0=1.0)

    with pytest.raises(ValueError, match="strictly positive"):
        fit_gamma_gamma_bayes([1.0, 0.0], [2.0], a_0=1.0, b_0=1.0, k=2.0)

    with pytest.raises(ValueError, match="non-NaN"):
        fit_normal_normal_bayes([np.nan], [1.0], mu_0=0.0, tau0_2=1.0)

    clean_df = pd.read_csv(PROCESSED_CSV_PATH)
    clean_df["timestamp"] = pd.to_datetime(clean_df["timestamp"], utc=True)
    with pytest.raises(ValueError, match="Unknown prior regime"):
        fit_bayes_table(clean_df, prior_regimes=("invalid",))

    exported = run_bayes_tables(clean_path=PROCESSED_CSV_PATH, tables_dir=tmp_path)
    assert set(exported) == {
        "bayes_posterior_display",
        "bayes_posterior_si",
        "bayes_sensitivity_summary",
    }
    disp = exported["bayes_posterior_display"]
    assert len(disp) == 20
    assert (disp.loc[disp["client"] == "client13", "n_train"] == 450).all()
    assert (disp.loc[disp["client"] == "client13", "n_test"] == 194).all()
    assert (disp.loc[disp["client"] == "client10", "n_train"] == 464).all()
    assert (disp.loc[disp["client"] == "client10", "n_test"] == 200).all()
    assert np.all(np.isfinite(disp["pred_mean"]))
    assert np.all(np.isfinite(disp["pred_var"]))

    bb = disp[disp["model"] == "Beta-Binomial"]
    assert (bb["fixed_param"] == BINOMIAL_N_T).all()
    assert np.all(np.isfinite(bb["pred_frac_mean"]))

    sens = exported["bayes_sensitivity_summary"]
    assert len(sens) == 10
    assert (tmp_path / "bayes_sensitivity_summary.csv").is_file()
    sens_recomputed = summarize_prior_sensitivity(disp)
    pd.testing.assert_frame_equal(sens, sens_recomputed)
