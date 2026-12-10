from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma

from src.data import PROCESSED_CSV_PATH, SELECTED_CLIENTS
from src.mle import (
    fit_binomial_mle,
    fit_gamma_mle,
    fit_mle_table,
    fit_normal_mle,
    loss_percent_to_counts,
    run_mle_tables,
)


def test_fit_gamma_mle_recovers_parameters_and_scale_invariance() -> None:
    rng = np.random.default_rng(42)
    k_true = 4.5
    beta_true = 0.02
    sample = rng.gamma(shape=k_true, scale=1.0 / beta_true, size=5000)
    sample_with_nan = np.append(sample, [np.nan])

    res = fit_gamma_mle(sample_with_nan, unit="bps")
    assert res.n == 5000
    assert res.unit == "bps"
    assert res.k == pytest.approx(k_true, rel=0.06)
    assert res.beta == pytest.approx(beta_true, rel=0.06)
    assert res.scale == pytest.approx(1.0 / res.beta)
    assert res.mean == pytest.approx(res.k / res.beta)
    assert res.var == pytest.approx(res.k / (res.beta**2))

    # Scaling y by c = 1e-6 keeps k invariant and maps beta -> beta / c, scale -> scale * c.
    c = 1e-6
    res_scaled = fit_gamma_mle(sample * c, unit="Mbps")
    assert res_scaled.k == pytest.approx(res.k, rel=1e-6)
    assert res_scaled.beta == pytest.approx(res.beta / c, rel=1e-6)
    assert res_scaled.scale == pytest.approx(res.scale * c, rel=1e-6)


def test_fit_normal_mle_uses_ddof0_and_recovers_parameters() -> None:
    exact = pd.Series([10.0, 20.0, 30.0, 40.0, np.nan])
    res_exact = fit_normal_mle(exact, unit="ms")
    assert res_exact.n == 4
    assert res_exact.mu == pytest.approx(25.0)
    # MLE variance divides by n (ddof=0): (15^2 + 5^2 + 5^2 + 15^2) / 4 = 125.0 (not 500/3).
    assert res_exact.sigma2 == pytest.approx(125.0)
    assert res_exact.sigma == pytest.approx(np.sqrt(125.0))

    rng = np.random.default_rng(42)
    sample = rng.normal(loc=15.0, scale=4.0, size=5000)
    res_synth = fit_normal_mle(sample, unit="ms")
    assert res_synth.mu == pytest.approx(15.0, rel=0.05)
    assert res_synth.sigma2 == pytest.approx(16.0, rel=0.06)


def test_fit_binomial_mle_exact_values_boundaries_and_recovery() -> None:
    res = fit_binomial_mle(pd.Series([0.0, 0.05, 0.10, np.nan]), n_t=1000)
    assert res.n_obs == 3
    assert res.n_t == 1000
    assert res.x_tot == 150
    assert res.n_tot == 3000
    assert res.p_hat == pytest.approx(0.05)
    assert res.count_mean == pytest.approx(50.0)
    assert res.count_var_theo == pytest.approx(1000.0 * 0.05 * 0.95)
    assert res.count_var_obs == pytest.approx(2500.0)

    # Boundary loss fractions 0% and 100%.
    res_zero = fit_binomial_mle(np.array([0.0, 0.0, 0.0]), n_t=1000)
    assert res_zero.p_hat == 0.0
    assert res_zero.count_var_theo == 0.0
    assert res_zero.loglik == pytest.approx(0.0)

    res_one = fit_binomial_mle(np.array([1.0, 1.0]), n_t=1000)
    assert res_one.p_hat == 1.0
    assert res_one.count_var_theo == 0.0
    assert res_one.loglik == pytest.approx(0.0)

    # Synthetic recovery from Binomial(n_t=1000, p=0.04).
    rng = np.random.default_rng(42)
    counts = rng.binomial(n=1000, p=0.04, size=2000)
    res_synth = fit_binomial_mle(counts / 1000.0, n_t=1000)
    assert res_synth.p_hat == pytest.approx(0.04, abs=0.002)

    converted = loss_percent_to_counts(pd.Series([0.0, 5.5, 22.389, np.nan]), n_t=1000)
    assert list(converted) == [0, 55, 224]


def test_mle_edge_cases_raise_value_error() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        fit_gamma_mle(np.array([np.nan, 10.0]))
    with pytest.raises(ValueError, match="strictly positive"):
        fit_gamma_mle(np.array([0.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="strictly positive"):
        fit_gamma_mle(np.array([-1.0, 1.0, 2.0]))
    with pytest.raises(ValueError, match="non-zero sample variance"):
        fit_gamma_mle(np.array([5.0, 5.0, 5.0]))

    with pytest.raises(ValueError, match="at least 2"):
        fit_normal_mle(np.array([np.nan]))
    with pytest.raises(ValueError, match="strictly positive sample variance"):
        fit_normal_mle(np.array([3.0, 3.0, 3.0]))

    with pytest.raises(ValueError, match="at least 1"):
        fit_binomial_mle(np.array([np.nan]))
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        fit_binomial_mle(np.array([0.1, 15.0]))
    with pytest.raises(ValueError, match="within \\[0, 100\\]"):
        loss_percent_to_counts(np.array([-0.5, 2.0]))
    with pytest.raises(ValueError, match="positive integer"):
        fit_binomial_mle(np.array([0.1]), n_t=0)


def test_fit_mle_table_real_dataset_invariants_and_immutability() -> None:
    df = pd.read_csv(PROCESSED_CSV_PATH)
    df_before = df.copy(deep=True)

    si_df = fit_mle_table(df, clients=SELECTED_CLIENTS, display_units=False)
    disp_df = fit_mle_table(df, clients=SELECTED_CLIENTS, display_units=True)

    pd.testing.assert_frame_equal(df, df_before)
    assert len(si_df) == 10
    assert len(disp_df) == 10

    merged = si_df.merge(disp_df, on=["client", "metric"], suffixes=("_si", "_disp"))

    gamma_rows = merged[merged["model_si"] == "Gamma(k, beta)"]
    assert (gamma_rows["unit_si"] == "bps").all()
    assert (gamma_rows["unit_disp"] == "Mbps").all()
    assert np.allclose(gamma_rows["param1_value_disp"], gamma_rows["param1_value_si"])
    assert np.allclose(
        gamma_rows["param2_value_disp"], gamma_rows["param2_value_si"] * 1e6
    )

    norm_rows = merged[merged["model_si"] == "Normal(mu, sigma2)"]
    assert (norm_rows["unit_si"] == "s").all()
    assert (norm_rows["unit_disp"] == "ms").all()
    assert np.allclose(
        norm_rows["param1_value_disp"], norm_rows["param1_value_si"] * 1e3
    )
    assert np.allclose(
        norm_rows["param2_value_disp"], norm_rows["param2_value_si"] * 1e6
    )

    bin_rows = merged[merged["model_si"] == "Binomial(n_t, p)"]
    assert (bin_rows["n_t_disp"] == 1000).all()
    assert np.allclose(bin_rows["param1_value_disp"], bin_rows["param1_value_si"])


def test_gamma_mle_satisfies_score_equation_synthetic_and_real() -> None:
    rng = np.random.default_rng(42)
    sample = rng.gamma(shape=3.2, scale=50.0, size=500)
    res = fit_gamma_mle(sample, unit="Mbps")
    lhs = float(np.log(res.k) - digamma(res.k))
    rhs = float(np.log(np.mean(sample)) - np.mean(np.log(sample)))
    assert lhs == pytest.approx(rhs, abs=1e-7)

    df = pd.read_csv(PROCESSED_CSV_PATH)
    c13_dl = (
        df.loc[df["client"] == "client13", "download_throughput_bps"]
        .dropna()
        .to_numpy(dtype=float)
        * 1e-6
    )
    res_real = fit_gamma_mle(c13_dl, unit="Mbps")
    lhs_real = float(np.log(res_real.k) - digamma(res_real.k))
    rhs_real = float(np.log(np.mean(c13_dl)) - np.mean(np.log(c13_dl)))
    assert lhs_real == pytest.approx(rhs_real, abs=1e-7)


def test_mle_inf_and_invalid_n_t_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        fit_gamma_mle(np.array([1.0, 2.0, np.inf]))
    with pytest.raises(ValueError, match="non-finite"):
        fit_normal_mle(np.array([1.0, 2.0, -np.inf]))
    with pytest.raises(ValueError, match="non-finite"):
        fit_binomial_mle(np.array([0.1, np.inf]))
    with pytest.raises(ValueError, match="non-finite"):
        loss_percent_to_counts(np.array([1.0, -np.inf]))

    for bad_nt in (True, False, 10.5, 10.0, np.nan):
        with pytest.raises(ValueError, match="positive integer"):
            fit_binomial_mle(np.array([0.1]), n_t=bad_nt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="positive integer"):
            loss_percent_to_counts(np.array([10.0]), n_t=bad_nt)  # type: ignore[arg-type]


def test_fit_mle_table_validation_fallback_and_run_mle_tables(tmp_path: Path) -> None:
    df = pd.read_csv(PROCESSED_CSV_PATH)

    with pytest.raises(ValueError, match="Missing required 'client'"):
        fit_mle_table(df.drop(columns=["client"]))
    with pytest.raises(ValueError, match="cannot be empty"):
        fit_mle_table(df, clients=())
    with pytest.raises(ValueError, match="not found"):
        fit_mle_table(df, clients=("client99",))
    with pytest.raises(ValueError, match="Missing required column"):
        fit_mle_table(df.drop(columns=["rtt_download_sec"]))
    with pytest.raises(ValueError, match="Missing required column"):
        fit_mle_table(df.drop(columns=["packet_loss_frac", "packet_loss_percent"]))

    bad_str = df.head(20).copy()
    bad_str["rtt_upload_sec"] = bad_str["rtt_upload_sec"].astype(object)
    bad_str.iloc[0, bad_str.columns.get_loc("rtt_upload_sec")] = "corrupted"
    with pytest.raises(ValueError):
        fit_mle_table(bad_str, clients=(str(bad_str.iloc[0]["client"]),))

    # Fallback when packet_loss_frac column is absent uses packet_loss_percent / 100.
    with_frac = fit_mle_table(df, clients=("client13",))
    without_frac = fit_mle_table(
        df.drop(columns=["packet_loss_frac"]), clients=("client13",)
    )
    pd.testing.assert_frame_equal(with_frac, without_frac)

    exported = run_mle_tables(
        clean_path=PROCESSED_CSV_PATH,
        tables_dir=tmp_path,
        clients=SELECTED_CLIENTS,
    )
    assert set(exported.keys()) == {"mle_estimates_si", "mle_estimates_display"}
    for name, table in exported.items():
        csv_path = tmp_path / f"{name}.csv"
        assert csv_path.exists()
        assert len(table) == 10
