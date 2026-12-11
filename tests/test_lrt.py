from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import PROCESSED_CSV_PATH, SELECTED_CLIENTS
from src.lrt import (
    fit_lrt_table,
    lrt_gamma_throughput,
    lrt_normal_rtt,
    run_lrt_tables,
)

SEED = 42


def test_lrt_gamma_closed_form_matches_loglik_and_null_zero() -> None:
    rng = np.random.default_rng(SEED)
    y_a = rng.gamma(shape=3.5, scale=40.0, size=120)
    y_b = rng.gamma(shape=3.5, scale=80.0, size=150)

    res = lrt_gamma_throughput(y_a, y_b, k=3.5, alpha=0.05, unit="Mbps")
    direct_w = -2.0 * (res.log_l0 - res.log_l1)
    assert res.w_obs == pytest.approx(direct_w, rel=1e-10)
    assert res.reject_h0 is True
    assert res.p_value < 1e-6

    # Equal group means => W_obs == 0, p_value == 1, do not reject H0
    same = np.array([100.0, 200.0, 300.0, 400.0])
    res_null = lrt_gamma_throughput(same, same.copy(), alpha=0.05, unit="Mbps")
    assert res_null.w_obs == pytest.approx(0.0, abs=1e-12)
    assert res_null.p_value == pytest.approx(1.0)
    assert res_null.reject_h0 is False


def test_lrt_normal_closed_form_matches_loglik_and_null_zero() -> None:
    rng = np.random.default_rng(SEED)
    y_a = rng.normal(loc=15.0, scale=6.0, size=100)
    y_b = rng.normal(loc=25.0, scale=6.0, size=110)

    res = lrt_normal_rtt(y_a, y_b, sigma2=36.0, alpha=0.05, unit="ms")
    direct_w = -2.0 * (res.log_l0 - res.log_l1)
    assert res.w_obs == pytest.approx(direct_w, rel=1e-10)
    assert res.reject_h0 is True
    assert res.p_value < 1e-6

    same = np.array([10.0, 12.0, 14.0, 16.0])
    res_null = lrt_normal_rtt(same, same.copy(), alpha=0.05, unit="ms")
    assert res_null.w_obs == pytest.approx(0.0, abs=1e-12)
    assert res_null.p_value == pytest.approx(1.0)
    assert res_null.reject_h0 is False


def test_lrt_synthetic_h0_and_h1_behavior() -> None:
    rng = np.random.default_rng(SEED)
    n_trials = 200
    gamma_rejects = 0
    normal_rejects = 0

    for _ in range(n_trials):
        g_a = rng.gamma(shape=4.0, scale=50.0, size=80)
        g_b = rng.gamma(shape=4.0, scale=50.0, size=90)
        if lrt_gamma_throughput(g_a, g_b, k=4.0, alpha=0.05).reject_h0:
            gamma_rejects += 1

        n_a = rng.normal(loc=20.0, scale=5.0, size=80)
        n_b = rng.normal(loc=20.0, scale=5.0, size=90)
        if lrt_normal_rtt(n_a, n_b, sigma2=25.0, alpha=0.05).reject_h0:
            normal_rejects += 1

    # Empirical Type-I error rate under H0 should stay close to alpha=0.05.
    assert 0.01 <= gamma_rejects / n_trials <= 0.12
    assert 0.01 <= normal_rejects / n_trials <= 0.12

    # Clear separation under H1
    res_g_h1 = lrt_gamma_throughput(
        rng.gamma(shape=4.0, scale=100.0, size=100),
        rng.gamma(shape=4.0, scale=30.0, size=100),
    )
    res_n_h1 = lrt_normal_rtt(
        rng.normal(loc=12.0, scale=4.0, size=100),
        rng.normal(loc=40.0, scale=4.0, size=100),
    )
    assert res_g_h1.reject_h0 is True and res_g_h1.p_value < 1e-6
    assert res_n_h1.reject_h0 is True and res_n_h1.p_value < 1e-6


def test_lrt_scale_invariance_si_vs_display() -> None:
    clean_df = pd.read_csv(PROCESSED_CSV_PATH)
    df_before = clean_df.copy(deep=True)

    disp = fit_lrt_table(clean_df, clients=SELECTED_CLIENTS, display_units=True)
    si = fit_lrt_table(clean_df, clients=SELECTED_CLIENTS, display_units=False)

    pd.testing.assert_frame_equal(clean_df, df_before)
    assert np.allclose(disp["w_obs"], si["w_obs"], rtol=1e-9)
    assert np.allclose(disp["p_value"], si["p_value"], rtol=1e-9)
    assert list(disp["reject_h0"]) == list(si["reject_h0"])


def test_lrt_validation_edge_cases() -> None:
    with pytest.raises(ValueError, match="alpha"):
        lrt_gamma_throughput([10.0, 20.0], [15.0, 25.0], alpha=1.0)

    with pytest.raises(ValueError, match="strictly positive"):
        lrt_gamma_throughput([10.0, 0.0], [15.0, 25.0])

    with pytest.raises(ValueError, match="inf"):
        lrt_normal_rtt([10.0, np.inf], [15.0, 25.0])

    with pytest.raises(ValueError, match="non-NaN"):
        lrt_normal_rtt([np.nan], [15.0, 25.0])

    with pytest.raises(ValueError, match="k must be"):
        lrt_gamma_throughput([10.0, 20.0], [15.0, 25.0], k=-1.0)

    with pytest.raises(ValueError, match="sigma2 must be"):
        lrt_normal_rtt([10.0, 20.0], [15.0, 25.0], sigma2=0.0)

    df_small = pd.DataFrame(
        {
            "client": ["c1", "c2"],
            "download_throughput_bps": [100e6, 200e6],
            "upload_throughput_bps": [50e6, 60e6],
            "rtt_download_sec": [0.01, 0.02],
            "rtt_upload_sec": [0.01, 0.02],
        }
    )
    with pytest.raises(ValueError, match="exactly 2 clients"):
        fit_lrt_table(df_small, clients=("c1",))


def test_run_lrt_tables_real_dataset_smoke(tmp_path: Path) -> None:
    exported = run_lrt_tables(clean_path=PROCESSED_CSV_PATH, tables_dir=tmp_path)
    assert set(exported) == {"lrt_results_display", "lrt_results_si"}
    disp = exported["lrt_results_display"]
    assert len(disp) == 4
    assert (disp["n_a"] == 644).all()
    assert (disp["n_b"] == 664).all()
    assert (disp["w_obs"] > 100.0).all()
    assert disp["reject_h0"].all()
    assert (tmp_path / "lrt_results_display.csv").is_file()
    assert (tmp_path / "lrt_results_si.csv").is_file()
