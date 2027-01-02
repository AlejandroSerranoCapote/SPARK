import numpy as np
import pytest

from spark.data.dataset import SpectroscopyDataset
from spark.core.fitting.fit import (
    convolved_exp_vectorized,
    get_sequential_populations,
    convolved_stretched_exp_vectorized,
)
from spark.core.fitting.global_fitter import GlobalFitter
from spark.core.fitting.optimizer import fit


@pytest.mark.parametrize(
    "t_unit,wl_unit,w_true,t0_true,taus_true,td_bounds,wl_bounds",
    [
        ("fs", "eV", 150.0, 10.0, [1200.0, 25000.0], (-500.0, 60000.0), (1.6, 3.0)),
        ("ps", "nm", 0.15, 0.02, [1.5, 45.0], (-1.0, 120.0), (450.0, 750.0)),
        ("ns", "cm⁻¹", 0.0002, 0.0001, [0.005, 0.25], (-0.002, 0.8), (13000.0, 22000.0)),
        ("µs", "nm", 0.001, 0.0, [0.02, 0.8], (-0.01, 2.5), (450.0, 750.0)),
        ("s", "eV", 1e-9, 0.0, [2e-8, 5e-7], (-5e-9, 1.5e-6), (1.5, 3.0)),
    ],
)
def test_parallel_das_multi_units(t_unit, wl_unit, w_true, t0_true, taus_true, td_bounds, wl_bounds):
    """VarPro Parallel (DAS) fit must recover exact lifetimes in any time/spectral unit."""
    td = np.linspace(td_bounds[0], td_bounds[1], 140)
    wl = np.linspace(wl_bounds[0], wl_bounds[1], 25)
    wl_n = (wl - wl.min()) / (wl.max() - wl.min())

    C_true = convolved_exp_vectorized(td, t0_true, taus_true, w_true)
    S_true = np.vstack([
        np.exp(-((wl_n - 0.3) / 0.15) ** 2),
        -0.8 * np.exp(-((wl_n - 0.7) / 0.18) ** 2),
    ])
    data = (C_true @ S_true).T

    ds = SpectroscopyDataset(data, wl, td)
    ds.native_wl_unit = wl_unit
    ds.native_time_unit = t_unit

    fitter = GlobalFitter(ds, "Parallel", 2, use_artifact=False, use_nnls=False)
    ini = np.array([w_true * 1.4, t0_true, taus_true[0] * 1.6, taus_true[1] * 0.6])
    limi = np.array([w_true * 0.05, td_bounds[0], taus_true[0] * 0.01, taus_true[0] * 0.01])
    lims = np.array([w_true * 20.0, td_bounds[1], taus_true[1] * 100.0, taus_true[1] * 100.0])
    is_fixed = np.zeros(4, dtype=bool)

    res = fit(ds, fitter.build_C_matrix, ini, limi, lims, is_fixed, 2, enforce_tau_order=True)
    taus_fit = sorted(res.x[2:4])
    assert abs(taus_fit[0] - taus_true[0]) / taus_true[0] < 1e-3
    assert abs(taus_fit[1] - taus_true[1]) / taus_true[1] < 1e-3


def test_sequential_sas_bateman():
    """Sequential (SAS) Bateman model accurately recovers cascading lifetimes."""
    td = np.unique(np.concatenate([np.linspace(-1.0, 2.0, 60), np.geomspace(2.0, 200.0, 60)]))
    wl = np.linspace(450.0, 750.0, 25)
    wl_n = (wl - wl.min()) / (wl.max() - wl.min())

    w_true, t0_true, taus_true = 0.15, 0.0, [2.0, 30.0]
    C_true = np.column_stack(get_sequential_populations(td, t0_true, w_true, taus_true))
    S_true = np.vstack([
        np.exp(-((wl_n - 0.3) / 0.15) ** 2),
        np.exp(-((wl_n - 0.7) / 0.15) ** 2),
    ])
    ds = SpectroscopyDataset((C_true @ S_true).T, wl, td)

    fitter = GlobalFitter(ds, "Sequential", 2, use_nnls=True)
    ini = np.array([0.2, 0.05, 3.0, 50.0])
    limi = np.array([0.01, -1.0, 0.05, 0.05])
    lims = np.array([2.0, 1.0, 500.0, 500.0])
    is_fixed = np.zeros(4, dtype=bool)

    res = fit(ds, fitter.build_C_matrix, ini, limi, lims, is_fixed, 2, use_nnls=True, enforce_tau_order=True)
    assert abs(res.x[2] - 2.0) / 2.0 < 1e-2
    assert abs(res.x[3] - 30.0) / 30.0 < 1e-2
    # NNLS spectra must be non-negative
    assert np.min(res.amplitudes) >= -1e-9


def test_stretched_kww_fit():
    """Stretched exponential (KWW) model recovers tau and stretching exponent beta."""
    td = np.unique(np.concatenate([np.linspace(-1.0, 2.0, 50), np.geomspace(2.0, 150.0, 50)]))
    wl = np.linspace(450.0, 700.0, 20)
    wl_n = (wl - wl.min()) / (wl.max() - wl.min())

    w_true, t0_true, tau_true, beta_true = 0.15, 0.0, 12.0, 0.65
    C_true = convolved_stretched_exp_vectorized(td, t0_true, [tau_true], [beta_true], w_true)
    S_true = np.exp(-((wl_n - 0.5) / 0.2) ** 2)[np.newaxis, :]
    ds = SpectroscopyDataset((C_true @ S_true).T, wl, td)

    fitter = GlobalFitter(ds, "Stretched Exponential", 1)
    ini = np.array([0.2, 0.0, 18.0, 0.8])
    limi = np.array([0.01, -1.0, 0.1, 0.1])
    lims = np.array([2.0, 1.0, 500.0, 2.0])
    is_fixed = np.zeros(4, dtype=bool)

    res = fit(ds, fitter.build_C_matrix, ini, limi, lims, is_fixed, 1, enforce_tau_order=False)
    assert abs(res.x[2] - tau_true) / tau_true < 2e-2
    assert abs(res.x[3] - beta_true) / beta_true < 2e-2
