import numpy as np

from spark.core.chirp import cauchy_t0_model, detect_chirp_points, fit_t0
from spark.core.fitting.fit import convolved_exp_vectorized
from spark.gui.dialogs import subtract_background_from_matrix, erase_noisy_peaks_in_matrix


def _make_chirped_dataset(sign=1.0, seed=42):
    rng = np.random.default_rng(seed)
    td = np.unique(np.concatenate([
        np.linspace(-10.0, -2.0, 10),
        np.linspace(-2.0, 4.0, 120),
        np.geomspace(4.0, 2000.0, 50),
    ]))
    wl = np.linspace(390.0, 850.0, 120)
    t0_true = cauchy_t0_model(wl, -0.3, 0.55, 0.25, 0.0)

    data = np.zeros((len(wl), len(td)))
    for i, w in enumerate(wl):
        amp_fast = 10.0 * np.exp(-((w - 500.0) / 35.0) ** 2)
        amp_slow = 8.0 * np.exp(-((w - 560.0) / 55.0) ** 2)
        c_fast = convolved_exp_vectorized(td, t0_true[i], [8.0], 0.25)[:, 0]
        c_slow = convolved_exp_vectorized(td, t0_true[i], [120.0], 0.25)[:, 0]
        data[i, :] = sign * (amp_fast * c_fast + amp_slow * c_slow)
    data += rng.normal(0.0, 0.35, size=data.shape)
    return wl, td, data, t0_true


def test_cauchy_chirp_flups_noisy():
    wl, td, data, t0_true = _make_chirped_dataset(sign=1.0)
    det = detect_chirp_points(wl, td, data, method="derivative", threshold_pct=15.0, outlier_sigma=2.5, max_points=35)
    assert len(det["w_points"]) >= 10

    res = fit_t0(det["w_points"], det["t0_points"], wl, td, data, mode="cauchy", weights=det["weights"])
    assert np.all(np.isfinite(res["t0_lambda"]))
    active = (wl >= 460.0) & (wl <= 640.0)
    rms_err = np.sqrt(np.mean((res["t0_lambda"][active] - t0_true[active]) ** 2))
    assert rms_err < 0.08


def test_cauchy_chirp_tas_negative_bleach():
    wl, td, data, t0_true = _make_chirped_dataset(sign=-1.0)
    det = detect_chirp_points(wl, td, data, method="derivative", threshold_pct=15.0, outlier_sigma=2.5, max_points=35)
    assert len(det["w_points"]) >= 10

    res = fit_t0(det["w_points"], det["t0_points"], wl, td, data, mode="cauchy", weights=det["weights"])
    assert np.all(np.isfinite(res["t0_lambda"]))
    active = (wl >= 460.0) & (wl <= 640.0)
    rms_err = np.sqrt(np.mean((res["t0_lambda"][active] - t0_true[active]) ** 2))
    assert rms_err < 0.08


def test_poly_and_nonlinear_chirp_finite():
    wl, td, data, _ = _make_chirped_dataset(sign=1.0)
    det = detect_chirp_points(wl, td, data, method="derivative")
    res_poly = fit_t0(det["w_points"], det["t0_points"], wl, td, data, mode="poly", weights=det["weights"])
    res_nl = fit_t0(det["w_points"], det["t0_points"], wl, td, data, mode="nonlinear", weights=det["weights"])
    assert np.all(np.isfinite(res_poly["t0_lambda"]))
    assert np.all(np.isfinite(res_nl["t0_lambda"]))


def test_background_corrector_and_peak_eraser():
    wl = np.linspace(450.0, 750.0, 50)
    td = np.linspace(-2.0, 20.0, 40)
    W, T = np.meshgrid(wl, td, indexing="ij")
    clean = np.exp(-((W - 600.0) / 40.0) ** 2) * np.where(T > 0, np.exp(-T / 5.0), 0.0)

    noisy = clean + 0.5
    noisy[10, 20] += 50.0
    noisy[35, 30] -= 40.0
    band = (wl >= 545.0) & (wl <= 560.0)
    noisy[band, :] += 15.0

    bg_corr, _, n_used = subtract_background_from_matrix(noisy, td, mode="range", t_min=-2.0, t_max=-0.5)
    assert n_used >= 3
    despiked, n_spikes = erase_noisy_peaks_in_matrix(bg_corr, wl, td, mode="auto_spikes", sigma=5.0, kernel=3)
    assert n_spikes >= 2
    final, n_band = erase_noisy_peaks_in_matrix(despiked, wl, td, mode="band", wl_min=545.0, wl_max=560.0, fill_method="interpolate")
    assert n_band > 0

    assert np.mean(np.abs(final[:, td < -0.5])) < 0.05
    assert abs(final[10, 20] - clean[10, 20]) < 0.2
    assert np.max(np.abs(final[band, :] - clean[band, :])) < 0.2
