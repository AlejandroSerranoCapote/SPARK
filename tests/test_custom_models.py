import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from spark.data.dataset import SpectroscopyDataset
from spark.core.fitting.global_fitter import GlobalFitter
from spark.core.fitting.optimizer import fit
from spark.gui.model_builder import ModelBuilderDialog


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _compile_and_fit(qapp, script, init_states, dark_states, true_w, true_t0, true_params, td):
    dlg = ModelBuilderDialog()
    dlg.tabs.setCurrentIndex(1)
    dlg.text_script.setPlainText(script)
    dlg.line_initial_states.setText(init_states)
    if hasattr(dlg, "line_dark_states"):
        dlg.line_dark_states.setText(dark_states)
    dlg.update_latex_preview()
    assert "Syntax Error" not in dlg.lbl_syntax_status.text()

    model = dlg.get_compiled_model(silent=True)
    assert model is not None

    wl = np.linspace(450.0, 750.0, 25)
    wl_n = (wl - wl.min()) / (wl.max() - wl.min())
    p_vec = np.array([true_params[lbl] for lbl in model.param_labels], dtype=float)
    C_true = model.get_concentration_matrix(p_vec, td, true_w, true_t0)
    assert np.all(np.isfinite(C_true))

    n_st = len(model.states)
    S_true = np.zeros((n_st, len(wl)))
    for k in range(n_st):
        center = 0.2 + 0.6 * (k / max(n_st - 1, 1))
        S_true[k, :] = ((-1) ** k) * np.exp(-((wl_n - center) / 0.16) ** 2)
    ds = SpectroscopyDataset((C_true @ S_true).T, wl, td)

    fitter = GlobalFitter(ds, "Custom GUI Model", n_st, custom_model=model)
    n_kin = fitter.get_num_kinetic_params()
    _, p_low, p_upp = model.get_default_guesses_and_bounds()

    ini = np.concatenate([[true_w * 1.3, true_t0], p_vec * 1.5])
    limi = np.concatenate([[true_w * 0.05, td.min()], np.minimum(p_low, p_vec * 0.01)])
    lims = np.concatenate([[true_w * 20.0, td.max()], np.maximum(p_upp, p_vec * 100.0)])
    is_fixed = np.zeros(n_kin, dtype=bool)

    res = fit(ds, fitter.build_C_matrix, ini, limi, lims, is_fixed, n_st, enforce_tau_order=False)
    fit_p = res.x[2 : 2 + len(model.param_labels)]
    max_rel_err = float(np.max(np.abs(fit_p - p_vec) / np.maximum(np.abs(p_vec), 1e-12)))
    rmsd = float(np.sqrt(np.mean(res.resid ** 2)))
    return model, max_rel_err, rmsd


def test_sympy_builtin_trap_names(qapp):
    td = np.unique(np.concatenate([np.linspace(-1.0, 2.0, 50), np.geomspace(2.0, 200.0, 50)]))
    _, max_err, _ = _compile_and_fit(
        qapp,
        "dS/dt = -k1*S\ndI/dt = k1*S - k2*I\ndE/dt = k2*I - k3*E",
        "S", "", 0.15, 0.0, {"k1": 0.5, "k2": 0.08, "k3": 0.01}, td,
    )
    assert max_err < 1e-3


def test_special_state_name_and_dark_state(qapp):
    td = np.unique(np.concatenate([np.linspace(-1.0, 2.0, 50), np.geomspace(2.0, 200.0, 50)]))
    _, max_err, _ = _compile_and_fit(
        qapp,
        "d[S1*]/dt = -(1/tau1)*[S1*]\nd[S1]/dt = (1/tau1)*[S1*] - (1/tau2)*[S1]\nd[GS]/dt = (1/tau2)*[S1]",
        "S1*", "GS", 0.15, 0.0, {"tau1": 2.0, "tau2": 35.0}, td,
    )
    assert max_err < 1e-3


def test_reversible_equilibrium(qapp):
    td = np.unique(np.concatenate([np.linspace(-1.0, 2.0, 50), np.geomspace(2.0, 200.0, 50)]))
    _, max_err, _ = _compile_and_fit(
        qapp,
        "d[A]/dt = -(k_fwd + k_dA)*[A] + k_rev*[B]\nd[B]/dt = k_fwd*[A] - (k_rev + k_dB)*[B]",
        "A", "", 0.15, 0.0, {"k_dA": 0.02, "k_dB": 0.05, "k_fwd": 0.4, "k_rev": 0.15}, td,
    )
    assert max_err < 1e-2


def test_nonlinear_eea_and_ns_scale(qapp):
    td_ps = np.unique(np.concatenate([np.linspace(-1.0, 2.0, 50), np.geomspace(2.0, 200.0, 50)]))
    model, max_err, _ = _compile_and_fit(
        qapp,
        "dN/dt = -k1*N - gamma*N^2",
        "N", "", 0.15, 0.0, {"gamma": 0.35, "k1": 0.02}, td_ps,
    )
    assert not model.is_linear
    assert max_err < 1e-3

    # Same non-linear model in nanoseconds
    _, max_err_ns, _ = _compile_and_fit(
        qapp,
        "dN/dt = -k1*N - gamma*N**2",
        "N", "", 0.0002, 0.0, {"gamma": 350.0, "k1": 20.0}, td_ps * 1e-3,
    )
    assert max_err_ns < 1e-3
