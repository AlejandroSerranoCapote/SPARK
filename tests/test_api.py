import os
import subprocess
import sys
import numpy as np

from spark import TA, FitAnalysis, compile_ode_model
from spark.core.chirp import cauchy_t0_model
from spark.core.fitting.fit import convolved_exp_vectorized


def _synthetic_ta(taus=(1.5, 40.0), w=0.15, t0=0.0, noise=0.0, bg=0.0, time_unit="ps"):
    rng = np.random.default_rng(7)
    td = np.unique(np.concatenate([np.linspace(-2.0, 2.0, 50), np.geomspace(2.0, 180.0, 50)]))
    wl = np.linspace(450.0, 750.0, 30)
    wl_n = (wl - wl.min()) / (wl.max() - wl.min())
    C = convolved_exp_vectorized(td, t0, list(taus), w)
    S = np.vstack([
        np.exp(-((wl_n - 0.3) / 0.16) ** 2),
        -0.75 * np.exp(-((wl_n - 0.7) / 0.18) ** 2),
    ])
    data = (C @ S).T + bg
    if noise > 0:
        data += rng.normal(0.0, noise, size=data.shape)
    return data, wl, td, time_unit


def test_ta_fluent_preprocessing_and_parallel_fit():
    data, wl, td, _ = _synthetic_ta(taus=(2.0, 35.0), noise=0.005, bg=0.5)
    # Add isolated cosmic ray spike
    data[12, 60] += 25.0

    exp = (
        TA(data=data, wl=wl, td=td, wl_unit="nm", time_unit="ps")
        .subtract_background(t_min=-2.0, t_max=-0.5)
        .despike(sigma=5.0, kernel=3)
    )
    assert np.mean(np.abs(exp.data[:, td < -0.5])) < 0.02
    assert abs(exp.data[12, 60]) < 1.5

    svd_res = exp.svd(n_components=4)
    assert len(svd_res["singular_values"]) == 4
    assert svd_res["cumulative_pct"][1] > 95.0

    res = exp.fit(model="parallel", n=2, weights="auto")
    assert isinstance(res, FitAnalysis)
    assert abs(res.taus[0] - 2.0) / 2.0 < 0.05
    assert abs(res.taus[1] - 35.0) / 35.0 < 0.05
    assert res.r_squared > 0.99
    assert np.isfinite(res.chi2_red) and np.isfinite(res.aic) and np.isfinite(res.bic)

    summary_txt = res.summary()
    assert "SPARK FitAnalysis Summary" in summary_txt
    assert "AIC / BIC" in summary_txt

    df_params = res.to_dataframe("params")
    df_spec = res.to_dataframe("spectra")
    assert "parameter" in df_params.columns and len(df_params) == 4
    assert "S1" in df_spec.columns and len(df_spec) == len(wl)


def test_ta_custom_ode_headless():
    td = np.unique(np.concatenate([np.linspace(-1.0, 2.0, 45), np.geomspace(2.0, 180.0, 45)]))
    wl = np.linspace(450.0, 700.0, 20)
    wl_n = (wl - wl.min()) / (wl.max() - wl.min())

    ode = "dN/dt = -k1*N - gamma*N^2"
    m = compile_ode_model(ode, initial_states=["N"])
    assert not m.is_linear

    p_true = np.array([0.35, 0.02])  # alphabetical: gamma, k1
    C_true = m.get_concentration_matrix(p_true, td, 0.15, 0.0)
    S_true = np.exp(-((wl_n - 0.5) / 0.2) ** 2)[np.newaxis, :]
    exp = TA(data=(C_true @ S_true).T, wl=wl, td=td)

    res = exp.fit(ode=ode, initial_states=["N"], ini=[0.2, 0.0, 0.5, 0.03])
    assert res.r_squared > 0.999
    assert abs(res.params["gamma"] - 0.35) / 0.35 < 0.01
    assert abs(res.params["k1"] - 0.02) / 0.02 < 0.01


def test_ta_auto_chirp_and_unit_conversion():
    rng = np.random.default_rng(1)
    td = np.unique(np.concatenate([np.linspace(-5.0, 4.0, 90), np.geomspace(4.0, 200.0, 30)]))
    wl = np.linspace(420.0, 720.0, 60)
    t0_true = cauchy_t0_model(wl, -0.2, 0.5, 0.2, 0.0)
    data = np.zeros((len(wl), len(td)))
    for i, w in enumerate(wl):
        amp = 5.0 * np.exp(-((w - 550.0) / 50.0) ** 2)
        data[i, :] = amp * convolved_exp_vectorized(td, t0_true[i], [15.0], 0.25)[:, 0]
    data += rng.normal(0.0, 0.08, size=data.shape)

    exp = TA(data=data, wl=wl, td=td).auto_chirp(model="cauchy")
    assert exp.chirp_result is not None
    assert np.all(np.isfinite(exp.chirp_result["t0_lambda"]))

    exp.convert_units(wl_unit="eV", time_unit="ns")
    assert exp.wl_unit == "eV" and exp.time_unit == "ns"
    assert exp.td.max() < 1.0


def test_ta_loads_example_data():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    flups_csv = os.path.join(repo_root, "example_data", "FLUPS_csv", "flups_example.csv")
    if os.path.isfile(flups_csv):
        exp = TA(flups_csv)
        assert exp.data.shape == (len(exp.wl), len(exp.td))


def test_spark_api_imports_without_pyqt5():
    """Verifies `import spark` and `from spark import TA` never require PyQt5."""
    code = (
        "import sys; sys.modules['PyQt5'] = None; "
        "from spark import TA, FitAnalysis, compile_ode_model; "
        "print('HEADLESS_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert "HEADLESS_OK" in proc.stdout
