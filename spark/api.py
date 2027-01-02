"""
High-level headless mathematical API for SPARK.

Example
-------
>>> from spark import TA
>>> exp = TA("example_data/FLUPS_csv/flups_example.csv")
>>> exp.subtract_background(n_pts=5).despike(sigma=5.0).auto_chirp()
>>> res = exp.fit(model="parallel", n=2, artifact="both")
>>> print(res.summary())
>>> res.plot_overview()
"""

import os
import struct
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from spark.data.dataset import SpectroscopyDataset
from spark.core.chirp import (
    detect_chirp_points,
    fit_t0,
    cauchy_t0_model,
    apply_t0_correction_cauchy,
    apply_t0_correction_poly,
    apply_t0_correction_nonlinear,
)
from spark.core.preprocessing import (
    subtract_background_from_matrix,
    erase_noisy_peaks_in_matrix,
    subtract_solvent_from_matrix,
)
from spark.core.fitting.fit import eval_varpro_model
from spark.core.fitting.global_fitter import GlobalFitter
from spark.core.ode_compiler import compile_ode_model


# ==============================================================================
# PURE HEADLESS LOADERS (ZERO PYQT5 DEPENDENCY)
# ==============================================================================

def _read_ufs_headless(path):
    """Reads an Ultrafast Systems binary `.ufs` file without importing PyQt5."""
    def _read_str(f):
        raw_len = f.read(4)
        if len(raw_len) < 4:
            return ""
        n = struct.unpack('>i', raw_len)[0]
        return f.read(n).decode('utf-8', errors='replace') if n > 0 else ""

    def _read_arr(f):
        n = struct.unpack('>i', f.read(4))[0]
        return np.frombuffer(f.read(n * 8), dtype='>f8').astype(float).copy()

    with open(path, 'rb') as f:
        version = _read_str(f)
        ax1_label = _read_str(f)
        ax1_unit = _read_str(f)
        ax1 = _read_arr(f)
        ax2_label = _read_str(f)
        ax2_unit = _read_str(f)
        ax2 = _read_arr(f)
        data_label = _read_str(f)

        pos_before = f.tell()
        flag_or_rows = struct.unpack('>i', f.read(4))[0]
        if flag_or_rows in (0, 1):
            n_rows, n_cols = struct.unpack('>ii', f.read(8))
            dtype = '>f4' if flag_or_rows == 1 else '>f8'
            itemsize = 4 if flag_or_rows == 1 else 8
        else:
            f.seek(pos_before)
            n_rows, n_cols = struct.unpack('>ii', f.read(8))
            dtype = '>f8'
            itemsize = 8

        raw_data = np.frombuffer(f.read(n_rows * n_cols * itemsize), dtype=dtype)
        data = np.nan_to_num(raw_data.reshape((n_rows, n_cols)).astype(float).copy())
        meta_text = _read_str(f).replace('\r', '\n').strip()

    if 'time' in ax1_label.lower() and 'time' not in ax2_label.lower():
        WL, TD = ax2, ax1
        wl_unit, time_unit = ax2_unit, ax1_unit
        if data.shape == (len(TD), len(WL)):
            data = data.T.copy()
    else:
        WL, TD = ax1, ax2
        wl_unit, time_unit = ax1_unit, ax2_unit
        if data.shape == (len(TD), len(WL)) and len(WL) != len(TD):
            data = data.T.copy()

    unit_map_wl = {'nm': 'nm', 'ev': 'eV', 'cm-1': 'cm⁻¹', 'cm^-1': 'cm⁻¹', 'cm⁻¹': 'cm⁻¹'}
    unit_map_t = {'fs': 'fs', 'ps': 'ps', 'ns': 'ns', 'us': 'µs', 'µs': 'µs', 's': 's'}
    meta = {
        'version': version,
        'wl_unit': unit_map_wl.get(wl_unit.strip().lower(), 'nm'),
        'time_unit': unit_map_t.get(time_unit.strip().lower(), 'ps'),
        'data_label': data_label,
        'comments': meta_text,
    }
    return data, WL, TD, meta


def _read_csv_headless(path):
    """Reads a standard 2D matrix CSV/TXT/DAT file without importing PyQt5."""
    df = pd.read_csv(path, header=None, sep=None, engine='python')
    df = df.apply(pd.to_numeric, errors='coerce')
    # Drop completely empty rows/cols (keep top-left corner cell flexibility)
    raw = df.values.astype(float)
    td = raw[0, 1:]
    wl = raw[1:, 0]
    mat = raw[1:, 1:]
    valid_wl = np.isfinite(wl)
    valid_td = np.isfinite(td)
    wl = wl[valid_wl]
    td = td[valid_td]
    mat = np.nan_to_num(mat[np.ix_(valid_wl, valid_td)], nan=0.0)
    return mat, wl, td


def _time_factor_to_ps(unit):
    return {
        "fs": 1e-3,
        "ps": 1.0,
        "ns": 1e3,
        "µs": 1e6,
        "us": 1e6,
        "s": 1e12,
    }.get(unit, 1.0)


def _normalize_model_name(model):
    m = str(model).strip().lower()
    if m in ("parallel", "das", "decay"):
        return "Parallel"
    if m in ("sequential", "sas", "cascade"):
        return "Sequential"
    if m in ("stretched", "kww", "stretched exponential"):
        return "Stretched Exponential"
    if m in ("oscillation", "damped oscillation", "osc"):
        return "Damped Oscillation"
    if m in ("custom", "ode", "custom gui model"):
        return "Custom GUI Model"
    raise ValueError(
        f"Unknown model '{model}'. Choose from: 'parallel'/'das', 'sequential'/'sas', "
        "'stretched'/'kww', 'oscillation', or pass `ode=...`."
    )


def _normalize_artifact_mode(artifact):
    if artifact is None or artifact is False or str(artifact).lower() in ("none", "false", "no", ""):
        return False, "both"
    if artifact is True or str(artifact).lower() in ("both", "raman+xpm", "all"):
        return True, "both"
    a = str(artifact).lower()
    if "raman" in a and "xpm" not in a:
        return True, "raman"
    if "xpm" in a and "raman" not in a:
        return True, "xpm"
    return True, "both"


# ==============================================================================
# RESULT OBJECT: FitAnalysis
# ==============================================================================

class FitAnalysis:
    """
    Rich analysis result returned by :meth:`TA.fit`.

    Provides direct access to fitted lifetimes, spectra, covariance diagnostics,
    information criteria (``chi2_red``, ``aic``, ``bic``, ``r_squared``),
    formatted summaries, pandas DataFrames, publication plots, and disk export.
    """

    def __init__(self, ta, fitter, scipy_res, full_x, free_indices, model_type,
                 wl_unit="nm", time_unit="ps", noise_sigma=None, loss="soft_l1"):
        self.ta = ta
        self.dataset = fitter.dataset
        self.fitter = fitter
        self.scipy_res = scipy_res
        self.model_type = model_type
        self.wl_unit = wl_unit
        self.time_unit = time_unit
        self.loss = loss
        self.noise_sigma = noise_sigma

        # Delegate covariance, amplitudes, errors, and identifiability to GlobalFitter
        fitter.process_fit_results(scipy_res, full_x, free_indices)

        self.x = np.asarray(full_x, dtype=float)
        self.w = float(self.x[0])
        self.t0 = float(self.x[1])
        self.w_error = float(fitter.ci[0]) if (fitter.ci is not None and len(fitter.ci) > 0) else np.nan
        self.t0_error = float(fitter.ci[1]) if (fitter.ci is not None and len(fitter.ci) > 1) else np.nan

        self.fitted_data = fitter.fitres
        self.residuals = fitter.resid
        self.spectra = fitter.As
        self.spectra_errors = fitter.errAs
        self.artifact_spectra = getattr(fitter, 'Artifact_Spectra', None)

        self.taus = np.asarray(fitter.extracted_taus, dtype=float) if fitter.extracted_taus is not None else np.array([])
        self.tau_errors = np.asarray(fitter.extracted_errtaus, dtype=float) if fitter.extracted_errtaus is not None else np.full_like(self.taus, np.nan)
        self.betas = getattr(fitter, 'extracted_betas', None)
        self.beta_errors = getattr(fitter, 'extracted_errbetas', None)

        self.condition_number = float(fitter.condition_number) if fitter.condition_number is not None else np.inf
        self.sloppiest_direction = fitter.sloppiest_direction
        self.correlation = fitter.param_correlation
        self.correlation_indices = fitter.param_correlation_indices

        # Build human-readable parameter dictionary
        n_kin = fitter.get_num_kinetic_params()
        self.param_labels = [fitter.get_kinetic_param_label(i) for i in range(n_kin)]
        self.params = {lbl: float(self.x[i]) for i, lbl in enumerate(self.param_labels)}
        self.param_errors = {
            lbl: (float(fitter.ci[i]) if (fitter.ci is not None and i < len(fitter.ci)) else np.nan)
            for i, lbl in enumerate(self.param_labels)
        }

        # Goodness-of-fit & model selection metrics (RMSD, R², chi², chi²_red, AIC, BIC)
        res_mat = np.asarray(self.residuals, dtype=float)
        data_mat = np.asarray(self.dataset.data, dtype=float)
        n_obs = int(res_mat.size)
        n_nl_free = int(len(free_indices))
        n_lin_params = int(fitter.S_T_full.size) if getattr(fitter, 'S_T_full', None) is not None else 0
        self.n_obs = n_obs
        self.n_params = n_nl_free + n_lin_params
        self.dof = max(1, n_obs - self.n_params)

        rss = float(np.sum(res_mat ** 2))
        tss = float(np.sum((data_mat - np.mean(data_mat)) ** 2))
        self.rmsd = float(np.sqrt(rss / max(1, n_obs)))
        self.r_squared = float(1.0 - rss / tss) if tss > 0 else np.nan

        if noise_sigma is not None:
            sig = np.asarray(noise_sigma, dtype=float)
            if sig.ndim == 1:
                sig = sig[:, np.newaxis]
            sig_safe = np.where(sig > 0, sig, np.median(sig[sig > 0]) if np.any(sig > 0) else 1.0)
            chi2_val = float(np.sum((res_mat / sig_safe) ** 2))
            self.chi2 = chi2_val
            self.chi2_red = chi2_val / self.dof
            self.aic = chi2_val + 2.0 * self.n_params
            self.bic = chi2_val + self.n_params * float(np.log(max(n_obs, 1)))
        else:
            self.chi2 = rss
            self.chi2_red = rss / self.dof
            # Gaussian log-likelihood AIC/BIC from residual variance
            mse = max(rss / max(n_obs, 1), 1e-300)
            self.aic = float(n_obs * np.log(mse) + 2.0 * self.n_params)
            self.bic = float(n_obs * np.log(mse) + self.n_params * np.log(max(n_obs, 1)))

        self._ini_used = np.asarray(self.x, dtype=float)
        self._limi_used = None
        self._lims_used = None
        self._is_fixed_used = None

    def summary(self):
        """Returns a formatted publication-style fit report string."""
        if np.isfinite(self.condition_number):
            if self.condition_number < 1e2:
                cond_verdict = "Well-conditioned"
            elif self.condition_number < 1e4:
                cond_verdict = "Moderate correlation"
            else:
                cond_verdict = "Poorly identifiable"
            cond_str = f"{self.condition_number:.2e} ({cond_verdict})"
        else:
            cond_str = "N/A"

        lines = [
            "=" * 64,
            f"SPARK FitAnalysis Summary  —  Model: {self.model_type}",
            "=" * 64,
            f"  Data shape       : {self.dataset.data.shape[0]} WL × {self.dataset.data.shape[1]} TD",
            f"  Units            : {self.wl_unit}, {self.time_unit}",
            f"  Converged        : {bool(getattr(self.scipy_res, 'success', False))} ({getattr(self.scipy_res, 'message', '')})",
            f"  RMSD             : {self.rmsd:.4e}",
            f"  R²               : {self.r_squared:.6f}",
            f"  χ²_red           : {self.chi2_red:.4f}  ({'weighted' if self.noise_sigma is not None else 'unweighted'})",
            f"  AIC / BIC        : {self.aic:.2f} / {self.bic:.2f}",
            f"  Condition number : {cond_str}",
            "-" * 64,
            f"  {'Parameter':<28} {'Value':>14} {'± Std. Err.':>14}",
            "-" * 64,
        ]
        for lbl in self.param_labels:
            val = self.params[lbl]
            err = self.param_errors[lbl]
            err_str = f"{err:.4g}" if np.isfinite(err) else "fixed/N/A"
            lines.append(f"  {lbl:<28} {val:>14.5g} {err_str:>14}")
        lines.append("=" * 64)
        return "\n".join(lines)

    def to_dataframe(self, kind="params"):
        """
        Exports fit results as a ``pandas.DataFrame``.

        Parameters
        ----------
        kind : str, optional
            ``'params'`` (default) for kinetic parameters, or ``'spectra'`` for DAS/SAS.
        """
        if kind == "spectra":
            df = pd.DataFrame({f"wl_{self.wl_unit}": self.dataset.wl})
            for k in range(self.spectra.shape[0]):
                col = f"S{k + 1}"
                df[col] = self.spectra[k]
                if self.spectra_errors is not None and k < self.spectra_errors.shape[0]:
                    df[f"{col}_err"] = self.spectra_errors[k]
            return df

        rows = [
            {"parameter": lbl, "value": self.params[lbl], "error": self.param_errors[lbl]}
            for lbl in self.param_labels
        ]
        return pd.DataFrame(rows)

    def profile_likelihood(self, param, n_steps=15, confidence=0.95, span_sigma=6):
        """
        Computes the non-linear χ² profile likelihood confidence interval for a parameter.

        Parameters
        ----------
        param : int or str
            Parameter index or label (e.g., ``2`` or ``"tau_1"``).
        """
        if isinstance(param, str):
            if param not in self.param_labels:
                raise ValueError(f"Unknown parameter '{param}'. Available: {self.param_labels}")
            param_idx = self.param_labels.index(param)
        else:
            param_idx = int(param)

        return self.fitter.run_profile_likelihood(
            param_idx=param_idx,
            ini=self._ini_used,
            limi=self._limi_used,
            lims=self._lims_used,
            is_fixed=self._is_fixed_used,
            n_steps=n_steps,
            confidence=confidence,
            span_sigma=span_sigma,
        )

    def plot_maps(self, symlog=True, cmap="RdBu_r"):
        """Plots side-by-side Data, Global Fit, and Residuals 2D maps."""
        import matplotlib.pyplot as plt

        wl, td = self.dataset.wl, self.dataset.td
        vmax = float(np.nanpercentile(np.abs(self.dataset.data), 99)) or 1.0
        rmax = float(np.nanpercentile(np.abs(self.residuals), 99)) or 1e-12
        linthresh = max(1e-12, 2.0 / _time_factor_to_ps(self.time_unit))

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
        m0 = axes[0].pcolormesh(wl, td, self.dataset.data.T, cmap=cmap, vmin=-vmax, vmax=vmax, shading="auto")
        m1 = axes[1].pcolormesh(wl, td, self.fitted_data.T, cmap=cmap, vmin=-vmax, vmax=vmax, shading="auto")
        m2 = axes[2].pcolormesh(wl, td, self.residuals.T, cmap="coolwarm", vmin=-rmax, vmax=rmax, shading="auto")

        for ax, title, mesh in zip(axes, ["Data", "Global Fit", "Residuals"], [m0, m1, m2]):
            ax.set_title(title, fontweight="bold")
            ax.set_xlabel(f"Spectral ({self.wl_unit})")
            if symlog:
                ax.set_yscale("symlog", linthresh=linthresh)
            fig.colorbar(mesh, ax=ax)
        axes[0].set_ylabel(f"Delay ({self.time_unit})")
        fig.tight_layout()
        return fig

    def plot_spectra(self):
        """Plots fitted DAS / SAS spectra with error bars."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        wl = self.dataset.wl
        for k in range(self.spectra.shape[0]):
            if self.model_type == "Custom GUI Model" and getattr(self.fitter, "custom_model", None) is not None:
                lbl = f"Species: {self.fitter.custom_model.states[k]}"
            elif k < len(self.taus):
                err = self.tau_errors[k] if k < len(self.tau_errors) and np.isfinite(self.tau_errors[k]) else 0.0
                lbl = rf"$\tau_{{{k + 1}}}$ = {self.taus[k]:.3g} $\pm$ {err:.2g} {self.time_unit}"
            else:
                lbl = f"Component {k + 1}"

            if self.spectra_errors is not None and k < self.spectra_errors.shape[0]:
                ax.errorbar(wl, self.spectra[k], yerr=np.nan_to_num(self.spectra_errors[k]),
                            fmt="-o", markersize=3.5, capsize=2.5, label=lbl)
            else:
                ax.plot(wl, self.spectra[k], "-o", markersize=3.5, label=lbl)

        ax.axhline(0, color="k", ls="--", lw=0.9, alpha=0.5)
        ax.set_xlabel(f"Spectral ({self.wl_unit})")
        ax.set_ylabel(r"Amplitude ($\Delta A$)")
        ax.set_title(f"{self.model_type} — Associated Spectra", fontweight="bold")
        ax.legend(frameon=True)
        ax.grid(True, ls=":", alpha=0.35)
        fig.tight_layout()
        return fig

    def plot_kinetics(self, wavelengths=None, symlog=True):
        """Plots data vs. global fit kinetic traces at selected wavelengths."""
        import matplotlib.pyplot as plt

        wl, td = self.dataset.wl, self.dataset.td
        if wavelengths is None:
            idxs = [int(len(wl) * frac) for frac in (0.2, 0.4, 0.6, 0.8)]
        else:
            idxs = [int(np.argmin(np.abs(wl - float(w)))) for w in wavelengths]

        linthresh = max(1e-12, 2.0 / _time_factor_to_ps(self.time_unit))
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for i in idxs:
            line, = ax.plot(td, self.dataset.data[i, :], "o", markersize=3.5, alpha=0.6,
                            label=f"{wl[i]:.3g} {self.wl_unit} (data)")
            ax.plot(td, self.fitted_data[i, :], "-", color=line.get_color(), lw=1.8,
                    label=f"{wl[i]:.3g} {self.wl_unit} (fit)")
        if symlog:
            ax.set_xscale("symlog", linthresh=linthresh)
        ax.set_xlabel(f"Delay ({self.time_unit})")
        ax.set_ylabel(r"$\Delta A$")
        ax.set_title("Global Fit Kinetic Traces", fontweight="bold")
        ax.legend(ncol=2, fontsize=8.5, frameon=True)
        ax.grid(True, which="both", ls=":", alpha=0.35)
        fig.tight_layout()
        return fig

    def plot_overview(self, symlog=True):
        """Generates a 2x2 publication summary figure (maps + spectra + traces)."""
        import matplotlib.pyplot as plt

        wl, td = self.dataset.wl, self.dataset.td
        vmax = float(np.nanpercentile(np.abs(self.dataset.data), 99)) or 1.0
        rmax = float(np.nanpercentile(np.abs(self.residuals), 99)) or 1e-12
        linthresh = max(1e-12, 2.0 / _time_factor_to_ps(self.time_unit))

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        m0 = axes[0, 0].pcolormesh(wl, td, self.dataset.data.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
        axes[0, 0].set_title("Experimental Data", fontweight="bold")
        fig.colorbar(m0, ax=axes[0, 0])

        m1 = axes[0, 1].pcolormesh(wl, td, self.residuals.T, cmap="coolwarm", vmin=-rmax, vmax=rmax, shading="auto")
        axes[0, 1].set_title(f"Residuals (RMSD={self.rmsd:.2e}, R²={self.r_squared:.4f})", fontweight="bold")
        fig.colorbar(m1, ax=axes[0, 1])

        for ax in (axes[0, 0], axes[0, 1]):
            ax.set_xlabel(f"Spectral ({self.wl_unit})")
            ax.set_ylabel(f"Delay ({self.time_unit})")
            if symlog:
                ax.set_yscale("symlog", linthresh=linthresh)

        for k in range(self.spectra.shape[0]):
            lbl = (
                rf"$\tau_{{{k + 1}}}$ = {self.taus[k]:.3g} {self.time_unit}"
                if k < len(self.taus) else f"Comp {k + 1}"
            )
            axes[1, 0].plot(wl, self.spectra[k], "-o", markersize=3, label=lbl)
        axes[1, 0].axhline(0, color="k", ls="--", lw=0.8, alpha=0.5)
        axes[1, 0].set_title("Associated Spectra (DAS / SAS)", fontweight="bold")
        axes[1, 0].set_xlabel(f"Spectral ({self.wl_unit})")
        axes[1, 0].set_ylabel(r"Amplitude ($\Delta A$)")
        axes[1, 0].legend(fontsize=8.5)
        axes[1, 0].grid(True, ls=":", alpha=0.35)

        for frac in (0.25, 0.5, 0.75):
            i = int(len(wl) * frac)
            ln, = axes[1, 1].plot(td, self.dataset.data[i, :], "o", ms=3, alpha=0.55, label=f"{wl[i]:.3g} {self.wl_unit}")
            axes[1, 1].plot(td, self.fitted_data[i, :], "-", color=ln.get_color(), lw=1.6)
        if symlog:
            axes[1, 1].set_xscale("symlog", linthresh=linthresh)
        axes[1, 1].set_title("Representative Kinetics", fontweight="bold")
        axes[1, 1].set_xlabel(f"Delay ({self.time_unit})")
        axes[1, 1].set_ylabel(r"$\Delta A$")
        axes[1, 1].legend(fontsize=8.5)
        axes[1, 1].grid(True, which="both", ls=":", alpha=0.35)

        fig.tight_layout()
        return fig

    def save(self, outdir):
        """Saves ASCII data tables, spectra, and ``GFitResults.npy`` to ``outdir``."""
        os.makedirs(outdir, exist_ok=True)
        self.fitter.save_results(outdir, self._ini_used)
        return outdir

    def __repr__(self):
        tau_str = ", ".join(f"{t:.3g}" for t in self.taus)
        return (
            f"FitAnalysis(model='{self.model_type}', taus=[{tau_str}] {self.time_unit}, "
            f"R2={self.r_squared:.5f}, chi2_red={self.chi2_red:.3f}, RMSD={self.rmsd:.2e})"
        )


# ==============================================================================
# MAIN HIGH-LEVEL CLASS: TA (fluent headless engine)
# ==============================================================================

class TA:
    """
    High-level, headless ultrafast spectroscopy project object.

    Supports method chaining for loading, cleaning, chirp calibration, SVD rank
    estimation, noise-weighted VarPro global fitting, and arbitrary custom ODE models
    — with zero PyQt5 / GUI dependency.
    """

    def __init__(self, source=None, *, data=None, wl=None, td=None,
                 wl_unit="nm", time_unit="ps"):
        self.metadata = {}
        self.chirp_result = None
        self.last_fit = None
        self.wl_unit = wl_unit
        self.time_unit = time_unit
        self.filename = None

        if source is not None:
            self.load(source)
        elif data is not None and wl is not None and td is not None:
            self._raw = SpectroscopyDataset(np.asarray(data, dtype=float), np.asarray(wl, dtype=float), np.asarray(td, dtype=float))
            self._raw.native_wl_unit = wl_unit
            self._raw.native_time_unit = time_unit
            self.dataset = self._raw.copy()
        else:
            raise ValueError("Provide either a file `source` or `(data, wl, td)` arrays.")

    def load(self, path):
        """Loads ``.ufs``, ``.csv``, ``.txt``, ``.dat``, or ``.npy`` data without Qt."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found: {path}")
        self.filename = os.path.basename(path)
        lower = path.lower()

        if lower.endswith(".ufs"):
            mat, wl, td, meta = _read_ufs_headless(path)
            self.metadata = meta
            self.wl_unit = meta.get("wl_unit", "nm")
            self.time_unit = meta.get("time_unit", "ps")
        elif lower.endswith(".npy"):
            loaded = np.load(path, allow_pickle=True)
            if loaded.ndim == 0:
                d = loaded.item()
                mat, wl, td = d["data_c"], d["WL"], d["TD"]
            else:
                raise ValueError(".npy file must be a dict containing 'data_c', 'WL', and 'TD'.")
        else:
            mat, wl, td = _read_csv_headless(path)

        # Deduplicate and sort axes
        wl_u, idx_wl = np.unique(np.asarray(wl, dtype=float), return_index=True)
        td_u, idx_td = np.unique(np.asarray(td, dtype=float), return_index=True)
        mat_u = np.asarray(mat, dtype=float)[idx_wl, :][:, idx_td]

        self._raw = SpectroscopyDataset(mat_u, wl_u, td_u)
        self._raw.native_wl_unit = self.wl_unit
        self._raw.native_time_unit = self.time_unit
        self.dataset = self._raw.copy()
        return self

    @property
    def data(self):
        return self.dataset.data

    @property
    def wl(self):
        return self.dataset.wl

    @property
    def td(self):
        return self.dataset.td

    def copy(self):
        """Returns a deep copy of this :class:`TA` object."""
        cloned = TA(data=self.data.copy(), wl=self.wl.copy(), td=self.td.copy(),
                    wl_unit=self.wl_unit, time_unit=self.time_unit)
        cloned._raw = self._raw.copy()
        cloned.metadata = dict(self.metadata)
        cloned.filename = self.filename
        cloned.chirp_result = self.chirp_result
        return cloned

    def reset(self):
        """Restores the working dataset back to the unmodified raw data."""
        self.dataset = self._raw.copy()
        self.wl_unit = getattr(self._raw, "native_wl_unit", "nm")
        self.time_unit = getattr(self._raw, "native_time_unit", "ps")
        self.chirp_result = None
        return self

    # ------------------------------------------------------------------
    # FLUENT PREPROCESSING METHODS (RETURN self FOR CHAINING)
    # ------------------------------------------------------------------

    def convert_units(self, wl_unit=None, time_unit=None):
        """Converts working spectral (``nm``, ``eV``, ``cm⁻¹``) and/or time (``fs``, ``ps``, ``ns``, ``µs``, ``s``) units."""
        if time_unit is not None and time_unit != self.time_unit:
            scale = _time_factor_to_ps(self.time_unit) / _time_factor_to_ps(time_unit)
            self.dataset.td = self.dataset.td * scale
            self.time_unit = time_unit
            self.dataset.native_time_unit = time_unit

        if wl_unit is not None and wl_unit != self.wl_unit:
            w_safe = np.where(self.dataset.wl == 0, 1e-10, self.dataset.wl)
            if self.wl_unit == "eV":
                wl_nm = 1239.84193 / w_safe
            elif self.wl_unit in ("cm⁻¹", "cm-1"):
                wl_nm = 1e7 / w_safe
            else:
                wl_nm = w_safe

            if wl_unit == "eV":
                new_wl = 1239.84193 / wl_nm
            elif wl_unit in ("cm⁻¹", "cm-1"):
                new_wl = 1e7 / wl_nm
            else:
                new_wl = wl_nm

            if len(new_wl) > 1 and new_wl[0] > new_wl[-1]:
                new_wl = new_wl[::-1]
                self.dataset.data = self.dataset.data[::-1, :]
            self.dataset.wl = new_wl
            self.wl_unit = wl_unit
            self.dataset.native_wl_unit = wl_unit
        return self

    def subtract_background(self, n_pts=5, t_min=None, t_max=None):
        """Subtracts average pre-$t_0$ background spectrum."""
        mode = "range" if (t_min is not None and t_max is not None) else "n_pts"
        corr, _, _ = subtract_background_from_matrix(
            self.dataset.data, self.dataset.td, mode=mode, n_pts=n_pts, t_min=t_min, t_max=t_max
        )
        self.dataset.data = corr
        return self

    def subtract_solvent(self, solvent, amplitude=1.0, shift=0.0):
        """Subtracts an interpolated solvent :class:`TA` object or file path."""
        sol_ta = solvent if isinstance(solvent, TA) else TA(solvent)
        self.dataset.data = subtract_solvent_from_matrix(
            self.dataset.data, self.dataset.wl, self.dataset.td,
            sol_ta.data, sol_ta.wl, sol_ta.td,
            amplitude=amplitude, shift=shift,
        )
        return self

    def despike(self, sigma=5.0, kernel=3, fill_method="interpolate"):
        """Removes isolated noisy spikes / cosmic rays using 2D median + MAD."""
        cleaned, _ = erase_noisy_peaks_in_matrix(
            self.dataset.data, self.dataset.wl, self.dataset.td,
            mode="auto_spikes", sigma=sigma, kernel=kernel, fill_method=fill_method,
        )
        self.dataset.data = cleaned
        return self

    def erase_band(self, wl_min, wl_max, t_min=None, t_max=None, fill_method="interpolate", kernel=3):
        """Erases a noisy spectral peak/band (optionally within a delay window)."""
        cleaned, _ = erase_noisy_peaks_in_matrix(
            self.dataset.data, self.dataset.wl, self.dataset.td,
            mode="band", wl_min=wl_min, wl_max=wl_max,
            t_min=t_min, t_max=t_max, fill_method=fill_method, kernel=kernel,
        )
        self.dataset.data = cleaned
        return self

    def crop_wavelength(self, wl_min, wl_max):
        """Crops the spectral axis to ``[wl_min, wl_max]``."""
        self.dataset.crop_wavelength(wl_min, wl_max)
        return self

    def crop_time(self, t_min, t_max):
        """Crops the delay time axis to ``[t_min, t_max]``."""
        self.dataset.crop_time(t_min, t_max)
        return self

    def exclude(self, ranges_str):
        """Excludes wavelength bands specified as e.g. ``'490-530, 600-615'``."""
        self.dataset.exclude_wavelength_ranges(ranges_str)
        return self

    def bin_wavelength(self, bin_size):
        """Averages ``bin_size`` adjacent wavelength channels."""
        self.dataset.apply_binning(int(bin_size))
        return self

    def bin_time(self, bin_size):
        """Averages ``bin_size`` adjacent delay time points."""
        self.dataset.apply_time_binning(int(bin_size))
        return self

    def zero_negative_times(self):
        """Sets all data values at ``t < 0`` to ``0.0``."""
        self.dataset.zero_negative_times()
        return self

    def normalize(self):
        """Normalizes the matrix so ``max(|data|) = 1.0``."""
        self.dataset.normalize()
        return self

    # ------------------------------------------------------------------
    # CHIRP CALIBRATION & SVD RANK ESTIMATION
    # ------------------------------------------------------------------

    def auto_chirp(self, model="cauchy", method="derivative", t_min=None, t_max=None,
                   threshold_pct=15.0, smooth_wl=1.5, outlier_sigma=2.5, max_points=35):
        r"""Automatically detects $t_0(\lambda)$, rejects outliers, fits dispersion, and corrects the matrix."""
        det = detect_chirp_points(
            self.dataset.wl, self.dataset.td, self.dataset.data,
            method=method, t_min=t_min, t_max=t_max,
            threshold_pct=threshold_pct, smooth_wl=smooth_wl,
            outlier_sigma=outlier_sigma, max_points=max_points,
        )
        if len(det["w_points"]) < 3:
            raise RuntimeError("Auto-chirp detected fewer than 3 clean t0 points.")
        res = fit_t0(
            det["w_points"], det["t0_points"],
            self.dataset.wl, self.dataset.td, self.dataset.data,
            mode=model, weights=det["weights"],
        )
        res["detection"] = det
        self.dataset.data = res["corrected"]
        self.chirp_result = res
        return self

    def correct_chirp(self, params, model="cauchy"):
        """Applies known chirp dispersion parameters (``cauchy``, ``poly``, or ``nonlinear``)."""
        m = str(model).lower()
        if m in ("cauchy", "sellmeier"):
            corr, t0_lam = apply_t0_correction_cauchy(params, self.dataset.wl, self.dataset.td, self.dataset.data)
            fit_y = cauchy_t0_model(self.dataset.wl, *(list(params) + [0.0] if len(params) == 3 else params))
        elif m == "poly":
            corr, t0_lam = apply_t0_correction_poly(params, self.dataset.wl, self.dataset.td, self.dataset.data)
            fit_y = np.polyval(params, self.dataset.wl)
        else:
            corr, t0_lam = apply_t0_correction_nonlinear(params, self.dataset.wl, self.dataset.td, self.dataset.data)
            fit_y = t0_lam
        self.dataset.data = corr
        self.chirp_result = {"method": m, "popt": np.asarray(params), "t0_lambda": t0_lam, "fit_y": fit_y}
        return self

    def svd(self, n_components=6):
        """Computes economy SVD and returns singular values, explained variance %, U, and V."""
        U, s, Vh = np.linalg.svd(self.dataset.data, full_matrices=False)
        var_pct = (s ** 2) / max(float(np.sum(s ** 2)), 1e-300) * 100.0
        k = min(int(n_components), len(s))
        return {
            "singular_values": s[:k],
            "variance_pct": var_pct[:k],
            "cumulative_pct": np.cumsum(var_pct)[:k],
            "U": U[:, :k],
            "V": Vh.T[:, :k],
        }

    # ------------------------------------------------------------------
    # NOISE ESTIMATION & GLOBAL VARPRO FITTING
    # ------------------------------------------------------------------

    def estimate_noise(self, t_max=None):
        """Estimates per-wavelength noise std σ(λ) from the pre-t0 region."""
        td = self.dataset.td
        if t_max is None:
            pre_mask = td < 0.0
            if np.sum(pre_mask) < 3:
                pre_mask = np.zeros(len(td), dtype=bool)
                pre_mask[:min(5, len(td))] = True
        else:
            pre_mask = td <= float(t_max)
            if np.sum(pre_mask) < 2:
                raise ValueError(f"Fewer than 2 delay points found for t <= {t_max}.")
        sigma_wl = np.std(self.dataset.data[:, pre_mask], axis=1)
        pos = sigma_wl[sigma_wl > 0]
        floor = float(np.median(pos) * 0.1) if len(pos) > 0 else 1e-12
        return np.maximum(sigma_wl, floor)

    def fit(self, model="parallel", n=2, *, ode=None, initial_states=None, dark_states=None,
            artifact=False, nnls=False, independent_t0=False, weights=None,
            ini=None, lower=None, upper=None, fixed=None,
            enforce_tau_order=True, loss="soft_l1", max_nfev=None):
        """
        Runs a scale-invariant Global Variable Projection (VarPro) fit.

        Parameters
        ----------
        model : str, optional
            ``'parallel'``/``'das'``, ``'sequential'``/``'sas'``, ``'stretched'``/``'kww'``,
            or ``'oscillation'``. Ignored if ``ode`` is supplied.
        n : int, optional
            Number of exponential components (default ``2``).
        ode : str or dict, optional
            Custom ODE script or dict (e.g. ``"dN/dt = -k1*N - gamma*N^2"``).
            Compiled headlessly via :func:`spark.core.ode_compiler.compile_ode_model`.
        artifact : bool or str, optional
            ``False``, ``True``/``'both'``, ``'raman'``, or ``'xpm'``.
        nnls : bool, optional
            Enforce non-negative spectra ``S(λ) >= 0``.
        independent_t0 : bool, optional
            Fit an independent ``t0`` per wavelength channel.
        weights : None, 'auto', or array_like, optional
            ``'auto'`` weights residuals by ``1 / σ(λ)`` estimated from pre-$t_0$ data,
            yielding a statistically optimal fit and true reduced χ².
        ini, lower, upper, fixed : array_like, optional
            Optional initial guesses, lower/upper bounds, and boolean lock mask
            for the non-linear kinetic parameters ``[w, t0, ...]``.
        loss : str, optional
            SciPy robust loss (default ``'soft_l1'``).
        """
        custom_model = None
        if ode is not None:
            custom_model = compile_ode_model(ode, initial_states=initial_states, dark_states=dark_states)
            model_type = "Custom GUI Model"
            num_exp = len(custom_model.states)
            enforce_tau_order = False
        else:
            model_type = _normalize_model_name(model)
            num_exp = int(n)
            if model_type == "Damped Oscillation":
                enforce_tau_order = False

        use_art, art_mode = _normalize_artifact_mode(artifact)

        fitter = GlobalFitter(
            dataset=self.dataset,
            model_type=model_type,
            num_exp=num_exp,
            use_artifact=use_art,
            artifact_mode=art_mode,
            use_nnls=bool(nnls),
            is_indep_t0=bool(independent_t0),
            custom_model=custom_model,
        )
        n_kin = fitter.get_num_kinetic_params()

        # Scale-aware defaults directly from the dataset's actual delay range
        t_arr = self.dataset.td
        t_min_val, t_max_val = float(np.min(t_arr)), float(np.max(t_arr))
        t_span = max(t_max_val - t_min_val, 1e-15)
        diffs = np.diff(np.sort(np.unique(t_arr)))
        pos_diffs = diffs[diffs > 0]
        dt_min = float(np.min(pos_diffs)) if len(pos_diffs) > 0 else t_span * 1e-3

        t_scale = 1.0 / _time_factor_to_ps(self.time_unit)
        w_guess = float(np.clip(0.15 * t_scale, max(dt_min * 0.2, 1e-15), t_span * 0.15))
        w_low = max(1e-15, min(w_guess * 0.01, dt_min * 0.01))
        w_upp = max(w_guess * 25.0, t_span * 0.5)
        t0_guess = 0.0 if (t_min_val <= 0.0 <= t_max_val) else (t_min_val + 0.05 * t_span)
        t0_margin = max(w_guess * 20.0, t_span * 0.15)
        t0_low, t0_upp = t0_guess - t0_margin, t0_guess + t0_margin

        tau_lo_g = max(w_guess * 2.0, t_span * 2e-3)
        tau_hi_g = max(t_span * 1.5, tau_lo_g * 10.0)
        taus_g = np.geomspace(tau_lo_g, tau_hi_g, max(num_exp, 1))
        tau_low = max(1e-15, min(w_guess * 1e-2, t_span * 1e-6))
        tau_upp = max(1e8 * t_scale, t_span * 1e6)

        ini_arr = np.zeros(n_kin, dtype=float)
        lb_arr = np.zeros(n_kin, dtype=float)
        ub_arr = np.zeros(n_kin, dtype=float)
        ini_arr[0], lb_arr[0], ub_arr[0] = w_guess, w_low, w_upp
        ini_arr[1], lb_arr[1], ub_arr[1] = t0_guess, t0_low, t0_upp

        if custom_model is not None:
            p_ini, p_low, p_upp = custom_model.get_default_guesses_and_bounds()
            c_scale = tau_lo_g / 0.5
            for i, kind in enumerate(getattr(custom_model, "param_kinds", [])):
                if kind == "tau":
                    ini_arr[2 + i] = max(tau_low, p_ini[i] * c_scale)
                    lb_arr[2 + i] = max(tau_low, p_low[i] * c_scale)
                    ub_arr[2 + i] = max(tau_upp, p_upp[i] * c_scale)
                elif kind == "rate":
                    inv_s = 1.0 / max(c_scale, 1e-18)
                    ini_arr[2 + i] = max(1e-15, p_ini[i] * inv_s)
                    lb_arr[2 + i] = max(1e-18, p_low[i] * inv_s)
                    ub_arr[2 + i] = max(1e10, p_upp[i] * inv_s)
                else:
                    ini_arr[2 + i], lb_arr[2 + i], ub_arr[2 + i] = p_ini[i], p_low[i], p_upp[i]
            base_kin = 2 + len(custom_model.param_labels)
        else:
            for k in range(num_exp):
                ini_arr[2 + k], lb_arr[2 + k], ub_arr[2 + k] = taus_g[k], tau_low, tau_upp
            if model_type == "Stretched Exponential":
                for k in range(num_exp):
                    ini_arr[2 + num_exp + k] = 0.80
                    lb_arr[2 + num_exp + k] = 0.10
                    ub_arr[2 + num_exp + k] = 2.00
                base_kin = 2 + 2 * num_exp
            elif model_type == "Damped Oscillation":
                idx_o = 2 + num_exp
                ini_arr[idx_o], lb_arr[idx_o], ub_arr[idx_o] = 1.0 / max(t_span * 0.1, 1e-15), 0.0, 100.0 / max(dt_min, 1e-15)
                ini_arr[idx_o + 1], lb_arr[idx_o + 1], ub_arr[idx_o + 1] = 2.0 * np.pi / max(t_span * 0.05, 1e-15), 1e-3 / max(t_span, 1e-15), np.pi / max(dt_min, 1e-15)
                ini_arr[idx_o + 2], lb_arr[idx_o + 2], ub_arr[idx_o + 2] = 0.0, -np.pi, np.pi
                base_kin = 2 + num_exp + 3
            else:
                base_kin = 2 + num_exp

        if independent_t0:
            for i in range(base_kin, n_kin):
                ini_arr[i], lb_arr[i], ub_arr[i] = t0_guess, t0_low, t0_upp

        # Apply user overrides
        if ini is not None:
            u = np.asarray(ini, dtype=float)
            ini_arr[:min(len(u), n_kin)] = u[:min(len(u), n_kin)]
        if lower is not None:
            u = np.asarray(lower, dtype=float)
            lb_arr[:min(len(u), n_kin)] = u[:min(len(u), n_kin)]
        if upper is not None:
            u = np.asarray(upper, dtype=float)
            ub_arr[:min(len(u), n_kin)] = u[:min(len(u), n_kin)]

        if fixed is None:
            is_fixed = np.zeros(n_kin, dtype=bool)
        else:
            is_fixed = np.asarray(fixed, dtype=bool)
            if len(is_fixed) < n_kin:
                is_fixed = np.pad(is_fixed, (0, n_kin - len(is_fixed)), constant_values=False)

        # Noise weighting setup
        noise_sigma = None
        if weights == "auto":
            noise_sigma = self.estimate_noise()
        elif weights is not None:
            noise_sigma = np.asarray(weights, dtype=float)

        w_flat = None
        if noise_sigma is not None:
            sig_mat = np.broadcast_to(
                noise_sigma[:, np.newaxis] if noise_sigma.ndim == 1 else noise_sigma,
                self.dataset.data.shape,
            )
            sig_safe = np.where(sig_mat > 0, sig_mat, np.median(sig_mat[sig_mat > 0]) if np.any(sig_mat > 0) else 1.0)
            w_flat = (1.0 / sig_safe).T.ravel()

        free_indices = np.where(~is_fixed)[0]
        lb_free = lb_arr[free_indices]
        ub_free = ub_arr[free_indices]
        x0_free = np.clip(ini_arr[free_indices], lb_free, ub_free)
        data_T = self.dataset.data.T
        data_flat = data_T.ravel()

        def residuals(p_free):
            x_full = ini_arr.copy()
            x_full[free_indices] = p_free
            C = fitter.build_C_matrix(x_full, self.dataset.td, self.dataset.wl)
            F, _ = eval_varpro_model(C, data_T, enforce_nonneg=bool(nnls), numExp=num_exp)
            res_vec = F.ravel() - data_flat
            if w_flat is not None:
                res_vec = res_vec * w_flat
            if enforce_tau_order and num_exp > 1:
                taus = x_full[2 : 2 + num_exp]
                pen = np.zeros(num_exp - 1, dtype=float)
                for i in range(num_exp - 1):
                    if taus[i] >= taus[i + 1]:
                        pen[i] = ((taus[i] - taus[i + 1]) / max(abs(taus[i + 1]), 1e-18)) * 1e5
                return np.concatenate([res_vec, pen])
            return res_vec

        opt_kwargs = dict(
            fun=residuals, x0=x0_free, bounds=(lb_free, ub_free),
            method="trf", x_scale="jac", loss=loss, ftol=1e-8, xtol=1e-8, verbose=0,
        )
        if max_nfev is not None:
            opt_kwargs["max_nfev"] = int(max_nfev)
        scipy_res = least_squares(**opt_kwargs)

        full_x = ini_arr.copy()
        full_x[free_indices] = scipy_res.x

        analysis = FitAnalysis(
            ta=self, fitter=fitter, scipy_res=scipy_res, full_x=full_x,
            free_indices=free_indices, model_type=model_type,
            wl_unit=self.wl_unit, time_unit=self.time_unit,
            noise_sigma=noise_sigma, loss=loss,
        )
        analysis._ini_used = ini_arr.copy()
        analysis._limi_used = lb_arr.copy()
        analysis._lims_used = ub_arr.copy()
        analysis._is_fixed_used = is_fixed.copy()
        self.last_fit = analysis
        return analysis

    def __repr__(self):
        name = self.filename or "array"
        return (
            f"TA('{name}', shape={self.dataset.data.shape}, "
            f"wl=[{self.wl.min():.3g}, {self.wl.max():.3g}] {self.wl_unit}, "
            f"td=[{self.td.min():.3g}, {self.td.max():.3g}] {self.time_unit})"
        )
