import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit, least_squares
from scipy.ndimage import gaussian_filter


def eV_a_nm(E_eV):
    """
    Converts energy in electron-volts (eV) to wavelength in nanometers (nm).
    """
    E_eV_safe = np.where(E_eV == 0, 1, E_eV)
    return 1239.841984 / E_eV_safe


def cauchy_t0_model(w, c0, c1, c2, c3=0.0):
    """
    Physical Sellmeier/Cauchy group-velocity dispersion model for t0(lambda):

        t0(w) = c0 + c1 / (w / 500)^2 + c2 / (w / 500)^4 + c3 * (w / 500)^2

    Strictly finite and smooth for all w > 0 (no pole singularities), accurately
    describing optical material GVD (glass, CaF2, sapphire, solvents) across UV-Vis-NIR.
    """
    w = np.asarray(w, dtype=float)
    w_safe = np.where(np.abs(w) < 1e-9, 1e-9, w)
    u = w_safe / 500.0
    return c0 + c1 / (u ** 2) + c2 / (u ** 4) + c3 * (u ** 2)


def t0_model(w, a, b, c, d):
    """
    Legacy non-linear model for time-zero (t0) group-velocity dispersion correction.

    Formula: t0 = a * sqrt((b*w^2 - 1) / (c*w^2 - 1)) + d
    """
    w = np.asarray(w, dtype=float)
    num = b * w**2 - 1.0
    den = c * w**2 - 1.0

    out = np.full_like(w, np.nan, dtype=float)

    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = num / den
        valid = (den != 0) & (ratio >= 0)
        out[valid] = a * np.sqrt(ratio[valid]) + d

    return out


def _shift_matrix_by_t0(WL, TD, data, t0_lambda):
    """Shifts each wavelength trace along TD by -t0_lambda[i] via linear interpolation."""
    corrected = np.zeros_like(data, dtype=float)
    for i, t0_val in enumerate(t0_lambda):
        if np.isfinite(t0_val):
            delay_corr = TD - t0_val
            f = interp1d(delay_corr, data[i, :], kind='linear', bounds_error=False, fill_value=0.0)
            corrected[i, :] = f(TD)
        else:
            corrected[i, :] = data[i, :]
    return corrected


def apply_t0_correction_cauchy(popt, WL, TD, data):
    """Applies Sellmeier/Cauchy dispersion t0 correction to a 2D dataset matrix."""
    popt = np.asarray(popt, dtype=float)
    if popt.size == 3:
        t0_lambda = cauchy_t0_model(WL, popt[0], popt[1], popt[2], 0.0)
    elif popt.size == 4:
        t0_lambda = cauchy_t0_model(WL, popt[0], popt[1], popt[2], popt[3])
    else:
        raise ValueError("Cauchy/Sellmeier parameters must have length 3 or 4.")
    corrected = _shift_matrix_by_t0(WL, TD, data, t0_lambda)
    return corrected, t0_lambda


def apply_t0_correction_poly(popt, WL, TD, data):
    """Applies a polynomial time-zero (t0) dispersion correction to the 2D dataset matrix."""
    coeffs = np.asarray(popt, dtype=float)
    if coeffs.size != 5:
        raise ValueError("Polynomial coefficients must have length exactly 5.")
    t0_lambda = np.polyval(coeffs, WL)
    corrected = _shift_matrix_by_t0(WL, TD, data, t0_lambda)
    return corrected, t0_lambda


def apply_t0_correction_nonlinear(popt, WL, TD, data):
    """Applies the legacy non-linear time-zero (t0) dispersion correction using `t0_model`."""
    t0_lambda = t0_model(WL, *popt)
    corrected = _shift_matrix_by_t0(WL, TD, data, t0_lambda)
    return corrected, t0_lambda


def _fit_cauchy_robust(w, t0, weights=None):
    """
    Fits the Sellmeier/Cauchy dispersion model using robust soft-L1 least squares
    so noisy outlier points do not bias the dispersion curve.
    """
    w = np.asarray(w, dtype=float)
    t0 = np.asarray(t0, dtype=float)
    if weights is None:
        weights = np.ones_like(w)
    else:
        weights = np.asarray(weights, dtype=float)
        weights = np.where(weights > 0, weights, 1.0)
    w_sqrt = np.sqrt(weights)

    n_pts = w.size
    u = np.where(np.abs(w) < 1e-9, 1e-9, w) / 500.0

    # Pure 3-term physical Cauchy dispersion (c0 + c1/u^2 + c2/u^4):
    # smooth and asymptotically flat in the red/NIR without unphysical upward bend.
    if n_pts >= 4:
        A = np.column_stack([np.ones_like(u), 1.0 / (u ** 2), 1.0 / (u ** 4)])
    else:
        A = np.column_stack([np.ones_like(u), 1.0 / (u ** 2)])

    p0, _, _, _ = np.linalg.lstsq(A * w_sqrt[:, None], t0 * w_sqrt, rcond=None)

    # Estimate scale for robust loss
    init_res = t0 - A @ p0
    mad = float(np.median(np.abs(init_res - np.median(init_res))))
    f_scale = max(1.4826 * mad, 0.05 * max(float(np.ptp(t0)), 1e-6), 1e-6)

    def residuals(p):
        return (A @ p - t0) * w_sqrt

    res = least_squares(residuals, p0, loss='soft_l1', f_scale=f_scale, x_scale='jac', max_nfev=5000)
    p_opt = res.x
    # Pad to 4 params [c0, c1, c2, c3] for uniform interface
    popt = np.zeros(4, dtype=float)
    popt[:len(p_opt)] = p_opt
    return popt


def _fit_poly_robust(w, t0, weights=None, max_deg=3):
    """
    Fits a polynomial dispersion curve in centered/normalized wavelength coordinates
    using robust soft-L1 least squares, then converts back to standard 5-coeff np.polyval form.
    """
    w = np.asarray(w, dtype=float)
    t0 = np.asarray(t0, dtype=float)
    if weights is None:
        weights = np.ones_like(w)
    else:
        weights = np.asarray(weights, dtype=float)
        weights = np.where(weights > 0, weights, 1.0)
    w_sqrt = np.sqrt(weights)

    deg = min(max_deg, max(1, w.size - 1))
    w_mean = float(np.mean(w))
    w_std = float(np.std(w))
    if w_std < 1e-12:
        w_std = 1.0
    wn = (w - w_mean) / w_std

    # Vandermonde matrix in normalized coordinates
    V = np.vander(wn, N=deg + 1)
    p0, _, _, _ = np.linalg.lstsq(V * w_sqrt[:, None], t0 * w_sqrt, rcond=None)

    init_res = t0 - V @ p0
    mad = float(np.median(np.abs(init_res - np.median(init_res))))
    f_scale = max(1.4826 * mad, 0.05 * max(float(np.ptp(t0)), 1e-6), 1e-6)

    res = least_squares(lambda p: (V @ p - t0) * w_sqrt, p0, loss='soft_l1', f_scale=f_scale, max_nfev=5000)

    # Convert polynomial from wn = (w - w_mean) / w_std back to w
    y_fit = np.polyval(res.x, wn)
    coeffs = np.polyfit(w, y_fit, deg)
    if coeffs.size < 5:
        coeffs = np.concatenate([np.zeros(5 - coeffs.size), coeffs])
    return coeffs, deg


def detect_chirp_points(WL, TD, data, method='derivative', t_min=None, t_max=None,
                        threshold_pct=15.0, smooth_wl=1.5, smooth_t=1.0,
                        outlier_sigma=2.5, max_points=45):
    """
    Robustly detects time-zero (t0) chirp points across wavelength channels.

    Parameters
    ----------
    WL : numpy.ndarray
        Wavelength axis (N_wl,).
    TD : numpy.ndarray
        Delay time axis (N_td,).
    data : numpy.ndarray
        2D signal matrix (N_wl, N_td).
    method : str
        Detection criterion:
        - 'derivative': Maximum of |d(signal)/dt| on the rising edge (exact Gaussian IRF center;
          works for positive FLUPS/ESA and negative TAS bleach, immune to slow solvation grow-in).
        - 'half_max': 50% rising-edge crossing of |signal| within the search window.
        - 'peak': Delay of maximum |signal| within the search window (ideal for coherent artifact / Raman).
    t_min, t_max : float, optional
        Delay window to search for t0. If omitted, automatically focused around the global rising edge.
    threshold_pct : float
        Minimum channel peak amplitude as a percentage of the global max |signal| inside the window.
    smooth_wl : float
        Gaussian smoothing sigma along wavelength index (boosts SNR in noisy regions).
    smooth_t : float
        Gaussian smoothing sigma along delay index.
    outlier_sigma : float
        MAD outlier rejection threshold against a preliminary robust Cauchy fit (0 disables rejection).
    max_points : int
        Target maximum number of cleanly spaced points to return (avoids cluttering the plot).

    Returns
    -------
    dict
        Keys: 'w_points', 't0_points', 'weights', 'w_rejected', 't0_rejected', 't_window'
    """
    wl_arr = np.asarray(WL, dtype=float)
    td_arr = np.asarray(TD, dtype=float)
    mat = np.asarray(data, dtype=float)
    mat_clean = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    # Slight 2D smoothing to suppress pixel noise before derivative/edge detection
    if smooth_wl > 0 or smooth_t > 0:
        mat_smooth = gaussian_filter(mat_clean, sigma=(max(0.0, smooth_wl), max(0.0, smooth_t)), mode='nearest')
    else:
        mat_smooth = mat_clean

    # Determine delay search window automatically if not provided
    if t_min is None or t_max is None:
        # Estimate t0 region from maximum rate-of-change of total spectral energy
        energy_t = np.sqrt(np.mean(mat_smooth ** 2, axis=0))
        dt = np.gradient(td_arr)
        dt_safe = np.where(np.abs(dt) < 1e-15, 1e-15, dt)
        d_energy = np.abs(np.gradient(energy_t) / dt_safe)
        idx_rise = int(np.argmax(d_energy))
        t_center = float(td_arr[idx_rise])
        t_span = float(np.max(td_arr) - np.min(td_arr))
        # Focus narrowly around t0 (so late-time peaks at 50-1000 ps don't fool detector)
        half_win = min(max(3.0, t_span * 0.02), max(abs(t_center) * 2.0 + 3.0, 5.0))
        if t_min is None:
            t_min = max(float(np.min(td_arr)), t_center - half_win)
        if t_max is None:
            t_max = min(float(np.max(td_arr)), t_center + half_win)

    lo_t, hi_t = min(float(t_min), float(t_max)), max(float(t_min), float(t_max))
    win_mask = (td_arr >= lo_t) & (td_arr <= hi_t)
    if np.sum(win_mask) < 4:
        # Expand window to at least 5 points
        mid_t = 0.5 * (lo_t + hi_t)
        idx_order = np.argsort(np.abs(td_arr - mid_t))[:min(7, len(td_arr))]
        win_mask = np.zeros(len(td_arr), dtype=bool)
        win_mask[idx_order] = True

    td_win = td_arr[win_mask]
    mat_win = mat_smooth[:, win_mask]

    # Global threshold inside the search window (works for both positive & negative signals!)
    abs_win = np.abs(mat_win)
    global_peak = float(np.max(abs_win)) if abs_win.size > 0 else 0.0
    if global_peak <= 0:
        return {
            'w_points': np.array([]), 't0_points': np.array([]), 'weights': np.array([]),
            'w_rejected': np.array([]), 't0_rejected': np.array([]), 't_window': (lo_t, hi_t)
        }

    amp_thresh = global_peak * (float(threshold_pct) / 100.0)

    # Pre-t0 noise estimate for SNR weighting
    pre_mask = td_arr < lo_t
    if np.sum(pre_mask) >= 3:
        noise_per_wl = np.std(mat_clean[:, pre_mask], axis=1)
    else:
        noise_per_wl = np.std(mat_clean[:, :min(5, mat_clean.shape[1])], axis=1)
    noise_floor = max(float(np.median(noise_per_wl)), 1e-12)

    dt_win = np.gradient(td_win)
    dt_win_safe = np.where(np.abs(dt_win) < 1e-15, 1e-15, dt_win)

    w_raw, t0_raw, snr_raw = [], [], []

    for i, wl_val in enumerate(wl_arr):
        trace = mat_win[i, :]
        abs_trace = np.abs(trace)
        peak_idx = int(np.argmax(abs_trace))
        peak_val = float(abs_trace[peak_idx])

        if peak_val < amp_thresh:
            continue

        # Subtract local pre-window baseline for clean edge detection
        base_val = float(trace[0])
        shifted = trace - base_val
        abs_shifted = np.abs(shifted)
        pk_i = int(np.argmax(abs_shifted))
        pk_v = float(abs_shifted[pk_i])
        if pk_v < amp_thresh * 0.5:
            continue

        t0_est = None
        if method == 'peak':
            # Parabolic sub-pixel refinement around peak
            if 0 < pk_i < len(td_win) - 1:
                y0, y1, y2 = abs_shifted[pk_i - 1], abs_shifted[pk_i], abs_shifted[pk_i + 1]
                denom = (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-15:
                    delta = 0.5 * (y0 - y2) / denom
                    delta = float(np.clip(delta, -0.5, 0.5))
                    step = (td_win[pk_i + 1] - td_win[pk_i]) if delta >= 0 else (td_win[pk_i] - td_win[pk_i - 1])
                    t0_est = float(td_win[pk_i] + delta * step)
                else:
                    t0_est = float(td_win[pk_i])
            else:
                t0_est = float(td_win[pk_i])

        elif method == 'half_max':
            target = 0.5 * pk_v
            for j in range(pk_i, 0, -1):
                if abs_shifted[j] >= target and abs_shifted[j - 1] < target:
                    y1, y2 = abs_shifted[j - 1], abs_shifted[j]
                    t1, t2 = td_win[j - 1], td_win[j]
                    if y2 != y1:
                        t0_est = float(t1 + (target - y1) * (t2 - t1) / (y2 - y1))
                    break

        else:  # 'derivative' (default & physically exact for Gaussian IRF)
            # Compute |d(signal)/dt| up to the peak (rising edge only)
            dtrace = np.abs(np.gradient(shifted) / dt_win_safe)
            search_end = max(2, min(pk_i + 2, len(dtrace)))
            d_sub = dtrace[:search_end]
            d_idx = int(np.argmax(d_sub))
            if 0 < d_idx < len(td_win) - 1:
                y0, y1, y2 = dtrace[d_idx - 1], dtrace[d_idx], dtrace[d_idx + 1]
                denom = (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-15:
                    delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                    step = (td_win[d_idx + 1] - td_win[d_idx]) if delta >= 0 else (td_win[d_idx] - td_win[d_idx - 1])
                    t0_est = float(td_win[d_idx] + delta * step)
                else:
                    t0_est = float(td_win[d_idx])
            else:
                t0_est = float(td_win[d_idx])

        if t0_est is not None and np.isfinite(t0_est):
            snr = peak_val / max(float(noise_per_wl[i]), noise_floor)
            w_raw.append(wl_val)
            t0_raw.append(t0_est)
            snr_raw.append(snr)

    w_raw = np.asarray(w_raw, dtype=float)
    t0_raw = np.asarray(t0_raw, dtype=float)
    snr_raw = np.asarray(snr_raw, dtype=float)

    if w_raw.size < 3:
        return {
            'w_points': w_raw, 't0_points': t0_raw, 'weights': snr_raw,
            'w_rejected': np.array([]), 't0_rejected': np.array([]), 't_window': (lo_t, hi_t)
        }

    # --- Robust MAD Outlier Rejection against preliminary Cauchy dispersion fit ---
    inlier_mask = np.ones(w_raw.size, dtype=bool)
    if outlier_sigma is not None and outlier_sigma > 0 and w_raw.size >= 5:
        try:
            popt_init = _fit_cauchy_robust(w_raw, t0_raw, weights=snr_raw)
            t0_pred = cauchy_t0_model(w_raw, *popt_init)
            res = np.abs(t0_raw - t0_pred)
            mad = float(np.median(res))
            sigma_est = 1.4826 * mad if mad > 0 else float(np.std(res))
            if sigma_est > 0:
                candidate = res <= (float(outlier_sigma) * sigma_est)
                if np.sum(candidate) >= 4:
                    inlier_mask = candidate
        except Exception:
            pass

    w_in = w_raw[inlier_mask]
    t0_in = t0_raw[inlier_mask]
    snr_in = snr_raw[inlier_mask]
    w_rej = w_raw[~inlier_mask]
    t0_rej = t0_raw[~inlier_mask]

    # Downsample cleanly if there are too many dense points (keeps best SNR per bin)
    if max_points is not None and w_in.size > max_points:
        bins = np.array_split(np.arange(w_in.size), max_points)
        sel_idx = [b[int(np.argmax(snr_in[b]))] for b in bins if len(b) > 0]
        w_in = w_in[sel_idx]
        t0_in = t0_in[sel_idx]
        snr_in = snr_in[sel_idx]

    return {
        'w_points': w_in,
        't0_points': t0_in,
        'weights': snr_in,
        'w_rejected': w_rej,
        't0_rejected': t0_rej,
        't_window': (lo_t, hi_t),
    }


def fit_t0(w_points, t0_points, WL, TD, data, min_points_nonlinear=4, mode='auto', weights=None):
    """
    Performs robust Sellmeier/Cauchy, polynomial, or legacy non-linear fitting of
    time-zero (t0) dispersion based on calibration points.

    Parameters
    ----------
    w_points : array_like
        Wavelengths of calibration points.
    t0_points : array_like
        Corresponding time delays of calibration points.
    WL : numpy.ndarray
        Full wavelength axis array.
    TD : numpy.ndarray
        Full time delay axis array.
    data : numpy.ndarray
        Full 2D experimental dataset matrix.
    min_points_nonlinear : int, optional
        Minimum points required for nonlinear models. Defaults to 4.
    mode : str, optional
        'cauchy' (or 'sellmeier'), 'poly', 'nonlinear', or 'auto' (defaults to robust Cauchy).
    weights : array_like, optional
        Optional per-point SNR weights.

    Returns
    -------
    dict
        Keys: 'method', 'popt', 'fit_x', 'fit_y', 'corrected', 't0_lambda'
    """
    w = np.asarray(w_points, dtype=float)
    t0 = np.asarray(t0_points, dtype=float)

    if w.size < 2:
        raise ValueError("At least 2 points are required for time-zero fitting.")

    # Plot fit curve across the FULL wavelength axis so user can verify extrapolation!
    wl_arr = np.asarray(WL, dtype=float)
    fit_x = np.linspace(float(np.min(wl_arr)), float(np.max(wl_arr)), 400) if wl_arr.size > 1 else np.linspace(np.min(w), np.max(w), 400)

    mode_l = str(mode).lower().strip()

    # --- 1. Physical Sellmeier / Cauchy Mode (Default for 'auto' and 'cauchy') ---
    if mode_l in ('cauchy', 'sellmeier', 'auto'):
        popt = _fit_cauchy_robust(w, t0, weights=weights)
        fit_y = cauchy_t0_model(fit_x, *popt)
        corrected, t0_lambda = apply_t0_correction_cauchy(popt, WL, TD, data)
        return {
            'method': 'cauchy',
            'popt': popt,
            'fit_x': fit_x,
            'fit_y': fit_y,
            'corrected': corrected,
            't0_lambda': t0_lambda,
        }

    # --- 2. Robust Polynomial Mode ---
    if mode_l == 'poly':
        coeffs, deg = _fit_poly_robust(w, t0, weights=weights, max_deg=3 if w.size < 8 else 4)
        fit_y = np.polyval(coeffs, fit_x)
        corrected, t0_lambda = apply_t0_correction_poly(coeffs, WL, TD, data)
        return {
            'method': f'poly{deg}',
            'popt': coeffs,
            'fit_x': fit_x,
            'fit_y': fit_y,
            'corrected': corrected,
            't0_lambda': t0_lambda,
        }

    # --- 3. Legacy Non-Linear Mode (now with soft_l1 robustness & safe pole bound) ---
    if mode_l == 'nonlinear':
        try:
            w_floor = min(float(np.min(w)), float(np.min(wl_arr))) * 0.5
            min_required = 1.0 / (w_floor ** 2) if w_floor > 0 else 1e-8
            a0 = (np.nanmax(t0) - np.nanmin(t0)) / 2.0 if np.isfinite(t0).any() else 0.0
            d0 = float(np.nanmedian(t0))
            b0 = min_required * 1.1
            c0 = min_required * 1.2

            p0 = np.array([a0, b0, c0, d0], dtype=float)
            lb = [-np.inf, min_required, min_required, -np.inf]
            ub = [np.inf, np.inf, np.inf, np.inf]

            w_sqrt = np.sqrt(np.asarray(weights, dtype=float)) if weights is not None else np.ones_like(w)

            def _nl_res(p):
                y = t0_model(w, *p)
                if not np.all(np.isfinite(y)):
                    return np.full_like(w, 1e6)
                return (y - t0) * w_sqrt

            res = least_squares(_nl_res, p0, bounds=(lb, ub), loss='soft_l1', x_scale='jac', max_nfev=20000)
            popt = res.x
            fit_y = t0_model(fit_x, *popt)
            if not np.all(np.isfinite(fit_y)):
                raise RuntimeError("Non-linear model produced non-finite values.")
            corrected, t0_lambda = apply_t0_correction_nonlinear(popt, WL, TD, data)
            return {
                'method': 'nonlinear',
                'popt': popt,
                'fit_x': fit_x,
                'fit_y': fit_y,
                'corrected': corrected,
                't0_lambda': t0_lambda,
            }
        except Exception as e:
            raise RuntimeError(f"Non-linear chirp fit failed: {e}")

    raise ValueError(f"Unknown chirp fitting mode: {mode}")
