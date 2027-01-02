"""
Pure NumPy/SciPy preprocessing routines for 2D ultrafast spectroscopy data.

No GUI / PyQt5 dependencies — safe to use in headless scripts, Jupyter notebooks,
and automated pipelines.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import median_filter


def subtract_background_from_matrix(data, td, mode='n_pts', n_pts=5, t_min=None, t_max=None):
    """
    Subtracts a pre-time-zero background spectrum from a 2D spectroscopy matrix (WL x TD).

    Parameters
    ----------
    data : numpy.ndarray
        2D signal matrix of shape ``(n_wl, n_td)``.
    td : numpy.ndarray
        1D delay time vector of length ``n_td``.
    mode : str, optional
        ``'n_pts'`` (average of first ``n_pts`` delays) or ``'range'`` (average inside
        ``[t_min, t_max]``). Default is ``'n_pts'``.
    n_pts : int, optional
        Number of earliest delay points to average when ``mode='n_pts'``.
    t_min, t_max : float, optional
        Delay interval when ``mode='range'``.

    Returns
    -------
    tuple
        ``(corrected_data, bg_spectrum, n_used)``
    """
    arr = np.array(data, dtype=float, copy=True)
    td_arr = np.asarray(td, dtype=float)
    n_td = arr.shape[1]

    if mode == 'range' and t_min is not None and t_max is not None:
        lo, hi = min(t_min, t_max), max(t_min, t_max)
        mask = (td_arr >= lo) & (td_arr <= hi)
        if not np.any(mask):
            raise ValueError(f"No delay points found in range [{lo}, {hi}].")
        bg_spec = np.mean(arr[:, mask], axis=1, keepdims=True)
        n_used = int(np.sum(mask))
    else:
        n = int(np.clip(n_pts, 1, n_td))
        bg_spec = np.mean(arr[:, :n], axis=1, keepdims=True)
        n_used = n

    arr -= bg_spec
    return arr, bg_spec.ravel(), n_used


def erase_noisy_peaks_in_matrix(data, wl, td, mode='auto_spikes', sigma=5.0, kernel=3,
                                wl_min=None, wl_max=None, t_min=None, t_max=None,
                                fill_method='interpolate'):
    """
    Removes noisy spikes (cosmic rays) or noisy spectral/temporal peaks from a 2D matrix (WL x TD).

    Parameters
    ----------
    data : numpy.ndarray
        2D signal matrix of shape ``(n_wl, n_td)``.
    wl : numpy.ndarray
        1D spectral axis of length ``n_wl``.
    td : numpy.ndarray
        1D delay time axis of length ``n_td``.
    mode : str, optional
        ``'auto_spikes'`` (2D median + MAD), ``'band'``, or ``'box'``.
    sigma : float, optional
        Outlier threshold in MAD units for ``mode='auto_spikes'``.
    kernel : int, optional
        Odd median filter kernel size (3, 5, 7, ...).
    wl_min, wl_max : float, optional
        Spectral bounds for ``'band'`` / ``'box'``.
    t_min, t_max : float, optional
        Delay bounds for ``'box'`` (or restricted ``'band'``).
    fill_method : str, optional
        ``'interpolate'``, ``'median'``, or ``'zero'``.

    Returns
    -------
    tuple
        ``(cleaned_data, n_modified_pixels)``
    """
    arr = np.array(data, dtype=float, copy=True)
    wl_arr = np.asarray(wl, dtype=float)
    td_arr = np.asarray(td, dtype=float)

    if mode == 'auto_spikes':
        k = max(3, int(kernel))
        if k % 2 == 0:
            k += 1
        med = median_filter(arr, size=k, mode='nearest')
        diff = np.abs(arr - med)
        mad = float(np.median(diff))
        scale = 1.4826 * mad if mad > 0 else float(np.std(diff))
        if scale <= 0:
            return arr, 0
        outliers = diff > (float(sigma) * scale)
        n_mod = int(np.sum(outliers))
        if n_mod > 0:
            if fill_method == 'zero':
                arr[outliers] = 0.0
            else:
                arr[outliers] = med[outliers]
        return arr, n_mod

    if wl_min is None or wl_max is None:
        return arr, 0

    w_lo, w_hi = min(wl_min, wl_max), max(wl_min, wl_max)
    wl_mask = (wl_arr >= w_lo) & (wl_arr <= w_hi)
    if not np.any(wl_mask):
        idx_near = int(np.argmin(np.abs(wl_arr - 0.5 * (w_lo + w_hi))))
        wl_mask[idx_near] = True

    if t_min is not None and t_max is not None:
        t_lo, t_hi = min(t_min, t_max), max(t_min, t_max)
        td_mask = (td_arr >= t_lo) & (td_arr <= t_hi)
        if not np.any(td_mask):
            idx_t = int(np.argmin(np.abs(td_arr - 0.5 * (t_lo + t_hi))))
            td_mask[idx_t] = True
    else:
        td_mask = np.ones(len(td_arr), dtype=bool)

    wl_indices = np.where(wl_mask)[0]
    td_indices = np.where(td_mask)[0]
    n_mod = int(len(wl_indices) * len(td_indices))

    if fill_method == 'zero':
        arr[np.ix_(wl_indices, td_indices)] = 0.0
    elif fill_method == 'median':
        k = max(3, int(kernel))
        if k % 2 == 0:
            k += 1
        med = median_filter(arr, size=k, mode='nearest')
        arr[np.ix_(wl_indices, td_indices)] = med[np.ix_(wl_indices, td_indices)]
    else:
        valid_wl = ~wl_mask
        if np.any(valid_wl):
            x_valid = wl_arr[valid_wl]
            x_target = wl_arr[wl_mask]
            order = np.argsort(x_valid)
            x_sorted = x_valid[order]
            for j in td_indices:
                y_valid = arr[valid_wl, j][order]
                arr[wl_indices, j] = np.interp(x_target, x_sorted, y_valid)
        else:
            arr[np.ix_(wl_indices, td_indices)] = 0.0

    return arr, n_mod


def subtract_solvent_from_matrix(sample_data, sample_wl, sample_td,
                                 solvent_data, solvent_wl, solvent_td,
                                 amplitude=1.0, shift=0.0):
    """
    Subtracts an interpolated solvent background matrix from a sample TAS matrix.

    Parameters
    ----------
    sample_data : numpy.ndarray
        2D sample matrix ``(n_wl, n_td)``.
    sample_wl, sample_td : numpy.ndarray
        Sample spectral and delay axes.
    solvent_data : numpy.ndarray
        2D solvent matrix.
    solvent_wl, solvent_td : numpy.ndarray
        Solvent spectral and delay axes.
    amplitude : float, optional
        Scaling factor applied to the solvent matrix (default ``1.0``).
    shift : float, optional
        Temporal delay shift applied to the solvent axis (default ``0.0``).

    Returns
    -------
    numpy.ndarray
        Solvent-subtracted 2D matrix matching ``sample_data.shape``.
    """
    interp_sol = RegularGridInterpolator(
        (np.asarray(solvent_wl, dtype=float), np.asarray(solvent_td, dtype=float)),
        np.asarray(solvent_data, dtype=float),
        bounds_error=False,
        fill_value=0.0,
    )
    WL_grid, TD_grid = np.meshgrid(
        np.asarray(sample_wl, dtype=float),
        np.asarray(sample_td, dtype=float),
        indexing="ij",
    )
    points = np.column_stack([WL_grid.ravel(), (TD_grid - float(shift)).ravel()])
    sol_interp = interp_sol(points).reshape(len(sample_wl), len(sample_td)) * float(amplitude)
    return np.asarray(sample_data, dtype=float) - sol_interp
