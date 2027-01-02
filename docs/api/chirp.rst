Chirp API (`spark.core.chirp`)
================================

.. currentmodule:: spark.core.chirp

The chirp module provides functions for fitting and correcting Group Velocity Dispersion (GVD) / time-zero variations across wavelength channels.

Functions
---------

.. py:function:: eV_a_nm(E_eV)

   Converts photon energy in electron-volts (eV) to wavelength in nanometers (nm).

   .. math::

      \lambda = \frac{1239.841984}{E}

   :param float or numpy.ndarray E_eV: Energy value(s) in eV.
   :return: Wavelength(s) in nm.
   :rtype: float or numpy.ndarray

.. py:function:: cauchy_t0_model(w, c0, c1, c2, c3=0.0)

   Physical, pole-free Sellmeier/Cauchy group-velocity dispersion model for $t_0(\lambda)$:

   .. math::

      t_0(w) = c_0 + \frac{c_1}{(w / 500)^2} + \frac{c_2}{(w / 500)^4} + c_3 \left(\frac{w}{500}\right)^2

   When fitted via :func:`fit_t0`, SPARK uses the pure 3-term form ($c_3 = 0$) so the curve remains smooth and asymptotically flat into the red/NIR.

   :param numpy.ndarray w: Wavelength array (nm).
   :param float c0, c1, c2, c3: Dispersion coefficients.
   :return: Array of computed $t_0$ values.
   :rtype: numpy.ndarray

.. py:function:: apply_t0_correction_cauchy(popt, WL, TD, data)

   Applies Sellmeier/Cauchy dispersion $t_0$ correction to a 2D dataset matrix.

   :param array_like popt: 3 or 4 Cauchy coefficients ``[c0, c1, c2[, c3]]``.
   :param numpy.ndarray WL: Wavelength axis.
   :param numpy.ndarray TD: Delay time axis.
   :param numpy.ndarray data: 2D data matrix.
   :return: Tuple ``(corrected_data, t0_per_wavelength)``.
   :rtype: tuple of numpy.ndarray

.. py:function:: detect_chirp_points(WL, TD, data, method='derivative', t_min=None, t_max=None, threshold_pct=15.0, smooth_wl=1.5, smooth_t=1.0, outlier_sigma=2.5, max_points=45)

   Robustly detects time-zero ($t_0$) chirp points across wavelength channels with SNR weighting and MAD outlier rejection against a preliminary robust Cauchy fit.

   :param numpy.ndarray WL: Wavelength axis.
   :param numpy.ndarray TD: Delay time axis.
   :param numpy.ndarray data: 2D signal matrix (``WL × TD``).
   :param str method: Detection criterion: ``'derivative'`` (max $|\mathrm{d}\Delta A / \mathrm{d}t|$, default), ``'half_max'``, or ``'peak'``.
   :param float t_min, t_max: Optional search delay window; auto-focused around the rising edge if omitted.
   :param float threshold_pct: Minimum channel peak amplitude (% of global max $|\Delta A|$ in window).
   :param float smooth_wl, smooth_t: Gaussian smoothing sigmas before edge detection.
   :param float outlier_sigma: MAD outlier rejection threshold (``0`` disables rejection).
   :param int max_points: Target maximum number of cleanly spaced points.
   :return: Dictionary with keys ``'w_points'``, ``'t0_points'``, ``'weights'``, ``'w_rejected'``, ``'t0_rejected'``, and ``'t_window'``.
   :rtype: dict

.. py:function:: t0_model(w, a, b, c, d)

   Legacy non-linear dispersion model for time-zero variation across wavelength $w$:

   .. math::

      t_0(w) = a \sqrt{\frac{b\,w^2 - 1}{c\,w^2 - 1}} + d

   :param numpy.ndarray w: Wavelength array.
   :param float a, b, c, d: Fitting parameters.
   :return: Array of fitted time-zero values.
   :rtype: numpy.ndarray

.. py:function:: fit_t0(w_points, t0_points, WL, TD, data, min_points_nonlinear=4, mode='auto', weights=None)

   Fits a dispersion curve to discrete experimental $(\lambda_i, t_{0,i})$ calibration points using robust ``soft_l1`` least squares.

   :param list w_points: Wavelength coordinates of calibration points.
   :param list t0_points: Delay time coordinates of calibration points.
   :param numpy.ndarray WL: Complete experimental wavelength axis.
   :param numpy.ndarray TD: Complete experimental delay time axis.
   :param numpy.ndarray data: Experimental 2D data matrix.
   :param int min_points_nonlinear: Minimum points required for non-linear models (default: 4).
   :param str mode: Fitting strategy: ``'auto'`` / ``'cauchy'`` / ``'sellmeier'`` (default robust 3-term Cauchy), ``'poly'``, or ``'nonlinear'``.
   :param array_like weights: Optional per-point SNR weights.
   :return: Dictionary containing keys ``'method'``, ``'popt'``, ``'fit_x'``, ``'fit_y'``, ``'corrected'``, and ``'t0_lambda'``.
   :rtype: dict

.. py:function:: apply_t0_correction_poly(popt, WL, TD, data)

   Applies polynomial chirp correction by interpolating each wavelength channel along the delay time axis.

   :param numpy.ndarray popt: 5 polynomial coefficients ($c_4, c_3, c_2, c_1, c_0$).
   :param numpy.ndarray WL: Wavelength axis.
   :param numpy.ndarray TD: Delay time axis.
   :param numpy.ndarray data: 2D data matrix.
   :return: Tuple ``(corrected_data, t0_per_wavelength)``.
   :rtype: tuple of numpy.ndarray

.. py:function:: apply_t0_correction_nonlinear(popt, WL, TD, data)

   Applies Sellmeier non-linear model chirp correction by interpolating each wavelength channel along the delay time axis.

   :param numpy.ndarray popt: 4 parameters ``[a, b, c, d]``.
   :param numpy.ndarray WL: Wavelength axis.
   :param numpy.ndarray TD: Delay time axis.
   :param numpy.ndarray data: 2D data matrix.
   :return: Tuple ``(corrected_data, t0_per_wavelength)``.
   :rtype: tuple of numpy.ndarray
