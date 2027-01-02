FLUPS Analyzer (Fluorescence Upconversion)
===========================================

The **FLUPS Analyzer** module (implemented in ``spark/gui/flups.py``) is designed for the inspection, calibration, and pre-processing of time-resolved luminescence and fluorescence upconversion data.

.. contents:: Table of Contents
   :local:
   :depth: 2

Layout & User Interface
-----------------------

The FLUPS interface is divided into an interactive control sidebar on the left and a 4-quadrant dynamic Matplotlib visualization canvas on the right:

* **Top-Right Main Canvas**: 2D false-color heatmap showing intensity as a function of wavelength ($\lambda$, horizontal) and delay time ($t$, vertical).
* **Bottom-Left Marginal Canvas**: Temporal decay trace at the current cursor wavelength.
* **Bottom-Right Marginal Canvas**: Emission spectrum slice at the current cursor delay time.

High-Performance Blitting Engine
--------------------------------

Standard Matplotlib canvas redraws can take 100–300 ms per frame, causing sluggish interactivity. FLUPS solves this with an optimized **blitting architecture**:

1. When the 2D heatmap is plotted or resized, `on_draw` captures and caches the rendered background pixel buffer.
2. As the user moves their mouse over the 2D map, `on_move_map` restores the cached pixel buffer and redraws *only* the dynamic crosshair lines and marginal 1D trace curves.
3. This achieves fluid **60 frames per second** interactivity even on massive datasets ($1000 \times 1000$ points).

Data Cropping & Filtering
-------------------------

* **Data Loading (``Load`` button)**: Supports **Ultrafast Systems ``.ufs``**, ``.csv``, ``.txt``, and ``.dat`` files directly.
* **Delay Axis Crop**: Set ``Delay Min`` and ``Delay Max`` via text inputs and click **Apply** to adjust the displayed delay range.
* **Wavelength Axis Crop**: Adjust dual sliders or click labels to enter numerical limits ($\lambda_{\min}, \lambda_{\max}$) to isolate the region of interest.
* **Pump Fringe Removal**: Click **Remove Pump Fringe** to mask parasitic laser scatter at the excitation wavelength, setting that spectral band to near-zero and immediately refreshing the map.
* **Background Corrector (``BackgroundCorrectorDialog``)**: Click **Background Corrector** to subtract the average pre-$t_0$ background spectrum using either the **first *N* delay points** or a **custom delay range** ``[t_min, t_max]``. Non-destructive with a one-click **Reset Background** button.
* **Erase Noisy Peaks (``EraseNoisyPeaksDialog``)**: Click **Erase Noisy Peaks** to clean artifacts in three modes:
  1. **Auto-Detect Isolated Spikes / Cosmic Rays**: 2D median filter + MAD outlier detection with configurable sensitivity ($\sigma$) and neighborhood kernel (``3x3``, ``5x5``, or ``7x7``).
  2. **Erase Specific Spectral Peak / Band**: Target any ``[λ_min, λ_max]`` band (optionally restricted to ``[t_min, t_max]``) — ideal for continuous vertical scatter stripes.
  3. **Interactive Box Selection**: Drag a rectangle directly over a noisy peak on the 2D map using the built-in ``RectangleSelector``.
  - Choose **Linear Interpolation (Smooth)**, **Local Median**, or **Set to Zero** replacement, or click **Restore Original Data** to clear all edits.

t₀ Chirp (Group Velocity Dispersion) Correction
-----------------------------------------------

In broad-band ultrafast spectroscopy, the probe pulse experiences Group Velocity Dispersion (GVD) when passing through optics, cuvette windows, and solvent, causing blue wavelengths to arrive at a different physical time than red wavelengths (chirp).

FLUPS offers three dispersion models and five ways to calibrate $t_0(\lambda)$:

1. Interactive Point Selection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
- Click **Select t₀ points** to activate click-capture mode on the 2D map.
- Left-click along the rising edge across multiple wavelength channels (right-click removes the last point).
- Markers appear on the canvas marking the chosen $(\lambda_i, t_{0, i})$ pairs.

2. Sellmeier / Cauchy Dispersion Model (Default)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Selected via **Sellmeier / Cauchy**. Fits the smooth, pole-free 3-term physical GVD curve:

.. math::

   t_0(\lambda) = c_0 + \frac{c_1}{(\lambda / 500)^2} + \frac{c_2}{(\lambda / 500)^4}

Parameters are fitted with **SNR-weighted robust ``soft_l1`` least squares** (`scipy.optimize.least_squares`), remaining finite and asymptotically flat into the red/NIR without unphysical upward bends.

3. Polynomial Dispersion Model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Select **Polynomial** and click **Fit t₀**. Fits a robust ``soft_l1`` polynomial in centered/normalized wavelength coordinates (degree 3–4 depending on point count):

.. math::

   t_0(\lambda) = \sum_{k=0}^{N} c_k \, \lambda^k

4. Legacy Non-Linear Dispersion Model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Select **Non linear** and click **Fit t₀** to fit $t_0(\lambda) = a \sqrt{(b\lambda^2 - 1)/(c\lambda^2 - 1)} + d$ using robust ``soft_l1`` least squares.

5. Robust Auto-Chirp Detection (``AutoChirpDialog``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Click **Auto-Chirp** to configure and run automated rising-edge detection:
- **Max Rising Derivative $|\mathrm{d}\Delta A / \mathrm{d}t|$ (Recommended)**: Finds the exact center of a Gaussian IRF rising edge; works for both positive FLUPS/ESA and negative TAS bleach and is immune to slow solvation grow-in.
- **Half-Maximum Rising Edge (50% of $|\text{peak}|$)** and **Signal Peak $\max|\Delta A|$** (for coherent artifacts / Raman).
- **Auto-focused delay window** (or manual ``[t_min, t_max]``) so late-time peaks are ignored.
- **Automatic MAD outlier rejection** (default ``2.5 σ``), SNR weighting, and clean point spacing (default max ``35`` points).
- Preserves your cropped ``λ min``–``λ max`` zoom limits when drawing the red fitted curve.

6. Manual Parameter Entry
^^^^^^^^^^^^^^^^^^^^^^^^^
Click **Manual / Load Chirp** to open `ManualChirpDialog`. Paste comma-separated parameters (``cauchy``, ``nonlinear``, or ``poly``) or load them from a previously saved ``_fit_params.txt`` file.

Applying and Previewing Chirp Correction
----------------------------------------

* Click **Show Corrected Map**: SPARK shifts each wavelength trace along the delay axis by $-t_0(\lambda)$ using linear interpolation (`scipy.interpolate.interp1d`).
* The corrected 2D map is redrawn with an aligned, horizontal time-zero across all wavelengths.

Hand-off to Global Fit
----------------------

Click the **Global Fit** button at the bottom of the sidebar:
1. FLUPS automatically saves the calibrated, cropped, and chirp-corrected data matrix to temporary files (`_treated_data.npy`, `_WL.txt`, `_TD.txt`, `_fit_params.txt`).
2. Opens the `GlobalFitPanel` dialog with the treated data pre-loaded and ready for kinetic model fitting.
