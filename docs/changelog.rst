Changelog & Release Notes
==========================

All notable changes to the **SPARK** software suite are documented here.

Version 2.1.0 (Current Release)
-------------------------------

Release Date: January 2027

Major Features & Upgrades
^^^^^^^^^^^^^^^^^^^^^^^^^
* **Native Ultrafast Systems ``.ufs`` Support**: Added ``read_ufs_file()`` binary reader (Version1 / Version2, ``float64`` and ``float32``) with automatic axis orientation, unit extraction, and metadata parsing across FLUPS, TAS, and Global Fit.
* **Scale-Invariant Multi-Unit Fitting**:
  - Added explicit **File → Fit** unit selectors for spectral (``nm``, ``eV``, ``cm⁻¹``) and time (``fs``, ``ps``, ``ns``, ``µs``, ``s``) axes with automatic unit detection.
  - Made ``_generate_defaults()``, spinbox ranges/decimals, ``symlog`` thresholds, sequential Bateman degeneracy tolerances, tau-ordering penalties, and non-linear ODE IRF floors completely scale-invariant.
* **Background Corrector & Erase Noisy Peaks (FLUPS & TAS)**:
  - Added ``BackgroundCorrectorDialog`` (first *N* delay points or custom delay range, non-destructive reset).
  - Added ``EraseNoisyPeaksDialog`` with auto MAD spike/cosmic-ray detection (``3x3``/``5x5``/``7x7`` kernel), specific spectral band erasure, and interactive map box selection (``RectangleSelector``), supporting linear interpolation, local median, or zero fill.
  - Preserved all cleaning operations live when adjusting TAS solvent subtraction sliders.
* **Upgraded Sellmeier / Cauchy Auto-Chirp**:
  - Added pole-free physical 3-term Cauchy dispersion model ($t_0(\lambda) = c_0 + c_1/(\lambda/500)^2 + c_2/(\lambda/500)^4$) as the new default with robust ``soft_l1`` SNR-weighted fitting.
  - Added ``AutoChirpDialog`` with **Max Rising Derivative** ($|\mathrm{d}\Delta A/\mathrm{d}t|$), **Half-Max**, and **Peak** detection modes, auto-focused delay windows, negative-bleach TAS support, and automatic MAD outlier rejection.
* **Hardened Custom ODE Compiler & Model Builder UX**:
  - Fixed SymPy built-in symbol collisions (``S``, ``N``, ``I``, ``E``, ``O``, ``Q``, ``gamma``, ``beta``) and added support for ``dState/dt``, ``^`` powers, and special state names (e.g., ``S1*``).
  - Added exact analytical SymPy Jacobian to the stiff ``BDF`` integrator with automatic ``BDF → Radau → RK45`` and complex-eigenvalue fallbacks.
  - Added 3-step Quick Start banner and **Preview Kinetics Curves** live population simulator.
* **Streamlined Multi-Dataset & Fit Tab UX**:
  - Replaced sidebar dataset dropdown with a persistent top **Dataset Pill Bar** with status badges (``● Ready`` / ``✓ Fitted``), one-click ``×`` instant close, and **+ Load**.
  - Added **Shared vs. Independent** per-dataset settings toggle and **Copy to All** button (preserving per-dataset preprocessing and initial guesses).
  - Added dynamic 1-line model hints, Custom Model status badge, crisp tooltips, disabled-by-default ``Edit Initial Guesses``, renamed ``Load CSV`` → ``Load``, and escaped Qt ``&`` ampersands.
* **Refined A4 PDF Reports**: Updated branding to **SPARK v2.1.0**, made all labels and parameter table units dynamic, added ``beta`` and oscillation rows, and fixed GridSpec margins and page orientation across all 6 pages.
* **Testing, Packaging & Docs**:
  - Renamed sample folder to English ``example_data/``.
  - Added 18-test ``pytest`` validation suite (``tests/``) and GitHub Actions CI workflow (``.github/workflows/ci.yml``).
  - Updated PyPI packaging (root ``pyproject.toml``, ``GPL-3.0-or-later``, ``PYPI_README.md`` tutorial) and Read the Docs URL to ``https://spark-spectroscopy.readthedocs.io/en/latest/``.

Version 2.0.0
-------------

Release Date: November 2026

Major Features & Architecture Overhaul
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
* **Unified v2.0.0 Architecture**: Standardized version identifier across the launcher dashboard, GUI panels, PyInstaller specs, and documentation.
* **Variable Projection (VarPro) Engine**: Fully decoupled ``GlobalFitter`` and ``optimizer.fit`` from PyQt5, enabling headless scripted execution and multithreaded GUI operations.
* **Visual Model Builder & ODE Compiler**:
  - Drag-and-drop Grotrian state diagrams on Qt Graphics Scene.
  - Symbolic SymPy ODE equation editor with live LaTeX rendering.
  - Hybrid compiler automatically selecting analytical K-matrix diagonalization for linear systems and stiff BDF numerical integration for non-linear systems.
  - Pre-configured kinetic presets: Exciton-Exciton Annihilation (EEA), Triplet-Triplet Annihilation (TTA), Reversible Kinetics, Bimolecular Recombination, and Exciton-Polaron models.
* **Uncertainty & Identifiability Suite**:
  - SVD Jacobian analysis with Condition Number health indexing.
  - Automated "sloppiest parameter direction" identification.
  - Parameter correlation matrix heatmap in publication reports.
  - Profile Likelihood non-linear $\chi^2$ confidence profiling dialog.
* **Publication Plotting Ecosystem**:
  - Standalone 600 DPI kinetics designer (``PaperPlotterWindow``) with scientific palettes (Nature, Viridis, Plasma).
  - Standalone 600 DPI spectra designer (``SASDASPlotterWindow``) with error bar controls.
  - Multi-page vector PDF publication report compiler.
* **Interactive Trace Explorer**: Added component decomposition checkbox displaying individual kinetic component curves in distinct colors on dual linear/symlog time axes.
* **Universal Data Importer**: Spreadsheet mapping GUI (``DataImporterDialog``) with auto-detection of delimited files (CSV, TXT, DAT, NPY).

Bug Fixes & Refinements
^^^^^^^^^^^^^^^^^^^^^^^
* **LaTeX Greek Legend Rendering**: Fixed string escaping in Matplotlib legends; raw f-strings (``rf"$\tau_{...}$"`` and ``$\pm$``) now render proper Greek $\tau$ and $\beta$ symbols instead of literal "au" or "eta".
* **HDF5 Project Load & Show Plots**:
  - Resolved `UnboundLocalError: local variable 'spectroscopydataset' referenced before assignment` during HDF5 project loading.
  - Restored proper initialization of `self.fitted_model_type` during project loading, preventing crashes upon clicking **Show Plots**.
* **Coherent Artifact Normalization**: Standardized Gaussian IRF basis functions ($\phi_0, \phi_1, \phi_2$) normalized to unity.
* **Standalone Windows Installer**: Packaged full application payload into Tkinter installer wizard (`SPARK_Setup.exe`) with desktop/Start Menu shortcuts and clean uninstaller.
