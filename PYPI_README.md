<div align="center">

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CI Tests](https://github.com/AlejandroSerranoCapote/SPARK/actions/workflows/ci.yml/badge.svg)](https://github.com/AlejandroSerranoCapote/SPARK/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/Docs-ReadTheDocs-blue)](https://ultrafast-spectroscopy-analyzer.readthedocs.io/en/latest/index.html)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23866066.svg)](https://doi.org/10.5281/zenodo.23866066)

# SPARK — Spectroscopy Pump-probe Analysis and Research Kit

<img width="900" alt="SPARK Banner" src="https://github.com/user-attachments/assets/56e8a8fb-b4f4-4760-9299-17787bd8baf3" />

**An open-source Python suite for ultrafast spectroscopy processing, chirp calibration, custom ODE kinetic modeling, and Variable Projection (VarPro) global target analysis.**

</div>

---

## Quick Start Tutorial: Launch & Use `spark-gui`

### 1. Install from PyPI

```bash
pip install spark-spectroscopy
```

*(To upgrade an existing installation: `pip install --upgrade spark-spectroscopy`)*

### 2. Launch the Graphical Interface

Simply run:

```bash
spark-gui
```

*(Alternatively, launch via Python module: `python -m spark.main`)*

### 3. Analyze Your Data in 5 Easy Steps

1. **Choose a Workstation** from the SPARK Launcher:
   - **FLUPS Analyzer** — Fluorescence upconversion & luminescence maps.
   - **TAS Analyzer** — Transient absorption with real-time solvent subtraction sliders.
   - **Global Fit** — Multi-dataset VarPro global analysis, SVD, custom ODEs, and PDF reports.
   - **2D Mapper** — Assemble 2D maps from individual XFEL / time-scan `.npy` files.

2. **Load Your Data:**
   - Click **Load** (or **+ Load** in Global Fit).
   - SPARK natively opens **Ultrafast Systems `.ufs`**, **`.csv`**, **`.txt`**, **`.dat`**, **`.npy`**, and saved **`.h5`** projects.
   - Works in **any spectral or time units** (`nm`, `eV`, `cm⁻¹` and `fs`, `ps`, `ns`, `µs`, `s`) via the **Data Units (File → Fit)** selectors.

3. **Clean & Calibrate (Optional in FLUPS / TAS):**
   - Use **Background Corrector** to subtract pre-$t_0$ baseline offsets.
   - Use **Erase Noisy Peaks** to auto-remove cosmic rays/spikes, interpolate noisy bands, or drag a box over artifacts on the 2D map.
   - Click **Auto-Chirp** (Sellmeier / Cauchy dispersion model with automatic outlier rejection) to flatten $t_0(\lambda)$, then click **Global Fit**.

4. **Configure & Run Global Fit:**
   - In **2. Fit**, optionally run **SVD Analysis** to estimate the number of photo-active species.
   - Choose a kinetic model: **Parallel (DAS)**, **Sequential (SAS)**, **Stretched Exponential (KWW)**, **Damped Oscillation**, or **Custom GUI Model** (draw states visually or write arbitrary linear/non-linear ODEs like `dN/dt = -k1*N - gamma*N^2`, and click **Preview Kinetics Curves** before fitting).
   - Click **RUN FIT** (or **RUN BATCH FIT** across multiple loaded dataset pills, with shared or independent per-dataset settings).

5. **Inspect Results & Export Publication Figures:**
   - Click **Show Plots / Results** to inspect DAS/SAS spectra, component-decomposed kinetic traces, Jacobian condition number, and **Profile Likelihood** confidence intervals.
   - In **3. Export**, generate a complete multi-page **A4 Vector PDF Report** or open the **600 DPI Publication Plotters**.

---

## Headless Python Scripting Example

SPARK's computational core is decoupled from PyQt5 and can be scripted directly in Python or Jupyter Notebooks:

```python
import numpy as np
from spark.data.importer import load_data
from spark.data.dataset import SpectroscopyDataset
from spark.core.fitting.global_fitter import GlobalFitter
from spark.core.fitting.optimizer import fit

# Load .ufs, .csv, or .txt data
data, wl, td = load_data(auto_path="my_measurement.ufs")
ds = SpectroscopyDataset(data, wl, td)
ds.apply_baseline_correction(n_pts=5)

# Run a 2-component Parallel (DAS) VarPro global fit
fitter = GlobalFitter(ds, model_type="Parallel", num_exp=2, use_artifact=True)
ini  = np.array([0.15, 0.0, 2.0, 50.0])
limi = np.array([0.01, -2.0, 0.05, 0.05])
lims = np.array([2.0,  2.0, 1e5,  1e5])
res  = fit(ds, fitter.build_C_matrix, ini, limi, lims, np.zeros(4, dtype=bool), num_exp=2)

print("Fitted lifetimes:", res.x[2:4])
```

---

## What's New in v2.1.0

- Native **Ultrafast Systems (`.ufs`)** binary file import across FLUPS, TAS, and Global Fit.
- **Scale-invariant multi-unit fitting** (`fs`, `ps`, `ns`, `µs`, `s` and `nm`, `eV`, `cm⁻¹`).
- **Background Corrector** & **Erase Noisy Peaks** (auto MAD despiking, band interpolation, and interactive map box selection) in FLUPS & TAS.
- Upgraded **Sellmeier / Cauchy Auto-Chirp** with derivative rising-edge detection, negative-bleach TAS support, and outlier rejection.
- Hardened **Custom ODE Model Builder** with SymPy safe symbol parsing, analytical Jacobian BDF integration, and **Preview Kinetics Curves**.
- Persistent **Multi-Dataset Pill Bar** with one-click `×` close and **Shared vs. Independent** per-dataset settings.
- Publication-grade **A4 Vector PDF Reports** and automated **pytest CI** validation.

---

## Links & Citation

- **GitHub Repository & Example Data:** https://github.com/AlejandroSerranoCapote/SPARK
- **Full Documentation (Read the Docs):** https://ultrafast-spectroscopy-analyzer.readthedocs.io/en/latest/index.html
- **Windows Standalone Installer (`SPARK_Setup.exe`):** https://github.com/AlejandroSerranoCapote/SPARK/releases
- **License:** GNU General Public License v3.0 (GPLv3)

If you use SPARK in your research, please cite:
> Alejandro Serrano Capote, *SPARK: Spectroscopy Pump-probe Analysis and Research Kit*, DOI: [10.5281/zenodo.23866066](https://doi.org/10.5281/zenodo.23866066)
