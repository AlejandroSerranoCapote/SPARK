import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, 
    QLabel, QLineEdit, QCheckBox, QPushButton, QColorDialog, 
    QScrollArea, QWidget, QGridLayout, QComboBox, QSpinBox, 
    QDoubleSpinBox, QRadioButton, QGroupBox, QProgressBar, QMessageBox
)

class CompareSetupDialog(QDialog):
    """
    Dialog to setup parameters for comparing kinetics across multiple datasets.
    Allows user to pick target wavelength, normalization, titles, labels, and colors.

    Parameters
    ----------
    wl_min : float
        Minimum available wavelength in the datasets.
    wl_max : float
        Maximum available wavelength in the datasets.
    default_wl : str
        Default target wavelength to pre-fill the input box.
    filenames : list of str
        List of filenames corresponding to the loaded datasets to compare.
    parent : QWidget, optional
        Parent widget for styling inheritance. Defaults to None.
    """
    def __init__(self, wl_min, wl_max, default_wl, filenames, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compare Kinetics Setup")
        self.setMinimumWidth(400)
        
        # We try to pull the stylesheet from the parent for consistency
        if parent and hasattr(parent, 'styleSheet'):
            self.setStyleSheet(parent.styleSheet())

        self.filenames = filenames
        # Default palette matching matplotlib tab10
        self.default_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                               '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

        layout = QVBoxLayout(self)

        # --- 1. Target Wavelength ---
        wl_layout = QHBoxLayout()
        wl_layout.addWidget(QLabel(f"Target Wavelength ({wl_min:.1f} - {wl_max:.1f} nm):"))
        self.wl_input = QLineEdit(default_wl)
        wl_layout.addWidget(self.wl_input)
        layout.addLayout(wl_layout)

        # --- 2. Custom Title ---
        title_layout = QHBoxLayout()
        title_layout.addWidget(QLabel("Plot Title:"))
        self.title_input = QLineEdit("Kinetics Comparison")
        title_layout.addWidget(self.title_input)
        layout.addLayout(title_layout)

        # --- 3. Normalization ---
        self.chk_normalize = QCheckBox("Normalize all traces to Max = 1")
        layout.addWidget(self.chk_normalize)

        # --- 4. Dataset Configuration (Scrollable) ---
        layout.addWidget(QLabel("<b>Configure Datasets:</b>"))
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        self.grid = QGridLayout(scroll_widget)
        
        # Headers
        self.grid.addWidget(QLabel("Include"), 0, 0)
        self.grid.addWidget(QLabel("Legend Label"), 0, 1)
        self.grid.addWidget(QLabel("Color"), 0, 2)

        self.dataset_controls = []
        for i, fname in enumerate(filenames):
            chk = QCheckBox()
            chk.setChecked(True)
            
            label_input = QLineEdit(fname)
            
            color_btn = QPushButton()
            color = self.default_colors[i % len(self.default_colors)]
            color_btn.setStyleSheet(f"background-color: {color}; border: 1px solid gray; width: 25px; height: 15px;")
            color_btn.setProperty("color_val", color)
            
            # Lambda needs default argument to capture current button in loop
            color_btn.clicked.connect(lambda checked, btn=color_btn: self.choose_color(btn))

            self.grid.addWidget(chk, i+1, 0)
            self.grid.addWidget(label_input, i+1, 1)
            self.grid.addWidget(color_btn, i+1, 2)

            self.dataset_controls.append((chk, label_input, color_btn, i))

        scroll.setWidget(scroll_widget)
        layout.addWidget(scroll)

        # --- 5. Buttons ---
        btn_layout = QHBoxLayout()
        btn_ok = QPushButton("Plot Comparison")
        btn_ok.clicked.connect(self.accept)
        btn_ok.setStyleSheet("background-color: #0078D7; color: white;")
        
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        
        btn_layout.addWidget(btn_ok)
        btn_layout.addWidget(btn_cancel)
        layout.addLayout(btn_layout)

    def choose_color(self, btn):
        """
        Opens a color picker dialog and updates the button's stored hex color.
        
        Parameters
        ----------
        btn : QPushButton
            The button widget representing the color of the selected dataset.
        """
        color = QColorDialog.getColor()
        if color.isValid():
            hex_color = color.name()
            btn.setStyleSheet(f"background-color: {hex_color}; border: 1px solid gray; width: 25px; height: 15px;")
            btn.setProperty("color_val", hex_color)

    def get_data(self):
        """
        Retrieves and packages the validated data from the dialog.

        Returns
        -------
        tuple
            A tuple containing:
            - target_wl (float or None): Target wavelength.
            - normalize (bool): Normalization flag.
            - custom_title (str): Title for the plot.
            - custom_labels (list of str): Legend labels for active datasets.
            - ordered_indices (list of int): Original indices of the selected datasets.
            - custom_colors (list of str): Hex colors for the active datasets.
        """
        try:
            target_wl = float(self.wl_input.text())
        except ValueError:
            target_wl = None

        normalize = self.chk_normalize.isChecked()
        custom_title = self.title_input.text()

        custom_labels = []
        ordered_indices = []
        custom_colors = []

        # Iterate over checked datasets
        for chk, label_input, color_btn, orig_idx in self.dataset_controls:
            if chk.isChecked():
                custom_labels.append(label_input.text())
                ordered_indices.append(orig_idx)
                custom_colors.append(color_btn.property("color_val"))

        return target_wl, normalize, custom_title, custom_labels, ordered_indices, custom_colors

class DiffMapDialog(QDialog):
    """
    Dialog to select two datasets and calculate their 2D difference map (A - B).

    Parameters
    ----------
    filenames : list of str
        List of filenames for the available datasets to subtract.
    parent : QWidget, optional
        Parent widget. Defaults to None.
    """
    def __init__(self, filenames, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Difference 2D Map")
        if parent and hasattr(parent, 'styleSheet'):
            self.setStyleSheet(parent.styleSheet())
        
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select datasets to subtract (A - B):"))
        
        form = QFormLayout()
        self.combo_A = QComboBox()
        self.combo_A.addItems(filenames)
        
        self.combo_B = QComboBox()
        self.combo_B.addItems(filenames)
        if len(filenames) > 1:
            self.combo_B.setCurrentIndex(1)
        
        form.addRow("Dataset A (Base):", self.combo_A)
        form.addRow("Dataset B (Subtracted):", self.combo_B)
        layout.addLayout(form)
        
        btns = QHBoxLayout()
        btn_ok = QPushButton("Calculate Difference")
        btn_ok.setStyleSheet("background-color: #3B82F6; color: white; font-weight: bold;")
        btn_ok.clicked.connect(self.accept)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        
        btns.addWidget(btn_ok)
        btns.addWidget(btn_cancel)
        layout.addLayout(btns)
        
    def get_indices(self):
        """
        Retrieves the selected indices from the dialog comboboxes.

        Returns
        -------
        tuple
            (index_A, index_B) representing the two selected datasets.
        """
        return self.combo_A.currentIndex(), self.combo_B.currentIndex()
    
    
class ParameterIdentifiabilityDialog(QDialog):
    """
    Dialog to analyze the identifiability of a kinetic parameter using 
    profile likelihood instead of relying purely on covariance-based errors.

    Parameters
    ----------
    panel : object
        Reference to the GlobalFitPanel (calculation engine) executing the fits.
    parent : QWidget, optional
        Parent widget. Defaults to None.
    """
    def __init__(self, panel, parent=None):
        super().__init__(parent)
        self.panel = panel  # Reference to GlobalFitPanel
        self.setWindowTitle("Parameter Identifiability Analysis")
        self.resize(700, 550)
        if parent and hasattr(parent, 'styleSheet'):
            self.setStyleSheet(parent.styleSheet())

        layout = QVBoxLayout(self)

        ctrl_layout = QHBoxLayout()
        ctrl_layout.addWidget(QLabel("Parameter:"))
        self.combo_param = QComboBox()
        self._populate_param_combo()
        ctrl_layout.addWidget(self.combo_param, stretch=2)

        ctrl_layout.addWidget(QLabel("Confidence:"))
        self.combo_confidence = QComboBox()
        self.combo_confidence.addItems(["68%", "90%", "95%", "99%"])
        self.combo_confidence.setCurrentIndex(2)
        ctrl_layout.addWidget(self.combo_confidence)

        ctrl_layout.addWidget(QLabel("Steps:"))
        self.spin_steps = QSpinBox()
        self.spin_steps.setRange(5, 50)
        self.spin_steps.setValue(15)
        ctrl_layout.addWidget(self.spin_steps)

        self.btn_run = QPushButton("Run Analysis")
        self.btn_run.setStyleSheet("background-color: #10B981; color: white; font-weight: bold;")
        self.btn_run.clicked.connect(self.run_analysis)
        ctrl_layout.addWidget(self.btn_run)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setStyleSheet("background-color: #EF4444; color: white;")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_analysis)
        ctrl_layout.addWidget(self.btn_cancel)

        layout.addLayout(ctrl_layout)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        layout.addWidget(self.progress)

        self.lbl_result = QLabel("Select a parameter and click 'Run Analysis'.")
        self.lbl_result.setWordWrap(True)
        self.lbl_result.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.lbl_result)

        self.fig = Figure(figsize=(6, 4))
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        layout.addWidget(self.canvas)

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)

    def _populate_param_combo(self):
        """Populates the combo box with the labels of all non-linear kinetic parameters."""
        num_kin = self.panel._get_num_kinetic_params()
        self.combo_param.clear()
        for i in range(num_kin):
            label = self.panel._get_kinetic_param_label(i)
            self.combo_param.addItem(f"[{i}] {label}", userData=i)

    def cancel_analysis(self):
        """Signals the global fitting engine to abort the ongoing likelihood analysis."""
        self.panel._abort_fit = True
        self.lbl_result.setText("Cancelling...")

    def run_analysis(self):
        """
        Executes the profile likelihood computation on the selected parameter,
        updating the progress bar and plotting the final Chi-squared landscape.
        """
        param_idx = self.combo_param.currentData()
        if param_idx is None:
            return

        confidence = float(self.combo_confidence.currentText().strip('%')) / 100.0
        n_steps = self.spin_steps.value()

        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setValue(0)
        self.lbl_result.setText("Running profile likelihood... this may take a moment.")
        QApplication.processEvents()

        def on_progress(done, total):
            self.progress.setValue(int(100 * done / total))
            QApplication.processEvents()

        self.panel._abort_fit = False
        try:
            result = self.panel.compute_profile_likelihood(
                param_idx, n_steps=n_steps, confidence=confidence,
                progress_callback=on_progress
            )
        except InterruptedError:
            self.lbl_result.setText("Analysis cancelled.")
            self.progress.setValue(0)
            self.btn_run.setEnabled(True)
            self.btn_cancel.setEnabled(False)
            return
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Identifiability analysis failed:\n{e}")
            self.btn_run.setEnabled(True)
            self.btn_cancel.setEnabled(False)
            return
        finally:
            self.panel._abort_fit = False

        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setValue(100)

        if result is None or result['lower_bound'] is None:
            self.lbl_result.setText(
                "Could not bracket the confidence interval within the search range.\n"
                "Try increasing the number of steps or widening the range."
            )
            return

        best, lo, hi = result['best_value'], result['lower_bound'], result['upper_bound']
        self.lbl_result.setText(
            f"{result['label']}: best = {best:.4g}   "
            f"CI({int(confidence*100)}%) = [{lo:.4g}, {hi:.4g}]   "
            f"(-{best-lo:.4g} / +{hi-best:.4g})"
        )
        self._plot_result(result)

    def _plot_result(self, result):
        """
        Draws the resulting delta-Chi-squared curve, best-fit line, and confidence 
        threshold on the Matplotlib canvas.

        Parameters
        ----------
        result : dict
            Dictionary returned by `compute_profile_likelihood` containing the evaluated grid.
        """
        self.ax.clear()
        grid, chi2, chi2_min = result['grid'], result['chi2'], result['chi2_min']

        self.ax.plot(grid, chi2 - chi2_min, 'o-', color='#3C5488', label=r'$\Delta\chi^2$')
        self.ax.axhline(result['delta_threshold'], color='red', ls='--', label="Threshold")
        self.ax.axvline(result['best_value'], color='gray', ls=':', label='Best fit')

        if result['lower_bound'] is not None:
            self.ax.axvspan(result['lower_bound'], result['upper_bound'],
                             color='#10B981', alpha=0.15, label='Confidence interval')

        self.ax.set_xlabel(result['label'])
        self.ax.set_ylabel(r'$\Delta\chi^2$')
        self.ax.set_title(f"Profile Likelihood: {result['label']}")
        self.ax.legend(frameon=True, fontsize=9)
        self.ax.grid(True, alpha=0.3)
        self.fig.tight_layout()
        self.canvas.draw_idle()


# ==============================================================================
# BACKGROUND CORRECTOR & NOISY PEAK ERASER (SHARED BY TAS & FLUPS)
# ==============================================================================

def subtract_background_from_matrix(data, td, mode='n_pts', n_pts=5, t_min=None, t_max=None):
    """
    Subtracts a pre-time-zero background spectrum from a 2D spectroscopy matrix (WL x TD).

    Returns
    -------
    tuple
        (corrected_data, bg_spectrum, n_used)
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

    Returns
    -------
    tuple
        (cleaned_data, n_modified_pixels)
    """
    from scipy.ndimage import median_filter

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

    # Band or Box mode
    if wl_min is None or wl_max is None:
        return arr, 0

    w_lo, w_hi = min(wl_min, wl_max), max(wl_min, wl_max)
    wl_mask = (wl_arr >= w_lo) & (wl_arr <= w_hi)
    if not np.any(wl_mask):
        # Fallback to nearest single wavelength channel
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
        # Smooth linear interpolation across the erased wavelength gap for each selected delay
        valid_wl = ~wl_mask
        if np.any(valid_wl):
            x_valid = wl_arr[valid_wl]
            x_target = wl_arr[wl_mask]
            # Ensure increasing order for np.interp
            order = np.argsort(x_valid)
            x_sorted = x_valid[order]
            for j in td_indices:
                y_valid = arr[valid_wl, j][order]
                arr[wl_indices, j] = np.interp(x_target, x_sorted, y_valid)
        else:
            arr[np.ix_(wl_indices, td_indices)] = 0.0

    return arr, n_mod


class BackgroundCorrectorDialog(QDialog):
    """Dialog for subtracting pre-time-zero background in TAS and FLUPS analyzers."""

    def __init__(self, td, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Background Corrector")
        self.setMinimumWidth(360)
        self.td = np.asarray(td, dtype=float)
        self.action_result = None  # 'apply' or 'reset'

        t_min_data = float(np.min(self.td))
        t_max_data = float(np.max(self.td))
        t_span = max(t_max_data - t_min_data, 1e-12)
        t_dec = 6 if t_span < 1.0 else (3 if t_span < 100.0 else 2)

        layout = QVBoxLayout(self)

        lbl_info = QLabel(
            "Subtract the average spectrum of a pre-t₀ background region from all delay times."
        )
        lbl_info.setWordWrap(True)
        layout.addWidget(lbl_info)

        # Mode 1: First N points
        self.rb_npts = QRadioButton("Average of first N delay points:")
        self.rb_npts.setChecked(True)
        self.spin_npts = QSpinBox()
        self.spin_npts.setRange(1, max(1, len(self.td)))
        self.spin_npts.setValue(min(5, len(self.td)))

        h_npts = QHBoxLayout()
        h_npts.addWidget(self.rb_npts)
        h_npts.addWidget(self.spin_npts)
        layout.addLayout(h_npts)

        # Mode 2: Time delay range
        self.rb_range = QRadioButton("Average over delay range:")
        self.spin_tmin = QDoubleSpinBox()
        self.spin_tmax = QDoubleSpinBox()
        for sp in (self.spin_tmin, self.spin_tmax):
            sp.setDecimals(t_dec)
            sp.setRange(t_min_data - t_span, t_max_data + t_span)
        self.spin_tmin.setValue(t_min_data)
        default_hi = min(0.0, t_min_data + 0.1 * t_span) if t_min_data < 0 else (t_min_data + 0.05 * t_span)
        self.spin_tmax.setValue(default_hi)

        layout.addWidget(self.rb_range)
        h_rng = QHBoxLayout()
        h_rng.addSpacing(20)
        h_rng.addWidget(QLabel("From:"))
        h_rng.addWidget(self.spin_tmin)
        h_rng.addWidget(QLabel("to:"))
        h_rng.addWidget(self.spin_tmax)
        layout.addLayout(h_rng)

        self.lbl_count = QLabel("")
        self.lbl_count.setStyleSheet("color: #3C5488; font-weight: bold;")
        layout.addWidget(self.lbl_count)

        # Connect updates
        self.rb_npts.toggled.connect(self._update_preview_count)
        self.spin_npts.valueChanged.connect(self._update_preview_count)
        self.spin_tmin.valueChanged.connect(self._update_preview_count)
        self.spin_tmax.valueChanged.connect(self._update_preview_count)
        self._update_preview_count()

        # Buttons
        btn_row = QHBoxLayout()
        self.btn_apply = QPushButton("Apply Background")
        self.btn_apply.setStyleSheet("background-color: #10B981; color: white; font-weight: bold;")
        self.btn_apply.clicked.connect(self._on_apply)

        self.btn_reset = QPushButton("Reset Background")
        self.btn_reset.clicked.connect(self._on_reset)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)

        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_reset)
        btn_row.addWidget(self.btn_cancel)
        layout.addLayout(btn_row)

    def _update_preview_count(self):
        is_npts = self.rb_npts.isChecked()
        self.spin_npts.setEnabled(is_npts)
        self.spin_tmin.setEnabled(not is_npts)
        self.spin_tmax.setEnabled(not is_npts)

        if is_npts:
            n = self.spin_npts.value()
            self.lbl_count.setText(f"Selected background region: {n} earliest delay point(s).")
        else:
            lo = min(self.spin_tmin.value(), self.spin_tmax.value())
            hi = max(self.spin_tmin.value(), self.spin_tmax.value())
            n = int(np.sum((self.td >= lo) & (self.td <= hi)))
            self.lbl_count.setText(f"Selected background region: {n} delay point(s) in [{lo:g}, {hi:g}].")

    def _on_apply(self):
        self.action_result = 'apply'
        self.accept()

    def _on_reset(self):
        self.action_result = 'reset'
        self.accept()

    def get_config(self):
        if self.rb_npts.isChecked():
            return {'action': self.action_result, 'mode': 'n_pts', 'n_pts': self.spin_npts.value()}
        return {
            'action': self.action_result,
            'mode': 'range',
            't_min': self.spin_tmin.value(),
            't_max': self.spin_tmax.value(),
        }


class EraseNoisyPeaksDialog(QDialog):
    """Dialog for removing noisy spikes (cosmic rays) or noisy spectral/temporal peaks in TAS & FLUPS."""

    def __init__(self, wl, td, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Erase Noisy Peaks & Spikes")
        self.setMinimumWidth(420)
        self.wl = np.asarray(wl, dtype=float)
        self.td = np.asarray(td, dtype=float)
        self.action_result = None  # 'apply', 'select_box', 'restore'

        wl_min_d, wl_max_d = float(np.min(self.wl)), float(np.max(self.wl))
        t_min_d, t_max_d = float(np.min(self.td)), float(np.max(self.td))
        wl_span = max(wl_max_d - wl_min_d, 1e-9)
        t_span = max(t_max_d - t_min_d, 1e-12)
        wl_dec = 4 if wl_span < 50.0 else 2
        t_dec = 6 if t_span < 1.0 else (3 if t_span < 100.0 else 2)

        layout = QVBoxLayout(self)

        # Mode selector
        gb_mode = QGroupBox("Cleaning Method")
        v_mode = QVBoxLayout(gb_mode)

        self.rb_auto = QRadioButton("Auto-Detect Isolated Spikes / Cosmic Rays (2D Median + MAD)")
        self.rb_auto.setChecked(True)
        v_mode.addWidget(self.rb_auto)

        h_auto = QHBoxLayout()
        h_auto.addSpacing(20)
        h_auto.addWidget(QLabel("Sensitivity (σ):"))
        self.spin_sigma = QDoubleSpinBox()
        self.spin_sigma.setRange(1.0, 50.0)
        self.spin_sigma.setDecimals(1)
        self.spin_sigma.setValue(5.0)
        self.spin_sigma.setToolTip("Lower values detect more spikes; 5.0 is recommended for cosmic rays.")
        h_auto.addWidget(self.spin_sigma)
        h_auto.addWidget(QLabel("Kernel:"))
        self.combo_kernel = QComboBox()
        self.combo_kernel.addItems(["3x3", "5x5", "7x7"])
        h_auto.addWidget(self.combo_kernel)
        v_mode.addLayout(h_auto)

        self.rb_band = QRadioButton("Erase Specific Spectral Peak / Band")
        v_mode.addWidget(self.rb_band)

        h_wl = QHBoxLayout()
        h_wl.addSpacing(20)
        h_wl.addWidget(QLabel("λ min:"))
        self.spin_wl_min = QDoubleSpinBox()
        self.spin_wl_max = QDoubleSpinBox()
        for sp in (self.spin_wl_min, self.spin_wl_max):
            sp.setDecimals(wl_dec)
            sp.setRange(wl_min_d - wl_span, wl_max_d + wl_span)
        mid_wl = 0.5 * (wl_min_d + wl_max_d)
        self.spin_wl_min.setValue(mid_wl - 0.02 * wl_span)
        self.spin_wl_max.setValue(mid_wl + 0.02 * wl_span)
        h_wl.addWidget(self.spin_wl_min)
        h_wl.addWidget(QLabel("λ max:"))
        h_wl.addWidget(self.spin_wl_max)
        v_mode.addLayout(h_wl)

        self.chk_limit_time = QCheckBox("Restrict to delay range:")
        self.chk_limit_time.setChecked(False)
        h_tlim = QHBoxLayout()
        h_tlim.addSpacing(20)
        h_tlim.addWidget(self.chk_limit_time)
        self.spin_t_min = QDoubleSpinBox()
        self.spin_t_max = QDoubleSpinBox()
        for sp in (self.spin_t_min, self.spin_t_max):
            sp.setDecimals(t_dec)
            sp.setRange(t_min_d - t_span, t_max_d + t_span)
        self.spin_t_min.setValue(t_min_d)
        self.spin_t_max.setValue(t_max_d)
        h_tlim.addWidget(self.spin_t_min)
        h_tlim.addWidget(QLabel("to"))
        h_tlim.addWidget(self.spin_t_max)
        v_mode.addLayout(h_tlim)

        self.rb_box = QRadioButton("Interactive: Drag a Box Over the Noisy Peak on the Map")
        v_mode.addWidget(self.rb_box)

        layout.addWidget(gb_mode)

        # Replacement method
        h_fill = QHBoxLayout()
        h_fill.addWidget(QLabel("Replacement method:"))
        self.combo_fill = QComboBox()
        self.combo_fill.addItems(["Linear Interpolation (Smooth)", "Local Median", "Set to Zero"])
        h_fill.addWidget(self.combo_fill)
        layout.addLayout(h_fill)

        # Enable/disable controls based on mode
        self.rb_auto.toggled.connect(self._update_states)
        self.rb_band.toggled.connect(self._update_states)
        self.rb_box.toggled.connect(self._update_states)
        self.chk_limit_time.toggled.connect(self._update_states)

        # Buttons
        btn_row = QHBoxLayout()
        self.btn_apply = QPushButton("Apply")
        self.btn_apply.setStyleSheet("background-color: #10B981; color: white; font-weight: bold;")
        self.btn_apply.clicked.connect(self._on_apply)

        self.btn_restore = QPushButton("Restore Original Data")
        self.btn_restore.clicked.connect(self._on_restore)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)

        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_restore)
        btn_row.addWidget(self.btn_cancel)
        layout.addLayout(btn_row)

        self._update_states()

    def _update_states(self):
        is_auto = self.rb_auto.isChecked()
        is_band = self.rb_band.isChecked()
        is_box = self.rb_box.isChecked()

        self.spin_sigma.setEnabled(is_auto)
        self.combo_kernel.setEnabled(is_auto)
        self.spin_wl_min.setEnabled(is_band)
        self.spin_wl_max.setEnabled(is_band)
        self.chk_limit_time.setEnabled(is_band)
        self.spin_t_min.setEnabled(is_band and self.chk_limit_time.isChecked())
        self.spin_t_max.setEnabled(is_band and self.chk_limit_time.isChecked())

        self.btn_apply.setText("Select Region on Map" if is_box else "Apply")

    def _on_apply(self):
        self.action_result = 'select_box' if self.rb_box.isChecked() else 'apply'
        self.accept()

    def _on_restore(self):
        self.action_result = 'restore'
        self.accept()

    def get_config(self):
        fill_text = self.combo_fill.currentText()
        if "Zero" in fill_text:
            fill_method = 'zero'
        elif "Median" in fill_text:
            fill_method = 'median'
        else:
            fill_method = 'interpolate'

        kernel = int(self.combo_kernel.currentText().split('x')[0])

        if self.rb_auto.isChecked():
            return {
                'action': self.action_result,
                'mode': 'auto_spikes',
                'sigma': self.spin_sigma.value(),
                'kernel': kernel,
                'fill_method': fill_method,
            }
        elif self.rb_band.isChecked():
            cfg = {
                'action': self.action_result,
                'mode': 'band',
                'wl_min': self.spin_wl_min.value(),
                'wl_max': self.spin_wl_max.value(),
                'fill_method': fill_method,
                'kernel': kernel,
            }
            if self.chk_limit_time.isChecked():
                cfg['t_min'] = self.spin_t_min.value()
                cfg['t_max'] = self.spin_t_max.value()
            return cfg
        else:
            return {
                'action': self.action_result,
                'mode': 'box',
                'fill_method': fill_method,
                'kernel': kernel,
            }


class AutoChirpDialog(QDialog):
    """Configuration dialog for robust Auto-Chirp t0 detection in FLUPS and TAS."""

    def __init__(self, td, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Auto-Chirp Detection Settings")
        self.setMinimumWidth(400)
        self.td = np.asarray(td, dtype=float)

        t_min_d = float(np.min(self.td))
        t_max_d = float(np.max(self.td))
        t_span = max(t_max_d - t_min_d, 1e-12)
        t_dec = 6 if t_span < 1.0 else (3 if t_span < 100.0 else 2)

        layout = QVBoxLayout(self)

        lbl_info = QLabel(
            "Automatically detects the rising edge (t₀) across wavelengths, "
            "rejects noisy outliers, and fits a smooth physical dispersion curve."
        )
        lbl_info.setWordWrap(True)
        layout.addWidget(lbl_info)

        form = QFormLayout()

        # Detection method
        self.combo_method = QComboBox()
        self.combo_method.addItems([
            "Max Rising Derivative |dΔA/dt| (Recommended)",
            "Half-Maximum Rising Edge (50% of |peak|)",
            "Signal Peak Max |ΔA| (Coherent Artifact / Raman)",
        ])
        self.combo_method.setToolTip(
            "Max Rising Derivative finds the exact center of a Gaussian IRF rising edge "
            "and is immune to slow solvation grow-in or negative bleach signs."
        )
        form.addRow("Detection method:", self.combo_method)

        # Delay search window
        self.chk_auto_win = QCheckBox("Auto-focus delay window around t₀")
        self.chk_auto_win.setChecked(True)
        form.addRow(self.chk_auto_win)

        h_win = QHBoxLayout()
        self.spin_tmin = QDoubleSpinBox()
        self.spin_tmax = QDoubleSpinBox()
        for sp in (self.spin_tmin, self.spin_tmax):
            sp.setDecimals(t_dec)
            sp.setRange(t_min_d - t_span, t_max_d + t_span)
        default_lo = max(t_min_d, -3.0) if t_min_d < 0 else t_min_d
        default_hi = min(t_max_d, 3.0) if t_max_d > 3.0 else t_max_d
        if default_lo >= default_hi:
            default_lo, default_hi = t_min_d, t_min_d + 0.1 * t_span
        self.spin_tmin.setValue(default_lo)
        self.spin_tmax.setValue(default_hi)
        h_win.addWidget(self.spin_tmin)
        h_win.addWidget(QLabel("to"))
        h_win.addWidget(self.spin_tmax)
        form.addRow("Delay window:", h_win)

        # Intensity threshold (%)
        self.spin_thresh = QDoubleSpinBox()
        self.spin_thresh.setRange(1.0, 90.0)
        self.spin_thresh.setDecimals(1)
        self.spin_thresh.setValue(15.0)
        self.spin_thresh.setSuffix(" %")
        self.spin_thresh.setToolTip("Ignore weak spectral channels below this % of peak |ΔA| inside the window.")
        form.addRow("Min signal threshold:", self.spin_thresh)

        # Outlier rejection sigma
        self.spin_outlier = QDoubleSpinBox()
        self.spin_outlier.setRange(0.0, 10.0)
        self.spin_outlier.setDecimals(1)
        self.spin_outlier.setValue(2.5)
        self.spin_outlier.setSuffix(" σ")
        self.spin_outlier.setToolTip("Automatically reject scattered outlier points beyond N*MAD from the dispersion curve (0 = off).")
        form.addRow("Outlier rejection:", self.spin_outlier)

        # Spectral smoothing
        self.spin_smooth = QDoubleSpinBox()
        self.spin_smooth.setRange(0.0, 10.0)
        self.spin_smooth.setDecimals(1)
        self.spin_smooth.setValue(1.5)
        self.spin_smooth.setToolTip("Gaussian smoothing across neighboring wavelengths to suppress noise before finding t₀.")
        form.addRow("Spectral smoothing:", self.spin_smooth)

        # Max points
        self.spin_maxpts = QSpinBox()
        self.spin_maxpts.setRange(5, 200)
        self.spin_maxpts.setValue(35)
        self.spin_maxpts.setToolTip("Maximum number of cleanly spaced t₀ calibration points to keep.")
        form.addRow("Max calibration points:", self.spin_maxpts)

        layout.addLayout(form)

        # Toggle delay window spinboxes
        def _toggle_win(checked):
            self.spin_tmin.setEnabled(not checked)
            self.spin_tmax.setEnabled(not checked)
        self.chk_auto_win.toggled.connect(_toggle_win)
        _toggle_win(True)

        # Buttons
        btn_row = QHBoxLayout()
        self.btn_ok = QPushButton("Detect t₀ Points")
        self.btn_ok.setStyleSheet("background-color: #10B981; color: white; font-weight: bold;")
        self.btn_ok.clicked.connect(self.accept)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)

        btn_row.addWidget(self.btn_ok)
        btn_row.addWidget(self.btn_cancel)
        layout.addLayout(btn_row)

    def get_config(self):
        idx = self.combo_method.currentIndex()
        method = 'derivative' if idx == 0 else ('half_max' if idx == 1 else 'peak')
        return {
            'method': method,
            't_min': None if self.chk_auto_win.isChecked() else self.spin_tmin.value(),
            't_max': None if self.chk_auto_win.isChecked() else self.spin_tmax.value(),
            'threshold_pct': self.spin_thresh.value(),
            'outlier_sigma': self.spin_outlier.value(),
            'smooth_wl': self.spin_smooth.value(),
            'max_points': self.spin_maxpts.value(),
        }
