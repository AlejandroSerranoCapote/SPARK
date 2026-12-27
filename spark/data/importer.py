import os
import sys
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem, 
                             QFileDialog, QMessageBox, QDialog, QLabel, QTableWidgetSelectionRange)
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtCore import Qt

class DataImporterDialog(QDialog):
    """
    Origin/Igor style window for manual data importation.

    Displays raw data in a spreadsheet allowing the user to manually assign
    Wavelengths (WL), Time Delays (TD), and the Z data matrix. Includes
    smart validation and auto-detect features.

    Parameters
    ----------
    raw_matrix : array_like
        The raw 2D data loaded from the file.
    parent : QWidget, optional
        The parent widget of this dialog. Defaults to None.

    Attributes
    ----------
    WL : ndarray
        1D array containing the wavelength axis.
    TD : ndarray
        1D array containing the time delay axis.
    data_c : ndarray
        2D array containing the main spectroscopy data matrix.
    """
    def __init__(self, raw_matrix, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Manual Data Importer")
        self.resize(950, 650)
        
        self.raw_matrix = np.array(raw_matrix)
        self.WL = None
        self.TD = None
        self.data_c = None
        
        self.initUI()
        self.populate_table()
        self.update_validation()

    def initUI(self):
        """Initializes the User Interface layout and widgets."""
        layout = QVBoxLayout(self)
        
        # --- 4. Softer Error Message ---
        lbl = QLabel("<b>We couldn't automatically read this file structure.</b><br>"
                     "Please map your data below or try the Auto-Detect feature.")
        lbl.setFont(QFont("Arial", 10))
        layout.addWidget(lbl)
        
        # --- Top Buttons (Auto-Detect & Reset) ---
        h_top_btns = QHBoxLayout()
        
        self.btn_auto = QPushButton("Auto-Detect Standard Layout (Row 0: TD, Col 0: WL)")
        self.btn_auto.setStyleSheet("background-color: #607D8B; color: white; font-weight: bold; padding: 6px;")
        self.btn_auto.clicked.connect(self.auto_detect_layout)
        h_top_btns.addWidget(self.btn_auto)

        self.btn_reset = QPushButton("Clear / Reset All")
        self.btn_reset.setStyleSheet("background-color: #E53935; color: white; font-weight: bold; padding: 6px;")
        self.btn_reset.clicked.connect(self.reset_assignments)
        h_top_btns.addWidget(self.btn_reset)
        
        layout.addLayout(h_top_btns)
        # --- Assignment Buttons ---
        h_btns = QHBoxLayout()
        
        self.btn_wl = QPushButton("1. Assign selection as WL (X)")
        self.btn_wl.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 6px;")
        self.btn_wl.clicked.connect(lambda: self.assign_selection('WL', QColor("#C8E6C9")))
        
        self.btn_td = QPushButton("2. Assign selection as TD (Y)")
        self.btn_td.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; padding: 6px;")
        self.btn_td.clicked.connect(lambda: self.assign_selection('TD', QColor("#BBDEFB")))
        
        self.btn_data = QPushButton("3. Assign selection as 2D Matrix")
        self.btn_data.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold; padding: 6px;")
        self.btn_data.clicked.connect(lambda: self.assign_selection('DATA', QColor("#FFE0B2")))
        
        h_btns.addWidget(self.btn_wl)
        h_btns.addWidget(self.btn_td)
        h_btns.addWidget(self.btn_data)
        layout.addLayout(h_btns)
        
        # --- 1. Real-time Status Panel ---
        h_status = QHBoxLayout()
        self.lbl_status_wl = QLabel("WL: Not assigned")
        self.lbl_status_td = QLabel("TD: Not assigned")
        self.lbl_status_data = QLabel("Data: Not assigned")
        
        # Style status labels
        status_style = "color: #555555; font-weight: bold;"
        self.lbl_status_wl.setStyleSheet(status_style)
        self.lbl_status_td.setStyleSheet(status_style)
        self.lbl_status_data.setStyleSheet(status_style)
        self.lbl_status_wl.setAlignment(Qt.AlignCenter)
        self.lbl_status_td.setAlignment(Qt.AlignCenter)
        self.lbl_status_data.setAlignment(Qt.AlignCenter)
        
        h_status.addWidget(self.lbl_status_wl)
        h_status.addWidget(self.lbl_status_td)
        h_status.addWidget(self.lbl_status_data)
        layout.addLayout(h_status)
        
        # --- The Spreadsheet ---
        self.table = QTableWidget()
        layout.addWidget(self.table)
        
        # --- 2. Smart Validation (Confirm Button) ---
        self.btn_confirm = QPushButton("Please assign all axes")
        self.btn_confirm.setEnabled(False) # Starts disabled
        self.btn_confirm.clicked.connect(self.check_and_accept)
        layout.addWidget(self.btn_confirm)
        
    def reset_assignments(self):
        """Clears all variable assignments and resets cell backgrounds to white."""
        self.WL = None
        self.TD = None
        self.data_c = None
        
        rows = self.table.rowCount()
        cols = self.table.columnCount()
        
        # Repaint all cells white
        for i in range(rows):
            for j in range(cols):
                self.table.item(i, j).setBackground(QColor(Qt.white))
                
        self.table.clearSelection()
        
        # Update the UI validation to lock the confirm button again
        self.update_validation()
        
    def populate_table(self):
        """Populates the QTableWidget with the loaded raw matrix data."""
        rows, cols = self.raw_matrix.shape
        self.table.setRowCount(rows)
        self.table.setColumnCount(cols)
        
        for i in range(rows):
            for j in range(cols):
                val = str(self.raw_matrix[i, j])
                item = QTableWidgetItem(val)
                item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled) # Read-only
                self.table.setItem(i, j, item)

    def auto_detect_layout(self):
        """
        Automatically detects data layout assuming a standard format.
        
        Assigns Column 0 to WL, Row 0 to TD, and the rest to the data matrix,
        stopping at non-numeric metadata boundaries.
        """
        rows = self.table.rowCount()
        cols = self.table.columnCount()
        
        if rows < 2 or cols < 2:
            QMessageBox.warning(self, "Warning", "Matrix is too small for auto-detection.")
            return

        # Helper function to check if a value is a valid number
        def is_numeric(val):
            try:
                float(str(val).replace(',', '.').strip())
                return True
            except (ValueError, TypeError):
                return False

        # 1. Scan for the real boundary of the data (ignore text footers)
        last_row = rows - 1
        for i in range(1, rows):
            if not is_numeric(self.raw_matrix[i, 0]):
                last_row = i - 1
                break
                
        # 2. Scan for the real boundary of the columns (ignore text on the right)
        last_col = cols - 1
        for j in range(1, cols):
            if not is_numeric(self.raw_matrix[0, j]):
                last_col = j - 1
                break

        if last_row < 1 or last_col < 1:
            QMessageBox.warning(self, "Auto-Detect Failed", "Could not detect a valid numeric structure starting at cell (1,1).")
            return

        try:
            # Clear previous colors
            for i in range(rows):
                for j in range(cols):
                    self.table.item(i, j).setBackground(QColor(Qt.white))
            
            # WL: Column 0, from row 1 to last_row
            self.table.clearSelection()
            self.table.setRangeSelected(QTableWidgetSelectionRange(1, 0, last_row, 0), True)
            self.assign_selection('WL', QColor("#C8E6C9"), show_errors=False)
            
            # TD: Row 0, from col 1 to last_col
            self.table.clearSelection()
            self.table.setRangeSelected(QTableWidgetSelectionRange(0, 1, 0, last_col), True)
            self.assign_selection('TD', QColor("#BBDEFB"), show_errors=False)
            
            # DATA: From row 1, col 1 to last_row, last_col
            self.table.clearSelection()
            self.table.setRangeSelected(QTableWidgetSelectionRange(1, 1, last_row, last_col), True)
            self.assign_selection('DATA', QColor("#FFE0B2"), show_errors=False)
            
            self.table.clearSelection()
        except Exception as e:
            QMessageBox.warning(self, "Auto-Detect Failed", f"Could not apply layout: {e}")

    def assign_selection(self, role, color, show_errors=True):
        """
        Captures selected indices, extracts data, and colors cells based on role.

        Parameters
        ----------
        role : str
            The role of the selected data ('WL', 'TD', or 'DATA').
        color : QColor
            The color to apply to the selected cells.
        show_errors : bool, optional
            Whether to display error dialogs if extraction fails. Defaults to True.
        """
        ranges = self.table.selectedRanges()
        if not ranges:
            if show_errors:
                QMessageBox.warning(self, "Warning", "You haven't selected any cells.")
            return
            
        r = ranges[0]
        row_start, row_end = r.topRow(), r.bottomRow()
        col_start, col_end = r.leftColumn(), r.rightColumn()
        
        try:
            raw_selection = self.raw_matrix[row_start:row_end+1, col_start:col_end+1]
            flat_selection = raw_selection.flatten()
            clean_strings = [str(x).replace(',', '.').strip() for x in flat_selection]
            clean_numbers = pd.to_numeric(clean_strings, errors='coerce')
            clean_numbers = np.nan_to_num(clean_numbers, nan=0.0)
            selection = clean_numbers.reshape(raw_selection.shape)
            
            if role == 'WL':
                self.WL = selection.flatten()
            elif role == 'TD':
                self.TD = selection.flatten()
            elif role == 'DATA':
                self.data_c = selection
                
            for i in range(row_start, row_end + 1):
                for j in range(col_start, col_end + 1):
                    self.table.item(i, j).setBackground(color)
                    
            # Call validation to update status and unlock confirm button
            self.update_validation()
            
        except Exception as e:
            if show_errors:
                QMessageBox.critical(self, "Fatal Error", f"Unexpected error processing data:\n{e}")

    def update_validation(self):
        """
        Updates status labels and toggles confirm button based on dimension matching.
        """
        wl_ok = self.WL is not None
        td_ok = self.TD is not None
        data_ok = self.data_c is not None

        # Update Status Labels
        if wl_ok:
            self.lbl_status_wl.setText(f"WL: [OK] {len(self.WL)} points")
            self.lbl_status_wl.setStyleSheet("color: #4CAF50; font-weight: bold;")
        else:
            self.lbl_status_wl.setText("WL: Not assigned")
            self.lbl_status_wl.setStyleSheet("color: #555555; font-weight: bold;")

        if td_ok:
            self.lbl_status_td.setText(f"TD: [OK] {len(self.TD)} points")
            self.lbl_status_td.setStyleSheet("color: #2196F3; font-weight: bold;")
        else:
            self.lbl_status_td.setText("TD: Not assigned")
            self.lbl_status_td.setStyleSheet("color: #555555; font-weight: bold;")

        if data_ok:
            self.lbl_status_data.setText(f"Data: [OK] {self.data_c.shape[0]} x {self.data_c.shape[1]}")
            self.lbl_status_data.setStyleSheet("color: #FF9800; font-weight: bold;")
        else:
            self.lbl_status_data.setText("Data: Not assigned")
            self.lbl_status_data.setStyleSheet("color: #555555; font-weight: bold;")

        # Validate Dimensions
        all_assigned = wl_ok and td_ok and data_ok
        is_valid = False

        if all_assigned:
            shape = self.data_c.shape
            len_wl = len(self.WL)
            len_td = len(self.TD)
            
            # Check if dimensions match (either standard or transposed)
            if (shape[0] == len_wl and shape[1] == len_td) or (shape[0] == len_td and shape[1] == len_wl):
                is_valid = True

        # Update Button State
        self.btn_confirm.setEnabled(is_valid)
        
        if is_valid:
            self.btn_confirm.setText("Dimensions matched. Confirm and Import")
            self.btn_confirm.setStyleSheet("background-color: #333333; color: white; height: 40px; font-weight: bold; font-size: 11pt;")
        else:
            if all_assigned:
                self.btn_confirm.setText("Error: Dimension mismatch between axes and matrix")
                self.btn_confirm.setStyleSheet("background-color: #F44336; color: white; height: 40px; font-weight: bold;")
            else:
                self.btn_confirm.setText("Please assign all axes to continue")
                self.btn_confirm.setStyleSheet("background-color: #9E9E9E; color: white; height: 40px;")

    def check_and_accept(self):
        """Final verification before closing and returning the parsed data."""
        if self.btn_confirm.isEnabled():
            if (self.data_c.shape[0] == len(self.TD) and 
                self.data_c.shape[1] == len(self.WL) and 
                len(self.WL) != len(self.TD)):
                self.data_c = self.data_c.T.copy()
            self.accept()

def read_ufs_file(path):
    """
    Reads an Ultrafast Systems binary `.ufs` file (Version2 / Version1).

    Returns
    -------
    tuple
        (data, WL, TD, metadata) where `data` has shape (len(WL), len(TD)) and
        `metadata` is a dict containing version, axis labels/units, and file comments.
    """
    import struct

    def _read_str(f):
        raw_len = f.read(4)
        if len(raw_len) < 4:
            return ""
        n = struct.unpack('>i', raw_len)[0]
        if n <= 0:
            return ""
        return f.read(n).decode('utf-8', errors='replace')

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
        # Version2 includes a 4-byte data-type flag (0 = float64, 1 = float32) before (n_rows, n_cols)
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
        data = raw_data.reshape((n_rows, n_cols)).astype(float).copy()
        meta_text = _read_str(f).replace('\r', '\n').strip()

    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    # Ensure output is always oriented as (WL, TD)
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

    # Normalize unit strings to SPARK conventions
    unit_map_wl = {'nm': 'nm', 'ev': 'eV', 'cm-1': 'cm⁻¹', 'cm^-1': 'cm⁻¹', 'cm⁻¹': 'cm⁻¹'}
    unit_map_t = {'fs': 'fs', 'ps': 'ps', 'ns': 'ns', 'us': 'µs', 'µs': 'µs', 's': 's'}

    metadata = {
        'version': version,
        'wl_unit': unit_map_wl.get(wl_unit.strip().lower(), 'nm'),
        'time_unit': unit_map_t.get(time_unit.strip().lower(), 'ps'),
        'data_label': data_label,
        'comments': meta_text,
    }
    return data, WL, TD, metadata


# ==========================================
# UNIVERSAL LOADER LOGIC
# ==========================================
def load_universal_file(filepath, parent_window=None):
    """
    Attempts to read a spectroscopy file automatically.

    Supports Ultrafast Systems (.ufs), NumPy (.npy), and delimited text (.csv, .txt, .dat).
    If automatic parsing fails or format is unknown, launches a spreadsheet GUI
    for manual data assignment.
    """
    try:
        lower_path = filepath.lower()
        # 0. IF IT IS A .UFS (Ultrafast Systems binary)
        if lower_path.endswith('.ufs'):
            data_c, WL, TD, _ = read_ufs_file(filepath)
            return data_c, WL, TD

        # 1. IF IT IS A .NPY
        if lower_path.endswith('.npy'):
            data = np.load(filepath, allow_pickle=True)
            if data.ndim == 0:
                data_dict = data.item()
                if all(k in data_dict for k in ('data_c', 'WL', 'TD')):
                    return data_dict['data_c'], data_dict['WL'], data_dict['TD']
            
            raw_matrix = np.array(data)

        # 2. IF IT IS TEXT (.txt, .csv, .dat)
        else:
            df = pd.read_csv(filepath, sep=None, header=None, engine='python')
            raw_matrix = df.fillna(0).values

    except Exception as e:
        print(f"Automatic reading failed: {e}")
        QMessageBox.critical(parent_window, "Fatal read error", f"Could not read the file at all.\nDetail: {e}")
        return None, None, None

    # 3. PLAN B: OPEN SPREADSHEET
    dialog = DataImporterDialog(raw_matrix, parent_window)
    if dialog.exec_() == QDialog.Accepted:
        return dialog.data_c, dialog.WL, dialog.TD
    else:
        return None, None, None


# ==========================================
# TEST WINDOW (MAIN)
# ==========================================
class MainWindow(QMainWindow):
    """Test GUI window to verify universal loader functionality."""
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Universal Reader Test")
        self.resize(400, 200)
        
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        self.lbl = QLabel("Load a file (.npy, .txt, .csv, .dat)")
        self.btn_load = QPushButton("Load File")
        self.btn_load.clicked.connect(self.open_file)
        
        layout.addWidget(self.lbl)
        layout.addWidget(self.btn_load)
        self.setCentralWidget(widget)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open data file", "", "All files (*.*)")
        if not path: return
        
        data_c, WL, TD = load_universal_file(path, parent_window=self)
        
        if data_c is not None:
            self.lbl.setText(f"Success!\nMatrix: {data_c.shape}\nWL: {len(WL)} pts\nTD: {len(TD)} pts")
            print("Z Matrix:\n", data_c)
        else:
            self.lbl.setText("Import canceled.")

def read_csv_file(path):
    """
    Reads and cleans data from a single CSV file.

    Assumes the first column contains Wavelengths (WL) and the headers of the 
    subsequent columns represent Time Delays (TD).
    
    Parameters
    ----------
    path : str
        The file path to the CSV file.

    Returns
    -------
    tuple
        (WL, TD, data) where:
        - WL is a 1D ndarray of Wavelengths.
        - TD is a 1D ndarray of Time Delays.
        - data is a 2D ndarray representing the main matrix (n_wl, n_td).
    """
    df = pd.read_csv(path)
    
    # Extract Wavelengths (WL) from the first column, coercing errors to NaN
    WL_raw = pd.to_numeric(df.iloc[:, 0], errors='coerce')
    valid_rows = WL_raw.notna()
    WL = WL_raw[valid_rows].to_numpy()
    
    TD = []
    valid_cols = []
    
    # Extract Time Delays (TD) from the column headers
    for col in df.columns[1:]:
        try:
            TD.append(float(col))
            valid_cols.append(col)
        except Exception:
            continue
            
    TD = np.array(TD)
    
    # Extract the main data matrix, fill NaNs with 0, and convert to numpy array
    data = df.loc[valid_rows, valid_cols].apply(pd.to_numeric, errors='coerce').fillna(0).to_numpy()

    return WL, TD, data


def load_from_paths(data_path, wl_path, td_path):
    """
    Loads data from three separate files (data, wavelengths, time delays).
    
    Automatically detects matrix orientation and transposes if necessary to match 
    axes dimensions. Pads or truncates if dimensions strictly mismatch.
    
    Parameters
    ----------
    data_path : str
        Path to the 2D data matrix file.
    wl_path : str
        Path to the 1D wavelength array file.
    td_path : str
        Path to the 1D time delay array file.

    Returns
    -------
    tuple
        (data_arr, wl, td) where:
        - data_arr is a 2D ndarray shape (n_wl, n_td).
        - wl is a 1D ndarray of Wavelengths.
        - td is a 1D ndarray of Time Delays.
    """
    # ---- Load files ----
    # 1. Cargar la matriz de datos principal
    try:
        # Intentamos primero separador por comas (para el formato FLUPS)
        data = np.loadtxt(data_path, delimiter=',')
    except ValueError:
        try:
            # Fallback a loadtxt normal (espacios/tabulaciones)
            data = np.loadtxt(data_path)
        except Exception:
            # Fallback final con pandas por si es un formato extraño
            df = pd.read_csv(data_path, header=None, sep=None, engine='python')
            data = df.values

    # 2. Cargar longitudes de onda (con protección para cabeceras de texto)
    try:
        wl = np.loadtxt(wl_path)
    except ValueError:
        # Si da ValueError, es probable que la primera línea sea texto (como "OR1_CORR_WL")
        wl = np.loadtxt(wl_path, skiprows=1)
        
    # 3. Cargar tiempos (con protección para cabeceras de texto)
    try:
        td = np.loadtxt(td_path)
    except ValueError:
        # Si da ValueError, saltamos la cabecera (como "OR1_CORR_TD")
        td = np.loadtxt(td_path, skiprows=1)
    
    # Replace NaNs with 0 to prevent downstream calculation errors
    data = np.nan_to_num(data, nan=0.0)
    wl = np.nan_to_num(wl, nan=0.0)
    td = np.nan_to_num(td, nan=0.0)
    
    # ---- Detect Matrix Orientation ----
    nwl, ntd = wl.size, td.size
    
    if data.shape == (nwl, ntd):
        data_arr = data.copy()
    elif data.shape == (ntd, nwl):
        data_arr = data.T.copy()
    else:
        # Attempt reshaping if the total number of elements matches (FLUPS exporta la matriz aplanada)
        if data.size == nwl * ntd:
            data_arr = data.reshape((nwl, ntd))
        else:
            # Pad with zeros or truncate if dimensions are completely off
            data_arr = np.zeros((nwl, ntd))
            r = min(data.shape[0], nwl)
            c = min(data.shape[1], ntd)
            
            # Ajuste de seguridad: si data es plana (1D) y no cuadran tamaños, no podemos hacer slicing 2D
            if data.ndim == 1:
                print(f"Warning: data is 1D ({data.size} elements) but does not match n_wl * n_td ({nwl * ntd}).")
                max_elements = min(data.size, nwl * ntd)
                data_arr.flat[:max_elements] = data[:max_elements]
            else:
                data_arr[:r, :c] = data[:r, :c]
            print(f"Warning: data shape {data.shape} does not match (n_wl, n_td). Padded/truncated to {(nwl, ntd)}.")
    
    return data_arr, wl, td

def load_data(auto_path=None, data_path=None, wl_path=None, td_path=None):
    """
    Master function to load dataset from either a single CSV or three separate files.
    
    Parameters
    ----------
    auto_path : str, optional
        Path to a single CSV containing WL, TD, and data.
    data_path : str, optional
        Path to the 2D data matrix file.
    wl_path : str, optional
        Path to the 1D wavelength array file.
    td_path : str, optional
        Path to the 1D time delay array file.

    Returns
    -------
    tuple
        (data, WL, TD) representing the 2D data matrix, and 1D axis arrays.

    Raises
    ------
    ValueError
        If no valid files are provided or reading fails completely.
    """
    import os

    # Attempt to load from a single combined UFS or CSV first
    if auto_path is not None and os.path.isfile(auto_path):
        if auto_path.lower().endswith('.ufs'):
            data, WL, TD, _ = read_ufs_file(auto_path)
            return data, WL, TD
        try:
            WL, TD, data = read_csv_file(auto_path)
            return data, WL, TD
        except Exception:
            pass  # Fallback to the three-file method if single CSV parsing fails

    # Attempt to load from three separate files
    if data_path and wl_path and td_path:
        data, WL, TD = load_from_paths(data_path, wl_path, td_path)
        return data, WL, TD

    raise ValueError("No valid files provided, or files could not be read.")

def load_npy(parent=None, normalize_per_wl=True):
    """
    Opens a GUI dialog to load a pre-treated data file (.npy format).
    
    Parameters
    ----------
    parent : QWidget, optional
        The parent widget for the file dialog. Defaults to None.
    normalize_per_wl : bool, optional
        (Currently unused) Flag to indicate normalization per wavelength.

    Returns
    -------
    tuple
        (data_c, TD, WL, base_dir) where:
        - data_c is a 2D ndarray of the data matrix.
        - TD is a 1D ndarray of time delays.
        - WL is a 1D ndarray of wavelengths.
        - base_dir is a string of the selected file's directory.

    Raises
    ------
    ValueError
        If the user cancels the file selection dialogue.
    """
    file_path, _ = QFileDialog.getOpenFileName(parent, "Select treated data file", "", "NumPy files (*.npy)")
    if not file_path:
        raise ValueError("No file selected")
    
    data = np.load(file_path, allow_pickle=True).item()
    data_c = data['data_c'].astype(float) 
    
    WL = data['WL'].flatten()
    TD = data['TD'].flatten()
    base_dir = os.path.dirname(file_path)
    
    return data_c, TD, WL, base_dir

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = MainWindow()
    ex.show()
    sys.exit(app.exec_())