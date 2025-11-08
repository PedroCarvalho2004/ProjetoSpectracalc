# Merged Code - Spectrometer & LED Control & R Calculation & CIE XYZ

import sys
import numpy as np
import os
import io
from datetime import datetime
import time # For delays if needed
import csv # Import the csv module
import traceback # For detailed error printing

# --- PyQt5 Imports ---
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QMessageBox, QComboBox, QSpinBox,
    QSlider, QGroupBox, QDoubleSpinBox, QLineEdit, QTabWidget, QTextEdit
)
from PyQt5.QtCore import QTimer, Qt, QMetaObject, pyqtSignal
from PyQt5.QtGui import QIcon # Import QIcon for setting the window icon

# --- Hardware Imports ---
import seabreeze.spectrometers as sb
import serial
import serial.tools.list_ports

# --- Plotting Imports ---
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
# Using Matplotlib instead of pyqtgraph for consistency

# === Helper Functions ===

# Modified load_spectrum_data to accept skip_header and delimiter arguments
def load_spectrum_data(filepath, skip_header_rows=0, manual_delimiter=None):
    """
    Loads spectrum data from a two-column text file (e.g., CSV, TXT).
    Assumes the file has columns: Wavelength, Value.
    Skips a specified number of header rows and then reads data rows,
    filtering for rows with exactly two columns that can be converted to float.
    Handles comma decimal separators by replacing them with dots before conversion.
    Provides detailed console output for problematic lines.

    Args:
        filepath (str): The path to the data file.
        skip_header_rows (int): The number of header rows to skip at the beginning of the file.
        manual_delimiter (str, optional): A specific delimiter character to use.
                                           If None, attempts to sniff the delimiter.

    Returns: tuple (wavelengths, values) or (None, None) on failure.
    """
    print(f"Attempting to load data from: {filepath} (skipping {skip_header_rows} rows)")
    delimiter = ',' # Default delimiter
    data_rows = []
    problematic_lines = [] # To store info about lines that couldn't be parsed

    try:
        with open(filepath, 'r', newline='', encoding='utf-8') as f:
            # Determine the delimiter: use manual if provided, otherwise try to sniff
            if manual_delimiter is not None and manual_delimiter != "":
                delimiter = manual_delimiter
                print(f"Using manual delimiter: '{delimiter}'")
            else:
                try:
                    # Read a sample to sniff
                    sample = f.read(2048)
                    dialect = csv.Sniffer().sniff(sample)
                    delimiter = dialect.delimiter
                    f.seek(0) # Go back to the start
                    print(f"Detected delimiter: '{delimiter}')")
                except csv.Error:
                    print("Could not sniff CSV dialect, assuming comma delimiter.")
                    delimiter = ','
                    f.seek(0) # Go back to the start

            # Skip the specified number of header rows
            for _ in range(skip_header_rows):
                try:
                    next(f) # Read and discard the line
                except StopIteration:
                    print(f"Warning: Reached end of file while skipping {skip_header_rows} header rows.")
                    break # Stop if file ends before skipping all headers


            # Read the remaining lines and filter for valid data rows
            reader = csv.reader(f, delimiter=delimiter)
            line_num_after_skip = skip_header_rows + 1 # Keep track of original line numbers for error reporting
            for row in reader:
                # Use strip() on each element to remove leading/trailing whitespace
                cleaned_row = [col.strip() for col in row]

                if len(cleaned_row) == 2: # Check if the row has exactly two columns after stripping
                    try:
                        # Replace comma decimal separator with dot before converting to float
                        wavelength_str = cleaned_row[0].replace(',', '.')
                        value_str = cleaned_row[1].replace(',', '.')

                        # Try to convert both columns to float
                        wavelength = float(wavelength_str)
                        value = float(value_str)
                        data_rows.append([wavelength, value])
                    except (ValueError, TypeError):
                        # If conversion fails, it's not a valid data row, store info and skip
                        problem_info = f"Line #{line_num_after_skip} (Conversion Error): Content '{row}'"
                        # print(f"Skipping invalid data row: {problem_info}") # Comment out for less verbose output
                        problematic_lines.append(problem_info)
                elif row and any(col.strip() for col in row): # If row is not empty/whitespace but doesn't have 2 columns
                     problem_info = f"Line #{line_num_after_skip} (Incorrect Columns): Content '{row}' (got {len(cleaned_row)} instead of 2)"
                     # print(f"Skipping row: {problem_info}") # Comment out for less verbose output
                     problematic_lines.append(problem_info)
                # else: # Skip entirely empty rows silently

                line_num_after_skip += 1 # Increment line number counter

        if not data_rows:
            error_message = f"Failed to load data from '{os.path.basename(filepath)}'.\nError: No valid numeric data rows with 2 columns found after skipping {skip_header_rows} header rows."
            if problematic_lines:
                 error_message += "\n\nProblematic lines encountered (first 10):"
                 # Add up to the first 10 problematic lines to the error message
                 for i, problem in enumerate(problematic_lines[:10]):
                      error_message += f"\n- {problem}"
                 if len(problematic_lines) > 10:
                      error_message += f"\n... and {len(problematic_lines) - 10} more issues. Check console for full list."
            else:
                 error_message += "\nNo data rows found at all."


            print(f"Error: {error_message}")
            QMessageBox.critical(None, "Loading Error", error_message)
            return None, None

        # Convert the collected data rows to a NumPy array
        data = np.array(data_rows)

        wavelengths = data[:, 0] # First column is wavelengths
        values = data[:, 1]     # Second column is values

        # Ensure data is sorted by wavelength
        sort_indices = np.argsort(wavelengths)
        return wavelengths[sort_indices], values[sort_indices]

    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        error_message = f"Failed to load data from '{os.path.basename(filepath)}'.\nError: {e}\nCheck file format, delimiter, and the number of header rows to skip."
        QMessageBox.critical(None, "Loading Error", error_message)
        return None, None

# New function to load CMF data (Wavelength, x_bar, y_bar, z_bar)
def load_cmf_data(filepath, skip_header_rows=0, manual_delimiter=None):
    """
    Loads CIE Color Matching Function data (Wavelength, x_bar, y_bar, z_bar).
    Assumes columns are in this order (0, 1, 2, 3).
    Handles comma decimal separators by replacing them with dots before conversion.
    """
    print(f"Attempting to load CMF data from: {filepath} (skipping {skip_header_rows} rows)")
    delimiter = ',' # Default delimiter
    data_rows = []
    problematic_lines = []

    try:
        with open(filepath, 'r', newline='', encoding='utf-8') as f:
            if manual_delimiter is not None and manual_delimiter != "":
                delimiter = manual_delimiter
                print(f"Using manual delimiter: '{delimiter}'")
            else:
                try:
                    # Read a sample to sniff
                    sample = f.read(2048)
                    dialect = csv.Sniffer().sniff(sample)
                    delimiter = dialect.delimiter
                    f.seek(0)
                    print(f"Detected delimiter: '{delimiter}'")
                except csv.Error:
                    print("Could not sniff CSV dialect, assuming comma delimiter.")
                    delimiter = ','
                    f.seek(0)

            for _ in range(skip_header_rows):
                try:
                    next(f)
                except StopIteration:
                    print(f"Warning: Reached end of file while skipping {skip_header_rows} header rows.")
                    break

            reader = csv.reader(f, delimiter=delimiter)
            line_num_after_skip = skip_header_rows + 1
            for row in reader:
                cleaned_row = [col.strip() for col in row]

                if not cleaned_row or not any(cleaned_row): # Skip empty or whitespace-only rows
                    line_num_after_skip += 1
                    continue

                # Check if the row has enough columns (at least 4 for Wavelength, x_bar, y_bar, z_bar)
                if len(cleaned_row) < 4:
                     problem_info = f"Line #{line_num_after_skip} (Not Enough Columns): Content '{row}' (expected at least 4)"
                     problematic_lines.append(problem_info)
                     line_num_after_skip += 1
                     continue

                # Try to convert the first 4 columns to float
                extracted_values = []
                valid_row = True
                for col_index in range(4): # Process columns 0, 1, 2, 3
                    try:
                        # Replace comma decimal separator with dot before converting to float
                        value_str = cleaned_row[col_index].replace(',', '.')
                        extracted_values.append(float(value_str))
                    except (ValueError, TypeError):
                        problem_info = f"Line #{line_num_after_skip} (Conversion Error in Col {col_index}): Content '{row}'"
                        problematic_lines.append(problem_info)
                        valid_row = False
                        break # Stop processing this row if any of the first 4 columns fail conversion

                if valid_row and extracted_values: # Only add if all conversions succeeded and not empty
                    data_rows.append(extracted_values)

                line_num_after_skip += 1

        if not data_rows:
            error_message = f"Failed to load CMF data from '{os.path.basename(filepath)}'.\nError: No valid numeric data rows with at least 4 columns found after skipping {skip_header_rows} header rows."
            if problematic_lines:
                 error_message += "\n\nProblematic lines encountered (first 10):"
                 for i, problem in enumerate(problematic_lines[:10]):
                      error_message += f"\n- {problem}"
                 if len(problematic_lines) > 10:
                      error_message += f"\n... and {len(problematic_lines) - 10} more issues. Check console for full list."
            else:
                 error_message += "\nNo data rows found at all."

            print(f"Error: {error_message}")
            QMessageBox.critical(None, "Loading Error", error_message)
            return None, None, None, None

        # Convert the collected data rows to a NumPy array
        data = np.array(data_rows)

        wavelengths = data[:, 0] # Column 0
        x_bar = data[:, 1]       # Column 1
        y_bar = data[:, 2]       # Column 2
        z_bar = data[:, 3]       # Column 3


        # Ensure data is sorted by wavelength
        sort_indices = np.argsort(wavelengths)
        return wavelengths[sort_indices], x_bar[sort_indices], y_bar[sort_indices], z_bar[sort_indices]

    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        error_message = f"Failed to load data from '{os.path.basename(filepath)}'.\nError: {e}\nCheck file format, delimiter, header rows, and column indices."
        QMessageBox.critical(None, "Loading Error", error_message)
        return None, None, None, None


def calculate_response_factor(non_cal_w, non_cal_counts, dark_counts, cal_power_w, cal_power_values, integration_time_s, start_w, end_w):
    """
    Calculates the spectrometer response factor R using interpolated values.
    R = (Interpolated_Non-calibrated - Interpolated_Dark) / (Interpolated_Calibrated_Power * Integration Time)
    Assumes non_cal_w and dark_w are the same. Interpolates onto a 1nm grid.

    Args:
        non_cal_w (np.ndarray): Wavelengths for non-calibrated and dark spectra.
        non_cal_counts (np.ndarray): Intensity counts from the non-calibrated spectrum.
        dark_counts (np.ndarray): Intensity counts from the dark spectrum.
        cal_power_w (np.ndarray): Wavelengths for the calibrated power file.
        cal_power_values (np.ndarray): Calibrated power values (W/nm).
        integration_time_s (float): Integration time (seconds) for non-cal/dark.
        start_w (float): Desired start wavelength for output R.
        end_w (float): Desired end wavelength for output R.

    Returns: tuple (response_wavelengths, response_R) or (None, None).
    (Implementation based on Code 2's logic)
    """
    print("Starting Response Factor Calculation...")
    # --- Input Validation ---
    if not (non_cal_w is not None and non_cal_counts is not None and dark_counts is not None and
            cal_power_w is not None and cal_power_values is not None):
        print("Error calc_R: One or more input arrays are None.")
        return None, None

    if not (len(non_cal_w) > 0 and len(non_cal_counts) > 0 and len(dark_counts) > 0 and
            len(cal_power_w) > 0 and len(cal_power_values) > 0):
        print("Error calc_R: Input data arrays must not be empty.")
        return None, None

    if len(non_cal_w) != len(non_cal_counts) or len(non_cal_w) != len(dark_counts):
        print("Error calc_R: Non-calibrated and Dark counts array sizes do not match wavelength array size.")
        return None, None

    if len(cal_power_w) != len(cal_power_values):
        print("Error calc_R: Calibrated Power values array size does not match its wavelength array size.")
        return None, None

    if integration_time_s <= 0:
        print("Error calc_R: Integration time must be positive.")
        return None, None

    if start_w >= end_w:
        print("Error calc_R: Start wavelength must be less than End wavelength.")
        return None, None

    # --- Determine Target Wavelengths (1nm step within overlapping range) ---
    try:
        overall_min_w = max(non_cal_w.min(), cal_power_w.min())
        overall_max_w = min(non_cal_w.max(), cal_power_w.max())

        final_start_w = max(overall_min_w, start_w)
        final_end_w = min(overall_max_w, end_w)

        if final_start_w >= final_end_w:
            print(f"Error calc_R: Specified range ({start_w}-{end_w} nm) has no overlap with data range ({overall_min_w:.2f}-{overall_max_w:.2f} nm).")
            return None, None

        # Add epsilon to include endpoint if it falls exactly on a step
        target_w = np.arange(final_start_w, final_end_w + 1e-9, 1.0)

        if len(target_w) == 0:
            print(f"Error calc_R: No target wavelengths generated in range {final_start_w:.2f}-{final_end_w:.2f} nm.")
            return None, None

        print(f"Calculating R on target wavelengths from {target_w.min():.2f} to {target_w.max():.2f} nm ({len(target_w)} points).")

        # --- Interpolate Data onto Target Wavelengths ---
        # Ensure input wavelengths are sorted (should be done on load/acquisition)
        interpolated_non_cal_counts = np.interp(target_w, non_cal_w, non_cal_counts)
        interpolated_dark_counts = np.interp(target_w, non_cal_w, dark_counts) # Assumes dark uses same wavelengths
        interpolated_cal_power = np.interp(target_w, cal_power_w, cal_power_values)

        # --- Perform Calculation ---
        dark_subtracted_counts = np.maximum(interpolated_non_cal_counts - interpolated_dark_counts, 0)
        denominator = interpolated_cal_power * integration_time_s

        # Avoid division by zero or near-zero
        response_R = np.zeros_like(dark_subtracted_counts, dtype=float)
        valid_indices = np.abs(denominator) > 1e-12 # Adjust epsilon as needed
        response_R[valid_indices] = dark_subtracted_counts[valid_indices] / denominator[valid_indices]

        print("Response factor R calculation complete.")
        return target_w, response_R

    except Exception as e:
        print(f"Error during response factor calculation: {e}")
        traceback.print_exc()
        return None, None

# Helper function for CIELAB f(t) transformation
def cielab_f(t):
    """CIELAB f(t) transformation function."""
    delta = 6/29
    if t > delta**3:
        return t**(1/3)
    else:
        return (t / (3 * delta**2)) + (4/29)

# Helper function for sRGB gamma correction
def srgb_gamma_correction(c_linear):
    """Applies sRGB gamma correction to a linear color component (0-1 range)."""
    if c_linear <= 0.0031308:
        return 12.92 * c_linear
    else:
        return 1.055 * (c_linear**(1/2.4)) - 0.055

# === Main Application Class ===

class CombinedApp(QMainWindow):
    # Signal for updating status bar from other threads/methods if needed
    status_updated = pyqtSignal(str)

    def __init__(self):
        super().__init__()

        # --- Set Window Icon ---
        # Replace 'path/to/your/icon.png' with the actual path to your icon file.
        # The icon file should be in a format like .png, .ico, .svg, etc.
        # Use forward slashes (/) or raw strings (r'...') for paths on Windows
        try:
            # Example using forward slashes:
            self.setWindowIcon(QIcon('C:/Users/gabri/Downloads/logo.png')) # Assuming 'logo.png' is the icon file name

            # Example using a raw string (alternative):
            # self.setWindowIcon(QIcon(r'C:\Users\gabri\Downloads\logo.png')) # Assuming 'logo.png' is the icon file name

        except Exception as e:
            print(f"Warning: Could not set window icon. Make sure the path and filename are correct: {e}")
            # Application will still run without an icon


        # --- Data Storage ---
        self.wavelengths = None
        self.measured_spectrum_counts = None
        self.dark_spectrum_counts = None
        self.reference_spectrum_counts = None # Counts measured with reference lamp
        self.calibrated_power_wavelengths = None # Wavelengths from loaded W/nm file
        self.calibrated_power_values = None     # Values from loaded W/nm file

        self.last_measured_integration_time_ms = 100.0 # Store the time used for the measurement
        self.last_dark_integration_time_ms = 100.0
        self.last_reference_integration_time_ms = 100.0
        self._current_integration_time_us = 100000  # Default 100ms
        self.calculated_R_w = None
        self.calculated_R_values = None
        self.calculated_calibrated_w = None # Store wavelengths for calculated calibrated spectrum
        self.calculated_calibrated_power = None # Store values for calculated calibrated spectrum

        # Data Storage for CIE XYZ Calculation
        self.cmf_w = None # CMF Wavelengths
        self.cmf_x_bar = None # x_bar values
        self.cmf_y_bar = None # y_bar values
        self.cmf_z_bar = None # z_bar values

        # Data Storage for CIE input spectrum (if loaded from file)
        self.cie_input_w = None
        self.cie_input_power = None # Assuming loaded file is W/nm

        # Calculated Color Values
        self.calculated_X = None
        self.calculated_Y = None
        self.calculated_Z = None
        self.calculated_x = None # chromaticity x
        self.calculated_y = None # chromaticity y
        self.calculated_L = None # CIELAB L*
        self.calculated_a = None # CIELAB a*
        self.calculated_b = None # CIELAB b*
        self.calculated_R_srgb = None # sRGB R (0-255)
        self.calculated_G_srgb = None # sRGB G (0-255)
        self.calculated_B_srgb = None # sRGB B (0-255)
                # --- NEW: Direct RGB Calculation Data ---
        self.rgb_cmf_w = None
        self.rgb_cmf_r_bar = None
        self.rgb_cmf_g_bar = None
        self.rgb_cmf_b_bar = None
        self.direct_R = None
        self.direct_G = None
        self.direct_B = None

        # --- Hardware ---
        self.spec = None
        self.devices = []
        self.arduino_serial = None
        self.led_connected = False
        self.spectrometer_connected = False

        # --- Setup UI ---
        self.setWindowTitle("Spectrometer, LED Control, R Calculation & CIE XYZ v3.3") # Updated version
        self.setGeometry(100, 100, 1200, 900) # Adjusted size for new tab

        # Central Widget and Main Layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)

        # --- Status Bar --- # MOVED UP
        self.status_bar = self.statusBar()
        self.status_updated.connect(self.status_bar.showMessage)
        self.update_status("Application started. Initialize hardware connections.")

        # Initialize hardware connections (optional on startup, or via buttons) # NOW CALLED AFTER status_bar CREATION
        self._init_spectrometer() # Try to connect spec on start

        # --- Tab Widget ---
        self.tab_widget = QTabWidget()
        main_layout.addWidget(self.tab_widget)

        # Create tab widgets
        self.led_tab = QWidget()
        self.spec_tab = QWidget()
        self.calc_tab = QWidget()
        self.cie_tab = QWidget() # New CIE tab

        # Add tabs
        self.tab_widget.addTab(self.led_tab, "LED Control")
        self.tab_widget.addTab(self.spec_tab, "Spectrometer")
        self.tab_widget.addTab(self.calc_tab, "R Calculation & Graphs")
        self.tab_widget.addTab(self.cie_tab, "CIE XYZ / LAB / sRGB") # Updated tab title

        # --- Populate Tabs ---
        self._create_led_tab()
        self._create_spec_tab()
        # Moved _update_inverse_calc_plot definition here
        def _update_inverse_calc_plot(self):
            """Updates the Matplotlib plot for the calculated calibrated spectrum."""
            if not hasattr(self, 'inverse_calc_plot_ax'): return # Plot not ready yet

            self.inverse_calc_plot_ax.cla() # Clear previous plots

            if self.calculated_calibrated_w is not None and self.calculated_calibrated_power is not None:
                self.inverse_calc_plot_ax.plot(self.calculated_calibrated_w, self.calculated_calibrated_power, label='Calculated Calibrated Spectrum', color='purple')
                self.inverse_calc_plot_ax.set_ylabel("Power (W/nm)")
                self.inverse_calc_plot_ax.legend(fontsize='small')
                self.inverse_calc_plot_ax.grid(True)
            else:
                self.inverse_calc_plot_ax.text(0.5, 0.5, "Calculate Calibrated Spectrum", horizontalalignment='center', verticalalignment='center', transform=self.inverse_calc_plot_ax.transAxes)

            self.inverse_calc_plot_ax.set_xlabel("Wavelength (nm)")
            self.inverse_calc_plot_ax.set_title("Calculated Calibrated Spectrum")

            try:
                 self.inverse_calc_plot_figure.tight_layout() # Adjust layout
            except Exception as e:
                 print(f"Warning: tight_layout failed on inverse calc plot: {e}") # Can sometimes fail with empty plots

            self.inverse_calc_plot_canvas.draw() # Redraw the canvas
        # Bind the method to the instance
        self._update_inverse_calc_plot = _update_inverse_calc_plot.__get__(self, CombinedApp)

        self._create_calc_tab()
        self._create_cie_tab() # Populate new tab


        # --- Cleanup on Close ---
        # self.protocol("WM_DELETE_WINDOW", self._on_closing) # Tkinter specific, use closeEvent for PyQt

    # --- Hardware Initialization ---
    def _init_spectrometer(self):
        try:
            self.devices = sb.list_devices()
            if not self.devices:
                self.update_status("Spectrometer: No device found.")
                self.spectrometer_connected = False
                return # Don't raise exception, allow app to run

            self.spec = sb.Spectrometer(self.devices[0])
            default_integration_time_us = int(self.last_measured_integration_time_ms * 1000)
            # Set integration time using the method
            self.spec.integration_time_micros(default_integration_time_us)
            self.wavelengths = self.spec.wavelengths()
            self.spectrometer_connected = True
            self.update_status(f"Spectrometer: Connected ({self.devices[0].model}, S/N: {self.devices[0].serial_number}). Default Int Time: {self.last_measured_integration_time_ms:.3f} ms") # Show with decimals
            # Enable relevant widgets if needed (done in _create_spec_tab)
            # Update plot with wavelengths if plot exists
            if hasattr(self, 'spec_plot_canvas'):
                self._update_spec_plot()


        except Exception as e:
            QMessageBox.critical(self, "Spectrometer Error", f"Spectrometer initialization failed: {str(e)}")
            self.spec = None
            self.spectrometer_connected = False
            # Ensure status_bar exists before calling update_status in the except block as well
            if hasattr(self, 'status_bar'):
                 self.update_status(f"Spectrometer: Initialization Error - {str(e)}")
            else:
                 print(f"Spectrometer: Initialization Error - {str(e)} (Status bar not available)")


    # --- Tab Creation Methods ---
    def _create_led_tab(self):
        layout = QVBoxLayout(self.led_tab)
        arduino_group = QGroupBox("Arduino LED Control")
        arduino_layout = QVBoxLayout(arduino_group)
        layout.addWidget(arduino_group)

        # Serial port selection and connection (from Code 1)
        port_layout = QHBoxLayout()
        self.port_label = QLabel("Serial Port:")
        self.port_combo = QComboBox()
        self.refresh_ports_button = QPushButton("Refresh Ports")
        self.refresh_ports_button.clicked.connect(self.update_ports)
        self.connect_button = QPushButton("Connect")
        self.connect_button.clicked.connect(self.connect_arduino)
        self.disconnect_button = QPushButton("Disconnect")
        self.disconnect_button.clicked.connect(self.disconnect_arduino)
        self.disconnect_button.setEnabled(False)

        port_layout.addWidget(self.port_label)
        port_layout.addWidget(self.port_combo)
        port_layout.addWidget(self.refresh_ports_button)
        port_layout.addWidget(self.connect_button)
        port_layout.addWidget(self.disconnect_button)
        arduino_layout.addLayout(port_layout)

        # Individual LED Intensity Controls (8 sliders) (from Code 1)
        self.led_sliders = []
        self.led_value_labels = [] # Store labels too
        sliders_layout = QVBoxLayout() # Layout for sliders

        for i in range(1, 9):
            led_row_layout = QHBoxLayout()
            led_label = QLabel(f"LED {i}:")
            led_label.setFixedWidth(50)

            intensity_slider = QSlider(Qt.Horizontal)
            intensity_slider.setRange(0, 100)
            intensity_slider.setValue(0)
            intensity_slider.setTickPosition(QSlider.TicksBelow)
            intensity_slider.setTickInterval(10)
            intensity_slider.setMinimumWidth(300) # Wider slider

            intensity_value_label = QLabel("0%")
            intensity_value_label.setFixedWidth(40)

            # Connect valueChanged to update the label
            intensity_slider.valueChanged.connect(lambda value, lbl=intensity_value_label: lbl.setText(f"{value}%"))
            # Connect sliderReleased to send the command
            intensity_slider.sliderReleased.connect(lambda led=i: self._set_single_led_on_release(led))

            intensity_slider.setEnabled(False) # Disable until connected
            self.led_sliders.append(intensity_slider)
            self.led_value_labels.append(intensity_value_label)

            led_row_layout.addWidget(led_label)
            led_row_layout.addWidget(intensity_slider)
            led_row_layout.addWidget(intensity_value_label)
            led_row_layout.addStretch()
            sliders_layout.addLayout(led_row_layout)

        arduino_layout.addLayout(sliders_layout)

        self.arduino_status_label = QLabel("Arduino Status: Disconnected")
        arduino_layout.addWidget(self.arduino_status_label)

        layout.addStretch() # Push controls to the top

        self.update_ports() # Populate ports initially

    def _create_spec_tab(self):
        layout = QVBoxLayout(self.spec_tab)
        spec_group = QGroupBox("Spectrometer Control & Acquisition")
        spec_layout = QVBoxLayout(spec_group)
        layout.addWidget(spec_group)

        # --- Connection Status ---
        # (Connection happens on startup or via a potential future reconnect button)
        self.spec_status_label = QLabel(f"Spectrometer Status: {'Connected' if self.spectrometer_connected else 'Disconnected/Not Found'}")
        spec_layout.addWidget(self.spec_status_label)

        # --- Controls ---
        controls_layout = QHBoxLayout()

        # Integration time
        int_time_label = QLabel("Integration Time (ms):")
        self.int_time_spinbox = QSpinBox()
        self.int_time_spinbox.setRange(1, 60000) # 1 ms to 60 seconds
        self.int_time_spinbox.setValue(int(self.last_measured_integration_time_ms))
        self.int_time_spinbox.setSuffix(" ms")
        self.int_time_spinbox.valueChanged.connect(self._set_integration_time_spinbox)
        self.int_time_spinbox.setEnabled(self.spectrometer_connected)

        controls_layout.addWidget(int_time_label)
        controls_layout.addWidget(self.int_time_spinbox)
        controls_layout.addStretch(1)
        spec_layout.addLayout(controls_layout)

        # --- Action Buttons ---
        buttons_layout = QHBoxLayout()
        self.btn_dark = QPushButton("Capture Dark")
        self.btn_dark.clicked.connect(self.capture_dark)
        self.btn_dark.setEnabled(self.spectrometer_connected)

        self.btn_reference = QPushButton("Capture Reference (Counts)") # New button
        self.btn_reference.clicked.connect(self.capture_reference)
        self.btn_reference.setEnabled(self.spectrometer_connected)

        self.btn_measure = QPushButton("Measure Spectrum (Counts)")
        self.btn_measure.clicked.connect(self.measure_spectrum)
        self.btn_measure.setEnabled(self.spectrometer_connected)

        self.btn_save_measured = QPushButton("Save Last Measured Spectrum")
        self.btn_save_measured.clicked.connect(self.save_last_measured_spectrum)
        self.btn_save_measured.setEnabled(False) # Enable after measurement

        buttons_layout.addWidget(self.btn_dark)
        buttons_layout.addWidget(self.btn_reference)
        buttons_layout.addWidget(self.btn_measure)
        buttons_layout.addWidget(self.btn_save_measured)
        buttons_layout.addStretch()
        spec_layout.addLayout(buttons_layout)

        # --- Inverse Calculation Group ---
        inverse_calc_group = QGroupBox("Inverse Calculation (Calibrated Spectrum)")
        inverse_calc_layout = QVBoxLayout(inverse_calc_group)
        spec_layout.addWidget(inverse_calc_group)

        inverse_buttons_layout = QHBoxLayout()
        self.btn_calculate_calibrated = QPushButton("Calculate Calibrated Spectrum")
        self.btn_calculate_calibrated.clicked.connect(self.calculate_calibrated_spectrum)
        self.btn_calculate_calibrated.setEnabled(False) # Enabled when R and data are available
        inverse_buttons_layout.addWidget(self.btn_calculate_calibrated)

        self.btn_save_calibrated = QPushButton("Save Calculated Calibrated Spectrum")
        self.btn_save_calibrated.clicked.connect(self.save_calculated_calibrated_spectrum)
        self.btn_save_calibrated.setEnabled(False) # Enabled after calculation
        inverse_buttons_layout.addWidget(self.btn_save_calibrated)
        inverse_buttons_layout.addStretch()
        inverse_calc_layout.addLayout(inverse_buttons_layout)

        # Inverse Calculation Plot Area
        self.inverse_calc_plot_figure = Figure(figsize=(8, 3)) # Smaller plot for inverse calc
        self.inverse_calc_plot_canvas = FigureCanvas(self.inverse_calc_plot_figure)
        self.inverse_calc_plot_ax = self.inverse_calc_plot_figure.add_subplot(111)
        self.inverse_calc_plot_ax.set_xlabel("Wavelength (nm)")
        self.inverse_calc_plot_ax.set_ylabel("Power (W/nm)")
        self.inverse_calc_plot_ax.set_title("Calculated Calibrated Spectrum")
        self.inverse_calc_plot_ax.grid(True)
        self.inverse_calc_plot_figure.tight_layout()
        inverse_calc_layout.addWidget(self.inverse_calc_plot_canvas)

        # --- Live Spectrum Plot Area (Matplotlib) ---
        plot_group = QGroupBox("Live Spectrum View")
        plot_layout = QVBoxLayout(plot_group)
        spec_layout.addWidget(plot_group, stretch=1) # Allow plot to take more space

        self.spec_plot_figure = Figure(figsize=(8, 4)) # Adjust size
        self.spec_plot_canvas = FigureCanvas(self.spec_plot_figure)
        self.spec_plot_ax = self.spec_plot_figure.add_subplot(111)
        self.spec_plot_ax.set_xlabel("Wavelength (nm)")
        self.spec_plot_ax.set_ylabel("Intensity (Counts)")
        self.spec_plot_ax.grid(True)
        self.spec_plot_figure.tight_layout()

        plot_layout.addWidget(self.spec_plot_canvas)

        # Initialize plot views
        self._update_spec_plot()
        self._update_inverse_calc_plot() # Initialize inverse calc plot


    # Moved _update_inverse_calc_plot definition here to ensure it's defined before being called in _create_spec_tab
    def _update_inverse_calc_plot(self):
        """Updates the Matplotlib plot for the calculated calibrated spectrum."""
        if not hasattr(self, 'inverse_calc_plot_ax'): return # Plot not ready yet

        self.inverse_calc_plot_ax.cla() # Clear previous plots

        if self.calculated_calibrated_w is not None and self.calculated_calibrated_power is not None:
            self.inverse_calc_plot_ax.plot(self.calculated_calibrated_w, self.calculated_calibrated_power, label='Calculated Calibrated Spectrum', color='purple')
            self.inverse_calc_plot_ax.set_ylabel("Power (W/nm)")
            self.inverse_calc_plot_ax.legend(fontsize='small')
            self.inverse_calc_plot_ax.grid(True)
        else:
            self.inverse_calc_plot_ax.text(0.5, 0.5, "Calculate Calibrated Spectrum", horizontalalignment='center', verticalalignment='center', transform=self.inverse_calc_plot_ax.transAxes)

        self.inverse_calc_plot_ax.set_xlabel("Wavelength (nm)")
        self.inverse_calc_plot_ax.set_title("Calculated Calibrated Spectrum")

        try:
             self.inverse_calc_plot_figure.tight_layout() # Adjust layout
        except Exception as e:
             print(f"Warning: tight_layout failed on inverse calc plot: {e}") # Can sometimes fail with empty plots

        self.inverse_calc_plot_canvas.draw() # Redraw the canvas
        
    def _create_file_input_row(self, parent_layout, label_text, browse_callback):
        """Helper to create a standardized file input row."""
        layout = QHBoxLayout()
        line_edit = QLineEdit()
        browse_btn = QPushButton("Procurar...")
        browse_btn.clicked.connect(browse_callback)
        skip_spinbox = QSpinBox()
        skip_spinbox.setRange(0, 100)
        delim_edit = QLineEdit()
        delim_edit.setFixedWidth(40)
        delim_edit.setPlaceholderText(",")
        
        layout.addWidget(QLabel(label_text))
        layout.addWidget(line_edit, 1)
        layout.addWidget(browse_btn)
        layout.addWidget(QLabel("Pular Linhas:"))
        layout.addWidget(skip_spinbox)
        layout.addWidget(QLabel("Delim:"))
        layout.addWidget(delim_edit)
        parent_layout.addLayout(layout)
        return line_edit, browse_btn, skip_spinbox, delim_edit

    def _create_calc_tab(self):
        layout = QVBoxLayout(self.calc_tab)

        # --- Input Data Selection ---
        input_group = QGroupBox("Input Data for R Calculation")
        input_layout = QVBoxLayout(input_group)
        layout.addWidget(input_group)

        # Buttons to use acquired data
        acq_data_layout = QHBoxLayout()
        self.btn_use_measured = QPushButton("Use Last Measured")
        self.btn_use_measured.clicked.connect(self._use_last_measured)
        self.btn_use_measured.setEnabled(False) # Enable when data exists
        self.lbl_use_measured_status = QLabel("Measured: - (Not Used)")
        self.lbl_use_measured_status.setWordWrap(True)

        self.btn_use_dark = QPushButton("Use Last Dark")
        self.btn_use_dark.clicked.connect(self._use_last_dark)
        self.btn_use_dark.setEnabled(False) # Enable when data exists
        self.lbl_use_dark_status = QLabel("Dark: - (Not Used)")
        self.lbl_use_dark_status.setWordWrap(True)

        # Store which data is currently "selected" for calculation
        self._selected_measured_w = None
        self._selected_measured_counts = None
        self._selected_dark_counts = None
        self._selected_integration_time_s = None

        acq_data_layout.addWidget(self.btn_use_measured)
        acq_data_layout.addWidget(self.lbl_use_measured_status, stretch=1)
        acq_data_layout.addWidget(self.btn_use_dark)
        acq_data_layout.addWidget(self.lbl_use_dark_status, stretch=1)
        input_layout.addLayout(acq_data_layout)

        # File Input Layouts - Now with individual delimiter/skip settings
        file_input_layout = QVBoxLayout()
        input_layout.addLayout(file_input_layout)

        # Measured Spectrum File Selection
        measured_file_layout = QHBoxLayout()
        lbl_measured_file = QLabel("Measured Spectrum File:")
        self.line_measured_file = QLineEdit()
        self.btn_browse_measured = QPushButton("Browse...")
        self.btn_browse_measured.clicked.connect(self._browse_measured_file)

        lbl_measured_skip_rows = QLabel("Skip:")
        self.spin_measured_skip_header = QSpinBox()
        self.spin_measured_skip_header.setRange(0, 100)
        self.spin_measured_skip_header.setValue(0)
        self.spin_measured_skip_header.setToolTip("Number of header rows to skip in the Measured file.")

        lbl_measured_delimiter = QLabel("Delim:")
        self.line_measured_delimiter = QLineEdit()
        self.line_measured_delimiter.setFixedWidth(40)
        self.line_measured_delimiter.setPlaceholderText(",")
        self.line_measured_delimiter.setToolTip("Delimiter character (e.g., ',' or '\\t') for the Measured file.")


        measured_file_layout.addWidget(lbl_measured_file)
        measured_file_layout.addWidget(self.line_measured_file)
        measured_file_layout.addWidget(self.btn_browse_measured)
        measured_file_layout.addWidget(lbl_measured_skip_rows)
        measured_file_layout.addWidget(self.spin_measured_skip_header)
        measured_file_layout.addWidget(lbl_measured_delimiter)
        measured_file_layout.addWidget(self.line_measured_delimiter)
        measured_file_layout.addStretch()
        file_input_layout.addLayout(measured_file_layout)


        # Dark Spectrum File Selection
        dark_file_layout = QHBoxLayout()
        lbl_dark_file = QLabel("Dark Spectrum File:")
        self.line_dark_file = QLineEdit()
        self.btn_browse_dark = QPushButton("Browse...")
        self.btn_browse_dark.clicked.connect(self._browse_dark_file)

        lbl_dark_skip_rows = QLabel("Skip:")
        self.spin_dark_skip_header = QSpinBox()
        self.spin_dark_skip_header.setRange(0, 100)
        self.spin_dark_skip_header.setValue(0)
        self.spin_dark_skip_header.setToolTip("Number of header rows to skip in the Dark file.")

        lbl_dark_delimiter = QLabel("Delim:")
        self.line_dark_delimiter = QLineEdit()
        self.line_dark_delimiter.setFixedWidth(40)
        self.line_dark_delimiter.setPlaceholderText(",")
        self.line_dark_delimiter.setToolTip("Delimiter character (e.g., ',' or '\\t') for the Dark file.")


        dark_file_layout.addWidget(lbl_dark_file)
        dark_file_layout.addWidget(self.line_dark_file)
        dark_file_layout.addWidget(self.btn_browse_dark)
        dark_file_layout.addWidget(lbl_dark_skip_rows)
        dark_file_layout.addWidget(self.spin_dark_skip_header)
        dark_file_layout.addWidget(lbl_dark_delimiter)
        dark_file_layout.addWidget(self.line_dark_delimiter)
        dark_file_layout.addStretch()
        file_input_layout.addLayout(dark_file_layout)


        # Calibrated Power File (W/nm) Selection
        cal_layout = QHBoxLayout()
        lbl_cal = QLabel("Calibrated Power (W/nm) File:")
        self.line_cal_power_file = QLineEdit()
        self.btn_browse_cal_power = QPushButton("Browse...")
        self.btn_browse_cal_power.clicked.connect(self._browse_cal_power_file)

        lbl_cal_skip_rows = QLabel("Skip:")
        self.spin_cal_skip_header = QSpinBox()
        self.spin_cal_skip_header.setRange(0, 100)
        self.spin_cal_skip_header.setValue(0)
        self.spin_cal_skip_header.setToolTip("Number of header rows to skip in the Calibrated Power file.")

        lbl_cal_delimiter = QLabel("Delim:")
        self.line_cal_delimiter = QLineEdit()
        self.line_cal_delimiter.setFixedWidth(40)
        self.line_cal_delimiter.setPlaceholderText(",")
        self.line_cal_delimiter.setToolTip("Delimiter character (e.g., ',' or '\\t') for the Calibrated Power file.")


        cal_layout.addWidget(lbl_cal)
        cal_layout.addWidget(self.line_cal_power_file)
        cal_layout.addWidget(self.btn_browse_cal_power)
        cal_layout.addWidget(lbl_cal_skip_rows)
        cal_layout.addWidget(self.spin_cal_skip_header)
        cal_layout.addWidget(lbl_cal_delimiter)
        cal_layout.addWidget(self.line_cal_delimiter)
        cal_layout.addStretch()

        input_layout.addLayout(cal_layout)

        # --- Settings ---
        settings_group = QGroupBox("Calculation Settings")
        settings_layout = QVBoxLayout(settings_group)
        layout.addWidget(settings_group)

        settings_grid = QHBoxLayout() # Use QHBox for side-by-side settings
        settings_layout.addLayout(settings_grid)

        # Integration Time (auto-filled, editable)
        int_time_layout_calc = QVBoxLayout()
        lbl_int_time_calc = QLabel("Integration Time for R (seconds):") # Clarified label
        self.spin_int_time_calc = QDoubleSpinBox()
        self.spin_int_time_calc.setRange(0.000001, 3600.0) # Wider range, more decimals
        self.spin_int_time_calc.setDecimals(6)
        self.spin_int_time_calc.setSingleStep(0.001)
        self.spin_int_time_calc.setValue(self.last_measured_integration_time_ms / 1000.0) # Default based on spec tab
        self.spin_int_time_calc.setToolTip("Integration time used for Measured/Dark spectra when calculating R (in seconds)")
        int_time_layout_calc.addWidget(lbl_int_time_calc)
        int_time_layout_calc.addWidget(self.spin_int_time_calc)
        settings_grid.addLayout(int_time_layout_calc)

        # Wavelength Range
        range_layout_calc = QVBoxLayout()
        lbl_range_calc = QLabel("Output Wavelength Range (nm):")
        range_hbox = QHBoxLayout()
        self.spin_start_w_calc = QSpinBox()
        self.spin_start_w_calc.setRange(100, 2000)
        self.spin_start_w_calc.setValue(350)
        lbl_to_calc = QLabel(" to ")
        self.spin_end_w_calc = QSpinBox()
        self.spin_end_w_calc.setRange(100, 2000)
        self.spin_end_w_calc.setValue(750)
        range_hbox.addWidget(self.spin_start_w_calc)
        range_hbox.addWidget(lbl_to_calc)
        range_hbox.addWidget(self.spin_end_w_calc)
        range_hbox.addStretch()
        range_layout_calc.addWidget(lbl_range_calc)
        range_layout_calc.addLayout(range_hbox)
        settings_grid.addLayout(range_layout_calc)


        # --- Calculation & Save Buttons ---
        calc_buttons_layout = QHBoxLayout()
        layout.addLayout(calc_buttons_layout)

        self.btn_calculate = QPushButton("Calculate Response Factor R")
        self.btn_calculate.clicked.connect(self.perform_calculation)
        calc_buttons_layout.addWidget(self.btn_calculate)

        # New "Load R Data" button
        self.btn_load_r = QPushButton("Load R Data")
        self.btn_load_r.clicked.connect(self.load_response_r)
        calc_buttons_layout.addWidget(self.btn_load_r)


        self.btn_save_r = QPushButton("Save Calculated R Data")
        self.btn_save_r.clicked.connect(self.save_response_r)
        self.btn_save_r.setEnabled(False) # Disable until calculation is done or loaded
        calc_buttons_layout.addWidget(self.btn_save_r)
        calc_buttons_layout.addStretch()

        # Label to indicate loaded R file
        self.lbl_loaded_r_file = QLabel("R Data: - (None Loaded)")
        self.lbl_loaded_r_file.setWordWrap(True)
        input_layout.addWidget(self.lbl_loaded_r_file)


        # --- Plot Area (Matplotlib - 2 subplots) ---
        calc_plot_group = QGroupBox("Calculation Results")
        calc_plot_layout = QVBoxLayout(calc_plot_group)
        layout.addWidget(calc_plot_group, stretch=1) # Allow plot to take more space

        self.calc_plot_figure = Figure(figsize=(8, 6)) # Adjust size for two plots
        self.calc_plot_canvas = FigureCanvas(self.calc_plot_figure)
        # Create axes later in the plotting function to handle clearing correctly
        calc_plot_layout.addWidget(self.calc_plot_canvas)

        # Initialize plot view
        self._update_calc_plot()


    def _create_cie_tab(self):
        layout = QVBoxLayout(self.cie_tab)
        cie_group = QGroupBox("CIE XYZ, L*a*b*, and sRGB Calculation") # Updated title
        cie_layout = QVBoxLayout(cie_group)
        layout.addWidget(cie_group)

        # --- Input Spectrum Selection ---
        input_spectrum_group = QGroupBox("Input Spectrum (W/nm)")
        input_spectrum_layout = QVBoxLayout(input_spectrum_group)
        cie_layout.addWidget(input_spectrum_group)

        # Option to use calculated spectrum
        use_calculated_layout = QHBoxLayout()
        self.btn_use_calculated_cie = QPushButton("Use Calculated Calibrated Spectrum")
        self.btn_use_calculated_cie.clicked.connect(self._use_calculated_spectrum_for_cie)
        self.btn_use_calculated_cie.setEnabled(False) # Enabled when calibrated spectrum is available
        self.lbl_cie_input_status = QLabel("Input Spectrum: - (None Selected)")
        self.lbl_cie_input_status.setWordWrap(True)

        use_calculated_layout.addWidget(self.btn_use_calculated_cie)
        use_calculated_layout.addWidget(self.lbl_cie_input_status, stretch=1)
        input_spectrum_layout.addLayout(use_calculated_layout)

        # Option to load from file - Now with individual delimiter/skip settings
        cie_spectrum_file_layout = QHBoxLayout()
        lbl_cie_spectrum_file = QLabel("Load Spectrum File (W/nm):")
        self.line_cie_spectrum_file = QLineEdit()
        self.btn_browse_cie_spectrum = QPushButton("Browse...")
        self.btn_browse_cie_spectrum.clicked.connect(self._browse_cie_spectrum_file)

        lbl_cie_spectrum_skip_rows = QLabel("Skip:")
        self.spin_cie_spectrum_skip_header = QSpinBox()
        self.spin_cie_spectrum_skip_header.setRange(0, 100)
        self.spin_cie_spectrum_skip_header.setValue(0)
        self.spin_cie_spectrum_skip_header.setToolTip("Number of header rows to skip in the CIE Input Spectrum file.")

        lbl_cie_spectrum_delimiter = QLabel("Delim:")
        self.line_cie_spectrum_delimiter = QLineEdit()
        self.line_cie_spectrum_delimiter.setFixedWidth(40)
        self.line_cie_spectrum_delimiter.setPlaceholderText(",")
        self.line_cie_spectrum_delimiter.setToolTip("Delimiter character (e.g., ',' or '\\t') for the CIE Input Spectrum file.")


        cie_spectrum_file_layout.addWidget(lbl_cie_spectrum_file)
        cie_spectrum_file_layout.addWidget(self.line_cie_spectrum_file)
        cie_spectrum_file_layout.addWidget(self.btn_browse_cie_spectrum)
        cie_spectrum_file_layout.addWidget(lbl_cie_spectrum_skip_rows)
        cie_spectrum_file_layout.addWidget(self.spin_cie_spectrum_skip_header)
        cie_spectrum_file_layout.addWidget(lbl_cie_spectrum_delimiter)
        cie_spectrum_file_layout.addWidget(self.line_cie_spectrum_delimiter)
        cie_spectrum_file_layout.addStretch()
        input_spectrum_layout.addLayout(cie_spectrum_file_layout)


        # --- CMF File Selection - Now with individual delimiter/skip settings ---
        cmf_group = QGroupBox("CIE Color Matching Functions (CMFs)")
        cmf_layout = QVBoxLayout(cmf_group)
        cie_layout.addWidget(cmf_group)

        cmf_file_layout = QHBoxLayout()
        lbl_cmf_file = QLabel("CIE CMF File (Wavelength, x̄, ȳ, z̄):")
        self.line_cmf_file = QLineEdit()
        self.btn_browse_cmf = QPushButton("Browse...")
        self.btn_browse_cmf.clicked.connect(self._browse_cmf_file)

        lbl_cmf_skip_rows = QLabel("Skip:")
        self.spin_cmf_skip_header = QSpinBox()
        self.spin_cmf_skip_header.setRange(0, 100)
        self.spin_cmf_skip_header.setValue(0)
        self.spin_cmf_skip_header.setToolTip("Number of header rows to skip in the CMF file.")


        lbl_cmf_delimiter = QLabel("Delim:")
        self.line_cmf_delimiter = QLineEdit()
        self.line_cmf_delimiter.setFixedWidth(40)
        self.line_cmf_delimiter.setPlaceholderText(",")
        self.line_cmf_delimiter.setToolTip("Delimiter character (e.g., ',' or '\\t') for the CMF file.")


        cmf_file_layout.addWidget(lbl_cmf_file)
        cmf_file_layout.addWidget(self.line_cmf_file)
        cmf_file_layout.addWidget(self.btn_browse_cmf)
        cmf_file_layout.addWidget(lbl_cmf_skip_rows)
        cmf_file_layout.addWidget(self.spin_cmf_skip_header)
        cmf_file_layout.addWidget(lbl_cmf_delimiter)
        cmf_file_layout.addWidget(self.line_cmf_delimiter)
        cmf_file_layout.addStretch()
        cmf_layout.addLayout(cmf_file_layout)

        self.lbl_cmf_status = QLabel("CMF File: - (Not Loaded)")
        self.lbl_cmf_status.setWordWrap(True)
        cmf_layout.addWidget(self.lbl_cmf_status)


        # --- Calculation Button ---
        calc_button_layout = QHBoxLayout()
        self.btn_calculate_xyz = QPushButton("Calculate Color Values") # Updated button text
        self.btn_calculate_xyz.clicked.connect(self.calculate_xyz)
        self.btn_calculate_xyz.setEnabled(False) # Enabled when input spectrum and CMFs are available
        calc_button_layout.addWidget(self.btn_calculate_xyz)
        calc_button_layout.addStretch()
        cie_layout.addLayout(calc_button_layout)

        # --- Results Display ---
        results_group = QGroupBox("Results")
        results_layout = QVBoxLayout(results_group)
        cie_layout.addWidget(results_group)

        # XYZ Results
        xyz_layout = QHBoxLayout()
        self.lbl_X = QLabel("X:")
        self.lbl_Y = QLabel("Y:")
        self.lbl_Z = QLabel("Z:")
        xyz_layout.addWidget(self.lbl_X)
        xyz_layout.addWidget(self.lbl_Y)
        xyz_layout.addWidget(self.lbl_Z)
        xyz_layout.addStretch()
        results_layout.addLayout(xyz_layout)

        # Chromaticity Results
        xy_layout = QHBoxLayout()
        self.lbl_x = QLabel("x:")
        self.lbl_y = QLabel("y:")
        xy_layout.addWidget(self.lbl_x)
        xy_layout.addWidget(self.lbl_y)
        xy_layout.addStretch()
        results_layout.addLayout(xy_layout)

        # CIELAB Results (New)
        lab_layout = QHBoxLayout()
        self.lbl_L = QLabel("L*:")
        self.lbl_a = QLabel("a*:")
        self.lbl_b = QLabel("b*:")
        lab_layout.addWidget(self.lbl_L)
        lab_layout.addWidget(self.lbl_a)
        lab_layout.addWidget(self.lbl_b)
        lab_layout.addStretch()
        results_layout.addLayout(lab_layout)

        # sRGB Results (New)
        rgb_layout = QHBoxLayout()
        self.lbl_R_srgb = QLabel("sRGB R:")
        self.lbl_G_srgb = QLabel("sRGB G:")
        self.lbl_B_srgb = QLabel("sRGB B:")
        rgb_layout.addWidget(self.lbl_R_srgb)
        rgb_layout.addWidget(self.lbl_G_srgb)
        rgb_layout.addWidget(self.lbl_B_srgb)
        rgb_layout.addStretch()
        results_layout.addLayout(rgb_layout)


        # --- Plot Area (Matplotlib) ---
        cie_plot_group = QGroupBox("Data for Color Calculation") # Updated title
        cie_plot_layout = QVBoxLayout(cie_plot_group)
        layout.addWidget(cie_plot_group, stretch=1)

        self.cie_plot_figure = Figure(figsize=(8, 5))
        self.cie_plot_canvas = FigureCanvas(self.cie_plot_figure)
        self.cie_plot_ax = self.cie_plot_figure.add_subplot(111)
        self.cie_plot_ax.set_xlabel("Wavelength (nm)")
        self.cie_plot_ax.set_ylabel("Power (W/nm)") # Y-axis label is power as input is W/nm
        self.cie_plot_ax.set_title("Input Spectrum and CMFs") # Updated title
        self.cie_plot_ax.grid(True)
        self.cie_plot_figure.tight_layout()

        cie_plot_layout.addWidget(self.cie_plot_canvas)

         # --- NEW: Direct RGB Calculation Section ---
        direct_rgb_group = QGroupBox("Cálculo Direto de RGB (via CMF RGB)")
        direct_rgb_layout = QVBoxLayout(direct_rgb_group)
        
        # File input for RGB CMF
        self.line_rgb_cmf_file, _, self.spin_rgb_cmf_skip_header, self.line_rgb_cmf_delimiter = self._create_file_input_row(
            direct_rgb_layout, "Arquivo CMF RGB:", self._browse_rgb_cmf_file
        )
        self.lbl_rgb_cmf_status = QLabel("CMF RGB: - (Não Carregado)")
        direct_rgb_layout.addWidget(self.lbl_rgb_cmf_status)

        # Calculation Button
        self.btn_calculate_direct_rgb = QPushButton("Calcular RGB Direto")
        self.btn_calculate_direct_rgb.clicked.connect(self.calculate_direct_rgb)
        self.btn_calculate_direct_rgb.setEnabled(False)
        direct_rgb_layout.addWidget(self.btn_calculate_direct_rgb)

        # Results Display
        direct_rgb_results_layout = QHBoxLayout()
        self.lbl_direct_R = QLabel("R Direto:")
        self.lbl_direct_G = QLabel("G Direto:")
        self.lbl_direct_B = QLabel("B Direto:")
        direct_rgb_results_layout.addWidget(self.lbl_direct_R)
        direct_rgb_results_layout.addWidget(self.lbl_direct_G)
        direct_rgb_results_layout.addWidget(self.lbl_direct_B)
        direct_rgb_layout.addLayout(direct_rgb_results_layout)

        # Adiciona o novo grupo ao layout principal da aba
        cie_layout.addWidget(direct_rgb_group)

        # Initialize CIE plot
        self._update_cie_plot()
        self._update_cie_calc_button_state() # Initial state


    # --- LED Control Methods (from Code 1, adapted) ---
    def update_ports(self):
        self.port_combo.clear()
        ports = serial.tools.list_ports.comports()
        current_port = self.port_combo.currentText()
        found_current = False
        preferred_port = None
        for port, desc, hwid in sorted(ports):
            self.port_combo.addItem(port)
            if port == current_port:
                found_current = True
            # Simple check for Arduino-like devices
            if 'Arduino' in desc or 'USB Serial Device' in desc or 'CH340' in desc:
                 if preferred_port is None: preferred_port = port # Take the first likely candidate

        if found_current and current_port:
            self.port_combo.setCurrentText(current_port)
        elif preferred_port:
             self.port_combo.setCurrentText(preferred_port)


    def connect_arduino(self):
        port = self.port_combo.currentText()
        if not port:
            QMessageBox.warning(self, "Connection Error", "Please select a serial port.")
            return

        try:
            # Close if already open (e.g., trying to connect to a different port)
            if self.arduino_serial and self.arduino_serial.isOpen():
                self.arduino_serial.close()

            self.arduino_serial = serial.Serial(port, 9600, timeout=1)
            # self.arduino_serial.flushInput() # Might not be needed, can cause issues
            # self.arduino_serial.flushOutput()
            time.sleep(2) # Crucial delay for Arduino reset after serial connection

            self.arduino_status_label.setText(f"Arduino Status: Connected to {port}")
            self.connect_button.setEnabled(False)
            self.disconnect_button.setEnabled(True)
            self.port_combo.setEnabled(False) # Prevent changing port while connected
            self.refresh_ports_button.setEnabled(False)
            self.led_connected = True

            # Enable sliders and send initial values
            for i in range(1, 9):
                slider = self.led_sliders[i - 1]
                slider.setEnabled(True)
                # Ensure the initial value (likely 0) is sent on connect
                self._send_led_command(i, slider.value())
            self.update_status(f"Arduino: Connected to {port}.")

        except serial.SerialException as e:
            QMessageBox.critical(self, "Connection Error", f"Failed to connect to {port}: {str(e)}")
            self.arduino_serial = None
            self.arduino_status_label.setText("Arduino Status: Connection Failed")
            self.connect_button.setEnabled(True)
            self.disconnect_button.setEnabled(False)
            self.port_combo.setEnabled(True)
            self.refresh_ports_button.setEnabled(True)
            for slider in self.led_sliders: slider.setEnabled(False)
            self.led_connected = False
            self.update_status(f"Arduino: Connection to {port} failed.")
        except Exception as e: # Catch other potential errors
             QMessageBox.critical(self, "Connection Error", f"An unexpected error occurred connecting to {port}: {str(e)}")
             # Reset state as above
             self.arduino_serial = None
             self.arduino_status_label.setText("Arduino Status: Connection Error")
             self.connect_button.setEnabled(True)
             self.disconnect_button.setEnabled(False)
             self.port_combo.setEnabled(True)
             self.refresh_ports_button.setEnabled(True)
             for slider in self.led_sliders: slider.setEnabled(False)
             self.led_connected = False
             self.update_status(f"Arduino: Connection to {port} failed unexpectedly.")


    def disconnect_arduino(self):
        if self.arduino_serial and self.arduino_serial.isOpen():
            try:
                # Turn off all LEDs smoothly before disconnecting
                off_commands_sent = True
                for i in range(1, 9):
                    slider = self.led_sliders[i-1]
                    if slider.value() != 0: # Only send if not already off
                         slider.setValue(0) # Triggers sliderReleased -> _send_led_command
                         # Adding a small delay between commands might help Arduino process them
                         # QMetaObject.invokeMethod(QApplication.instance(), "processEvents", Qt.QueuedConnection) # Process events to allow signal to fire
                         # time.sleep(0.02) # Small delay (adjust if needed)


                # Optional: Add a final delay to ensure commands are processed by Arduino
                time.sleep(0.2)

                self.arduino_serial.close()
                self.update_status(f"Arduino: Disconnected from {self.arduino_serial.port}.")

            except serial.SerialException as e:
                QMessageBox.critical(self, "Disconnection Error", f"Error during serial close: {str(e)}")
                self.update_status(f"Arduino: Error disconnecting - {str(e)}")
            except Exception as e:
                 QMessageBox.critical(self, "Disconnection Error", f"Unexpected error during disconnect: {str(e)}")
                 self.update_status(f"Arduino: Unexpected error disconnecting - {str(e)}")
            finally:
                 # Ensure state is reset regardless of errors during close
                 self.arduino_serial = None
                 self.arduino_status_label.setText("Arduino Status: Disconnected")
                 self.connect_button.setEnabled(True)
                 self.disconnect_button.setEnabled(False)
                 self.port_combo.setEnabled(True)
                 self.refresh_ports_button.setEnabled(True)
                 for slider in self.led_sliders:
                     slider.setEnabled(False)
                     # slider.setValue(0) # Value was already set to 0 in the loop above
                 self.led_connected = False


    def _set_single_led_on_release(self, led_number):
        """Send command for a specific LED when its slider is released."""
        if not self.led_connected: return # Don't send if not connected
        if 1 <= led_number <= 8:
            slider = self.led_sliders[led_number - 1]
            intensity_value = slider.value()
            print(f"Slider for LED {led_number} released. Sending {intensity_value}%") # Debug print
            self._send_led_command(led_number, intensity_value)
        else:
            print(f"Error: Invalid LED number {led_number} requested.")

    def _send_led_command(self, led_number, intensity_percentage):
        """Send command to Arduino to set LED intensity."""
        if not self.arduino_serial or not self.arduino_serial.isOpen():
            self.arduino_status_label.setText("Arduino Status: Error - Not Connected")
            # Maybe try to disconnect cleanly if this happens unexpectedly
            # self.disconnect_arduino()
            return False

        intensity_percentage = max(0, min(100, intensity_percentage))
        command = f"{led_number},{intensity_percentage}\n"

        try:
            self.arduino_serial.write(command.encode('ascii')) # Ensure encoding
            # print(f"Sent: {command.strip()}") # Debug: uncomment if needed
            # self.arduino_status_label.setText(f"Arduino Status: Sent '{command.strip()}'") # Can be too verbose
            return True
        except serial.SerialException as e:
            QMessageBox.critical(self, "Arduino Communication Error", f"Error sending command: {str(e)}\nDisconnecting.")
            self.disconnect_arduino() # Disconnect on write error
            return False
        except Exception as e:
            QMessageBox.critical(self, "Arduino Communication Error", f"An unexpected error occurred sending command: {str(e)}\nDisconnecting.")
            self.disconnect_arduino() # Disconnect on other errors
            return False

    # --- Spectrometer Control Methods (adapted from Code 1) ---
    def _set_integration_time_spinbox(self, value_ms):
        """Slot for integration time QSpinBox valueChanged signal."""
        if not self.spectrometer_connected or self.spec is None:
            return

        try:
            integration_time_us = int(value_ms * 1000)

            # Check integration time limits
            min_limit_us, max_limit_us = self.spec.integration_time_micros_limits
            integration_time_us = max(min_limit_us, min(integration_time_us, max_limit_us))
            actual_value_ms = integration_time_us / 1000.0

            # Update spinbox if value was clipped
            if abs(actual_value_ms - value_ms) > 0.001:
                self.int_time_spinbox.blockSignals(True)
                self.int_time_spinbox.setValue(int(round(actual_value_ms)))
                self.int_time_spinbox.blockSignals(False)

            # Set AND STORE the integration time
            self.spec.integration_time_micros(integration_time_us)
            self._current_integration_time_us = integration_time_us  # Store the value

            self.update_status(f"Spectrometer: Integration time set to {actual_value_ms:.3f} ms")

        except Exception as e:
            QMessageBox.critical(self, "Spectrometer Error", f"Failed to set integration time: {str(e)}")
            if hasattr(self, 'status_bar'):
                self.update_status(f"Spectrometer: Error setting integration time - {str(e)}")
            else:
                print(f"Spectrometer: Error setting integration time - {str(e)} (Status bar not available)")

    def _acquire_counts(self, purpose="measurement"):
        """
        Internal helper to acquire counts, handling errors.
        This method acquires the FULL spectrum from the spectrometer.
        """
        if not self.spectrometer_connected or self.spec is None:
            QMessageBox.warning(self, "Spectrometer Error", "Spectrometer not connected.")
            return None, None # Return None for counts and time

        # Ensure integration time is set before acquiring
        current_integration_time_ms = self.int_time_spinbox.value()
        # This calls _set_integration_time_spinbox which handles setting the hardware
        self._set_integration_time_spinbox(current_integration_time_ms)

        # Read back the actual time set from the hardware (important if clipped by hardware limits)
        try:
            actual_integration_time_us = self.spec.integration_time_micros # Accessing the attribute
            actual_integration_time_ms = actual_integration_time_us / 1000.0 # Performing the division with the attribute value
        except Exception as e:
             # Handle potential error if accessing the attribute fails right after setting
             print(f"Warning: Could not read back actual integration time from hardware: {e}. Using requested time.")
             actual_integration_time_us = int(current_integration_time_ms * 1000)
             actual_integration_time_ms = current_integration_time_ms # Fallback to requested time if read fails


        self.update_status(f"Spectrometer: Acquiring {purpose} ({actual_integration_time_ms:.3f} ms)...")
        QApplication.processEvents() # Keep UI responsive

        try:
            # Acquire the full spectrum intensities
            counts = self.spec.intensities()
            self.update_status(f"Spectrometer: {purpose.capitalize()} acquired ({actual_integration_time_ms:.3f} ms).")
            # Ensure wavelengths are up-to-date (should be the full range)
            if self.wavelengths is None or len(self.wavelengths) != len(counts):
                self.wavelengths = self.spec.wavelengths()
            return counts, actual_integration_time_ms # Return counts and the time used

        except Exception as e:
            QMessageBox.critical(self, "Spectrometer Error", f"Failed to acquire {purpose}: {str(e)}")
            # Ensure status_bar exists before calling update_status in the except block
            if hasattr(self, 'status_bar'):
                self.update_status(f"Spectrometer: Error acquiring {purpose} - {str(e)}")
            else:
                print(f"Spectrometer: Error acquiring {purpose} - {str(e)} (Status bar not available)")
            return None, None


    def capture_dark(self):
        """Capture dark reference spectrum using the _acquire_counts method."""
        if not self.spectrometer_connected or self.spec is None:
            QMessageBox.warning(self, "Spectrometer Error", "Spectrometer not connected.")
            return

        # --- Turn off LEDs ---
        original_slider_values = [slider.value() for slider in self.led_sliders]
        if self.led_connected:
            print("Turning off LEDs for dark capture...")
            self.update_status("Turning off LEDs for dark capture...")
            for i in range(1, 9):
                if self.led_sliders[i-1].value() != 0:
                    self.led_sliders[i-1].setValue(0)
            time.sleep(0.2)
            print("LEDs should be off.")

        # --- Acquire Dark Spectrum ---
        counts, time_ms = self._acquire_counts("dark spectrum")

        if counts is not None:
            self.dark_spectrum_counts = counts
            self.last_dark_integration_time_ms = time_ms
            self._update_spec_plot()
            self.btn_use_dark.setEnabled(True)
            self.lbl_use_dark_status.setText(f"Dark: Acquired ({time_ms:.1f} ms)")
            self._update_inverse_calc_button_state() # Check if inverse calc button can be enabled
            self._update_cie_calc_button_state() # Check if CIE calc button can be enabled


        # --- Restore LEDs ---
        if self.led_connected:
            print("Restoring LED state...")
            self.update_status("Restoring LED state...")
            for i in range(1, 9):
                if self.led_sliders[i-1].value() != original_slider_values[i-1]:
                    self.led_sliders[i-1].setValue(original_slider_values[i-1])
            time.sleep(0.2)
            self.update_status("LED state restored.")
            print("LED state restored.")


    def capture_reference(self):
          # --- User Reminder ---
        QMessageBox.information(self, "Capture Reference", "Ensure your calibrated reference light source is ON and positioned correctly.")

        # --- Acquire Reference ---
        # This calls _acquire_counts which gets the full spectrum
        counts, time_ms = self._acquire_counts("reference spectrum")
        if counts is not None:
            self.reference_spectrum_counts = counts
            self.last_reference_integration_time_ms = time_ms
            self._update_spec_plot()
            # This reference is typically used alongside the Calibrated Power file
            # No direct button needed in calc tab, but data is stored.


    def measure_spectrum(self):
        # This calls _acquire_counts which gets the full spectrum
        counts, time_ms = self._acquire_counts("spectrum")
        if counts is not None:
            self.measured_spectrum_counts = counts
            self.last_measured_integration_time_ms = time_ms
            self._update_spec_plot() # Update plot with new measurement
            self.btn_save_measured.setEnabled(True)
            # Enable calculation button if dark exists
            self.btn_use_measured.setEnabled(True)
            self.lbl_use_measured_status.setText(f"Measured: Acquired ({time_ms:.1f} ms)")
            self._update_inverse_calc_button_state() # Check if inverse calc button can be enabled
            self._update_cie_calc_button_state() # Check if CIE calc button can be enabled


    def save_last_measured_spectrum(self):
        """
        Saves the last measured spectrum. If a dark spectrum is available,
        it saves the dark-subtracted data. Otherwise, it saves the raw data.
        """
        if self.measured_spectrum_counts is None or self.wavelengths is None:
            QMessageBox.warning(self, "Save Error", "No measured spectrum data available to save.")
            return

        default_name = f"spectrum_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Measured Spectrum", default_name, "CSV Files (*.csv);;Text Files (*.txt);;All Files (*)")

        if file_path:
            try:
                # --- MODIFICATION START ---
                # Check if a valid dark spectrum is available for subtraction
                is_dark_subtracted = False
                if self.dark_spectrum_counts is not None and len(self.dark_spectrum_counts) == len(self.measured_spectrum_counts):
                    data_to_save = np.maximum(self.measured_spectrum_counts - self.dark_spectrum_counts, 0)
                    is_dark_subtracted = True
                    print("Saving dark-subtracted spectrum.")
                else:
                    # If no dark spectrum, save the raw measured counts
                    data_to_save = self.measured_spectrum_counts
                    print("No valid dark spectrum found. Saving raw measured spectrum.")
                    if self.dark_spectrum_counts is None:
                         QMessageBox.information(self, "Save Info", "No dark spectrum was captured. Saving raw measurement data.")
                    else: # Length mismatch case
                         QMessageBox.warning(self, "Save Warning", "Dark spectrum and measured spectrum have different lengths. Saving raw measurement data.")


                # Add header including integration time and dark subtraction status
                header_info = (f"Wavelength(nm),Intensity(counts)\n"
                               f"IntegrationTime(ms): {self.last_measured_integration_time_ms:.6f}\n"
                               f"DarkSubtracted: {is_dark_subtracted}")
                # --- MODIFICATION END ---


                # Determine delimiter based on extension
                if file_path.lower().endswith('.txt'):
                    delimiter = '\t'
                else: # Default to CSV
                    delimiter = ','
                    if '.' not in os.path.basename(file_path):
                         file_path += '.csv'


                np.savetxt(file_path,
                           np.column_stack((self.wavelengths, data_to_save)),
                           delimiter=delimiter,
                           header=header_info,
                           comments="",
                           fmt='%.6f') # Format for numerical data
                self.update_status(f"Measured spectrum saved to {os.path.basename(file_path)}")
            except Exception as e:
                QMessageBox.critical(self, "Save Error", f"Failed to save spectrum: {str(e)}")
                self.update_status(f"Error saving spectrum: {str(e)}")

    def _update_spec_plot(self):
        """Updates the Matplotlib plot on the Spectrometer tab."""
        if not hasattr(self, 'spec_plot_ax'): return # Plot not ready yet

        self.spec_plot_ax.cla() # Clear previous plots

        plot_available = False
        if self.wavelengths is not None:
            if self.dark_spectrum_counts is not None:
                self.spec_plot_ax.plot(self.wavelengths, self.dark_spectrum_counts, label=f'Dark ({self.last_dark_integration_time_ms:.1f} ms)', color='black', alpha=0.7)
                plot_available = True
            if self.reference_spectrum_counts is not None:
                self.spec_plot_ax.plot(self.wavelengths, self.reference_spectrum_counts, label=f'Reference ({self.last_reference_integration_time_ms:.1f} ms)', color='blue', alpha=0.7)
                plot_available = True
            if self.measured_spectrum_counts is not None:
                # Optionally plot dark-subtracted measured spectrum if dark exists
                if self.dark_spectrum_counts is not None and len(self.dark_spectrum_counts) == len(self.measured_spectrum_counts):
                     display_counts = np.maximum(self.measured_spectrum_counts - self.dark_spectrum_counts, 0)
                     label_text = f'Measured (Dark Subtracted, {self.last_measured_integration_time_ms:.1f} ms)'
                else:
                     display_counts = self.measured_spectrum_counts
                     label_text = f'Measured (Raw, {self.last_measured_integration_time_ms:.1f} ms)'
                self.spec_plot_ax.plot(self.wavelengths, display_counts, label=label_text, color='red')
                plot_available = True

        if not plot_available:
            # Handle case where wavelengths might exist but no data yet
             if self.wavelengths is not None and len(self.wavelengths)>0:
                  self.spec_plot_ax.plot(self.wavelengths, np.zeros_like(self.wavelengths), label='No data acquired', color='gray')
             else:
                  self.spec_plot_ax.text(0.5, 0.5, "Connect Spectrometer or Acquire Data", horizontalalignment='center', verticalalignment='center', transform=self.spec_plot_ax.transAxes)


        self.spec_plot_ax.set_xlabel("Wavelength (nm)")
        self.spec_plot_ax.set_ylabel("Intensity (Counts)")
        self.spec_plot_ax.set_title("Spectrometer Data")
        self.spec_plot_ax.legend(fontsize='small')
        self.spec_plot_ax.grid(True)
        self.spec_plot_figure.tight_layout()
        self.spec_plot_canvas.draw()

    def _update_inverse_calc_button_state(self):
        """Enables/Disables the inverse calculation button based on data availability."""
        # Inverse calculation requires last measured spectrum, last dark spectrum, and calculated R
        if (self.measured_spectrum_counts is not None and
            self.dark_spectrum_counts is not None and
            self.calculated_R_w is not None and self.calculated_R_values is not None):
            self.btn_calculate_calibrated.setEnabled(True)
        else:
            self.btn_calculate_calibrated.setEnabled(False)
        # Also update the CIE calculation button state as it depends on calibrated spectrum
        self._update_cie_calc_button_state()


    # --- Calculation Tab Methods ---
    def _use_last_measured(self):
        if self.measured_spectrum_counts is not None and self.wavelengths is not None:
            self._selected_measured_w = self.wavelengths.copy()
            self._selected_measured_counts = self.measured_spectrum_counts.copy()
            self._selected_integration_time_s = self.last_measured_integration_time_ms / 1000.0
            self.lbl_use_measured_status.setText(f"Measured: Using last acquired ({self.last_measured_integration_time_ms:.1f} ms)")
            self.line_measured_file.setText("[Using Last Acquired]") # Indicate acquired data is used
            # Update the integration time spinbox in the calc tab
            self.spin_int_time_calc.setValue(self._selected_integration_time_s)
            self.update_status("Selected last measured spectrum for R calculation.")
        else:
            QMessageBox.warning(self, "Data Missing", "No measured spectrum has been acquired yet.")
            self._selected_measured_w = None
            self._selected_measured_counts = None
            self._selected_integration_time_s = None
            self.lbl_use_measured_status.setText("Measured: - (Not Available)")
            self.line_measured_file.clear()


    def _use_last_dark(self):
        if self.dark_spectrum_counts is not None and self.wavelengths is not None:
            # Check if wavelengths match the selected measured spectrum wavelengths if one is selected
            if self._selected_measured_w is not None and len(self.wavelengths) != len(self._selected_measured_w):
                 QMessageBox.warning(self, "Wavelength Mismatch", "The wavelengths of the last dark spectrum do not match the wavelengths of the selected measured spectrum. Ensure they were acquired under the same conditions.")
                 # Decide policy: proceed with warning, or disallow? For now, proceed.
            self._selected_dark_counts = self.dark_spectrum_counts.copy()
            self.lbl_use_dark_status.setText(f"Dark: Using last acquired ({self.last_dark_integration_time_ms:.1f} ms)")
            self.line_dark_file.setText("[Using Last Acquired]") # Indicate acquired data is used
            self.update_status("Selected last dark spectrum for R calculation.")
        else:
            QMessageBox.warning(self, "Data Missing", "No dark spectrum has been acquired yet.")
            self._selected_dark_counts = None
            self.lbl_use_dark_status.setText("Dark: - (Not Available)")
            self.line_dark_file.clear()


    def _browse_measured_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Select Measured Spectrum File", "", "Spectrum Files (*.csv *.txt);;All Files (*)")
        if filepath:
            self.line_measured_file.setText(filepath)
            # Get the number of header rows to skip and the manual delimiter from the specific inputs
            skip_rows = self.spin_measured_skip_header.value()
            manual_delim = self.line_measured_delimiter.text()
            if manual_delim == "": manual_delim = None # Pass None if the box is empty

            # Load and verify using the specified number of header rows and delimiter
            w, v = load_spectrum_data(filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)
            if w is not None and v is not None:
                self._selected_measured_w = w
                self._selected_measured_counts = v
                # Note: We don't have integration time from file, user must set it manually in the spinbox
                self._selected_integration_time_s = self.spin_int_time_calc.value() # Use current spinbox value as best guess
                self.lbl_use_measured_status.setText(f"Measured: Loaded from file ({os.path.basename(filepath)})")
                self.update_status(f"Loaded Measured Spectrum file: {os.path.basename(filepath)} ({len(w)} points), skipped {skip_rows} rows.")
                # Update the integration time spinbox in the calc tab (assuming it's set correctly by user)
                self.spin_int_time_calc.setValue(self._selected_integration_time_s)

            else:
                 # Error message is shown by load_spectrum_data
                 self._selected_measured_w = None
                 self._selected_measured_counts = None
                 self._selected_integration_time_s = None
                 self.lbl_use_measured_status.setText("Measured: - (Load Failed)")
                 # Don't clear the line edit or spinbox/delimiter so user can adjust and try again

    def _browse_dark_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Select Dark Spectrum File", "", "Spectrum Files (*.csv *.txt);;All Files (*)")
        if filepath:
            self.line_dark_file.setText(filepath)
            # Get the number of header rows to skip and the manual delimiter from the specific inputs
            skip_rows = self.spin_dark_skip_header.value()
            manual_delim = self.line_dark_delimiter.text()
            if manual_delim == "": manual_delim = None # Pass None if the box is empty

            # Load and verify using the specified number of header rows and delimiter
            w, v = load_spectrum_data(filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)
            if w is not None and v is not None:
                # Check if wavelengths match the selected measured spectrum wavelengths if one is selected
                if self._selected_measured_w is not None and len(w) != len(self._selected_measured_w):
                     QMessageBox.warning(self, "Wavelength Mismatch", "The wavelengths of the loaded dark spectrum do not match the wavelengths of the selected measured spectrum. Proceeding, but results may be inaccurate.")
                     # Decide policy: proceed with warning, or disallow? For now, proceed.

                self._selected_dark_counts = v
                self.lbl_use_dark_status.setText(f"Dark: Loaded from file ({os.path.basename(filepath)})")
                self.update_status(f"Loaded Dark Spectrum file: {os.path.basename(filepath)} ({len(w)} points), skipped {skip_rows} rows.")
            else:
                 # Error message is shown by load_spectrum_data
                 self._selected_dark_counts = None
                 self.lbl_use_dark_status.setText("Dark: - (Load Failed)")
                 # Don't clear the line edit or spinbox/delimiter so user can adjust and try again


    def _browse_cal_power_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Select Calibrated Power File (W/nm)", "", "Spectrum Files (*.csv *.txt);;All Files (*)")
        if filepath:
            self.line_cal_power_file.setText(filepath)
            # Get the number of header rows to skip and the manual delimiter from the specific inputs
            skip_rows = self.spin_cal_skip_header.value()
            manual_delim = self.line_cal_delimiter.text()
            if manual_delim == "": manual_delim = None # Pass None if the box is empty

            # Load and verify using the specified number of header rows and delimiter
            w, v = load_spectrum_data(filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)
            if w is not None and v is not None:
                self.calibrated_power_wavelengths = w
                self.calibrated_power_values = v
                self.update_status(f"Loaded Calibrated Power file: {os.path.basename(filepath)} ({len(w)} points), skipped {skip_rows} rows.")
                self._update_inverse_calc_button_state() # Check if inverse calc button can be enabled
            else:
                 # Error message is shown by load_spectrum_data
                 self.calibrated_power_wavelengths = None
                 self.calibrated_power_values = None
                 # Don't clear the line edit or spinbox/delimiter so user can adjust and try again
                 self._update_inverse_calc_button_state() # Check if inverse calc button can be enabled


    def perform_calculation(self):
        """Loads data, performs calculation, and updates plot."""
        self.update_status("Starting R calculation...")
        QApplication.processEvents()

        # --- Get Data ---
        # Determine source of Measured and Dark data (file or last acquired)
        measured_filepath = self.line_measured_file.text()
        dark_filepath = self.line_dark_file.text()
        cal_power_filepath = self.line_cal_power_file.text()


        non_cal_w = None
        non_cal_counts = None
        dark_counts = None
        cal_w = None
        cal_power = None

        # Integration time is always taken from the spinbox in the calc tab (in seconds)
        integration_time_s_for_r_calc = self.spin_int_time_calc.value() # Renamed for clarity


        # Load Measured Spectrum
        if measured_filepath and measured_filepath != "[Using Last Acquired]":
             # Get specific settings for this file
             skip_rows = self.spin_measured_skip_header.value()
             manual_delim = self.line_measured_delimiter.text()
             if manual_delim == "": manual_delim = None

             w, v = load_spectrum_data(measured_filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)
             if w is None:
                  self.update_status("R Calculation Error: Failed to load Measured spectrum file.")
                  return # Error shown by load_spectrum_data
             non_cal_w, non_cal_counts = w, v
             # Integration time is taken from the spinbox, as it's not reliably in the file
             print(f"Using Measured spectrum from file: {os.path.basename(measured_filepath)}")
        elif self._selected_measured_w is not None and self._selected_measured_counts is not None:
             non_cal_w = self._selected_measured_w
             non_cal_counts = self._selected_measured_counts
             # Integration time is taken from the spinbox, which _use_last_measured updates
             print("Using last acquired Measured spectrum.")
        else:
            QMessageBox.warning(self, "Input Error", "Please select or acquire a Measured spectrum.")
            self.update_status("R Calculation Error: Measured data not available.")
            return

        # Load Dark Spectrum
        if dark_filepath and dark_filepath != "[Using Last Acquired]":
             # Get specific settings for this file
             skip_rows = self.spin_dark_skip_header.value()
             manual_delim = self.line_dark_delimiter.text()
             if manual_delim == "": manual_delim = None

             w, v = load_spectrum_data(dark_filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)
             if w is None:
                  self.update_status("R Calculation Error: Failed to load Dark spectrum file.")
                  return # Error shown by load_spectrum_data
             dark_counts = v
             # Check wavelength compatibility if Measured was from file
             if non_cal_w is not None and len(w) != len(non_cal_w):
                  QMessageBox.warning(self, "Wavelength Mismatch", "Loaded Dark spectrum wavelengths do not match Measured. Proceeding, but results may be inaccurate.")
             print(f"Using Dark spectrum from file: {os.path.basename(dark_filepath)}")

        elif self._selected_dark_counts is not None:
             dark_counts = self._selected_dark_counts
             # Check wavelength compatibility if Measured was from acquired
             if non_cal_w is not None and self.wavelengths is not None and len(self.wavelengths) != len(non_cal_w):
                  QMessageBox.warning(self, "Wavelength Mismatch", "Last acquired Dark spectrum wavelengths do not match Measured. Ensure both were acquired under same conditions. Proceeding, but results may be inaccurate.")
             print("Using last acquired Dark spectrum.")
        else:
            QMessageBox.warning(self, "Input Error", "Please select or acquire a Dark spectrum.")
            self.update_status("R Calculation Error: Dark data not available.")
            return


        # Calibrated Power Data (from file or stored from browse)
        if self.calibrated_power_wavelengths is None or self.calibrated_power_values is None:
             if not cal_power_filepath:
                 QMessageBox.warning(self, "Input Error", "Please select the Calibrated Power (W/nm) file.")
                 self.update_status("R Calculation Error: Missing calibrated power file.")
                 return
             # If data wasn't loaded successfully during browse, try loading again
             # Get specific settings for this file
             skip_rows = self.spin_cal_skip_header.value()
             manual_delim = self.line_cal_delimiter.text()
             if manual_delim == "": manual_delim = None

             w, v = load_spectrum_data(cal_power_filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)
             if w is None:
                  # Error shown by load_spectrum_data
                  self.update_status("R Calculation Error: Failed to load calibrated power file.")
                  return
             self.calibrated_power_wavelengths = w
             self.calibrated_power_values = v
        cal_w = self.calibrated_power_wavelengths
        cal_power = self.calibrated_power_values


        # --- Get Settings ---
        start_w = self.spin_start_w_calc.value()
        end_w = self.spin_end_w_calc.value()
        # Integration time is already taken from spinbox at the start of the method

        # --- Input Validation (re-check after loading) ---
        if non_cal_w is None or non_cal_counts is None:
             QMessageBox.critical(self, "Internal Error", "Measured spectrum data is unexpectedly None after loading attempt.")
             self.update_status("R Calculation Error: Internal data issue.")
             return
        if dark_counts is None:
             QMessageBox.critical(self, "Internal Error", "Dark spectrum data is unexpectedly None after loading attempt.")
             self.update_status("R Calculation Error: Internal data issue.")
             return
        if cal_w is None or cal_power is None:
             QMessageBox.critical(self, "Internal Error", "Calibrated power data is unexpectedly None after loading attempt.")
             self.update_status("R Calculation Error: Internal data issue.")
             return
        if integration_time_s_for_r_calc <= 0:
            QMessageBox.warning(self, "Input Error", "Integration time for R calculation must be a positive number.")
            self.update_status("R Calculation Error: Invalid integration time for R calculation.")
            return
        if len(non_cal_w) != len(non_cal_counts):
             QMessageBox.critical(self, "Internal Error", "Measured Wavelength/Counts length mismatch.")
             self.update_status("R Calculation Error: Internal data issue.")
             return
        if len(cal_w) != len(cal_power):
             QMessageBox.critical(self, "Internal Error", "Calibrated Power Wavelength/Values length mismatch.")
             self.update_status("R Calculation Error: Internal data issue.")
             return
        # Check if Measured and Dark have the same number of points (assuming they should)
        if len(non_cal_w) != len(dark_counts):
             QMessageBox.warning(self, "Data Error", "Measured and Dark spectra have different numbers of data points. Cannot proceed with calculation.")
             self.update_status("R Calculation Error: Data length mismatch (Measured vs Dark).")
             return

        self.update_status(f"Calculating R using integration time: {integration_time_s_for_r_calc:.6f} seconds") # Added status update


        # --- Perform Calculation ---
        response_w, response_R = calculate_response_factor(
            non_cal_w, non_cal_counts, dark_counts,
            cal_w, cal_power, integration_time_s_for_r_calc, # Use the time from the R calc settings
            start_w, end_w
        )

        if response_w is None or response_R is None:
            QMessageBox.critical(self, "Calculation Error", "Response factor calculation failed. Check console output for details.")
            self.update_status("R Calculation Failed. Check console.")
            self.calculated_R_w = None
            self.calculated_R_values = None
            self.btn_save_r.setEnabled(False)
            self.lbl_loaded_r_file.setText("R Data: - (Calculation Failed)")
        else:
            self.calculated_R_w = response_w
            self.calculated_R_values = response_R
            self.btn_save_r.setEnabled(True)
            self.lbl_loaded_r_file.setText("R Data: Calculated Successfully")
            self.update_status("R calculation successful.")
            QMessageBox.information(self, "Calculation Complete", "Response Factor R calculated successfully!")

        # --- Update Plot ---
        self._update_calc_plot(non_cal_w, non_cal_counts, dark_counts, cal_w, cal_power) # Pass input data for top plot
        self._update_inverse_calc_button_state() # Check if inverse calc button can be enabled


    def load_response_r(self):
        """Loads a previously saved Response Factor R file."""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Load Response Factor R File", "", "R Data Files (*.csv *.txt);;All Files (*)")
        if filepath:
            # Get the number of header rows to skip and the manual delimiter
            # Use the same skip/delimiter settings as the Calibrated Power file for R data loading
            skip_rows = self.spin_cal_skip_header.value()
            manual_delim = self.line_cal_delimiter.text()
            if manual_delim == "": manual_delim = None # Pass None if the box is empty

            # Load using the standard spectrum data loader (expects 2 columns)
            w, r_values = load_spectrum_data(filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)

            if w is not None and r_values is not None:
                self.calculated_R_w = w
                self.calculated_R_values = r_values
                self.btn_save_r.setEnabled(True) # Enable save button if data is loaded
                self.lbl_loaded_r_file.setText(f"R Data: Loaded from file ({os.path.basename(filepath)})")
                self.update_status(f"Loaded Response Factor R file: {os.path.basename(filepath)} ({len(w)} points), skipped {skip_rows} rows.")
                self._update_calc_plot() # Update plot to show loaded R
                self._update_inverse_calc_button_state() # Check if inverse calc button can be enabled
            else:
                 # Error message is shown by load_spectrum_data
                 self.calculated_R_w = None
                 self.calculated_R_values = None
                 self.btn_save_r.setEnabled(False)
                 self.lbl_loaded_r_file.setText("R Data: - (Load Failed)")
                 self._update_calc_plot() # Update plot to show load failed
                 self._update_inverse_calc_button_state() # Check if inverse calc button can be enabled


    def _update_calc_plot(self, non_cal_w=None, non_cal_counts=None, dark_counts=None, cal_w=None, cal_power=None):
        """Updates the Matplotlib plot on the Calculation tab."""
        self.calc_plot_figure.clear() # Clear previous axes

        # Add subplots fresh each time
        try:
             ax1 = self.calc_plot_figure.add_subplot(2, 1, 1) # Top plot: Input spectra
             ax2 = self.calc_plot_figure.add_subplot(2, 1, 2, sharex=ax1) # Bottom plot: R factor
        except ValueError as e:
             print(f"Error adding subplots: {e}") # Should not happen if figure is cleared
             return # Avoid further errors

        plot_available_inputs = False
        # --- Plot Input Spectra (if provided) ---
        if non_cal_w is not None and non_cal_counts is not None:
             ax1.plot(non_cal_w, non_cal_counts, label='Measured (Counts)', alpha=0.8)
             plot_available_inputs = True
        if non_cal_w is not None and dark_counts is not None: # Assume same wavelengths
             ax1.plot(non_cal_w, dark_counts, label='Dark (Counts)', alpha=0.8)
             plot_available_inputs = True
        if cal_w is not None and cal_power is not None:
             # Scale calibrated power for visual comparison ONLY if non_cal exists
             if non_cal_counts is not None and len(non_cal_counts) > 0 and np.nanmax(non_cal_counts) > 0:
                  max_non_cal = np.nanmax(non_cal_counts)
                  max_cal = np.nanmax(cal_power)
                  if max_cal != 0 and np.isfinite(max_non_cal) and np.isfinite(max_cal):
                      scale_factor = max_non_cal / max_cal
                      ax1.plot(cal_w, cal_power * scale_factor, label='Cal Power (W/nm) [Scaled]', linestyle='--', alpha=0.8)
                  else:
                       ax1.plot(cal_w, cal_power, label='Cal Power (W/nm)', linestyle='--', alpha=0.8) # Plot unscaled if scaling fails
             else:
                  ax1.plot(cal_w, cal_power, label='Cal Power (W/nm)', linestyle='--', alpha=0.8)
             plot_available_inputs = True

        ax1.set_ylabel("Intensity / Power")
        ax1.set_title("Input Data for R Calculation")
        if plot_available_inputs: ax1.legend(fontsize='small')
        ax1.grid(True)
        plt.setp(ax1.get_xticklabels(), visible=False) # Hide x-axis labels on top plot

        # --- Plot Calculated R (if available) ---
        plot_available_r = False
        if self.calculated_R_w is not None and self.calculated_R_values is not None:
            ax2.plot(self.calculated_R_w, self.calculated_R_values, label='Response Factor R', color='green')
            ax2.set_ylabel("R [Counts / (W/nm*s)]") # Check units based on formula
            ax2.set_title("Calculated Response Factor")
            ax2.legend(fontsize='small')
            ax2.grid(True)
            ax2.set_xlabel("Wavelength (nm)")
            plot_available_r = True
        else:
            ax2.text(0.5, 0.5, "Perform Calculation or Load R Data", horizontalalignment='center', verticalalignment='center', transform=ax2.transAxes)
            ax2.set_xlabel("Wavelength (nm)")


        if not plot_available_inputs and not plot_available_r:
            # If neither input nor R is plottable, show message on top plot
             ax1.text(0.5, 0.5, "Select Inputs and Calculate R", horizontalalignment='center', verticalalignment='center', transform=ax1.transAxes)

        try:
             self.calc_plot_figure.tight_layout() # Adjust layout
        except Exception as e:
             print(f"Warning: tight_layout failed on calc plot: {e}") # Can sometimes fail with empty plots

        self.calc_plot_canvas.draw() # Redraw the canvas


    def calculate_calibrated_spectrum(self):
        """Calculates calibrated spectrum from the last measured spectrum and the calculated R factor."""
        self.update_status("Calculating calibrated spectrum...")
        QApplication.processEvents()

        # --- Input Validation ---
        if self.measured_spectrum_counts is None or self.wavelengths is None:
            QMessageBox.warning(self, "Calculation Error", "No *last acquired* measured spectrum available. Acquire one in the Spectrometer tab.")
            self.update_status("Inverse Calculation Error: Last acquired measured spectrum missing.")
            return
        if self.dark_spectrum_counts is None:
            QMessageBox.warning(self, "Calculation Error", "No *last acquired* dark spectrum available. Acquire one in the Spectrometer tab.")
            self.update_status("Inverse Calculation Error: Last acquired dark spectrum missing.")
            return
        # R data can now be calculated OR loaded
        if self.calculated_R_w is None or self.calculated_R_values is None:
            QMessageBox.warning(self, "Calculation Error", "Response Factor R has not been calculated or loaded. Calculate it or load a saved file in the 'R Calculation & Graphs' tab.")
            self.update_status("Inverse Calculation Error: R factor missing.")
            return
        if self.last_measured_integration_time_ms <= 0:
             QMessageBox.warning(self, "Calculation Error", "Last acquired measured spectrum integration time is invalid.")
             self.update_status("Inverse Calculation Error: Invalid integration time.")
             return
        # Check if the wavelengths of the last acquired data match the wavelengths of the spectrometer
        if self.wavelengths is None or len(self.wavelengths) != len(self.measured_spectrum_counts) or len(self.wavelengths) != len(self.dark_spectrum_counts):
             QMessageBox.warning(self, "Data Error", "Last acquired Measured and Dark spectra data length mismatch with spectrometer wavelengths. Re-acquire both.")
             self.update_status("Inverse Calculation Error: Data length mismatch (Acquired vs Spectrometer).")
             return
        # Check if R wavelengths are available (already checked above, but good practice)
        if self.calculated_R_w is None or len(self.calculated_R_w) == 0:
             QMessageBox.warning(self, "Data Error", "Calculated R data is invalid or empty.")
             self.update_status("Inverse Calculation Error: Invalid R data.")
             return


        try:
            # --- Interpolate Measured and Dark onto R wavelengths ---
            # Assumes Measured and Dark have the same wavelengths (from spectrometer acquisition)
            # Interpolate onto the wavelengths of the calculated R factor
            interpolated_measured_counts = np.interp(self.calculated_R_w, self.wavelengths, self.measured_spectrum_counts)
            interpolated_dark_counts = np.interp(self.calculated_R_w, self.wavelengths, self.dark_spectrum_counts)

            # --- Perform Inverse Calculation ---
            dark_subtracted_counts = np.maximum(interpolated_measured_counts - interpolated_dark_counts, 0)
            # Use the integration time from the LAST MEASURED SPECTRUM ACQUISITION
            integration_time_s_for_inverse_calc = self.last_measured_integration_time_ms / 1000.0 # Renamed for clarity

            self.update_status(f"Calculating calibrated spectrum using integration time: {integration_time_s_for_inverse_calc:.6f} seconds") # Added status update


            # Avoid division by zero or near-zero R values
            calibrated_power_calculated = np.zeros_like(dark_subtracted_counts, dtype=float)
            valid_indices = np.abs(self.calculated_R_values) > 1e-12 # Adjust epsilon as needed
            calibrated_power_calculated[valid_indices] = dark_subtracted_counts[valid_indices] / (self.calculated_R_values[valid_indices] * integration_time_s_for_inverse_calc)

            self.calculated_calibrated_w = self.calculated_R_w.copy() # Wavelengths are the same as R
            self.calculated_calibrated_power = calibrated_power_calculated

            self.update_status("Calibrated spectrum calculation successful.")
            QMessageBox.information(self, "Calculation Complete", "Calibrated Spectrum calculated successfully!")
            self.btn_save_calibrated.setEnabled(True)
            self._update_cie_calc_button_state() # Check if CIE calc button can be enabled
            # Automatically select the calculated spectrum as the input for CIE
            self._use_calculated_spectrum_for_cie() # Call the new method


        except Exception as e:
            print(f"Error during inverse calculation: {e}")
            traceback.print_exc()
            QMessageBox.critical(self, "Calculation Error", f"Calibrated spectrum calculation failed: {str(e)}")
            self.update_status(f"Inverse Calculation Failed: {str(e)}")
            self.calculated_calibrated_w = None
            self.calculated_calibrated_power = None
            self.btn_save_calibrated.setEnabled(False)
            self._update_cie_calc_button_state() # Check if CIE calc button can be enabled


        # --- Update Plot ---
        self._update_inverse_calc_plot()


    def save_response_r(self):
        """Saves the calculated R values to a CSV or TXT file."""
        if self.calculated_R_w is None or self.calculated_R_values is None:
            QMessageBox.warning(self, "Save Error", "No calculated R data available to save.")
            return

        default_name = f"response_factor_R_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        file_filter = "CSV Files (*.csv);;Text Files (*.txt);;All Files (*)"
        output_filepath, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Response Factor R", default_name, file_filter)

        if output_filepath:
            # Determine delimiter and add extension if needed
            if selected_filter == "CSV Files (*.csv)" or output_filepath.lower().endswith('.csv'):
                delimiter = ","
                if not output_filepath.lower().endswith('.csv'): output_filepath += '.csv'
            elif selected_filter == "Text Files (*.txt)" or output_filepath.lower().endswith('.txt'):
                delimiter = "\t"
                if not output_filepath.lower().endswith('.txt'): output_filepath += '.txt'
            else: # Default to CSV if unsure or no extension
                 delimiter = ","
                 if '.' not in os.path.basename(output_filepath): output_filepath += '.csv'

            try:
                header_info="Wavelength(nm),ResponseFactor_R(Counts/(W/nm*s))"
                np.savetxt(output_filepath,
                           np.column_stack((self.calculated_R_w, self.calculated_R_values)),
                           delimiter=delimiter,
                           header=header_info,
                           comments="",
                           fmt='%.8e') # Use scientific notation for potentially large/small R values

                self.update_status(f"Response Factor R saved to {os.path.basename(output_filepath)}")
                QMessageBox.information(self, "Save Successful", f"Response Factor R saved to {os.path.basename(output_filepath)}")
            except Exception as e:
                QMessageBox.critical(self, "Save Error", f"An error occurred while saving the file: {e}")
                self.update_status(f"Error saving R data: {str(e)}")


    def save_calculated_calibrated_spectrum(self):
        """Saves the calculated calibrated spectrum data to a CSV or TXT file."""
        if self.calculated_calibrated_w is None or self.calculated_calibrated_power is None:
            QMessageBox.warning(self, "Save Error", "No calculated calibrated spectrum data available to save.")
            return

        default_name = f"calibrated_spectrum_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        file_filter = "CSV Files (*.csv);;Text Files (*.txt);;All Files (*)"
        output_filepath, selected_filter = QFileDialog.getSaveFileName(
            self, "Save Calculated Calibrated Spectrum", default_name, file_filter)

        if output_filepath:
            # Determine delimiter and add extension if needed
            if selected_filter == "CSV Files (*.csv)" or output_filepath.lower().endswith('.csv'):
                delimiter = ","
                if not output_filepath.lower().endswith('.csv'): output_filepath += '.csv'
            elif selected_filter == "Text Files (*.txt)" or output_filepath.lower().endswith('.txt'):
                delimiter = "\t"
                if not output_filepath.lower().endswith('.txt'): output_filepath += '.txt'
            else: # Default to CSV if unsure or no extension
                 delimiter = ","
                 if '.' not in os.path.basename(output_filepath): output_filepath += '.csv'

            try:
                header_info="Wavelength(nm),CalibratedPower(W/nm)"
                np.savetxt(output_filepath,
                           np.column_stack((self.calculated_calibrated_w, self.calculated_calibrated_power)),
                           delimiter=delimiter,
                           header=header_info,
                           comments="",
                           fmt='%.8e') # Use scientific notation

                self.update_status(f"Calculated calibrated spectrum saved to {os.path.basename(output_filepath)}")
                QMessageBox.information(self, "Save Successful", f"Calculated calibrated spectrum saved to {os.path.basename(output_filepath)}")
            except Exception as e:
                QMessageBox.critical(self, "Save Error", f"An error occurred while saving the file: {e}")
                self.update_status(f"Error saving calibrated spectrum data: {str(e)}")


    # --- CIE XYZ Calculation Methods ---
    def _use_calculated_spectrum_for_cie(self):
        """Sets the input spectrum for CIE calculation to the last calculated calibrated spectrum."""
        if self.calculated_calibrated_w is not None and self.calculated_calibrated_power is not None:
            self.cie_input_w = self.calculated_calibrated_w.copy()
            self.cie_input_power = self.calculated_calibrated_power.copy()
            self.lbl_cie_input_status.setText("Input Spectrum: Using last Calculated Calibrated Spectrum")
            self.line_cie_spectrum_file.setText("[Using Calculated Calibrated Spectrum]") # Indicate calculated data is used
            self.update_status("Selected last calculated calibrated spectrum for CIE calculation.")
            self._update_cie_plot() # Update plot to show the selected data
        else:
            QMessageBox.warning(self, "Data Missing", "No calculated calibrated spectrum available.")
            self.cie_input_w = None
            self.cie_input_power = None
            self.lbl_cie_input_status.setText("Input Spectrum: - (Calculated Not Available)")
            self.line_cie_spectrum_file.clear()
            self._update_cie_plot() # Update plot to show no data selected


    def _browse_cie_spectrum_file(self):
        """Browses for a spectrum file (W/nm) to use for CIE calculation."""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Select Spectrum File for CIE (W/nm)", "", "Spectrum Files (*.csv *.txt);;All Files (*)")
        if filepath:
            self.line_cie_spectrum_file.setText(filepath)
            # Get the number of header rows to skip and the manual delimiter from the CIE tab specific inputs
            skip_rows = self.spin_cie_spectrum_skip_header.value()
            manual_delim = self.line_cie_spectrum_delimiter.text()
            if manual_delim == "": manual_delim = None # Pass None if the box is empty

            # Load spectrum data (expecting 2 columns: Wavelength, Power)
            w, power = load_spectrum_data(filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)

            if w is not None and power is not None:
                self.cie_input_w = w
                self.cie_input_power = power
                self.lbl_cie_input_status.setText(f"Input Spectrum: Loaded from file ({os.path.basename(filepath)})")
                self.update_status(f"Loaded Input Spectrum file for CIE: {os.path.basename(filepath)} ({len(w)} points), skipped {skip_rows} rows.")
                self._update_cie_plot() # Update plot with loaded spectrum
                self._update_cie_calc_button_state() # Check if CIE calc button can be enabled
            else:
                 # Error message is shown by load_spectrum_data
                 self.cie_input_w = None
                 self.cie_input_power = None
                 self.lbl_cie_input_status.setText("Input Spectrum: - (Load Failed)")
                 self._update_cie_plot() # Update plot to show load failed
                 self._update_cie_calc_button_state() # Check if CIE calc button can be enabled
                 # Don't clear the line edits so user can adjust and try again


    def _browse_cmf_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Select CIE CMF File (Wavelength, x̄, ȳ, z̄)", "", "Spectrum Files (*.csv *.txt);;All Files (*)")
        if filepath:
            self.line_cmf_file.setText(filepath)
            # Get the number of header rows to skip and the manual delimiter from the CIE tab specific inputs
            skip_rows = self.spin_cmf_skip_header.value()
            manual_delim = self.line_cmf_delimiter.text()
            if manual_delim == "": manual_delim = None # Pass None if the box is empty

            # Load CMF data (expecting 4 columns)
            w, x, y, z = load_cmf_data(filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)

            if w is not None and x is not None and y is not None and z is not None:
                self.cmf_w = w
                self.cmf_x_bar = x
                self.cmf_y_bar = y
                self.cmf_z_bar = z
                self.lbl_cmf_status.setText(f"CMF File: Loaded ({os.path.basename(filepath)}, {len(w)} points)")
                self.update_status(f"Loaded CMF file: {os.path.basename(filepath)} ({len(w)} points), skipped {skip_rows} rows.")
                self._update_cie_plot() # Update plot with loaded CMFs
                self._update_cie_calc_button_state() # Check if CIE calc button can be enabled
            else:
                 # Error message is shown by load_cmf_data
                 self.cmf_w = None
                 self.cmf_x_bar = None
                 self.cmf_y_bar = None
                 self.cmf_z_bar = None
                 self.lbl_cmf_status.setText("CMF File: - (Load Failed)")
                 self._update_cie_plot() # Update plot to show load failed
                 self._update_cie_calc_button_state() # Check if CIE calc button can be enabled
                 # Don't clear the line edits so user can adjust and try again

    def _browse_rgb_cmf_file(self):
        """Browses for an RGB CMF file."""
        filepath, _ = QFileDialog.getOpenFileName(self, "Selecionar Arquivo CMF para RGB", "", "Spectrum Files (*.csv *.txt);;All Files (*)")
        if filepath:
            self.line_rgb_cmf_file.setText(filepath)
            skip_rows = self.spin_rgb_cmf_skip_header.value()
            manual_delim = self.line_rgb_cmf_delimiter.text() or None
            
            # We can reuse the load_cmf_data function as the format is similar (W, C1, C2, C3)
            w, r, g, b = load_cmf_data(filepath, skip_header_rows=skip_rows, manual_delimiter=manual_delim)
            
            if w is not None:
                self.rgb_cmf_w = w
                self.rgb_cmf_r_bar = r
                self.rgb_cmf_g_bar = g
                self.rgb_cmf_b_bar = b
                self.lbl_rgb_cmf_status.setText(f"CMF RGB: Carregado ({os.path.basename(filepath)})")
                self.btn_calculate_direct_rgb.setEnabled(True)
            else:
                self.lbl_rgb_cmf_status.setText("CMF RGB: - (Falha ao carregar)")
                self.btn_calculate_direct_rgb.setEnabled(False)

    def calculate_direct_rgb(self):
        """Calculates RGB values directly by integrating the spectrum with RGB CMFs."""
        self.update_status("Calculando RGB direto...")
        if self.cie_input_w is None or self.rgb_cmf_w is None:
            QMessageBox.warning(self, "Dados Faltando", "É necessário carregar o espectro de entrada e o arquivo CMF para RGB.")
            return

        try:
            # --- Interpolate data to a common wavelength range ---
            min_w = max(self.cie_input_w.min(), self.rgb_cmf_w.min())
            max_w = min(self.cie_input_w.max(), self.rgb_cmf_w.max())
            common_w = np.arange(min_w, max_w, 1.0)

            interp_power = np.interp(common_w, self.cie_input_w, self.cie_input_power)
            interp_r_bar = np.interp(common_w, self.rgb_cmf_w, self.rgb_cmf_r_bar)
            interp_g_bar = np.interp(common_w, self.rgb_cmf_w, self.rgb_cmf_g_bar)
            interp_b_bar = np.interp(common_w, self.rgb_cmf_w, self.rgb_cmf_b_bar)

            # --- Integrate to get raw R, G, B values ---
            R_raw = np.trapz(interp_power * interp_r_bar, common_w)
            G_raw = np.trapz(interp_power * interp_g_bar, common_w)
            B_raw = np.trapz(interp_power * interp_b_bar, common_w)

            # --- Normalize and scale to 0-255 ---
            # A simple normalization: scale the maximum of (R,G,B) to 255
            rgb_raw = np.array([R_raw, G_raw, B_raw])
            if rgb_raw.max() > 0:
                rgb_scaled = (rgb_raw / rgb_raw.max()) * 255
            else:
                rgb_scaled = np.zeros(3)
            
            self.direct_R, self.direct_G, self.direct_B = np.clip(rgb_scaled, 0, 255).astype(int)

            # --- Update UI ---
            self.lbl_direct_R.setText(f"R Direto: {self.direct_R}")
            self.lbl_direct_G.setText(f"G Direto: {self.direct_G}")
            self.lbl_direct_B.setText(f"B Direto: {self.direct_B}")
            self.update_status("Cálculo de RGB direto concluído.")

        except Exception as e:
            QMessageBox.critical(self, "Erro de Cálculo", f"Falha no cálculo direto de RGB: {e}")
            traceback.print_exc()


    def _update_cie_calc_button_state(self):
        """Enables/Disables the CIE XYZ calculation button based on data availability."""
        # CIE calculation requires an input spectrum (either calculated or loaded) AND loaded CMFs
        input_spectrum_available = (self.cie_input_w is not None and self.cie_input_power is not None)
        cmf_available = (self.cmf_w is not None and self.cmf_x_bar is not None and self.cmf_y_bar is not None and self.cmf_z_bar is not None)

        self.btn_calculate_xyz.setEnabled(input_spectrum_available and cmf_available)
        # Also enable the "Use Calculated" button if the calculated spectrum is available
        self.btn_use_calculated_cie.setEnabled(self.calculated_calibrated_w is not None and self.calculated_calibrated_power is not None)


    def calculate_xyz(self):
        """Calculates CIE XYZ, xy chromaticity, CIELAB, and sRGB from input spectrum and CMFs."""
        self.update_status("Calculating CIE values...") # Updated status text
        QApplication.processEvents()

        # --- Get Input Spectrum Data ---
        input_w = self.cie_input_w
        input_power = self.cie_input_power

        # --- Input Validation ---
        if input_w is None or input_power is None:
            QMessageBox.warning(self, "Calculation Error", "No input spectrum available for CIE calculation. Please load a spectrum file or use the calculated calibrated spectrum.")
            self.update_status("CIE Calculation Error: Input spectrum missing.")
            # Clear previous results on failure
            self.calculated_X = self.calculated_Y = self.calculated_Z = None
            self.calculated_x = self.calculated_y = None
            self.calculated_L = self.calculated_a = self.calculated_b = None
            self.calculated_R_srgb = self.calculated_G_srgb = self.calculated_B_srgb = None
            self._update_cie_results_display() # Update display to show cleared values
            return

        if self.cmf_w is None or self.cmf_x_bar is None or self.cmf_y_bar is None or self.cmf_z_bar is None:
            QMessageBox.warning(self, "Calculation Error", "CIE CMF data not loaded. Load a CMF file.")
            self.update_status("CIE Calculation Error: CMF data missing.")
            # Clear previous results on failure
            self.calculated_X = self.calculated_Y = self.calculated_Z = None
            self.calculated_x = self.calculated_y = None
            self.calculated_L = self.calculated_a = self.calculated_b = None
            self.calculated_R_srgb = self.calculated_G_srgb = self.calculated_B_srgb = None
            self._update_cie_results_display() # Update display to show cleared values
            return

        try:
            # --- Determine Common Wavelength Range ---
            min_w = max(input_w.min(), self.cmf_w.min())
            max_w = min(input_w.max(), self.cmf_w.max())

            if min_w >= max_w:
                QMessageBox.warning(self, "Data Error", f"Wavelength ranges of Input Spectrum ({input_w.min():.1f}-{input_w.max():.1f} nm) and CMFs ({self.cmf_w.min():.1f}-{self.cmf_w.max():.1f} nm) do not overlap sufficiently for calculation.")
                self.update_status("CIE Calculation Error: Wavelength ranges do not overlap.")
                # Clear previous results
                self.calculated_X = self.calculated_Y = self.calculated_Z = None
                self.calculated_x = self.calculated_y = None
                self.calculated_L = self.calculated_a = self.calculated_b = None
                self.calculated_R_srgb = self.calculated_G_srgb = self.calculated_B_srgb = None
                self._update_cie_results_display() # Update display to show cleared values
                return

            # --- Create Common Wavelength Grid (1nm steps) ---
            # Use the step size from the input spectrum if possible, otherwise default to 1nm
            if len(input_w) > 1:
                 step_size = np.mean(np.diff(input_w))
                 # Round step size to nearest 0.1 or 1 for cleaner grid if needed
                 if step_size < 0.5: step_size = 0.1 # Use 0.1nm steps for high resolution data
                 else: step_size = 1.0 # Default to 1nm steps
            else:
                 step_size = 1.0 # Default if only one point

            common_w = np.arange(min_w, max_w + step_size/2.0, step_size) # Add half step to include endpoint

            if len(common_w) < 2:
                 QMessageBox.warning(self, "Data Error", f"Common wavelength grid could not be generated in range {min_w:.1f}-{max_w:.1f} nm with step {step_size:.1f} nm.")
                 self.update_status("CIE Calculation Error: Could not generate common wavelength grid.")
                 # Clear previous results
                 self.calculated_X = self.calculated_Y = self.calculated_Z = None
                 self.calculated_x = self.calculated_y = None
                 self.calculated_L = self.calculated_a = self.calculated_b = None
                 self.calculated_R_srgb = self.calculated_G_srgb = self.calculated_B_srgb = None
                 self._update_cie_results_display() # Update display to show cleared values
                 return


            # --- Interpolate Data onto Common Grid ---
            interp_power = np.interp(common_w, input_w, input_power)
            interp_x_bar = np.interp(common_w, self.cmf_w, self.cmf_x_bar)
            interp_y_bar = np.interp(common_w, self.cmf_w, self.cmf_y_bar)
            interp_z_bar = np.interp(common_w, self.cmf_w, self.cmf_z_bar)


            # --- Perform Integration (Summation) ---
            # The formula is integral(L(lambda) * CMF(lambda) dlambda)
            # Since L(lambda) is in W/nm, the integral result will be in Watts.
            X = np.trapz(interp_power * interp_x_bar, common_w)
            Y = np.trapz(interp_power * interp_y_bar, common_w)
            Z = np.trapz(interp_power * interp_z_bar, common_w)

            # --- Store XYZ Results ---
            self.calculated_X = X
            self.calculated_Y = Y
            self.calculated_Z = Z

            # --- Calculate Chromaticity Coordinates ---
            sum_XYZ = X + Y + Z
            if sum_XYZ > 1e-12: # Avoid division by zero or near-zero
                x = X / sum_XYZ
                y = Y / sum_XYZ
                # z = Z / sum_XYZ # z = 1 - x - y
            else:
                x = float('nan') # Not a Number
                y = float('nan')

            # --- Store xy Results ---
            self.calculated_x = x
            self.calculated_y = y

            # --- Calculate CIELAB ---
            # Reference white point (D65 Illuminant, 2 degree observer)
            # These values are standard for D65.
            Xn_d65 = 95.047
            Yn_d65 = 100.000
            Zn_d65 = 108.883

            # Normalize XYZ values by the reference white point
            X_norm = X / Xn_d65
            Y_norm = Y / Yn_d65
            Z_norm = Z / Zn_d65

            # Apply the f(t) transformation
            fx = cielab_f(X_norm)
            fy = cielab_f(Y_norm)
            fz = cielab_f(Z_norm)

            # Calculate L*, a*, b*
            L = 116 * fy - 16
            a = 500 * (fx - fy)
            b = 200 * (fy - fz)

            # --- Store CIELAB Results ---
            self.calculated_L = L
            self.calculated_a = a
            self.calculated_b = b


            # --- Calculate sRGB (based on chromaticity and fixed luminance Y=100) ---
            # Reconstruct XYZ values assuming a fixed luminance (Y=100) but the measured chromaticity
            X_srgb_input = float('nan')
            Y_srgb_input = 100.0 # Fixed luminance for sRGB calculation
            Z_srgb_input = float('nan')

            if not np.isnan(x) and not np.isnan(y) and y > 1e-12: # Ensure valid chromaticity and non-zero y
                 X_srgb_input = (x / y) * Y_srgb_input
                 Z_srgb_input = ((1 - x - y) / y) * Y_srgb_input
            else:
                 # If chromaticity is invalid, sRGB is also invalid
                 self.calculated_R_srgb = float('nan')
                 self.calculated_G_srgb = float('nan')
                 self.calculated_B_srgb = float('nan')
                 self._update_cie_results_display()
                 self.update_status("CIE Calculation Warning: Invalid chromaticity for sRGB calculation.")
                 QMessageBox.warning(self, "Calculation Warning", "Invalid chromaticity coordinates (x, y) for sRGB calculation. Check input data and CMFs.")
                 # Skip the rest of the sRGB calculation
                 return


            # Convert XYZ (D65) to linear sRGB
            # Standard transformation matrix
            M = np.array([
                [ 3.2406, -1.5372, -0.4986],
                [-0.9689,  1.8758,  0.0415],
                [ 0.0557, -0.2040,  1.0570]
            ])

            # Create a column vector from the reconstructed XYZ values (scaled to 0-100 range)
            XYZ_srgb_vector = np.array([[X_srgb_input], [Y_srgb_input], [Z_srgb_input]])

            # The sRGB matrix expects input XYZ normalized to the range 0-100.
            # Our reconstructed XYZ is already in this range (Y=100), so we normalize by 100.
            XYZ_srgb_normalized = XYZ_srgb_vector / 100.0 # Normalize to 0-1 range relative to white point

            # Calculate linear RGB (0-1 range)
            linear_RGB = np.dot(M, XYZ_srgb_normalized)

            # Extract individual linear components
            R_linear = linear_RGB[0, 0]
            G_linear = linear_RGB[1, 0]
            B_linear = linear_RGB[2, 0]

            # Apply sRGB gamma correction and clamp to 0-1 range
            R_srgb_norm = max(0, min(1, srgb_gamma_correction(R_linear)))
            G_srgb_norm = max(0, min(1, srgb_gamma_correction(G_linear)))
            B_srgb_norm = max(0, min(1, srgb_gamma_correction(B_linear)))

            # Scale to 0-255 range and convert to integer
            R_srgb_255 = round(R_srgb_norm * 255)
            G_srgb_255 = round(G_srgb_norm * 255)
            B_srgb_255 = round(B_srgb_norm * 255)

            # --- Store sRGB Results ---
            self.calculated_R_srgb = R_srgb_255
            self.calculated_G_srgb = G_srgb_255
            self.calculated_B_srgb = B_srgb_255


            # --- Update Display Labels ---
            self._update_cie_results_display() # Call helper to update all result labels

            self.update_status("CIE, L*a*b*, and sRGB calculations successful.")
            QMessageBox.information(self, "Calculation Complete",
                                    f"CIE XYZ: X={X:.4f}, Y={Y:.4f}, Z={Z:.4f}\n"
                                    f"Chromaticity: x={x:.4f}, y={y:.4f}\n"
                                    f"CIELAB: L*={L:.4f}, a*={a:.4f}, b*={b:.4f}\n"
                                    f"sRGB (Y=100): R={R_srgb_255}, G={G_srgb_255}, B={B_srgb_255}") # Updated message


        except Exception as e:
            print(f"Error during CIE calculation: {e}")
            traceback.print_exc()
            QMessageBox.critical(self, "Calculation Error", f"Color calculation failed: {str(e)}")
            self.update_status(f"Color Calculation Failed: {str(e)}")
            # Clear results on failure
            self.calculated_X = self.calculated_Y = self.calculated_Z = None
            self.calculated_x = self.calculated_y = None
            self.calculated_L = self.calculated_a = self.calculated_b = None
            self.calculated_R_srgb = self.calculated_G_srgb = self.calculated_B_srgb = None
            self._update_cie_results_display() # Update display to show cleared values


        # --- Update Plot ---
        self._update_cie_plot()

    def _update_cie_results_display(self):
         """Updates all the result labels in the CIE tab."""
         # Update XYZ and xy
         self.lbl_X.setText(f"X: {self.calculated_X:.4f}" if self.calculated_X is not None else "X:")
         self.lbl_Y.setText(f"Y: {self.calculated_Y:.4f}" if self.calculated_Y is not None else "Y:")
         self.lbl_Z.setText(f"Z: {self.calculated_Z:.4f}" if self.calculated_Z is not None else "Z:")
         self.lbl_x.setText(f"x: {self.calculated_x:.4f}" if self.calculated_x is not None and not np.isnan(self.calculated_x) else "x:")
         self.lbl_y.setText(f"y: {self.calculated_y:.4f}" if self.calculated_y is not None and not np.isnan(self.calculated_y) else "y:")

         # Update CIELAB
         self.lbl_L.setText(f"L*: {self.calculated_L:.4f}" if self.calculated_L is not None else "L*:")
         self.lbl_a.setText(f"a*: {self.calculated_a:.4f}" if self.calculated_a is not None else "a*:")
         self.lbl_b.setText(f"b*: {self.calculated_b:.4f}" if self.calculated_b is not None else "b*:")

         # Update sRGB
         # Handle potential NaN values from sRGB calculation
         r_text = str(self.calculated_R_srgb) if self.calculated_R_srgb is not None and not np.isnan(self.calculated_R_srgb) else "-"
         g_text = str(self.calculated_G_srgb) if self.calculated_G_srgb is not None and not np.isnan(self.calculated_G_srgb) else "-"
         b_text = str(self.calculated_B_srgb) if self.calculated_B_srgb is not None and not np.isnan(self.calculated_B_srgb) else "-"

         self.lbl_R_srgb.setText(f"sRGB R: {r_text}")
         self.lbl_G_srgb.setText(f"sRGB G: {g_text}")
         self.lbl_B_srgb.setText(f"sRGB B: {b_text}")


    def _update_cie_plot(self):
        """Updates the Matplotlib plot on the CIE XYZ tab."""
        if not hasattr(self, 'cie_plot_ax'): return # Plot not ready yet

        self.cie_plot_ax.cla() # Clear previous plots

        plot_available = False

        # Plot Input Spectrum (either calculated or loaded)
        if self.cie_input_w is not None and self.cie_input_power is not None:
            self.cie_plot_ax.plot(self.cie_input_w, self.cie_input_power, label='Input Spectrum (W/nm)', color='purple', alpha=0.8)
            plot_available = True
        elif self.calculated_calibrated_w is not None and self.calculated_calibrated_power is not None:
             # If no specific CIE input is selected, but a calibrated spectrum exists, show that
             self.cie_plot_ax.plot(self.calculated_calibrated_w, self.calculated_calibrated_power, label='Calculated Calibrated Spectrum (W/nm)', color='gray', linestyle=':', alpha=0.8)
             # Note: This is just for visualization if no explicit input is chosen yet.
             # The calculation itself will only use cie_input_w/power.


        # Plot CMFs (if available)
        if self.cmf_w is not None and self.cmf_x_bar is not None and self.cmf_y_bar is not None and self.cmf_z_bar is not None:
            # Scale CMFs for visual comparison if input spectrum is available
            scale_factor = 1.0
            power_data = self.cie_input_power if self.cie_input_power is not None else self.calculated_calibrated_power # Use selected or calculated for scaling
            power_w = self.cie_input_w if self.cie_input_w is not None else self.calculated_calibrated_w # Use selected or calculated for scaling

            if power_data is not None and len(power_data) > 0 and np.nanmax(power_data) > 0:
                 max_power = np.nanmax(power_data)
                 # Find max CMF value in overlapping range for better scaling
                 min_w = max(power_w.min(), self.cmf_w.min()) if power_w is not None else self.cmf_w.min()
                 max_w = min(power_w.max(), self.cmf_w.max()) if power_w is not None else self.cmf_w.max()
                 cmf_indices = np.where((self.cmf_w >= min_w) & (self.cmf_w <= max_w))
                 if len(cmf_indices[0]) > 0:
                      max_cmf = max(np.nanmax(self.cmf_x_bar[cmf_indices]), np.nanmax(self.cmf_y_bar[cmf_indices]), np.nanmax(self.cmf_z_bar[cmf_indices]))
                      if max_cmf > 1e-12 and np.isfinite(max_power) and np.isfinite(max_cmf):
                            scale_factor = max_power / max_cmf
                      else:
                           print("Warning: Could not determine CMF scaling factor.") # Debug print
                 else:
                      print("Warning: No overlap between input spectrum and CMF wavelengths for scaling.") # Debug print


            self.cie_plot_ax.plot(self.cmf_w, self.cmf_x_bar * scale_factor, label='x̄ (Scaled)', linestyle='--', color='red', alpha=0.7)
            self.cie_plot_ax.plot(self.cmf_w, self.cmf_y_bar * scale_factor, label='ȳ (Scaled)', linestyle='--', color='green', alpha=0.7)
            self.cie_plot_ax.plot(self.cmf_w, self.cmf_z_bar * scale_factor, label='z̄ (Scaled)', linestyle='--', color='blue', alpha=0.7)
            plot_available = True
        elif self.cmf_w is not None: # Plot unscaled CMFs if input spectrum is not available
             self.cie_plot_ax.plot(self.cmf_w, self.cmf_x_bar, label='x̄', linestyle='--', color='red', alpha=0.7)
             self.cie_plot_ax.plot(self.cmf_w, self.cmf_y_bar, label='ȳ', linestyle='--', color='green', alpha=0.7)
             self.cie_plot_ax.plot(self.cmf_w, self.cmf_z_bar, label='z̄', linestyle='--', color='blue', alpha=0.7)
             plot_available = True


        if not plot_available:
            self.cie_plot_ax.text(0.5, 0.5, "Load CMFs and Input Spectrum", horizontalalignment='center', verticalalignment='center', transform=self.cie_plot_ax.transAxes)


        self.cie_plot_ax.set_xlabel("Wavelength (nm)")
        self.cie_plot_ax.set_ylabel("Power (W/nm)") # Y-axis label is power as input is W/nm
        self.cie_plot_ax.set_title("Input Spectrum and CMFs") # Updated title
        self.cie_plot_ax.legend(fontsize='small')
        self.cie_plot_ax.grid(True)

        try:
             self.cie_plot_figure.tight_layout() # Adjust layout
        except Exception as e:
             print(f"Warning: tight_layout failed on CIE plot: {e}") # Can sometimes fail with empty plots


        self.cie_plot_canvas.draw() # Redraw the canvas


    # --- Utility Methods ---
    def update_status(self, message):
        """Safely update the status bar message."""
        # Use signal if calling from non-GUI thread, direct call if from GUI thread
        # For simplicity here, assuming calls are from GUI thread or using QMetaObject later if needed
        # self.status_updated.emit(f"{datetime.now().strftime('%H:%M:%S')}: {message}")
        print(f"STATUS: {message}") # Also print to console
        # Ensure status_bar exists before trying to update it
        if hasattr(self, 'status_bar') and self.status_bar is not None:
             self.status_bar.showMessage(f"{datetime.now().strftime('%H:%M:%S')}: {message}", 10000) # Show for 10s
        else:
             print(f"Status bar not available. Message: {message}")


    # --- Cleanup ---
    def closeEvent(self, event):
        """Clean up resources when closing the application."""
        self.update_status("Closing application...")

        # Disconnect Arduino
        if self.arduino_serial and self.arduino_serial.isOpen():
            print("Closing Arduino connection...")
            self.disconnect_arduino() # Use the existing disconnect logic

        # Close Spectrometer
        if hasattr(self, 'spec') and self.spec is not None:
            try:
                self.spec.close()
                print("Spectrometer closed.")
                self.update_status("Spectrometer closed.")
            except Exception as e:
                print(f"Error closing spectrometer: {e}")
                self.update_status(f"Error closing spectrometer: {str(e)}")

        print("Exiting.")
        event.accept() # Accept the close event

# === Main Execution ===
if __name__ == "__main__":
    # Ensures scaling is correct on HighDPI displays
    if hasattr(Qt, 'AA_EnableHighDpiScaling'):
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    if hasattr(Qt, 'AA_UseHighDpiPixmaps'):
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    # app.setStyle('Fusion') # Optional styling

    window = CombinedApp()
    window.show()
    sys.exit(app.exec_())
