import matplotlib
matplotlib.use('TkAgg')
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ---------------------------------------------------
# Circuit Parameters (Constants)
# ---------------------------------------------------
# Resistors [Ohms]
R_1, R_2, R_3 = 999.4, 985.8, 974.3

# Capacitors [Farads]
C_1, C_2, C_3, C_4 = 1.01e-9, 1.01e-9, 0.97e-9, 0.97e-9

# Inductors [Henries]
L_1, L_2, L_3 = 214.7e-3, 215.4e-3, 215.3e-3


# Measured resonance frequencies [Hz]
RES_1 = 50105
RES_2 = 92650
RES_3 = 121069

# Average resistances for specific circuit configurations
AVG_R_123 = (R_1 + R_2 + R_3) / 3
AVG_R_12 = (R_1 + R_2) / 2

# ---------------------------------------------------
# Theoretical Calculations
# ---------------------------------------------------
# Note: RES_1 , RES_2, RES_3 are angular frequencies (red/s).
# We convert them to frequencies (Hz) for plotting and fitting.
f_res_1 = RES_1 / (2 * np.pi)
f_res_2 = RES_2 / (2 * np.pi)
f_res_3 = RES_3 / (2 * np.pi)

theoretic_omega_plus = 1 / np.sqrt(L_1 * C_1)
theoretic_omega_minus = np.sqrt((1 / L_1) * ((1 / C_1) + (2 / C_3)))
theoretic_alpha = R_1 / (2 * L_1)

# ---------------------------------------------------
# Mathematical Models (Fitting Functions)
# ---------------------------------------------------

# Define the fitting function
def fit_cosine(t, A, omega, phi):
    """Cosine function to extract amplitude from raw time-domain voltage data."""
    return A * np.cos(omega * t + phi)
def lorentzian(f, A, alpha, f_0):
    """Lorenzian profile to fit the resonance curves."""
    omega = 2 * np.pi * f
    omega_0 = 2 * np.pi * f_0 # Convert the fitted resonance to rad/s
    return A / np.sqrt(0.25 * alpha ** 2 + ((omega ** 2 - omega_0 ** 2) / omega) ** 2)

# ---------------------------------------------------
# Data Storage Initialization
# ---------------------------------------------------
frequencies_hz = []

# Lists to store the extracted amplitudes for the 3 normal modes
amplitudes_mode_1 = []
amplitudes_mode_2 = []
amplitudes_mode_3 = []

# ---------------------------------------------------------
# Data Processing Loop (ETL & Transformation)
# ---------------------------------------------------------
# Dynamically load all CSV files from the sample_data folder
data_folder = "./sample_data"
csv_files = glob.glob(os.path.join(data_folder, "*.csv"))

# Helper function to sort files numerically by the frequency in their filename
def extract_freq(filepath):
    filename = os.path.basename(filepath)
    freq_str = filename.replace('.csv', '')
    return float(freq_str)

csv_files.sort(key=extract_freq)

print(f"Found {len(csv_files)} data files. Processing...")

for file_path in csv_files:
    # 1. Extract frequency from filename [kHz] and convert to [Hz]
    freq_khz = extract_freq(file_path)
    freq_hz = freq_khz * 1000

    # 2. Load data (skipping the second row to avoid reading unit strings)
    data = pd.read_csv(file_path, skiprows=[1], usecols=[3, 4, 5, 6, 7])

    # Extract voltage columns
    time = data.iloc[:, 0]
    V_1 = data.iloc[:, 2]
    V_12 = data.iloc[:, 3]
    V_123 = data.iloc[:, 4] / 10.0

    # 3. Calculate individual currents using Ohm's law and average resistances
    I_1 = V_1 / R_1
    I_12 = V_12 / AVG_R_12
    I_123 = V_123 / AVG_R_123

    I_2 = I_12 - I_1
    I_3 = I_123 - I_1 - I_2

    # 4. Transform to Normal Modes (linear combinations based on eigenvectors)
    mode_1_current = 0.5 * I_1 + 0.71 * I_2 + 0.5 * I_3
    mode_2_current = -0.72 * I_1 + 0.03 * I_2 + 0.69 * I_3
    mode_3_current = 0.48 * I_1 - 0.71 * I_2 + 0.52 * I_3

    # 5. Fit the cosine function to extract the maximum amplitude for each mode
    # Initial guess: [Amplitude (max value), angular frequency (2*pi*f), phase (0)]
    params_mode_1, _ = curve_fit(fit_cosine, time, mode_1_current, p0=[max(mode_1_current), 2 * np.pi * freq_hz, 0])
    params_mode_2, _ = curve_fit(fit_cosine, time, mode_2_current, p0=[max(mode_2_current), 2 * np.pi * freq_hz, 0])
    params_mode_3, _ = curve_fit(fit_cosine, time, mode_3_current, p0=[max(mode_3_current), 2 * np.pi * freq_hz, 0])

    # 6. Store the extracted amplitudes (absolute value) and the current frequency
    frequencies_hz.append(freq_hz)
    amplitudes_mode_1.append(abs(params_mode_1[0]))
    amplitudes_mode_2.append(abs(params_mode_2[0]))
    amplitudes_mode_3.append(abs(params_mode_3[0]))

# 7. Convert the frequencies list to a numpy array for further mathematical operations
frequencies_hz = np.array(frequencies_hz)

# ---------------------------------------------------------
# Resonance Modeling (Lorentzian Fit)
# ---------------------------------------------------------
# Generate a smooth frequency array for plotting the theoretical/fitted curves
f_smooth = np.linspace(min(frequencies_hz), max(frequencies_hz), 1000)

# Fit Lorentzian to Mode 1
# Initial guess (p0) = [Amplitude_guess, alpha_guess, resonance_freq_guess]
p0_mode_1 = [max(amplitudes_mode_1), theoretic_alpha, f_res_1]
params_lor_1, _ = curve_fit(lorentzian, frequencies_hz, amplitudes_mode_1, p0=p0_mode_1)
fit_curve_1 = lorentzian(f_smooth, *params_lor_1)

# Fit Lorentzian to Mode 2
p0_mode_2 = [max(amplitudes_mode_2), theoretic_alpha, f_res_2]
params_lor_2, _ = curve_fit(lorentzian, frequencies_hz, amplitudes_mode_2, p0=p0_mode_2)
fit_curve_2 = lorentzian(f_smooth, *params_lor_2)

# Fit Lorentzian to Mode 3
p0_mode_3 = [max(amplitudes_mode_3), theoretic_alpha, f_res_3]
params_lor_3, _ = curve_fit(lorentzian, frequencies_hz, amplitudes_mode_3, p0=p0_mode_3)
fit_curve_3 = lorentzian(f_smooth, *params_lor_3)

# Print the extracted resonance frequencies compared to theoretical
print("\n--- Resonance Results ---")
print(f"Mode 1 - Fitted Res: {abs(params_lor_1[2]):.2f} Hz | Theoretical: {f_res_1:.2f} Hz")
print(f"Mode 2 - Fitted Res: {abs(params_lor_2[2]):.2f} Hz | Theoretical: {f_res_2:.2f} Hz")
print(f"Mode 3 - Fitted Res: {abs(params_lor_3[2]):.2f} Hz | Theoretical: {f_res_3:.2f} Hz")

# ---------------------------------------------------------
# Visualization (Matplotlib)
# ---------------------------------------------------------
plt.figure(figsize=(10, 12))

# Plot Mode 1
plt.subplot(3, 1, 1)
plt.plot(frequencies_hz / 1000, amplitudes_mode_1, 'o', label="Measured Data (Mode 1)", color='green', markersize=4)
plt.plot(f_smooth / 1000, fit_curve_1, '--', label="Lorentzian Fit", color='darkgreen')
plt.ylabel("Amplitude [A]", fontsize=12)
plt.title("Normal Modes Resonance Analysis", fontsize=14)
plt.legend()
plt.grid(True)

# Plot Mode 2
plt.subplot(3, 1, 2)
plt.plot(frequencies_hz / 1000, amplitudes_mode_2, 'o', label="Measured Data (Mode 2)", color='purple', markersize=4)
plt.plot(f_smooth / 1000, fit_curve_2, '--', label="Lorentzian Fit", color='indigo')
plt.ylabel("Amplitude [A]", fontsize=12)
plt.legend()
plt.grid(True)

# Plot Mode 3
plt.subplot(3, 1, 3)
plt.plot(frequencies_hz / 1000, amplitudes_mode_3, 'o', label="Measured Data (Mode 3)", color='brown', markersize=4)
plt.plot(f_smooth / 1000, fit_curve_3, '--', label="Lorentzian Fit", color='darkred')
plt.xlabel("Frequency [KHz]", fontsize=12)
plt.ylabel("Amplitude [A]", fontsize=12)
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()