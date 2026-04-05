import os
import glob
import matplotlib
matplotlib.use('TkAgg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

# ---------------------------------------------------------
# Circuit Parameters (Constants)
# ---------------------------------------------------------
# Resistors [Ohms]
R_1, R_2, R_3 = 999.4, 985.8, 974.3

# Inductors [Henries]
L_1, L_2, L_3 = 214.7e-3, 215.4e-3, 215.3e-3

# Average resistances
AVG_R_123 = (R_1 + R_2 + R_3) / 3
AVG_R_12 = (R_1 + R_2) / 2

## Average Inductance [Henries]
AVG_L_123 = (L_1 + L_2 + L_3) / 3

# Theoretical damping factor
theoretic_alpha = AVG_R_123 / (2 * AVG_L_123)

# ---------------------------------------------------------
# Mathematical Models
# ---------------------------------------------------------
def fit_cosine(t, A, omega, phi):
    """Cosine function to extract amplitude from raw data."""
    return A * np.cos(omega * t + phi)

def lorentzian(f, A, alpha, f_0):
    """Lorentzian profile to fit the resonance curves."""
    omega = 2 * np.pi * f
    omega_0 = 2 * np.pi * f_0
    return A / np.sqrt(0.25 * alpha ** 2 + ((omega ** 2 - omega_0 ** 2) / omega) ** 2)


# ---------------------------------------------------------
# Step 1: Data Loading & Preprocessing (Caching)
# ---------------------------------------------------------
data_folder = "./sample_data"
csv_files = glob.glob(os.path.join(data_folder, "*.csv"))


def extract_freq(filepath):
    filename = os.path.basename(filepath)
    return float(filename.replace('.csv', ''))


csv_files.sort(key=extract_freq)

# Dictionaries to store the currents for each frequency in memory
measured_data = {}
frequencies_hz = []

print(f"Loading {len(csv_files)} files into memory...")

for file_path in csv_files:
    freq_hz = extract_freq(file_path) * 1000
    frequencies_hz.append(freq_hz)

    # Load data
    data = pd.read_csv(file_path, skiprows=[1], usecols=[3, 4, 5, 6, 7])

    # Extract columns and apply the probe fix (CH4 / 10)
    time = data.iloc[:, 0].values
    V_1 = data.iloc[:, 2].values
    V_12 = data.iloc[:, 3].values
    V_123 = data.iloc[:, 4].values / 10.0  # Probe correction

    # Calculate currents
    I_1 = V_1 / R_1
    I_12 = V_12 / AVG_R_12
    I_123 = V_123 / AVG_R_123

    I_2 = I_12 - I_1
    I_3 = I_123 - I_1 - I_2

    # Save to dictionary with frequency as the key
    measured_data[freq_hz] = {
        'time': time,
        'I_1': I_1,
        'I_2': I_2,
        'I_3': I_3
    }

frequencies_hz = np.array(frequencies_hz)
print("Data loaded successfully. Starting optimization...")

# ---------------------------------------------------------
# Step 2: Grid Search Optimization (Finding Normal Modes)
# ---------------------------------------------------------
best_r2 = -np.inf
best_coeffs = (0, 0, 0)
best_amplitudes = []

# Define the search space for coefficients (a, b, c)
# We use a coarse grid from -1.0 to 1.0 with steps of 0.5
search_space = np.arange(-1.0, 1.1, 0.5)

print("Starting grid search for optimal mode coefficients...")

# We will search for the coefficients that best isolate the FIRST resonance mode (~8.2 kHz)
target_f_res = 8200

for a in search_space:
    for b in search_space:
        for c in search_space:
            # Skip the trivial case where all coefficients are zero
            if a == 0 and b == 0 and c == 0:
                continue

            current_amplitudes = []
            valid_combination = True

            # 1. Extract amplitudes for this specific combination across all frequencies
            for freq_hz in frequencies_hz:
                data = measured_data[freq_hz]
                time = data['time']

                # Create the linear combination: I_T = a*I_1 + b*I_2 + c*I_3
                I_T = a * data['I_1'] + b * data['I_2'] + c * data['I_3']

                try:
                    # Extract the amplitude using the cosine fit
                    p0_cos = [max(abs(I_T)), 2 * np.pi * freq_hz, 0]
                    params_cos, _ = curve_fit(fit_cosine, time, I_T, p0=p0_cos)
                    current_amplitudes.append(abs(params_cos[0]))
                except:
                    valid_combination = False
                    break

            if not valid_combination:
                continue

            # 2. Fit the Lorentzian to the extracted amplitudes
            try:
                p0_lor = [max(current_amplitudes), theoretic_alpha, target_f_res]
                params_lor, _ = curve_fit(lorentzian, frequencies_hz, current_amplitudes, p0=p0_lor)

                # Check if the fitted resonance is actually close to our target (within +/- 2 kHz)
                fitted_res = abs(params_lor[2])
                if abs(fitted_res - target_f_res) > 2000:
                    continue  # Penalize and skip if it converged to a completely different resonance mode

                # Generate the theoretical curve from the fit to calculate R^2
                theoretical_curve = lorentzian(frequencies_hz, *params_lor)

                # 3. Calculate R^2 score (How perfect is the fit?)
                r2 = r2_score(current_amplitudes, theoretical_curve)

                # 4. Update the best score if we found a better combination
                if r2 > best_r2:
                    best_r2 = r2
                    best_coeffs = (a, b, c)
                    best_amplitudes = current_amplitudes
                    best_fitted_res = fitted_res  # store the winning resonance frequency

            except:
                # If Lorentzian fit fails to converge, move to the next combination
                continue

print("\n--- Optimization Results ---")
print(f"Best R^2 Score: {best_r2:.4f}")
print(f"Optimal Coefficients (a, b, c): {best_coeffs}")
print(f"Fitted Resonance Frequency: {best_fitted_res:.2f} Hz")

# ---------------------------------------------------------
# Step 3: Visualization of the Optimal Mode
# ---------------------------------------------------------
plt.figure(figsize=(10, 6))

# Generate smooth line for the best Lorentzian fit
f_smooth = np.linspace(min(frequencies_hz), max(frequencies_hz), 1000)
p0_best = [max(best_amplitudes), theoretic_alpha, abs(params_lor[2])]  # using abs() for safety
best_params_lor, _ = curve_fit(lorentzian, frequencies_hz, best_amplitudes, p0=p0_best)
best_fit_curve = lorentzian(f_smooth, *best_params_lor)

# Plot data and fit
plt.plot(frequencies_hz / 1000, best_amplitudes, 'o',
         label=f"Extracted Data (a={best_coeffs[0]}, b={best_coeffs[1]}, c={best_coeffs[2]})", color='blue',
         markersize=6)
plt.plot(f_smooth / 1000, best_fit_curve, '--', label=f"Lorentzian Fit (R² = {best_r2:.4f})", color='red', linewidth=2)

plt.title("Normal Mode Optimization (Grid Search Result)", fontsize=16)
plt.xlabel("Frequency [KHz]", fontsize=14)
plt.ylabel("Amplitude [A]", fontsize=14)
plt.legend(fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.show()