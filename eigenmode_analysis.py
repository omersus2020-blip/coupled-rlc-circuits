#Update: checking the git workflow...
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Circuit Parameters (Constants - measured)
# ---------------------------------------------------------
# Resistors [Ohms]
R_1, R_2, R_3 = 999.4, 985.8, 974.3

# Capacitors [Farads]
C_1, C_2, C_3, C_4 = 1.01e-9, 1.01e-9, 0.97e-9, 0.97e-9

# Inductors [Henries]
L_1, L_2, L_3 = 214.7e-3, 215.4e-3, 215.3e-3

# ---------------------------------------------------------
# Part 1: Eigenvalue Problem (Finding Normal Modes)
# ---------------------------------------------------------
print("--- Theoretical Normal Modes (Linear Algebra) ---")

# M represents the "Stiffness" matrix (Capacitive coupling)
# Derived directly from Kirchhoff's Voltage Laws (KVL) integrals
M = np.array([
    [(1/C_1) + (1/C_2), -(1/C_2), 0],
    [-(1/C_2), (1/C_2) + (1/C_3), -(1/C_3)],
    [0, -(1/C_3), (1/C_3) + (1/C_4)]
])

# L represents the "Mass" matrix (Inductances)
L_matrix = np.array([
    [L_1, 0, 0],
    [0, L_2, 0],
    [0, 0, L_3]
])

# The system characteristic matrix: A = L^-1 * M
A = np.linalg.inv(L_matrix) @ M

# Solve for eigenvalues (omega^2) and eigenvectors (the coefficients!)
eigenvalues, eigenvectors = np.linalg.eig(A)

# Sort them from lowest to highest frequency
sort_indices = np.argsort(eigenvalues)
eigenvalues = eigenvalues[sort_indices]
eigenvectors = eigenvectors[:, sort_indices]

# Convert eigenvalues from angular velocity squared (omega^2) to Hertz
frequencies_hz = np.sqrt(eigenvalues) / (2 * np.pi)

for i in range(3):
    mode_vector = eigenvectors[:, i]
    # Normalize the eigenvector (standard mathematical practice)
    mode_vector = mode_vector / np.linalg.norm(mode_vector)

    print(f"Mode {i + 1}:")
    print(f"  Theoretical Resonance: {frequencies_hz[i]:.2f} Hz")
    print(f"  Eigenvector (Coefficients): [{mode_vector[0]:.2f}, {mode_vector[1]:.2f}, {mode_vector[2]:.2f}]\n")

# ---------------------------------------------------------
# Part 2: Impedance Matrix Frequency Sweep (AC Analysis)
# ---------------------------------------------------------
print("--- Simulating Frequency Response via Impedance Matrix ---")

# Sweep frequencies from 3kHz to 25kHz
f_sweep = np.linspace(3000, 25000, 1000)
V_vector = np.array([10.0, 0, 0])  # Input voltage on the first loop

I1_theory, I2_theory, I3_theory = [], [], []

for f in f_sweep:
    omega = 2 * np.pi * f

    # Build Complex Impedance Matrix Z(omega) - Corrected for 4 capacitors
    Z11 = R_1 + 1j * omega * L_1 + 1 / (1j * omega * C_1) + 1 / (1j * omega * C_2)
    Z12 = -1 / (1j * omega * C_2)
    Z13 = 0

    Z21 = -1 / (1j * omega * C_2)
    Z22 = R_2 + 1j * omega * L_2 + 1 / (1j * omega * C_2) + 1 / (1j * omega * C_3)
    Z23 = -1 / (1j * omega * C_3)

    Z31 = 0
    Z32 = -1 / (1j * omega * C_3)
    Z33 = R_3 + 1j * omega * L_3 + 1 / (1j * omega * C_3) + 1 / (1j * omega * C_4)

    Z = np.array([
        [Z11, Z12, Z13],
        [Z21, Z22, Z23],
        [Z31, Z32, Z33]
    ])

    # Solve I = Z^-1 * V using linear algebra solver
    I = np.linalg.solve(Z, V_vector)

    # Save the absolute amplitudes of the complex currents
    I1_theory.append(np.abs(I[0]))
    I2_theory.append(np.abs(I[1]))
    I3_theory.append(np.abs(I[2]))

# Visualization
plt.figure(figsize=(10, 6))
plt.plot(f_sweep / 1000, I1_theory, label='Theoretical $I_1$', color='blue', linewidth=2)
plt.plot(f_sweep / 1000, I2_theory, label='Theoretical $I_2$', color='orange', linewidth=2)
plt.plot(f_sweep / 1000, I3_theory, label='Theoretical $I_3$', color='green', linewidth=2)

plt.title("Theoretical AC Response (Impedance Matrix Formulation)", fontsize=16)
plt.xlabel("Frequency [KHz]", fontsize=14)
plt.ylabel("Current Amplitude [A]", fontsize=14)
plt.legend(fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.show()