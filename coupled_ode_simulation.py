import matplotlib
matplotlib.use('TkAgg')
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import time

# ---------------------------------------------------------
# Circuit Parameters (Constants)
# ---------------------------------------------------------
# Resistors [Ohms]
R_1, R_2, R_3 = 999.4, 985.8, 974.3

# Capacitors [Farads]
C_1, C_2, C_3, C_4 = 1.01e-9, 1.01e-9, 0.97e-9, 0.97e-9

# Inductors [Henries]
L_1, L_2, L_3 = 214.7e-3, 215.4e-3, 215.3e-3

V0 = 10.0  # Input voltage amplitude (V)

# Define frequency range for simulation [Hz]
# Focused on the relevant resonance range to optimize simulation time
frequencies = np.linspace(3e3, 25e3, 150)


# ---------------------------------------------------------
# Mathematical Model (System of ODEs)
# ---------------------------------------------------------
def rlc_circuit(t, y, f):
    """
    Defines the system of 7 first-order differential equations for the 3 coupled circuits.
    y represents the state vector: [V1, V2, V3, I1, I2, I3]
    """
    V1, V2, V3, V4, I1, I2, I3 = y

    # AC voltage source
    V_in = V0 * np.sin(2 * np.pi * f * t)

    # dV/dt equations (Currents charging/discharging the 4 capacitors)
    dV1_dt = I1 / C_1
    dV2_dt = (I1 - I2) / C_2
    dV3_dt = (I2 - I3) / C_3
    dV4_dt = I3 / C_4

    # dI/dt equations (Kirchhoff's Voltage Laws for the 3 loops)
    dI1_dt = (V_in - V1 - V2 - I1 * R_1) / L_1
    dI2_dt = (V2 - V3 - I2 * R_2) / L_2
    dI3_dt = (V3 - V4 - I3 * R_3) / L_3

    return [dV1_dt, dV2_dt, dV3_dt, dV4_dt, dI1_dt, dI2_dt, dI3_dt]

# ---------------------------------------------------------
# ODE Simulation Execution
# ---------------------------------------------------------
print("Starting ODE numerical simulation. This may take a moment...")
start_time = time.time()

# Lists to store the steady-state amplitudes
self_currents_1, self_currents_2, self_currents_3 = [], [], []
combo1_currents, combo2_currents, combo3_currents = [], [], []

for idx, f in enumerate(frequencies):
    # Simulate for a sufficient time to reach steady-state (e.g., 50 periods)
    t_span = (0, 50 / f)
    t_eval = np.linspace(0, 50 / f, 1000)

    # Initial conditions: all voltages and currents are zero
    y0 = [0, 0, 0, 0, 0, 0, 0]

    # Solve the Initial Value Problem (IVP)
    solution = solve_ivp(rlc_circuit, t_span, y0, args=(f,), t_eval=t_eval, method='RK45')

    # Extract steady-state currents (last 20% of the simulated time)
    steady_state_slice = int(0.8 * len(t_eval))
    I1_ss = solution.y[4][steady_state_slice:]
    I2_ss = solution.y[5][steady_state_slice:]
    I3_ss = solution.y[6][steady_state_slice:]

    self_currents_1.append(np.max(np.abs(I1_ss)))
    self_currents_2.append(np.max(np.abs(I2_ss)))
    self_currents_3.append(np.max(np.abs(I3_ss)))

    # Calculate Normal Modes (Theoretical Combinations)
    mode1 = 0.5 * I1_ss + 0.71 * I2_ss + 0.5 * I3_ss
    mode2 = -0.72 * I1_ss + 0.03 * I2_ss + 0.69 * I3_ss
    mode3 = 0.48 * I1_ss - 0.71 * I2_ss + 0.52 * I3_ss

    combo1_currents.append(np.max(np.abs(mode1)))
    combo2_currents.append(np.max(np.abs(mode2)))
    combo3_currents.append(np.max(np.abs(mode3)))

    # Simple progress tracker
    if (idx + 1) % 25 == 0:
        print(f"Progress: Simulated {idx + 1}/{len(frequencies)} frequencies...")

print(f"Simulation completed in {time.time() - start_time:.2f} seconds.")

# ---------------------------------------------------------
# Visualization (Plotting the Simulated Normal Modes)
# ---------------------------------------------------------
plt.figure(figsize=(10, 8))

plt.subplot(3, 1, 1)
plt.plot(frequencies / 1e3, combo1_currents, label='Mode 1 (0.5, 0.71, 0.5)', color='green', linewidth=2)
plt.ylabel('Amplitude [A]', fontsize=12)
plt.title('Simulated Normal Modes (ODE Solution)', fontsize=14)
plt.grid(True)
plt.legend()

plt.subplot(3, 1, 2)
plt.plot(frequencies / 1e3, combo2_currents, label='Mode 2 (-0.72, 0.03, 0.69)', color='purple', linewidth=2)
plt.ylabel('Amplitude [A]', fontsize=12)
plt.grid(True)
plt.legend()

plt.subplot(3, 1, 3)
plt.plot(frequencies / 1e3, combo3_currents, label='Mode 3 (0.48, -0.71, 0.52)', color='brown', linewidth=2)
plt.xlabel('Frequency [KHz]', fontsize=12)
plt.ylabel('Amplitude [A]', fontsize=12)
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()