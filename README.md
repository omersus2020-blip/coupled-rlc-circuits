# Coupled RLC Circuits: Eigenmode Analysis & Simulation

This repository contains a comprehensive analytical, numerical, and data-driven pipeline for analyzing a system of coupled RLC circuits. The project focuses on extracting and visualizing the normal modes (eigenmodes) of a complex physical system using both theoretical derivation and empirical laboratory data.

## Project Overview

The system consists of three RLC oscillating circuits coupled together via capacitors, forming a system with three distinct resonance frequencies. 
This project bridges the gap between theoretical physics and data science by:
* Solving the system's characteristic matrices to find exact eigenvalues and eigenvectors.
* Simulating the time-domain behavior using non-linear ODE solvers.
* Processing raw oscilloscope data using machine learning optimization techniques (Grid Search) to isolate physical resonance modes.

## File Architecture

* `eigenmode_analysis.py` 
  Calculates the theoretical normal modes. It constructs the Stiffness (Capacitive) and Mass (Inductive) matrices based on Kirchhoff's laws and utilizes `numpy.linalg.eig` to extract the eigenvalues (resonance frequencies) and eigenvectors (mode coefficients). It also provides an AC frequency sweep using complex impedance matrices.

* `coupled_ode_simulation.py` 
  A numerical physics engine. It models the circuit as a system of 7 first-order Ordinary Differential Equations (ODEs) representing the state variables (4 capacitor voltages, 3 inductor currents). The simulation uses the `RK45` Runge-Kutta algorithm via `scipy.integrate.solve_ivp` to simulate the time-domain response and extract the steady-state amplitudes.

* `coupled_ac_analysis.py` 
  The primary data processing pipeline. It loads raw `.csv` data gathered from a laboratory oscilloscope, applies calibration corrections, and extracts the current amplitudes using curve fitting techniques. It then applies Lorentzian fits to evaluate the Q-factor and resonance peaks of the empirical data.

* `mode_optimization_search.py`
  An algorithmic approach to finding the optimal linear combinations. Instead of relying purely on theoretical eigenvectors, this script executes a Grid Search algorithm across parameter space. It dynamically evaluates combinations by maximizing the $R^2$ score of a Lorentzian fit with a physically-informed penalty boundary to guarantee convergence on the correct normal mode.

## Core Technologies
* **Python 3.x**
* **NumPy** (Linear Algebra, Matrix Operations)
* **SciPy** (ODE Solvers, Curve Fitting, Levenberg-Marquardt optimization)
* **Pandas** (Data loading and ETL)
* **Scikit-Learn** (Evaluation metrics, R-squared)
* **Matplotlib** (Data visualization)

## How to Run
Ensure you have the `sample_data` directory containing the raw `.csv` oscilloscope files. 
Run any of the Python scripts independently to view the corresponding analysis and plotted figures.

* Note: This line was added from a separate branch to practice merging.