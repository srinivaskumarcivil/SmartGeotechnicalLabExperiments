#!/usr/bin/env python3
"""
Hybrid Geotechnical Triaxial Compression Test Analysis (Total Stress).
Calculates deviator stress, determines peak stress points, and constructs the Mohr-Coulomb
failure circles and envelope to determine the Total Stress Cohesion (c_t) and 
Angle of Internal Friction (phi_t).

ANALYSIS FOR FOUR STAGES: 103.0 kPa, 150.0 kPa, 200.0 kPa, and 300.0 kPa confining pressures.
*** INPUT DATA CUSTOMIZED TO YIELD C-PHI SOIL BEHAVIOR ***
"""

import sys
import os
import math
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import linregress # Needed for linear regression

# Set non-GUI backend for reliable saving
matplotlib.use('Agg')

# --- Core Owlready2 Imports (Kept for the hybrid structure, but simplified) ---
try:
    from owlready2 import get_ontology, Imp, Thing, DataProperty, FunctionalProperty
    # Note: Reasoning is simplified in this multi-stage example; core logic uses NumPy/Pandas.
except ImportError:
    print("Warning: owlready2 not found. Semantic features will be skipped.")
    class Imp: pass
    class Thing: pass
    class DataProperty: pass
    class FunctionalProperty: pass


# --- File Definitions ---
OUT_CSV = "triaxial_test_results.csv"
OUT_MOHR_PNG = "triaxial_mohr_coulomb_envelope.png"
SAMPLE_CSV = "triaxial_test_sample.csv"

# Determine the script's directory for saving files
try:
    script_dir = Path(__file__).resolve().parent
except NameError:
    script_dir = Path(os.getcwd())
    
full_mohr_png_path = script_dir / OUT_MOHR_PNG
ONTO_URI = "http://www.makarandsystems.ai/ontologies/SmartTriaxial_Analysis"


def write_sample_csv(path=SAMPLE_CSV):
    """
    Generates the sample CSV template for four triaxial stages.
    The PeakTorque_Nm is increased for higher confining pressures to simulate c-phi behavior.
    Units: kPa, mm, N.
    """
    # Initial Sample Parameters (from user input, converted to SI)
    L0_MM = 89.4      # 8.94 cm
    D0_MM = 35.8      # 3.58 cm
    
    # Define Confining Pressures (Sigma 3)
    SIGMA3_103 = 1.05 * 98.0665 # Stage 1 (~103.0 kPa)
    SIGMA3_150 = 150.0          # Stage 2
    SIGMA3_200 = 200.0          # Stage 3
    SIGMA3_300 = 300.0          # Stage 4
    
    # Base deformation data (mm)
    deformation_mm = [0.00, 0.25, 0.58, 1.27, 2.54, 4.57, 6.60, 8.89, 11.43]

    # Load data (N) - Adjusted to create increasing deviator stress with confinement
    # This simulates a c-phi soil where strength increases as confinement increases.
    
    # Stage 1 (Low confinement, Low Peak Load)
    LOADS_103 = [0.00, 5.72, 11.60, 29.40, 50.63, 71.86, 84.94, 84.00, 80.00] 
    
    # Stage 2 (Medium confinement, Medium Peak Load) - Peak is 111.80 N
    LOADS_150 = [0.00, 7.00, 14.00, 35.00, 60.00, 90.00, 111.80, 110.00, 105.00] 

    # Stage 3 (Higher confinement, Higher Peak Load) - Peak is 145.30 N
    LOADS_200 = [0.00, 9.00, 18.00, 45.00, 80.00, 110.00, 145.30, 140.00, 130.00] 
    
    # Stage 4 (High confinement, Highest Peak Load) - Peak is 212.40 N
    LOADS_300 = [0.00, 13.00, 26.00, 65.00, 120.00, 170.00, 212.40, 200.00, 180.00] 
    
    csv_content = "StageID,ConfiningPressure_kPa,InitialDiameter_mm,InitialLength_mm,Load_N,AxialDeformation_mm\n"
    
    stages_data = [
        (SIGMA3_103, LOADS_103), 
        (SIGMA3_150, LOADS_150), 
        (SIGMA3_200, LOADS_200), 
        (SIGMA3_300, LOADS_300)
    ]
    
    for i, (sigma3, loads) in enumerate(stages_data, 1):
        for load, deformation in zip(loads, deformation_mm):
            csv_content += f"{i},{sigma3:.2f},{D0_MM:.1f},{L0_MM:.1f},{load:.2f},{deformation:.2f}\n"

    Path(path).write_text(csv_content)
    print(f"\nSample CSV template for 4 c-phi stages written to: {path}")
    return path

def calculate_area(diameter_mm):
    """Calculates the initial cross-sectional area (A0) in mm^2."""
    if diameter_mm > 0:
        return (math.pi / 4) * (diameter_mm ** 2)
    return float('nan')

def run_triaxial_analysis(df):
    """Performs stress, strain, and deviator stress calculations."""
    
    # Calculate initial area once per stage/set of initial conditions
    df['InitialArea_mm2'] = df.apply(lambda row: calculate_area(row['InitialDiameter_mm']), axis=1)
    
    # Get initial length and area from the first data point
    L0 = df['InitialLength_mm'].iloc[0]
    A0 = df['InitialArea_mm2'].iloc[0]
    
    # 1. Axial Strain (unitless)
    df['Strain_unitless'] = df['AxialDeformation_mm'] / L0
    
    # 2. Corrected Area (mm^2) - Assume uniform deformation for all stages using the same L0 and A0
    df['CorrectedArea_mm2'] = A0 / (1 - df['Strain_unitless'])
    
    # 3a. Stress applied by the piston load (Delta Sigma 1 in kPa)
    df['DeltaSigma1_kPa'] = (df['Load_N'] / df['CorrectedArea_mm2']) * 1000.0
    
    # 3b. Total Axial Stress (Sigma 1 in kPa) = Confining Pressure (Sigma 3) + Delta Sigma 1
    df['AxialStress_kPa'] = df['ConfiningPressure_kPa'] + df['DeltaSigma1_kPa']
    
    # 4. Deviator Stress (sigma_d in kPa) = Delta Sigma 1 (Sigma 1 - Sigma 3). 
    df['DeviatorStress_kPa'] = df['DeltaSigma1_kPa']
    
    return df

def find_failure_points(df):
    """Finds the maximum deviator stress (failure point) for each stage."""
    stages = df['StageID'].unique()
    failure_points = []
    
    for stage_id in stages:
        stage_df = df[df['StageID'] == stage_id]
        
        # Find peak deviator stress for this stage
        peak_index = stage_df['DeviatorStress_kPa'].idxmax()
        peak_row = stage_df.loc[peak_index]
        
        # At failure:
        sigma_3_f = peak_row['ConfiningPressure_kPa']
        deviator_f = peak_row['DeviatorStress_kPa']
        sigma_1_f = sigma_3_f + deviator_f
        
        # Mohr Circle Parameters
        center = (sigma_1_f + sigma_3_f) / 2.0
        radius = deviator_f / 2.0 # Radius is equal to half the deviator stress at failure (tau_max)
        
        failure_points.append({
            'StageID': stage_id,
            'Sigma3_f': sigma_3_f,
            'Sigma1_f': sigma_1_f,
            'Center': center,
            'Radius': radius 
        })
        
    return pd.DataFrame(failure_points)

def plot_stress_strain(df, failure_df):
    """Plots Deviator Stress vs. Axial Strain for all stages."""
    plt.figure(figsize=(10,6))
    stages = df['StageID'].unique()
    
    for stage_id in stages:
        stage_df = df[df['StageID'] == stage_id]
        confining_pressure = stage_df['ConfiningPressure_kPa'].iloc[0]
        
        plt.plot(stage_df['Strain_unitless'] * 100, 
                 stage_df['DeviatorStress_kPa'], 
                 label=r'$\sigma_3$ = ' + f'{confining_pressure:.0f} kPa')
                 
        # Mark failure point
        if not failure_df.empty:
            fail_row = failure_df[failure_df['StageID'] == stage_id].iloc[0]
            peak_deviator_stress = fail_row['Radius'] * 2.0 
            
            # Find the row corresponding to the peak stress (accounting for potential plateau)
            peak_stress_rows = stage_df[stage_df['DeviatorStress_kPa'] == peak_deviator_stress]
            if not peak_stress_rows.empty:
                peak_strain = peak_stress_rows['Strain_unitless'].iloc[0] * 100
                
                plt.plot(peak_strain, peak_deviator_stress, 'o', color='red', markersize=8, 
                         label='Peak Stress' if stage_id == stages[0] else None)

    
    plt.xlabel(r"Axial Strain $\epsilon$ (%)")
    plt.ylabel(r"Deviator Stress $\sigma_d = \sigma_1 - \sigma_3$ (kPa)")
    plt.title("Triaxial Total Stress Test - Stress-Strain Curves (C-$\phi$ Simulated)")
    plt.legend(title="Confining Pressure")
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.savefig(script_dir / "triaxial_stress_strain.png", dpi=150)
    plt.close()
    print(f"Stress-Strain plot saved to {script_dir / 'triaxial_stress_strain.png'}")


def plot_mohr_coulomb(failure_df):
    """
    Plots the Mohr circles at failure and determines the failure envelope 
    (cohesion c and friction angle phi) via linear regression.
    """
    
    # 1. Determine c and phi using the linear relationship: 
    # sigma_1 = sigma_3 * N_phi + A
    
    sigma3_f = failure_df['Sigma3_f'].values
    sigma1_f = failure_df['Sigma1_f'].values
    
    # Perform linear regression on (sigma_3_f, sigma_1_f)
    if len(sigma3_f) < 2:
        print("Error: Need at least two stages to define the failure envelope.")
        return 0.0, 0.0

    # Linear Regression: sigma_1_f = m * sigma_3_f + b
    slope_m, intercept_b, r_value, p_value, std_err = linregress(sigma3_f, sigma1_f)
    
    # Calculate c and phi from the regression results
    # m = N_phi = tan^2(45 + phi/2)
    # b = A = 2c * sqrt(N_phi)
    
    N_phi = slope_m
    if N_phi <= 1.0: # N_phi should be > 1.0 for positive phi
         # Fallback for non-physical results 
        phi_deg = 0.0
        c_kPa = np.mean(failure_df['Radius'].values)
        print("Warning: Non-physical regression slope (N_phi <= 1.0). Assuming phi=0 for calculation.")
    else:
        # Calculate phi
        angle_term = math.atan(math.sqrt(N_phi))
        phi_rad = 2 * (angle_term - math.radians(45))
        phi_deg = math.degrees(phi_rad)
        
        # Calculate c
        c_kPa = intercept_b / (2 * math.sqrt(N_phi))
        
    
    # 2. Plotting the Mohr Circles and Envelope
    
    plt.figure(figsize=(10, 8))
    
    # Plot circles
    max_sigma_plot = 0
    for index, row in failure_df.iterrows():
        center = row['Center']
        radius = row['Radius']
        sigma_3 = row['Sigma3_f']
        sigma_1 = row['Sigma1_f']
        
        theta = np.linspace(0, 2 * np.pi, 100)
        sigma_circle = center + radius * np.cos(theta)
        tau_circle = radius * np.sin(theta)
        
        # Plot the top half of the circle (tau >= 0)
        tau_half_circle = tau_circle.copy()
        tau_half_circle[tau_circle < 0] = np.nan 
        
        plt.plot(sigma_circle, tau_half_circle, 
                 color='blue', alpha=0.7, 
                 label=rf"Stage {row['StageID']} ($\sigma_3$={sigma_3:.0f} kPa)")
                 
        plt.plot([sigma_3, sigma_1], [0, 0], 'o', color='blue', markersize=5) 
        max_sigma_plot = max(max_sigma_plot, sigma_1)
    
    # 3. Plot Failure Envelope 
    
    # The tangent line equation: tau = sigma * tan(phi_rad) + c_kPa
    phi_rad = math.radians(phi_deg) 
    
    sigma_line = np.linspace(0, max_sigma_plot * 1.1, 100)
    # Ensure tangent line starts at or slightly above tau=0 for visual correctness
    tau_failure = sigma_line * math.tan(phi_rad) + c_kPa
    
    plt.plot(sigma_line, tau_failure, color='red', linestyle='-', linewidth=2, 
             label=r"Failure Envelope: $\tau = \sigma \tan(\phi) + c$")
             
    # Annotate Parameters
    # Use max(tau_failure.max(), max_sigma_plot/2.0) to set y-axis limit correctly
    y_text_pos = max(tau_failure.max(), max_sigma_plot/2.0) * 0.95
    
    plt.text(max_sigma_plot * 0.05, y_text_pos, 
             f"$c_{{t}}$ = {c_kPa:.2f} kPa\n"
             r"$\phi_{t}$ = " + f"{phi_deg:.2f}" + r"$^\circ$", 
             color='red',
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='red'), fontsize=12)
    
    # Axes and Aesthetics
    plt.axvline(x=0, color='black', linewidth=0.5)
    plt.axhline(y=0, color='black', linewidth=0.5)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlim(0, max_sigma_plot * 1.2)
    plt.ylim(0, max(tau_failure.max(), max_sigma_plot/2.0) * 1.1) 
    plt.xlabel(r"Normal Stress $\sigma$ (kPa)")
    plt.ylabel(r"Shear Stress $\tau$ (kPa)")
    plt.title("Triaxial Total Stress Test - Mohr-Coulomb Analysis (C-$\phi$ Soil)")
    plt.legend(loc='lower right')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(full_mohr_png_path, dpi=150)
    plt.close()
    print(f"Mohr-Coulomb plot saved to {full_mohr_png_path}")
    
    return c_kPa, phi_deg

# --- Main Execution ---

if __name__ == "__main__":

    print("--- Triaxial Total Stress Test Analysis ---")
    
    # Data source setup
    csv_file = Path(write_sample_csv())
    print(f"\nUsing CSV: {csv_file}")

    # Read CSV
    df = pd.read_csv(csv_file, skipinitialspace=True)
    if df.empty:
        print("Error: Input data is empty. Exiting.")
        sys.exit(1)

    # 1. Calculations
    df_results = run_triaxial_analysis(df.copy())
    df_results.to_csv(OUT_CSV, index=False)
    print(f"\nDetailed results written to {OUT_CSV}")

    # 2. Strength Determination
    failure_df = find_failure_points(df_results)
    
    # 3. Plotting Stress-Strain
    plot_stress_strain(df_results, failure_df)
    
    # 4. Plotting Mohr-Coulomb and calculating c and phi
    c_final, phi_final = plot_mohr_coulomb(failure_df)
    
    # 5. Summary
    
    print("\n--- Summary of Triaxial Test Stages (Failure Points) ---")
    print(failure_df[['StageID', 'Sigma3_f', 'Sigma1_f', 'Center', 'Radius']].to_string(index=False))
    print("\n--- Mohr-Coulomb Parameters (Total Stress Envelope) ---")
    print(f"Total Cohesion (c_t): {c_final:.3f} kPa")
    print(f"Total Angle of Internal Friction (phi_t): {phi_final:.2f} degrees")
    print(f"\nResults plotted to triaxial_stress_strain.png and {OUT_MOHR_PNG}")
    print("\nDone.")
