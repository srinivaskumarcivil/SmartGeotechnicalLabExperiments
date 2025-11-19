#!/usr/bin/env python3
"""
Hybrid Geotechnical Unconfined Compression (UC) Test Analysis using Pandas, NumPy, Matplotlib, and Owlready2.
Performs stress-strain calculation via SWRL rules and determines Unconfined Compressive Strength (qu),
and constructs the corresponding Mohr-Coulomb failure circle.
"""

import sys
import os
import math
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

# Set non-GUI backend for reliable saving
matplotlib.use('Agg')

# --- Core Owlready2 Imports ---
try:
    from owlready2 import get_ontology, sync_reasoner_pellet, Imp, Thing, DataProperty, FunctionalProperty, destroy_entity
except ImportError:
    print("Error: owlready2 library not found. Please install it (pip install owlready2)")
    sys.exit(1)


# --- File Definitions ---
OUT_CSV = "uc_test_results.csv"
OUT_OWL = "SmartUC_Analysis.owl"
OUT_PNG = "stress_strain_curve.png"
OUT_MOHR_PNG = "mohr_coulomb_circle.png" # New file for Mohr circle plot
SAMPLE_CSV = "uc_test_sample.csv"

# Determine the script's directory for saving files
try:
    script_dir = Path(__file__).resolve().parent
except NameError:
    script_dir = Path(os.getcwd())
    
full_owl_path = script_dir / OUT_OWL
full_png_path = script_dir / OUT_PNG
full_mohr_png_path = script_dir / OUT_MOHR_PNG # New path for the Mohr plot
ONTO_URI = "http://www.makarandsystems.ai/ontologies/SmartUC_Analysis"


# --- Helper Functions ---

def safe_get_value(individual, prop_name):
    """Safely retrieves a data property value, handling both list (manual) and scalar (Pellet) formats."""
    val = getattr(individual, prop_name, None)
    if isinstance(val, list):
        return val[0] if val and val[0] is not None else None
    return val if val is not None else None

def write_sample_csv(path=SAMPLE_CSV):
    """
    Generates the sample CSV template for the Unconfined Compression Test.
    FIX: Removed inline comment to prevent ValueError during float conversion.
    """
    sample = """ObservationID,Diameter_mm,InitialLength_mm,Load_N,AxialDeformation_mm
0,36.0,75.0,0.0,0.0
1,36.0,75.0,10.5,0.2
2,36.0,75.0,25.0,0.5
3,36.0,75.0,50.1,1.0
4,36.0,75.0,80.7,1.8
5,36.0,75.0,105.5,2.7
6,36.0,75.0,120.3,3.8
7,36.0,75.0,125.8,5.1
8,36.0,75.0,120.0,7.0
9,36.0,75.0,110.5,9.5
"""
    Path(path).write_text(sample)
    print(f"\nSample CSV template written to: {path}")
    return path

def calculate_initial_area_mm2(diameter_mm):
    """Calculates the initial cross-sectional area (A0) in mm^2."""
    if diameter_mm is not None and diameter_mm > 0:
        return (math.pi / 4) * (diameter_mm ** 2)
    return float('nan')

# --- Main Script Logic ---

if __name__ == "__main__":

    # 1. Data Source Prompt
    print("--- Unconfined Compression (UC) Test Analysis ---")
    print("Choose CSV input option:")
    print("  A - I will provide an existing CSV path")
    print("  B - Generate a sample CSV template and use it")
    choice = input("Enter A or B (default B): ").strip().upper() or "B"

    if choice == "A":
        csv_path = input("Enter path to your CSV file: ").strip()
        if not csv_path:
            print("No path entered — exiting.")
            sys.exit(1)
        csv_file = Path(csv_path)
        if not csv_file.exists():
            print(f"File not found: {csv_file}")
            sys.exit(1)
    else:
        csv_file = Path(write_sample_csv())
    
    print(f"\nUsing CSV: {csv_file}")

    # Read CSV
    df = pd.read_csv(csv_file, skipinitialspace=True)
    
    if df.empty:
        print("Error: Input data is empty. Exiting.")
        sys.exit(1)

    # Calculate initial area (A0) once, as it's constant per test
    initial_diameter = df['Diameter_mm'].iloc[0] if not df['Diameter_mm'].empty else float('nan')
    initial_length = df['InitialLength_mm'].iloc[0] if not df['InitialLength_mm'].empty else float('nan')
    initial_area_mm2 = calculate_initial_area_mm2(initial_diameter)
    
    if math.isnan(initial_area_mm2) or initial_length == 0:
        print("Error: Initial diameter or length data is invalid/missing.")
        sys.exit(1)
        
    # 2. Ontology and SWRL Reasoning Setup
    onto = get_ontology(ONTO_URI)

    with onto:
        class UCTest(Thing): pass
        class Observation(Thing): pass

        # Inputs (Data Properties - Point Level)
        class hasDiameter_mm(DataProperty, FunctionalProperty): domain = [Observation]; range = [float]
        class hasInitialLength_mm(DataProperty, FunctionalProperty): domain = [Observation]; range = [float]
        class hasLoad_N(DataProperty, FunctionalProperty): domain = [Observation]; range = [float]
        class hasAxialDeformation_mm(DataProperty, FunctionalProperty): domain = [Observation]; range = [float]
        
        # Computed Outputs (Data Properties - Point Level)
        class hasStrain_unitless(DataProperty, FunctionalProperty): domain = [Observation]; range = [float]
        class hasCorrectedArea_mm2(DataProperty, FunctionalProperty): domain = [Observation]; range = [float]
        class hasAxialStress_kPa(DataProperty, FunctionalProperty): domain = [Observation]; range = [float]
        
        # Test-level Outputs (Final Result)
        class hasQu_kPa(DataProperty, FunctionalProperty): domain = [UCTest]; range = [float] # Unconfined Compressive Strength
        class hasCu_kPa(DataProperty, FunctionalProperty): domain = [UCTest]; range = [float] # Undrained Shear Strength

        # SWRL Rules
        # Rule 1 (Axial Strain): epsilon = delta_L / L0
        r1 = Imp()
        r1.set_as_rule("""
            Observation(?obs), hasAxialDeformation_mm(?obs, ?delta_l), hasInitialLength_mm(?obs, ?l0),
            divide(?epsilon, ?delta_l, ?l0)
            -> hasStrain_unitless(?obs, ?epsilon)
        """)

        # Rule 2 (Corrected Area - Requires initial area passed in): Ac = A0 / (1 - epsilon)
        class hasInitialArea_mm2(DataProperty, FunctionalProperty): domain = [Observation]; range = [float]

        r2 = Imp()
        r2.set_as_rule("""
            Observation(?obs), hasInitialArea_mm2(?obs, ?a0), hasStrain_unitless(?obs, ?epsilon),
            subtract(?den, 1, ?epsilon), divide(?ac, ?a0, ?den)
            -> hasCorrectedArea_mm2(?obs, ?ac)
        """)

        # Rule 3 (Axial Stress): sigma = Load / Ac * 1000 (Conversion: N/mm^2 to kPa = MPa. 1 MPa = 1000 kPa)
        r3 = Imp()
        r3.set_as_rule("""
            Observation(?obs), hasLoad_N(?obs, ?load_n), hasCorrectedArea_mm2(?obs, ?ac),
            divide(?stress_mpa, ?load_n, ?ac), multiply(?stress_kpa, ?stress_mpa, 1000)
            -> hasAxialStress_kPa(?obs, ?stress_kpa)
        """)


    # 3. Individual Creation
    uc_test = onto.UCTest("UnconfinedCompressionTest_Run")
    observations = []
    
    for _, row in df.iterrows():
        name = str(row.get("ObservationID", f"Obs_{_}"))
        obs = onto.Observation(name)
        
        # Assign all input properties
        for col, prop in [
            ("Diameter_mm", "hasDiameter_mm"), 
            ("InitialLength_mm", "hasInitialLength_mm"),
            ("Load_N", "hasLoad_N"),
            ("AxialDeformation_mm", "hasAxialDeformation_mm")
        ]:
            val = row.get(col, None)
            if pd.notna(val):
                setattr(obs, prop, float(val))
        
        # Assign the pre-calculated initial area for SWRL Rule 2
        obs.hasInitialArea_mm2 = float(initial_area_mm2)
        
        observations.append(obs)

    # Run Pellet reasoner
    print("\nRunning reasoner (Pellet) to apply SWRL calculations...")
    reasoner_ok = False
    try:
        with onto:
            sync_reasoner_pellet(infer_property_values=True, infer_data_property_values=True)
        print("Pellet reasoner finished. Inferred data properties available.")
        reasoner_ok = True
    except Exception as e:
        print("Pellet reasoner not available or failed. Falling back to Python calculations. Error:", e)


    # 4. Extract/Fallback Compute Results
    records = []
    max_stress = 0.0
    
    for obs in observations:
        # Fetch inferred values first
        epsilon = safe_get_value(obs, "hasStrain_unitless")
        Ac = safe_get_value(obs, "hasCorrectedArea_mm2")
        sig1 = safe_get_value(obs, "hasAxialStress_kPa")
        
        # Inputs (for fallback)
        delta_l = safe_get_value(obs, "hasAxialDeformation_mm")
        l0 = safe_get_value(obs, "hasInitialLength_mm")
        load_n = safe_get_value(obs, "hasLoad_N")
        a0 = safe_get_value(obs, "hasInitialArea_mm2")

        
        # --- Fallback Calculations ---
        
        if epsilon is None or math.isnan(epsilon or 0):
            try:
                epsilon = delta_l / l0 if l0 and l0 != 0 else float('nan')
            except TypeError:
                epsilon = float('nan')

        if Ac is None or math.isnan(Ac or 0):
            try:
                Ac = a0 / (1 - epsilon) if a0 and (1 - epsilon) != 0 else float('nan')
            except TypeError:
                Ac = float('nan')

        if sig1 is None or math.isnan(sig1 or 0):
            try:
                # Axial Stress (kPa) = (Load_N / Ac_mm2) * 1000
                sig1 = (load_n / Ac) * 1000.0 if load_n and Ac else float('nan')
            except TypeError:
                sig1 = float('nan')
                
        # Determine maximum stress (qu)
        if not math.isnan(sig1 or 0):
            max_stress = max(max_stress, sig1)
            
        # Create record
        records.append({
            "ObservationID": obs.name,
            "Strain_unitless": float(epsilon),
            "CorrectedArea_mm2": float(Ac),
            "AxialStress_kPa": float(sig1),
            "Load_N": float(load_n),
        })

    out_df = pd.DataFrame(records)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\nResults written to {OUT_CSV}")

    # 5. Strength Determination (Test-Level)
    
    qu_val = max_stress
    cu_val = qu_val / 2.0
    
    # Assign to Ontology
    uc_test.hasQu_kPa = float(qu_val)
    uc_test.hasCu_kPa = float(cu_val)
    
    # 6. Plotting (Stress-Strain Curve)
    
    epsilon_data = out_df["Strain_unitless"].values * 100.0 # Plot in percent strain
    sig1_data = out_df["AxialStress_kPa"].values
    
    plt.figure(figsize=(10,6))
    
    # Stress-Strain Curve (FIXED: Using raw strings for LaTeX math)
    plt.plot(epsilon_data, sig1_data, '-', color='tab:blue', linewidth=2, label=r"Axial Stress ($\sigma_1$)")
    
    # Mark the peak strength (qu)
    qu_index = np.argmax(sig1_data)
    peak_epsilon = epsilon_data[qu_index]
    
    plt.scatter(peak_epsilon, qu_val, color='red', s=100, zorder=5, label=r"Peak Stress ($q_u$)")
    
    # Annotate parameters
    plt.text(peak_epsilon * 1.5, qu_val * 0.9, 
             f"$q_u$ = {qu_val:.2f} kPa\n$c_u$ = {cu_val:.2f} kPa", 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))
    
    # FIXED: Using raw strings for axes labels
    plt.xlabel(r"Axial Strain $\epsilon$ (%)")
    plt.ylabel(r"Axial Stress $\sigma_1$ (kPa)")
    plt.title("Unconfined Compression Test - Stress-Strain Curve")
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(full_png_path, dpi=150)
    plt.close()
    print(f"Plot saved to {full_png_path}")

    
    # 7. Plotting (Mohr Circle)
    print(f"\nGenerating Mohr-Coulomb Circle plot to {full_mohr_png_path}...")
    
    # Values for UC Test: sigma_3 = 0, sigma_1 = qu, Center = qu/2, Radius = cu
    sig3 = 0.0 
    sig1 = qu_val
    cu = cu_val 
    center = sig1 / 2.0
    radius = cu

    # Generate circle points
    theta = np.linspace(0, 2 * np.pi, 100)
    sigma_circle = center + radius * np.cos(theta)
    tau_circle = radius * np.sin(theta)

    plt.figure(figsize=(8,8))
    
    # Plot Mohr Circle 
    plt.plot(sigma_circle, tau_circle, color='blue', linewidth=2, label=r"Mohr's Circle ($\sigma_3=0$ kPa)")
    
    # Plot Failure Envelope (Horizontal line at tau = cu, representing phi=0)
    max_sigma_plot = sig1 * 1.5
    plt.plot([0, max_sigma_plot], [cu, cu], color='red', linestyle='--', label=r"Failure Envelope ($\phi=0^\circ$)")
    
    # Plot Stress Axes
    plt.axvline(x=0, color='black', linewidth=0.5)
    plt.axhline(y=0, color='black', linewidth=0.5)
    
    # Annotations
    # Center
    plt.plot(center, 0, 'o', color='green', markersize=6, label=r"Center ($q_u/2$)")
    # Principal Stresses: sigma_3=0 and sigma_1=qu
    plt.plot([sig3, sig1], [0, 0], 'x', color='blue', markersize=10, label=r"Principal Stresses ($\sigma_3, \sigma_1$)")
    
    # Undrained Shear Strength (cu) on tau-axis
    plt.plot(0, cu, 'o', color='red', markersize=6)
    plt.text(max_sigma_plot * 0.05, cu * 1.05, r"$c_u = \tau_{max}$", color='red', fontsize=12)

    # General plot aesthetics
    plt.gca().set_aspect('equal', adjustable='box')
    plt.xlim(-center/2, max_sigma_plot)
    plt.ylim(-radius, radius * 1.5)
    plt.xlabel(r"Normal Stress $\sigma$ (kPa)")
    plt.ylabel(r"Shear Stress $\tau$ (kPa)")
    plt.title(f"Mohr-Coulomb Failure Envelope for UC Test ($q_u$ = {qu_val:.2f} kPa)")
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(full_mohr_png_path, dpi=150)
    plt.close()
    print(f"Mohr-Coulomb Circle Plot saved to {full_mohr_png_path}")


    # 8. Save Ontology and Summary
    onto.save(file=str(full_owl_path), format="rdfxml")
    print(f"Ontology saved to {full_owl_path}")

    print("\n--- Strength Results ---")
    print(f"Unconfined Compressive Strength (qu): {qu_val:.3f} kPa")
    print(f"Undrained Shear Strength (cu): {cu_val:.3f} kPa")
    print("\nDone.")
