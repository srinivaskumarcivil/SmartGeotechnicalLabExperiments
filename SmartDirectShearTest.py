#!/usr/bin/env python3
"""
Hybrid Geotechnical Direct Shear Test Analysis using Pandas, NumPy, Matplotlib, and Owlready2.
Performs data calculation via SWRL rules and fits the Mohr-Coulomb failure envelope.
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
OUT_CSV = "shear_test_results.csv"
OUT_OWL = "SmartShear_Analysis.owl"
OUT_PNG = "failure_envelope.png"
SAMPLE_CSV = "direct_shear_sample.csv"

# Determine the script's directory for saving files
try:
    script_dir = Path(__file__).resolve().parent
except NameError:
    script_dir = Path(os.getcwd())
    
full_owl_path = script_dir / OUT_OWL
full_png_path = script_dir / OUT_PNG
ONTO_URI = "http://www.makarandsystems.ai/ontologies/SmartShear_Analysis"


# --- Helper Functions ---

def safe_get_value(individual, prop_name):
    """Safely retrieves a data property value, handling both list (manual) and scalar (Pellet) formats."""
    val = getattr(individual, prop_name, None)
    if isinstance(val, list):
        return val[0] if val and val[0] is not None else None
    return val if val is not None else None

def write_sample_csv(path=SAMPLE_CSV):
    """Generates the sample CSV template for the Direct Shear Test."""
    sample = """TestID,ContainerTare_g,ContainerWet_g,ContainerDry_g,Area_mm2,NormalLoad_N,PeakShearForce_N
Test1,35.1,98.5,85.2,3600,100,55.6
Test2,35.3,100.1,87.0,3600,200,82.1
Test3,35.5,102.2,88.7,3600,300,110.5
Test4,35.4,97.7,84.9,3600,400,135.0
"""
    Path(path).write_text(sample)
    print(f"\nSample CSV template written to: {path}")
    return path

# --- Main Script Logic ---

if __name__ == "__main__":

    # 1. Data Source Prompt
    print("--- Direct Shear Test Analysis ---")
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
    df = pd.read_csv(csv_file)
    
    if df.empty:
        print("Error: Input data is empty. Exiting.")
        sys.exit(1)

    # 2. Ontology and SWRL Reasoning Setup
    onto = get_ontology(ONTO_URI)

    with onto:
        class ShearTest(Thing): pass
        class TestPoint(Thing): pass

        # Inputs (Data Properties)
        class hasContainerTare_g(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float]
        class hasContainerWet_g(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float]
        class hasContainerDry_g(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float]
        class hasArea_mm2(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float]
        class hasNormalLoad_N(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float]
        class hasPeakShearForce_N(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float]

        # Computed Outputs (Data Properties)
        class hasWaterContent_pct(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float]
        class hasArea_m2(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float] # Intermediate for calculations
        class hasNormalStress_kPa(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float]
        class hasShearStrength_kPa(DataProperty, FunctionalProperty): domain = [TestPoint]; range = [float]
        
        # Test-level Outputs
        class hasCohesion_kPa(DataProperty, FunctionalProperty): domain = [ShearTest]; range = [float]
        class hasFrictionAngle_deg(DataProperty, FunctionalProperty): domain = [ShearTest]; range = [float]

        # SWRL Rules
        # Rule 1 (Water Content): wc = (Ww - Wd) / (Wd - Wt) * 100
        r1 = Imp()
        r1.set_as_rule("""
            TestPoint(?tp), hasContainerWet_g(?tp, ?w_wet), hasContainerDry_g(?tp, ?w_dry), hasContainerTare_g(?tp, ?w_tare),
            subtract(?w_water, ?w_wet, ?w_dry), subtract(?w_solids, ?w_dry, ?w_tare),
            divide(?ratio, ?w_water, ?w_solids), multiply(?wc, ?ratio, 100)
            -> hasWaterContent_pct(?tp, ?wc)
        """)

        # Rule 2 (Area Check): Area_m2 = Area_mm2 / 1,000,000
        r2 = Imp()
        r2.set_as_rule("""
            TestPoint(?tp), hasArea_mm2(?tp, ?area_mm2),
            divide(?area_m2, ?area_mm2, 1000000)
            -> hasArea_m2(?tp, ?area_m2)
        """)

        # Rule 3 (Normal Stress): sigma_n = NormalLoad / Area_m2 / 1000 (to convert Pa to kPa)
        r3 = Imp()
        r3.set_as_rule("""
            TestPoint(?tp), hasNormalLoad_N(?tp, ?load_n), hasArea_m2(?tp, ?area_m2),
            divide(?stress_pa, ?load_n, ?area_m2), divide(?stress_kpa, ?stress_pa, 1000)
            -> hasNormalStress_kPa(?tp, ?stress_kpa)
        """)
        
        # Rule 4 (Shear Strength): tau = PeakShearForce / Area_m2 / 1000 (to convert Pa to kPa)
        r4 = Imp()
        r4.set_as_rule("""
            TestPoint(?tp), hasPeakShearForce_N(?tp, ?force_n), hasArea_m2(?tp, ?area_m2),
            divide(?strength_pa, ?force_n, ?area_m2), divide(?strength_kpa, ?strength_pa, 1000)
            -> hasShearStrength_kPa(?tp, ?strength_kpa)
        """)


    # 3. Individual Creation
    shear_test = onto.ShearTest("DirectShearTest_Run")
    test_points = []
    
    for _, row in df.iterrows():
        name = str(row.get("TestID", f"TestPoint_{_}"))
        tp = onto.TestPoint(name)
        
        # Assign all input properties
        for col, prop in [
            ("ContainerTare_g", "hasContainerTare_g"), 
            ("ContainerWet_g", "hasContainerWet_g"),
            ("ContainerDry_g", "hasContainerDry_g"),
            ("Area_mm2", "hasArea_mm2"), 
            ("NormalLoad_N", "hasNormalLoad_N"), 
            ("PeakShearForce_N", "hasPeakShearForce_N")
        ]:
            val = row.get(col, None)
            if pd.notna(val):
                setattr(tp, prop, float(val))
        
        test_points.append(tp)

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
    
    for tp in test_points:
        # Fetch inferred values first
        wc = safe_get_value(tp, "hasWaterContent_pct")
        area_m2 = safe_get_value(tp, "hasArea_m2")
        sig_n = safe_get_value(tp, "hasNormalStress_kPa")
        tau = safe_get_value(tp, "hasShearStrength_kPa")
        
        # Inputs (for fallback)
        w_tare = safe_get_value(tp, "hasContainerTare_g")
        w_wet = safe_get_value(tp, "hasContainerWet_g")
        w_dry = safe_get_value(tp, "hasContainerDry_g")
        area_mm2 = safe_get_value(tp, "hasArea_mm2")
        load_n = safe_get_value(tp, "hasNormalLoad_N")
        force_n = safe_get_value(tp, "hasPeakShearForce_N")

        
        # --- Fallback Calculations ---
        
        if wc is None or math.isnan(wc or 0):
            try:
                w_water = w_wet - w_dry
                w_solids = w_dry - w_tare
                wc = (w_water / w_solids) * 100.0
            except (TypeError, ZeroDivisionError):
                wc = float('nan')

        if area_m2 is None or math.isnan(area_m2 or 0):
            area_m2 = area_mm2 / 1000000.0 if area_mm2 and area_mm2 != 0 else float('nan')

        if sig_n is None or math.isnan(sig_n or 0):
            sig_n = (load_n / area_m2) / 1000.0 if load_n and area_m2 else float('nan')

        if tau is None or math.isnan(tau or 0):
            tau = (force_n / area_m2) / 1000.0 if force_n and area_m2 else float('nan')

        
        # Create record
        records.append({
            "TestID": tp.name,
            "WaterContent_pct": float(wc),
            "NormalLoad_N": float(load_n),
            "NormalStress_kPa": float(sig_n),
            "ShearStrength_kPa": float(tau),
            "Area_mm2": float(area_mm2),
        })

    out_df = pd.DataFrame(records)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\nResults written to {OUT_CSV}")

    # 5. Mohr-Coulomb Parameters (Linear Regression)
    
    sig_n_data = out_df["NormalStress_kPa"].values
    tau_data = out_df["ShearStrength_kPa"].values
    
    # Filter out NaNs for fitting
    valid_mask = np.isfinite(sig_n_data) & np.isfinite(tau_data)
    sig_n_fit = sig_n_data[valid_mask]
    tau_fit = tau_data[valid_mask]

    c_val = float('nan')
    phi_val = float('nan')
    m_val = float('nan')
    
    if len(sig_n_fit) >= 2:
        # Fit linear regression: tau = m * sig_n + c
        try:
            m_val, c_val = np.polyfit(sig_n_fit, tau_fit, 1)
            
            # Cohesion (c) is the y-intercept
            cohesion = c_val
            
            # Friction Angle (phi) = arctan(slope)
            phi_rad = math.atan(m_val)
            phi_val = math.degrees(phi_rad)
            
            # Update Ontology
            shear_test.hasCohesion_kPa = float(cohesion)
            shear_test.hasFrictionAngle_deg = float(phi_val)
            
        except np.linalg.LinAlgError:
            print("Warning: Insufficient data to fit the failure envelope.")
            cohesion, phi_val = float('nan'), float('nan')

    
    # 6. Plotting (Failure Envelope)
    
    plt.figure(figsize=(10,6))
    
    # Scatter points
    plt.scatter(sig_n_data, tau_data, label=f"Test Points ({len(sig_n_fit)} valid)", s=80, color='tab:blue')
    
    # Plot failure envelope line
    if len(sig_n_fit) >= 2 and not math.isnan(m_val):
        x_min = 0
        x_max = sig_n_fit.max() * 1.2
        x_plot = np.linspace(x_min, x_max, 100)
        y_plot = m_val * x_plot + c_val
        
        plt.plot(x_plot, y_plot, '-', color='red', label="Failure Envelope ($\tau = \sigma_n \tan(\phi) + c$)")
        
        # Annotate parameters
        plt.text(x_max * 0.7, y_plot[-1] * 0.9, 
                 f"Cohesion ($c$) = {cohesion:.2f} kPa\nFriction Angle ($\phi$) = {phi_val:.2f}°", 
                 bbox=dict(facecolor='white', alpha=0.7, edgecolor='black'))
    
    plt.xlabel("Normal Stress $\\sigma_n$ (kPa)")
    plt.ylabel("Shear Strength $\\tau$ (kPa)")
    plt.title("Mohr-Coulomb Failure Envelope - Direct Shear Test")
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.axhline(0, color='black', linewidth=0.5)
    plt.axvline(0, color='black', linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(full_png_path, dpi=150)
    plt.close()
    print(f"Plot saved to {full_png_path}")

    # 7. Save Ontology and Summary
    onto.save(file=str(full_owl_path), format="rdfxml")
    print(f"Ontology saved to {full_owl_path}")

    print("\n--- Mohr-Coulomb Parameters ---")
    print(f"Cohesion (c): {cohesion:.3f} kPa")
    print(f"Friction Angle (phi): {phi_val:.3f}°")
    print("\nDone.")
