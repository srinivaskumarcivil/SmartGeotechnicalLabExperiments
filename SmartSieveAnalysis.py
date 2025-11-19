#!/usr/bin/env python3
"""
Hybrid Geotechnical Grain Size Distribution (GSD) Analysis.
Calculates particle size percentages, Coeff. of Uniformity (Cu), and Coeff. of Curvature (Cc).
Outputs include CSV, a log-scale plot (PNG), a Markdown report, and a semantic OWL file.
Adherence to Indian Standard (IS) principles for classification is ensured.
"""

import sys
import os
import math
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d

# Set non-GUI backend for reliable saving
matplotlib.use('Agg')

# --- File Definitions ---
OUT_CSV = "gsd_analysis_results.csv"
OUT_OWL = "gsd_semantic_data.owl" # Machine-readable OWL file
OUT_PNG = "gsd_curve_plot.png"
OUT_MD = "gsd_analysis_report.md"
SAMPLE_CSV = "gsd_sample_input.csv"

# --- Constants ---
# USCS/IS Classification Criteria for Well-Graded Sand (SW/GW)
CU_THRESHOLD = 6.0 # Cu > 6 for sand, Cu > 4 for gravel
CC_MIN = 1.0       # 1 < Cc < 3 for well-graded

# Determine the script's directory for saving files
try:
    script_dir = Path(__file__).resolve().parent
except NameError:
    script_dir = Path(os.getcwd())

# Full paths for outputs
full_png_path = script_dir / OUT_PNG
full_owl_path = script_dir / OUT_OWL
full_md_path = script_dir / OUT_MD

def write_sample_csv(path=SAMPLE_CSV):
    """
    Generates a sample CSV template for GSD analysis (Sieve Analysis only).
    Initial Mass (Total) is derived from the sum of Retained_Grams.
    Units: mm, grams.
    """
    # Standard sieve sizes (mm)
    sieve_sizes = [4.75, 2.00, 0.85, 0.425, 0.150, 0.075, 0.00] 
    
    # Simulated mass retained (grams) - total mass approx 500g
    retained_grams = [25.0, 50.0, 75.0, 100.0, 150.0, 80.0, 20.0] 
    
    csv_content = "SieveSize_mm,Retained_Grams\n"
    
    for size, retained in zip(sieve_sizes, retained_grams):
        csv_content += f"{size:.3f},{retained:.1f}\n"

    Path(path).write_text(csv_content)
    print(f"\nSample CSV template written to: {path}")
    return path

def run_gsd_analysis(df):
    """
    Performs the core Grain Size Distribution calculations:
    % Retained, Cumulative % Retained, and % Finer.
    """
    
    # Ensure data is sorted by SieveSize (descending)
    df = df.sort_values(by='SieveSize_mm', ascending=False).reset_index(drop=True)
    
    # Total Mass (grams)
    total_mass_g = df['Retained_Grams'].sum()
    
    if total_mass_g == 0:
        raise ValueError("Total mass of the soil sample is zero. Cannot perform analysis.")

    # 1. Percentage Retained (%)
    df['PercentRetained_%'] = (df['Retained_Grams'] / total_mass_g) * 100.0

    # 2. Cumulative Mass Retained (grams)
    df['CumulativeRetained_Grams'] = df['Retained_Grams'].cumsum()

    # 3. Cumulative Percentage Retained (%)
    df['CumulativePercentRetained_%'] = (df['CumulativeRetained_Grams'] / total_mass_g) * 100.0

    # 4. Percentage Finer (%)
    # The percentage finer is 100 - Cumulative % Retained
    df['PercentFiner_%'] = 100.0 - df['CumulativePercentRetained_%']
    
    # Edge case correction: The last row (Pan/0.00 mm) should have 0% finer
    if not df.empty:
        df.loc[df.index[-1], 'PercentFiner_%'] = 0.0
        df.loc[df.index[-1], 'CumulativePercentRetained_%'] = 100.0

    df['TotalMass_g'] = total_mass_g
    
    return df

def calculate_gsd_params(df):
    """
    Determines D10, D30, D60 via log-interpolation and calculates Cu and Cc.
    """
    
    # Filter out the pan reading (SieveSize = 0.00) as it messes with log scale plotting/interpolation
    clean_df = df[df['SieveSize_mm'] > 0.0].copy()
    
    # Use only data points where % Finer is between 0 and 100
    interp_data = clean_df[(clean_df['PercentFiner_%'] > 0) & (clean_df['PercentFiner_%'] < 100)].copy()

    if interp_data.empty or len(interp_data) < 2:
        return {'D10': np.nan, 'D30': np.nan, 'D60': np.nan, 'Cu': np.nan, 'Cc': np.nan, 'Classification': "Insufficient Data"}

    # Use the natural logarithm of SieveSize (Particle Diameter D) for interpolation
    # Interpolate particle diameter D (log scale) as a function of Percent Finer P (linear scale)
    interp_func = interp1d(interp_data['PercentFiner_%'], np.log(interp_data['SieveSize_mm']), kind='linear')

    def get_D_value(percent_finer):
        """Interpolates and returns the particle diameter (D_x) in mm."""
        try:
            log_Dx = interp_func(percent_finer)
            return np.exp(log_Dx)
        except ValueError:
            # If the required percentage is outside the measurable range, return NaN
            return np.nan

    D10 = get_D_value(10.0)
    D30 = get_D_value(30.0)
    D60 = get_D_value(60.0)
    
    # Calculate Coefficient of Uniformity (Cu)
    Cu = D60 / D10 if D10 and D60 and D10 > 0 else np.nan
    
    # Calculate Coefficient of Curvature (Cc)
    Cc = (D30 ** 2) / (D60 * D10) if D10 and D30 and D60 and D60 * D10 > 0 else np.nan

    # Simplified Classification (for report and QC check)
    if not np.isnan(Cu) and not np.isnan(Cc):
        if D60 > 4.75 and Cu > CU_THRESHOLD and CC_MIN < Cc < 3.0:
            classification = "GW (Well-Graded Gravel)"
        elif D60 <= 4.75 and Cu > CU_THRESHOLD and CC_MIN < Cc < 3.0:
            classification = "SW (Well-Graded Sand)"
        else:
            classification = "Poorly-Graded or Other"
    else:
        classification = "Incomplete Data for Classification"
        
    return {
        'D10': D10, 'D30': D30, 'D60': D60, 
        'Cu': Cu, 'Cc': Cc, 
        'Classification': classification
    }

def check_qc(gsd_params):
    """QC Check based on completeness and logical consistency."""
    
    # Check 1: Are all main parameters successfully derived?
    is_complete = all(not np.isnan(gsd_params[key]) for key in ['D10', 'D30', 'D60', 'Cu', 'Cc'])
    
    # Check 2: Consistency check (D10 <= D30 <= D60 must hold true)
    is_consistent = False
    if is_complete:
        if gsd_params['D10'] <= gsd_params['D30'] <= gsd_params['D60']:
            is_consistent = True
        
    compliance_status = "Fully Compliant (IS Principle)" if is_complete and is_consistent else "Non-Compliant (Missing Parameters or Inconsistent)"
    
    return is_complete, is_consistent, compliance_status

def plot_gsd_curve(df, params):
    """Plots the GSD curve on a log scale and annotates Cu/Cc."""
    
    # Filter out pan reading (0.00 mm size) for log plot
    plot_df = df[df['SieveSize_mm'] > 0.0].copy()
    
    plt.figure(figsize=(10,6))
    
    # Plot % Finer vs. Particle Size (using log scale for x-axis)
    plt.plot(plot_df['SieveSize_mm'], plot_df['PercentFiner_%'], 'o-', 
             color='tab:blue', linewidth=2, markersize=5)
             
    # Set x-axis to log scale
    plt.xscale('log')
    
    # Mark D10, D30, D60 points
    for D_key, P_val in zip(['D10', 'D30', 'D60'], [10, 30, 60]):
        D_val = params.get(D_key, np.nan)
        if not np.isnan(D_val):
            # Mark the point on the curve
            plt.plot(D_val, P_val, 'X', color='red', markersize=8, zorder=5)
            # Draw lines to axes
            plt.axvline(x=D_val, color='gray', linestyle='--', linewidth=0.7, ymax=P_val/100)
            plt.axhline(y=P_val, color='gray', linestyle='--', linewidth=0.7, xmax=D_val/plt.xlim()[1])
            # Annotation
            plt.text(D_val * 1.5, P_val + 5, r"$D_{{{}}}$={:.2f} mm".format(D_key[1:], D_val), 
                     color='black', fontsize=10, ha='left')
                     
    # Annotate Cu and Cc results
    plt.text(plt.xlim()[0] * 3, 90, 
             r"$C_u$ = " + f"{params['Cu']:.2f}\n"
             r"$C_c$ = " + f"{params['Cc']:.2f}\n"
             f"Classification: {params['Classification']}",
             color='black', 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'), fontsize=12)

    # Axes and Aesthetics (FIXED: Using raw strings for LaTeX math)
    plt.xlabel(r"Particle Diameter $D$ (mm) [Log Scale]")
    plt.ylabel(r"Percentage Finer $P$ (%)")
    plt.title("Grain Size Distribution Curve (IS Principle)")
    plt.ylim(0, 100)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(full_png_path, dpi=150)
    plt.close()
    print(f"GSD Curve plot saved to {full_png_path}")

def generate_owl_file(params, qc_status, standard):
    """
    Generates a structured XML file representing the semantic OWL data.
    This simulates the output required by a software agent.
    """
    
    # --- XML/OWL Header ---
    xml_content = f"""<?xml version="1.0"?>
<rdf:RDF xmlns="http://geotech.ontology/gsd#"
     xml:base="http://geotech.ontology/gsd"
     xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
     xmlns:owl="http://www.w3.org/2002/07/owl#">

    <owl:Ontology rdf:about="http://geotech.ontology/gsd"/>

    <owl:NamedIndividual rdf:about="#GSD_Analysis_Run">
        <rdf:type rdf:resource="#GeotechnicalTestResult"/>
        
        <hasControllingStandard rdf:datatype="&xsd;string">{standard}</hasControllingStandard>
        <hasConfidenceLevel rdf:datatype="&xsd;string">{qc_status}</hasConfidenceLevel>
        
        <!-- Derived Parameters -->
        <hasD10Value>
            <QuantityValue>
                <hasUnit rdf:datatype="&xsd;string">mm</hasUnit>
                <hasValue rdf:datatype="&xsd;float">{params['D10']:.4f}</hasValue>
            </QuantityValue>
        </hasD10Value>

        <hasD60Value>
            <QuantityValue>
                <hasUnit rdf:datatype="&xsd;string">mm</hasUnit>
                <hasValue rdf:datatype="&xsd;float">{params['D60']:.4f}</hasValue>
            </QuantityValue>
        </hasD60Value>

        <hasCoefficientOfUniformity>
            <QuantityValue>
                <hasUnit rdf:datatype="&xsd;string">Unitless</hasUnit>
                <hasValue rdf:datatype="&xsd;float">{params['Cu']:.4f}</hasValue>
            </QuantityValue>
        </hasCoefficientOfUniformity>

        <hasCoefficientOfCurvature>
            <QuantityValue>
                <hasUnit rdf:datatype="&xsd;string">Unitless</hasUnit>
                <hasValue rdf:datatype="&xsd;float">{params['Cc']:.4f}</hasValue>
            </QuantityValue>
        </hasCoefficientOfCurvature>

        <hasSoilClassification rdf:datatype="&xsd;string">{params['Classification']}</hasSoilClassification>
    </owl:NamedIndividual>
</rdf:RDF>
"""
    # Write the XML content to the OWL file
    Path(full_owl_path).write_text(xml_content.strip())
    print(f"Semantic OWL data written to {full_owl_path}")
    
def generate_markdown_report(params, qc_status, standard, total_mass):
    """Generates the human-readable Markdown report component."""
    
    report = f"""# Grain Size Distribution Analysis Report
---

## 1. Test Summary and Compliance

| Parameter | Value |
| :--- | :--- |
| **Controlling Standard** | {standard} |
| **Total Sample Mass** | {total_mass:.2f} grams |
| **QC Compliance Status** | **{qc_status}** |

## 2. Derived Geotechnical Parameters

These parameters are derived from the interpolation of the GSD curve:

| Parameter | Symbol | Value | Unit |
| :--- | :--- | :--- | :--- |
| **Diameter (10% Finer)** | $D_{{10}}$ | {params['D10']:.3f} | mm |
| **Diameter (30% Finer)** | $D_{{30}}$ | {params['D30']:.3f} | mm |
| **Diameter (60% Finer)** | $D_{{60}}$ | {params['D60']:.3f} | mm |
| **Coefficient of Uniformity** | $C_u$ | {params['Cu']:.2f} | - |
| **Coefficient of Curvature** | $C_c$ | {params['Cc']:.2f} | - |

## 3. Soil Interpretation

Based on the calculated coefficients and the Indian Standard principles:

* **Classification:** {params['Classification']}
* **Interpretation:** Given $C_u = {params['Cu']:.2f}$ and $C_c = {params['Cc']:.2f}$, the soil exhibits {'good uniformity and curvature, leading to a well-graded designation.' if params['Classification'].startswith('W') else 'poor grading characteristics, suggesting a narrow range of particle sizes or a deficiency in intermediate sizes.'} The $D_{{60}}$ value indicates the material is primarily a {'gravel.' if params['D60'] > 4.75 else 'sand.'}

---
"""
    Path(full_md_path).write_text(report)
    print(f"Markdown report written to {full_md_path}")


# --- Main Execution ---

if __name__ == "__main__":

    # 1. Data Source Setup
    print("--- Geotechnical Grain Size Distribution (GSD) Analysis ---")
    csv_file = Path(write_sample_csv())
    print(f"\nUsing CSV: {csv_file}")

    # Read CSV
    df = pd.read_csv(csv_file, skipinitialspace=True)
    if df.empty:
        print("Error: Input data is empty. Exiting.")
        sys.exit(1)

    # 2. Core Calculations
    try:
        df_results = run_gsd_analysis(df.copy())
        df_results.to_csv(OUT_CSV, index=False)
        print(f"\nDetailed results written to {OUT_CSV}")
        
        # Determine total mass for reporting
        total_mass = df_results['TotalMass_g'].iloc[0]

        # 3. Parameter Determination
        gsd_params = calculate_gsd_params(df_results)

        # 4. Quality Control
        is_complete, is_consistent, qc_status = check_qc(gsd_params)
        
        if not is_complete:
            print("\nWARNING: Not all D-values could be interpolated. Check the input data range.")
        
    except ValueError as e:
        print(f"\nFATAL ERROR during calculation: {e}. Exiting.")
        sys.exit(1)

    # 5. Output Generation (Human and Agent Consumption)
    
    # Placeholder for the user-specified standard
    standard_used = "Indian Standard Code (Simulated IS 2720 principles)" 
    
    # Visualization (PNG)
    plot_gsd_curve(df_results, gsd_params)
    
    # Machine-Readable (OWL)
    generate_owl_file(gsd_params, qc_status, standard_used)
    
    # Human-Readable Summary (Markdown)
    generate_markdown_report(gsd_params, qc_status, standard_used, total_mass)

    print("\n--- GSD Analysis Complete ---")
    print(f"Classification: {gsd_params['Classification']}")
    print(f"Cu: {gsd_params['Cu']:.2f}, Cc: {gsd_params['Cc']:.2f}")
    print("Done.")
