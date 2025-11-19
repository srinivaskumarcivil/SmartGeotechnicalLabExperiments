#!/usr/bin/env python3
"""
Geotechnical Consolidation Test Analysis - Taylor's Square Root of Time Method.
Calculates the Coefficient of Consolidation (Cv) using the t90 method.
"""

import sys
import os
import math
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import linregress 
from scipy.interpolate import interp1d

# Set non-GUI backend for reliable saving
matplotlib.use('Agg')

# --- File Definitions ---
OUT_CSV = "consolidation_taylor_results.csv"
OUT_PNG = "consolidation_taylor_plot.png"
SAMPLE_CSV = "consolidation_taylor_sample.csv"

# Geotechnical Constants and Parameters (Example values for double drainage)
INITIAL_HEIGHT_MM = 20.0        # H0 (Initial height of the sample)
DOUBLE_DRAINAGE = True          # True for double drainage (standard for laboratory test)
HDR_MM = INITIAL_HEIGHT_MM / 2.0 if DOUBLE_DRAINAGE else INITIAL_HEIGHT_MM  # H_dr (Max drainage path)
T90 = 0.848                     # Time factor for 90% consolidation (T_v = 0.848)

# Determine the script's directory for saving files
try:
    script_dir = Path(__file__).resolve().parent
except NameError:
    script_dir = Path(os.getcwd())
    
full_png_path = script_dir / OUT_PNG


def write_sample_csv(path=SAMPLE_CSV):
    """
    Generates sample data for a single stress increment (Dial Reading vs. Time).
    Time is in minutes. Dial reading simulates vertical settlement.
    """
    # Time (min) - standard time intervals for consolidation
    time_min = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0, 480.0, 1440.0])
    
    # Dial Reading (mm) - simulated data showing settlement
    dial_reading_mm = np.array([5.000, 5.080, 5.140, 5.250, 5.400, 5.600, 5.850, 6.100, 6.300, 6.450, 6.550, 6.600, 6.630, 6.650])
    
    # Define the stress increment (for documentation)
    stress_increment_kPa = 200.0
    
    csv_content = "Time_min,DialReading_mm,StressIncrement_kPa\n"
    
    for t, dr in zip(time_min, dial_reading_mm):
        csv_content += f"{t:.2f},{dr:.3f},{stress_increment_kPa:.1f}\n"

    Path(path).write_text(csv_content)
    print(f"\nSample CSV template written to: {path}")
    return path

def run_taylor_analysis(df):
    """
    Performs the calculations required for Taylor's method (sqrt(t) plot).
    """
    
    # 1. Calculate Settlement and sqrt(Time)
    # Assume settlement starts from the first reading (Time=0)
    initial_reading = df['DialReading_mm'].iloc[0]
    df['Settlement_mm'] = df['DialReading_mm'] - initial_reading 
    df['SqrtTime_min'] = np.sqrt(df['Time_min'])
    
    # 2. Determine the initial linear portion for T_0 to T_50
    # Typically, the first few points form a straight line through the origin.
    # We will use the first 6 points (excluding t=0) for linear regression
    linear_data = df.iloc[1:7].copy() 
    
    # Perform linear regression on the initial portion
    slope_m, intercept_c, _, _, _ = linregress(linear_data['SqrtTime_min'], linear_data['Settlement_mm'])
    
    # The intercept 'c' is typically near zero, but Taylor's method uses a tangent line
    # passing through the origin (0,0) and the fitted data. 
    # Let's use the average of the initial slope ignoring the intercept (m_avg = sum(y/x)/n)
    m_avg = np.mean(linear_data['Settlement_mm'] / linear_data['SqrtTime_min'])
    
    # Use the simple regression slope for the tangent line estimation (it's often better behaved)
    m_initial = slope_m
    
    # 3. Define the 90% consolidation line (Slope m_90 = 1.15 * m_initial)
    m_90 = 1.15 * m_initial
    
    # 4. Find the intersection point to determine sqrt(t90)
    # The intersection is between the actual settlement curve and the 1.15*m_initial line, 
    # which starts at the origin (0,0).
    
    # Find the index where the actual settlement curve crosses the 90% line
    # The 90% line equation is: S_90 = m_90 * sqrt(t)
    
    # We look for the point where the actual Settlement_mm is approximately equal to S_90
    df['Settlement_90_Line'] = m_90 * df['SqrtTime_min']
    
    # Find the minimum difference between the actual curve and the 90% line
    df['Diff'] = df['Settlement_mm'] - df['Settlement_90_Line']
    
    # We are looking for where Diff crosses zero or is minimized after the linear part.
    # We'll use interpolation to find the precise intersection.
    
    # Create an interpolating function for the difference ('Diff') vs. 'SqrtTime_min'
    # Use only data where settlement is increasing (which is always true in consolidation)
    try:
        # Create a function to interpolate Diff values
        f_diff = interp1d(df['SqrtTime_min'], df['Diff'], kind='linear', fill_value="extrapolate")
        
        # Search for the root (where Diff is zero) in the valid range
        # We search between a small SqrtTime and the max SqrtTime
        sqrt_t_search_range = np.linspace(df['SqrtTime_min'].iloc[2], df['SqrtTime_min'].max(), 500)
        
        # Find where the sign of the difference changes
        diff_at_search_range = f_diff(sqrt_t_search_range)
        
        # Find the index where the sign flips from positive to negative (or closest to zero)
        # This is the point where the actual curve crosses the 1.15 line
        
        # Get the index of the point closest to zero (absolute minimum difference)
        intersection_index = np.argmin(np.abs(diff_at_search_range))
        sqrt_t90_val = sqrt_t_search_range[intersection_index]
        
    except ValueError:
        # Fallback if interpolation fails (e.g., data is too short)
        print("Warning: Interpolation failed to find precise t90. Using max data point as estimate.")
        sqrt_t90_val = df['SqrtTime_min'].max()
    
    t90_min = sqrt_t90_val ** 2
    
    # 5. Calculate Cv (Coefficient of Consolidation)
    # Cv (mm^2/min) = (T90 * Hdr^2) / t90
    
    Cv_mm2_min = (T90 * (HDR_MM ** 2)) / t90_min
    
    return df, t90_min, Cv_mm2_min, m_initial, m_90, sqrt_t90_val


def plot_taylor_method(df, t90_min, Cv_mm2_min, m_initial, m_90, sqrt_t90_val):
    """Plots Settlement vs. Sqrt(Time) and annotates t90 and Cv."""
    
    plt.figure(figsize=(10,6))
    
    sqrt_t_max = df['SqrtTime_min'].max()
    
    # 1. Plot Actual Data
    plt.plot(df['SqrtTime_min'], df['Settlement_mm'], 'o-', color='tab:blue', 
             linewidth=2, markersize=6, label=r"Measured Settlement ($\Delta H$)")
             
    # 2. Plot Initial Linear Tangent (extrapolated slightly past intersection)
    sqrt_t_line = np.linspace(0, sqrt_t_max * 1.05, 100)
    S_initial_line = m_initial * sqrt_t_line
    plt.plot(sqrt_t_line, S_initial_line, '--', color='green', linewidth=1.5, 
             label=r"Initial Tangent Slope ($m_{init}$)")

    # 3. Plot the 90% Consolidation Line (1.15 * m_initial)
    S_90_line = m_90 * sqrt_t_line
    plt.plot(sqrt_t_line, S_90_line, ':', color='red', linewidth=1.5, 
             label=r"90\% Consolidation Line ($1.15 \cdot m_{init}$)")
             
    # 4. Mark t90 (Intersection Point)
    S_at_t90 = m_90 * sqrt_t90_val
    
    plt.plot(sqrt_t90_val, S_at_t90, 'X', color='red', markersize=10, 
             label=r"$\sqrt{t_{90}}$ Point")
    
    # Draw vertical line to mark sqrt(t90) on the x-axis
    plt.axvline(x=sqrt_t90_val, color='red', linestyle='-.', linewidth=1, ymax=S_at_t90/plt.ylim()[1])
    
    # Draw horizontal line to mark d90 on the y-axis
    plt.axhline(y=S_at_t90, color='red', linestyle='-.', linewidth=1, xmax=sqrt_t90_val/plt.xlim()[1])

    # 5. Annotate Results (FIXED: Separated f-string interpolation from raw LaTeX units)
    plt.text(sqrt_t_max * 0.05, df['Settlement_mm'].max() * 0.95, 
             r"$H_{dr}$ = " + f"{HDR_MM:.1f} mm\n"
             # Split the f-string and raw string literal to avoid misinterpreting \min
             r"$\sqrt{t_{90}}$ = " + f"{sqrt_t90_val:.2f}" + r" $\min^{1/2}$\n"
             r"$t_{90}$ = " + f"{t90_min:.2f} min\n"
             # Split the f-string and raw string literal to avoid misinterpreting \m or \mm
             r"$C_v$ = " + f"{Cv_mm2_min:.2f}" + r" $\mathrm{mm}^2/\min$", 
             color='black',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray'), fontsize=12)

    # Axes and Aesthetics
    plt.xlabel(r"Square Root of Time $\sqrt{t}$ ($\min^{1/2}$)")
    plt.ylabel(r"Settlement $\Delta H$ (mm)")
    plt.title("Consolidation Test - Taylor's $\sqrt{t}$ Method")
    plt.legend(loc='lower right')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(full_png_path, dpi=150)
    plt.close()
    # FIX: Escaped the literal 't' in the LaTeX string using double braces {{t}}
    print(rf"Taylor's $\sqrt{{t}}$ plot saved to {full_png_path}")

# --- Main Execution ---

if __name__ == "__main__":

    print("--- Geotechnical Consolidation Analysis (Taylor's Method) ---")
    
    # Data source setup
    csv_file = Path(write_sample_csv())
    print(f"\nUsing CSV: {csv_file}")

    # Read CSV
    df = pd.read_csv(csv_file, skipinitialspace=True)
    if df.empty:
        print("Error: Input data is empty. Exiting.")
        sys.exit(1)

    # 1. Calculations
    df_results, t90, Cv, m_initial, m_90, sqrt_t90 = run_taylor_analysis(df.copy())
    df_results.to_csv(OUT_CSV, index=False)
    print(f"\nDetailed results written to {OUT_CSV}")

    # 2. Plotting
    plot_taylor_method(df_results, t90, Cv, m_initial, m_90, sqrt_t90)
    
    # 3. Summary
    print("\n--- Consolidation Test Results Summary (Taylor's Method) ---")
    print(f"Maximum Drainage Path ($H_{{dr}}$): {HDR_MM:.1f} mm")
    print(f"Initial Tangent Slope ($m_{{init}}$): {m_initial:.3f}")
    print(f"90% Consolidation Time ($t_{{90}}$): {t90:.3f} minutes")
    print(f"Coefficient of Consolidation ($C_v$): {Cv:.3f} mm²/min")
    print("\nDone.")
