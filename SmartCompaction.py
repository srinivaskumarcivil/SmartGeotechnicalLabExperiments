#!/usr/bin/env python3
"""
Interactive Smart Compaction (Dry + Wet) with CSV input prompt:
 - Option A: provide path to an existing CSV
 - Option B: generate a sample CSV template and use it
Then the script builds ontology+SWRL, runs reasoner (Pellet if available),
computes/falls back, fits compaction curves, computes OMC/MDD, plots ZAV curves.

Outputs:
 - SmartCompaction_Hybrid_G_user.owl
 - compaction_results_withG.csv
 - compaction_curve_withG.png
"""

import sys, os, math
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg') # Add this line to force a non-GUI backend for reliable saving
from pathlib import Path

# --- Core Owlready2 Imports (Consolidated) ---
from owlready2 import get_ontology, sync_reasoner_pellet, Imp, Thing, DataProperty, FunctionalProperty, JAVA_EXE

# --- Helper Function for Owlready2/Pellet Consistency ---
def safe_get_value(individual, prop_name):
    """Safely retrieves a data property value, handling both list (manual) and scalar (Pellet) formats."""
    val = getattr(individual, prop_name, None)
    if isinstance(val, list):
        return val[0] if val and val[0] is not None else None
    # If it's not a list (likely a scalar float from Pellet), return the scalar itself.
    return val if val is not None else None


# Define the output filenames
OUT_CSV = "compaction_results_withG.csv"
OUT_OWL = "SmartCompaction_Hybrid_G_user.owl"
OUT_PNG = "compaction_curve_withG.png"

# Determine the absolute path for saving files
# Use Path(__file__) to get the script's directory, ensuring files save correctly.
try:
    script_dir = Path(__file__).resolve().parent
except NameError:
    # Fallback if __file__ is not defined (e.g., in an interactive session)
    script_dir = Path(os.getcwd())
    
full_owl_path = script_dir / OUT_OWL
full_png_path = script_dir / OUT_PNG


ONTO_URI = "http://www.makarandsystems.ai/ontologies/SmartCompaction_Hybrid_G_user"
onto = get_ontology(ONTO_URI) 

SAMPLE_CSV = "compaction_test_input_sample.csv"
def write_sample_csv(path=SAMPLE_CSV):
    sample = """Change,Condition,AddedWater_g,SoilDryMass_g,ContainerEmpty_g,ContainerPlusDry_g,ContainerPlusWet_g,MouldEmptyWeight_g,MouldPlusSoil_g,MouldVolume_cc,SpecificGravity
Dry_1,Dry,100,2500,,,,5395,7188,1044,2.85
Dry_2,Dry,200,2500,,,,5395,7399,1044,2.85
Dry_3,Dry,300,2500,,,,5395,7568,1044,2.85
Dry_4,Dry,400,2500,,,,5395,7521,1044,2.85
Dry_5,Dry,500,2500,,,,5395,7301,1044,2.85
Wet_1,Wet,,2500,36.1,93.9,101.2,5395,7188,1044,2.85
Wet_2,Wet,,2500,36.5,82.8,89.8,5395,7399,1044,2.85
Wet_3,Wet,,2500,36.6,77.7,85.3,5395,7568,1044,2.85
Wet_4,Wet,,2500,36.9,71.0,78.3,5395,7521,1044,2.85
Wet_5,Wet,,2500,36.3,73.5,82.5,5395,7301,1044,2.85
"""
    Path(path).write_text(sample)
    print(f"Sample CSV template written to: {path}")
    return path

# ---------- Ask user for A or B (Data Source) ----------
print("Choose CSV input option:")
print("  A - I will provide an existing CSV path")
print("  B - Generate a sample CSV template and use it")
choice = input("Enter A or B (default B): ").strip().upper() or "B"

if choice not in ("A", "B"):
    print("Invalid choice, defaulting to B (generate sample).")
    choice = "B"

if choice == "A":
    csv_path = input("Enter path to your CSV file: ").strip()
    if csv_path == "":
        print("No path entered — exiting.")
        sys.exit(1)
    csv_file = Path(csv_path)
    if not csv_file.exists():
        print(f"File not found: {csv_file}")
        sys.exit(1)
else:
    csv_file = Path(write_sample_csv())

print(f"Using CSV: {csv_file}")

# =========================================================================
# FIX START: Defining scenario_choice and default_G before df is loaded/filtered
# =========================================================================

# ---------- Ask for analysis scenario ----------
print("\nChoose the soil analysis scenario:")
print("  D - Dry condition only (assuming dry weight is mass of solids)")
print("  W - Wet condition only (default)")
scenario_choice = input("Enter D or W (default W): ").strip().upper() or "W"

if scenario_choice not in ("D", "W"):
    print("Invalid scenario choice, defaulting to W (Wet condition only).")
    scenario_choice = "W"

# ---------- Ask for default Specific Gravity G ----------
default_G_input = input("Enter default Specific Gravity G (press Enter for 2.85): ").strip()
try:
    default_G = float(default_G_input) if default_G_input != "" else 2.85 
except ValueError:
    print("Invalid number; using default G = 2.85")
    default_G = 2.85
print(f"Default specific gravity G = {default_G}")

# ---------- Read CSV and FILTER based on scenario_choice ----------
df = pd.read_csv(csv_file)

if scenario_choice == "D":
    df = df[df["Condition"].str.strip().str.lower() == "dry"]
    print("Analysis filtered to **Dry** condition data only.")
elif scenario_choice == "W":
    # Explicitly filter for 'Wet' data if 'W' is chosen or defaulted
    df = df[df["Condition"].str.strip().str.lower() == "wet"]
    print("Analysis filtered to **Wet** condition data only (default).")

if df.empty:
    print("Error: Filtered data is empty. Exiting.")
    sys.exit(1)

# =========================================================================
# FIX END
# =========================================================================


# ---------- Ontology setup (rest of the script is unchanged) ----------
ONTO_URI = "http://www.makarandsystems.ai/ontologies/SmartCompaction_Hybrid_G_user"
onto = get_ontology(ONTO_URI)

with onto:
    class CompactionTest(Thing): pass
    class Change(Thing): pass

    # Inputs
    class hasCondition(DataProperty, FunctionalProperty): domain = [Change]; range = [str]
    class hasAddedWater_g(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasSoilDryMass_g(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasContainerEmpty_g(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasContainerPlusDry_g(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasContainerPlusWet_g(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasMouldEmptyWeight_g(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasMouldPlusSoil_g(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasMouldVolume_cc(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasSpecificGravity(DataProperty, FunctionalProperty): domain = [Change]; range = [float]

    # Computed outputs
    class hasWw_g(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasWd_g(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasWaterContent_pct(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasBulkDensity_gcc(DataProperty, FunctionalProperty): domain = [Change]; range = [float]
    class hasDryDensity_gcc(DataProperty, FunctionalProperty): domain = [Change]; range = [float]

    # Test-level outputs
    class hasOMC_pct(DataProperty, FunctionalProperty): domain = [CompactionTest]; range = [float]
    class hasMDD_gcc(DataProperty, FunctionalProperty): domain = [CompactionTest]; range = [float]

    # SWRL rules
    # Dry-case Ww/Wd assignment
    r1 = Imp()
    r1.set_as_rule("""
        Change(?c), hasCondition(?c, "Dry"), hasAddedWater_g(?c, ?aw), hasSoilDryMass_g(?c, ?sd)
        -> hasWw_g(?c, ?aw), hasWd_g(?c, ?sd)
    """)

    # Wet-case Ww & Wd from container weights
    r2 = Imp()
    r2.set_as_rule("""
        Change(?c), hasCondition(?c, "Wet"),
        hasContainerPlusWet_g(?c, ?w1), hasContainerPlusDry_g(?c, ?w3), hasContainerEmpty_g(?c, ?w2),
        subtract(?Ww, ?w1, ?w3), subtract(?Wd, ?w3, ?w2)
        -> hasWw_g(?c, ?Ww), hasWd_g(?c, ?Wd)
    """)

    # waterContent = (Ww/Wd)*100
    r3 = Imp()
    r3.set_as_rule("""
        Change(?c), hasWw_g(?c, ?Ww), hasWd_g(?c, ?Wd),
        divide(?r, ?Ww, ?Wd), multiply(?wc, ?r, 100)
        -> hasWaterContent_pct(?c, ?wc)
    """)

    # bulkDensity = (mouldPlusSoil - mouldEmpty) / mouldVolume
    r4 = Imp()
    r4.set_as_rule("""
        Change(?c), hasMouldPlusSoil_g(?c, ?mps), hasMouldEmptyWeight_g(?c, ?me), hasMouldVolume_cc(?c, ?vol),
        subtract(?num, ?mps, ?me),divide(?bulk, ?num, ?vol)
        -> hasBulkDensity_gcc(?c, ?bulk)
    """)

    # dryDensity = bulk / (1 + wc/100)
    r5 = Imp()
    r5.set_as_rule("""
        Change(?c), hasBulkDensity_gcc(?c, ?bulk), hasWaterContent_pct(?c, ?wc),
        divide(?r, ?wc, 100),add(?den, 1, ?r),divide(?dry, ?bulk, ?den)
        -> hasDryDensity_gcc(?c, ?dry)
    """)

# ---------- Create individuals from CSV ----------
test = onto.CompactionTest("CompactionTest_UserRun")
changes = []
for i, row in df.iterrows():
    name = str(row.get("Change", f"Change_{i+1}"))
    ch = onto.Change(name)
    ch.hasCondition = str(row.get("Condition", "")).strip()
    def set_if(col, prop):
        val = row.get(col, None)
        if pd.notna(val):
            # Assign as scalar for clean input/reasoner interaction
            setattr(ch, prop, float(val)) 
    set_if("AddedWater_g", "hasAddedWater_g")
    set_if("SoilDryMass_g", "hasSoilDryMass_g")
    set_if("ContainerEmpty_g", "hasContainerEmpty_g")
    set_if("ContainerPlusDry_g", "hasContainerPlusDry_g")
    set_if("ContainerPlusWet_g", "hasContainerPlusWet_g")
    set_if("MouldEmptyWeight_g", "hasMouldEmptyWeight_g")
    set_if("MouldPlusSoil_g", "hasMouldPlusSoil_g")
    set_if("MouldVolume_cc", "hasMouldVolume_cc")
    # specific gravity: take per-row or default
    if "SpecificGravity" in row and pd.notna(row["SpecificGravity"]):
        ch.hasSpecificGravity = float(row["SpecificGravity"])
    else:
        # This will use the corrected default_G value (2.85)
        ch.hasSpecificGravity = float(default_G) 
    changes.append(ch)

# ---------- Run Pellet reasoner (SWRL) if available ----------
print("\nRunning reasoner (Pellet) to apply SWRL arithmetic rules...")
try:
    with onto:
        sync_reasoner_pellet(infer_property_values=True, infer_data_property_values=True)
    print("Pellet reasoner finished. Inferred data properties available in ontology.")
    reasoner_ok = True
except Exception as e:
    print("Pellet reasoner not available or failed. Falling back to Python calculations. Error:", e)
    reasoner_ok = False

# ---------- Extract/fallback compute results ----------
print(f"Current Working Directory: {os.getcwd()}") # Added for debugging
records = []
for ch in changes:
    
    # 1. Fetch possibly-inferred values using the safe helper
    Ww = safe_get_value(ch, "hasWw_g")
    Wd = safe_get_value(ch, "hasWd_g")
    wc = safe_get_value(ch, "hasWaterContent_pct")
    bulk = safe_get_value(ch, "hasBulkDensity_gcc")
    dry = safe_get_value(ch, "hasDryDensity_gcc")

    # 2. Fallback Calculation 
    
    # --- Ww, Wd, wc fallback ---
    if Ww is None or Wd is None or wc is None or pd.isna(Ww) or pd.isna(Wd):
        if ch.hasCondition.strip().lower() == "dry":
            Ww = safe_get_value(ch, "hasAddedWater_g") or 0.0
            Wd = safe_get_value(ch, "hasSoilDryMass_g") or 2500.0
        else:
            w1 = safe_get_value(ch, "hasContainerPlusWet_g") or 0.0
            w2 = safe_get_value(ch, "hasContainerEmpty_g") or 0.0
            w3 = safe_get_value(ch, "hasContainerPlusDry_g") or 0.0
            Ww = w1 - w3
            Wd = (w3 - w2) if (w3 - w2) != 0 else float("nan")
        wc = (Ww / Wd) * 100.0 if (Wd and not math.isnan(Wd) and Wd != 0) else float("nan")
        
        # Write back (only necessary if fallback occurred)
        ch.hasWw_g = [float(Ww)]
        ch.hasWd_g = [float(Wd)]
        ch.hasWaterContent_pct = [float(wc)]

    # --- Bulk Density fallback ---
    if bulk is None or pd.isna(bulk):
        mps = safe_get_value(ch, "hasMouldPlusSoil_g")
        me = safe_get_value(ch, "hasMouldEmptyWeight_g") or 0.0
        vol = safe_get_value(ch, "hasMouldVolume_cc")
        
        # Calculate/default missing inputs and write them back as [list]
        if mps is None or pd.isna(mps):
            mps = me + (Wd + Ww) # Calculate total mass
            ch.hasMouldPlusSoil_g = [float(mps)] 
        if vol is None or vol == 0:
            vol = 1000.0
            ch.hasMouldVolume_cc = [float(vol)] 
        
        bulk = (mps - me) / vol
        
        # Write back (only necessary if fallback occurred)
        ch.hasBulkDensity_gcc = [float(bulk)] 

    # --- Dry Density fallback ---
    if dry is None or pd.isna(dry):
        dry = bulk / (1 + wc/100.0) if (not math.isnan(wc) and wc is not None) else float("nan")

        # Write back (only necessary if fallback occurred)
        ch.hasDryDensity_gcc = [float(dry)] 
        
    # 3. Create record (use the final calculated Python variables)
    records.append({
        "Change": ch.name,
        "Condition": ch.hasCondition,
        "Ww_g": float(Ww),
        "Wd_g": float(Wd),
        "WaterContent_pct": float(wc),
        # Use safe_get_value for consistency in fetching the mould mass
        "MouldPlusSoil_g": float(safe_get_value(ch, "hasMouldPlusSoil_g")),
        "BulkDensity_g/cc": float(bulk),
        "DryDensity_g/cc": float(dry),
        "SpecificGravity": float(safe_get_value(ch, "hasSpecificGravity"))
    })

# ---------- Save results (CSV) ----------
out_df = pd.DataFrame(records)
out_df.to_csv(OUT_CSV, index=False)
print(f"\nResults written to {OUT_CSV}")

# ---------- Fit per-scenario and compute OMC/MDD ----------
omc_mdd = {}
# We group by condition even if only one condition is selected, as a list of points
for cond, group in out_df.groupby("Condition"):
    w = group["WaterContent_pct"].values
    g = group["DryDensity_g/cc"].values
    if len(w) >= 3 and np.all(np.isfinite(w)) and np.all(np.isfinite(g)):
        # Fit a quadratic curve
        coeff = np.polyfit(w, g, 2)
        # Calculate OMC (vertex x-coordinate: -b / 2a)
        omc = -coeff[1] / (2 * coeff[0])
        # Calculate MDD (vertex y-coordinate)
        mdd = np.polyval(coeff, omc)
    else:
        omc = float("nan"); mdd = float("nan")
    omc_mdd[cond] = (omc, mdd)
    
    # We assign test-level properties only for the condition that was run
    if cond.strip().lower() == "dry" or cond.strip().lower() == "wet":
        
        # --- ROBUST OMC CLEARING ---
        if hasattr(test, 'hasOMC_pct'):
            omc_val = getattr(test, 'hasOMC_pct')
            if isinstance(omc_val, list) and omc_val is not None:
                 del omc_val[:]
        
        # --- ROBUST MDD CLEARING ---
        if hasattr(test, 'hasMDD_gcc'):
            mdd_val = getattr(test, 'hasMDD_gcc')
            if isinstance(mdd_val, list) and mdd_val is not None:
                 del mdd_val[:]

        # FINAL, ROBUST FIX: Assign a scalar value or None.
        
        # Determine the scalar value to assign
        omc_scalar = float(omc) if not math.isnan(omc) else None
        mdd_scalar = float(mdd) if not math.isnan(mdd) else None
        
        # Assign the scalar or None directly.
        test.hasOMC_pct = omc_scalar
        test.hasMDD_gcc = mdd_scalar

# ---------- Zero Air Voids (ZAV) curves, per distinct G values ----------
# Create a smooth range for plotting
w_plot = np.linspace(0, max(20, out_df["WaterContent_pct"].max() + 5), 300)
G_values = sorted(set(out_df["SpecificGravity"].round(3).values.tolist()))
ZAV = {}
for G in G_values:
    w_dec = w_plot / 100.0
    rho_w = 1.0  # g/cc for water
    # ZAV formula: gamma_d = (G * rho_w) / (1 + G * w)
    gamma_d_zav = (G * rho_w) / (1 + G * w_dec)
    ZAV[G] = (w_plot, gamma_d_zav)

# ---------- Plot scenario(s) + ZAV curves ----------
plt.figure(figsize=(10,6))
colors = {"Dry":"tab:blue","Wet":"tab:orange"}
for cond, group in out_df.groupby("Condition"):
    w = group["WaterContent_pct"].values
    g = group["DryDensity_g/cc"].values
    
    # quadratic fit for plotting
    if len(w) >= 3:
        coeff = np.polyfit(w, g, 2)
        wr = np.linspace(min(w)-1, max(w)+1, 300)
        gr = np.polyval(coeff, wr)
        # Use the values saved earlier from omc_mdd
        omc_val, mdd_val = omc_mdd[cond]
        plt.plot(wr, gr, label=f"{cond} fit (OMC={omc_val:.2f}%, MDD={mdd_val:.3f})", color=colors.get(cond))
    
    plt.scatter(w, g, label=f"{cond} points", s=60, color=colors.get(cond))

# plot ZAVs
for G,(wz,gz) in ZAV.items():
    plt.plot(wz, gz, '--', label=f"ZAV (G={G})", color='black', alpha=0.6)

plt.xlabel("Water content (%)")
plt.ylabel("Dry density (g/cc)")
plt.title("Compaction curves with Zero Air Voids (ZAV) family")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(full_png_path, dpi=150) # Save using absolute path
plt.close() # Close plot to free up resources
# plt.show() # Disabled/Commented out to avoid GUI dependency
print(f"Plot saved to {full_png_path}")

# ---------- Save ontology ----------
onto.save(file=str(full_owl_path), format="rdfxml") # Save using absolute path
print(f"Ontology saved to {full_owl_path}")

# ---------- Summary ----------
print("\nOMC & MDD per scenario:")
for cond, (omc, mdd) in omc_mdd.items():
    print(f"  {cond}: OMC = {omc:.3f} %, MDD = {mdd:.4f} g/cc")

print("\nDone.")
