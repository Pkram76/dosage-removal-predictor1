import sys
import os
import filecmp

# Add project root to sys.path
project_root = r"c:\Users\psudh\OneDrive\Desktop\dosage-removal-predictor"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd

print("=== STAGE 2 VERIFICATION TEST SUITE ===")

print("\n1. Testing Data Package & Immutability...")
from data import C28_MB_DATA, SILVERSOL_PB_DATA
from data.c28_data import get_c28_experimental_dataframe
from data.silversol_data import get_silversol_experimental_dataframe

# Test immutability
try:
    C28_MB_DATA["temperature_k"] = 300.0
    raise AssertionError("C28_MB_DATA should be immutable!")
except TypeError:
    print("-> Confirmed: C28_MB_DATA is strictly immutable (MappingProxyType).")

try:
    SILVERSOL_PB_DATA["temperature_k"] = 300.0
    raise AssertionError("SILVERSOL_PB_DATA should be immutable!")
except TypeError:
    print("-> Confirmed: SILVERSOL_PB_DATA is strictly immutable (MappingProxyType).")

df_c28 = get_c28_experimental_dataframe()
assert len(df_c28) == 6, f"Expected 6 rows for C28, got {len(df_c28)}"
assert list(df_c28.columns) == ["Ce (mg/L)", "qe (mg/g)"]
print("-> C28 DataFrame verified: 6 paired observations.")

df_silversol = get_silversol_experimental_dataframe()
assert len(df_silversol) == 6, f"Expected 6 rows for Silversol, got {len(df_silversol)}"
assert "Removal experimental (%)" in df_silversol.columns
print("-> Silversol DataFrame verified: 6 observations with remapped columns.")

print("\n2. Testing System Registry...")
from models import get_system, get_all_systems, get_system_choices

choices = get_system_choices()
assert len(choices) == 2, f"Expected 2 system choices, got {len(choices)}"
print(f"-> Registered systems: {choices}")

c28_sys = get_system("c28_mb")
silversol_sys = get_system("silversol_pb")
assert c28_sys.system_id == "c28_mb"
assert silversol_sys.system_id == "silversol_pb"
assert c28_sys.modeling_paradigm == "isotherm"
assert silversol_sys.modeling_paradigm == "dose_response"
print("-> System instances retrieved cleanly from registry.")

print("\n3. Testing C28 System (Isotherm-Driven Engine)...")
bench_c28 = c28_sys.get_benchmark_parameters()
assert "Langmuir" in bench_c28 and "Freundlich" in bench_c28 and "Sips" in bench_c28

# Verify benchmark parameter values
assert abs(bench_c28['Langmuir']['param_dict']['Qmax'] - 134.824410) < 1e-4
assert abs(bench_c28['Langmuir']['param_dict']['KL'] - 0.180831) < 1e-4
assert abs(bench_c28['Freundlich']['param_dict']['KF'] - 38.636918) < 1e-4
assert abs(bench_c28['Freundlich']['param_dict']['nF'] - 4.164049) < 1e-4
assert abs(bench_c28['Sips']['param_dict']['Qs'] - 216.100429) < 1e-4
assert abs(bench_c28['Sips']['param_dict']['Ks'] - 0.018610) < 1e-4
assert abs(bench_c28['Sips']['param_dict']['ns'] - 0.428995) < 1e-4
print("-> C28 Benchmark parameters verified against Cell 7.")

# Test re-fitting
print("   Running C28 refit_models()...")
refit_c28 = c28_sys.refit_models()
comp_c28 = c28_sys.compare_parameters(bench_c28, refit_c28)
assert len(comp_c28) > 0
max_delta_c28 = comp_c28['Rel Diff (%)'].abs().max()
assert max_delta_c28 < 1e-4, f"Refitting discrepancy in C28! Max rel diff: {max_delta_c28}%"
print(f"-> C28 Re-fitting reproduces benchmark parameters with max rel delta = {max_delta_c28:.2e}%.")

# Test single point prediction
pt_c28 = c28_sys.predict_point(30.0, 0.5, model_name="Langmuir")
assert abs(pt_c28['Ce (mg/L)'] - 3.567046) < 1e-5
assert abs(pt_c28['qe (mg/g)'] - 52.865908) < 1e-5
assert abs(pt_c28['Removal (%)'] - 88.109847) < 1e-5
print("-> C28 predict_point matches Cell 15 Case 0.")

# Test batch grid (900 cases)
c0_grid = np.linspace(30.0, 600.0, 100)
batch_c28 = c28_sys.predict_batch(c0_grid, [0.5, 1.0, 2.0])
assert len(batch_c28) == 900, f"Expected 900 cases, got {len(batch_c28)}"
# Mass balance invariant check on all 900 cases
invariants_c28 = np.abs(batch_c28['C0 (mg/L)'] - (batch_c28['Ce (mg/L)'] + batch_c28['Dosage (g/L)'] * batch_c28['qe (mg/g)']))
max_inv_c28 = invariants_c28.max()
assert max_inv_c28 < 1e-10, f"Mass balance invariant failed on batch: max {max_inv_c28}"
print(f"-> C28 900-case batch prediction executed. Max mass balance residual: {max_inv_c28:.2e}.")

print("\n4. Testing Silversol System (Dose-Response Engine)...")
bench_silver = silversol_sys.get_benchmark_parameters()
shared_b = bench_silver['Shared Concentration-Aware']
assert abs(shared_b['param_dict']['a'] - 93.210421) < 1e-4
assert abs(shared_b['param_dict']['b'] - 4.355997) < 1e-4
assert abs(shared_b['param_dict']['k'] - 0.256489) < 1e-4
assert abs(shared_b['R_squared'] - 0.9964) < 1e-3
assert abs(shared_b['RMSE'] - 0.7676) < 1e-3
assert abs(bench_silver['CV']['R_squared'] - 0.9840) < 1e-3
print("-> Silversol Benchmark parameters and CV metrics verified against Cells 12 & 18.")

# Test re-fitting
print("   Running Silversol refit_models() (including separate fits & CV)...")
refit_silver = silversol_sys.refit_models()
comp_silver = silversol_sys.compare_parameters(bench_silver, refit_silver)
assert len(comp_silver) > 0
max_delta_silver = comp_silver['Rel Diff (%)'].abs().max()
assert max_delta_silver < 1e-4, f"Refitting discrepancy in Silversol! Max rel diff: {max_delta_silver}%"
print(f"-> Silversol Re-fitting reproduces benchmark parameters with max rel delta = {max_delta_silver:.2e}%.")

# Test point predictions and derived Ce/qe
pt_silver = silversol_sys.predict_point(100.0, 5.0)
assert abs(pt_silver['Removal (%)'] - 67.357743) < 1e-4
assert abs(pt_silver['Ce (mg/L)'] - 32.642257) < 1e-4
assert abs(pt_silver['qe (mg/g)'] - 13.471549) < 1e-4
assert len(pt_silver['warnings']) == 0  # In-domain: no warnings
print("-> Silversol predict_point matches Cell 14 Row 0.")

# Test extrapolation warning
pt_extrap = silversol_sys.predict_point(600.0, 2.0)  # C0 > 500, D < 5
assert len(pt_extrap['warnings']) > 0
print(f"-> Silversol extrapolation warning fired correctly: '{pt_extrap['warnings'][0]}'")

# Test batch grid
batch_silver = silversol_sys.predict_batch([100.0, 300.0, 500.0], [5.0, 15.0, 35.0])
assert len(batch_silver) == 9
# Mass balance invariant check on all 9 cases
invariants_silver = np.abs(batch_silver['C0 (mg/L)'] - (batch_silver['Ce (mg/L)'] + batch_silver['Dosage (g/L)'] * batch_silver['qe (mg/g)']))
max_inv_silver = invariants_silver.max()
assert max_inv_silver < 1e-12, f"Mass balance invariant failed on Silversol: max {max_inv_silver}"
print(f"-> Silversol batch prediction executed. Max mass balance residual: {max_inv_silver:.2e}.")

print("\n5. Checking Integrity of Original Notebooks...")
nb1 = os.path.join(project_root, "c28_complete_verified_workflow_six_point.ipynb")
nb2 = os.path.join(project_root, "Silversol_Pb_workflow.ipynb")
nb1_bk = os.path.join(project_root, ".notebooks_backup", "c28_complete_verified_workflow_six_point.ipynb")
nb2_bk = os.path.join(project_root, ".notebooks_backup", "Silversol_Pb_workflow.ipynb")

assert filecmp.cmp(nb1, nb1_bk, shallow=False), "c28 notebook was modified!"
assert filecmp.cmp(nb2, nb2_bk, shallow=False), "Silversol notebook was modified!"
print("-> CONFIRMED: Original notebooks are 100% byte-for-byte identical to their initial state.")

print("\n>>> ALL STAGE 2 VERIFICATION TESTS PASSED WITH 100% SUCCESS! <<<")
