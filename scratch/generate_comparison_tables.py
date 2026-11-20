import sys
import os
project_root = r"c:\Users\psudh\OneDrive\Desktop\dosage-removal-predictor"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
from models.c28_system import C28MethyleneBlueSystem
from models.silversol_system import SilversolPbSystem

print("=== GENERATING FULL PRECISION COMPARISON TABLES ===")

# 1. C28 System Comparison
c28_sys = C28MethyleneBlueSystem()
refit_c28 = c28_sys.refit_models()
bench_c28 = c28_sys.get_benchmark_parameters()

c28_rows = []
# Langmuir
p_lang = refit_c28['Langmuir']['param_dict']
c28_rows.append(('Langmuir Qmax (mg/g)', 134.824410473177, p_lang['Qmax']))
c28_rows.append(('Langmuir KL (L/mg)', 0.18083104411772052, p_lang['KL']))
c28_rows.append(('Langmuir R_squared', 0.8970757805128456, refit_c28['Langmuir']['R_squared']))
c28_rows.append(('Langmuir RMSE (mg/g)', 14.504949514838612, refit_c28['Langmuir']['RMSE']))
c28_rows.append(('Langmuir SSE (mg/g)^2', 1262.361390499256, refit_c28['Langmuir']['SSE']))

# Freundlich
p_freund = refit_c28['Freundlich']['param_dict']
c28_rows.append(('Freundlich KF', 38.63691775884664, p_freund['KF']))
c28_rows.append(('Freundlich nF', 4.1640489839544035, p_freund['nF']))
c28_rows.append(('Freundlich R_squared', 0.9507653761747806, refit_c28['Freundlich']['R_squared']))
c28_rows.append(('Freundlich RMSE (mg/g)', 10.032159800701168, refit_c28['Freundlich']['RMSE']))
c28_rows.append(('Freundlich SSE (mg/g)^2', 603.8654619472382, refit_c28['Freundlich']['SSE']))

# Sips
p_sips = refit_c28['Sips']['param_dict']
c28_rows.append(('Sips Qs (mg/g)', 216.10042858034825, p_sips['Qs']))
c28_rows.append(('Sips Ks (L/mg)', 0.01861015276189635, p_sips['Ks']))
c28_rows.append(('Sips ns', 0.42899512046258587, p_sips['ns']))
c28_rows.append(('Sips R_squared', 0.9629780006764504, refit_c28['Sips']['R_squared']))
c28_rows.append(('Sips RMSE (mg/g)', 8.69931618776602, refit_c28['Sips']['RMSE']))
c28_rows.append(('Sips SSE (mg/g)^2', 454.0686138616194, refit_c28['Sips']['SSE']))

print("\n--- C28 FITTING & METRICS PARITY ---")
for param, orig, ext in c28_rows:
    diff = abs(orig - ext)
    rel_diff = (diff / abs(orig) * 100.0) if orig != 0 else 0.0
    status = "VERIFIED MATCH" if diff < 1e-6 else "DISCREPANCY"
    print(f"{param:<26} | Orig: {orig:18.8f} | Ext: {ext:18.8f} | AbsDiff: {diff:10.2e} | RelDiff: {rel_diff:9.2e}% | {status}")

# C28 Point Predictions (Cell 11)
ce_obs = np.array([1.0, 2.0, 16.6, 90.5, 169.9, 308.5])
qe_obs = np.array([19.9, 56.0, 82.0, 112.6, 140.2, 146.1])

cell11_data = [
    # (Ce, qe, l_pred, l_res, f_pred, f_res, s_pred, s_res)
    (1.0, 19.9, 20.646848, -0.746848, 38.636918, -18.736918, 33.122937, -13.222937),
    (2.0, 56.0, 35.809823, 20.190177, 45.634688, 10.365312, 42.345612, 13.654388),
    (16.6, 82.0, 101.133429, -19.133429, 75.859940, 6.140060, 81.387868, 0.612132),
    (90.5, 112.6, 127.060357, -14.460357, 113.996978, -1.396978, 120.082066, -7.482066),
    (169.9, 140.2, 130.574384, 9.625616, 132.612774, 7.587226, 134.200808, 5.999192),
    (308.5, 146.1, 132.450172, 13.649828, 153.037998, -6.937998, 146.758732, -0.658732),
]

print("\n--- C28 CELL 11 POINT PREDICTIONS PARITY ---")
for i, (ce, qe, lp, lr, fp, fr, sp, sr) in enumerate(cell11_data):
    # Langmuir
    l_calc = c28_sys.predict_point(ce, 0.0001, model_name='Langmuir') # or direct
    from models.isotherms import langmuir, freundlich, sips
    lp_ext = langmuir(ce, 134.824410473177, 0.18083104411772052)
    lr_ext = qe - lp_ext
    fp_ext = freundlich(ce, 38.63691775884664, 4.1640489839544035)
    fr_ext = qe - fp_ext
    sp_ext = sips(ce, 216.10042858034825, 0.01861015276189635, 0.42899512046258587)
    sr_ext = qe - sp_ext
    print(f"Point {i} (Ce={ce:5.1f}) | Lang: {lp_ext:10.6f} vs {lp:10.6f} (diff={abs(lp_ext-lp):.2e}) | Freund: {fp_ext:10.6f} vs {fp:10.6f} (diff={abs(fp_ext-fp):.2e}) | Sips: {sp_ext:10.6f} vs {sp:10.6f} (diff={abs(sp_ext-sp):.2e})")

# 2. Silversol System Comparison
silversol_sys = SilversolPbSystem()
refit_silver = silversol_sys.refit_models()
bench_silver = silversol_sys.get_benchmark_parameters()

silver_rows = []
# Shared model
p_sh = refit_silver['Shared Concentration-Aware']['param_dict']
silver_rows.append(('Shared Asymptote a (%)', 93.21042139380761, p_sh['a']))
silver_rows.append(('Shared Drop b (%)', 4.355997407009881, p_sh['b']))
silver_rows.append(('Shared Rate k (L/g)', 0.2564890685285085, p_sh['k']))
silver_rows.append(('Shared R_squared', 0.9963760432314541, refit_silver['Shared Concentration-Aware']['R_squared']))
silver_rows.append(('Shared RMSE (%)', 0.7676060136262453, refit_silver['Shared Concentration-Aware']['RMSE']))
silver_rows.append(('Shared MAE (%)', 0.6338104523097126, refit_silver['Shared Concentration-Aware']['MAE']))
silver_rows.append(('Shared MAPE (%)', 0.8505164741355095, refit_silver['Shared Concentration-Aware']['MAPE (%)']))

# Separate fits
sep_ext = refit_silver['Separate Baselines']
silver_rows.append(('Separate C0=100 Rmax (%)', 92.40738361099197, sep_ext[100.0]['Rmax']))
silver_rows.append(('Separate C0=100 k (L/g)', 0.2695738814757319, sep_ext[100.0]['k']))
silver_rows.append(('Separate C0=300 Rmax (%)', 91.1116377759868, sep_ext[300.0]['Rmax']))
silver_rows.append(('Separate C0=300 k (L/g)', 0.256156321287103, sep_ext[300.0]['k']))
silver_rows.append(('Separate C0=500 Rmax (%)', 89.61780447334795, sep_ext[500.0]['Rmax']))
silver_rows.append(('Separate C0=500 k (L/g)', 0.24354516361815152, sep_ext[500.0]['k']))

# Cross-Validation
cv_ext = refit_silver['CV']
silver_rows.append(('CV R_squared', 0.9839512694328122, cv_ext['R_squared']))
silver_rows.append(('CV RMSE (%)', 1.6153854321666314, cv_ext['RMSE']))
silver_rows.append(('CV MAE (%)', 1.3199411269425891, cv_ext['MAE']))
silver_rows.append(('CV MAPE (%)', 1.6838517051676560, cv_ext['MAPE (%)']))

print("\n--- SILVERSOL FITTING & METRICS PARITY ---")
for param, orig, ext in silver_rows:
    diff = abs(orig - ext)
    rel_diff = (diff / abs(orig) * 100.0) if orig != 0 else 0.0
    status = "VERIFIED MATCH" if diff < 1e-5 else "DISCREPANCY"
    print(f"{param:<26} | Orig: {orig:18.8f} | Ext: {ext:18.8f} | AbsDiff: {diff:10.2e} | RelDiff: {rel_diff:9.2e}% | {status}")
