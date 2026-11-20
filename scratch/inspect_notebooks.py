"""
Inspect Silversol notebook Cell 18 and C28 notebook Cell 15
to verify reference values used in parity tests come from actual notebook outputs.
"""
import json
import sys

# ---- SILVERSOL NOTEBOOK: Find CV/metrics cells ----
with open('Silversol_Pb_workflow.ipynb', 'r', encoding='utf-8') as f:
    nb_s = json.load(f)

print(f"=== SILVERSOL NOTEBOOK: {len(nb_s['cells'])} cells ===\n")
for i, c in enumerate(nb_s['cells']):
    src = ''.join(c.get('source', []))
    outs = c.get('outputs', [])
    out_texts = []
    for o in outs:
        if 'text' in o:
            out_texts.append(''.join(o['text']))
        elif 'data' in o and 'text/plain' in o['data']:
            out_texts.append(''.join(o['data']['text/plain']))
    all_out = '\n'.join(out_texts)
    if any(kw in src.lower() for kw in ['r2', 'r_squared', 'rmse', 'mae', 'mape', 'cross', 'leave', 'cv', 'metric']):
        print(f"--- Cell {i} [SOURCE EXCERPT] ---")
        print(src[:600])
        if all_out:
            print(f"--- Cell {i} [OUTPUT] ---")
            print(all_out[:800])
        print()

# ---- C28 NOTEBOOK: Cell 15 full output ----
with open('c28_complete_verified_workflow_six_point.ipynb', 'r', encoding='utf-8') as f:
    nb_c = json.load(f)

print(f"\n=== C28 NOTEBOOK: {len(nb_c['cells'])} cells ===\n")
c15 = nb_c['cells'][15]
src15 = ''.join(c15.get('source', []))
print("--- Cell 15 [SOURCE] ---")
print(src15[:800])
outs15 = c15.get('outputs', [])
for o in outs15:
    if 'text' in o:
        full_out = ''.join(o['text'])
        print(f"--- Cell 15 [OUTPUT] (len={len(full_out)}) ---")
        print(full_out[:1000])  # first 1000 chars

# Check if c28_mass_balance_predictions.csv exists
import os
csv_path = 'c28_mass_balance_predictions.csv'
print(f"\nc28_mass_balance_predictions.csv exists: {os.path.exists(csv_path)}")
if os.path.exists(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path)
    print(f"CSV shape: {df.shape}")
    print(df.head(9).to_string())
