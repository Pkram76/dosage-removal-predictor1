"""
Startup performance timing script.
Measures import times and initialization costs for all app modules.
Run from project root: python scratch/startup_timing.py
"""
import time
import sys

results = []

def measure(label, fn):
    t0 = time.perf_counter()
    ret = fn()
    t1 = time.perf_counter()
    results.append((label, (t1 - t0) * 1000))
    return ret

# --- Heavy third-party imports ---
measure('numpy', lambda: __import__('numpy'))
measure('pandas', lambda: __import__('pandas'))
measure('scipy.optimize (brentq+curve_fit)', lambda: __import__('scipy.optimize', fromlist=['brentq','curve_fit']))
measure('plotly.graph_objects', lambda: __import__('plotly.graph_objects', fromlist=['Figure']))
measure('plotly.express', lambda: __import__('plotly.express'))

# --- Internal modules ---
sys.path.insert(0, '.')
measure('models.isotherms', lambda: __import__('models.isotherms', fromlist=['langmuir']))
measure('models.solvers', lambda: __import__('models.solvers', fromlist=['solve_batch_mass_balance_brent']))
measure('models.metrics', lambda: __import__('models.metrics', fromlist=['calculate_regression_metrics']))
measure('data.c28_data', lambda: __import__('data.c28_data', fromlist=['C28_MB_DATA']))
measure('data.silversol_data', lambda: __import__('data.silversol_data', fromlist=['SILVERSOL_PB_DATA']))
measure('models.base', lambda: __import__('models.base', fromlist=['BaseAdsorptionSystem']))
measure('models.c28_system', lambda: __import__('models.c28_system', fromlist=['C28MethyleneBlueSystem']))
measure('models.silversol_system', lambda: __import__('models.silversol_system', fromlist=['SilversolPbSystem']))
measure('models.registry', lambda: __import__('models.registry', fromlist=['get_system']))
measure('ui.visualizations', lambda: __import__('ui.visualizations', fromlist=['plot_c28_isotherms']))
measure('ui.components', lambda: __import__('ui.components', fromlist=['render_system_header']))

# --- Object instantiation costs ---
from models.c28_system import C28MethyleneBlueSystem
from models.silversol_system import SilversolPbSystem

measure('C28MethyleneBlueSystem() instantiation', lambda: C28MethyleneBlueSystem())
measure('SilversolPbSystem() instantiation', lambda: SilversolPbSystem())

c28 = C28MethyleneBlueSystem()
silversol = SilversolPbSystem()

# --- Benchmark parameter retrieval (called on EVERY rerun) ---
measure('c28.get_benchmark_parameters() x1', lambda: c28.get_benchmark_parameters())
measure('silversol.get_benchmark_parameters() x1', lambda: silversol.get_benchmark_parameters())

# --- get_system_choices() - called on every sidebar render ---
from models.registry import get_system_choices
measure('get_system_choices() (first call, instantiates both)', lambda: get_system_choices())
measure('get_system_choices() (second call, cached instances)', lambda: get_system_choices())

# --- predict_point (single point, called every rerun) ---
measure('c28.predict_point(50, 1.0, Sips)', lambda: c28.predict_point(50.0, 1.0, 'Sips'))
measure('c28.predict_point(50, 1.0, Langmuir)', lambda: c28.predict_point(50.0, 1.0, 'Langmuir'))
measure('c28.predict_point(50, 1.0, Freundlich)', lambda: c28.predict_point(50.0, 1.0, 'Freundlich'))
measure('silversol.predict_point(300, 20)', lambda: silversol.predict_point(300.0, 20.0))

# --- Visualization grid computation costs (tab 2: runs on EVERY rerun) ---
import numpy as np
from models.isotherms import langmuir, freundlich, sips, shared_saturation
from models.solvers import solve_batch_mass_balance_brent

bench_c28 = c28.get_benchmark_parameters()
p_sips = bench_c28['Sips']['parameters']
p_lang = bench_c28['Langmuir']['parameters']
p_freund = bench_c28['Freundlich']['parameters']

ce_grid = np.linspace(0.05, 350.0, 400)

measure('isotherm plot: langmuir(ce_grid 400pts)', lambda: langmuir(ce_grid, *p_lang))
measure('isotherm plot: freundlich(ce_grid 400pts)', lambda: freundlich(ce_grid, *p_freund))
measure('isotherm plot: sips(ce_grid 400pts)', lambda: sips(ce_grid, *p_sips))

dosage_grid_80 = np.linspace(0.0, 5.0, 80)

def compute_removal_curve():
    rem = []
    for d in dosage_grid_80:
        _, _, r = solve_batch_mass_balance_brent(50.0, d, sips, p_sips)
        rem.append(r)
    return rem

measure('removal curve: 80x brentq calls (C28 dosage-removal)', compute_removal_curve)

d_grid_250 = np.linspace(0.1, 45.0, 250)
bench_ss = silversol.get_benchmark_parameters()
a, b, k = bench_ss['Shared Concentration-Aware']['parameters']

measure('silversol removal curves: 3x shared_saturation(250pts)', lambda: [shared_saturation((d_grid_250, c0), a, b, k) for c0 in [100.0, 300.0, 500.0]])
measure('silversol capacity curves: 3x shared_saturation(200pts)', lambda: [shared_saturation((np.linspace(1.0, 45.0, 200), c0), a, b, k) for c0 in [100.0, 300.0, 500.0]])

# --- Batch simulation (Tab 3, default parameters) ---
c0_grid_100 = tuple(np.linspace(30.0, 600.0, 100))
dosages_batch = (0.5, 1.0, 2.0)

def run_c28_batch_all_models():
    return c28.predict_batch(c0_grid_100, dosages_batch, model_name=None)

measure('C28 batch: 100 C0 x 3 dosages x 3 models = 900 brentq', run_c28_batch_all_models)

c0_grid_25 = tuple(np.linspace(100.0, 500.0, 25))
dosages_ss = (5.0, 10.0, 20.0, 30.0, 35.0)
measure('Silversol batch: 25 C0 x 5 dosages = 125 algebraic', lambda: silversol.predict_batch(c0_grid_25, dosages_ss))

# --- refit_models() (optional, only on user request - but verify cost) ---
measure('c28.refit_models() (SciPy curve_fit x3)', lambda: c28.refit_models())
measure('silversol.refit_models() (SciPy curve_fit + CV)', lambda: silversol.refit_models())

# --- Summary ---
print("\n" + "="*65)
print(f"{'OPERATION':<45} {'TIME (ms)':>10}")
print("="*65)
total = 0
for name, ms in results:
    print(f"{name:<45} {ms:>10.2f}")
    total += ms
print("-"*65)
print(f"{'TOTAL':45} {total:>10.2f}")
print("="*65)

# Group summary
import_total = sum(ms for name, ms in results if any(x in name for x in ['numpy','pandas','scipy','plotly','models.','data.','ui.','base']))
init_total   = sum(ms for name, ms in results if 'instantiation' in name or 'get_benchmark' in name or 'get_system' in name)
pred_total   = sum(ms for name, ms in results if 'predict_point' in name)
vis_total    = sum(ms for name, ms in results if any(x in name for x in ['isotherm plot','removal curve','silversol removal','silversol capacity']))
batch_total  = sum(ms for name, ms in results if 'batch' in name and 'refit' not in name)
refit_total  = sum(ms for name, ms in results if 'refit' in name)

print(f"\nGroup Totals:")
print(f"  Imports:            {import_total:8.1f} ms")
print(f"  Init/Params:        {init_total:8.1f} ms")
print(f"  Single predictions: {pred_total:8.1f} ms")
print(f"  Visualization grids:{vis_total:8.1f} ms")
print(f"  Batch simulation:   {batch_total:8.1f} ms")
print(f"  Refit (optional):   {refit_total:8.1f} ms")
