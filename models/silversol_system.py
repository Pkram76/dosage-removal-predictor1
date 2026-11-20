"""
Silversol – Pb(II) Adsorption System.

Implements BaseAdsorptionSystem for Lead (Pb(II)) removal by nano-silversol-coated
activated carbon (NSSCAC) at 298 K and natural pH 5.5. Preserves the 2D shared saturation
formulation, parameter bounds, algebraic mass-balance derivations, and extrapolation warnings
from Silversol_Pb_workflow.ipynb.
"""

from typing import Dict, Any, Tuple, List, Sequence, Optional
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from models.base import BaseAdsorptionSystem
from models.isotherms import saturation, shared_saturation
from models.solvers import solve_dose_response_mass_balance
from models.metrics import calculate_regression_metrics
from data.silversol_data import SILVERSOL_PB_DATA, get_silversol_experimental_dataframe


class SilversolPbSystem(BaseAdsorptionSystem):
    """Encapsulates the Silversol – Pb(II) dose-response saturation modeling workflow."""

    # Immutable benchmark parameters matching verified curve_fit outputs in Cell 12 and Cell 18
    _BENCHMARK_PARAMETERS = {
        'Shared Concentration-Aware': {
            'names': ('a', 'b', 'k'),
            'parameters': (93.21042139380761, 4.355997407009881, 0.2564890685285085),
            'param_dict': {
                'a': 93.21042139380761,
                'b': 4.355997407009881,
                'k': 0.2564890685285085,
            },
            'R_squared': 0.9963760432314541,
            'RMSE': 0.7676060136262453,
            'MAE': 0.6338104523097126,
            'MAPE (%)': 0.8505164741355095,
        },
        'Separate Baselines': {
            100.0: {'Rmax': 92.40738, 'k': 0.26957},
            300.0: {'Rmax': 91.11164, 'k': 0.25616},
            500.0: {'Rmax': 89.61780, 'k': 0.24355},
            'R_squared': 1.0000,
            'RMSE': 0.0000,
            'MAE': 0.0000,
            'MAPE (%)': 0.0000,
        },
        'CV (Leave-one-dose-out)': {
            'R_squared': 0.9839512694328122,
            'RMSE': 1.6153854321666314,
            'MAE': 1.3199411269425891,
            'MAPE (%)': 1.6838517051676560,
        }
    }

    @property
    def system_id(self) -> str:
        return "silversol_pb"

    @property
    def display_name(self) -> str:
        return "Pb(II) on Nano-Silversol-Coated Activated Carbon"

    @property
    def modeling_paradigm(self) -> str:
        return "dose_response"

    @property
    def supported_models(self) -> List[str]:
        return ["Shared Concentration-Aware", "Separate Baselines"]

    def get_metadata(self) -> Dict[str, Any]:
        return dict(SILVERSOL_PB_DATA)

    def get_benchmark_parameters(self) -> Dict[str, Any]:
        """Return the authoritative pre-computed benchmark parameters from the notebook."""
        return {
            'Shared Concentration-Aware': {
                'names': list(self._BENCHMARK_PARAMETERS['Shared Concentration-Aware']['names']),
                'parameters': list(self._BENCHMARK_PARAMETERS['Shared Concentration-Aware']['parameters']),
                'param_dict': dict(self._BENCHMARK_PARAMETERS['Shared Concentration-Aware']['param_dict']),
                'R_squared': self._BENCHMARK_PARAMETERS['Shared Concentration-Aware']['R_squared'],
                'RMSE': self._BENCHMARK_PARAMETERS['Shared Concentration-Aware']['RMSE'],
                'MAE': self._BENCHMARK_PARAMETERS['Shared Concentration-Aware']['MAE'],
                'MAPE (%)': self._BENCHMARK_PARAMETERS['Shared Concentration-Aware']['MAPE (%)'],
            },
            'Separate Baselines': self._BENCHMARK_PARAMETERS['Separate Baselines'],
            'CV': self._BENCHMARK_PARAMETERS['CV (Leave-one-dose-out)'],
        }

    def refit_models(self) -> Dict[str, Any]:
        """
        Execute non-linear regression on the 6 experimental observations.

        Reproduces notebook Cell 12 and Cell 18:
          1. Separate saturation per C0 level.
          2. Shared concentration-aware model: curve_fit(shared_saturation, x_all, y_all, ...)
          3. Leave-one-dose-level-out cross-validation with fixed k.
        """
        df = self.get_experimental_data()
        dosages = df['Dosage (g/L)'].to_numpy(float)
        c0s = df['C0 (mg/L)'].to_numpy(float)
        y_all = df['Removal experimental (%)'].to_numpy(float)

        # 1. Separate fits per C0
        separate_fits = {}
        for c0, group in df.groupby('C0 (mg/L)'):
            params, _ = curve_fit(
                saturation,
                group['Dosage (g/L)'],
                group['Removal experimental (%)'],
                p0=[95.0, 0.25],
                bounds=([0.0, 1e-8], [100.0, 10.0]),
                maxfev=100_000
            )
            separate_fits[float(c0)] = {'Rmax': float(params[0]), 'k': float(params[1])}

        # 2. Shared concentration-aware model
        x_all = np.vstack([dosages, c0s])
        shared_params, shared_cov = curve_fit(
            shared_saturation,
            x_all,
            y_all,
            p0=[95.0, 4.0, 0.25],
            bounds=([0.0, -50.0, 1e-8], [100.0, 100.0, 10.0]),
            maxfev=100_000
        )
        y_pred = shared_saturation(x_all, *shared_params)
        metrics = calculate_regression_metrics(y_all, y_pred)

        # 3. Leave-one-dose-level-out Cross-Validation (Cell 18)
        fixed_k = shared_params[2]

        def fixed_k_model(x, a, b):
            return shared_saturation(x, a, b, fixed_k)

        cv_predictions = np.full(len(df), np.nan)
        for held_dose in sorted(df['Dosage (g/L)'].unique()):
            train = df['Dosage (g/L)'] != held_dose
            test = ~train
            train_x = np.vstack([df.loc[train, 'Dosage (g/L)'], df.loc[train, 'C0 (mg/L)']])
            fold_params, _ = curve_fit(
                fixed_k_model,
                train_x,
                y_all[train],
                p0=shared_params[:2],
                bounds=([0.0, -50.0], [100.0, 100.0]),
                maxfev=100_000
            )
            test_x = np.vstack([df.loc[test, 'Dosage (g/L)'], df.loc[test, 'C0 (mg/L)']])
            cv_predictions[test] = fixed_k_model(test_x, *fold_params)

        cv_metrics = calculate_regression_metrics(y_all, cv_predictions)

        return {
            'Shared Concentration-Aware': {
                'names': ['a', 'b', 'k'],
                'parameters': [float(p) for p in shared_params],
                'param_dict': {
                    'a': float(shared_params[0]),
                    'b': float(shared_params[1]),
                    'k': float(shared_params[2]),
                },
                'covariance': shared_cov,
                'predicted': y_pred,
                'residuals': metrics['residuals'],
                'R_squared': metrics['R_squared'],
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'MAPE (%)': metrics['MAPE (%)'],
            },
            'Separate Baselines': separate_fits,
            'CV': {
                'R_squared': cv_metrics['R_squared'],
                'RMSE': cv_metrics['RMSE'],
                'MAE': cv_metrics['MAE'],
                'MAPE (%)': cv_metrics['MAPE (%)'],
                'predictions': cv_predictions,
            }
        }

    def compare_parameters(
        self,
        benchmark_params: Dict[str, Any],
        refitted_params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Construct a comparison table for the shared saturation model."""
        bench_shared = benchmark_params['Shared Concentration-Aware']
        refit_shared = refitted_params['Shared Concentration-Aware']

        rows = []
        for name in ['a', 'b', 'k']:
            b_val = bench_shared['param_dict'][name]
            r_val = refit_shared['param_dict'][name]
            diff = r_val - b_val
            pct = (diff / b_val * 100.0) if b_val != 0 else 0.0
            rows.append({
                'Model': 'Shared Model',
                'Parameter': name,
                'Benchmark Value': b_val,
                'Refitted Value': r_val,
                'Delta': diff,
                'Rel Diff (%)': pct,
            })

        for metric in ['R_squared', 'RMSE', 'MAE', 'MAPE (%)']:
            b_val = bench_shared[metric]
            r_val = refit_shared[metric]
            diff = r_val - b_val
            pct = (diff / b_val * 100.0) if b_val != 0 else 0.0
            rows.append({
                'Model': 'Shared Model',
                'Parameter': metric,
                'Benchmark Value': b_val,
                'Refitted Value': r_val,
                'Delta': diff,
                'Rel Diff (%)': pct,
            })

        return pd.DataFrame(rows)

    def predict_point(
        self,
        c0: float,
        dosage: float,
        model_name: Optional[str] = "Shared Concentration-Aware",
        params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Compute predicted removal, Ce, and qe for one (C0, dosage) condition."""
        is_valid, warnings = self.validate_inputs(c0, dosage)
        if not is_valid:
            raise ValueError(f"Invalid inputs: {warnings}")

        if params is not None and 'Shared Concentration-Aware' in params:
            a, b, k = params['Shared Concentration-Aware']['parameters']
        else:
            a, b, k = self._BENCHMARK_PARAMETERS['Shared Concentration-Aware']['parameters']

        removal = float(shared_saturation((dosage, c0), a, b, k))
        ce, qe, _ = solve_dose_response_mass_balance(c0, dosage, removal)

        return {
            'Model': 'Shared Concentration-Aware',
            'C0 (mg/L)': float(c0),
            'Dosage (g/L)': float(dosage),
            'Removal (%)': removal,
            'Ce (mg/L)': ce,
            'qe (mg/g)': qe,
            'warnings': warnings,
        }

    def predict_batch(
        self,
        c0_values: Sequence[float],
        dosages: Sequence[float],
        model_name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """Generate a batch prediction grid across multiple C0 and dosage values."""
        if params is not None and 'Shared Concentration-Aware' in params:
            a, b, k = params['Shared Concentration-Aware']['parameters']
        else:
            a, b, k = self._BENCHMARK_PARAMETERS['Shared Concentration-Aware']['parameters']

        domain = SILVERSOL_PB_DATA['experimental_domain']
        rows = []
        for dosage in dosages:
            for c0 in c0_values:
                removal = float(shared_saturation((dosage, c0), a, b, k))
                ce, qe, _ = solve_dose_response_mass_balance(c0, dosage, removal)
                is_extrapolated = (
                    dosage < domain['dosage_min'] or dosage > domain['dosage_max'] or
                    c0 < domain['c0_min'] or c0 > domain['c0_max']
                )
                rows.append({
                    'Model': 'Shared Concentration-Aware',
                    'Dosage (g/L)': float(dosage),
                    'C0 (mg/L)': float(c0),
                    'Removal (%)': removal,
                    'Ce (mg/L)': ce,
                    'qe (mg/g)': qe,
                    'Extrapolated': is_extrapolated,
                })
        return pd.DataFrame(rows)

    def get_experimental_data(self) -> pd.DataFrame:
        return get_silversol_experimental_dataframe()

    def validate_inputs(self, c0: float, dosage: float) -> Tuple[bool, List[str]]:
        warnings: List[str] = []
        if not np.isfinite(c0) or c0 <= 0:
            return False, ["Initial concentration C0 must be a strictly positive finite number."]
        if not np.isfinite(dosage) or dosage <= 0:
            return False, ["Adsorbent dosage must be a strictly positive finite number."]

        domain = SILVERSOL_PB_DATA['experimental_domain']
        if (dosage < domain['dosage_min'] or dosage > domain['dosage_max'] or
                c0 < domain['c0_min'] or c0 > domain['c0_max']):
            warnings.append(
                f"Caution: Operating conditions (D={dosage:g} g/L, C0={c0:g} mg/L) are outside "
                f"the experimentally verified domain ({domain['dosage_min']}–{domain['dosage_max']} g/L, "
                f"{domain['c0_min']}–{domain['c0_max']} mg/L). Predictions represent unvalidated empirical extrapolation."
            )

        return True, warnings
