"""
C28 – Methylene Blue Adsorption System.

Implements BaseAdsorptionSystem for Methylene Blue dye on C28 activated carbon
at 298 K and pH 6.2. Preserves exact mathematical formulations, numerical root-finding,
bounds, and pre-computed benchmark parameters from c28_complete_verified_workflow_six_point.ipynb.
"""

from typing import Dict, Any, Tuple, List, Sequence, Optional
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from models.base import BaseAdsorptionSystem
from models.isotherms import langmuir, freundlich, sips, temkin, redlich_peterson
from models.solvers import solve_batch_mass_balance_brent
from models.metrics import calculate_regression_metrics
from data.c28_data import C28_MB_DATA, get_c28_experimental_dataframe


class C28MethyleneBlueSystem(BaseAdsorptionSystem):
    """Encapsulates the C28 – Methylene Blue isotherm modeling workflow."""

    # Model configuration dictionaries matching notebook Cell 5
    _MODEL_SPECS = {
        'Langmuir': {
            'function': langmuir,
            'names': ('Qmax', 'KL'),
            'guess': [150.0, 0.1],
            'bounds': ([1e-12, 1e-12], [np.inf, np.inf]),
        },
        'Freundlich': {
            'function': freundlich,
            'names': ('KF', 'nF'),
            'guess': [45.0, 4.0],
            'bounds': ([1e-12, 1e-12], [np.inf, np.inf]),
        },
        'Sips': {
            'function': sips,
            'names': ('Qs', 'Ks', 'ns'),
            'guess': [150.0, 0.1, 0.5],
            'bounds': ([1e-12, 1e-12, 1e-12], [np.inf, np.inf, np.inf]),
        },
    }

    # Immutable benchmark parameters matching verified curve_fit outputs in Cell 7
    _BENCHMARK_PARAMETERS = {
        'Langmuir': {
            'names': ('Qmax', 'KL'),
            'parameters': (134.824410473177, 0.18083104411772052),
            'R_squared': 0.897076,
            'RMSE': 14.504950,
            'SSE': 1262.361390,
        },
        'Freundlich': {
            'names': ('KF', 'nF'),
            'parameters': (38.63691775884664, 4.1640489839544035),
            'R_squared': 0.950765,
            'RMSE': 10.032160,
            'SSE': 603.865462,
        },
        'Sips': {
            'names': ('Qs', 'Ks', 'ns'),
            'parameters': (216.10042858034825, 0.01861015276189635, 0.42899512046258587),
            'R_squared': 0.962978,
            'RMSE': 8.699316,
            'SSE': 454.068614,
        },
    }

    # Additional candidate isotherms (Dec 2026 "more isotherms" feature). These are fit
    # live to the same 6 (Ce, qe) points as Langmuir/Freundlich/Sips, for scientific
    # comparison only. They are deliberately kept OUT of `_MODEL_SPECS` /
    # `supported_models`: they have no notebook-verified benchmark (Cell 7 never fit
    # them), they are not offered in the "Select Equilibrium Model" prediction dropdown,
    # and Sips remains the active model used for every prediction. Adding them changes
    # no existing benchmark number -- it only adds two new comparison rows.
    _EXTRA_CANDIDATE_SPECS = {
        'Temkin': {
            'function': temkin,
            'names': ('A', 'B'),
            'guess': [0.5, 25.0],
            'bounds': ([1e-12, 1e-12], [np.inf, np.inf]),
        },
        'Redlich-Peterson': {
            'function': redlich_peterson,
            'names': ('A', 'B', 'beta'),
            'guess': [20.0, 0.1, 0.5],
            'bounds': ([1e-12, 1e-12, 1e-6], [np.inf, np.inf, 2.0]),
        },
    }

    @property
    def system_id(self) -> str:
        return "c28_mb"

    @property
    def display_name(self) -> str:
        return "Methylene Blue on C28 Activated Carbon"

    @property
    def modeling_paradigm(self) -> str:
        return "isotherm"

    @property
    def supported_models(self) -> List[str]:
        return list(self._MODEL_SPECS.keys())

    def get_metadata(self) -> Dict[str, Any]:
        return dict(C28_MB_DATA)

    def get_benchmark_parameters(self) -> Dict[str, Any]:
        """Return the authoritative pre-computed benchmark parameters from the notebook."""
        return {
            m: {
                'names': list(self._BENCHMARK_PARAMETERS[m]['names']),
                'parameters': list(self._BENCHMARK_PARAMETERS[m]['parameters']),
                'R_squared': self._BENCHMARK_PARAMETERS[m]['R_squared'],
                'RMSE': self._BENCHMARK_PARAMETERS[m]['RMSE'],
                'SSE': self._BENCHMARK_PARAMETERS[m]['SSE'],
                'param_dict': dict(zip(
                    self._BENCHMARK_PARAMETERS[m]['names'],
                    self._BENCHMARK_PARAMETERS[m]['parameters']
                ))
            }
            for m in self.supported_models
        }

    def refit_models(self) -> Dict[str, Any]:
        """
        Execute non-linear regression on the 6 verified paired observations.

        Reproduces notebook Cell 5 with zero drift:
            curve_fit(..., maxfev=100000, bounds=..., p0=...)
        """
        ce = np.array(C28_MB_DATA['Ce'], dtype=float)
        qe = np.array(C28_MB_DATA['qe'], dtype=float)

        fit_results = {}
        for model_name, specs in self._MODEL_SPECS.items():
            parameters, covariance = curve_fit(
                specs['function'], ce, qe,
                p0=specs['guess'],
                bounds=specs['bounds'],
                maxfev=100_000
            )
            predicted = specs['function'](ce, *parameters)
            metrics = calculate_regression_metrics(qe, predicted)

            fit_results[model_name] = {
                'names': list(specs['names']),
                'parameters': [float(p) for p in parameters],
                'param_dict': dict(zip(specs['names'], [float(p) for p in parameters])),
                'covariance': covariance,
                'predicted': predicted,
                'residuals': metrics['residuals'],
                'R_squared': metrics['R_squared'],
                'RMSE': metrics['RMSE'],
                'SSE': metrics['SSE'],
            }
        return fit_results

    def fit_extra_candidates(self) -> Dict[str, Any]:
        """
        Fit the additional candidate isotherms (Temkin, Redlich-Peterson) to the same
        6 verified (Ce, qe) points, for comparison alongside Langmuir/Freundlich/Sips.

        Unlike `refit_models()`, there is no notebook-verified benchmark to compare
        against for these -- they are new to the app, not part of Cell 7. Always
        computed live (6 points, negligible cost); not cached as "the" model for any
        pair, not offered as a prediction option.
        """
        ce = np.array(C28_MB_DATA['Ce'], dtype=float)
        qe = np.array(C28_MB_DATA['qe'], dtype=float)

        results = {}
        for model_name, specs in self._EXTRA_CANDIDATE_SPECS.items():
            parameters, covariance = curve_fit(
                specs['function'], ce, qe,
                p0=specs['guess'],
                bounds=specs['bounds'],
                maxfev=100_000
            )
            predicted = specs['function'](ce, *parameters)
            metrics = calculate_regression_metrics(qe, predicted)
            results[model_name] = {
                'names': list(specs['names']),
                'parameters': [float(p) for p in parameters],
                'param_dict': dict(zip(specs['names'], [float(p) for p in parameters])),
                'covariance': covariance,
                'predicted': predicted,
                'residuals': metrics['residuals'],
                'R_squared': metrics['R_squared'],
                'RMSE': metrics['RMSE'],
                'SSE': metrics['SSE'],
            }
        return results

    def compare_parameters(
        self,
        benchmark_params: Dict[str, Any],
        refitted_params: Dict[str, Any]
    ) -> pd.DataFrame:
        """Construct a side-by-side comparison table between benchmark and refitted parameters."""
        rows = []
        for model_name in self.supported_models:
            bench_m = benchmark_params[model_name]
            refit_m = refitted_params[model_name]

            names = bench_m['names']
            for name in names:
                b_val = bench_m['param_dict'][name]
                r_val = refit_m['param_dict'][name]
                diff = r_val - b_val
                pct_diff = (diff / b_val * 100.0) if b_val != 0 else 0.0

                rows.append({
                    'Model': model_name,
                    'Parameter': name,
                    'Benchmark Value': b_val,
                    'Refitted Value': r_val,
                    'Delta': diff,
                    'Rel Diff (%)': pct_diff,
                })

            # Add R² comparison
            rows.append({
                'Model': model_name,
                'Parameter': 'R²',
                'Benchmark Value': bench_m['R_squared'],
                'Refitted Value': refit_m['R_squared'],
                'Delta': refit_m['R_squared'] - bench_m['R_squared'],
                'Rel Diff (%)': ((refit_m['R_squared'] - bench_m['R_squared']) / bench_m['R_squared'] * 100.0)
            })

            # Add RMSE comparison
            rows.append({
                'Model': model_name,
                'Parameter': 'RMSE',
                'Benchmark Value': bench_m['RMSE'],
                'Refitted Value': refit_m['RMSE'],
                'Delta': refit_m['RMSE'] - bench_m['RMSE'],
                'Rel Diff (%)': ((refit_m['RMSE'] - bench_m['RMSE']) / bench_m['RMSE'] * 100.0)
            })

        return pd.DataFrame(rows)

    def predict_point(
        self,
        c0: float,
        dosage: float,
        model_name: Optional[str] = "Sips",
        params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Solve batch mass balance for one C0, dosage, and isotherm model."""
        if model_name is None:
            model_name = "Sips"
        if model_name not in self._MODEL_SPECS:
            raise ValueError(f"Unknown model '{model_name}'. Supported: {self.supported_models}")

        is_valid, warnings = self.validate_inputs(c0, dosage)
        if not is_valid:
            raise ValueError(f"Invalid inputs: {warnings}")

        # Use passed parameters if provided, else fall back to benchmark
        if params is not None and model_name in params:
            model_parameters = params[model_name]['parameters']
        else:
            model_parameters = self._BENCHMARK_PARAMETERS[model_name]['parameters']

        fn = self._MODEL_SPECS[model_name]['function']
        ce, qe, removal = solve_batch_mass_balance_brent(
            c0=float(c0),
            dosage=float(dosage),
            isotherm=fn,
            parameters=model_parameters
        )

        return {
            'Model': model_name,
            'C0 (mg/L)': float(c0),
            'Dosage (g/L)': float(dosage),
            'Ce (mg/L)': ce,
            'qe (mg/g)': qe,
            'Removal (%)': removal,
            'warnings': warnings,
        }

    def predict_batch(
        self,
        c0_values: Sequence[float],
        dosages: Sequence[float],
        model_name: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None
    ) -> pd.DataFrame:
        """
        Generate a batch mass-balance prediction table matching Cell 15.

        If model_name is None or 'All', evaluates all three isotherm models.
        """
        models_to_run = self.supported_models if (model_name is None or model_name == "All") else [model_name]

        rows = []
        for dosage in dosages:
            for c0 in c0_values:
                for m_name in models_to_run:
                    fn = self._MODEL_SPECS[m_name]['function']
                    if params is not None and m_name in params:
                        m_params = params[m_name]['parameters']
                    else:
                        m_params = self._BENCHMARK_PARAMETERS[m_name]['parameters']

                    ce, qe, removal = solve_batch_mass_balance_brent(
                        c0=float(c0),
                        dosage=float(dosage),
                        isotherm=fn,
                        parameters=m_params
                    )
                    rows.append({
                        'Model': m_name,
                        'Dosage (g/L)': float(dosage),
                        'C0 (mg/L)': float(c0),
                        'Ce (mg/L)': float(ce),
                        'qe (mg/g)': float(qe),
                        'Removal (%)': float(removal),
                    })
        return pd.DataFrame(rows)

    def get_experimental_data(self) -> pd.DataFrame:
        return get_c28_experimental_dataframe()

    def validate_inputs(self, c0: float, dosage: float) -> Tuple[bool, List[str]]:
        warnings: List[str] = []
        if not np.isfinite(c0) or c0 <= 0:
            return False, ["Initial concentration C0 must be a strictly positive finite number."]
        if not np.isfinite(dosage) or dosage < 0:
            return False, ["Adsorbent dosage must be a non-negative finite number."]

        domain = C28_MB_DATA['recommended_domain']
        if c0 < domain['c0_min'] or c0 > domain['c0_max']:
            warnings.append(
                f"C0 ({c0} mg/L) is outside the notebook's evaluated range "
                f"({domain['c0_min']}–{domain['c0_max']} mg/L)."
            )
        if dosage < domain['dosage_min'] or dosage > domain['dosage_max']:
            warnings.append(
                f"Dosage ({dosage} g/L) is outside the typical evaluated range "
                f"({domain['dosage_min']}–{domain['dosage_max']} g/L)."
            )

        return True, warnings
