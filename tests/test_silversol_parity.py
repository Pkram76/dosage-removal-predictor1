"""
Stage 4 Parity Verification for Silversol – Pb(II) Workflow.

Directly compares the extracted models against the calculations and verified outputs
in Silversol_Pb_workflow.ipynb:
  - Experimental data ingestion & range parsing (Cells 4 & 5)
  - Data validation & mass-balance discrepancy checks (Cell 7)
  - Model development: Separate fits & Shared concentration-aware model (Cell 12)
  - Model predictions: Predicted removal, Ce, qe, and residuals across all 6 points (Cell 14)
  - Evaluation metrics & Leave-one-dose-level-out cross validation (Cell 18)
"""

import unittest
import numpy as np
import pandas as pd

from models.silversol_system import SilversolPbSystem
from models.isotherms import saturation, shared_saturation
from models.solvers import solve_dose_response_mass_balance
from data.silversol_data import SILVERSOL_PB_DATA, get_silversol_experimental_dataframe


class TestSilversolNotebookParity(unittest.TestCase):
    """Systematic comparison against Silversol_Pb_workflow.ipynb."""

    def setUp(self):
        self.system = SilversolPbSystem()
        self.df = self.system.get_experimental_data()

    def test_cells4_and_5_data_ingestion_and_midpoints_parity(self):
        """Cells 4 & 5: Compare 6 observations, range parsing, and column mappings."""
        self.assertEqual(len(self.df), 6)

        # C0 and Dosage
        expected_c0 = [100.0, 100.0, 300.0, 300.0, 500.0, 500.0]
        expected_d = [5.0, 35.0, 5.0, 35.0, 5.0, 35.0]
        expected_rem = [68.4, 92.4, 65.8, 91.1, 63.1, 89.6]
        expected_ce_parsed = [10.20, 25.30, 40.65, 67.10, 108.50, np.nan]
        expected_qe_parsed = [2.75, 6.35, 10.70, 11.20, 12.90, np.nan]

        np.testing.assert_array_equal(self.df['C0 (mg/L)'].values, expected_c0)
        np.testing.assert_array_equal(self.df['Dosage (g/L)'].values, expected_d)
        np.testing.assert_array_equal(self.df['Removal experimental (%)'].values, expected_rem)
        np.testing.assert_allclose(self.df['Ce parsed (mg/L)'].values[:5], expected_ce_parsed[:5], atol=1e-5)
        self.assertTrue(np.isnan(self.df['Ce parsed (mg/L)'].values[5]))
        np.testing.assert_allclose(self.df['qe parsed (mg/g)'].values[:5], expected_qe_parsed[:5], atol=1e-5)
        self.assertTrue(np.isnan(self.df['qe parsed (mg/g)'].values[5]))

    def test_cell7_mass_balance_validation_parity(self):
        """
        Cell 7: Compare mass-balance validation checks showing discrepancy in paper's digitized Ce/qe.
        Reference values from notebook Cell 7:
          Ce from removal (mg/L): [31.6, 7.6, 102.6, 26.7, 184.5, 52.0]
          qe from removal (mg/g): [13.680, 2.640, 39.480, 7.809, 63.100, 12.800]
          Removal discrepancy (pp): [21.400, -17.700, 20.650, -13.467, 15.200, NaN]
          qe discrepancy (mg/g): [-15.210, 4.216, -41.170, 4.546, -65.400, NaN]
        """
        c0 = self.df['C0 (mg/L)'].values
        d = self.df['Dosage (g/L)'].values
        r_exp = self.df['Removal experimental (%)'].values
        ce_parsed = self.df['Ce parsed (mg/L)'].values
        qe_parsed = self.df['qe parsed (mg/g)'].values

        # Derivations from removal
        ce_from_rem = c0 * (1.0 - r_exp / 100.0)
        qe_from_rem = c0 * r_exp / (100.0 * d)

        # In notebook Cell 7: display(validation.round(3))
        # Exact calculation: index 3 is 300 * 91.1 / (100 * 35) = 7.808571428571429, which rounds to 7.809
        expected_ce_from_rem_round = np.array([31.6, 7.6, 102.6, 26.7, 184.5, 52.0])
        expected_qe_from_rem_round = np.array([13.680, 2.640, 39.480, 7.809, 63.100, 12.800])
        np.testing.assert_allclose(np.round(ce_from_rem, 3), expected_ce_from_rem_round, atol=1e-5)
        np.testing.assert_allclose(np.round(qe_from_rem, 3), expected_qe_from_rem_round, atol=1e-5)

        # Also verify exact unrounded floating-point value at index 3
        self.assertAlmostEqual(qe_from_rem[3], 273.3 / 35.0, places=9)

        # Derivations from Ce
        rem_from_ce = 100.0 * (c0 - ce_parsed) / c0
        qe_from_ce = (c0 - ce_parsed) / d
        rem_disc = rem_from_ce - r_exp
        qe_disc = qe_parsed - qe_from_ce

        expected_rem_disc = np.array([21.400, -17.700, 20.650, -13.467, 15.200])
        expected_qe_disc = np.array([-15.210, 4.216, -41.170, 4.546, -65.400])
        np.testing.assert_allclose(rem_disc[:5], expected_rem_disc, atol=1e-3)
        np.testing.assert_allclose(qe_disc[:5], expected_qe_disc, atol=1e-3)

    def test_cell12_model_fitting_parity(self):
        """
        Cell 12: Compare fitted parameters for separate baseline fits and shared model.
        Reference values from notebook Cell 12:
          Separate C0=100: Rmax = 92.40738, k = 0.26957
          Separate C0=300: Rmax = 91.11164, k = 0.25616
          Separate C0=500: Rmax = 89.61780, k = 0.24355
          Shared model:    a = 93.21042, b = 4.35600, k = 0.25649
        """
        refit = self.system.refit_models()

        # Separate baseline fits
        sep = refit['Separate Baselines']
        self.assertAlmostEqual(sep[100.0]['Rmax'], 92.40738, places=4)
        self.assertAlmostEqual(sep[100.0]['k'], 0.26957, places=4)
        self.assertAlmostEqual(sep[300.0]['Rmax'], 91.11164, places=4)
        self.assertAlmostEqual(sep[300.0]['k'], 0.25616, places=4)
        self.assertAlmostEqual(sep[500.0]['Rmax'], 89.61780, places=4)
        self.assertAlmostEqual(sep[500.0]['k'], 0.24355, places=4)

        # Shared concentration-aware fit
        shared_p = refit['Shared Concentration-Aware']['param_dict']
        self.assertAlmostEqual(shared_p['a'], 93.21042, places=4)
        self.assertAlmostEqual(shared_p['b'], 4.35600, places=4)
        self.assertAlmostEqual(shared_p['k'], 0.25649, places=4)

    def test_cell14_all_6_predictions_parity(self):
        """
        Cell 14: Compare predicted removal, derived Ce, derived qe, and residuals for all 6 points.
        Values from notebook Cell 14:
          Row 0: C0=100, D=5  -> Pred R=67.358, Ce=32.642, qe=13.472, Resid=+1.042
          Row 1: C0=100, D=35 -> Pred R=93.199, Ce=6.801,  qe=2.663,  Resid=-0.799
          Row 2: C0=300, D=5  -> Pred R=65.784, Ce=102.649, qe=39.470, Resid=+0.016
          Row 3: C0=300, D=35 -> Pred R=91.021, Ce=26.937, qe=7.802,  Resid=+0.079
          Row 4: C0=500, D=5  -> Pred R=64.210, Ce=178.950, qe=64.210, Resid=-1.110
          Row 5: C0=500, D=35 -> Pred R=88.843, Ce=55.784, qe=12.692, Resid=+0.757
        """
        expected_table = [
            (100.0, 5.0,  67.358, 32.642, 13.472,  1.042),
            (100.0, 35.0, 93.199,  6.801,  2.663, -0.799),
            (300.0, 5.0,  65.784, 102.649, 39.470,  0.016),
            (300.0, 35.0, 91.021, 26.937,  7.802,  0.079),
            (500.0, 5.0,  64.210, 178.950, 64.210, -1.110),
            (500.0, 35.0, 88.843, 55.784, 12.692,  0.757),
        ]

        bench_params = self.system.get_benchmark_parameters()
        a, b, k = bench_params['Shared Concentration-Aware']['parameters']

        for c0, d, exp_r, exp_ce, exp_qe, exp_resid in expected_table:
            pt = self.system.predict_point(c0, d)
            r_pred = pt['Removal (%)']
            ce_pred = pt['Ce (mg/L)']
            qe_pred = pt['qe (mg/g)']

            # Get experimental removal for residual
            mask = (self.df['C0 (mg/L)'] == c0) & (self.df['Dosage (g/L)'] == d)
            r_exp = float(self.df.loc[mask, 'Removal experimental (%)'].iloc[0])
            resid = r_exp - r_pred

            self.assertAlmostEqual(round(r_pred, 3), exp_r, places=3)
            self.assertAlmostEqual(round(ce_pred, 3), exp_ce, places=3)
            self.assertAlmostEqual(round(qe_pred, 3), exp_qe, places=3)
            self.assertAlmostEqual(round(resid, 3), exp_resid, places=3)

    def test_cell18_metrics_and_cross_validation_parity(self):
        """
        Cell 18: Compare in-sample and cross-validation metrics.
        Reference values from notebook Cell 18:
          Shared model: in-sample:             R²=0.9964, RMSE=0.7676, MAE=0.6338, MAPE=0.8505%
          Separate baselines: in-sample:       R²=1.0000, RMSE=0.0000, MAE=0.0000, MAPE=0.0000%
          Leave-one-dose-level-out (k fixed):  R²=0.9840, RMSE=1.6154, MAE=1.3199, MAPE=1.6839%
          CV removal predictions:              [66.805, 94.664, 65.793, 90.997, 64.781, 87.331]
        """
        refit = self.system.refit_models()
        shared_m = refit['Shared Concentration-Aware']
        cv_m = refit['CV']

        # In-sample metrics
        self.assertAlmostEqual(shared_m['R_squared'], 0.9964, places=3)
        self.assertAlmostEqual(shared_m['RMSE'], 0.7676, places=3)
        self.assertAlmostEqual(shared_m['MAE'], 0.6338, places=3)
        self.assertAlmostEqual(shared_m['MAPE (%)'], 0.8505, places=3)

        # Cross-validation metrics
        self.assertAlmostEqual(cv_m['R_squared'], 0.9840, places=3)
        self.assertAlmostEqual(cv_m['RMSE'], 1.6154, places=3)
        self.assertAlmostEqual(cv_m['MAE'], 1.3199, places=3)
        self.assertAlmostEqual(cv_m['MAPE (%)'], 1.6839, places=3)

        # CV predictions matching Cell 18 table
        expected_cv_preds = np.array([66.805, 94.664, 65.793, 90.997, 64.781, 87.331])
        np.testing.assert_allclose(np.round(cv_m['predictions'], 3), expected_cv_preds, atol=1e-3)


if __name__ == '__main__':
    unittest.main()
