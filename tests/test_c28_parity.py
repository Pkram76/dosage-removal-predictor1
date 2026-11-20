"""
Stage 4 Parity Verification for C28 – Methylene Blue Workflow.

Directly compares the extracted models against the calculations and verified outputs
in c28_complete_verified_workflow_six_point.ipynb:
  - Experimental data ingestion (Cell 1)
  - Isotherm model equations (Cell 3)
  - Nonlinear regression curve fitting (Cell 5)
  - Fitted parameter values & error metrics (Cell 7)
  - Point predictions and residuals for all 6 points (Cell 11)
  - Numerical mass-balance root-finding across the 900-case grid (Cell 15)
"""

import unittest
import numpy as np
import pandas as pd

from models.c28_system import C28MethyleneBlueSystem
from models.isotherms import langmuir, freundlich, sips
from models.solvers import solve_batch_mass_balance_brent
from data.c28_data import C28_MB_DATA, get_c28_experimental_dataframe


class TestC28NotebookParity(unittest.TestCase):
    """Systematic comparison against c28_complete_verified_workflow_six_point.ipynb."""

    def setUp(self):
        self.system = C28MethyleneBlueSystem()
        self.ce_obs = np.array([1.0, 2.0, 16.6, 90.5, 169.9, 308.5])
        self.qe_obs = np.array([19.9, 56.0, 82.0, 112.6, 140.2, 146.1])

    def test_cell1_experimental_data_parity(self):
        """Cell 1: Compare experimental data arrays, lengths, and values."""
        df = self.system.get_experimental_data()
        self.assertEqual(len(df), 6)
        np.testing.assert_array_equal(df['Ce (mg/L)'].values, self.ce_obs)
        np.testing.assert_array_equal(df['qe (mg/g)'].values, self.qe_obs)

    def test_cell7_fitted_parameters_and_metrics_parity(self):
        """
        Cell 7: Compare fitted parameters and goodness-of-fit metrics.
        Reference values from notebook Cell 7:
          Langmuir: Qmax=134.82441, KL=0.180831, R²=0.897076, RMSE=14.504950, SSE=1262.361390
          Freundlich: KF=38.636918, nF=4.164049, R²=0.950765, RMSE=10.032160, SSE=603.865462
          Sips: Qs=216.100429, Ks=0.018610, ns=0.428995, R²=0.962978, RMSE=8.699316, SSE=454.068614
        """
        refit = self.system.refit_models()

        # Langmuir
        p_lang = refit['Langmuir']['param_dict']
        self.assertAlmostEqual(p_lang['Qmax'], 134.824410, places=5)
        self.assertAlmostEqual(p_lang['KL'], 0.180831, places=5)
        self.assertAlmostEqual(refit['Langmuir']['R_squared'], 0.897076, places=5)
        self.assertAlmostEqual(refit['Langmuir']['RMSE'], 14.504950, places=5)
        self.assertAlmostEqual(refit['Langmuir']['SSE'], 1262.361390, delta=0.01)

        # Freundlich
        p_freund = refit['Freundlich']['param_dict']
        self.assertAlmostEqual(p_freund['KF'], 38.636918, places=5)
        self.assertAlmostEqual(p_freund['nF'], 4.164049, places=5)
        self.assertAlmostEqual(refit['Freundlich']['R_squared'], 0.950765, places=5)
        self.assertAlmostEqual(refit['Freundlich']['RMSE'], 10.032160, places=5)
        self.assertAlmostEqual(refit['Freundlich']['SSE'], 603.865462, delta=0.01)

        # Sips
        p_sips = refit['Sips']['param_dict']
        self.assertAlmostEqual(p_sips['Qs'], 216.100429, places=5)
        self.assertAlmostEqual(p_sips['Ks'], 0.018610, places=5)
        self.assertAlmostEqual(p_sips['ns'], 0.428995, places=5)
        self.assertAlmostEqual(refit['Sips']['R_squared'], 0.962978, places=5)
        self.assertAlmostEqual(refit['Sips']['RMSE'], 8.699316, places=5)
        self.assertAlmostEqual(refit['Sips']['SSE'], 454.068614, delta=0.01)

    def test_cell11_point_predictions_and_residuals_parity(self):
        """
        Cell 11: Compare point predictions and residuals for all 6 points across all 3 models.
        Values from notebook Cell 11:
          Langmuir pred: [20.646848, 35.809823, 101.133429, 127.060357, 130.574384, 132.450172]
          Langmuir res:  [-0.746848, 20.190177, -19.133429, -14.460357,   9.625616,  13.649828]
          Freundlich pred: [38.636918, 45.634688, 75.859940, 113.996978, 132.612774, 153.037998]
          Freundlich res:  [-18.736918, 10.365312,  6.140060,  -1.396978,   7.587226,  -6.937998]
          Sips pred: [33.122937, 42.345612, 81.387868, 120.082066, 134.200808, 146.758732]
          Sips res:  [-13.222937, 13.654388,  0.612132,  -7.482066,   5.999192,  -0.658732]
        """
        bench = self.system.get_benchmark_parameters()

        # Langmuir
        p_l = bench['Langmuir']['parameters']
        pred_l = langmuir(self.ce_obs, *p_l)
        res_l = self.qe_obs - pred_l
        expected_pred_l = np.array([20.646848, 35.809823, 101.133429, 127.060357, 130.574384, 132.450172])
        expected_res_l = np.array([-0.746848, 20.190177, -19.133429, -14.460357, 9.625616, 13.649828])
        np.testing.assert_allclose(pred_l, expected_pred_l, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(res_l, expected_res_l, rtol=1e-5, atol=1e-5)

        # Freundlich
        p_f = bench['Freundlich']['parameters']
        pred_f = freundlich(self.ce_obs, *p_f)
        res_f = self.qe_obs - pred_f
        expected_pred_f = np.array([38.636918, 45.634688, 75.859940, 113.996978, 132.612774, 153.037998])
        expected_res_f = np.array([-18.736918, 10.365312, 6.140060, -1.396978, 7.587226, -6.937998])
        np.testing.assert_allclose(pred_f, expected_pred_f, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(res_f, expected_res_f, rtol=1e-5, atol=1e-5)

        # Sips
        p_s = bench['Sips']['parameters']
        pred_s = sips(self.ce_obs, *p_s)
        res_s = self.qe_obs - pred_s
        expected_pred_s = np.array([33.122937, 42.345612, 81.387868, 120.082066, 134.200808, 146.758732])
        expected_res_s = np.array([-13.222937, 13.654388, 0.612132, -7.482066, 5.999192, -0.658732])
        np.testing.assert_allclose(pred_s, expected_pred_s, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(res_s, expected_res_s, rtol=1e-5, atol=1e-5)

    def test_cell15_batch_prediction_first9_rows_parity(self):
        """
        Cell 15: Compare the first 9 cases printed in notebook Cell 15.
        Case 0: Langmuir, D=0.5, C0=30.000000 -> Ce=3.567046, qe=52.865908, Removal=88.109847
        Case 1: Freundlich, D=0.5, C0=30.000000 -> Ce=3.644964, qe=52.710071, Removal=87.850119
        Case 2: Sips, D=0.5, C0=30.000000 -> Ce=3.783467, qe=52.433065, Removal=87.388442
        Case 3: Langmuir, D=0.5, C0=35.757576 -> Ce=4.718934, qe=62.077284, Removal=86.802982
        Case 4: Freundlich, D=0.5, C0=35.757576 -> Ce=6.023518, qe=59.468116, Removal=83.154569
        Case 5: Sips, D=0.5, C0=35.757576 -> Ce=5.774324, qe=59.966503, Removal=83.851466
        Case 6: Langmuir, D=0.5, C0=41.515152 -> Ce=6.115229, qe=70.799846, Removal=85.269888
        Case 7: Freundlich, D=0.5, C0=41.515152 -> Ce=8.878042, qe=65.274218, Removal=78.614935
        Case 8: Sips, D=0.5, C0=41.515152 -> Ce=8.184720, qe=66.660864, Removal=80.284982
        """
        c0_values = np.linspace(30.0, 600.0, 100)
        dosages = [0.5, 1.0, 2.0]
        batch_df = self.system.predict_batch(c0_values, dosages)

        # Expected top 9 rows
        expected_first9 = [
            ('Langmuir', 0.5, 30.000000, 3.567046, 52.865908, 88.109847),
            ('Freundlich', 0.5, 30.000000, 3.644964, 52.710071, 87.850119),
            ('Sips', 0.5, 30.000000, 3.783467, 52.433065, 87.388442),
            ('Langmuir', 0.5, 35.757576, 4.718934, 62.077284, 86.802982),
            ('Freundlich', 0.5, 35.757576, 6.023518, 59.468116, 83.154569),
            ('Sips', 0.5, 35.757576, 5.774324, 59.966503, 83.851466),
            ('Langmuir', 0.5, 41.515152, 6.115229, 70.799846, 85.269888),
            ('Freundlich', 0.5, 41.515152, 8.878042, 65.274218, 78.614935),
            ('Sips', 0.5, 41.515152, 8.184720, 66.660864, 80.284982),
        ]

        top9 = batch_df.iloc[:9]
        for i, row in top9.iterrows():
            exp_model, exp_d, exp_c0, exp_ce, exp_qe, exp_rem = expected_first9[i]
            self.assertEqual(row['Model'], exp_model)
            self.assertAlmostEqual(row['Dosage (g/L)'], exp_d, places=6)
            self.assertAlmostEqual(row['C0 (mg/L)'], exp_c0, places=5)
            self.assertAlmostEqual(row['Ce (mg/L)'], exp_ce, places=5)
            self.assertAlmostEqual(row['qe (mg/g)'], exp_qe, places=5)
            self.assertAlmostEqual(row['Removal (%)'], exp_rem, places=5)

    def test_cell15_entire_900_cases_mass_balance_invariants(self):
        """Cell 15: Conservation invariant across all 900 cases: |C0 - (Ce + D*qe)| < 1e-10."""
        c0_values = np.linspace(30.0, 600.0, 100)
        dosages = [0.5, 1.0, 2.0]
        batch_df = self.system.predict_batch(c0_values, dosages)
        self.assertEqual(len(batch_df), 900)

        c0 = batch_df['C0 (mg/L)'].values
        d = batch_df['Dosage (g/L)'].values
        ce = batch_df['Ce (mg/L)'].values
        qe = batch_df['qe (mg/g)'].values
        rem = batch_df['Removal (%)'].values

        residuals = np.abs(c0 - (ce + d * qe))
        self.assertLess(residuals.max(), 1e-10)

        # Removal formula consistency: Removal = 100 * (1 - Ce/C0)
        expected_rem = 100.0 * (1.0 - ce / c0)
        np.testing.assert_allclose(rem, expected_rem, atol=1e-12)

    def test_cell15_entire_900_cases_exact_numerical_parity(self):
        """
        Cell 15: Exact value-level numerical parity across all 900 cases.
        Directly executes the notebook Cell 15 solver logic using the benchmark
        parameters and compares all 900 cases against predict_batch() to double precision.
        """
        from scipy.optimize import brentq

        bench = self.system.get_benchmark_parameters()
        isotherm_map = {
            'Langmuir': (langmuir, bench['Langmuir']['parameters']),
            'Freundlich': (freundlich, bench['Freundlich']['parameters']),
            'Sips': (sips, bench['Sips']['parameters']),
        }

        c0_values = np.linspace(30.0, 600.0, 100)
        dosages = [0.5, 1.0, 2.0]

        ref_rows = []
        for dosage in dosages:
            for c0 in c0_values:
                for model_name, (fn, params) in isotherm_map.items():
                    def mb(ce):
                        return ce + dosage * float(fn(ce, *params)) - c0
                    ce_val = float(brentq(mb, 0.0, float(c0), xtol=1e-12, rtol=1e-12))
                    qe_val = float(fn(ce_val, *params))
                    rem_val = 100.0 * (1.0 - ce_val / c0)
                    ref_rows.append({
                        'Model': model_name,
                        'Dosage (g/L)': dosage,
                        'C0 (mg/L)': c0,
                        'Ce (mg/L)': ce_val,
                        'qe (mg/g)': qe_val,
                        'Removal (%)': rem_val,
                    })
        ref_df = pd.DataFrame(ref_rows)

        batch_df = self.system.predict_batch(c0_values, dosages)
        self.assertEqual(len(batch_df), 900)
        self.assertEqual(list(batch_df.columns), list(ref_df.columns))

        # Bit-level / double-precision comparison across all 900 cases
        np.testing.assert_array_equal(batch_df['Model'].values, ref_df['Model'].values)
        np.testing.assert_allclose(batch_df['Dosage (g/L)'].values, ref_df['Dosage (g/L)'].values, atol=1e-12)
        np.testing.assert_allclose(batch_df['C0 (mg/L)'].values, ref_df['C0 (mg/L)'].values, atol=1e-12)
        np.testing.assert_allclose(batch_df['Ce (mg/L)'].values, ref_df['Ce (mg/L)'].values, atol=1e-11)
        np.testing.assert_allclose(batch_df['qe (mg/g)'].values, ref_df['qe (mg/g)'].values, atol=1e-11)
        np.testing.assert_allclose(batch_df['Removal (%)'].values, ref_df['Removal (%)'].values, atol=1e-11)

    def test_cell21_csv_export_parity(self):
        """
        Cell 21: Verify CSV serialization consistency for the 900-case prediction table.
        Tests that batch_df.to_csv() produces valid CSV headers and row count matching Cell 21.
        """
        import io
        c0_values = np.linspace(30.0, 600.0, 100)
        dosages = [0.5, 1.0, 2.0]
        batch_df = self.system.predict_batch(c0_values, dosages)

        buf = io.StringIO()
        batch_df.to_csv(buf, index=False)
        buf.seek(0)
        reloaded = pd.read_csv(buf)

        self.assertEqual(len(reloaded), 900)
        expected_cols = ['Model', 'Dosage (g/L)', 'C0 (mg/L)', 'Ce (mg/L)', 'qe (mg/g)', 'Removal (%)']
        self.assertEqual(list(reloaded.columns), expected_cols)
        np.testing.assert_allclose(reloaded['Ce (mg/L)'].values, batch_df['Ce (mg/L)'].values, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
