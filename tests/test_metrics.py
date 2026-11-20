"""
Independent Mathematical Tests for Regression Metrics.

Tests verify mathematical behavior, boundary identities, hand-calculated examples,
and reference notebook parity for calculate_regression_metrics.
"""

import unittest
import numpy as np
from models.metrics import calculate_regression_metrics


class TestRegressionMetrics(unittest.TestCase):
    """Independent tests for statistical evaluation metrics."""

    def test_perfect_fit_identity(self):
        """When predicted values equal observed values, all error metrics must be exactly zero and R² must be 1.0."""
        y = np.array([12.5, 45.0, 78.2, 110.6])
        metrics = calculate_regression_metrics(y, y)

        self.assertEqual(metrics['R²'], 1.0)
        self.assertEqual(metrics['R_squared'], 1.0)
        self.assertEqual(metrics['RMSE'], 0.0)
        self.assertEqual(metrics['MAE'], 0.0)
        self.assertEqual(metrics['MAPE (%)'], 0.0)
        self.assertEqual(metrics['SSE'], 0.0)
        np.testing.assert_array_equal(metrics['residuals'], np.zeros_like(y))

    def test_mean_baseline_identity(self):
        """When predicted values equal the mean of the observations, SSE equals TSS, so R² must be 0.0."""
        y = np.array([10.0, 20.0, 30.0, 40.0])
        y_mean = np.full_like(y, y.mean())
        metrics = calculate_regression_metrics(y, y_mean)

        self.assertAlmostEqual(metrics['R²'], 0.0, places=9)
        self.assertAlmostEqual(metrics['R_squared'], 0.0, places=9)
        self.assertAlmostEqual(metrics['SSE'], metrics['TSS'], places=9)

    def test_hand_calculated_synthetic_dataset(self):
        """
        Hand-Calculated Independent Benchmark:
        Observed:  y = [10.0, 20.0, 30.0]
        Predicted: y_hat = [12.0, 19.0, 29.0]

        Calculations:
          residuals = [10 - 12, 20 - 19, 30 - 29] = [-2.0, 1.0, 1.0]
          y_mean = 20.0
          SSE = (-2)^2 + 1^2 + 1^2 = 4 + 1 + 1 = 6.0
          TSS = (10 - 20)^2 + (20 - 20)^2 + (30 - 20)^2 = 100 + 0 + 100 = 200.0
          R² = 1 - 6.0 / 200.0 = 1 - 0.03 = 0.97
          RMSE = sqrt(6.0 / 3) = sqrt(2) ≈ 1.41421356237
          MAE = (2 + 1 + 1) / 3 = 4 / 3 ≈ 1.33333333333
          MAPE = 100 * (2/10 + 1/20 + 1/30) / 3 = 100 * (0.2 + 0.05 + 0.03333333) / 3 ≈ 9.44444444%
        """
        y_obs = [10.0, 20.0, 30.0]
        y_pred = [12.0, 19.0, 29.0]
        metrics = calculate_regression_metrics(y_obs, y_pred)

        self.assertAlmostEqual(metrics['SSE'], 6.0, places=9)
        self.assertAlmostEqual(metrics['TSS'], 200.0, places=9)
        self.assertAlmostEqual(metrics['R_squared'], 0.97, places=9)
        self.assertAlmostEqual(metrics['R²'], 0.97, places=9)
        self.assertAlmostEqual(metrics['RMSE'], np.sqrt(2.0), places=9)
        self.assertAlmostEqual(metrics['MAE'], 4.0 / 3.0, places=9)
        self.assertAlmostEqual(metrics['MAPE (%)'], (100.0 / 3.0) * (2.0 / 10.0 + 1.0 / 20.0 + 1.0 / 30.0), places=7)

    def test_zero_observation_mape_handling(self):
        """When an observed value is 0, MAPE must return NaN without raising ZeroDivisionError."""
        y_obs = [0.0, 10.0, 20.0]
        y_pred = [1.0, 9.0, 21.0]
        metrics = calculate_regression_metrics(y_obs, y_pred)
        self.assertTrue(np.isnan(metrics['MAPE (%)']))

    def test_invalid_inputs(self):
        """Mismatched shapes or empty inputs must raise ValueError."""
        with self.assertRaises(ValueError):
            calculate_regression_metrics([1.0, 2.0], [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            calculate_regression_metrics([], [])

    def test_c28_verified_reference(self):
        """Verify against C28 notebook Cell 7 (Langmuir): R²=0.897076, RMSE=14.504950, SSE=1262.361390."""
        qe_obs = np.array([19.9, 56.0, 82.0, 112.6, 140.2, 146.1])
        # Langmuir predicted from Cell 11
        qe_pred = np.array([20.646848, 35.809823, 101.133429, 127.060357, 130.574384, 132.450172])
        metrics = calculate_regression_metrics(qe_obs, qe_pred)

        self.assertAlmostEqual(metrics['R_squared'], 0.897076, places=5)
        self.assertAlmostEqual(metrics['RMSE'], 14.504950, places=4)
        self.assertAlmostEqual(metrics['SSE'], 1262.361390, delta=0.01)

    def test_silversol_verified_reference(self):
        """Verify against Silversol notebook Cell 18: R²=0.9964, RMSE=0.7676, MAE=0.6338, MAPE=0.8505%."""
        rem_obs = np.array([68.4, 92.4, 65.8, 91.1, 63.1, 89.6])
        rem_pred = np.array([67.358, 93.199, 65.784, 91.021, 64.210, 88.843])
        metrics = calculate_regression_metrics(rem_obs, rem_pred)

        self.assertAlmostEqual(metrics['R²'], 0.9964, places=3)
        self.assertAlmostEqual(metrics['RMSE'], 0.7676, places=3)
        self.assertAlmostEqual(metrics['MAE'], 0.6338, places=3)
        self.assertAlmostEqual(metrics['MAPE (%)'], 0.8505, places=3)


if __name__ == '__main__':
    unittest.main()
