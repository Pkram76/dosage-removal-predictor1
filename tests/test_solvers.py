"""
Independent Mathematical Tests for Mass-Balance Solvers.

Tests verify mathematical behavior, boundary limits, analytical derivations,
hand-calculated examples, and reference notebook parity for:
  - Implicit Isotherm Mass-Balance Root-Finder (Brent's method)
  - Explicit Algebraic Mass-Balance Solver
  - Batch Isotherm Grid Generator
"""

import unittest
import numpy as np
from models.solvers import (
    solve_batch_mass_balance_brent,
    solve_dose_response_mass_balance,
    solve_isotherm_grid
)
from models.isotherms import langmuir, sips


class TestBatchMassBalanceBrent(unittest.TestCase):
    """Independent tests for the non-linear root finder solve_batch_mass_balance_brent."""

    def test_analytical_linear_isotherm_solution(self):
        """
        Independent Analytical Benchmark:
        For a linear isotherm qe(Ce) = K * Ce, the exact closed-form root is:
            Ce_exact = C0 / (1 + K * D)
            qe_exact = K * C0 / (1 + K * D)
            Removal_exact = 100 * K * D / (1 + K * D)

        This tests the root finder against an exact mathematical derivation.
        """
        def linear_isotherm(ce, k_constant):
            return k_constant * ce

        k_linear = 2.5
        for c0 in [10.0, 50.0, 200.0, 500.0]:
            for dosage in [0.2, 1.0, 5.0]:
                ce_exact = c0 / (1.0 + k_linear * dosage)
                qe_exact = k_linear * ce_exact
                rem_exact = 100.0 * (1.0 - ce_exact / c0)

                ce_num, qe_num, rem_num = solve_batch_mass_balance_brent(
                    c0=c0,
                    dosage=dosage,
                    isotherm=linear_isotherm,
                    parameters=(k_linear,)
                )

                self.assertAlmostEqual(ce_num, ce_exact, places=9)
                self.assertAlmostEqual(qe_num, qe_exact, places=9)
                self.assertAlmostEqual(rem_num, rem_exact, places=9)

    def test_mass_balance_conservation_invariant(self):
        """
        Conservation of Mass Law:
        For any physical solution, |C0 - (Ce + D * qe)| MUST equal zero within solver tolerance.
        Tests across a 2D parameter grid of 100 cases using the Langmuir isotherm.
        """
        qmax, kl = 134.82, 0.18
        c0_list = np.linspace(10.0, 500.0, 10)
        dosage_list = np.linspace(0.1, 10.0, 10)

        for c0 in c0_list:
            for d in dosage_list:
                ce, qe, _ = solve_batch_mass_balance_brent(
                    c0=c0,
                    dosage=d,
                    isotherm=langmuir,
                    parameters=(qmax, kl)
                )
                invariant_residual = abs(c0 - (ce + d * qe))
                self.assertLess(invariant_residual, 1e-10)

    def test_zero_dosage_boundary(self):
        """When Dosage = 0, no adsorbent is present: Ce = C0, qe = qe(C0), Removal = 0%."""
        qmax, kl = 100.0, 0.2
        c0 = 50.0
        ce, qe, rem = solve_batch_mass_balance_brent(c0, 0.0, langmuir, (qmax, kl))
        self.assertEqual(ce, c0)
        self.assertEqual(qe, langmuir(c0, qmax, kl))
        self.assertEqual(rem, 0.0)

    def test_invalid_inputs(self):
        """C0 <= 0 or Dosage < 0 or non-finite values must immediately raise ValueError."""
        with self.assertRaises(ValueError):
            solve_batch_mass_balance_brent(c0=0.0, dosage=1.0, isotherm=langmuir, parameters=(100, 0.1))
        with self.assertRaises(ValueError):
            solve_batch_mass_balance_brent(c0=-10.0, dosage=1.0, isotherm=langmuir, parameters=(100, 0.1))
        with self.assertRaises(ValueError):
            solve_batch_mass_balance_brent(c0=50.0, dosage=-1.0, isotherm=langmuir, parameters=(100, 0.1))
        with self.assertRaises(ValueError):
            solve_batch_mass_balance_brent(c0=np.nan, dosage=1.0, isotherm=langmuir, parameters=(100, 0.1))

    def test_c28_verified_reference_case0(self):
        """Verify against C28 notebook Cell 15 Case 0: C0=30, D=0.5 -> Ce=3.567046, Removal=88.109847%."""
        qmax = 134.824410473177
        kl = 0.18083104411772052
        ce, qe, rem = solve_batch_mass_balance_brent(30.0, 0.5, langmuir, (qmax, kl))
        self.assertAlmostEqual(ce, 3.567046, places=5)
        self.assertAlmostEqual(qe, 52.865908, places=5)
        self.assertAlmostEqual(rem, 88.109847, places=5)


class TestDoseResponseMassBalance(unittest.TestCase):
    """Independent tests for the explicit algebraic mass-balance solver."""

    def test_algebraic_conservation_invariant(self):
        """
        Analytically, Ce + D * qe = C0 * (1 - R/100) + D * (C0 * R / (100 * D)) = C0.
        The residual must be zero within machine epsilon (~1e-14).
        """
        for c0 in [50.0, 100.0, 300.0, 500.0]:
            for d in [1.0, 5.0, 35.0]:
                for r in [10.0, 50.0, 92.4]:
                    ce, qe, _ = solve_dose_response_mass_balance(c0, d, r)
                    residual = abs(c0 - (ce + d * qe))
                    self.assertLess(residual, 1e-12)

    def test_zero_removal_boundary(self):
        """At R = 0%, Ce = C0 and qe = 0."""
        ce, qe, r = solve_dose_response_mass_balance(c0=200.0, dosage=10.0, removal_percent=0.0)
        self.assertEqual(ce, 200.0)
        self.assertEqual(qe, 0.0)
        self.assertEqual(r, 0.0)

    def test_complete_removal_boundary(self):
        """At R = 100%, Ce = 0 and qe = C0 / D."""
        c0, d = 250.0, 5.0
        ce, qe, r = solve_dose_response_mass_balance(c0=c0, dosage=d, removal_percent=100.0)
        self.assertEqual(ce, 0.0)
        self.assertEqual(qe, c0 / d)  # 50.0
        self.assertEqual(r, 100.0)

    def test_hand_calculated_point(self):
        """Hand calculation: C0=200, D=10, R=50% -> Ce = 200 * (1 - 0.5) = 100.0, qe = 200 * 50 / (100 * 10) = 10.0."""
        ce, qe, r = solve_dose_response_mass_balance(200.0, 10.0, 50.0)
        self.assertEqual(ce, 100.0)
        self.assertEqual(qe, 10.0)
        self.assertEqual(r, 50.0)

    def test_invalid_inputs(self):
        """Non-positive C0 or D must raise ValueError."""
        with self.assertRaises(ValueError):
            solve_dose_response_mass_balance(c0=-10.0, dosage=5.0, removal_percent=50.0)
        with self.assertRaises(ValueError):
            solve_dose_response_mass_balance(c0=100.0, dosage=0.0, removal_percent=50.0)
        with self.assertRaises(ValueError):
            solve_dose_response_mass_balance(c0=100.0, dosage=-5.0, removal_percent=50.0)

    def test_silversol_verified_reference_row0(self):
        """Verify against Silversol Cell 14 Row 0: C0=100, D=5, R=67.357743% -> Ce=32.642, qe=13.472."""
        ce, qe, _ = solve_dose_response_mass_balance(100.0, 5.0, 67.35774346980084)
        self.assertAlmostEqual(round(ce, 3), 32.642, places=3)
        self.assertAlmostEqual(round(qe, 3), 13.472, places=3)


class TestIsothermGrid(unittest.TestCase):
    """Independent tests for batch grid generation."""

    def test_grid_shape_and_columns(self):
        """Returned DataFrame must have len(c0) * len(dosages) rows and correct column names."""
        c0_vals = [30.0, 60.0, 90.0]
        dosages = [0.5, 1.0]
        df = solve_isotherm_grid(c0_vals, dosages, langmuir, (134.8, 0.18), "Langmuir")
        self.assertEqual(len(df), 6)
        expected_cols = ['Model', 'Dosage (g/L)', 'C0 (mg/L)', 'Ce (mg/L)', 'qe (mg/g)', 'Removal (%)']
        self.assertEqual(list(df.columns), expected_cols)

    def test_physical_monotonicity_across_dosage(self):
        """For any fixed C0, increasing adsorbent dosage D MUST decrease Ce and increase Removal %."""
        c0_val = 100.0
        dosages = [0.5, 1.0, 2.0, 5.0]
        df = solve_isotherm_grid([c0_val], dosages, langmuir, (134.8, 0.18), "Langmuir")
        ce_series = df['Ce (mg/L)'].values
        rem_series = df['Removal (%)'].values

        # Ce must be strictly decreasing
        self.assertTrue(np.all(np.diff(ce_series) < 0))
        # Removal must be strictly increasing
        self.assertTrue(np.all(np.diff(rem_series) > 0))


if __name__ == '__main__':
    unittest.main()
