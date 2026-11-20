"""
Independent Mathematical Tests for Isotherm and Saturation Models.

Tests verify mathematical behavior, boundary limits, analytical derivations,
hand-calculated values, and reference notebook parity for:
  - Langmuir Isotherm
  - Freundlich Isotherm
  - Sips Isotherm
  - 1D Saturation Model
  - 2D Shared Saturation Model
"""

import unittest
import numpy as np
from models.isotherms import (
    langmuir,
    freundlich,
    sips,
    saturation,
    shared_saturation
)


class TestLangmuirIsotherm(unittest.TestCase):
    """Independent tests for the Langmuir isotherm equation."""

    def test_zero_concentration(self):
        """At Ce = 0, adsorption capacity must be exactly 0."""
        self.assertEqual(langmuir(0.0, qmax=100.0, kl=0.1), 0.0)

    def test_half_saturation_analytical(self):
        """Analytically, when Ce = 1 / KL, qe must equal Qmax / 2."""
        qmax = 120.0
        kl = 0.25
        ce_half = 1.0 / kl  # 4.0
        expected_qe = qmax / 2.0  # 60.0
        result = langmuir(ce_half, qmax, kl)
        self.assertAlmostEqual(result, expected_qe, places=7)

    def test_asymptotic_monolayer_limit(self):
        """As Ce -> infinity, qe must approach Qmax monotonically from below."""
        qmax = 150.0
        kl = 0.05
        ce_large = 1e8
        result = langmuir(ce_large, qmax, kl)
        self.assertAlmostEqual(result, qmax, places=4)
        self.assertLess(result, qmax)

    def test_monotonicity(self):
        """qe must be strictly monotonically increasing with Ce."""
        qmax = 100.0
        kl = 0.1
        ce_points = np.linspace(0.1, 500.0, 50)
        qe_points = langmuir(ce_points, qmax, kl)
        differences = np.diff(qe_points)
        self.assertTrue(np.all(differences > 0))

    def test_hand_calculated_point(self):
        """Hand calculation: Qmax=100, KL=0.5, Ce=2 -> qe = 100*0.5*2 / (1 + 0.5*2) = 100/2 = 50.0."""
        self.assertEqual(langmuir(2.0, qmax=100.0, kl=0.5), 50.0)

    def test_vectorized_evaluation(self):
        """Passing an array must return a numpy array identical to elementwise evaluation."""
        ce_arr = np.array([0.0, 1.0, 10.0, 100.0])
        result = langmuir(ce_arr, qmax=80.0, kl=0.2)
        self.assertIsInstance(result, np.ndarray)
        for i, ce in enumerate(ce_arr):
            self.assertAlmostEqual(result[i], langmuir(ce, 80.0, 0.2), places=7)

    def test_c28_verified_reference(self):
        """Verify against C28 notebook Cell 11: Ce=1.0 -> qe = 20.646848."""
        qmax = 134.824410473177
        kl = 0.18083104411772052
        result = langmuir(1.0, qmax, kl)
        self.assertAlmostEqual(result, 20.646848, places=6)


class TestFreundlichIsotherm(unittest.TestCase):
    """Independent tests for the Freundlich isotherm equation."""

    def test_zero_concentration(self):
        """At Ce = 0, qe must be 0."""
        self.assertEqual(freundlich(0.0, kf=25.0, nf=3.0), 0.0)

    def test_unit_concentration_analytical(self):
        """Analytically, when Ce = 1.0, qe must equal KF exactly for ANY nF."""
        kf = 42.5
        for nf in [1.5, 2.0, 3.5, 5.0]:
            result = freundlich(1.0, kf, nf)
            self.assertAlmostEqual(result, kf, places=7)

    def test_hand_calculated_point(self):
        """Hand calculation: KF=20, nF=2, Ce=4 -> qe = 20 * 4^(0.5) = 20 * 2 = 40.0."""
        self.assertEqual(freundlich(4.0, kf=20.0, nf=2.0), 40.0)

    def test_monotonicity(self):
        """qe must be strictly monotonically increasing with Ce."""
        kf = 35.0
        nf = 4.0
        ce_points = np.linspace(0.1, 500.0, 50)
        qe_points = freundlich(ce_points, kf, nf)
        differences = np.diff(qe_points)
        self.assertTrue(np.all(differences > 0))

    def test_c28_verified_reference(self):
        """Verify against C28 notebook Cell 11: Ce=1.0 -> qe = 38.636918."""
        kf = 38.63691775884664
        nf = 4.1640489839544035
        result = freundlich(1.0, kf, nf)
        self.assertAlmostEqual(result, 38.636918, places=6)


class TestSipsIsotherm(unittest.TestCase):
    """Independent tests for the Sips (Langmuir-Freundlich) isotherm equation."""

    def test_zero_concentration(self):
        """At Ce = 0, qe must be 0."""
        self.assertEqual(sips(0.0, qs=200.0, ks=0.1, ns=0.5), 0.0)

    def test_langmuir_reduction_identity(self):
        """Analytically, when ns = 1.0, Sips MUST reduce identically to Langmuir."""
        qs = 180.0
        ks = 0.15
        for ce in [0.5, 2.0, 15.0, 100.0, 300.0]:
            sips_val = sips(ce, qs=qs, ks=ks, ns=1.0)
            lang_val = langmuir(ce, qmax=qs, kl=ks)
            self.assertAlmostEqual(sips_val, lang_val, places=7)

    def test_half_saturation_analytical(self):
        """Analytically, when Ce = 1 / Ks, (Ks * Ce)^ns = 1^ns = 1 -> qe = Qs / 2."""
        qs = 250.0
        ks = 0.05
        ns = 0.75
        ce_half = 1.0 / ks  # 20.0
        expected = qs / 2.0  # 125.0
        result = sips(ce_half, qs, ks, ns)
        self.assertAlmostEqual(result, expected, places=7)

    def test_asymptotic_limit(self):
        """As Ce -> infinity, qe must approach Qs from below."""
        qs = 216.0
        ks = 0.02
        ns = 0.5
        result = sips(1e12, qs, ks, ns)
        self.assertAlmostEqual(result, qs, delta=0.01)
        self.assertLess(result, qs)

    def test_hand_calculated_point(self):
        """Hand calculation: Qs=200, Ks=0.1, ns=0.5, Ce=10 -> Ks*Ce=1 -> qe = 200 * 1 / (1 + 1) = 100.0."""
        self.assertEqual(sips(10.0, qs=200.0, ks=0.1, ns=0.5), 100.0)

    def test_c28_verified_reference(self):
        """Verify against C28 notebook Cell 11: Ce=1.0 -> qe = 33.122937."""
        qs = 216.10042858034825
        ks = 0.01861015276189635
        ns = 0.42899512046258587
        result = sips(1.0, qs, ks, ns)
        self.assertAlmostEqual(result, 33.122937, places=6)


class Test1DSaturationModel(unittest.TestCase):
    """Independent tests for the 1D exponential saturation equation."""

    def test_zero_dosage(self):
        """At Dosage = 0, Removal must be exactly 0%."""
        self.assertEqual(saturation(0.0, rmax=95.0, k=0.25), 0.0)

    def test_asymptotic_limit(self):
        """As Dosage -> infinity, Removal must approach Rmax from below."""
        rmax = 92.5
        k = 0.2
        res_finite = saturation(40.0, rmax, k)
        self.assertLess(res_finite, rmax)
        res_limit = saturation(1e6, rmax, k)
        self.assertAlmostEqual(res_limit, rmax, places=4)
        self.assertLessEqual(res_limit, rmax)

    def test_characteristic_dose_analytical(self):
        """Analytically, at D = 1/k, R = Rmax * (1 - 1/e) ≈ 0.63212056 * Rmax."""
        rmax = 100.0
        k = 0.2
        dose = 1.0 / k  # 5.0
        expected = rmax * (1.0 - 1.0 / np.e)
        result = saturation(dose, rmax, k)
        self.assertAlmostEqual(result, expected, places=6)

    def test_hand_calculated_point(self):
        """Hand calculation: Rmax=100, k=ln(2)≈0.693147, D=1 -> R = 100 * (1 - 0.5) = 50.0."""
        k = float(np.log(2.0))
        result = saturation(1.0, rmax=100.0, k=k)
        self.assertAlmostEqual(result, 50.0, places=6)

    def test_silversol_separate_baseline_reference(self):
        """Verify against Silversol Cell 12: C0=100 separate fit: D=5 -> R ≈ 68.4%."""
        rmax = 92.40738
        k = 0.26957
        result = saturation(5.0, rmax, k)
        self.assertAlmostEqual(result, 68.4, delta=0.01)


class Test2DSharedSaturationModel(unittest.TestCase):
    """Independent tests for the 2D concentration-aware saturation surface."""

    def test_zero_dosage(self):
        """At D = 0, Removal must be 0% for any initial concentration C0."""
        for c0 in [100.0, 300.0, 500.0]:
            self.assertEqual(shared_saturation((0.0, c0), a=93.0, b=4.0, k=0.25), 0.0)

    def test_base_concentration_analytical(self):
        """At C0 = 100, Rmax = a - b*(0)/400 = a. Formula reduces to a * (1 - e^(-kD))."""
        a, b, k = 93.2, 4.3, 0.25
        d = 10.0
        expected = a * (1.0 - np.exp(-k * d))
        result = shared_saturation((d, 100.0), a, b, k)
        self.assertAlmostEqual(result, expected, places=7)

    def test_top_concentration_analytical(self):
        """At C0 = 500, Rmax = a - b*(400)/400 = a - b. Formula reduces to (a - b) * (1 - e^(-kD))."""
        a, b, k = 93.2, 4.3, 0.25
        d = 10.0
        expected = (a - b) * (1.0 - np.exp(-k * d))
        result = shared_saturation((d, 500.0), a, b, k)
        self.assertAlmostEqual(result, expected, places=7)

    def test_mid_concentration_analytical(self):
        """At C0 = 300, Rmax = a - b*(200)/400 = a - b/2. Formula reduces to (a - 0.5*b) * (1 - e^(-kD))."""
        a, b, k = 93.2, 4.3, 0.25
        d = 10.0
        expected = (a - 0.5 * b) * (1.0 - np.exp(-k * d))
        result = shared_saturation((d, 300.0), a, b, k)
        self.assertAlmostEqual(result, expected, places=7)

    def test_hand_calculated_point(self):
        """Hand calculation: a=90, b=10, k=ln(2), D=1, C0=300 -> R = (90 - 5)*(1 - 0.5) = 42.5."""
        k = float(np.log(2.0))
        result = shared_saturation((1.0, 300.0), a=90.0, b=10.0, k=k)
        self.assertAlmostEqual(result, 42.5, places=6)

    def test_silversol_verified_reference(self):
        """Verify against Silversol Cell 14: D=5, C0=100 -> R ≈ 67.358%."""
        a = 93.21042139380761
        b = 4.355997407009881
        k = 0.2564890685285085
        result = shared_saturation((5.0, 100.0), a, b, k)
        self.assertAlmostEqual(result, 67.357743, places=5)
        self.assertAlmostEqual(round(result, 3), 67.358, places=3)


if __name__ == '__main__':
    unittest.main()
