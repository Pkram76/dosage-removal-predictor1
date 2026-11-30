"""
Tests for Pair 4 — Methyl Orange on Rumex abyssinicus biosorbent (Abewaa et al., Heliyon 2023)
and the one-variable quadratic surrogate.
"""

import hashlib
import unittest

import numpy as np

from data.csv_pairs import discover_pairs, DATA_DIR
from models.quadratic_surrogate import QuadraticSurrogate, build_surrogates
from models.registry import get_system_choices

PAIR4_DIR = DATA_DIR / "rumex_abyssinicus_mo"

# SHA-256 of the owner's files exactly as supplied in Pollu-Adsor_Pair_4.zip (23 Nov 2026).
ORIGINAL_SHA256 = {
    "dosage.csv": "aa0f730112f77a41",
    "concentration.csv": "909f3caf364a69d5",
    "contact_time.csv": "b11d630653dee1ca",
    "isotherm.csv": "b5750d25e06facc1",
}


def _pair4():
    return {p.pair_id: p for p in discover_pairs()}["rumex_abyssinicus_mo"]


class TestPair4Data(unittest.TestCase):

    def test_owner_files_unchanged(self):
        for name, prefix in ORIGINAL_SHA256.items():
            digest = hashlib.sha256((PAIR4_DIR / name).read_bytes()).hexdigest()
            self.assertTrue(digest.startswith(prefix), f"{name} has been modified")

    def test_discovered_after_pair_3(self):
        pairs = discover_pairs()
        self.assertEqual([p.pair_number for p in pairs][:2], [3, 4])
        self.assertEqual(pairs[1].pollutants, {"MO": "Methyl Orange"})
        self.assertEqual([sid for sid, _ in get_system_choices()], ["c28_mb", "silversol_pb"])

    def test_all_datasets_validate(self):
        self.assertEqual(_pair4().validate(), [])

    def test_single_pollutant_and_constants(self):
        d = _pair4().load_dataset("dosage")
        self.assertTrue((d["pollutant"] == "MO").all())
        np.testing.assert_allclose(d["dose_g_L"], [1.0, 1.5, 2.0, 2.5, 3.0])  # g/100 mL × 10
        self.assertTrue((d["c0_mg_L"] == 20).all())

    def test_file_qe_matches_mass_balance_with_stated_conditions(self):
        """Confirms C0 20 mg/L / 100 mL (dosage) and 2 g/L (concentration) conditions."""
        pair = _pair4()
        for key in ("dosage", "concentration"):
            df = pair.with_mass_balance(key, "MO")
            np.testing.assert_allclose(df["qe_mg_g"], df["qe_mass_balance_mg_g"], rtol=2e-3)

    def test_isotherm_model_grid_rows_skipped(self):
        iso = _pair4().load_dataset("isotherm")
        self.assertEqual(len(iso), 5)  # 45 grid rows without qe are not loaded
        np.testing.assert_array_equal(iso["ce_mg_L"], [0.26, 2.4, 2.75, 4.75, 6.3])

    def test_bbd_table_transcription(self):
        bbd = _pair4().load_dataset("bbd_runs")
        self.assertEqual(len(bbd), 30)
        self.assertEqual(bbd["removal_pct"].min(), 24.61)   # lowest value quoted in the paper text
        self.assertAlmostEqual(bbd.loc[bbd["run"] == 16, "removal_pct"].item(), 97.06)


class TestQuadraticSurrogate(unittest.TestCase):

    def test_exact_parabola_recovered(self):
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        s = QuadraticSurrogate("x", "y", x, 5 + 2 * x - 0.5 * x ** 2)
        np.testing.assert_allclose(s.coeffs, [5, 2, -0.5], atol=1e-12)
        self.assertAlmostEqual(s.stats["R2"], 1.0)
        np.testing.assert_allclose(s.vertex(), (2.0, 7.0), atol=1e-12)

    def test_needs_four_points(self):
        with self.assertRaises(ValueError):
            QuadraticSurrogate("x", "y", [1, 2, 3], [1, 4, 9])

    def test_pair4_dosage_surrogate(self):
        s = {s.dataset: s for s in build_surrogates(_pair4())}["dosage"]
        self.assertEqual(s.x_range, (1.0, 3.0))
        self.assertAlmostEqual(s.stats["R2"], 0.9889, places=4)
        self.assertLess(s.stats["max_abs_residual"], 1.8)
        xv, rv = s.vertex()
        self.assertAlmostEqual(xv, 2.659, places=3)
        self.assertAlmostEqual(rv, 98.85, places=2)

    def test_contact_time_surrogate_exceeds_100_is_detectable(self):
        s = {s.dataset: s for s in build_surrogates(_pair4())}["contact_time"]
        self.assertGreater(s.vertex()[1], 100.0)   # known limitation, shown as a warning in the app


if __name__ == "__main__":
    unittest.main()
