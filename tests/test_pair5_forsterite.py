"""
Tests for Pair 5 — Evans Blue (EBD) on forsterite (Mg2SiO4) nanoparticles.

Data-only pair (no prediction model). Checks file integrity, that each study is
picked out of the shared files correctly, and the published isotherm curves.
"""

import hashlib
import unittest

import numpy as np

from data.csv_pairs import discover_pairs, DATA_DIR
from models import published_isotherms

PAIR5_DIR = DATA_DIR / "forsterite_ebd"

# SHA-256 of the owner's six files as supplied on 30 Nov 2026.
ORIGINAL_SHA256 = {
    "1_initial_concentration_isotherm.csv": "976bfc87947f96d5",
    "2_adsorbent_dosage.csv": "b74643e2d8312c75",
    "3_solution_pH.csv": "3415118804185c7e",
    "4_contact_time_kinetics.csv": "426320bf8fc29f95",
    "5_agitation_speed.csv": "4c6e1262ab0e343a",
    "model_reference.csv": "b62f743138d92291",
}


def _pair5():
    return {p.pair_id: p for p in discover_pairs()}["forsterite_ebd"]


class TestPair5Files(unittest.TestCase):

    def test_owner_files_unchanged(self):
        for name, prefix in ORIGINAL_SHA256.items():
            digest = hashlib.sha256((PAIR5_DIR / name).read_bytes()).hexdigest()
            self.assertTrue(digest.startswith(prefix), f"{name} has been modified")

    def test_discovered_as_pair_5_data_only(self):
        pairs = discover_pairs()
        self.assertEqual([p.pair_number for p in pairs], [3, 4, 5, 6, 7, 8, 9])
        pair = _pair5()
        self.assertEqual(pair.status, "data_only")
        self.assertNotIn("surrogates", pair.meta)
        self.assertEqual(pair.pollutants, {"EBD": "Evans Blue"})

    def test_all_datasets_validate(self):
        self.assertEqual(_pair5().validate(), [])


class TestPair5Provenance(unittest.TestCase):

    def test_qe_provenance_labels_and_citation(self):
        pair = _pair5()
        for key in ("dosage", "concentration", "ph", "agitation"):
            self.assertEqual(pair.dataset_meta(key)["qe_provenance"], "calculated", key)
        self.assertEqual(pair.dataset_meta("isotherm")["qe_provenance"], "reported")
        self.assertIn("10.1038/s41598-024-73697-x", pair.meta["citation"])

    def test_calculated_qe_matches_mass_balance(self):
        """Files' qe = C0 × R/100 ÷ D (to the 2 decimals stored), confirming 'calculated'."""
        pair = _pair5()
        for key in ("dosage", "concentration", "ph", "agitation"):
            df = pair.load_dataset(key)
            np.testing.assert_allclose(df["qe_mg_g"], df["c0_mg_L"] * df["removal_pct"] / 100 / df["dose_g_L"],
                                       atol=0.006, err_msg=key)


class TestPair5Studies(unittest.TestCase):

    def setUp(self):
        self.pair = _pair5()

    def test_row_counts_per_study(self):
        expected = {"dosage": 6, "concentration": 6, "contact_time": 6, "ph": 8,
                    "agitation": 6, "isotherm": 6, "rl": 5, "kinetic_points": 12,
                    "model_constants": 24}
        for key, n in expected.items():
            self.assertEqual(len(self.pair.load_dataset(key)), n, key)

    def test_shared_file_split_correctly(self):
        conc = self.pair.load_dataset("concentration")
        np.testing.assert_array_equal(conc["c0_mg_L"], [10, 25, 50, 75, 100, 150])
        np.testing.assert_array_equal(conc["removal_pct"], [100, 99, 96, 95, 80, 49])
        iso = self.pair.load_dataset("isotherm")
        np.testing.assert_array_equal(iso["ce_mg_L"], [0.16, 0.38, 2.19, 4.26, 19.6, 0.35])
        rl = self.pair.load_dataset("rl")
        np.testing.assert_array_equal(rl["rl"], [0.1, 0.04, 0.02, 0.01, 0.01])
        kin = self.pair.load_dataset("contact_time")
        np.testing.assert_array_equal(kin["contact_time_min"], [5, 10, 20, 30, 45, 60])

    def test_dosage_values_and_units(self):
        d = self.pair.load_dataset("dosage")
        np.testing.assert_allclose(d["dose_g_L"], d["dose_g_per_100mL"] * 10)
        np.testing.assert_array_equal(d["removal_pct"], [74.7, 75.7, 76.7, 80.0, 100.0, 100.0])

    def test_new_study_axes(self):
        self.assertEqual(self.pair.dataset_meta("ph")["x"], "pH")
        self.assertEqual(self.pair.dataset_meta("agitation")["x"], "agitation_rpm")
        np.testing.assert_array_equal(self.pair.load_dataset("agitation")["agitation_rpm"],
                                      [100, 200, 300, 400, 500, 600])


class TestPublishedIsotherms(unittest.TestCase):

    def test_formulas(self):
        models = {m["name"]: m for m in published_isotherms.models_for(_pair5())}
        self.assertAlmostEqual(published_isotherms.evaluate(models["Langmuir"], 1.0),
                               42.3 * 0.85 / 1.85, places=10)
        self.assertAlmostEqual(published_isotherms.evaluate(models["Freundlich"], 1.0), 15.01, places=10)
        self.assertAlmostEqual(published_isotherms.evaluate(models["Temkin"], 1 / 13.55), 0.0, places=10)

    def test_curves_follow_points(self):
        pair = _pair5()
        iso = pair.load_dataset("isotherm")
        r2 = {m["name"]: published_isotherms.r2_against(m, iso["ce_mg_L"], iso["qe_mg_g"])
              for m in published_isotherms.models_for(pair)}
        self.assertGreater(r2["Langmuir"], 0.9)
        self.assertGreater(r2["Temkin"], 0.9)


if __name__ == "__main__":
    unittest.main()
