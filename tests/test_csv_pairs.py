"""
Tests for folder-based (CSV) data-only pairs — Pair 3: Oak cupule activated carbon
with Crystal Violet (CV) and Naphthol Blue Black (NBB).

Checks that the original CSV files are preserved byte-for-byte, that columns are
recognised, that the two pollutants are separated, that calculated qe values are
flagged as calculated, and that Pairs 1 and 2 are unaffected.
"""

import hashlib
import unittest

import numpy as np

from data.csv_pairs import discover_pairs, DATA_DIR, QE_SOURCE_LABELS
from models.registry import get_system, get_system_choices

PAIR3_DIR = DATA_DIR / "oak_cupule_cv_nbb"

# SHA-256 of the files exactly as supplied in "Pollu-Adsor Pair 3" (21 Nov 2026).
ORIGINAL_SHA256 = {
    "concentration.csv": "5ae41c7cf90a2e1b185849b462083af288d8d400b8a5c814550318fb129b5434",
    "dosage.csv": "c7dc0d4f01e04942e6aa4f29367812a7a7fef9868ea98ecdccee9dff1ac73ec9",
    "fourth_variable.csv": "feeae540120529e7017118e6aac5fbaaa59838d8e97515bf6e8e25f96ebd9d09",
    "isotherm.csv": "672bd06ac5450bf2cc7380a1c8f79f630eb2aeffdc84eb013725b4e0984813fa",
}


def _pair3():
    pairs = {p.pair_id: p for p in discover_pairs()}
    return pairs["oak_cupule_cv_nbb"]


class TestPair3Files(unittest.TestCase):

    def test_original_csv_files_unchanged(self):
        for name, digest in ORIGINAL_SHA256.items():
            data = (PAIR3_DIR / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, f"{name} has been modified")

    def test_pair3_discovered_as_pair_number_3(self):
        pair = _pair3()
        self.assertEqual(pair.pair_number, 3)
        self.assertEqual(pair.status, "data_only")
        self.assertEqual(pair.meta["primary_dataset"], "dosage")
        self.assertEqual(pair.dataset_keys[0], "dosage")

    def test_all_datasets_validate(self):
        self.assertEqual(_pair3().validate(), [])


class TestPair3Content(unittest.TestCase):

    def setUp(self):
        self.pair = _pair3()

    def test_pollutants_distinguished(self):
        self.assertEqual(self.pair.pollutants, {"CV": "Crystal Violet", "NBB": "Naphthol Blue Black"})
        expected_rows = {
            "dosage": {"NBB": 7, "CV": 7},
            "concentration": {"NBB": 6, "CV": 6},
            "contact_time": {"NBB": 14, "CV": 13},
            "isotherm": {"NBB": 7, "CV": 8},
        }
        for key, counts in expected_rows.items():
            for code, n in counts.items():
                df = self.pair.load_for_pollutant(key, code)
                self.assertEqual(len(df), n, f"{key}/{code}")
                self.assertTrue((df["pollutant"] == code).all())

    def test_values_preserved_exactly(self):
        d = self.pair.load_for_pollutant("dosage", "CV")
        np.testing.assert_array_equal(d["dose_g"], [0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04])
        np.testing.assert_array_equal(d["removal_pct"], [66, 73, 83, 92, 97, 97.5, 98])
        np.testing.assert_array_equal(d["qe_mg_g"], [665, 490, 405, 320, 290, 265, 235])
        iso = self.pair.load_for_pollutant("isotherm", "NBB")
        np.testing.assert_array_equal(iso["ce_mg_L"], [3, 5, 10, 18, 30, 40, 59])

    def test_qe_provenance_flags(self):
        self.assertEqual(self.pair.dataset_meta("concentration")["qe_source"], "calculated")
        self.assertEqual(self.pair.dataset_meta("dosage")["qe_source"], "reported")
        self.assertEqual(self.pair.dataset_meta("isotherm")["qe_source"], "reported")
        conc = self.pair.load_dataset("concentration")
        self.assertTrue((conc["qe_source"] == "calculated").all())
        table = self.pair.display_table("concentration", "CV")
        self.assertIn(QE_SOURCE_LABELS["calculated"], table.columns)
        table = self.pair.display_table("dosage", "CV")
        self.assertIn(QE_SOURCE_LABELS["reported"], table.columns)

    def test_calculated_qe_matches_mass_balance(self):
        """Calculated qe = C0 × R/100 × V(L) / m(g), exactly as the owner computed it."""
        conc = self.pair.load_dataset("concentration")
        expected = conc["c0_mg_L"] * conc["removal_pct"] / 100 * (conc["volume_mL"] / 1000) / conc["dose_g"]
        np.testing.assert_allclose(conc["qe_mg_g"], expected, rtol=1e-12)

    def test_dosage_unit_conversion_to_g_per_L(self):
        d = self.pair.load_for_pollutant("dosage", "NBB")
        np.testing.assert_allclose(d["dose_g_L"], d["dose_g"] * 10.0)  # 100 mL solution
        t = self.pair.load_dataset("contact_time")
        self.assertTrue((t["dose_g_L"] == 0.3).all())  # given directly in g/L, not converted


class TestPair3MassBalance(unittest.TestCase):

    def test_mass_balance_values_from_measured_removal(self):
        """Ce = C0(1 − R/100), qe = C0·R/100/D — checked by hand for two rows."""
        pair = _pair3()
        nbb = pair.with_mass_balance("dosage", "NBB")
        # NBB, 0.02 g in 100 mL = 0.2 g/L, R = 41.5 %, C0 = 100 mg/L
        self.assertAlmostEqual(nbb.loc[0, "ce_mass_balance_mg_L"], 58.5, places=10)
        self.assertAlmostEqual(nbb.loc[0, "qe_mass_balance_mg_g"], 207.5, places=10)
        cv = pair.with_mass_balance("dosage", "CV")
        # CV, 0.025 g = 0.25 g/L, R = 92 % -> qe 368 (paper reports 320)
        self.assertAlmostEqual(cv.loc[3, "qe_mass_balance_mg_g"], 368.0, places=10)
        self.assertEqual(cv.loc[3, "qe_mg_g"], 320)  # reported value untouched

    def test_mass_balance_closes(self):
        pair = _pair3()
        for code in pair.pollutants:
            df = pair.with_mass_balance("dosage", code)
            np.testing.assert_allclose(
                df["ce_mass_balance_mg_L"] + df["dose_g_L"] * df["qe_mass_balance_mg_g"],
                df["c0_mg_L"], rtol=1e-12)

    def test_mass_balance_not_added_without_required_columns(self):
        iso = _pair3().with_mass_balance("isotherm", "CV")
        self.assertNotIn("qe_mass_balance_mg_g", iso.columns)


class TestExistingPairsUnaffected(unittest.TestCase):

    def test_registry_still_lists_pairs_1_and_2_only(self):
        ids = [sid for sid, _ in get_system_choices()]
        self.assertEqual(ids, ["c28_mb", "silversol_pb"])

    def test_pairs_1_and_2_still_predict(self):
        c28 = get_system("c28_mb").predict_point(c0=50.0, dosage=1.0, model_name="Sips")
        self.assertAlmostEqual(c28["Removal (%)"], 94.48, places=2)
        ag = get_system("silversol_pb").predict_point(c0=100.0, dosage=5.0)
        self.assertAlmostEqual(ag["Removal (%)"], 67.358, places=3)


if __name__ == "__main__":
    unittest.main()
