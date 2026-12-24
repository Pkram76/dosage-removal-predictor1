"""
Tests for the guided CSV-upload feature (Dec 2026 "guided upload" idea).

Covers the pure (no-Streamlit) logic: column-mapping guesses, validation checks
(including the mass-balance cross-check the owner specifically asked for), and
that a pair.json built by the tool actually loads through the real
data/csv_pairs.py pipeline -- i.e. the guided upload produces a genuinely valid
data-only pair, not just something that looks right.
"""

import json
import shutil
import unittest

import pandas as pd

from data.csv_pairs import DATA_DIR, DatasetPair, discover_pairs
from ui.guided_upload_view import (
    _guess_mapping,
    _slugify,
    _run_checks,
    _build_pair_json,
)


class TestGuessMapping(unittest.TestCase):

    def test_guesses_common_headers(self):
        self.assertEqual(_guess_mapping("Removal (%)"), "removal_pct")
        self.assertEqual(_guess_mapping("Adsorbent dose (g/L)"), "dose_g_L")
        self.assertEqual(_guess_mapping("Initial Conc (mg/L)"), "c0_mg_L")
        self.assertEqual(_guess_mapping("qe (mg/g)"), "qe_mg_g")
        self.assertEqual(_guess_mapping("Contact Time (min)"), "contact_time_min")
        self.assertEqual(_guess_mapping("pH"), "pH")

    def test_unknown_header_guesses_nothing(self):
        self.assertIsNone(_guess_mapping("Sample ID"))


class TestSlugify(unittest.TestCase):

    def test_basic(self):
        self.assertEqual(_slugify("Banana Peel Biochar_MB"), "banana_peel_biochar_mb")

    def test_empty_falls_back(self):
        self.assertEqual(_slugify("   "), "new_pair")


class TestRunChecks(unittest.TestCase):

    def test_clean_data_passes(self):
        df = pd.DataFrame({
            "Dose (g/L)": [0.5, 1.0, 1.5, 2.0],
            "C0 (mg/L)": [100, 100, 100, 100],
            "Removal (%)": [40.0, 60.0, 75.0, 85.0],
            "qe (mg/g)": [80.0, 60.0, 50.0, 42.5],
        })
        mapping = {
            "Dose (g/L)": "dose_g_L",
            "C0 (mg/L)": "c0_mg_L",
            "Removal (%)": "removal_pct",
            "qe (mg/g)": "qe_mg_g",
        }
        results = _run_checks(df, mapping, tolerance_pct=15.0)
        levels = [r.level for r in results]
        self.assertNotIn("fail", levels)
        self.assertTrue(any("Mass balance" in r.message and r.level == "ok" for r in results))

    def test_missing_required_columns_fails(self):
        df = pd.DataFrame({"Something": [1, 2, 3]})
        results = _run_checks(df, {}, tolerance_pct=15.0)
        self.assertTrue(any(r.level == "fail" and "Removal" in r.message for r in results))
        self.assertTrue(any(r.level == "fail" and "dosage" in r.message for r in results))

    def test_removal_out_of_range_fails(self):
        df = pd.DataFrame({
            "Dose (g/L)": [0.5, 1.0],
            "Removal (%)": [40.0, 140.0],
        })
        mapping = {"Dose (g/L)": "dose_g_L", "Removal (%)": "removal_pct"}
        results = _run_checks(df, mapping, tolerance_pct=15.0)
        self.assertTrue(any(r.level == "fail" and "0-100" in r.message for r in results))

    def test_mass_balance_discrepancy_is_flagged(self):
        # qe_mg_g deliberately wrong (should be ~80, 60, 50, 42.5 like the clean case).
        df = pd.DataFrame({
            "Dose (g/L)": [0.5, 1.0, 1.5, 2.0],
            "C0 (mg/L)": [100, 100, 100, 100],
            "Removal (%)": [40.0, 60.0, 75.0, 85.0],
            "qe (mg/g)": [10.0, 10.0, 10.0, 10.0],
        })
        mapping = {
            "Dose (g/L)": "dose_g_L", "C0 (mg/L)": "c0_mg_L",
            "Removal (%)": "removal_pct", "qe (mg/g)": "qe_mg_g",
        }
        results = _run_checks(df, mapping, tolerance_pct=15.0)
        self.assertTrue(any(r.level == "warn" and "Mass balance" in r.message for r in results))

    def test_non_numeric_column_fails(self):
        df = pd.DataFrame({
            "Dose (g/L)": [0.5, "oops", 1.5],
            "Removal (%)": [40.0, 60.0, 75.0],
        })
        mapping = {"Dose (g/L)": "dose_g_L", "Removal (%)": "removal_pct"}
        results = _run_checks(df, mapping, tolerance_pct=15.0)
        self.assertTrue(any(r.level == "fail" and "not numeric" in r.message for r in results))


class TestBuildPairJsonIntegratesWithRealLoader(unittest.TestCase):
    """The most important test: a pair.json built by the guided-upload tool must
    actually load through the real data/csv_pairs.py pipeline, with no special-casing."""

    def setUp(self):
        self.pair_id = "zzz_test_guided_upload_pair"
        self.folder = DATA_DIR / self.pair_id
        if self.folder.exists():
            shutil.rmtree(self.folder)
        self.folder.mkdir()
        self.addCleanup(lambda: shutil.rmtree(self.folder, ignore_errors=True))

        df = pd.DataFrame({
            "Dose (g/L)": [0.5, 1.0, 1.5, 2.0],
            "C0 (mg/L)": [100, 100, 100, 100],
            "Removal (%)": [40.0, 60.0, 75.0, 85.0],
            "qe (mg/g)": [80.0, 60.0, 50.0, 42.5],
        })
        df.to_csv(self.folder / "01_data.csv", index=False)

        mapping = {
            "Dose (g/L)": "dose_g_L", "C0 (mg/L)": "c0_mg_L",
            "Removal (%)": "removal_pct", "qe (mg/g)": "qe_mg_g",
        }
        pair_json = _build_pair_json(
            pair_id=self.pair_id, pair_number=999, display_name="Test Pair (guided upload)",
            adsorbent="Test adsorbent", citation=None, pollutant_code="TP",
            pollutant_name="Test Pollutant", has_pollutant_col=False,
            primary_filename="01_data.csv", mapping=mapping, reference_files=[],
        )
        (self.folder / "pair.json").write_text(json.dumps(pair_json, indent=2), encoding="utf-8")

    def test_discovered_and_valid(self):
        pairs = {p.pair_id: p for p in discover_pairs()}
        self.assertIn(self.pair_id, pairs)
        pair = pairs[self.pair_id]
        self.assertEqual(pair.status, "data_only")
        self.assertEqual(pair.validate(), [])

    def test_loaded_dataframe_has_standard_columns_and_right_values(self):
        pairs = {p.pair_id: p for p in discover_pairs()}
        pair = pairs[self.pair_id]
        df = pair.load_dataset("primary")
        self.assertEqual(sorted(df.columns), sorted(["pollutant", "dose_g_L", "c0_mg_L", "removal_pct", "qe_mg_g", "qe_source"]))
        self.assertEqual(df["pollutant"].unique().tolist(), ["TP"])
        self.assertAlmostEqual(df["removal_pct"].iloc[0], 40.0)


if __name__ == "__main__":
    unittest.main()
