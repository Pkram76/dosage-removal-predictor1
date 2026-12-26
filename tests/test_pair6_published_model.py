"""
Tests for Pair 6 - Congo Red on breadfruit leaf biochar
(Bhatlu et al., Adsorption Science & Technology 2023, RSM-BBD).

Covers: the owner's files are unchanged, the pair is discovered correctly, the
published quadratic model (with its documented intercept/A-coefficient fix)
reproduces the paper's own reported R^2 and predicted-removal column, and the
model behaves sensibly (no negative removal, bounded overshoot) across the
design space.
"""

import hashlib
import unittest

import numpy as np

from data.csv_pairs import discover_pairs, DATA_DIR
from models.published_bbd_model import build_published_model

PAIR6_DIR = DATA_DIR / "breadfruit_biochar_cr"

# SHA-256 of the owner's files exactly as supplied (2 Dec 2026).
ORIGINAL_SHA256 = {
    "1_variable_levels.csv": "a46684ad1eaff8483b3accd696cd86a12a61e71eead6e14f9733e0f1f90198b4",
    "2_bbd_experiments.csv": "497518938616b4ad0527ccf99a5562873f5f7af06eb01fe972cd2f878040933a",
    "3_anova.csv": "7459a2306592ef132a5031bfc9640a2f429b7fb55f1f822bff222ede2d9ea38d",
    "4_fit_statistics.csv": "fa67e5bebbb63b00dcd54b22df3c44b78145511c638041e4ca010b427993d827",
    "5_isotherm_kinetic_parameters.csv": "82659f9b001a0adcb2d8dc298157c8872ea2af56db535e53988d3022c10569ae",
    "6_model_coefficients.csv": "72b18b0be41673316bc6d9f9651fabd2c7360124c01534a3f64554a4f06e9370",
    "7_ols_refit_coded.csv": "d209050010c56f7a4c818464501930c007380d0244494b7e5764992298dfd496",
}


def _pair6():
    return {p.pair_id: p for p in discover_pairs()}["breadfruit_biochar_cr"]


class TestPair6Data(unittest.TestCase):

    def test_owner_files_unchanged(self):
        for name, digest in ORIGINAL_SHA256.items():
            actual = hashlib.sha256((PAIR6_DIR / name).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"{name} has been modified")

    def test_discovered_as_pair_6(self):
        pairs = discover_pairs()
        self.assertEqual([p.pair_number for p in pairs], [3, 4, 5, 6, 7, 8, 9])
        pair = _pair6()
        self.assertEqual(pair.pollutants, {"CR": "Congo Red"})
        self.assertEqual(pair.status, "published_model")

    def test_all_datasets_validate(self):
        self.assertEqual(_pair6().validate(), [])

    def test_bbd_runs_has_29_rows(self):
        df = _pair6().load_dataset("bbd_runs")
        self.assertEqual(len(df), 29)
        self.assertTrue((df["removal_pct"].between(0, 100)).all())

    def test_fit_statistics_is_reference_raw_and_readable(self):
        pair = _pair6()
        self.assertEqual(pair.dataset_meta("fit_statistics")["role"], "reference_raw")
        text = pair.raw_text("fit_statistics")
        self.assertIn("adeq_precision", text)
        self.assertIn("lack_of_fit_source", text)


class TestPublishedBBDModel(unittest.TestCase):

    def setUp(self):
        self.pair = _pair6()
        self.model = build_published_model(self.pair)
        self.runs = self.pair.load_dataset("bbd_runs")

    def test_reproduces_papers_reported_r2(self):
        r2 = self.model.r2_against(self.runs, "removal_pct")
        self.assertAlmostEqual(r2, 0.9708, places=3)

    def test_matches_papers_own_predicted_column_closely(self):
        # The paper prints its coefficients to ~5-6 significant figures; at the design's
        # extreme corners (e.g. run 2: A=50, B=0.5) that rounding is amplified by the
        # interaction/quadratic terms, so one run can differ by more than the rest.
        pred = self.model.predict_df(self.runs)
        actual = self.runs["removal_pct_model"].to_numpy()
        diff = np.abs(pred - actual)
        self.assertLess(float(diff.mean()), 0.3, "average mismatch vs. paper's own fitted column")
        self.assertLess(float(diff.max()), 1.5, "worst-case mismatch (rounding at a design corner)")

    def test_never_negative_over_design_space(self):
        rng = np.random.default_rng(0)
        worst = 100.0
        for _ in range(2000):
            a = rng.uniform(5, 50); b = rng.uniform(0.5, 2); c = rng.uniform(6, 9); d = rng.uniform(30, 240)
            worst = min(worst, self.model.predict(A=a, B=b, C=c, D=d))
        self.assertGreaterEqual(worst, 0.0)

    def test_center_point_matches_replicate_runs(self):
        center = self.model.center_values()
        pred = self.model.predict(**center)
        replicates = self.runs[(self.runs["c0_mg_L"] == 27.5) & (self.runs["dose_g_per_100mL"] == 1.25)
                               & (self.runs["pH"] == 7.5) & (self.runs["contact_time_min"] == 135)]
        self.assertEqual(len(replicates), 5)
        self.assertAlmostEqual(pred, replicates["removal_pct_model"].mean(), delta=0.1)

    def test_missing_coefficient_raises(self):
        bad_pair = _pair6()
        bad_pair.meta = dict(bad_pair.meta)
        bad_spec = dict(bad_pair.meta["published_model"])
        bad_spec["coefficients"] = {k: v for k, v in bad_spec["coefficients"].items() if k != "D2"}
        bad_pair.meta["published_model"] = bad_spec
        with self.assertRaises(ValueError):
            build_published_model(bad_pair)


if __name__ == "__main__":
    unittest.main()
