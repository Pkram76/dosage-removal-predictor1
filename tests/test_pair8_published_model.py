"""
Tests for Pair 8 - Reactive Blue 19 on pomegranate-residual activated carbon
(citation pending owner -- RSM-CCD published model).

Covers: the owner's files are unchanged, the pair is discovered correctly, the
published quadratic model (coded units, full 15-term set) reproduces the
paper's own reported R^2 and the independently-verified coefficients, mass
balance in the design-matrix table is internally consistent, and the model
behaves sensibly across the design space.
"""

import hashlib
import unittest

import numpy as np

from data.csv_pairs import discover_pairs, DATA_DIR
from models.published_bbd_model import build_published_model

PAIR8_DIR = DATA_DIR / "pomegranate_ac_rb19"

# SHA-256 of the owner's files exactly as supplied (19 Dec 2026).
ORIGINAL_SHA256 = {
    "01_rsm_design_matrix_31runs.csv": "0e0795fa56c3d9c66e3bb1b135cfb5e0afa5432d430c77baadc2bc3d205d8c67",
    "02_regression_coefficients_coded.csv": "f9752fc13ede5b8653af8e9d1676b144e30d0b8a657e93ef4421444b76866342",
    "03_anova.csv": "9bd99a3dea41cd999b60f23bc69cfa7fc8113ef61c4329a46adc928facb36656",
    "04_variables_levels_and_properties.csv": "d372689ba25819f9f3feb9eac0793119acd6d74bb94b926883ecca4a69616ee7",
    "05_optimum_and_validation.csv": "5b68c69561f02b3297ad379da9fe7320f871b24c6682c704d3a5e9901dd49e10",
}


def _pair8():
    return {p.pair_id: p for p in discover_pairs()}["pomegranate_ac_rb19"]


class TestPair8Data(unittest.TestCase):

    def test_owner_files_unchanged(self):
        for name, digest in ORIGINAL_SHA256.items():
            actual = hashlib.sha256((PAIR8_DIR / name).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"{name} has been modified")

    def test_discovered_as_pair_8(self):
        pairs = discover_pairs()
        self.assertEqual([p.pair_number for p in pairs], [3, 4, 5, 6, 7, 8, 9])
        pair = _pair8()
        self.assertEqual(pair.pollutants, {"RB19": "Reactive Blue 19"})
        self.assertEqual(pair.status, "published_model")

    def test_all_datasets_validate(self):
        self.assertEqual(_pair8().validate(), [])

    def test_design_matrix_has_31_rows_and_removal_in_range(self):
        df = _pair8().load_dataset("ccd_runs")
        self.assertEqual(len(df), 31)
        self.assertTrue(df["removal_pct"].between(0, 100).all())
        self.assertTrue(df["removal_pct_model"].between(0, 100).all())

    def test_mass_balance_matches_file_qe(self):
        df = _pair8().load_dataset("ccd_runs")
        qe_calc = df["c0_mg_L"] * (df["removal_pct"] / 100) / df["dose_g_L"]
        self.assertTrue(np.allclose(qe_calc, df["qe_mg_g"], atol=0.01))

    def test_regression_coefficients_file_is_reference_raw(self):
        pair = _pair8()
        self.assertEqual(pair.dataset_meta("regression_coefficients")["role"], "reference_raw")
        self.assertIn("significant_at_0.05", pair.raw_text("regression_coefficients"))


class TestPublishedCCDModel(unittest.TestCase):

    def setUp(self):
        self.pair = _pair8()
        self.model = build_published_model(self.pair)
        self.runs = self.pair.load_dataset("ccd_runs")

    def test_reproduces_papers_reported_r2(self):
        r2 = self.model.r2_against(self.runs, "removal_pct")
        self.assertAlmostEqual(r2, 0.9917, places=3)

    def test_center_point_equals_intercept_in_coded_units(self):
        center = self.model.center_values()
        pred = self.model.predict(**center)
        self.assertAlmostEqual(pred, self.pair.meta["published_model"]["coefficients"]["intercept"], places=6)

    def test_matches_independent_ols_refit_on_full_term_set(self):
        a = (self.runs["pH"] - 7.0) / 2.0
        b = (self.runs["dose_g_L"] - 1.25) / 0.25
        c = (self.runs["c0_mg_L"] - 300.0) / 100.0
        d = (self.runs["contact_time_min"] - 5.0) / 2.0
        y = self.runs["removal_pct"].to_numpy(dtype=float)
        X = np.column_stack([
            np.ones(len(y)), a, b, c, d,
            a * a, b * b, c * c, d * d,
            a * b, a * c, a * d, b * c, b * d, c * d,
        ])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        names = ["intercept", "A", "B", "C", "D", "A2", "B2", "C2", "D2",
                 "AB", "AC", "AD", "BC", "BD", "CD"]
        coeffs = self.pair.meta["published_model"]["coefficients"]
        for name, value in zip(names, beta):
            self.assertAlmostEqual(value, coeffs[name], delta=0.01, msg=f"term {name}")

    def test_matches_reported_optimum_prediction(self):
        pred = self.model.predict(A=11, B=1.025, C=100, D=6.8)
        self.assertAlmostEqual(pred, 98.1, delta=0.1)

    def test_default_dosage_sweep_stays_physical_at_center_conditions(self):
        center = self.model.center_values()
        grid = np.linspace(*self.model.range_of("B"), 50)
        preds = [self.model.predict(A=center["A"], B=b, C=center["C"], D=center["D"]) for b in grid]
        self.assertGreaterEqual(min(preds), 0.0)
        self.assertLessEqual(max(preds), 100.0)

    def test_bounded_overshoot_at_design_corners(self):
        # Like Pairs 6/7, this full-term model overshoots/undershoots at the extreme corners
        # of the design space (confirmed numerically: roughly 19.5 % to 124.2 % over the
        # coded cube [-2, 2]^4). The app caps display at [0, 100] and warns there.
        rng = np.random.default_rng(0)
        worst, best = 100.0, 0.0
        for _ in range(2000):
            a = rng.uniform(3, 11); b = rng.uniform(0.75, 1.75); c = rng.uniform(100, 500); d = rng.uniform(1, 9)
            v = self.model.predict(A=a, B=b, C=c, D=d)
            worst = min(worst, v)
            best = max(best, v)
        self.assertGreater(worst, -10.0)
        self.assertLess(best, 135.0)

    def test_missing_declared_term_raises(self):
        bad_pair = _pair8()
        bad_pair.meta = dict(bad_pair.meta)
        bad_spec = dict(bad_pair.meta["published_model"])
        bad_spec["coefficients"] = {k: v for k, v in bad_spec["coefficients"].items() if k != "D2"}
        bad_pair.meta["published_model"] = bad_spec
        with self.assertRaises(ValueError):
            build_published_model(bad_pair)


if __name__ == "__main__":
    unittest.main()
