"""
Tests for Pair 7 - Acid Red 14 on iron-modified activated carbon
(Barjasteh-Askari et al., Heliyon 2021, e07191, RSM-CCD).

Covers: the owner's files are unchanged, the pair is discovered correctly, the
published quadratic model (coded units, reduced term set) reproduces the
paper's own reported R^2 and the independently-verified coefficients, mass
balance in the CCD run table is internally consistent, and the model behaves
sensibly across the design space.
"""

import hashlib
import unittest

import numpy as np

from data.csv_pairs import discover_pairs, DATA_DIR
from models.published_bbd_model import build_published_model

PAIR7_DIR = DATA_DIR / "fe_ac_acid_red14"

# SHA-256 of the owner's files exactly as supplied (11 Dec 2026).
ORIGINAL_SHA256 = {
    "01_ccd_experimental_design_runs.csv": "0f26d0b7376792bc233d21c8a3da2257b7a6c550efef3d9b200af962c6bf9535",
    "02_rsm_quadratic_model.csv": "bc59c41d21fd9b20c903d8b52ac33f0226d0bce2ba2af83f7311d15a05b56e9b",
    "03_kinetic_isotherm_parameters.csv": "1252844a0285a8f57c64de8286a646a9f3c2134d38487ab9767ceb757b19faa3",
    "04_thermodynamic_parameters.csv": "5755b4b0e6b91998aecceb55ca94161dcff0348013bb991fafe9981756c1e037",
    "05_adsorbent_characterization.csv": "bc993370d3c49892f88f0b14561717462005e54b6e7d463bf1a6f719932d5fd5",
}


def _pair7():
    return {p.pair_id: p for p in discover_pairs()}["fe_ac_acid_red14"]


class TestPair7Data(unittest.TestCase):

    def test_owner_files_unchanged(self):
        for name, digest in ORIGINAL_SHA256.items():
            actual = hashlib.sha256((PAIR7_DIR / name).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"{name} has been modified")

    def test_discovered_as_pair_7(self):
        pairs = discover_pairs()
        self.assertEqual([p.pair_number for p in pairs], [3, 4, 5, 6, 7, 8, 9])
        pair = _pair7()
        self.assertEqual(pair.pollutants, {"AR14": "Acid Red 14"})
        self.assertEqual(pair.status, "published_model")

    def test_all_datasets_validate(self):
        self.assertEqual(_pair7().validate(), [])

    def test_ccd_runs_has_30_rows_and_correct_design_structure(self):
        df = _pair7().load_dataset("ccd_runs")
        self.assertEqual(len(df), 30)
        self.assertTrue((df["removal_pct"].between(0, 100)).all())
        counts = df["design_point_type"].value_counts()
        self.assertEqual(counts.get("factorial"), 16)
        self.assertEqual(counts.get("axial"), 8)
        self.assertEqual(counts.get("center"), 6)

    def test_mass_balance_matches_file_ce_qe(self):
        df = _pair7().load_dataset("ccd_runs")
        ce_calc = df["c0_mg_L"] * (1 - df["removal_pct"] / 100)
        qe_calc = df["c0_mg_L"] * (df["removal_pct"] / 100) / df["dose_g_L"]
        self.assertTrue(np.allclose(ce_calc, df["ce_file_mg_L"], atol=0.01))
        self.assertTrue(np.allclose(qe_calc, df["qe_mg_g"], atol=0.01))

    def test_rsm_model_is_reference_raw_and_readable(self):
        pair = _pair7()
        self.assertEqual(pair.dataset_meta("rsm_model")["role"], "reference_raw")
        text = pair.raw_text("rsm_model")
        self.assertIn("dropped_from_reduced_model", text)
        self.assertIn("verification_by_extractor", text)


class TestPublishedCCDModel(unittest.TestCase):

    def setUp(self):
        self.pair = _pair7()
        self.model = build_published_model(self.pair)
        self.runs = self.pair.load_dataset("ccd_runs")

    def test_reproduces_papers_reported_r2(self):
        r2 = self.model.r2_against(self.runs, "removal_pct")
        self.assertAlmostEqual(r2, 0.969, places=2)

    def test_center_point_equals_intercept_in_coded_units(self):
        center = self.model.center_values()
        pred = self.model.predict(**center)
        # At the design centre every coded factor is 0, so only the intercept survives.
        self.assertAlmostEqual(pred, self.pair.meta["published_model"]["coefficients"]["intercept"], places=6)

    def test_matches_independent_ols_refit_on_reduced_term_set(self):
        # Same reduced term set as the paper's Eq. 4, refit by OLS on this pair's own 30 runs,
        # independent of the coefficients this module evaluates.
        a = (self.runs["c0_mg_L"] - 85) / 32.5
        b = (self.runs["pH"] - 6.5) / 1.75
        c = (self.runs["dose_g_L"] - 0.2) / 0.05
        d = (self.runs["contact_time_min"] - 32.5) / 13.75
        y = self.runs["removal_pct"].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(y)), a, b, c, d, a * c, a * d, b * c, b * b, c * c, d * d])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        names = ["intercept", "A", "B", "C", "D", "AC", "AD", "BC", "B2", "C2", "D2"]
        coeffs = self.pair.meta["published_model"]["coefficients"]
        for name, value in zip(names, beta):
            self.assertAlmostEqual(value, coeffs[name], delta=0.01, msg=f"term {name}")

    def test_bounded_overshoot_at_design_corners(self):
        # Unlike Pair 6's full model, this reduced coded-units model does dip below 0 % and
        # above 100 % at the extreme corners of the design space (confirmed numerically: as
        # low as about -49 % at A=150, B=10, C=0.1, D=5). The app caps display at [0, 100] and
        # warns there, mirroring how Pair 4/6's >100 % overshoot is handled. This test only
        # checks the overshoot stays within a sane bound, not that it is absent.
        rng = np.random.default_rng(0)
        worst, best = 100.0, 0.0
        for _ in range(2000):
            a = rng.uniform(20, 150); b = rng.uniform(3, 10); c = rng.uniform(0.1, 0.3); d = rng.uniform(5, 60)
            v = self.model.predict(A=a, B=b, C=c, D=d)
            worst = min(worst, v)
            best = max(best, v)
        self.assertGreater(worst, -60.0)
        self.assertLess(best, 130.0)

    def test_default_dosage_sweep_stays_physical_at_center_conditions(self):
        # The default, most-used slice (dosage varying, other 3 factors at the design centre)
        # should stay within [0, 100] -- the overshoot only shows up at extreme corners.
        center = self.model.center_values()
        grid = np.linspace(*self.model.range_of("C"), 50)
        preds = [self.model.predict(A=center["A"], B=center["B"], C=c, D=center["D"]) for c in grid]
        self.assertGreaterEqual(min(preds), 0.0)
        self.assertLessEqual(max(preds), 100.0)

    def test_missing_declared_term_raises(self):
        bad_pair = _pair7()
        bad_pair.meta = dict(bad_pair.meta)
        bad_spec = dict(bad_pair.meta["published_model"])
        bad_spec["coefficients"] = {k: v for k, v in bad_spec["coefficients"].items() if k != "D2"}
        bad_pair.meta["published_model"] = bad_spec
        with self.assertRaises(ValueError):
            build_published_model(bad_pair)


if __name__ == "__main__":
    unittest.main()
