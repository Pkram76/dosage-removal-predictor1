"""
Tests for Pair 9 - Ciprofloxacin on chemically activated bamboo biochar
(Wakejo et al., Adsorption Science & Technology 2022:2699530, RSM-CCD).

Covers: the owner's files are unchanged, the pair is discovered correctly, the
published quadratic model (coded units, reduced 9-term set) reproduces this
app's own independently-verified fit (not the paper's slightly-off reported
R^2/Adj.R^2 -- see pair.json's coefficient_source_note), reproduces the
paper's reported validation-optimum removal, mass balance in the CCD run
table is internally consistent, and the model behaves sensibly across the
design space.
"""

import hashlib
import unittest

import numpy as np

from data.csv_pairs import discover_pairs, DATA_DIR
from models.published_bbd_model import build_published_model

PAIR9_DIR = DATA_DIR / "bamboo_biochar_cip"

# SHA-256 of the owner's files exactly as supplied (26 Dec 2026).
ORIGINAL_SHA256 = {
    "01_ccd_design_runs.csv": "318b39a6c7d32268fb420178ee7dd908735f0ef04a0c31cedb8612afd01ae214",
    "02_factor_levels_and_conditions.csv": "7b338e648c3220fe1ec68cefad7c8bae880a0452caccb00fa491f953e85ce06d",
    "03_anova_and_model.csv": "92fffff3653748a64d342e2bfc440bc401574672fb9b0f10f85dd3daf80b3c45",
    "04_kinetics_isotherm_thermodynamics.csv": "a0a23e3967750e301959f3d10135d2005fe683073e821a2c2a20b40bd723e8e3",
    "05_screening_reusability_validation.csv": "fd999af7196d9672dc1bdd4363b63d71d395788a77457a16bb6a74cc4e439aea",
}


def _pair9():
    return {p.pair_id: p for p in discover_pairs()}["bamboo_biochar_cip"]


class TestPair9Data(unittest.TestCase):

    def test_owner_files_unchanged(self):
        for name, digest in ORIGINAL_SHA256.items():
            actual = hashlib.sha256((PAIR9_DIR / name).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"{name} has been modified")

    def test_discovered_as_pair_9(self):
        pairs = discover_pairs()
        self.assertEqual([p.pair_number for p in pairs], [3, 4, 5, 6, 7, 8, 9])
        pair = _pair9()
        self.assertEqual(pair.pollutants, {"CIP": "Ciprofloxacin"})
        self.assertEqual(pair.status, "published_model")

    def test_all_datasets_validate(self):
        self.assertEqual(_pair9().validate(), [])

    def test_ccd_runs_has_30_rows_and_correct_design_structure(self):
        df = _pair9().load_dataset("ccd_runs")
        self.assertEqual(len(df), 30)
        self.assertTrue(df["removal_pct"].between(0, 100).all())
        counts = df["design_point_type"].value_counts()
        self.assertEqual(counts.get("factorial"), 16)
        self.assertEqual(counts.get("axial(+/-alpha)"), 8)
        self.assertEqual(counts.get("center"), 6)

    def test_mass_balance_matches_file_qe(self):
        df = _pair9().load_dataset("ccd_runs")
        qe_calc = df["c0_mg_L"] * (df["removal_pct"] / 100) / df["dose_g_L"]
        self.assertTrue(np.allclose(qe_calc, df["qe_mg_g"], atol=0.01))

    def test_two_rows_flagged_as_residual_mismatch(self):
        # The paper's own reported per-run residual disagrees with this extraction's
        # independent recompute at exactly 2 of 30 rows (runs 2 and 7) -- flagged, not
        # silently reconciled.
        df = _pair9().load_dataset("ccd_runs")
        mismatches = df[df["residual_match_flag"] == "MISMATCH"]
        self.assertEqual(sorted(mismatches["run"].tolist()), [2, 7])

    def test_anova_and_model_file_is_reference_raw_and_readable(self):
        pair = _pair9()
        self.assertEqual(pair.dataset_meta("anova_and_model")["role"], "reference_raw")
        text = pair.raw_text("anova_and_model")
        self.assertIn("coded_model_Eq19", text)
        self.assertIn("does NOT reproduce", text)


class TestPublishedCCDModel(unittest.TestCase):

    def setUp(self):
        self.pair = _pair9()
        self.model = build_published_model(self.pair)
        self.runs = self.pair.load_dataset("ccd_runs")

    def test_reproduces_this_apps_own_verified_r2(self):
        # Deliberately NOT the paper's printed 0.9876/0.982 -- see pair.json's
        # coefficient_source_note: the paper's own ANOVA table has an internal gap (its
        # listed term sums-of-squares don't add to its own stated Model SS), and this app's
        # refit matches the extraction's independently "verified_in_this_extraction" figures.
        r2 = self.model.r2_against(self.runs, "removal_pct")
        self.assertAlmostEqual(r2, 0.9904, places=3)

    def test_center_point_equals_intercept_in_coded_units(self):
        center = self.model.center_values()
        pred = self.model.predict(**center)
        self.assertAlmostEqual(pred, self.pair.meta["published_model"]["coefficients"]["intercept"], places=6)

    def test_matches_independent_ols_refit_on_reduced_term_set(self):
        # Same reduced 9-term set as the paper's Eq. 19, refit by OLS directly on this pair's
        # own already-coded A_coded..D_coded columns (independent of the coding dict / this
        # module's own conversion logic).
        a, b, c, d = (self.runs[col] for col in ("A_coded", "B_coded", "C_coded", "D_coded"))
        y = self.runs["removal_pct"].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(y)), a, b, c, d, a * b, b * d, c * d, b * b, c * c])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        names = ["intercept", "A", "B", "C", "D", "AB", "BD", "CD", "B2", "C2"]
        coeffs = self.pair.meta["published_model"]["coefficients"]
        for name, value in zip(names, beta):
            self.assertAlmostEqual(value, coeffs[name], delta=0.01, msg=f"term {name}")

    def test_coding_is_verified_against_data_not_the_factor_table(self):
        # 02_factor_levels_and_conditions.csv literally prints D's centre as 30.0 min, but
        # every centre-point run in the CCD table reports D=32.5 at D_coded=0.0 -- confirm the
        # pair.json coding uses the verified 32.5, not the table's inconsistent 30.0.
        coding = self.pair.meta["published_model"]["coding"]
        self.assertAlmostEqual(coding["D"]["center"], 32.5)
        self.assertAlmostEqual(coding["B"]["half"], 0.25)

    def test_matches_reported_optimum_prediction(self):
        # Paper's RSM-optimised validation point: pH 7.5, dose 0.5 g/L, C0 20 mg/L,
        # time 46.257 min -> predicted removal 96.02 % (desirability 0.971).
        pred = self.model.predict(A=20, B=0.5, C=7.5, D=46.257)
        self.assertAlmostEqual(pred, 96.02, delta=0.1)

    def test_matches_one_factor_checks(self):
        # file 05's one-factor study at pH 7.5, dose 0.5 g/L, t = 46.25 min.
        pred10 = self.model.predict(A=10, B=0.5, C=7.5, D=46.25)
        pred40 = self.model.predict(A=40, B=0.5, C=7.5, D=46.25)
        self.assertAlmostEqual(pred40, 75.52, delta=0.1)
        # C0=10 is reported as a flat 100 % (likely itself a capped/saturated experimental
        # reading); the model's own uncapped prediction runs slightly over 100 %, same
        # harmless overshoot pattern as the other published-model pairs.
        self.assertGreater(pred10, 100.0)

    def test_default_dosage_sweep_stays_physical_at_center_conditions(self):
        center = self.model.center_values()
        grid = np.linspace(*self.model.range_of("B"), 50)
        preds = [self.model.predict(A=center["A"], B=b, C=center["C"], D=center["D"]) for b in grid]
        self.assertGreaterEqual(min(preds), 0.0)
        self.assertLessEqual(max(preds), 100.0)

    def test_bounded_overshoot_at_design_corners(self):
        # Confirmed numerically: roughly -15 % to +116 % over the coded cube [-2, 2]^4.
        rng = np.random.default_rng(0)
        worst, best = 100.0, 0.0
        for _ in range(2000):
            a = rng.uniform(10, 50); b = rng.uniform(0.25, 1.25); c = rng.uniform(3, 12); d = rng.uniform(5, 60)
            v = self.model.predict(A=a, B=b, C=c, D=d)
            worst = min(worst, v)
            best = max(best, v)
        self.assertGreater(worst, -40.0)
        self.assertLess(best, 140.0)

    def test_missing_declared_term_raises(self):
        bad_pair = _pair9()
        bad_pair.meta = dict(bad_pair.meta)
        bad_spec = dict(bad_pair.meta["published_model"])
        bad_spec["coefficients"] = {k: v for k, v in bad_spec["coefficients"].items() if k != "C2"}
        bad_pair.meta["published_model"] = bad_spec
        with self.assertRaises(ValueError):
            build_published_model(bad_pair)


if __name__ == "__main__":
    unittest.main()
