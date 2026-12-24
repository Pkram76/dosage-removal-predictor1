"""
Tests for the "more isotherms" feature (Dec 2026 queued idea): Temkin and
Redlich-Peterson added as extra candidate isotherms for Pair 1 (C28 - Methylene
Blue), plus infrastructure in models/published_isotherms.py so Pair 5 (Forsterite
- Evans Blue) can show a Redlich-Peterson curve once the owner supplies the
paper's reported constants (not added yet -- no constants to put there).
"""

import unittest

import numpy as np

from models.isotherms import temkin, redlich_peterson
from models.c28_system import C28MethyleneBlueSystem
from models.published_isotherms import evaluate as published_evaluate
from data.csv_pairs import discover_pairs


class TestIsothermFormulas(unittest.TestCase):

    def test_temkin_matches_closed_form(self):
        ce = np.array([1.0, 10.0, 100.0])
        a, b = 0.4, 20.0
        expected = b * np.log(a * ce)
        np.testing.assert_allclose(temkin(ce, a, b), expected)

    def test_temkin_undefined_when_a_ce_nonpositive(self):
        self.assertTrue(np.isnan(temkin(np.array([0.0]), 0.4, 20.0))[0])

    def test_redlich_peterson_matches_closed_form(self):
        ce = np.array([1.0, 10.0, 100.0])
        a, b, beta = 20.0, 0.1, 0.8
        expected = a * ce / (1.0 + b * ce ** beta)
        np.testing.assert_allclose(redlich_peterson(ce, a, b, beta), expected)

    def test_redlich_peterson_reduces_to_langmuir_at_beta_1(self):
        # qe = A*Ce / (1 + B*Ce) is the Langmuir form with Qmax*KL = A, KL = B.
        ce = np.linspace(1, 300, 20)
        a, b = 50.0, 0.2
        rp = redlich_peterson(ce, a, b, 1.0)
        langmuir_equiv = (a / b) * b * ce / (1.0 + b * ce)  # Qmax=A/B, KL=B
        np.testing.assert_allclose(rp, langmuir_equiv, rtol=1e-10)


class TestC28ExtraCandidates(unittest.TestCase):

    def setUp(self):
        self.system = C28MethyleneBlueSystem()

    def test_extra_candidates_not_in_supported_models(self):
        # Sips stays the active/prediction model; Temkin & Redlich-Peterson are
        # comparison-only and must not appear in the prediction dropdown's list.
        self.assertEqual(self.system.supported_models, ["Langmuir", "Freundlich", "Sips"])

    def test_fits_both_extra_candidates_with_good_r2(self):
        results = self.system.fit_extra_candidates()
        self.assertEqual(set(results.keys()), {"Temkin", "Redlich-Peterson"})
        for name, data in results.items():
            self.assertGreater(data["R_squared"], 0.9, msg=f"{name} fit R² too low")
            self.assertEqual(len(data["parameters"]), len(data["names"]))

    def test_fit_is_deterministic_across_calls(self):
        r1 = self.system.fit_extra_candidates()
        r2 = self.system.fit_extra_candidates()
        for name in r1:
            np.testing.assert_allclose(r1[name]["parameters"], r2[name]["parameters"])

    def test_predict_point_still_only_accepts_the_three_core_models(self):
        with self.assertRaises(ValueError):
            self.system.predict_point(c0=50.0, dosage=1.0, model_name="Temkin")


class TestPublishedRedlichPetersonInfrastructure(unittest.TestCase):

    def test_evaluate_dispatches_redlich_peterson_form(self):
        model = {"form": "redlich_peterson", "params": {"A": 20.0, "B": 0.1, "beta": 0.8}}
        ce = np.array([1.0, 50.0, 200.0])
        expected = redlich_peterson(ce, 20.0, 0.1, 0.8)
        np.testing.assert_allclose(published_evaluate(model, ce), expected)

    def test_pair5_has_no_fabricated_redlich_peterson_entry_yet(self):
        # Pair 5's isotherm_models come straight from the owner's extraction of the
        # paper's Table 2. No Redlich-Peterson constants have been supplied, so none
        # should be invented here -- only Langmuir/Freundlich/Temkin, as before.
        pairs = {p.pair_id: p for p in discover_pairs()}
        forms = {m["form"] for m in pairs["forsterite_ebd"].meta.get("isotherm_models", [])}
        self.assertEqual(forms, {"langmuir", "freundlich", "temkin"})


if __name__ == "__main__":
    unittest.main()
