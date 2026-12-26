"""
Tests for the cross-pair overview page (ui/overview_view.py).

This page only summarises numbers each pair/system already computes about
itself, so the tests check it finds every pair, reports "no model" honestly
for the data-only pairs, and never silently drops a pair as more are added.
"""

import unittest

from ui.overview_view import _collect_summaries


class TestOverviewSummaries(unittest.TestCase):

    def setUp(self):
        self.df = _collect_summaries()

    def test_all_pairs_present_in_order(self):
        self.assertEqual(list(self.df["number"]), [1, 2, 3, 4, 5, 6, 7, 8, 9])

    def test_data_only_pairs_report_no_model(self):
        row3 = self.df[self.df["number"] == 3].iloc[0]
        row5 = self.df[self.df["number"] == 5].iloc[0]
        self.assertTrue(row3["fit_quality"] is None or row3["fit_quality"] != row3["fit_quality"])  # NaN
        self.assertTrue(row5["fit_quality"] is None or row5["fit_quality"] != row5["fit_quality"])
        self.assertIn("no prediction model", row3["fit_quality_label"].lower())

    def test_modeled_pairs_report_a_fit_quality_number(self):
        for number in (1, 2, 4, 6, 7, 8, 9):
            row = self.df[self.df["number"] == number].iloc[0]
            self.assertIsNotNone(row["fit_quality"])
            self.assertGreater(row["fit_quality"], 0.9)

    def test_every_row_has_a_valid_sidebar_select_key(self):
        self.assertEqual(
            sorted(self.df["select_key"]),
            sorted([
                "c28_mb", "silversol_pb",
                "dataset:oak_cupule_cv_nbb", "dataset:rumex_abyssinicus_mo",
                "dataset:forsterite_ebd", "dataset:breadfruit_biochar_cr",
                "dataset:fe_ac_acid_red14", "dataset:pomegranate_ac_rb19",
                "dataset:bamboo_biochar_cip",
            ]),
        )

    def test_best_removal_percentages_are_physically_sane(self):
        for v in self.df["best_removal_pct"].dropna():
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 100.5)  # a hair over 100 tolerated for Pair 4/6-style overshoot rows


if __name__ == "__main__":
    unittest.main()
