"""
Tests for the two-factor sensitivity contour (ui/published_model_view._contour_figure),
added for Pairs 6 and 7 alongside the cross-pair overview page.
"""

import unittest

import numpy as np

from data.csv_pairs import discover_pairs
from models.published_bbd_model import build_published_model
from ui.published_model_view import _contour_figure


class TestContourSensitivity(unittest.TestCase):

    def _pair(self, pair_id):
        return {p.pair_id: p for p in discover_pairs()}[pair_id]

    def _check_pair(self, pair_id):
        pair = self._pair(pair_id)
        model = build_published_model(pair)
        center = model.center_values()
        codes = list(model.factors.keys())
        x, y = codes[0], codes[1]
        fixed = {c: center[c] for c in codes if c not in (x, y)}
        fig = _contour_figure(model, x, y, fixed, center, n=15)

        contour_trace = fig.data[0]
        z = np.array(contour_trace.z)
        self.assertEqual(z.shape, (15, 15))
        self.assertFalse(np.isnan(z).any())

        # at the grid point nearest the design centre, the contour should match a direct
        # model.predict() call at the same point almost exactly
        xs, ys = np.array(contour_trace.x), np.array(contour_trace.y)
        i = int(np.argmin(np.abs(xs - center[x])))
        j = int(np.argmin(np.abs(ys - center[y])))
        direct = model.predict(**{**fixed, x: xs[i], y: ys[j]})
        self.assertAlmostEqual(z[j, i], direct, places=6)

        marker_trace = fig.data[1]
        self.assertEqual(marker_trace.mode, "markers")
        self.assertAlmostEqual(float(marker_trace.x[0]), center[x], places=6)
        self.assertAlmostEqual(float(marker_trace.y[0]), center[y], places=6)

    def test_pair6_contour(self):
        self._check_pair("breadfruit_biochar_cr")

    def test_pair7_contour(self):
        self._check_pair("fe_ac_acid_red14")

    def test_pair8_contour(self):
        self._check_pair("pomegranate_ac_rb19")

    def test_pair9_contour(self):
        self._check_pair("bamboo_biochar_cip")


if __name__ == "__main__":
    unittest.main()
