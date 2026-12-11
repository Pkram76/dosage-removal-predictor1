"""
Published 4-factor quadratic response-surface model, evaluated as reported.

Used for any pair whose paper gives a real, validated quadratic model relating
removal % to four factors (A, B, C, D) -- regardless of which experimental
design produced it (Box-Behnken for Pair 6; Central Composite Design for
Pair 7; the underlying quadratic-response-surface math is identical either
way):

    R = b0 + bA*A + bB*B + bC*C + bD*D
        + bAB*A*B + bAC*A*C + bAD*A*D + bBC*B*C + bBD*B*D + bCD*C*D
        + bAA*A^2 + bBB*B^2 + bCC*C^2 + bDD*D^2

Nothing is fitted by this app: the coefficients in pair.json ("published_model")
are the paper's own. Two things can vary per pair, both declared in pair.json:

  * A REDUCED term set. Not every pair's paper uses all 14 possible terms
    (Pair 7's reduced model omits A2, AB, BD and CD). `coefficients` simply
    omits the dropped terms; `predict()` sums only the terms present.
    `pair.json` may also set an explicit "terms" list -- the set of terms
    `build_published_model` requires to be present in `coefficients` -- so a
    pair that MUST have all 14 (Pair 6) still fails loudly if one goes
    missing, the same as before this module supported reduced models.

  * CODED units. Pair 6's equation is evaluated in actual (uncoded) units.
    Pair 7's paper equation is in coded units (each factor standardised as
    (value - center) / half_range). Declaring a "coding" dict in pair.json
    (per factor: {"center", "half"}) makes `predict()` code its inputs
    before evaluating the monomials; omitting it (as Pair 6 does) evaluates
    in actual units exactly as before.

This module only evaluates the equation and reports how well it reproduces
the pair's own measured data, exactly as models/published_isotherms.py does
for Pair 5's isotherm curves.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

_TERMS = ("intercept", "A", "B", "C", "D", "AB", "AC", "AD", "BC", "BD", "CD", "A2", "B2", "C2", "D2")


def _term_value(term: str, A: float, B: float, C: float, D: float) -> float:
    return {
        "intercept": 1.0,
        "A": A, "B": B, "C": C, "D": D,
        "AB": A * B, "AC": A * C, "AD": A * D, "BC": B * C, "BD": B * D, "CD": C * D,
        "A2": A * A, "B2": B * B, "C2": C * C, "D2": D * D,
    }[term]


@dataclass
class PublishedBBDModel:
    """A published quadratic response-surface model in 4 factors (A, B, C, D)."""

    coefficients: Dict[str, float]
    factors: Dict[str, Dict]          # factor code -> {"column", "label", "low", "center", "high", ...}
    principal_factor: str             # factor code treated as the interactive slider (always dosage)
    coding: Optional[Dict[str, Dict]] = field(default=None)   # factor code -> {"center", "half"}, or None = actual units

    def _coded(self, code: str, value: float) -> float:
        if not self.coding:
            return value
        c = self.coding[code]
        return (value - c["center"]) / c["half"]

    def predict(self, **values: float) -> float:
        """Predict removal % at given factor values (actual units), keyed by factor code (A, B, C, D)."""
        A = self._coded("A", values["A"]); B = self._coded("B", values["B"])
        C = self._coded("C", values["C"]); D = self._coded("D", values["D"])
        return sum(coef * _term_value(term, A, B, C, D) for term, coef in self.coefficients.items())

    def predict_df(self, df) -> np.ndarray:
        """Vectorised prediction for a dataframe holding every factor's standard column (actual units)."""
        cols = {code: df[spec["column"]].to_numpy(dtype=float) for code, spec in self.factors.items()}
        return np.array([self.predict(**{code: cols[code][i] for code in cols}) for i in range(len(df))])

    def center_values(self) -> Dict[str, float]:
        return {code: float(spec["center"]) for code, spec in self.factors.items()}

    def range_of(self, factor: str):
        spec = self.factors[factor]
        return float(spec["low"]), float(spec["high"])

    def r2_against(self, df, y_col: str = "removal_pct") -> float:
        """R^2 of the published equation against a dataframe's own measured column."""
        y = df[y_col].to_numpy(dtype=float)
        pred = self.predict_df(df)
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1 - ss_res / ss_tot

    def residual_std(self, df, y_col: str = "removal_pct") -> float:
        """Population residual std. dev. of (actual - model) over a dataframe -- a descriptive
        statistic computed from the paper's own, already-published equation; fits nothing new."""
        y = df[y_col].to_numpy(dtype=float)
        pred = self.predict_df(df)
        return float(np.std(y - pred, ddof=0))


def build_published_model(pair) -> PublishedBBDModel:
    """Build the PublishedBBDModel declared in a pair's pair.json ('published_model')."""
    spec = pair.meta["published_model"]
    expected_terms = spec.get("terms", list(_TERMS))
    missing = [t for t in expected_terms if t not in spec["coefficients"]]
    if missing:
        raise ValueError(f"{pair.pair_id}: published_model coefficients missing term(s): {missing}")
    return PublishedBBDModel(
        coefficients=dict(spec["coefficients"]),
        factors=spec["factors"],
        principal_factor=spec["principal_factor"],
        coding=spec.get("coding"),
    )
