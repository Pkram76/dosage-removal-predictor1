"""
Published 4-factor Box-Behnken response-surface model, evaluated as reported.

Used for Pair 6 (Breadfruit leaf biochar - Congo Red), whose paper gives a real,
validated quadratic model in actual (uncoded) units:

    R = b0 + bA*A + bB*B + bC*C + bD*D
        + bAB*A*B + bAC*A*C + bAD*A*D + bBC*B*C + bBD*B*D + bCD*C*D
        + bAA*A^2 + bBB*B^2 + bCC*C^2 + bDD*D^2

Nothing is fitted by this app: the coefficients in pair.json ("published_model")
are the paper's own, reproduced from its coefficient table (pair.json also records
a documented fix to that table's intercept, where it was mislabelled -- see
"coefficient_source_note"). This module only evaluates the equation and reports
how well it reproduces the pair's own measured data, exactly as models/published_isotherms.py
does for Pair 5's isotherm curves.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np

_TERMS = ("intercept", "A", "B", "C", "D", "AB", "AC", "AD", "BC", "BD", "CD", "A2", "B2", "C2", "D2")


@dataclass
class PublishedBBDModel:
    """A published quadratic response-surface model in 4 actual-unit factors (A, B, C, D)."""

    coefficients: Dict[str, float]
    factors: Dict[str, Dict]          # factor code -> {"column", "label", "low", "center", "high"}
    principal_factor: str             # factor code treated as the interactive slider, e.g. "B" (dosage)

    def predict(self, **values: float) -> float:
        """Predict removal % at given factor values, keyed by factor code (A, B, C, D)."""
        A = values["A"]; B = values["B"]; C = values["C"]; D = values["D"]
        c = self.coefficients
        return (c["intercept"]
                + c["A"] * A + c["B"] * B + c["C"] * C + c["D"] * D
                + c["AB"] * A * B + c["AC"] * A * C + c["AD"] * A * D
                + c["BC"] * B * C + c["BD"] * B * D + c["CD"] * C * D
                + c["A2"] * A * A + c["B2"] * B * B + c["C2"] * C * C + c["D2"] * D * D)

    def predict_df(self, df) -> np.ndarray:
        """Vectorised prediction for a dataframe holding every factor's standard column."""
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


def build_published_model(pair) -> PublishedBBDModel:
    """Build the PublishedBBDModel declared in a pair's pair.json ('published_model')."""
    spec = pair.meta["published_model"]
    missing = [t for t in _TERMS if t not in spec["coefficients"]]
    if missing:
        raise ValueError(f"{pair.pair_id}: published_model coefficients missing term(s): {missing}")
    return PublishedBBDModel(
        coefficients=dict(spec["coefficients"]),
        factors=spec["factors"],
        principal_factor=spec["principal_factor"],
    )
