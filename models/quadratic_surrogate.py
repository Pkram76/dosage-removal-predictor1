"""
One-variable quadratic surrogate for removal % (used for Pair 4).

Some papers report a Box–Behnken optimisation without a usable regression
equation. For those pairs the owner chose a quadratic surrogate,

    R(x) = b0 + b1·x + b2·x²

fitted by ordinary least squares to each one-variable study (dosage, initial
concentration, contact time) separately, with the other conditions held at the
values of that study. Each surrogate is valid only inside the measured x-range.

The surrogate is an empirical interpolation tool, not a mechanistic model.
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from models.uncertainty import aic_aicc


@dataclass
class QuadraticSurrogate:
    """Least-squares quadratic R(x) = b0 + b1 x + b2 x² with fit statistics."""

    x_name: str
    y_name: str
    x: np.ndarray
    y: np.ndarray
    label: str = ""
    coeffs: np.ndarray = field(init=False)   # (b0, b1, b2)
    cov: np.ndarray = field(init=False)      # covariance of (b0, b1, b2), for uncertainty bands
    stats: Dict[str, float] = field(init=False)

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        if len(self.x) < 4:
            raise ValueError("A quadratic surrogate needs at least 4 points (3 coefficients + 1 check).")
        self.coeffs = self._fit(self.x, self.y)
        self.cov = self._covariance(self.x)
        self.stats = self._statistics()

    def _covariance(self, x: np.ndarray) -> np.ndarray:
        """Ordinary-least-squares covariance of (b0, b1, b2): sigma^2 * (A^T A)^-1."""
        n, k = len(x), 3
        resid = self.y - self.predict(x)
        sigma2 = float(resid @ resid) / max(n - k, 1)
        A = np.column_stack([np.ones_like(x), x, x ** 2])
        return sigma2 * np.linalg.pinv(A.T @ A)

    @staticmethod
    def _fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        A = np.column_stack([np.ones_like(x), x, x ** 2])
        b, *_ = np.linalg.lstsq(A, y, rcond=None)
        return b

    def predict(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        b0, b1, b2 = self.coeffs
        return b0 + b1 * x + b2 * x ** 2

    @property
    def x_range(self):
        return float(self.x.min()), float(self.x.max())

    def in_range(self, x: float) -> bool:
        lo, hi = self.x_range
        return lo - 1e-12 <= x <= hi + 1e-12

    def vertex(self):
        """(x, R) of the turning point of the parabola, or None if it is a straight line."""
        b0, b1, b2 = self.coeffs
        if abs(b2) < 1e-15:
            return None
        xv = -b1 / (2 * b2)
        return float(xv), float(self.predict(xv))

    def _statistics(self) -> Dict[str, float]:
        n = len(self.x)
        resid = self.y - self.predict(self.x)
        ss_res = float(resid @ resid)
        ss_tot = float(((self.y - self.y.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot
        adj = 1 - (1 - r2) * (n - 1) / (n - 3) if n > 3 else float("nan")
        loo = np.empty(n)
        for i in range(n):
            keep = np.arange(n) != i
            loo[i] = np.polyval(self._fit(self.x[keep], self.y[keep])[::-1], self.x[i])
        loo_r2 = 1 - float(((self.y - loo) ** 2).sum()) / ss_tot
        aicc = aic_aicc(n, 3, ss_res)["AICc"]
        return {
            "n": n,
            "R2": r2,
            "adj_R2": adj,
            "LOO_R2": loo_r2,
            "RMSE": float(np.sqrt(ss_res / n)),
            "max_abs_residual": float(np.abs(resid).max()),
            "AICc": aicc,
        }

    def equation(self, x_symbol: str = "x", decimals: int = 4) -> str:
        b0, b1, b2 = self.coeffs
        sign = lambda v: "−" if v < 0 else "+"
        return (f"R = {b0:.{decimals}g} {sign(b1)} {abs(b1):.{decimals}g}·{x_symbol} "
                f"{sign(b2)} {abs(b2):.{decimals}g}·{x_symbol}²")


def build_surrogates(pair) -> List[QuadraticSurrogate]:
    """Fit every surrogate declared in a pair's pair.json ("surrogates" list)."""
    out = []
    for spec in pair.meta.get("surrogates", []):
        if spec.get("form", "quadratic") != "quadratic":
            raise ValueError(f"Unsupported surrogate form: {spec.get('form')}")
        df = pair.load_dataset(spec["dataset"])
        out.append(QuadraticSurrogate(
            x_name=spec["x"], y_name=spec["y"],
            x=df[spec["x"]].to_numpy(), y=df[spec["y"]].to_numpy(),
            label=spec.get("label", spec["dataset"]),
        ))
    for s, spec in zip(out, pair.meta.get("surrogates", [])):
        s.dataset = spec["dataset"]
    return out
