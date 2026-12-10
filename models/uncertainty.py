"""
Shared uncertainty-quantification and model-comparison helpers.

Two independent, small tools used across several pairs:

  * Monte Carlo parameter sampling -> a percentile prediction band, for any
    model whose parameters came from a least-squares fit that also returns a
    covariance matrix (scipy.optimize.curve_fit, or ordinary least squares).
    A fixed random seed means the same inputs always draw the same band --
    it never jitters on a page reload.

  * Adjusted R^2 and AIC/AICc, for comparing models that don't have the same
    number of fitted parameters on the same data (e.g. Sips' 3 parameters vs.
    Langmuir/Freundlich's 2, all on 6 points). Plain R^2 unfairly rewards the
    model with more parameters; these correct for that.

Nothing here changes a fitted parameter or a point prediction -- everything
is additional, descriptive statistics computed from values the app already
has.
"""

from typing import Optional

import numpy as np

# One shared, fixed random seed: every band is reproducible, never re-randomised
# between reruns of the app.
_SEED = 20261210


def mc_param_draws(mean, cov, n_draws: int = 2000, seed: int = _SEED) -> np.ndarray:
    """
    Sample `n_draws` parameter vectors ~ N(mean, cov).

    cov that is not quite positive-definite (common for small, noisy
    nonlinear fits with only a handful of data points) is nudged with a
    tiny diagonal jitter rather than failing outright.
    """
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    rng = np.random.default_rng(seed)
    try:
        return rng.multivariate_normal(mean, cov, size=n_draws, method="cholesky")
    except np.linalg.LinAlgError:
        jitter = np.eye(len(mean)) * 1e-10 * max(1.0, float(np.trace(cov)))
        return rng.multivariate_normal(mean, cov + jitter, size=n_draws)


def percentile_band(samples: np.ndarray, lo: float = 5.0, hi: float = 95.0):
    """
    (lower, upper) curves at the given percentiles, taken along axis 0 of
    `samples` (one row per Monte Carlo draw). Percentiles (5, 95) give a
    90% band, the convention used everywhere in this app.
    """
    return np.percentile(samples, lo, axis=0), np.percentile(samples, hi, axis=0)


def adjusted_r2(r2: float, n: int, k: int) -> Optional[float]:
    """Adjusted R^2: penalises extra fitted parameters k on n data points."""
    if n - k - 1 <= 0:
        return None
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)


def aic_aicc(n: int, k: int, sse: float) -> dict:
    """
    AIC and its small-sample correction AICc, from the residual sum of
    squares (SSE) of a least-squares fit with k parameters on n points.

    Lower is better for both. AICc is the one to trust here: every model in
    this app is fitted on very few points relative to its parameter count
    (down to n=6), where plain AIC is a poor approximation and can even be
    undefined in the n <= k+1 limit (handled below by returning None).
    """
    if n <= 0 or sse <= 0:
        return {"AIC": None, "AICc": None}
    aic = n * np.log(sse / n) + 2 * k
    denom = n - k - 1
    aicc = aic + (2 * k * (k + 1)) / denom if denom > 0 else None
    return {"AIC": float(aic), "AICc": float(aicc) if aicc is not None else None}
