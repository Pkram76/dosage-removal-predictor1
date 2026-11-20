"""
Statistical Goodness-of-Fit Metrics for Adsorption Modeling.

This module provides standardized statistical evaluation metrics extracted from both notebooks:
  - Residuals: e_i = y_i - \hat{y}_i
  - Sum of Squared Errors (SSE): \sum e_i^2
  - Total Sum of Squares (TSS): \sum (y_i - \bar{y})^2
  - Coefficient of Determination (R²): 1 - SSE / TSS
  - Root Mean Squared Error (RMSE): \sqrt{SSE / N}
  - Mean Absolute Error (MAE): \frac{1}{N} \sum |e_i|
  - Mean Absolute Percentage Error (MAPE): \frac{100}{N} \sum |e_i / y_i|

Provides dual-key access for seamless compatibility with both C28 ('R_squared')
and Silversol ('R²') reporting conventions.
"""

from typing import Dict, Any, Union, Sequence
import numpy as np


def calculate_regression_metrics(
    observed: Union[Sequence[float], np.ndarray],
    predicted: Union[Sequence[float], np.ndarray]
) -> Dict[str, Any]:
    r"""
    Compute comprehensive regression metrics comparing observed and predicted values.

    Parameters
    ----------
    observed : array-like
        Ground truth experimental observations, y.
    predicted : array-like
        Model predicted values, \hat{y}.

    Returns
    -------
    dict
        Dictionary containing:
          - 'R²' / 'R_squared' : Coefficient of determination [-].
          - 'RMSE'            : Root mean squared error [same units as y].
          - 'MAE'             : Mean absolute error [same units as y].
          - 'MAPE (%)'        : Mean absolute percentage error [%].
          - 'SSE'             : Sum of squared errors.
          - 'TSS'             : Total sum of squares.
          - 'residuals'       : NumPy array of residuals (y - \hat{y}).
    """
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)

    if obs.shape != pred.shape:
        raise ValueError(f"Shape mismatch: observed {obs.shape} vs predicted {pred.shape}.")
    if len(obs) == 0:
        raise ValueError("Cannot calculate metrics on empty arrays.")

    residuals = obs - pred
    sse = float(np.sum(residuals ** 2))
    tss = float(np.sum((obs - obs.mean()) ** 2))
    r_squared = 1.0 - (sse / tss) if tss > 0.0 else np.nan
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))

    # Compute MAPE handling possible zero division safely
    with np.errstate(divide='ignore', invalid='ignore'):
        abs_relative_error = np.abs(residuals / obs)
        # If any observation is 0, MAPE is undefined / NaN
        mape = float(np.mean(abs_relative_error) * 100.0) if not np.any(obs == 0) else np.nan

    return {
        'R_squared': r_squared,
        'R²': r_squared,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE (%)': mape,
        'SSE': sse,
        'TSS': tss,
        'residuals': residuals
    }
