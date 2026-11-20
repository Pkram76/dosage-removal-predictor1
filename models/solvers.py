"""
Batch Mass-Balance Solvers for Adsorption Systems.

This module provides mass-balance solvers linking initial concentration (C0),
adsorbent dosage (D), equilibrium concentration (Ce), equilibrium capacity (qe),
and percentage removal (R) under closed batch conservation:

    C0 = Ce + D * qe(Ce)

Two distinct solving pathways are implemented:
  1. Implicit Isotherm Root-Finding (Brent's Method):
     For systems characterized by an equilibrium isotherm qe = f(Ce),
     solves the 1D non-linear equation Ce + D * qe(Ce) - C0 = 0 over bracket [0, C0].
  2. Explicit Algebraic Derivation:
     For systems characterized by direct dose-response removal models R = f(D, C0),
     analytically calculates Ce = C0 * (1 - R/100) and qe = C0 * R / (100 * D).
"""

from typing import Callable, Sequence, Tuple, Union, List
import numpy as np
import pandas as pd
from scipy.optimize import brentq


def solve_batch_mass_balance_brent(
    c0: float,
    dosage: float,
    isotherm: Callable[..., Union[float, np.ndarray]],
    parameters: Sequence[float],
    xtol: float = 1e-12,
    rtol: float = 1e-12
) -> Tuple[float, float, float]:
    r"""
    Solve batch mass balance for an equilibrium isotherm using Brent's method.

    Equation to solve:
        f(C_e) = C_e + D \cdot q_e(C_e; \theta) - C_0 = 0

    Physical Root Bracket:
        For non-negative adsorption (qe >= 0), at Ce = 0: f(0) = -C0 < 0 (for C0 > 0).
        At Ce = C0: f(C0) = D * qe(C0) >= 0.
        Therefore, by the Intermediate Value Theorem, a unique root strictly exists in [0, C0].

    Parameters
    ----------
    c0 : float
        Initial adsorbate concentration, C_0 [mg/L]. Must be strictly positive and finite.
    dosage : float
        Adsorbent dosage, D [g/L]. Must be non-negative and finite.
    isotherm : callable
        Isotherm function with signature `isotherm(ce, *parameters) -> qe`.
    parameters : sequence of float
        Fitted parameters for the isotherm function.
    xtol : float, default=1e-12
        Absolute tolerance for Brent's solver.
    rtol : float, default=1e-12
        Relative tolerance for Brent's solver.

    Returns
    -------
    ce : float
        Equilibrium concentration, C_e [mg/L].
    qe : float
        Equilibrium adsorption capacity, q_e(C_e) [mg/g].
    removal : float
        Percentage removal, 100 * (1 - C_e / C_0) [%].

    Raises
    ------
    ValueError
        If c0 <= 0 or dosage < 0 or inputs are non-finite.
    RuntimeError
        If the mass balance produces non-finite values or brentq fails to converge.
    """
    if not np.isfinite(c0) or c0 <= 0:
        raise ValueError(f"C0 must be a positive finite number, got {c0}.")
    if not np.isfinite(dosage) or dosage < 0:
        raise ValueError(f"Dosage must be a non-negative finite number, got {dosage}.")

    def mass_balance(ce: float) -> float:
        value = ce + dosage * float(isotherm(ce, *parameters)) - c0
        if not np.isfinite(value):
            raise RuntimeError(f"The mass balance produced a non-finite value at Ce={ce}.")
        return value

    # Boundary edge case: If dosage == 0, no adsorbent is present
    if dosage == 0.0:
        ce = float(c0)
        qe = float(isotherm(ce, *parameters))
        removal = 0.0
        return ce, qe, removal

    try:
        ce = float(brentq(mass_balance, 0.0, float(c0), xtol=xtol, rtol=rtol))
    except (ValueError, RuntimeError) as error:
        raise RuntimeError(f"Could not solve mass balance for C0={c0}, D={dosage}: {error}") from error

    qe_at_equilibrium = float(isotherm(ce, *parameters))
    removal_percent = 100.0 * (1.0 - ce / c0)
    return ce, qe_at_equilibrium, removal_percent


def solve_dose_response_mass_balance(
    c0: float,
    dosage: float,
    removal_percent: float
) -> Tuple[float, float, float]:
    r"""
    Derive equilibrium concentration and capacity from predicted removal percentage.

    Equations:
        C_e = C_0 \cdot \left(1 - \frac{R}{100}\right)
        q_e = \frac{C_0 \cdot R}{100 \cdot D}

    Parameters
    ----------
    c0 : float
        Initial adsorbate concentration, C_0 [mg/L]. Must be strictly positive.
    dosage : float
        Adsorbent dosage, D [g/L]. Must be strictly positive for qe calculation.
    removal_percent : float
        Predicted percentage removal, R [%].

    Returns
    -------
    ce : float
        Derived equilibrium concentration, C_e [mg/L].
    qe : float
        Derived equilibrium capacity, q_e [mg/g].
    removal_percent : float
        Percentage removal, R [%].

    Raises
    ------
    ValueError
        If c0 <= 0 or dosage <= 0.
    """
    if not np.isfinite(c0) or c0 <= 0:
        raise ValueError(f"C0 must be a positive finite number, got {c0}.")
    if not np.isfinite(dosage) or dosage <= 0:
        raise ValueError(f"Dosage must be a strictly positive finite number to compute qe, got {dosage}.")

    ce = float(c0 * (1.0 - removal_percent / 100.0))
    qe = float(c0 * removal_percent / (100.0 * dosage))
    return ce, qe, float(removal_percent)


def solve_isotherm_grid(
    c0_values: Sequence[float],
    dosages: Sequence[float],
    isotherm: Callable[..., Union[float, np.ndarray]],
    parameters: Sequence[float],
    model_name: str = "Isotherm"
) -> pd.DataFrame:
    """
    Generate a full batch mass-balance prediction table across a grid of C0 and dosages.

    Matches the exact output schema of notebook Cell 15.

    Parameters
    ----------
    c0_values : sequence of float
        Array of initial concentrations, C_0 [mg/L].
    dosages : sequence of float
        List of adsorbent dosages, D [g/L].
    isotherm : callable
        Isotherm function.
    parameters : sequence of float
        Fitted isotherm parameters.
    model_name : str, default="Isotherm"
        Name of the isotherm model (e.g., 'Langmuir', 'Freundlich', 'Sips').

    Returns
    -------
    pd.DataFrame
        Columns: ['Model', 'Dosage (g/L)', 'C0 (mg/L)', 'Ce (mg/L)', 'qe (mg/g)', 'Removal (%)']
    """
    rows: List[dict] = []
    for dosage in dosages:
        for c0 in c0_values:
            ce, qe, removal = solve_batch_mass_balance_brent(
                c0=float(c0),
                dosage=float(dosage),
                isotherm=isotherm,
                parameters=parameters
            )
            rows.append({
                'Model': model_name,
                'Dosage (g/L)': float(dosage),
                'C0 (mg/L)': float(c0),
                'Ce (mg/L)': ce,
                'qe (mg/g)': qe,
                'Removal (%)': removal
            })
    return pd.DataFrame(rows)
