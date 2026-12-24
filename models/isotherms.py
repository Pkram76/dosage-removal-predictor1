"""
Isotherm and Saturation Models for Adsorption Prediction.

This module provides pure mathematical formulations of classical adsorption isotherms
and empirical dose-response saturation equations extracted verbatim from verified workflows:
  - Langmuir Isotherm (Langmuir, 1918)
  - Freundlich Isotherm (Freundlich, 1906)
  - Sips Isotherm (Sips, 1948)
  - 1D Baseline Saturation Model
  - 2D Shared Concentration-Aware Saturation Model

All functions support both scalar floats and NumPy ndarrays.
"""

from typing import Union, Tuple
import numpy as np


def langmuir(
    ce: Union[float, np.ndarray],
    qmax: float,
    kl: float
) -> Union[float, np.ndarray]:
    r"""
    Calculate equilibrium adsorption capacity using the Langmuir isotherm model.

    Equation:
        q_e = \frac{Q_{max} \cdot K_L \cdot C_e}{1 + K_L \cdot C_e}

    Parameters
    ----------
    ce : float or np.ndarray
        Equilibrium liquid-phase adsorbate concentration, C_e [mg/L].
        Must be non-negative.
    qmax : float
        Maximum theoretical monolayer adsorption capacity, Q_max [mg/g].
    kl : float
        Langmuir equilibrium affinity constant, K_L [L/mg].

    Returns
    -------
    float or np.ndarray
        Equilibrium solid-phase adsorption capacity, q_e [mg/g].
    """
    ce_arr = np.asarray(ce)
    val = qmax * kl * ce_arr / (1.0 + kl * ce_arr)
    return float(val) if np.isscalar(ce) else val


def freundlich(
    ce: Union[float, np.ndarray],
    kf: float,
    nf: float
) -> Union[float, np.ndarray]:
    r"""
    Calculate equilibrium adsorption capacity using the Freundlich isotherm model.

    Equation:
        q_e = K_F \cdot C_e^{1 / n_F}

    Parameters
    ----------
    ce : float or np.ndarray
        Equilibrium liquid-phase adsorbate concentration, C_e [mg/L].
        Must be non-negative.
    kf : float
        Freundlich adsorption capacity parameter, K_F [(mg/g)(L/mg)^(1/n_F)].
    nf : float
        Freundlich adsorption intensity / heterogeneity factor, n_F [-].
        Values of n_F > 1 indicate favorable adsorption.

    Returns
    -------
    float or np.ndarray
        Equilibrium solid-phase adsorption capacity, q_e [mg/g].
    """
    ce_arr = np.asarray(ce)
    val = kf * (ce_arr ** (1.0 / nf))
    return float(val) if np.isscalar(ce) else val


def sips(
    ce: Union[float, np.ndarray],
    qs: float,
    ks: float,
    ns: float
) -> Union[float, np.ndarray]:
    r"""
    Calculate equilibrium adsorption capacity using the three-parameter Sips model.

    Equation:
        q_e = \frac{Q_s \cdot (K_s \cdot C_e)^{n_s}}{1 + (K_s \cdot C_e)^{n_s}}

    The Sips model (Langmuir-Freundlich hybrid) approaches the Freundlich isotherm
    at low adsorbate concentrations and predicts monolayer saturation (Langmuir-like)
    at high adsorbate concentrations.

    Parameters
    ----------
    ce : float or np.ndarray
        Equilibrium liquid-phase adsorbate concentration, C_e [mg/L].
        Must be non-negative.
    qs : float
        Sips maximum monolayer saturation capacity, Q_s [mg/g].
    ks : float
        Sips equilibrium affinity constant, K_s [L/mg].
    ns : float
        Sips heterogeneity exponent, n_s [-].
        When n_s = 1, the model reduces identically to the Langmuir model.

    Returns
    -------
    float or np.ndarray
        Equilibrium solid-phase adsorption capacity, q_e [mg/g].
    """
    ce_arr = np.asarray(ce)
    term = (ks * ce_arr) ** ns
    val = qs * term / (1.0 + term)
    return float(val) if np.isscalar(ce) else val


def temkin(
    ce: Union[float, np.ndarray],
    a: float,
    b: float
) -> Union[float, np.ndarray]:
    r"""
    Calculate equilibrium adsorption capacity using the Temkin isotherm model.

    Equation:
        q_e = B \cdot \ln(A \cdot C_e), \quad B = \frac{RT}{b_T}

    Parameters
    ----------
    ce : float or np.ndarray
        Equilibrium liquid-phase adsorbate concentration, C_e [mg/L]. Must be positive
        (undefined/NaN where A·C_e <= 0).
    a : float
        Temkin equilibrium binding constant, A [L/mg].
    b : float
        Temkin constant related to heat of adsorption, B = RT/b_T [mg/g].

    Returns
    -------
    float or np.ndarray
        Equilibrium solid-phase adsorption capacity, q_e [mg/g].
    """
    ce_arr = np.asarray(ce, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where(a * ce_arr > 0, b * np.log(a * ce_arr), np.nan)
    return float(val) if np.isscalar(ce) else val


def redlich_peterson(
    ce: Union[float, np.ndarray],
    a: float,
    b: float,
    beta: float
) -> Union[float, np.ndarray]:
    r"""
    Calculate equilibrium adsorption capacity using the three-parameter
    Redlich-Peterson isotherm model.

    Equation:
        q_e = \frac{A \cdot C_e}{1 + B \cdot C_e^{\beta}}

    Reduces to the Langmuir model when beta = 1, and to Henry's law (linear) when
    beta = 0.

    Parameters
    ----------
    ce : float or np.ndarray
        Equilibrium liquid-phase adsorbate concentration, C_e [mg/L]. Must be non-negative.
    a : float
        Redlich-Peterson affinity constant, A [L/g].
    b : float
        Redlich-Peterson constant, B [(L/mg)^beta].
    beta : float
        Redlich-Peterson heterogeneity exponent, 0 <= beta <= 1 (conventionally; the fit
        here is left unconstrained above 1 so the data can show whether it wants to go
        there).

    Returns
    -------
    float or np.ndarray
        Equilibrium solid-phase adsorption capacity, q_e [mg/g].
    """
    ce_arr = np.asarray(ce, dtype=float)
    val = a * ce_arr / (1.0 + b * ce_arr ** beta)
    return float(val) if np.isscalar(ce) else val


def saturation(
    dosage: Union[float, np.ndarray],
    rmax: float,
    k: float
) -> Union[float, np.ndarray]:
    r"""
    Calculate percentage removal using the 1D exponential saturation equation.

    Equation:
        R(D) = R_{max} \cdot \left(1 - e^{-k \cdot D}\right)

    Parameters
    ----------
    dosage : float or np.ndarray
        Adsorbent dosage, D [g/L].
    rmax : float
        Maximum asymptotic percentage removal, R_max [%].
    k : float
        Dose-response rate constant / curvature parameter, k [L/g].

    Returns
    -------
    float or np.ndarray
        Predicted percentage removal, R [%].
    """
    d_arr = np.asarray(dosage)
    val = rmax * (1.0 - np.exp(-k * d_arr))
    return float(val) if np.isscalar(dosage) else val


def shared_saturation(
    x: Union[Tuple[Union[float, np.ndarray], Union[float, np.ndarray]], np.ndarray],
    a: float,
    b: float,
    k: float
) -> Union[float, np.ndarray]:
    r"""
    Calculate percentage removal using the 2D shared concentration-aware saturation model.

    Equation:
        R(D, C_0) = \left(a - b \cdot \frac{C_0 - 100}{400}\right) \cdot \left(1 - e^{-k \cdot D}\right)

    Parameters
    ----------
    x : tuple or 2D array-like
        Pair containing (dosage, c0):
          - dosage : Adsorbent dosage, D [g/L].
          - c0     : Initial pollutant concentration, C_0 [mg/L].
        Can be passed as tuple `(dosage, c0)` or stacked array `np.vstack([dosage, c0])`.
    a : float
        Asymptotic percentage removal at base concentration C_0 = 100 mg/L [%].
    b : float
        Drop in asymptotic removal percentage over concentration span \Delta C_0 = 400 mg/L [%].
    k : float
        Shared dose-response rate constant, k [L/g].

    Returns
    -------
    float or np.ndarray
        Predicted percentage removal, R [%].
    """
    dosage, c0 = np.asarray(x[0]), np.asarray(x[1])
    rmax = a - b * (c0 - 100.0) / 400.0
    val = rmax * (1.0 - np.exp(-k * dosage))
    return float(val) if (np.isscalar(dosage) and np.isscalar(c0)) else val
