"""
Isotherm curves drawn from constants published in a paper (pair.json "isotherm_models").

Nothing is fitted here: the paper's own constants are evaluated as given, so the curves
show what the authors reported. Used for Pair 5 (Forsterite – Evans Blue).
"""

from typing import Dict, List

import numpy as np

from models.isotherms import langmuir, freundlich, redlich_peterson as _redlich_peterson


def temkin(ce, B: float, A: float):
    """Temkin isotherm qe = B · ln(A · Ce), with B = RT/b in mg/g and A in L/mg. Undefined for A·Ce ≤ 0."""
    ce_arr = np.asarray(ce, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where(A * ce_arr > 0, B * np.log(A * ce_arr), np.nan)
    return float(val) if np.isscalar(ce) else val


def redlich_peterson(ce, A: float, B: float, beta: float):
    """Redlich-Peterson isotherm qe = A·Ce / (1 + B·Ce^beta). Thin wrapper over
    models.isotherms.redlich_peterson, kept here (like the local `temkin` above) so
    every published-constant form has a same-module evaluator with the parameter
    names/order this file's `evaluate()` and pair.json's "params" dicts use."""
    return _redlich_peterson(ce, A, B, beta)


def evaluate(model: Dict, ce):
    """qe from one published model spec: {"form": ..., "params": {...}}."""
    form, p = model["form"], model["params"]
    if form == "langmuir":
        return langmuir(ce, p["qmax"], p["b"])
    if form == "freundlich":
        return freundlich(ce, p["kf"], p["n"])
    if form == "temkin":
        return temkin(ce, p["B"], p["A"])
    if form == "redlich_peterson":
        return redlich_peterson(ce, p["A"], p["B"], p["beta"])
    raise ValueError(f"Unsupported published isotherm form: {form}")


def models_for(pair) -> List[Dict]:
    return list(pair.meta.get("isotherm_models", []))


def r2_against(model: Dict, ce, qe) -> float:
    """R² of the published curve against measured (Ce, qe) points (shown for reference)."""
    qe = np.asarray(qe, dtype=float)
    pred = np.asarray(evaluate(model, np.asarray(ce, dtype=float)), dtype=float)
    ss_res = float(((qe - pred) ** 2).sum())
    ss_tot = float(((qe - qe.mean()) ** 2).sum())
    return 1 - ss_res / ss_tot
