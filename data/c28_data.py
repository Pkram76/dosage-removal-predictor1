"""
Immutable Benchmark Dataset and Physical Conditions for C28 – Methylene Blue.

System: Methylene Blue adsorption onto C28 activated carbon at 298 K and pH 6.2.
Reference: c28_complete_verified_workflow_six_point.ipynb
"""

from types import MappingProxyType
import pandas as pd
import numpy as np

# Immutable tuple of verified experimental points
_CE_OBS = (1.0, 2.0, 16.6, 90.5, 169.9, 308.5)
_QE_OBS = (19.9, 56.0, 82.0, 112.6, 140.2, 146.1)

C28_MB_DATA = MappingProxyType({
    "system_id": "c28_mb",
    "display_name": "Methylene Blue on C28 Activated Carbon",
    "pollutant": "Methylene Blue",
    "pollutant_formula": "C16H18ClN3S",
    "adsorbent": "C28 Activated Carbon",
    "temperature_k": 298.0,
    "temperature_c": 25.0,
    "ph": 6.2,
    "citation": "Digitized experimental isotherm; 6 verified paired observations.",
    "notes": (
        "Fits Langmuir, Freundlich, and Sips equations to exactly the six supplied "
        "paired observations. The apparent 7th coordinate near (111, 67) was excluded "
        "because it is the legend's square marker, not an experimental observation."
    ),
    "Ce": _CE_OBS,
    "qe": _QE_OBS,
    "units": {
        "Ce": "mg/L",
        "qe": "mg/g",
        "C0": "mg/L",
        "dosage": "g/L",
        "removal": "%",
        "temperature": "K",
    },
    "recommended_domain": {
        "c0_min": 30.0,
        "c0_max": 600.0,
        "dosage_min": 0.1,
        "dosage_max": 5.0,
        "benchmark_dosages": (0.5, 1.0, 2.0),
    }
})


def get_c28_experimental_dataframe() -> pd.DataFrame:
    """Return the 6 verified paired observations as a pandas DataFrame."""
    return pd.DataFrame({
        "Ce (mg/L)": np.array(C28_MB_DATA["Ce"], dtype=float),
        "qe (mg/g)": np.array(C28_MB_DATA["qe"], dtype=float),
    })
