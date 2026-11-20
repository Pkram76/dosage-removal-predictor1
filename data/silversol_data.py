"""
Immutable Benchmark Dataset and Physical Conditions for Silversol – Pb(II).

System: Pb(II) removal by nano-silversol-coated activated carbon (NSSCAC) at 298 K and natural pH 5.5.
Reference: Silversol_Pb_workflow.ipynb; Kumar et al. (2010), Braz. J. Chem. Eng.,
           https://doi.org/10.1590/S0104-66322010000200012
"""

from types import MappingProxyType
import pandas as pd
import numpy as np

# Immutable tuple of 6 experimental observations from Kumar et al. (2010)
_OBSERVATIONS = (
    {
        "C0 (mg/L)": 100.0,
        "Dosage (g/L)": 5.0,
        "Removal experimental (%)": 68.4,
        "Ce source": "10.2",
        "qe source": "2.75",
        "Ce parsed (mg/L)": 10.20,
        "qe parsed (mg/g)": 2.75,
    },
    {
        "C0 (mg/L)": 100.0,
        "Dosage (g/L)": 35.0,
        "Removal experimental (%)": 92.4,
        "Ce source": "25.0–25.6",
        "qe source": "6.2–6.5",
        "Ce parsed (mg/L)": 25.30,
        "qe parsed (mg/g)": 6.35,
    },
    {
        "C0 (mg/L)": 300.0,
        "Dosage (g/L)": 5.0,
        "Removal experimental (%)": 65.8,
        "Ce source": "39.8–41.5",
        "qe source": "8.2–13.2",
        "Ce parsed (mg/L)": 40.65,
        "qe parsed (mg/g)": 10.70,
    },
    {
        "C0 (mg/L)": 300.0,
        "Dosage (g/L)": 35.0,
        "Removal experimental (%)": 91.1,
        "Ce source": "63.3–70.9",
        "qe source": "10.4–12.0",
        "Ce parsed (mg/L)": 67.10,
        "qe parsed (mg/g)": 11.20,
    },
    {
        "C0 (mg/L)": 500.0,
        "Dosage (g/L)": 5.0,
        "Removal experimental (%)": 63.1,
        "Ce source": "100.7–116.3",
        "qe source": "12.9",
        "Ce parsed (mg/L)": 108.50,
        "qe parsed (mg/g)": 12.90,
    },
    {
        "C0 (mg/L)": 500.0,
        "Dosage (g/L)": 35.0,
        "Removal experimental (%)": 89.6,
        "Ce source": "NaN",
        "qe source": "NaN",
        "Ce parsed (mg/L)": np.nan,
        "qe parsed (mg/g)": np.nan,
    },
)

SILVERSOL_PB_DATA = MappingProxyType({
    "system_id": "silversol_pb",
    "display_name": "Pb(II) on Nano-Silversol-Coated Activated Carbon",
    "pollutant": "Lead, Pb(II)",
    "pollutant_formula": "Pb2+",
    "adsorbent": "Nano-Silversol-Coated Activated Carbon (NSSCAC)",
    "temperature_k": 298.0,
    "temperature_c": 25.0,
    "ph": 5.5,
    "citation": (
        "Kumar et al. (2010), 'Adsorption of lead(II) from aqueous solution by "
        "nano-silversol-coated activated carbon', Brazilian Journal of Chemical Engineering, "
        "doi:10.1590/S0104-66322010000200012"
    ),
    "notes": (
        "Experimental observations cover initial concentrations of 100, 300, and 500 mg/L "
        "at dosages of 5 and 35 g/L. Digitized Ce and qe values from the publication conflict "
        "with reported removal percentages under batch conservation of mass (e.g., Row 0 shows "
        "a 21.4 percentage-point discrepancy). Consequently, the model fits strictly against "
        "removal percentage R = f(D, C0), and derives Ce and qe algebraically via mass balance."
    ),
    "observations": _OBSERVATIONS,
    "units": {
        "C0": "mg/L",
        "dosage": "g/L",
        "removal": "%",
        "Ce": "mg/L",
        "qe": "mg/g",
        "temperature": "K",
    },
    "experimental_domain": {
        "dosage_min": 5.0,
        "dosage_max": 35.0,
        "tested_dosages": (5.0, 35.0),
        "c0_min": 100.0,
        "c0_max": 500.0,
        "tested_c0": (100.0, 300.0, 500.0),
    }
})


def get_silversol_experimental_dataframe() -> pd.DataFrame:
    """Return the 6 verified observations with raw ranges and parsed values as a DataFrame."""
    return pd.DataFrame(list(SILVERSOL_PB_DATA["observations"]))
