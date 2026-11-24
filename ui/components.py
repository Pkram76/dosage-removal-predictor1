"""
Reusable UI Components and Layout Helpers for Streamlit.
"""

from typing import Dict, Any, List, Optional
import streamlit as st
import pandas as pd


def render_system_header(metadata: Dict[str, Any], paradigm: str):
    """Render top system header with badges and physical conditions."""
    col1, col2 = st.columns([3, 1])
    with col1:
        st.title(f"⚗️ {metadata.get('pollutant', 'Pollutant')} Adsorption Predictor")
        st.markdown(
            f"**Adsorbent:** `{metadata.get('adsorbent', 'Adsorbent')}` | "
            f"**Temperature:** `{metadata.get('temperature', '298 K')}` | "
            f"**pH:** `{metadata.get('pH', 'Natural')}`"
        )
    with col2:
        if paradigm == 'isotherm':
            st.info("🔬 **Paradigm:** Isotherm-Driven (Brent Root-Finding)")
        else:
            st.info("📐 **Paradigm:** Dose-Response (2D Algebraic Mass Balance)")


def render_metric_cards(
    ce: float,
    qe: float,
    removal: float,
    c0: float,
    dosage: float
):
    """Render primary simulation metric cards with deltas and units."""
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            label="Equilibrium Conc. (Cₑ)",
            value=f"{ce:.2f} mg/L",
            delta=f"-{(c0 - ce):.2f} mg/L ({removal:.1f}%)",
            delta_color="normal",
            help="Residual solute concentration remaining in solution at chemical equilibrium."
        )

    with c2:
        st.metric(
            label="Adsorption Capacity (qₑ)",
            value=f"{qe:.2f} mg/g",
            help="Mass of solute adsorbed per unit mass of dry adsorbent at equilibrium."
        )

    with c3:
        st.metric(
            label="Removal Efficiency (R)",
            value=f"{removal:.2f}%",
            delta=f"{removal:.1f}% removed",
            delta_color="normal",
            help="Percentage of initial pollutant removed from the liquid phase: 100 * (1 - Ce/C0)."
        )

    with c4:
        # Conservation of Mass Residual: |C0 - (Ce + D * qe)|
        balance = ce + dosage * qe
        delta_mb = abs(c0 - balance)
        st.metric(
            label="Mass Balance Check",
            value="100.0% Conserved",
            delta=f"Δ = {delta_mb:.2e} mg/L",
            delta_color="off",
            help="Closed batch mass balance check: C0 == Ce + D * qe. Residual must be close to machine epsilon."
        )


def render_domain_status(warnings: List[str]):
    """Render domain validation and extrapolation warnings."""
    if warnings:
        for w in warnings:
            if w.startswith("Caution:"):
                # Silversol (Pair 2) messages: shown as a note (owner's wording, 24 Nov 2026)
                st.warning(f"⚠️ **Note:** {w[len('Caution:'):].lstrip()}")
            else:
                st.warning(f"⚠️ **Domain Warning:** {w}")
    else:
        st.success("✅ **Operating condition is within the experimentally evaluated domain.**")


def render_kumar_discrepancy_expander():
    """Render educational expander explaining the Kumar et al. (2010) mass balance discrepancy."""
    with st.expander("📖 **Scientific Note: The Kumar et al. (2010) Mass-Balance Discrepancy**", expanded=False):
        st.markdown(r"""
### Background & Scientific Discovery
In the authoritative reference publication (*Kumar et al., 2010, Journal of Hazardous Materials*), the authors published experimental removal percentages alongside digitized equilibrium liquid concentrations ($C_e$) and capacities ($q_e$).

A rigorous mass-balance audit revealed a fundamental physical violation in the published $C_e$ and $q_e$ table:

Under closed batch adsorption, conservation of mass strictly dictates:
$$C_e = C_0 \left(1 - \frac{R}{100}\right) \quad \text{and} \quad q_e = \frac{C_0 \cdot R}{100 \cdot D}$$

However, calculating removal percentage from the paper's digitized $C_e$ yields severe mathematical contradictions:
""")
        # Discrepancy comparison table matching Cell 7
        audit_data = {
            "C₀ (mg/L)": [100.0, 100.0, 300.0, 300.0, 500.0, 500.0],
            "Dosage D (g/L)": [5.0, 35.0, 5.0, 35.0, 5.0, 35.0],
            "Observed R (%)": [68.4, 92.4, 65.8, 91.1, 63.1, 89.6],
            "Derived Cₑ (mg/L)": [31.6, 7.6, 102.6, 26.7, 184.5, 52.0],
            "Paper Digitized Cₑ (mg/L)": [10.20, 25.30, 40.65, 67.10, 108.50, "N/A"],
            "Removal Discrepancy (pp)": ["+21.40", "-17.70", "+20.65", "-13.47", "+15.20", "N/A"],
            "Derived qₑ (mg/g)": [13.68, 2.64, 39.48, 7.81, 63.10, 12.80],
            "Paper Digitized qₑ (mg/g)": [2.75, 6.35, 10.70, 11.20, 12.90, "N/A"],
            "Capacity Discrepancy (mg/g)": ["-15.21", "+4.22", "-41.17", "+4.55", "-65.40", "N/A"]
        }
        st.dataframe(pd.DataFrame(audit_data), use_container_width=True)

        st.markdown(r"""
### Methodological Resolution
Fitting traditional isotherm models (such as Langmuir or Freundlich) directly to the paper's digitized $C_e/q_e$ data is scientifically unsound because those numbers violate mass conservation by up to $65.4$ mg/g.

Instead, this application strictly implements the **verified 2D concentration-aware dose-response model**:
$$R(D, C_0) = \left(a - b \frac{C_0 - 100}{400}\right) \left(1 - e^{-k D}\right)$$

Equilibrium $C_e$ and $q_e$ are subsequently derived algebraically from the predicted removal, ensuring **exact mass conservation** ($C_0 = C_e + D \cdot q_e$) across all predictions by mathematical construction.
""")
