"""
Adsorption Dosage-Removal Predictor — Streamlit Web Interface.

Stage 6 Implementation.
Provides an interactive, scientifically rigorous graphical interface for predicting
pollutant removal efficiency, equilibrium concentrations, and adsorption capacities
across two verified benchmark systems:
  1. C28 Activated Carbon — Methylene Blue (Isotherm-Driven Engine)
  2. Nano-Silversol-Coated Carbon — Lead Pb(II) (Dose-Response Algebraic Engine)
"""

from typing import Dict, Any, Tuple, Optional
import io
import numpy as np
import pandas as pd
import streamlit as st

from models.registry import get_system, get_system_choices
from data.csv_pairs import discover_pairs
from ui.dataset_view import render_dataset_pair, render_dataset_pair_sidebar
from ui.visualizations import (
    plot_c28_isotherms,
    plot_c28_dosage_removal_curve,
    plot_silversol_removal_curves,
    plot_silversol_capacity_curves,
    plot_batch_heatmap,
    plot_batch_surface_3d
)
from ui.components import (
    render_system_header,
    render_metric_cards,
    render_domain_status,
    render_kumar_discrepancy_expander
)
from ui.overview_view import render_overview
from ui.guided_upload_view import render_guided_upload
from models.uncertainty import adjusted_r2, aic_aicc

# -----------------------------------------------------------------------------
# Page Configuration (Must be first Streamlit command)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Adsorption Dosage-Removal Predictor",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Caching Helpers
# -----------------------------------------------------------------------------
@st.cache_resource
def get_cached_system(system_id: str):
    """Retrieve or lazily instantiate an adsorption system, managed by Streamlit resource cache."""
    return get_system(system_id)


@st.cache_resource
def get_cached_dataset_pairs():
    """Discover data-only pairs (folders in data/ with pair.json), keyed by selector id."""
    return {f"dataset:{p.pair_id}": p for p in discover_pairs()}


@st.cache_data
def get_cached_refit(_system, system_id: str) -> Dict[str, Any]:
    """
    Execute and cache non-linear regression on experimental data.

    `system_id` is a plain, hashable identifier included only so Streamlit's
    cache key actually varies by system -- `_system` itself is underscore-
    prefixed and skipped for hashing, so without this the cache would return
    whichever system's refit was computed first for every pair thereafter.
    """
    return _system.refit_models()


@st.cache_data
def get_cached_extra_isotherms(_system, system_id: str) -> Dict[str, Any]:
    """
    Cache the extra candidate isotherms (Temkin, Redlich-Peterson) fit for the audit
    tab. `system_id` is passed for the same reason as in `get_cached_refit` above --
    `_system` is skipped when Streamlit hashes the cache key.
    """
    return _system.fit_extra_candidates()


@st.cache_data
def get_cached_batch_prediction(
    _system,
    c0_tuple: Tuple[float, ...],
    dosage_tuple: Tuple[float, ...],
    model_name: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """Execute and cache multi-point batch simulation."""
    return _system.predict_batch(
        c0_values=c0_tuple,
        dosages=dosage_tuple,
        model_name=model_name,
        params=params
    )


@st.cache_data
def get_cached_c28_isotherms(
    _system,
    current_ce: Optional[float],
    current_qe: Optional[float],
    active_model: str,
    params: Optional[Dict[str, Any]],
    _band_source: Optional[Dict[str, Any]] = None,
    show_band: bool = True,
):
    """Generate and cache the C28 equilibrium isotherm plot."""
    return plot_c28_isotherms(
        system=_system,
        current_ce=current_ce,
        current_qe=current_qe,
        active_model=active_model,
        params=params,
        band_source=_band_source,
        show_band=show_band,
    )


@st.cache_data
def get_cached_c28_dosage_removal(
    _system,
    c0: float,
    current_dosage: Optional[float],
    current_removal: Optional[float],
    active_model: str,
    params: Optional[Dict[str, Any]],
    _band_source: Optional[Dict[str, Any]] = None,
    show_band: bool = True,
):
    """Generate and cache the C28 removal vs dosage plot."""
    return plot_c28_dosage_removal_curve(
        system=_system,
        c0=c0,
        current_dosage=current_dosage,
        current_removal=current_removal,
        active_model=active_model,
        params=params,
        band_source=_band_source,
        show_band=show_band,
    )


@st.cache_data
def get_cached_silversol_removal(
    _system,
    current_c0: Optional[float],
    current_dosage: Optional[float],
    current_removal: Optional[float],
    show_separate_baselines: bool,
    params: Optional[Dict[str, Any]],
    _band_source: Optional[Dict[str, Any]] = None,
    show_band: bool = True,
):
    """Generate and cache the Silversol dose-response removal plot."""
    return plot_silversol_removal_curves(
        system=_system,
        current_c0=current_c0,
        current_dosage=current_dosage,
        current_removal=current_removal,
        show_separate_baselines=show_separate_baselines,
        params=params,
        band_source=_band_source,
        show_band=show_band,
    )


@st.cache_data
def get_cached_silversol_capacity(
    _system,
    current_c0: Optional[float],
    current_dosage: Optional[float],
    current_qe: Optional[float],
    params: Optional[Dict[str, Any]],
    _band_source: Optional[Dict[str, Any]] = None,
    show_band: bool = True,
):
    """Generate and cache the Silversol capacity vs dosage plot."""
    return plot_silversol_capacity_curves(
        system=_system,
        current_c0=current_c0,
        current_dosage=current_dosage,
        current_qe=current_qe,
        params=params,
        band_source=_band_source,
        show_band=show_band,
    )


@st.cache_data
def get_cached_batch_heatmap(batch_df: pd.DataFrame, system_id: str, metric_col: str = "Removal (%)"):
    """Generate and cache the batch response heatmap."""
    return plot_batch_heatmap(batch_df, system_id, metric_col=metric_col)


@st.cache_data
def get_cached_batch_surface(batch_df: pd.DataFrame, metric_col: str = "Removal (%)"):
    """Generate and cache the 3D batch response surface."""
    return plot_batch_surface_3d(batch_df, metric_col=metric_col)


def _owner_session_unlocked() -> bool:
    """
    True only once the project owner has typed the correct password in this
    browser session (Dec 2026: the guided-upload page must not be visible to
    anyone who just opens the public Streamlit Cloud URL).

    The password lives in `.streamlit/secrets.toml` (already in .gitignore, never
    committed) under the key `guided_upload_password`. If that file or key is
    missing -- e.g. nobody has set one up yet, including on a fresh Streamlit
    Cloud deployment before its "Secrets" box is filled in -- the gate stays
    closed and the page is simply not offered to anyone, owner included, rather
    than falling open.
    """
    if st.session_state.get("owner_authenticated"):
        return True

    try:
        secret = st.secrets.get("guided_upload_password")
    except Exception:
        secret = None

    with st.sidebar.expander("🔒 Owner tools", expanded=False):
        if not secret:
            st.caption(
                "No owner password is configured yet, so the guided-upload page is hidden "
                "from everyone for now -- see CLAUDE.md's \"Owner tools password\" section."
            )
            return False
        pw = st.text_input("Owner password", type="password", key="owner_pw_input")
        if pw:
            if pw == secret:
                st.session_state["owner_authenticated"] = True
                st.rerun()
            else:
                st.caption("Incorrect password.")
    return False


# -----------------------------------------------------------------------------
# Sidebar: System, Parameter Mode, and Input Controls
# -----------------------------------------------------------------------------
def render_sidebar():
    """Render sidebar controls and return user-selected configuration."""
    st.sidebar.header("🔬 System Selection")

    system_choices = get_system_choices()
    choice_map = {"__overview__": "📋 Overview — All Pairs"}
    choice_map.update({sid: name for sid, name in system_choices})
    dataset_pairs = get_cached_dataset_pairs()
    choice_map.update({key: pair.display_name for key, pair in dataset_pairs.items()})
    if _owner_session_unlocked():
        choice_map["__guided_upload__"] = "➕ Add a New Pair (Guided Upload)"

    selected_sid = st.sidebar.selectbox(
        "Select Pollutant–Adsorbent System:",
        options=list(choice_map.keys()),
        format_func=lambda sid: choice_map[sid],
        index=0,
        help="Choose a pollutant–adsorbent pair, the Overview to compare all of them at once, or "
             "Add a New Pair to stage a new one's data for Claude to review. "
             "Data-only pairs show experimental data without predictions."
    )

    if selected_sid == "__overview__":
        return ("overview", None, None, None)

    if selected_sid == "__guided_upload__":
        return ("guided_upload", None, None, None)

    if selected_sid in dataset_pairs:
        pair = dataset_pairs[selected_sid]
        code, compare = render_dataset_pair_sidebar(pair)
        return ("dataset", pair, code, compare)

    system = get_cached_system(selected_sid)

    st.sidebar.divider()
    st.sidebar.header("⚙️ Fitting & Parameter Mode")

    param_mode = st.sidebar.radio(
        "Parameter Mode:",
        options=["Benchmark Parameters (Authoritative)", "Re-fit Models Dynamically"],
        index=0,
        help=(
            "Benchmark: Uses the immutable, full-precision parameters verified against "
            "the original peer-reviewed notebooks.\n\n"
            "Re-fit: Runs SciPy non-linear curve fitting dynamically on the experimental dataset."
        )
    )

    # Always compute the refit (it's cheap and cached) so its covariance matrices
    # are available for uncertainty bands, even in Benchmark mode where the
    # *displayed* parameter values stay the fixed, notebook-verified ones below.
    refit_results = get_cached_refit(system, system.system_id)

    if param_mode == "Re-fit Models Dynamically":
        active_params = refit_results
        st.sidebar.success("✅ Models re-fitted successfully via SciPy.")
    else:
        active_params = system.get_benchmark_parameters()

    # C28 Model Selection (Langmuir vs Freundlich vs Sips)
    active_model = "Sips"
    if system.system_id == "c28_mb":
        st.sidebar.divider()
        st.sidebar.header("📐 Isotherm Model Selection")
        active_model = st.sidebar.radio(
            "Select Equilibrium Model:",
            options=["Sips", "Freundlich", "Langmuir"],
            index=0,
            help="Sips provides the best statistical fit (R²=0.9630). Langmuir and Freundlich are also available."
        )

    st.sidebar.divider()
    st.sidebar.header("🧪 Operating Conditions")

    # Dynamic defaults and limits based on system
    if system.system_id == "c28_mb":
        c0_default = 50.0
        c0_min, c0_max = 5.0, 700.0
        d_default = 1.0
        d_min, d_max = 0.0, 10.0
        d_step = 0.1
    else:
        c0_default = 300.0
        c0_min, c0_max = 50.0, 600.0
        d_default = 20.0
        d_min, d_max = 0.5, 50.0
        d_step = 0.5

    # Preset Quick Selectors
    st.sidebar.markdown("**Quick Preset Conditions:**")
    preset_cols = st.sidebar.columns(3)
    if system.system_id == "c28_mb":
        if preset_cols[0].button("Point A", help="C0=50, D=0.5"):
            st.session_state['input_c0'] = 50.0
            st.session_state['input_d'] = 0.5
        if preset_cols[1].button("Point B", help="C0=100, D=1.0"):
            st.session_state['input_c0'] = 100.0
            st.session_state['input_d'] = 1.0
        if preset_cols[2].button("Point C", help="C0=300, D=2.0"):
            st.session_state['input_c0'] = 300.0
            st.session_state['input_d'] = 2.0
    else:
        if preset_cols[0].button("Exp 1", help="C0=100, D=5"):
            st.session_state['input_c0'] = 100.0
            st.session_state['input_d'] = 5.0
        if preset_cols[1].button("Exp 2", help="C0=300, D=35"):
            st.session_state['input_c0'] = 300.0
            st.session_state['input_d'] = 35.0
        if preset_cols[2].button("Exp 3", help="C0=500, D=20"):
            st.session_state['input_c0'] = 500.0
            st.session_state['input_d'] = 20.0

    # Ensure session state has values
    if 'input_c0' not in st.session_state:
        st.session_state['input_c0'] = c0_default
    if 'input_d' not in st.session_state:
        st.session_state['input_d'] = d_default

    c0_val = st.sidebar.slider(
        "Initial Concentration, C₀ (mg/L):",
        min_value=float(c0_min),
        max_value=float(c0_max),
        value=float(st.session_state['input_c0']),
        step=1.0,
        help="Initial dissolved pollutant concentration before adsorption."
    )
    st.session_state['input_c0'] = c0_val

    dosage_val = st.sidebar.slider(
        "Adsorbent Dosage, D (g/L):",
        min_value=float(d_min),
        max_value=float(d_max),
        value=float(st.session_state['input_d']),
        step=float(d_step),
        help="Mass of adsorbent added per unit volume of solution."
    )
    st.session_state['input_d'] = dosage_val

    return system, active_params, refit_results, active_model, c0_val, dosage_val, param_mode


# -----------------------------------------------------------------------------
# Main Application View
# -----------------------------------------------------------------------------
def main():
    sidebar_result = render_sidebar()
    if sidebar_result[0] == "overview":
        render_overview()
        return
    if sidebar_result[0] == "guided_upload":
        # Re-check here too (not just when building the sidebar's option list),
        # so a stale selectbox value from an earlier authenticated rerun can't
        # render this page after the session's auth flag is gone.
        if st.session_state.get("owner_authenticated"):
            render_guided_upload()
        return
    if sidebar_result[0] == "dataset":
        _, pair, code, compare = sidebar_result
        render_dataset_pair(pair, code, compare)
        return

    system, active_params, refit_results, active_model, c0, dosage, param_mode = sidebar_result

    # System Overview Header
    render_system_header(system.get_metadata(), system.modeling_paradigm)

    # Primary Navigation Tabs
    tab_pred, tab_vis, tab_batch, tab_audit = st.tabs([
        "📊 Single-Point Prediction",
        "📈 Interactive Visualizations",
        "🗂️ Batch Simulation & Export",
        "📋 Scientific Audit & Reference"
    ])

    # =========================================================================
    # TAB 1: Single-Point Prediction & Real-Time Performance
    # =========================================================================
    with tab_pred:
        st.subheader("Single-Condition Equilibrium & Removal Calculation")

        # Validate Inputs
        is_valid, warnings = system.validate_inputs(c0, dosage)

        if not is_valid:
            for err in warnings:
                st.error(f"❌ **Input Validation Error:** {err}")
            st.stop()

        # Display domain warnings or confirmation badge
        render_domain_status(warnings)

        # Compute Prediction via Backend
        try:
            prediction = system.predict_point(
                c0=c0,
                dosage=dosage,
                model_name=active_model if system.system_id == "c28_mb" else None,
                params=active_params
            )
        except Exception as exc:
            st.error(f"Computation failed: {exc}")
            st.stop()

        ce = prediction['Ce (mg/L)']
        qe = prediction['qe (mg/g)']
        removal = prediction['Removal (%)']

        # Metric Cards
        render_metric_cards(ce=ce, qe=qe, removal=removal, c0=c0, dosage=dosage)

        st.markdown("---")

        # Contextual summary & equation details
        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("#### 📝 Operating State Summary")
            summary_df = pd.DataFrame([
                {"Parameter": "Initial Concentration (C₀)", "Value": f"{c0:.2f}", "Unit": "mg/L"},
                {"Parameter": "Adsorbent Dosage (D)", "Value": f"{dosage:.2f}", "Unit": "g/L"},
                {"Parameter": "Equilibrium Concentration (Cₑ)", "Value": f"{ce:.4f}", "Unit": "mg/L"},
                {"Parameter": "Adsorption Capacity (qₑ)", "Value": f"{qe:.4f}", "Unit": "mg/g"},
                {"Parameter": "Removal Efficiency (R)", "Value": f"{removal:.4f}", "Unit": "%"},
                {"Parameter": "Solute Removed per Liter", "Value": f"{(c0 - ce):.4f}", "Unit": "mg/L"},
                {"Parameter": "Mass Balance Residual", "Value": f"{abs(c0 - (ce + dosage * qe)):.2e}", "Unit": "mg/L"}
            ])
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

        with col_right:
            st.markdown("#### 🔬 Governing Calculation Engine")
            if system.system_id == "c28_mb":
                st.markdown(
                    f"**Engine:** Brent root-finder (`scipy.optimize.brentq`) solving the implicit "
                    f"conservation of mass equation over bracket $[0, C_0]$:\n\n"
                    f"$$C_0 = C_e + D \\cdot q_e(C_e)$$\n\n"
                    f"**Active Model:** `{active_model}` isotherm.\n\n"
                    f"Convergence tolerances: `xtol=1e-12`, `rtol=1e-12`."
                )
                if dosage == 0.0:
                    st.info("ℹ️ **Zero Dosage State:** With zero adsorbent present, $C_e = C_0$ and $R = 0\\%$.")
            else:
                st.markdown(
                    "**Engine:** 2D Concentration-Aware Dose-Response Saturation Model:\n\n"
                    "$$R(D, C_0) = \\left(a - b \\frac{C_0 - 100}{400}\\right) \\left(1 - e^{-k D}\\right)$$\n\n"
                    "Equilibrium $C_e$ and $q_e$ are derived algebraically:\n\n"
                    "$$C_e = C_0 \\left(1 - \\frac{R}{100}\\right), \\quad q_e = \\frac{C_0 \\cdot R}{100 \\cdot D}$$\n\n"
                    "This directly guarantees exact mass conservation without numerical approximation error."
                )

    # =========================================================================
    # TAB 2: Interactive Visualizations (Plotly)
    # =========================================================================
    with tab_vis:
        st.subheader("Interactive Scientific Plots")
        show_band = st.checkbox(
            "Show uncertainty band (90% interval)", value=True,
            help="A shaded region around the active curve showing how much the prediction could "
                 "reasonably shift, given the uncertainty in the fitted parameters (from the same "
                 "curve_fit covariance used in the Scientific Audit tab). Sampled by Monte Carlo "
                 "with a fixed random seed, so it's identical every time for the same inputs."
        )

        if system.system_id == "c28_mb":
            vis_col1, vis_col2 = st.columns(2)

            with vis_col1:
                fig_iso = get_cached_c28_isotherms(
                    _system=system,
                    current_ce=ce,
                    current_qe=qe,
                    active_model=active_model,
                    params=active_params,
                    _band_source=refit_results,
                    show_band=show_band,
                )
                st.plotly_chart(fig_iso, use_container_width=True)
                st.caption(
                    "**Equilibrium Isotherm:** Shows experimental points alongside fitted Langmuir, "
                    "Freundlich, and Sips curves. The red diamond marks the current equilibrium state."
                )

            with vis_col2:
                fig_rem = get_cached_c28_dosage_removal(
                    _system=system,
                    c0=c0,
                    current_dosage=dosage,
                    current_removal=removal,
                    active_model=active_model,
                    params=active_params,
                    _band_source=refit_results,
                    show_band=show_band,
                )
                st.plotly_chart(fig_rem, use_container_width=True)
                st.caption(
                    f"**Removal vs. Dosage:** Removal percentage as dosage increases for fixed C₀ = {c0:.1f} mg/L. "
                    "Green shaded region indicates the typical experimental range."
                )

        else:
            # Silversol Visualizations
            show_sep = st.checkbox("Show Separate Baseline Curves (C₀ = 100, 300, 500 mg/L)", value=False)

            vis_col1, vis_col2 = st.columns(2)

            with vis_col1:
                fig_silver_rem = get_cached_silversol_removal(
                    _system=system,
                    current_c0=c0,
                    current_dosage=dosage,
                    current_removal=removal,
                    show_separate_baselines=show_sep,
                    params=active_params,
                    _band_source=refit_results,
                    show_band=show_band,
                )
                st.plotly_chart(fig_silver_rem, use_container_width=True)
                st.caption(
                    "**Dose-Response Removal:** Concentration-aware saturation curves across baseline concentrations. "
                    "Green shaded band highlights the validated experimental domain [5, 35] g/L; the lighter red "
                    "band is the 90% uncertainty interval around the curve at your selected C₀."
                )

            with vis_col2:
                fig_silver_qe = get_cached_silversol_capacity(
                    _system=system,
                    current_c0=c0,
                    current_dosage=dosage,
                    current_qe=qe,
                    params=active_params,
                    _band_source=refit_results,
                    show_band=show_band,
                )
                st.plotly_chart(fig_silver_qe, use_container_width=True)
                st.caption(
                    "**Capacity vs. Dosage:** Shows the characteristic hyperbolic capacity drop with increasing dosage, "
                    "reflecting under-utilization of excess active sites."
                )

    # =========================================================================
    # TAB 3: Batch Simulation & Data Export
    # =========================================================================
    with tab_batch:
        st.subheader("Batch Grid Simulation & CSV Export")
        st.markdown(
            "Execute multi-point parametric sweeps across concentration and dosage grids. "
            "Simulated data can be explored interactively or downloaded as a publication-ready CSV."
        )

        b_col1, b_col2, b_col3 = st.columns(3)

        if system.system_id == "c28_mb":
            with b_col1:
                c0_min_batch = st.number_input("C₀ Min (mg/L)", value=30.0, min_value=1.0, max_value=1000.0, step=10.0)
                c0_max_batch = st.number_input("C₀ Max (mg/L)", value=600.0, min_value=10.0, max_value=2000.0, step=50.0)
            with b_col2:
                n_c0 = st.slider("Number of C₀ Grid Points", min_value=10, max_value=150, value=100, step=10)
                dosages_input = st.text_input("Dosages to Evaluate (g/L, comma-separated)", value="0.5, 1.0, 2.0")
            with b_col3:
                model_batch_choice = st.selectbox("Models to Simulate", ["All Models (Cell 15)", "Sips", "Langmuir", "Freundlich"])
        else:
            with b_col1:
                c0_min_batch = st.number_input("C₀ Min (mg/L)", value=100.0, min_value=50.0, max_value=800.0, step=25.0)
                c0_max_batch = st.number_input("C₀ Max (mg/L)", value=500.0, min_value=100.0, max_value=1000.0, step=50.0)
            with b_col2:
                n_c0 = st.slider("Number of C₀ Grid Points", min_value=5, max_value=50, value=25, step=5)
                dosages_input = st.text_input("Dosages to Evaluate (g/L, comma-separated)", value="5, 10, 20, 30, 35")
            with b_col3:
                model_batch_choice = "Shared Concentration-Aware"

        # Parse dosage list
        try:
            parsed_dosages = tuple(sorted(float(d.strip()) for d in dosages_input.split(",") if d.strip()))
        except ValueError:
            st.error("Please provide valid comma-separated numerical values for dosages.")
            st.stop()

        c0_grid = tuple(np.linspace(c0_min_batch, c0_max_batch, n_c0))

        # Run Batch Simulation
        model_arg = None if model_batch_choice.startswith("All") else model_batch_choice
        batch_df = get_cached_batch_prediction(
            _system=system,
            c0_tuple=c0_grid,
            dosage_tuple=parsed_dosages,
            model_name=model_arg,
            params=active_params
        )

        st.markdown(f"**Generated Simulation Grid:** `{len(batch_df):,}` condition evaluations.")

        # Data preview and download
        col_tbl, col_dl = st.columns([3, 1])
        with col_tbl:
            st.dataframe(batch_df, use_container_width=True, height=280)
        with col_dl:
            st.markdown("#### 📥 Export Data")
            csv_buffer = io.StringIO()
            batch_df.to_csv(csv_buffer, index=False)
            filename = f"{system.system_id}_mass_balance_predictions.csv"

            st.download_button(
                label=f"💾 Download CSV ({len(batch_df)} rows)",
                data=csv_buffer.getvalue(),
                file_name=filename,
                mime="text/csv",
                use_container_width=True,
                help="Download the complete batch dataset as a CSV file matching notebook exports."
            )
            st.caption(f"Filename: `{filename}`")

        # Batch Visualizations (Heatmap & Surface)
        st.markdown("---")
        st.markdown("#### 🗺️ Multi-Dimensional Response Surface")
        h_col1, h_col2 = st.columns(2)
        with h_col1:
            fig_hm = get_cached_batch_heatmap(batch_df, system.system_id, metric_col="Removal (%)")
            st.plotly_chart(fig_hm, use_container_width=True)
        with h_col2:
            fig_surf = get_cached_batch_surface(batch_df, metric_col="Removal (%)")
            st.plotly_chart(fig_surf, use_container_width=True)

    # =========================================================================
    # TAB 4: Scientific Audit & Reference
    # =========================================================================
    with tab_audit:
        st.subheader("Scientific Verification & Parameter Audit")

        # 1. Parameter Table
        st.markdown("#### 🔍 Model Parameters & Goodness-of-Fit Metrics")

        if system.system_id == "c28_mb":
            n_obs = len(system.get_experimental_data())
            rows = []
            for m_name in system.supported_models:
                m_data = active_params[m_name]
                p_dict = m_data['param_dict']
                k_params = len(p_dict)
                p_str = ", ".join([f"{k} = {v:.6f}" for k, v in p_dict.items()])
                adj_r2 = adjusted_r2(m_data['R_squared'], n_obs, k_params)
                aicc = aic_aicc(n_obs, k_params, m_data['SSE'])["AICc"]
                rows.append({
                    "Model": m_name,
                    "Fitted Parameters": p_str,
                    "k (params)": k_params,
                    "R²": f"{m_data['R_squared']:.6f}",
                    "Adj. R²": f"{adj_r2:.6f}" if adj_r2 is not None else "n/a",
                    "RMSE (mg/g)": f"{m_data['RMSE']:.6f}",
                    "SSE (mg/g)²": f"{m_data['SSE']:.6f}",
                    "AICc": f"{aicc:.3f}" if aicc is not None else "n/a",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption(
                f"n = {n_obs} experimental points. **Adjusted R²** and **AICc** penalise extra fitted "
                "parameters (Sips has 3, Langmuir/Freundlich have 2), so they're the fairer way to compare "
                "models of different complexity than plain R² alone. Lower AICc is better; differences "
                "under ~2 are not considered meaningful."
            )

            st.markdown("#### 🧪 Additional candidate isotherms (Temkin, Redlich-Peterson)")
            extra_results = get_cached_extra_isotherms(system, system.system_id)
            extra_rows = []
            for m_name, m_data in extra_results.items():
                p_dict = m_data['param_dict']
                k_params = len(p_dict)
                p_str = ", ".join([f"{k} = {v:.6f}" for k, v in p_dict.items()])
                adj_r2 = adjusted_r2(m_data['R_squared'], n_obs, k_params)
                aicc = aic_aicc(n_obs, k_params, m_data['SSE'])["AICc"]
                extra_rows.append({
                    "Model": m_name,
                    "Fitted Parameters": p_str,
                    "k (params)": k_params,
                    "R²": f"{m_data['R_squared']:.6f}",
                    "Adj. R²": f"{adj_r2:.6f}" if adj_r2 is not None else "n/a",
                    "RMSE (mg/g)": f"{m_data['RMSE']:.6f}",
                    "SSE (mg/g)²": f"{m_data['SSE']:.6f}",
                    "AICc": f"{aicc:.3f}" if aicc is not None else "n/a",
                })
            st.dataframe(pd.DataFrame(extra_rows), use_container_width=True, hide_index=True)
            st.caption(
                "Fitted live to the same 6 experimental (Ce, qe) points, for scientific comparison only -- "
                "not offered in the 'Select Equilibrium Model' dropdown above and not used for any "
                "prediction. Unlike Langmuir/Freundlich/Sips, these have no notebook-verified benchmark "
                "(the reference notebook never fit them), so only a live fit is shown, in both Parameter "
                "Mode settings. **Sips stays the model used for every prediction in this app** -- if these "
                "numbers suggest a different model deserves a closer look, that's a modelling decision for "
                "the project owner, not something this table changes on its own."
            )

            if param_mode == "Re-fit Models Dynamically" and refit_results is not None:
                st.markdown("##### ⚖️ Dynamic Re-fit vs. Benchmark Delta Table")
                bench_params = system.get_benchmark_parameters()
                comparison_df = system.compare_parameters(bench_params, refit_results)
                st.dataframe(comparison_df, use_container_width=True)

        else:
            shared_p = active_params['Shared Concentration-Aware']

            shared_rows = [
                {"Parameter": "a (Max Asymptote at C₀=100)", "Value": f"{shared_p['param_dict']['a']:.6f}", "Unit": "%"},
                {"Parameter": "b (Drop per 400 mg/L ΔC₀)", "Value": f"{shared_p['param_dict']['b']:.6f}", "Unit": "%"},
                {"Parameter": "k (Dose-Response Rate)", "Value": f"{shared_p['param_dict']['k']:.6f}", "Unit": "L/g"},
                {"Parameter": "R² (Coefficient of Determination)", "Value": f"{shared_p['R_squared']:.6f}", "Unit": "dimensionless"},
                {"Parameter": "RMSE", "Value": f"{shared_p['RMSE']:.6f}", "Unit": "%"},
                {"Parameter": "MAE", "Value": f"{shared_p['MAE']:.6f}", "Unit": "%"},
                {"Parameter": "MAPE", "Value": f"{shared_p['MAPE (%)']:.6f}", "Unit": "%"},
                {"Parameter": "CV R² (Leave-One-Dose-Out)", "Value": f"{active_params['CV']['R_squared']:.6f}", "Unit": "dimensionless"},
                {"Parameter": "CV RMSE", "Value": f"{active_params['CV']['RMSE']:.6f}", "Unit": "%"}
            ]
            st.dataframe(pd.DataFrame(shared_rows), use_container_width=True, hide_index=True)

            if param_mode == "Re-fit Models Dynamically" and refit_results is not None:
                st.markdown("##### ⚖️ Dynamic Re-fit vs. Benchmark Delta Table")
                bench_params = system.get_benchmark_parameters()
                comparison_df = system.compare_parameters(bench_params, refit_results)
                st.dataframe(comparison_df, use_container_width=True)

        # 2. Experimental Observations Table
        st.markdown("---")
        st.markdown("#### 📊 Underlying Experimental Observations")
        st.dataframe(system.get_experimental_data(), use_container_width=True)

        # 3. Discrepancy Education (Silversol only)
        if system.system_id == "silversol_pb":
            st.markdown("---")
            render_kumar_discrepancy_expander()

        # 4. Mathematical Model Formulations
        st.markdown("---")
        st.markdown("#### 📐 Mathematical Formulations & References")

        if system.system_id == "c28_mb":
            st.markdown(r"""
**Langmuir Isotherm:**
$$q_e = \frac{Q_{max} \cdot K_L \cdot C_e}{1 + K_L \cdot C_e}$$
Assumes monolayer adsorption onto a energetically homogeneous surface with no lateral interactions.

**Freundlich Isotherm:**
$$q_e = K_F \cdot C_e^{1/n_F}$$
Empirical formulation describing reversible adsorption on heterogeneous energetic surfaces ($n_F > 1$ denotes favorable adsorption).

**Sips Isotherm (Langmuir-Freundlich Hybrid):**
$$q_e = \frac{Q_s \cdot (K_s \cdot C_e)^{n_s}}{1 + (K_s \cdot C_e)^{n_s}}$$
Combines Langmuir monolayer saturation at high concentrations with Freundlich power-law heterogeneity at low concentrations.

**Batch Mass Balance:**
$$C_0 = C_e + D \cdot q_e(C_e)$$
Solved implicitly for $C_e \in [0, C_0]$ using Brent's method (`brentq`, `xtol=1e-12`).
""")
        else:
            st.markdown(r"""
**2D Concentration-Aware Dose-Response Model:**
$$R(D, C_0) = \left(a - b \frac{C_0 - 100}{400}\right) \left(1 - e^{-k D}\right)$$

Where:
- $D$: Adsorbent dosage [g/L], $D \ge 0$
- $C_0$: Initial lead concentration [mg/L]
- $a = 93.2104\%$: Maximum asymptotic removal capacity at $C_0 = 100$ mg/L
- $b = 4.3560\%$: Linear reduction in asymptotic saturation across the 100–500 mg/L range
- $k = 0.2565$ L/g: Unified dose-response rate constant

**Algebraic Equilibrium Derivation:**
$$C_e = C_0 \left(1 - \frac{R}{100}\right), \quad q_e = \frac{C_0 \cdot R}{100 \cdot D}$$
Preserves exact physical conservation of mass without relying on erroneous paper tables.
""")


if __name__ == "__main__":
    main()
