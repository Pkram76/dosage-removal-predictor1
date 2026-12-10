"""
Predictor tab for a pair with a published, validated response-surface model (Pair 6).

Unlike the quadratic surrogates in ui/surrogate_view.py (fitted by this app to one
variable at a time), this evaluates the paper's own multi-factor equation exactly
as published (see models/published_bbd_model.py and pair.json "published_model").

Dosage stays the principal, adjustable input (central objective). The other three
factors (initial concentration, pH, contact time) are supporting: shown fixed at
the design's centre point by default, adjustable only in an optional expander.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import t as _student_t

from data.csv_pairs import DatasetPair
from models.published_bbd_model import PublishedBBDModel
from ui.visualizations import COLORS, RANK_EXPERIMENTAL, RANK_MODEL, _apply_clean_layout, _operating_point_trace, _band_trace

_STEP = {"A": 0.5, "B": 0.01, "C": 0.1, "D": 1.0}
_FMT = {"A": "{:.1f}", "B": "{:.2f}", "C": "{:.1f}", "D": "{:.0f}"}


def _sweep_figure(pair: DatasetPair, model: PublishedBBDModel, fixed: dict, b_sel: float,
                   r_sel: float, runs: pd.DataFrame, spec: dict, show_band: bool = True) -> go.Figure:
    lo, hi = model.range_of("B")
    grid = np.linspace(lo, hi, 200)
    pred = np.array([model.predict(A=fixed["A"], B=b, C=fixed["C"], D=fixed["D"]) for b in grid])

    fig = go.Figure()

    # Band width from the paper's OWN already-published residual standard
    # deviation / ANOVA residual d.f. (4_fit_statistics.csv, 3_anova.csv) —
    # nothing refit here, consistent with this pair's "evaluated as reported"
    # model. Converted to a 90% interval (t-based) to match the 5th/95th-
    # percentile "90% band" convention used for Pairs 1, 2 and 4.
    has_band_data = spec.get("std_dev_reported") is not None and spec.get("residual_df")
    half_width = (_student_t.ppf(0.95, df=spec["residual_df"]) * spec["std_dev_reported"]
                  if has_band_data else 0.0)
    if show_band and has_band_data:
        fig.add_trace(_band_trace(
            grid, pred - half_width, pred + half_width,
            color="rgba(37, 99, 235, 0.15)",
            name="90% band (paper's reported residual std. dev.)",
        ))

    fig.add_trace(go.Scatter(
        x=runs["dose_g_per_100mL"], y=runs["removal_pct"], mode="markers", name="Measured BBD runs",
        legendrank=RANK_EXPERIMENTAL,
        marker=dict(color=COLORS["experimental"], size=9, line=dict(color="white", width=1.5), opacity=0.75),
        hovertemplate="<b>Measured run</b><br>Dosage: %{x:.3g} g/100 mL<br>Removal: %{y:.3g}%<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=grid, y=pred, mode="lines",
        name=f"Published model (R² = {model.r2_against(runs):.3f} vs. all 29 runs)",
        legendrank=RANK_MODEL, line=dict(color=COLORS["sips"], width=3),
        hovertemplate="<b>Model at current fixed conditions</b><br>Dosage: %{x:.3g} g/100 mL"
                      "<br>Removal: %{y:.3g}%<extra></extra>",
    ))
    if (pred > 100).any():
        fig.add_hrect(y0=100, y1=max(105, float(pred.max()) + 1), fillcolor="rgba(239,68,68,0.08)",
                      line_width=0, layer="below",
                      annotation_text="above 100 % — not physical", annotation_position="top left",
                      annotation_font=dict(size=10, color="#B91C1C"))
    fig.add_trace(_operating_point_trace(
        b_sel, r_sel, f"  R={r_sel:.1f}%",
        "<b>Selected condition</b><br>Dosage: %{x:.3g} g/100 mL<br>Removal: %{y:.3g}%<extra></extra>",
        right=b_sel < lo + 0.6 * (hi - lo),
    ))
    subtitle = (f"C₀={fixed['A']:g} mg/L · pH={fixed['C']:g} · t={fixed['D']:g} min held fixed "
                "· measured points vary all 4 factors together")
    band_lo = pred.min() - half_width if (show_band and has_band_data) else pred.min()
    band_hi = pred.max() + half_width if (show_band and has_band_data) else pred.max()
    data_lo = min(float(band_lo), float(runs["removal_pct"].min()))
    data_hi = max(float(band_hi), float(runs["removal_pct"].max()))
    y_lo = max(0.0, 5 * ((data_lo - 5) // 5))
    y_hi = max(105.0, data_hi + 3) if data_hi > 100 else data_hi + 5
    return _apply_clean_layout(
        fig, "Removal % vs adsorbent dosage", subtitle,
        "Adsorbent dosage (g/100 mL)", "Removal (%)",
        y_range=[y_lo, y_hi],
    )


def _parity_figure(runs: pd.DataFrame) -> go.Figure:
    lo = min(runs["removal_pct"].min(), runs["removal_pct_model"].min()) - 2
    hi = max(runs["removal_pct"].max(), runs["removal_pct_model"].max()) + 2
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect agreement", legendrank=RANK_MODEL,
        line=dict(color="#94A3B8", width=1.5, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=runs["removal_pct"], y=runs["removal_pct_model"], mode="markers", name="BBD run",
        legendrank=RANK_EXPERIMENTAL,
        marker=dict(color=COLORS["experimental"], size=10, line=dict(color="white", width=1.5)),
        text=runs["run"], hovertemplate="<b>Run %{text}</b><br>Actual: %{x:.3g}%"
                                        "<br>Model (paper): %{y:.3g}%<extra></extra>",
    ))
    return _apply_clean_layout(
        fig, "Model parity: actual vs. published-model removal",
        "all 29 Box–Behnken runs · points on the dashed line are exact matches",
        "Actual removal (%)", "Model-predicted removal (%, from the paper's own fit)",
    )


def _nearest_run(runs: pd.DataFrame, fixed: dict, b_sel: float) -> pd.Series:
    d2 = ((runs["c0_mg_L"] - fixed["A"]) / 45) ** 2 + ((runs["dose_g_per_100mL"] - b_sel) / 1.5) ** 2 \
         + ((runs["pH"] - fixed["C"]) / 3) ** 2 + ((runs["contact_time_min"] - fixed["D"]) / 210) ** 2
    return runs.iloc[int(np.argmin(d2))]


def render_published_model_tab(pair: DatasetPair, model: PublishedBBDModel, runs_key: str):
    runs = pair.load_dataset(runs_key)
    spec = pair.meta["published_model"]

    b_lo, b_hi = model.range_of("B")
    b_sel = st.slider(
        "Adsorbent dosage (g/100 mL)", min_value=b_lo, max_value=b_hi,
        value=float(model.center_values()["B"]), step=_STEP["B"], key=f"pub_B_{pair.pair_id}",
        help="The design's measured range (0.5–2 g/100 mL = 5–20 g/L).",
    )

    fixed = {"A": model.center_values()["A"], "C": model.center_values()["C"], "D": model.center_values()["D"]}
    with st.expander("⚙️ Change fixed conditions (initial concentration, pH, contact time)", expanded=False):
        c1, c2, c3 = st.columns(3)
        fixed["A"] = c1.slider("Initial conc. C₀ (mg/L)", *model.range_of("A"), value=fixed["A"],
                               step=_STEP["A"], key=f"pub_A_{pair.pair_id}")
        fixed["C"] = c2.slider("pH", *model.range_of("C"), value=fixed["C"],
                               step=_STEP["C"], key=f"pub_C_{pair.pair_id}")
        fixed["D"] = c3.slider("Contact time (min)", *model.range_of("D"), value=fixed["D"],
                               step=_STEP["D"], key=f"pub_D_{pair.pair_id}")

    r_raw = model.predict(A=fixed["A"], B=b_sel, C=fixed["C"], D=fixed["D"])
    r_show = min(max(r_raw, 0.0), 100.0)

    cols = st.columns(4)
    cols[0].metric("Predicted removal", f"{r_show:.1f} %",
                   delta="capped at 100 %" if r_raw > 100 else None, delta_color="off")
    dose_g_L = b_sel * 10.0
    ce = fixed["A"] * (1 - r_show / 100)
    qe = fixed["A"] * (r_show / 100) / dose_g_L
    cols[1].metric("Cₑ – mass balance ‡", f"{ce:.2f} mg/L",
                   help="From the predicted removal: C₀ × (1 − R/100).")
    cols[2].metric("qₑ – mass balance ‡", f"{qe:.2f} mg/g",
                   help="From the predicted removal: C₀ × (R/100) ÷ D, D in g/L.")
    nearest = _nearest_run(runs, fixed, b_sel)
    cols[3].metric("Nearest measured run", f"Run {int(nearest['run'])}: {nearest['removal_pct']:g} %",
                   delta=f"model there: {nearest['removal_pct_model']:.1f} % "
                         f"(residual {nearest['residual_pct']:+.2f})", delta_color="off")

    if r_raw > 100:
        st.warning(f"⚠️ The published model gives **{r_raw:.1f} %** at this combination of conditions, "
                   "above 100 %. This happens at the edges of the design space (about a fifth of it); "
                   "shown capped at 100 %.")

    show_band = st.checkbox(
        "Show uncertainty band (90% interval)", value=True, key=f"band_toggle_{pair.pair_id}",
        help="Width comes from the paper's own reported residual standard deviation "
             "(4_fit_statistics.csv / 3_anova.csv) — not a refit by this app.",
    )

    st.plotly_chart(_sweep_figure(pair, model, fixed, b_sel, r_show, runs, spec, show_band),
                    use_container_width=True, key=f"pubfig_{pair.pair_id}")

    with st.expander("📐 Published model and fit quality", expanded=False):
        st.markdown(
            f"**R² (paper, all 29 runs):** {spec['r2_reported']:.4f} · "
            f"**Adjusted R²:** {spec['adj_r2_reported']:.4f} · "
            f"**Predicted R²:** {spec['pred_r2_reported']:.4f}"
        )
        st.plotly_chart(_parity_figure(runs), use_container_width=True, key=f"parity_{pair.pair_id}")
        st.caption(spec["coefficient_source_note"])
        st.markdown(
            "This is the paper's own quadratic response-surface equation in actual units, "
            "evaluated exactly as given — nothing is fitted by this app. "
            "‡ Cₑ/qₑ are calculated from the predicted removal by mass balance, assuming the paper's "
            "100 mL batch volume (as the file's own derived-qₑ column states)."
        )
        if spec.get("std_dev_reported") is not None and spec.get("residual_df"):
            st.caption(
                f"The shaded 90% band on the chart above uses the paper's own reported residual "
                f"standard deviation (Std. Dev. = {spec['std_dev_reported']:g}, residual d.f. = "
                f"{spec['residual_df']}) — not a refit by this app. {spec['std_dev_source_note']}"
            )
