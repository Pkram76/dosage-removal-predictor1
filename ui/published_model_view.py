"""
Predictor tab for a pair with a published, validated response-surface model
(Pair 6: Box-Behnken; Pair 7: Central Composite Design).

Unlike the quadratic surrogates in ui/surrogate_view.py (fitted by this app to one
variable at a time), this evaluates the paper's own multi-factor equation exactly
as published (see models/published_bbd_model.py and pair.json "published_model").

Dosage stays the principal, adjustable input (central objective) -- whichever
factor code pair.json names as "principal_factor". The other three factors are
supporting: shown fixed at the design's centre point by default, adjustable only
in an optional expander. Everything factor-specific (label, slider step/format,
measured range, a dosage unit conversion if the file's dosage isn't already in
g/L) is read from pair.json, so this view needs no pair-specific code.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import t as _student_t

from data.csv_pairs import DatasetPair
from models.published_bbd_model import PublishedBBDModel
from ui.visualizations import COLORS, RANK_EXPERIMENTAL, RANK_MODEL, _apply_clean_layout, _operating_point_trace, _band_trace

_DEFAULT_MASS_BALANCE_NOTE = (
    "‡ Cₑ/qₑ are calculated from the predicted removal by mass balance: "
    "Cₑ = C₀ × (1 − R/100), qₑ = C₀ × (R/100) ÷ D, with D in g/L."
)


def _factor_step(spec: dict, code: str) -> float:
    f = spec["factors"][code]
    if "step" in f:
        return float(f["step"])
    return (float(f["high"]) - float(f["low"])) / 100.0


def _factor_fmt(spec: dict, code: str) -> str:
    return spec["factors"][code].get("fmt", "{:.2f}")


def _with_model_columns(runs: pd.DataFrame, model: PublishedBBDModel) -> pd.DataFrame:
    """Attach the model's own prediction (and residual) to a copy of the runs table,
    computed fresh from the paper's own equation -- never assumed to be a stored column."""
    runs = runs.copy()
    runs["removal_pct_model"] = model.predict_df(runs)
    if "removal_pct" in runs.columns:
        runs["residual_pct"] = runs["removal_pct"] - runs["removal_pct_model"]
    return runs


def _sweep_figure(model: PublishedBBDModel, fixed: dict, sel: float, r_sel: float,
                   runs: pd.DataFrame, spec: dict, show_band: bool = True) -> go.Figure:
    principal = model.principal_factor
    p_factor = model.factors[principal]
    lo, hi = model.range_of(principal)
    grid = np.linspace(lo, hi, 200)
    values = dict(fixed)
    pred = np.array([model.predict(**{**values, principal: v}) for v in grid])

    fig = go.Figure()

    has_band_data = spec.get("std_dev_reported") is not None and spec.get("residual_df")
    half_width = (_student_t.ppf(0.95, df=spec["residual_df"]) * spec["std_dev_reported"]
                  if has_band_data else 0.0)
    if show_band and has_band_data:
        fig.add_trace(_band_trace(
            grid, pred - half_width, pred + half_width,
            color="rgba(37, 99, 235, 0.15)",
            name="90% band (residual std. dev., see note below)",
        ))

    x_col = p_factor["column"]
    unit_label = p_factor["label"]
    fig.add_trace(go.Scatter(
        x=runs[x_col], y=runs["removal_pct"], mode="markers", name="Measured runs",
        legendrank=RANK_EXPERIMENTAL,
        marker=dict(color=COLORS["experimental"], size=9, line=dict(color="white", width=1.5), opacity=0.75),
        hovertemplate=f"<b>Measured run</b><br>{unit_label}: " + "%{x:.3g}<br>Removal: %{y:.3g}%<extra></extra>",
    ))
    n_runs = len(runs)
    fig.add_trace(go.Scatter(
        x=grid, y=pred, mode="lines",
        name=f"Published model (R² = {model.r2_against(runs):.3f} vs. all {n_runs} runs)",
        legendrank=RANK_MODEL, line=dict(color=COLORS["sips"], width=3),
        hovertemplate=f"<b>Model at current fixed conditions</b><br>{unit_label}: "
                      + "%{x:.3g}<br>Removal: %{y:.3g}%<extra></extra>",
    ))
    if (pred > 100).any():
        fig.add_hrect(y0=100, y1=max(105, float(pred.max()) + 1), fillcolor="rgba(239,68,68,0.08)",
                      line_width=0, layer="below",
                      annotation_text="above 100 % — not physical", annotation_position="top left",
                      annotation_font=dict(size=10, color="#B91C1C"))
    if (pred < 0).any():
        fig.add_hrect(y0=min(-5, float(pred.min()) - 1), y1=0, fillcolor="rgba(239,68,68,0.08)",
                      line_width=0, layer="below",
                      annotation_text="below 0 % — not physical", annotation_position="bottom left",
                      annotation_font=dict(size=10, color="#B91C1C"))
    fig.add_trace(_operating_point_trace(
        sel, r_sel, f"  R={r_sel:.1f}%",
        f"<b>Selected condition</b><br>{unit_label}: " + "%{x:.3g}<br>Removal: %{y:.3g}%<extra></extra>",
        right=sel < lo + 0.6 * (hi - lo),
    ))
    fixed_bits = ", ".join(
        f"{model.factors[code]['label'].split(' (')[0]}={fixed[code]:g}"
        for code in model.factors if code != principal
    )
    subtitle = f"{fixed_bits} held fixed · measured points vary all factors together"
    band_lo = pred.min() - half_width if (show_band and has_band_data) else pred.min()
    band_hi = pred.max() + half_width if (show_band and has_band_data) else pred.max()
    data_lo = min(float(band_lo), float(runs["removal_pct"].min()))
    data_hi = max(float(band_hi), float(runs["removal_pct"].max()))
    y_lo = max(0.0, 5 * ((data_lo - 5) // 5))
    y_hi = max(105.0, data_hi + 3) if data_hi > 100 else data_hi + 5
    return _apply_clean_layout(
        fig, "Removal % vs adsorbent dosage", subtitle,
        unit_label, "Removal (%)",
        y_range=[y_lo, y_hi],
    )


def _parity_figure(runs: pd.DataFrame, n_runs: int) -> go.Figure:
    lo = min(runs["removal_pct"].min(), runs["removal_pct_model"].min()) - 2
    hi = max(runs["removal_pct"].max(), runs["removal_pct_model"].max()) + 2
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect agreement", legendrank=RANK_MODEL,
        line=dict(color="#94A3B8", width=1.5, dash="dash"),
    ))
    text = runs["run"] if "run" in runs.columns else pd.Series(range(1, len(runs) + 1))
    fig.add_trace(go.Scatter(
        x=runs["removal_pct"], y=runs["removal_pct_model"], mode="markers", name="Design run",
        legendrank=RANK_EXPERIMENTAL,
        marker=dict(color=COLORS["experimental"], size=10, line=dict(color="white", width=1.5)),
        text=text, hovertemplate="<b>Run %{text}</b><br>Actual: %{x:.3g}%"
                                  "<br>Model (paper): %{y:.3g}%<extra></extra>",
    ))
    return _apply_clean_layout(
        fig, "Model parity: actual vs. published-model removal",
        f"all {n_runs} runs · points on the dashed line are exact matches",
        "Actual removal (%)", "Model-predicted removal (%, from the paper's own fit)",
    )


def _contour_figure(model: PublishedBBDModel, x_code: str, y_code: str, fixed_other: dict,
                     current: dict, n: int = 45) -> go.Figure:
    """Removal % over a grid of two chosen factors, holding the rest at `fixed_other`."""
    x_lo, x_hi = model.range_of(x_code)
    y_lo, y_hi = model.range_of(y_code)
    x_label = model.factors[x_code]["label"]
    y_label = model.factors[y_code]["label"]
    xs = np.linspace(x_lo, x_hi, n)
    ys = np.linspace(y_lo, y_hi, n)
    z = np.empty((len(ys), len(xs)))
    for j, yv in enumerate(ys):
        for i, xv in enumerate(xs):
            z[j, i] = model.predict(**{**fixed_other, x_code: xv, y_code: yv})

    fig = go.Figure(go.Contour(
        x=xs, y=ys, z=z, colorscale="Viridis",
        contours=dict(showlabels=True, labelfont=dict(size=10, color="white")),
        colorbar=dict(title="Removal (%)"),
        hovertemplate=f"{x_label}: " + "%{x:.3g}<br>" + f"{y_label}: " + "%{y:.3g}<br>Removal: %{z:.2f}%<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[current[x_code]], y=[current[y_code]], mode="markers", name="Current selection",
        marker=dict(symbol="diamond", size=15, color="white", line=dict(color="#1E293B", width=2)),
        hovertemplate=f"<b>Current selection</b><br>{x_label}: " + "%{x:.3g}<br>"
                      + f"{y_label}: " + "%{y:.3g}<extra></extra>",
    ))
    other_bits = ", ".join(
        f"{model.factors[c]['label'].split(' (')[0]}={fixed_other[c]:g}"
        for c in model.factors if c not in (x_code, y_code)
    )
    subtitle = f"{other_bits} held at your current selection" if other_bits else "all other factors fixed"
    return _apply_clean_layout(fig, "Two-factor sensitivity: removal % contour", subtitle, x_label, y_label)


def _nearest_run(runs: pd.DataFrame, model: PublishedBBDModel, selected: dict) -> pd.Series:
    d2 = np.zeros(len(runs))
    for code, f in model.factors.items():
        lo, hi = float(f["low"]), float(f["high"])
        rng = (hi - lo) or 1.0
        d2 = d2 + ((runs[f["column"]] - selected[code]) / rng) ** 2
    return runs.iloc[int(np.argmin(d2))]


def render_published_model_tab(pair: DatasetPair, model: PublishedBBDModel, runs_key: str):
    raw_runs = pair.load_dataset(runs_key)
    runs = _with_model_columns(raw_runs, model)
    spec = pair.meta["published_model"]
    principal = model.principal_factor
    p_factor = model.factors[principal]

    p_lo, p_hi = model.range_of(principal)
    sel = st.slider(
        p_factor["label"], min_value=p_lo, max_value=p_hi,
        value=float(model.center_values()[principal]), step=_factor_step(spec, principal),
        key=f"pub_{principal}_{pair.pair_id}",
        help="The design's measured range.",
    )

    other_codes = [c for c in model.factors if c != principal]
    fixed = {c: model.center_values()[c] for c in other_codes}
    with st.expander(
        "⚙️ Change fixed conditions (" + ", ".join(model.factors[c]["label"] for c in other_codes) + ")",
        expanded=False,
    ):
        cols = st.columns(len(other_codes))
        for col, code in zip(cols, other_codes):
            fixed[code] = col.slider(
                model.factors[code]["label"], *model.range_of(code), value=fixed[code],
                step=_factor_step(spec, code), key=f"pub_{code}_{pair.pair_id}",
            )

    r_raw = model.predict(**{**fixed, principal: sel})
    r_show = min(max(r_raw, 0.0), 100.0)

    cols = st.columns(4)
    cols[0].metric("Predicted removal", f"{r_show:.1f} %",
                   delta="capped at 100 %" if r_raw > 100 else None, delta_color="off")
    dose_g_L = sel * float(p_factor.get("dose_to_g_L", 1.0))
    c0 = fixed.get("A", p_factor.get("c0_reference"))  # A is initial concentration for both current pairs
    ce = c0 * (1 - r_show / 100) if c0 is not None else None
    qe = c0 * (r_show / 100) / dose_g_L if c0 is not None else None
    if ce is not None:
        cols[1].metric("Cₑ – mass balance ‡", f"{ce:.2f} mg/L",
                       help="From the predicted removal: C₀ × (1 − R/100).")
        cols[2].metric("qₑ – mass balance ‡", f"{qe:.2f} mg/g",
                       help="From the predicted removal: C₀ × (R/100) ÷ D, D in g/L.")
    selected = {**fixed, principal: sel}
    nearest = _nearest_run(runs, model, selected)
    nearest_label = f"Run {int(nearest['run'])}" if "run" in runs.columns else "Nearest run"
    cols[3].metric("Nearest measured run", f"{nearest_label}: {nearest['removal_pct']:g} %",
                   delta=f"model there: {nearest['removal_pct_model']:.1f} % "
                         f"(residual {nearest['residual_pct']:+.2f})", delta_color="off")

    if r_raw > 100:
        st.warning(f"⚠️ The published model gives **{r_raw:.1f} %** at this combination of conditions, "
                   "above 100 %. This happens at the edges of the design space; shown capped at 100 %.")
    elif r_raw < 0:
        st.warning(f"⚠️ The published model gives **{r_raw:.1f} %** at this combination of conditions, "
                   "below 0 %. This happens at the edges of the design space; shown capped at 0 %.")

    show_band = st.checkbox(
        "Show uncertainty band (90% interval)", value=True, key=f"band_toggle_{pair.pair_id}",
        help="Width comes from a residual standard deviation -- see the note below the chart "
             "for whether it is the paper's own reported figure or computed from the paper's "
             "equation against its own runs.",
    )

    n_runs = len(runs)
    st.plotly_chart(_sweep_figure(model, fixed, sel, r_show, runs, spec, show_band),
                    use_container_width=True, key=f"pubfig_{pair.pair_id}")

    with st.expander("📐 Published model and fit quality", expanded=False):
        fit_line = (
            f"**R² (paper, all {n_runs} runs):** {spec['r2_reported']:.4f} · "
            f"**Adjusted R²:** {spec['adj_r2_reported']:.4f}"
        )
        if spec.get("pred_r2_reported") is not None:
            fit_line += f" · **Predicted R²:** {spec['pred_r2_reported']:.4f}"
        st.markdown(fit_line)
        st.plotly_chart(_parity_figure(runs, n_runs), use_container_width=True, key=f"parity_{pair.pair_id}")
        if spec.get("coefficient_source_note"):
            st.caption(spec["coefficient_source_note"])
        st.markdown(
            "This is the paper's own quadratic response-surface equation, "
            "evaluated exactly as given — nothing is fitted by this app. "
            + spec.get("mass_balance_note", _DEFAULT_MASS_BALANCE_NOTE)
        )
        if spec.get("std_dev_reported") is not None and spec.get("residual_df"):
            st.caption(
                f"The shaded 90% band on the chart above uses a residual standard deviation of "
                f"{spec['std_dev_reported']:g} (residual d.f. = {spec['residual_df']}). "
                f"{spec.get('std_dev_source_note', '')}"
            )

    with st.expander("🗺️ Two-factor sensitivity (contour)", expanded=False):
        st.markdown(
            "See how removal % responds when **two** factors vary together, instead of just "
            f"{p_factor['label'].split(' (')[0]} on its own above. The other two factors stay at "
            "whatever you've currently set them to (the main slider and the panel above)."
        )
        factor_codes = list(model.factors.keys())
        factor_label_of = lambda c: model.factors[c]["label"]
        xy_cols = st.columns(2)
        x_code = xy_cols[0].selectbox(
            "Horizontal axis", factor_codes, index=factor_codes.index(principal),
            format_func=factor_label_of, key=f"contour_x_{pair.pair_id}",
        )
        y_default_idx = next((i for i, c in enumerate(factor_codes) if c != x_code), 0)
        y_code = xy_cols[1].selectbox(
            "Vertical axis", factor_codes, index=y_default_idx,
            format_func=factor_label_of, key=f"contour_y_{pair.pair_id}",
        )
        if x_code == y_code:
            st.warning("Pick two different factors to see a contour.")
        else:
            current_point = {**fixed, principal: sel}
            fixed_other = {c: current_point[c] for c in model.factors if c not in (x_code, y_code)}
            st.plotly_chart(
                _contour_figure(model, x_code, y_code, fixed_other, current_point),
                use_container_width=True, key=f"contour_{pair.pair_id}",
            )
