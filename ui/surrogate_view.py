"""
Surrogate Predictor tab for CSV pairs that declare quadratic surrogates (Pair 4).

Dosage → removal % is the principal surrogate (central objective). Initial
concentration and contact time get their own one-variable surrogates as
supporting views; they are separate curves, not extra inputs to the dosage one.
"""

from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.csv_pairs import DatasetPair, STANDARD_LABELS
from models.quadratic_surrogate import QuadraticSurrogate
from models.uncertainty import mc_param_draws, percentile_band
from ui.visualizations import (
    COLORS, RANK_EXPERIMENTAL, RANK_MODEL, _apply_clean_layout, _operating_point_trace, _band_trace,
)

_X_INFO = {
    "dose_g_L": {"symbol": "D", "unit": "g/L", "step": 0.01, "fmt": "{:.2f}"},
    "c0_mg_L": {"symbol": "C₀", "unit": "mg/L", "step": 0.5, "fmt": "{:.1f}"},
    "contact_time_min": {"symbol": "t", "unit": "min", "step": 1.0, "fmt": "{:.0f}"},
}


def _surrogate_figure(pair: DatasetPair, s: QuadraticSurrogate, x_sel: float, r_sel: float,
                      title: str, show_band: bool = True) -> go.Figure:
    lo, hi = s.x_range
    grid = np.linspace(lo, hi, 300)
    pred = s.predict(grid)
    fig = go.Figure()
    if show_band:
        draws = mc_param_draws(s.coeffs, s.cov, n_draws=1500)
        curves_mc = np.array([b0 + b1 * grid + b2 * grid ** 2 for b0, b1, b2 in draws])
        lo_y, hi_y = percentile_band(curves_mc)
        fig.add_trace(_band_trace(
            grid, lo_y, hi_y, color='rgba(37, 99, 235, 0.15)', name="90% band",
        ))
    fig.add_trace(go.Scatter(
        x=s.x, y=s.y, mode="markers", name="Measured (from file)", legendrank=RANK_EXPERIMENTAL,
        marker=dict(color=COLORS["experimental"], size=11, line=dict(color="white", width=1.5)),
        hovertemplate="<b>Measured</b><br>x: %{x:.4g}<br>Removal: %{y:.4g}%<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=grid, y=pred, mode="lines", name=f"Quadratic surrogate (R² = {s.stats['R2']:.3f})",
        legendrank=RANK_MODEL, line=dict(color=COLORS["sips"], width=3),
        hovertemplate="<b>Surrogate</b><br>x: %{x:.4g}<br>Removal: %{y:.4g}%<extra></extra>",
    ))
    if (pred > 100).any():
        fig.add_hrect(y0=100, y1=max(105, float(pred.max()) + 1), fillcolor="rgba(239,68,68,0.08)",
                      line_width=0, layer="below",
                      annotation_text="above 100 % — not physical", annotation_position="top left",
                      annotation_font=dict(size=10, color="#B91C1C"))
    fig.add_trace(_operating_point_trace(
        x_sel, r_sel, f"  R={r_sel:.1f}%",
        "<b>Selected condition</b><br>x: %{x:.4g}<br>Removal: %{y:.4g}%<extra></extra>",
        right=x_sel < lo + 0.6 * (hi - lo),
    ))
    info = _X_INFO[s.x_name]
    return _apply_clean_layout(
        fig, title,
        f"{pair.pollutants[next(iter(pair.pollutants))]} on {pair.meta.get('adsorbent', '').split(' (')[0]}"
        f" · surrogate valid only inside {lo:g}–{hi:g} {info['unit']}",
        STANDARD_LABELS[s.x_name], "Removal (%)",
        y_range=[0, max(105, float(pred.max()) + 3)],
    )


def _stats_table(surrogates: List[QuadraticSurrogate]) -> pd.DataFrame:
    rows = []
    for s in surrogates:
        info = _X_INFO[s.x_name]
        rows.append({
            "Surrogate": s.label,
            "Equation": s.equation(info["symbol"]),
            "Range": f"{s.x_range[0]:g}–{s.x_range[1]:g} {info['unit']}",
            "Points": s.stats["n"],
            "R²": round(s.stats["R2"], 4),
            "Adj. R²": round(s.stats["adj_R2"], 4),
            "Leave-one-out R²": round(s.stats["LOO_R2"], 4),
            "Max |residual| (%)": round(s.stats["max_abs_residual"], 2),
            "AICc": round(s.stats["AICc"], 2) if s.stats["AICc"] is not None else "n/a",
        })
    return pd.DataFrame(rows)


def _conditions_text(pair: DatasetPair, dataset: str, x_name: str) -> str:
    df = pair.load_dataset(dataset)
    parts = []
    for col, unit in (("c0_mg_L", "mg/L"), ("dose_g_L", "g/L"), ("pH", ""),
                      ("contact_time_min", "min"), ("volume_mL", "mL")):
        if col in df.columns and col != x_name and df[col].nunique() == 1:
            label = STANDARD_LABELS[col].split(" (")[0]
            parts.append(f"{label} {df[col].iloc[0]:g}{(' ' + unit) if unit else ''}")
    return "Held fixed: " + " · ".join(parts)


def _render_one(pair: DatasetPair, s: QuadraticSurrogate, principal: bool, show_band: bool = True):
    info = _X_INFO[s.x_name]
    lo, hi = s.x_range
    measured = pair.load_dataset(s.dataset)
    default = float(np.median(s.x))
    opt = pair.meta.get("reported_optimum", {})
    if s.x_name == "dose_g_L" and "dose_g_per_100mL" in opt:
        default = opt["dose_g_per_100mL"] * 10.0
    elif s.x_name in opt:
        default = float(opt[s.x_name])
    default = min(max(default, lo), hi)

    x_sel = st.slider(
        f"{STANDARD_LABELS[s.x_name]}", min_value=float(lo), max_value=float(hi),
        value=float(default), step=info["step"], key=f"sur_{pair.pair_id}_{s.x_name}",
        help="Limited to the measured range: the surrogate is not used for extrapolation.",
    )
    r_raw = float(s.predict(x_sel))
    r_show = min(max(r_raw, 0.0), 100.0)
    st.caption(_conditions_text(pair, s.dataset, s.x_name))

    cols = st.columns(4)
    cols[0].metric("Predicted removal", f"{r_show:.1f} %",
                   delta="capped at 100 %" if r_raw > 100 else None, delta_color="off")
    df_full = measured.copy()
    if {"c0_mg_L", "dose_g_L"} <= set(df_full.columns):
        c0 = float(df_full["c0_mg_L"].iloc[0]) if s.x_name != "c0_mg_L" else x_sel
        dose = float(df_full["dose_g_L"].iloc[0]) if s.x_name != "dose_g_L" else x_sel
        ce = c0 * (1 - r_show / 100)
        qe = c0 * (r_show / 100) / dose
        sym = "ₜ" if s.x_name == "contact_time_min" else "ₑ"
        cols[1].metric(f"C{sym} – mass balance ‡", f"{ce:.2f} mg/L",
                       help="From the predicted removal: C₀ × (1 − R/100).")
        cols[2].metric(f"q{sym} – mass balance ‡", f"{qe:.2f} mg/g",
                       help="From the predicted removal: C₀ × (R/100) ÷ D.")
    idx = int(np.argmin(np.abs(s.x - x_sel)))
    cols[3].metric("Nearest measured point",
                   f"{s.y[idx]:g} % at {info['fmt'].format(s.x[idx])} {info['unit']}",
                   delta=f"surrogate {float(s.predict(s.x[idx])) - s.y[idx]:+.2f} % there",
                   delta_color="off")
    if r_raw > 100:
        st.warning(f"⚠️ The quadratic surrogate gives **{r_raw:.1f} %** here, above 100 %, which is "
                   "physically impossible. A parabola cannot level off like a real uptake curve; "
                   "the value is shown capped at 100 %. Treat this region with caution.")

    title = ("Removal % vs adsorbent dosage (principal)" if principal
             else f"Removal % vs {STANDARD_LABELS[s.x_name].split(' (')[0][:1].lower() + STANDARD_LABELS[s.x_name].split(' (')[0][1:]}")
    st.plotly_chart(_surrogate_figure(pair, s, x_sel, r_show, title, show_band=show_band), use_container_width=True,
                    key=f"surfig_{pair.pair_id}_{s.x_name}")


def render_surrogate_tab(pair: DatasetPair, surrogates: List[QuadraticSurrogate]):
    principal = [s for s in surrogates if s.dataset == pair.meta.get("primary_dataset")]
    others = [s for s in surrogates if s not in principal]

    show_band = st.checkbox(
        "Show uncertainty band (90% interval)", value=True,
        help="A shaded region around each surrogate curve showing how much the prediction could "
             "reasonably shift, given the uncertainty in its least-squares fit.",
        key=f"band_toggle_{pair.pair_id}",
    )

    st.subheader("Dosage → removal % (principal)")
    for s in principal:
        _render_one(pair, s, principal=True, show_band=show_band)
        opt = pair.meta.get("reported_optimum")
        if opt and "dose_g_per_100mL" in opt:
            d_opt = opt["dose_g_per_100mL"] * 10.0
            st.info(
                f"📌 **Paper's reported optimum:** {opt['removal_pct']} % at pH {opt['pH']}, "
                f"{opt['contact_time_min']} min, C₀ {opt['c0_mg_L']} mg/L, "
                f"{opt['dose_g_per_100mL']} g/100 mL ({d_opt:g} g/L). "
                f"Surrogate at {d_opt:g} g/L: **{float(s.predict(d_opt)):.1f} %**. "
                f"Highest point of the surrogate curve: "
                f"{s.vertex()[1]:.1f} % at {s.vertex()[0]:.2f} g/L.")

    if others:
        st.markdown("---")
        st.subheader("Supporting surrogates")
        st.caption("Separate one-variable curves for understanding the process. "
                   "They are not extra inputs to the dosage prediction.")
        cols = st.columns(len(others))
        for col, s in zip(cols, others):
            with col:
                st.markdown(f"**{s.label}**")
                _render_one(pair, s, principal=False, show_band=show_band)

    with st.expander("📐 Surrogate equations and fit quality", expanded=False):
        st.dataframe(_stats_table(surrogates), use_container_width=True, hide_index=True)
        st.markdown(
            "Each surrogate is an ordinary least-squares quadratic **R = b₀ + b₁x + b₂x²** fitted to "
            "one one-variable study, with the other conditions held at that study's values. "
            "Leave-one-out R² refits without each point in turn and predicts it; it shows how "
            "well the curve does on a point it has not seen. With 5 points per study, treat these "
            "as interpolation tools inside the measured range, not mechanistic models. "
            "AICc (corrected for so few points) is comparable across these surrogates since they "
            "all have the same 3 parameters; lower is better. "
            "‡ Cₑ/qₑ are calculated from the predicted removal by mass balance.")


def render_reference_raw_tab(pair: DatasetPair, key: str):
    """
    Reference file that is not a single rectangular table (role 'reference_raw'):
    one or more tables stacked in the same CSV, separated by a blank line.
    Shown as-is, split only for display; the file itself is never modified.
    """
    from io import StringIO

    def _read_block(block: str):
        try:
            return pd.read_csv(StringIO(block))
        except Exception:
            pass
        # Some rows carry one extra trailing comma (a phantom, always-empty last
        # field) beyond the header's column count. Harmless, but ragged for the
        # CSV parser; drop only that trailing empty field, row by row.
        lines = block.split("\n")
        n_cols = len(lines[0].split(","))
        fixed = [lines[0]]
        for line in lines[1:]:
            fields = line.split(",")
            while len(fields) > n_cols and fields[-1] == "":
                fields.pop()
            fixed.append(",".join(fields))
        try:
            return pd.read_csv(StringIO("\n".join(fixed)))
        except Exception:
            return None

    text = pair.raw_text(key)
    blocks = [b for b in text.replace("\r\n", "\n").split("\n\n") if b.strip()]
    for block in blocks:
        df = _read_block(block)
        if df is None:
            st.text(block)
            continue
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_reference_tab(pair: DatasetPair, key: str):
    """Reference dataset (e.g. the paper's BBD run table): table + notes, no analysis."""
    dmeta = pair.dataset_meta(key)
    if dmeta.get("reference_note"):
        st.warning("ℹ️ " + dmeta["reference_note"])
    df = pair.load_dataset(key).drop(columns=["pollutant"])
    x, y = dmeta.get("x"), dmeta.get("y")
    if x and y and x in df.columns and y in df.columns:
        fig = go.Figure()
        group = dmeta.get("group_by")
        groups = df.groupby(group, sort=False) if group else [(dmeta["title"], df)]
        for i, (name, sub) in enumerate(groups):
            sub = sub.dropna(subset=[x, y])
            fig.add_trace(go.Scatter(
                x=sub[x], y=sub[y], mode="markers+lines", name=str(name),
                line=dict(width=1, dash="dot", color=["#1E293B", "#2563EB", "#F59E0B"][i % 3]),
                marker=dict(size=10, color=["#1E293B", "#2563EB", "#F59E0B"][i % 3]),
                hovertemplate="x: %{x:.4g}<br>y: %{y:.4g}<extra></extra>",
            ))
        st.plotly_chart(
            _apply_clean_layout(fig, dmeta["title"], "values as given in the paper",
                                STANDARD_LABELS.get(x, x), STANDARD_LABELS.get(y, y)),
            use_container_width=True, key=f"refplot_{pair.pair_id}_{key}")
    if dmeta.get("display_columns"):
        df = df[[c for c in dmeta["display_columns"] if c in df.columns]]
    labels = dict(STANDARD_LABELS)
    labels.update({"model": "Model", "parameter": "Parameter", "value": "Value", "unit": "Unit",
                   "r_squared": "R²", "reported_by": "Reported in", "notes": "Notes",
                   "source_figure": "Source"})
    st.dataframe(df.rename(columns=labels), use_container_width=True, hide_index=True)
