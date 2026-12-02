"""
Streamlit view for data-only (CSV folder) pollutant–adsorbent pairs.

An interactive EXPERIMENTAL DATA MODULE, not a predictor: the user steps through
measured points in each dataset (dosage, initial concentration, contact time,
isotherm) and sees the measured values, quantities calculated directly from them,
and a marker on the graphs. No model is fitted and nothing is interpolated.

The project's central objective is dosage–removal %, so the Dosage analysis comes
first and the Interactive Visualizations tab shows the two dosage graphs.

Analyses are chosen by the dataset's x-column (dose_g_L, c0_mg_L,
contact_time_min, ce_mg_L), so any future pair with these datasets gets the same
views without code changes.

qe provenance markers used throughout:
  (none) reported in the source publication
  †      calculated by the project owner and stored in the CSV
  ‡      calculated by the app from measured values (never stored in the CSV)
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.csv_pairs import DatasetPair, STANDARD_LABELS, QE_SOURCE_LABELS
from models.quadratic_surrogate import build_surrogates
from models.published_bbd_model import build_published_model
from models import published_isotherms
from ui.surrogate_view import render_surrogate_tab, render_reference_tab, render_reference_raw_tab
from ui.published_model_view import render_published_model_tab
from ui.visualizations import (
    RANK_EXPERIMENTAL, RANK_EXTRA, _apply_clean_layout, _operating_point_trace,
)

_POLLUTANT_COLORS = ["#7C3AED", "#0F766E", "#B45309", "#BE123C"]
_NO_MODEL_NOTE = "Measured points only."

DERIVED_NOTE = (
    "‡ Calculated by the app from the measured values (not stored in the CSV files). "
    "Batch mass balance: C = C₀ × (1 − R/100) and q = C₀ × (R/100) ÷ D, with D in g/L. "
    "K_d = qₑ ÷ Cₑ."
)

# Per-analysis settings, keyed by the dataset's x-column.
ANALYSES: Dict[str, Dict] = {
    "dose_g_L": {
        "tab": "📉 Dosage Analysis",
        "slider": "Adsorbent dosage (measured values only)",
        "point_title": "at {dose_g_L:g} g/L",
        "labels": {},
    },
    "c0_mg_L": {
        "tab": "🧪 Initial Concentration Analysis",
        "slider": "Initial concentration C₀ (measured values only)",
        "point_title": "at C₀ = {c0_mg_L:g} mg/L",
        "labels": {},
    },
    "contact_time_min": {
        "tab": "⏱️ Contact-Time Analysis",
        "slider": "Contact time (measured values only)",
        "point_title": "after {contact_time_min:g} min",
        # Before equilibrium these are C_t and q_t, not Cₑ and qₑ.
        "labels": {
            "ce_mass_balance_mg_L": "Cₜ – mass balance (mg/L) ‡",
            "qe_mass_balance_mg_g": "qₜ – mass balance (mg/g) ‡",
        },
    },
    "pH": {
        "tab": "💧 pH Analysis",
        "slider": "Solution pH (measured values only)",
        "point_title": "at pH {pH:g}",
        "labels": {},
    },
    "agitation_rpm": {
        "tab": "🌀 Agitation-Speed Analysis",
        "slider": "Agitation speed (measured values only)",
        "point_title": "at {agitation_rpm:g} rpm",
        "labels": {},
    },
    "ce_mg_L": {
        "tab": "📐 Isotherm Analysis",
        "slider": "Equilibrium concentration Cₑ (measured values only)",
        "point_title": "at Cₑ = {ce_mg_L:g} mg/L",
        "labels": {},
    },
}


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _color(pair: DatasetPair, code: str) -> str:
    codes = list(pair.pollutants)
    return _POLLUTANT_COLORS[codes.index(code) % len(_POLLUTANT_COLORS)]


def _label(col: str, overrides: Dict[str, str]) -> str:
    return overrides.get(col, STANDARD_LABELS.get(col, col))


def _qe_label(pair: DatasetPair, key: str) -> str:
    return QE_SOURCE_LABELS.get(pair.dataset_meta(key).get("qe_source"), STANDARD_LABELS["qe_mg_g"])


def _point_label(x: str, row) -> str:
    if x == "dose_g_L" and "dose_g" in row and "volume_mL" in row:
        return f"{row['dose_g_L']:g} g/L  ({row['dose_g']:g} g in {row['volume_mL']:g} mL)"
    if x == "dose_g_L" and "dose_g_per_100mL" in row:
        return f"{row['dose_g_L']:g} g/L  ({row['dose_g_per_100mL']:g} g/100 mL)"
    if x == "pH":
        return f"pH {row[x]:g}"
    unit = {"c0_mg_L": "mg/L", "contact_time_min": "min", "ce_mg_L": "mg/L",
            "agitation_rpm": "rpm"}.get(x, "")
    return f"{row[x]:g} {unit}"


def _series(pair, df, code, x, y, name, hollow=False, symbol="circle", rank=RANK_EXPERIMENTAL):
    color = _color(pair, code)
    return go.Scatter(
        x=df[x], y=df[y], mode="markers+lines", name=name, legendrank=rank,
        line=dict(color=color, width=1, dash="dot"),
        marker=dict(size=10, symbol=symbol, color="white" if hollow else color,
                    line=dict(color=color, width=2)),
        hovertemplate=f"<b>{name}</b><br>x: %{{x:.4g}}<br>y: %{{y:.4g}}<extra></extra>",
    )


def _add_selected(fig: go.Figure, xval: float, yval: float, x_max: float, text: str):
    fig.add_trace(_operating_point_trace(
        xval, yval, f"  {text}",
        "<b>Selected point</b><br>x: %{x:.4g}<br>y: %{y:.4g}<extra></extra>",
        right=xval < 0.6 * x_max,
    ))
    fig.data[-1].name = "Selected point"


_MODEL_DASH = ["dash", "dot", "dashdot", "longdash"]


def _model_traces(pair, df, code, x, prefix):
    """Model values supplied in the file (columns qe_model_* / qt_model_*), drawn as dashed lines."""
    cols = [c for c in df.columns if c.startswith(prefix)]
    d = df.sort_values(x)
    traces = []
    for i, col in enumerate(cols):
        label = STANDARD_LABELS.get(col, col).replace(" (mg/g)", "")
        traces.append(go.Scatter(
            x=d[x], y=d[col], mode="lines+markers", name=f"{label} (paper constants)",
            legendrank=RANK_EXTRA + 1 + i,
            line=dict(color="#94A3B8", width=1.5, dash=_MODEL_DASH[i % len(_MODEL_DASH)]),
            marker=dict(size=5, color="#94A3B8"),
            hovertemplate=f"<b>{label}</b><br>x: %{{x:.4g}}<br>q: %{{y:.4g}} mg/g<extra></extra>",
        ))
    return traces


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------
def plot_removal(pair, key, codes, code, sel, title, subtitle) -> go.Figure:
    x = pair.dataset_meta(key)["x"]
    fig = go.Figure()
    for c in codes:
        fig.add_trace(_series(pair, pair.load_for_pollutant(key, c), c, x, "removal_pct",
                              pair.pollutants[c]))
    if sel is not None:
        _add_selected(fig, sel[x], sel["removal_pct"], pair.load_dataset(key)[x].max(),
                      f"R={sel['removal_pct']:g}%")
    return _apply_clean_layout(fig, title, subtitle, STANDARD_LABELS[x], "Removal (%)", [0, 105])


def plot_capacity(pair, key, codes, code, sel, title, overrides) -> go.Figure:
    """q vs x: file qe (filled if reported, hollow if owner-calculated) and app mass balance ‡."""
    dmeta = pair.dataset_meta(key)
    x = dmeta["x"]
    has_file_qe = "qe_mg_g" in pair.load_dataset(key).columns
    owner_calc = dmeta.get("qe_source") == "calculated"
    file_qe = dmeta.get("qe_source") == "file"   # qe as given in the file, shown without a label
    fig = go.Figure()
    for c in codes:
        df = pair.with_mass_balance(key, c)
        name = pair.pollutants[c]
        if has_file_qe:
            fig.add_trace(_series(pair, df, c, x, "qe_mg_g",
                                  name if file_qe else
                                  f"{name} – {'calculated †' if owner_calc else 'reported'}",
                                  hollow=owner_calc))
        if "qe_mass_balance_mg_g" in df.columns and not owner_calc and not file_qe:
            fig.add_trace(_series(pair, df, c, x, "qe_mass_balance_mg_g", f"{name} – mass balance ‡",
                                  hollow=True, symbol="diamond-open", rank=RANK_EXTRA))
        for tr in _model_traces(pair, df, c, x, "qt_model_"):
            fig.add_trace(tr)
    y_sel = "qe_mg_g" if has_file_qe else "qe_mass_balance_mg_g"
    if sel is not None and y_sel in sel:
        _add_selected(fig, sel[x], sel[y_sel], pair.load_dataset(key)[x].max(), f"q={sel[y_sel]:.4g}")
    if has_file_qe and file_qe:
        subtitle = "measured points · red diamond = selected point"
        y_label = "Adsorption capacity, qₑ (mg/g)"
    elif has_file_qe and not owner_calc:
        subtitle = "filled = qₑ reported in paper · hollow ‡ = from measured removal by mass balance"
        y_label = "Adsorption capacity, qₑ (mg/g)"
    elif owner_calc:
        subtitle = "† calculated by the project owner from measured removal (not reported in paper)"
        y_label = _qe_label(pair, key)
    else:
        subtitle = "‡ calculated by the app from measured removal by mass balance"
        y_label = _label("qe_mass_balance_mg_g", overrides)
    return _apply_clean_layout(fig, title, subtitle, STANDARD_LABELS[x], y_label)


def plot_isotherm(pair, key, codes, code, sel, overlay_conc: bool) -> go.Figure:
    fig = go.Figure()
    for c in codes:
        df_iso = pair.load_for_pollutant(key, c)
        fig.add_trace(_series(pair, df_iso, c, "ce_mg_L", "qe_mg_g",
                              f"{pair.pollutants[c]} – isotherm (reported)"))
        for tr in _model_traces(pair, df_iso, c, "ce_mg_L", "qe_model_"):
            fig.add_trace(tr)
        if overlay_conc and "concentration" in pair.dataset_keys:
            dc = pair.with_mass_balance("concentration", c)
            if "ce_mass_balance_mg_L" in dc.columns:
                fig.add_trace(go.Scatter(
                    x=dc["ce_mass_balance_mg_L"], y=dc["qe_mg_g"], mode="markers",
                    name=f"{pair.pollutants[c]} – from C₀ data (Cₑ ‡, qₑ †)", legendrank=RANK_EXTRA,
                    marker=dict(size=10, symbol="square-open", color=_color(pair, c),
                                line=dict(width=2)),
                    hovertemplate="<b>From initial-concentration data</b><br>Cₑ ‡: %{x:.4g} mg/L"
                                  "<br>qₑ †: %{y:.4g} mg/g<extra></extra>",
                ))
    models = published_isotherms.models_for(pair)
    if models:
        ce_max = float(pair.load_dataset(key)["ce_mg_L"].max()) * 1.1
        grid = np.linspace(ce_max / 400, ce_max, 400)
        for i, m in enumerate(models):
            fig.add_trace(go.Scatter(
                x=grid, y=published_isotherms.evaluate(m, grid), mode="lines",
                name=f"{m['name']} (paper constants)", legendrank=RANK_EXTRA + 1 + i,
                line=dict(color=["#2563EB", "#F59E0B", "#10B981", "#8B5CF6"][i % 4], width=2,
                          dash=_MODEL_DASH[i % len(_MODEL_DASH)]),
                hovertemplate=f"<b>{m['name']}</b><br>Cₑ: %{{x:.3g}} mg/L<br>qₑ: %{{y:.3g}} mg/g<extra></extra>",
            ))
    if sel is not None:
        _add_selected(fig, sel["ce_mg_L"], sel["qe_mg_g"], pair.load_dataset(key)["ce_mg_L"].max(),
                      f"qₑ={sel['qe_mg_g']:g}")
    subtitle = ("measured (Cₑ, qₑ) points · lines = paper's isotherm models" if models
                else "measured (Cₑ, qₑ) points as reported · no isotherm model fitted")
    if overlay_conc:
        subtitle = "circles = isotherm file · open squares = points worked out from the C₀ dataset"
    return _apply_clean_layout(fig, "Equilibrium isotherm", subtitle,
                               STANDARD_LABELS["ce_mg_L"], "Adsorption capacity, qₑ (mg/g)")


# -----------------------------------------------------------------------------
# Cards
# -----------------------------------------------------------------------------
def _cards(pair, key, code, df, idx, x, overrides):
    sel = df.iloc[idx]
    cols = st.columns(4)
    if x == "ce_mg_L":
        cols[0].metric("Cₑ (reported)", f"{sel['ce_mg_L']:g} mg/L")
        cols[1].metric("qₑ (reported)", f"{sel['qe_mg_g']:g} mg/g")
        kd = sel["qe_mg_g"] / sel["ce_mg_L"]
        cols[2].metric("K_d = qₑ/Cₑ ‡", f"{kd:.1f} L/g",
                       help="Distribution coefficient, calculated from the two measured values.")
        models = published_isotherms.models_for(pair)
        if models:
            best = max(models, key=lambda m: m.get("r2_reported", 0))
            cols[3].metric(f"{best['name']} qₑ at this Cₑ", f"{published_isotherms.evaluate(best, sel['ce_mg_L']):.1f} mg/g",
                           help="From the paper's constants (best reported R²).")
        else:
            cols[3].metric("Points in isotherm", f"{len(df)}")
        return

    cols[0].metric("Removal (measured)", f"{sel['removal_pct']:g} %")
    if "ce_mass_balance_mg_L" in df.columns:
        cols[1].metric(_label("ce_mass_balance_mg_L", overrides).replace(" (mg/L)", ""),
                       f"{sel['ce_mass_balance_mg_L']:.2f} mg/L")
    if x == "contact_time_min":
        cols[2].metric(_label("qe_mass_balance_mg_g", overrides).replace(" (mg/g)", ""),
                       f"{sel['qe_mass_balance_mg_g']:.1f} mg/g")
        if idx > 0:
            step = sel["removal_pct"] - df.iloc[idx - 1]["removal_pct"]
            dt = sel["contact_time_min"] - df.iloc[idx - 1]["contact_time_min"]
            cols[3].metric("Change since previous point", f"{step:+g} %",
                           delta=f"over {dt:g} min", delta_color="off")
        else:
            cols[3].metric("Change since previous point", "—", delta="first point", delta_color="off")
        return

    src = pair.dataset_meta(key).get("qe_source")
    if "qe_mg_g" in df.columns:
        cols[2].metric(_qe_label(pair, key).replace(" (mg/g)", ""), f"{sel['qe_mg_g']:g} mg/g")
    if "qe_mass_balance_mg_g" in df.columns:
        mb = sel["qe_mass_balance_mg_g"]
        if src == "reported":
            diff = sel["qe_mg_g"] - mb
            cols[3].metric("qₑ – mass balance ‡", f"{mb:.1f} mg/g",
                           delta=f"reported differs by {diff:+.1f} mg/g ({diff / mb * 100:+.1f} %)",
                           delta_color="off")
        elif src != "file":
            cols[3].metric("qₑ – mass balance ‡", f"{mb:.1f} mg/g",
                           delta="check: same as † value" if np.isclose(mb, sel["qe_mg_g"]) else
                           f"differs from † by {sel['qe_mg_g'] - mb:+.2f}", delta_color="off")


def _conditions(pair, key, code, x) -> str:
    df = pair.load_for_pollutant(key, code)
    parts = []
    for col in ("c0_mg_L", "dose_g_L", "dose_g", "volume_mL", "pH", "temperature_C", "contact_time_min",
                "agitation_rpm"):
        if col in df.columns and col != x and df[col].nunique() == 1:
            parts.append(f"{STANDARD_LABELS[col].split(' (')[0]} {df[col].iloc[0]:g}"
                         f"{' ' + STANDARD_LABELS[col].split('(')[-1].rstrip(')') if '(' in STANDARD_LABELS[col] else ''}")
    return "Fixed conditions: " + (" · ".join(parts) if parts else "not stated in the file")


# -----------------------------------------------------------------------------
# One analysis tab
# -----------------------------------------------------------------------------
def _select_point(pair, key, code, df, x, cfg) -> int:
    labels = [_point_label(x, r) for _, r in df.iterrows()]
    if len(set(labels)) < len(labels):  # repeated x-values: keep each point selectable
        labels = [f"{lab}  (point {i + 1})" for i, lab in enumerate(labels)]
    choice = st.select_slider(
        cfg["slider"] + ":", options=labels, value=labels[len(labels) // 2],
        key=f"sel_{pair.pair_id}_{key}_{code}",
        help="Steps through the values that were actually measured.",
    )
    return labels.index(choice)


def _render_analysis(pair, key, code, codes) -> Optional[pd.Series]:
    dmeta = pair.dataset_meta(key)
    x = dmeta["x"]
    cfg = ANALYSES[x]
    overrides = cfg["labels"]
    name = pair.pollutants[code]
    df = pair.with_mass_balance(key, code)

    idx = _select_point(pair, key, code, df, x, cfg)
    sel = df.iloc[idx]
    st.markdown(f"#### {name} {cfg['point_title'].format(**sel.to_dict())}")
    st.caption(_conditions(pair, key, code, x) + " · " + _NO_MODEL_NOTE)
    _cards(pair, key, code, df, idx, x, overrides)

    if x == "ce_mg_L":
        overlay = st.checkbox(
            "Compare with (Cₑ, qₑ) worked out from the initial-concentration dataset",
            value=False, key=f"overlay_{pair.pair_id}_{code}",
            help="Cₑ ‡ from measured removal by mass balance, qₑ † as calculated by the owner. "
                 "Useful for checking whether the isotherm file and the C₀ dataset agree.")
        st.plotly_chart(plot_isotherm(pair, key, codes, code, sel, overlay), use_container_width=True,
                        key=f"chart_{key}_iso")
        _render_isotherm_explorer(pair, key, df)
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_removal(pair, key, codes, code, sel, dmeta["title"],
                                         "measured points · red diamond = selected point"),
                            use_container_width=True, key=f"chart_{key}_removal")
        with col2:
            q_title = "Uptake qₜ vs contact time" if x == "contact_time_min" else \
                f"Adsorption capacity vs {STANDARD_LABELS[x].split(' (')[0][:1].lower() + STANDARD_LABELS[x].split(' (')[0][1:]}"
            st.plotly_chart(plot_capacity(pair, key, codes, code, sel, q_title, overrides),
                            use_container_width=True, key=f"chart_{key}_capacity")

    src = dmeta.get("qe_source")
    if src == "calculated":
        st.warning(f"† **Calculated qₑ, not experimentally reported.** {dmeta.get('qe_note', '')}")
    elif src == "reported":
        st.caption(f"qₑ: {dmeta.get('qe_note', '')}")

    with st.expander(f"Table — {name} ({dmeta['file']})", expanded=(x == "dose_g_L")):
        table = pair.display_table(key, code, mass_balance=(dmeta.get("qe_source") != "file"),
                                   label_overrides=overrides)
        table.insert(0, "", ["▶" if i == idx else "" for i in range(len(table))])
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.caption(DERIVED_NOTE)
    return sel


def _render_isotherm_explorer(pair, key, df):
    """Continuous Cₑ slider over the paper's published isotherm models (if any)."""
    models = published_isotherms.models_for(pair)
    if not models:
        return
    st.markdown("#### Explore the paper's isotherm models")
    ce_max = float(pair.load_dataset(key)["ce_mg_L"].max())
    ce = st.slider("Equilibrium concentration Cₑ (mg/L)", min_value=0.05, max_value=round(ce_max, 2),
                   value=round(min(5.0, ce_max), 2), step=0.05, key=f"iso_explore_{pair.pair_id}")
    cols = st.columns(len(models))
    for col, m in zip(cols, models):
        q = published_isotherms.evaluate(m, ce)
        r2_pts = published_isotherms.r2_against(m, df["ce_mg_L"], df["qe_mg_g"])
        col.metric(f"{m['name']} qₑ", f"{q:.2f} mg/g",
                   delta=f"paper R² {m.get('r2_reported', float('nan')):g} · vs points {r2_pts:.2f}",
                   delta_color="off")
    if pair.meta.get("isotherm_models_note"):
        st.caption(pair.meta["isotherm_models_note"])


# -----------------------------------------------------------------------------
# Sidebar and main panel
# -----------------------------------------------------------------------------
def render_dataset_pair_sidebar(pair: DatasetPair):
    """Sidebar controls. Returns (pollutant code, compare flag)."""
    st.sidebar.divider()
    st.sidebar.header("🧪 Pollutant")
    codes = list(pair.pollutants)
    code = st.sidebar.radio(
        "Select pollutant:", options=codes,
        format_func=lambda c: f"{pair.pollutants[c]} ({c})",
        key=f"pollutant_{pair.pair_id}",
    )
    compare = st.sidebar.checkbox("Show all pollutants on graphs", value=False,
                                  key=f"compare_{pair.pair_id}")
    st.sidebar.caption("Each analysis tab has its own slider for stepping through measured points.")
    return code, compare


def render_dataset_pair(pair: DatasetPair, code: str, compare: bool):
    """Main panel for a data-only pair: an interactive experimental data module."""
    st.title(f"⚗️ {pair.display_name}")
    st.markdown(f"**Adsorbent:** `{pair.meta.get('adsorbent', '')}` | **Pollutants:** "
                + ", ".join(f"`{n} ({c})`" for c, n in pair.pollutants.items()))
    surrogates = build_surrogates(pair) if pair.meta.get("surrogates") else []
    published_model = build_published_model(pair) if pair.meta.get("published_model") else None
    if published_model:
        st.info(f"📐 **Published response-surface model.** {pair.meta.get('status_note', '')}")
    elif surrogates:
        st.info(f"🎚️ **Quadratic surrogate pair.** {pair.meta.get('status_note', '')}")
    else:
        st.info("🔬 **Experimental data module**")

    problems = pair.validate()
    if problems:
        for p in problems:
            st.error(f"❌ Data check failed: {p}")
        st.stop()

    codes = list(pair.pollutants) if compare else [code]

    # Tab order: Dosage (central objective), the dosage graphs, then the supporting analyses.
    analysis_keys = [k for k in pair.dataset_keys if pair.dataset_meta(k).get("x") in ANALYSES
                     and pair.dataset_meta(k).get("role") != "reference"]
    dosage_key = pair.meta.get("primary_dataset")
    support_keys = [k for k in analysis_keys if k != dosage_key]

    reference_keys = [k for k in pair.dataset_keys
                      if pair.dataset_meta(k).get("role") in ("reference", "reference_raw")]

    tab_labels = ["🎚️ Surrogate Predictor"] if surrogates else []
    if published_model:
        tab_labels += ["🎚️ Dosage Predictor (published model)"]
    if dosage_key in analysis_keys:
        tab_labels += [ANALYSES[pair.dataset_meta(dosage_key)["x"]]["tab"], "📈 Interactive Visualizations"]
    tab_labels += [ANALYSES[pair.dataset_meta(k)["x"]]["tab"] for k in support_keys]
    if len(reference_keys) == 1:
        tab_labels += ["🧮 " + pair.dataset_meta(reference_keys[0])["title"]]
    elif reference_keys:
        tab_labels += ["📚 Paper Reference Values"]
    tab_labels += ["📋 Data Sources & qₑ Provenance"]
    tabs = st.tabs(tab_labels)
    t = iter(tabs)

    if surrogates:
        with next(t):
            render_surrogate_tab(pair, surrogates)

    if published_model:
        with next(t):
            render_published_model_tab(pair, published_model, pair.meta["primary_dataset"])

    if dosage_key in analysis_keys:
        with next(t):
            dose_sel = _render_analysis(pair, dosage_key, code, codes)
        with next(t):
            st.caption("The red diamond follows the point selected in the Dosage Analysis tab. "
                       + _NO_MODEL_NOTE)
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plot_removal(pair, dosage_key, codes, code, dose_sel,
                                             "Removal % vs adsorbent dosage",
                                             f"{pair.meta.get('adsorbent', '')} · principal dataset"),
                                use_container_width=True, key="chart_vis_removal")
            with col2:
                st.plotly_chart(plot_capacity(pair, dosage_key, codes, code, dose_sel,
                                              "Adsorption capacity vs adsorbent dosage", {}),
                                use_container_width=True, key="chart_vis_capacity")

    for key in support_keys:
        with next(t):
            _render_analysis(pair, key, code, codes)

    def _render_reference(key: str):
        if pair.dataset_meta(key).get("role") == "reference_raw":
            render_reference_raw_tab(pair, key)
        else:
            render_reference_tab(pair, key)

    if len(reference_keys) == 1:
        with next(t):
            _render_reference(reference_keys[0])
    elif reference_keys:
        with next(t):
            for key in reference_keys:
                st.markdown(f"### {pair.dataset_meta(key)['title']}")
                _render_reference(key)
                st.markdown("---")

    with next(t):
        rows = []
        for key in pair.dataset_keys:
            dmeta = pair.dataset_meta(key)
            if dmeta.get("role") == "reference_raw":
                rows.append({
                    "Dataset": dmeta["title"], "File": dmeta["file"], "Role": dmeta.get("role", ""),
                    **{f"Rows – {c}": "—" for c in pair.pollutants}, "qₑ in file": "—",
                })
                continue
            counts = pair.load_dataset(key)["pollutant"].value_counts()
            rows.append({
                "Dataset": dmeta["title"],
                "File": dmeta["file"],
                "Role": dmeta.get("role", ""),
                **{f"Rows – {c}": int(counts.get(c, 0)) for c in pair.pollutants},
                "qₑ in file": {"reported": "Reported", "calculated": "Calculated †",
                               "file": "In file"}.get(dmeta.get("qe_provenance") or dmeta.get("qe_source"), "—"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        sources = {pair.dataset_meta(k).get("qe_source") for k in pair.dataset_keys}
        provenance = {pair.dataset_meta(k).get("qe_provenance") for k in pair.dataset_keys}
        if sources & {"reported", "calculated"}:
            st.markdown(
                "- **Reported**: qₑ as published in the source paper (filled markers).\n"
                "- **† Calculated**: qₑ not reported in the paper; calculated "
                "and stored in the CSV (hollow circles)."
            )
        elif provenance & {"reported", "calculated"}:
            st.markdown(
                "- **Reported**: qₑ as published in the source paper (read from its figures).\n"
                "- **† Calculated**: qₑ not reported in the paper; calculated from the paper's "
                "removal % as qₑ = C₀ × (R/100) ÷ D."
            )
        if pair.meta.get("citation"):
            st.markdown(f"**Citation:** {pair.meta['citation']}")
        st.markdown("#### Original CSV files (unchanged)")
        file_keys = list({pair.dataset_meta(k)["file"]: k for k in reversed(pair.dataset_keys)}.values())[::-1]
        cols = st.columns(len(file_keys))
        for col, key in zip(cols, file_keys):
            path = pair.file_path(key)
            with col:
                st.download_button(f"⬇️ {path.name}", data=path.read_bytes(), file_name=path.name,
                                   mime="text/csv", use_container_width=True,
                                   key=f"dl_{pair.pair_id}_{key}")
