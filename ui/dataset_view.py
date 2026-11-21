"""
Streamlit view for data-only (CSV folder) pollutant–adsorbent pairs.

The project's central objective is dosage–removal % prediction, so the
principal graph is always removal % vs adsorbent dosage. The other datasets
(initial concentration, contact time, isotherm) are shown as supporting
graphs and tables only. No prediction model is fitted or drawn here.
"""

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.csv_pairs import DatasetPair, STANDARD_LABELS, QE_SOURCE_LABELS

# Fixed colour per pollutant position so a dye keeps its colour on every graph.
_POLLUTANT_COLORS = ["#7C3AED", "#0F766E", "#B45309", "#BE123C"]
_EXPERIMENTAL_NOTE = "Experimental points only — no model fitted for this pair."


def _color(pair: DatasetPair, code: str) -> str:
    codes = list(pair.pollutants)
    return _POLLUTANT_COLORS[codes.index(code) % len(_POLLUTANT_COLORS)]


def _layout(fig: go.Figure, title: str, x_label: str, y_label: str, y_range=None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left"),
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_white",
        height=430,
        margin=dict(l=60, r=20, t=60, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
        hovermode="closest",
    )
    if y_range is not None:
        fig.update_yaxes(range=y_range)
    return fig


def _scatter(pair, key, code, x, y, name=None, hollow=False) -> go.Scatter:
    df = pair.load_for_pollutant(key, code)
    color = _color(pair, code)
    return go.Scatter(
        x=df[x],
        y=df[y],
        mode="markers+lines",
        name=name or pair.pollutants[code],
        line=dict(color=color, width=1, dash="dot"),
        marker=dict(
            size=10,
            color="white" if hollow else color,
            line=dict(color=color, width=2),
            symbol="circle",
        ),
        hovertemplate=(
            f"<b>{pair.pollutants[code]}</b><br>"
            f"{STANDARD_LABELS.get(x, x)}: %{{x}}<br>"
            f"{STANDARD_LABELS.get(y, y)}: %{{y}}<extra></extra>"
        ),
    )


def plot_dosage_removal(pair: DatasetPair, codes) -> go.Figure:
    """Principal graph: removal % vs adsorbent dosage (g/L)."""
    fig = go.Figure([_scatter(pair, "dosage", c, "dose_g_L", "removal_pct") for c in codes])
    return _layout(fig, "Removal % vs adsorbent dosage (principal)",
                   STANDARD_LABELS["dose_g_L"], STANDARD_LABELS["removal_pct"], [0, 105])


def plot_supporting(pair: DatasetPair, key: str, codes, y: Optional[str] = None) -> go.Figure:
    """Supporting graph for one dataset. qe calculated values use hollow markers."""
    dmeta = pair.dataset_meta(key)
    x = dmeta["x"]
    y = y or dmeta["y"]
    hollow = (y == "qe_mg_g" and dmeta.get("qe_source") == "calculated")
    y_label = STANDARD_LABELS[y]
    if y == "qe_mg_g":
        y_label = QE_SOURCE_LABELS.get(dmeta.get("qe_source"), y_label)
    fig = go.Figure([_scatter(pair, key, c, x, y, hollow=hollow) for c in codes])
    title = dmeta["title"] if y == dmeta["y"] else f"{y_label} vs {STANDARD_LABELS[x]}"
    return _layout(fig, title, STANDARD_LABELS[x], y_label,
                   [0, 105] if y == "removal_pct" else None)


def _conditions_caption(pair: DatasetPair, key: str, code: str) -> str:
    """One-line summary of the fixed conditions of a dataset for one pollutant."""
    df = pair.load_for_pollutant(key, code)
    parts = []
    for col in ("c0_mg_L", "dose_g", "dose_g_L", "volume_mL", "temperature_C", "contact_time_min"):
        if col in df.columns and col != pair.dataset_meta(key).get("x") and df[col].nunique() == 1:
            parts.append(f"{STANDARD_LABELS[col]} = {df[col].iloc[0]:g}")
    return f"**{pair.pollutants[code]}** fixed conditions: " + ("; ".join(parts) if parts else "not stated in file")


def _qe_note(pair: DatasetPair, key: str):
    dmeta = pair.dataset_meta(key)
    src = dmeta.get("qe_source")
    if src == "calculated":
        st.warning(f"† **Calculated qₑ, not experimentally reported.** {dmeta.get('qe_note', '')} "
                   "Shown with hollow markers.")
    elif src == "reported":
        st.caption(f"qₑ: {dmeta.get('qe_note', 'reported in the source publication.')}")


def render_dataset_pair_sidebar(pair: DatasetPair):
    """Sidebar controls for a data-only pair. Returns (selected pollutant code, compare flag)."""
    st.sidebar.divider()
    st.sidebar.header("🧪 Pollutant")
    codes = list(pair.pollutants)
    code = st.sidebar.radio(
        "Select pollutant:",
        options=codes,
        format_func=lambda c: f"{pair.pollutants[c]} ({c})",
        key=f"pollutant_{pair.pair_id}",
    )
    compare = st.sidebar.checkbox("Show all pollutants on graphs", value=False,
                                  key=f"compare_{pair.pair_id}")
    return code, compare


def render_dataset_pair(pair: DatasetPair, code: str, compare: bool):
    """Main panel for a data-only pair."""
    st.title(f"⚗️ {pair.display_name}")
    st.markdown(f"**Adsorbent:** `{pair.meta.get('adsorbent', '')}` | "
                f"**Pollutants:** " + ", ".join(f"`{n} ({c})`" for c, n in pair.pollutants.items()))
    st.info(f"📊 **Data-only pair.** {pair.meta.get('status_note', '')}")

    problems = pair.validate()
    if problems:
        for p in problems:
            st.error(f"❌ Data check failed: {p}")
        st.stop()

    codes = list(pair.pollutants) if compare else [code]

    tab_main, tab_support, tab_source = st.tabs([
        "📉 Dosage–Removal (principal)",
        "🧭 Supporting datasets",
        "📋 Data sources & qₑ provenance",
    ])

    with tab_main:
        st.plotly_chart(plot_dosage_removal(pair, codes), use_container_width=True)
        st.caption(_EXPERIMENTAL_NOTE + " Dosage in g/L = dose (g) ÷ solution volume (L).")
        for c in codes:
            st.markdown(_conditions_caption(pair, "dosage", c))
        st.markdown(f"#### Dosage data — {pair.pollutants[code]}")
        st.dataframe(pair.display_table("dosage", code), use_container_width=True, hide_index=True)
        _qe_note(pair, "dosage")

    with tab_support:
        st.caption("Supporting experimental data for understanding adsorption behaviour. "
                   "These variables are not prediction inputs.")
        for key in [k for k in pair.dataset_keys if k != pair.meta.get("primary_dataset")]:
            dmeta = pair.dataset_meta(key)
            st.markdown(f"### {dmeta['title']}")
            df_all = pair.load_dataset(key)
            show_qe_plot = ("qe_mg_g" in df_all.columns and dmeta["y"] != "qe_mg_g")
            if show_qe_plot:
                col1, col2 = st.columns(2)
                with col1:
                    st.plotly_chart(plot_supporting(pair, key, codes), use_container_width=True)
                with col2:
                    st.plotly_chart(plot_supporting(pair, key, codes, y="qe_mg_g"),
                                    use_container_width=True)
            else:
                st.plotly_chart(plot_supporting(pair, key, codes), use_container_width=True)
            for c in codes:
                st.markdown(_conditions_caption(pair, key, c))
            _qe_note(pair, key)
            with st.expander(f"Table — {pair.pollutants[code]} ({dmeta['file']})"):
                st.dataframe(pair.display_table(key, code), use_container_width=True, hide_index=True)
            st.markdown("---")

    with tab_source:
        rows = []
        for key in pair.dataset_keys:
            dmeta = pair.dataset_meta(key)
            df = pair.load_dataset(key)
            counts = df["pollutant"].value_counts()
            rows.append({
                "Dataset": dmeta["title"],
                "File": dmeta["file"],
                "Role": dmeta.get("role", ""),
                **{f"Rows – {c}": int(counts.get(c, 0)) for c in pair.pollutants},
                "qₑ source": {"reported": "Reported", "calculated": "Calculated †"}.get(
                    dmeta.get("qe_source"), "—"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.markdown("† Calculated values are marked in table headers and drawn with hollow markers.")
        st.markdown(f"**Citation:** {pair.meta.get('citation', 'not recorded')}")
        st.markdown("#### Original CSV files (unchanged)")
        cols = st.columns(len(pair.dataset_keys))
        for col, key in zip(cols, pair.dataset_keys):
            path = pair.file_path(key)
            with col:
                st.download_button(f"⬇️ {path.name}", data=path.read_bytes(), file_name=path.name,
                                   mime="text/csv", use_container_width=True,
                                   key=f"dl_{pair.pair_id}_{key}")
