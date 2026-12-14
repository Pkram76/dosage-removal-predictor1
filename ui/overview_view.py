"""
Cross-pair overview: one page comparing every pollutant-adsorbent pair the
app currently holds, however each one happens to be modeled (verified
isotherm/dose-response engine, quadratic surrogate, published response-
surface model, or experimental data with no model at all).

Purely a summary and navigation aid -- it computes nothing new beyond what
each pair/system already reports about itself (its own benchmark R²,
surrogate stats, or published-model r2_reported), and reports "no
prediction model" plainly rather than inventing a number for pairs that
don't have one (Pairs 3 and 5, by the owner's own decision).
"""

from dataclasses import dataclass
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data.csv_pairs import DatasetPair, discover_pairs
from models.published_bbd_model import build_published_model
from models.quadratic_surrogate import build_surrogates
from models.registry import get_all_systems
from ui.visualizations import COLORS, _apply_clean_layout

APPROACH_LABELS = {
    "isotherm": "Verified isotherm model (Ce, qe → mass balance)",
    "dose_response": "Verified dose-response model",
    "data_only": "Experimental data (no prediction model)",
    "surrogate": "Quadratic surrogate (dosage principal)",
    "published_model": "Published response-surface model (evaluated as reported)",
}


@dataclass
class PairSummary:
    number: int
    display_name: str
    adsorbent: str
    pollutants: str
    approach: str
    best_removal_pct: Optional[float]
    fit_quality: Optional[float]
    fit_quality_label: str
    select_key: str   # value to pick in the sidebar's system/pair dropdown


def _best_measured_removal(pair: DatasetPair) -> Optional[float]:
    """Max of the 'removal_pct' column across every non-reference_raw dataset in the pair."""
    best = None
    for key in pair.dataset_keys:
        if pair.dataset_meta(key).get("role") == "reference_raw":
            continue
        try:
            df = pair.load_dataset(key)
        except Exception:
            continue
        if "removal_pct" in df.columns and len(df):
            m = float(df["removal_pct"].max())
            best = m if best is None else max(best, m)
    return best


def _dataset_pair_summary(pair: DatasetPair) -> PairSummary:
    fit_quality, fit_label = None, "No prediction model (data-only pair)"

    if pair.status == "published_model":
        build_published_model(pair)  # validates the declared term set; raises loudly if broken
        spec = pair.meta["published_model"]
        fit_quality = spec.get("r2_reported")
        if fit_quality is not None:
            fit_label = f"R² = {fit_quality:.4f} (paper's published model)"
    elif pair.status == "surrogate":
        principal = next(
            (s for s in build_surrogates(pair) if getattr(s, "dataset", None) == pair.meta.get("primary_dataset")),
            None,
        )
        if principal is not None:
            fit_quality = principal.stats["R2"]
            fit_label = f"R² = {fit_quality:.4f} (dosage surrogate)"

    return PairSummary(
        number=pair.pair_number,
        display_name=pair.display_name,
        adsorbent=pair.meta.get("adsorbent", ""),
        pollutants=", ".join(pair.pollutants.values()),
        approach=APPROACH_LABELS.get(pair.status, pair.status),
        best_removal_pct=_best_measured_removal(pair),
        fit_quality=fit_quality,
        fit_quality_label=fit_label,
        select_key=f"dataset:{pair.pair_id}",
    )


def _system_summary(system, number: int) -> PairSummary:
    meta = system.get_metadata()
    bench = system.get_benchmark_parameters()
    if system.system_id == "c28_mb":
        fit_quality = bench["Sips"]["R_squared"]
        fit_label = f"R² = {fit_quality:.4f} (Sips isotherm, verified benchmark)"
        pred = system.predict_point(c0=50.0, dosage=1.0, model_name="Sips", params=bench)
    else:
        fit_quality = bench["Shared Concentration-Aware"]["R_squared"]
        fit_label = f"R² = {fit_quality:.4f} (dose-response, verified benchmark)"
        pred = system.predict_point(c0=300.0, dosage=20.0, params=bench)
    return PairSummary(
        number=number,
        display_name=system.display_name,
        adsorbent=meta.get("adsorbent", ""),
        pollutants=meta.get("pollutant", ""),
        approach=APPROACH_LABELS[system.modeling_paradigm],
        best_removal_pct=float(pred["Removal (%)"]),
        fit_quality=fit_quality,
        fit_quality_label=fit_label,
        select_key=system.system_id,
    )


@st.cache_data
def _collect_summaries(_version: int = 1) -> pd.DataFrame:
    rows = []
    systems = get_all_systems()
    rows.append(_system_summary(systems["c28_mb"], number=1))
    rows.append(_system_summary(systems["silversol_pb"], number=2))
    for pair in discover_pairs():
        rows.append(_dataset_pair_summary(pair))
    rows.sort(key=lambda r: r.number)
    return pd.DataFrame([r.__dict__ for r in rows])


def _removal_chart(df: pd.DataFrame) -> go.Figure:
    labels = [f"#{int(r.number)} {r.display_name.split(' – ')[-1] if ' – ' in r.display_name else r.display_name}"
              for r in df.itertuples()]
    values = df["best_removal_pct"].to_numpy()
    colors = [COLORS["sips"] if pd.notna(v) else COLORS["separate_baseline"] for v in values]
    fig = go.Figure(go.Bar(
        x=labels, y=[0 if pd.isna(v) else v for v in values], marker_color=colors,
        text=[f"{v:.1f}%" if pd.notna(v) else "n/a" for v in values], textposition="outside",
        hovertemplate="%{x}<br>Best removal: %{y:.1f}%<extra></extra>",
    ))
    return _apply_clean_layout(
        fig, "Best measured removal % by pair",
        "the highest removal % seen in each pair's own data, at any condition it was tested at",
        "", "Removal (%)", y_range=[0, 105],
    )


def render_overview():
    st.subheader("\U0001F4CB Overview — All Pairs")
    st.caption(
        "A quick comparison across every pollutant–adsorbent pair in the app. "
        "Each number is the pair's own already-computed result — nothing new is calculated here."
    )

    df = _collect_summaries()

    display_df = df.rename(columns={
        "number": "#", "display_name": "Pair", "pollutants": "Pollutant(s)", "adsorbent": "Adsorbent",
        "approach": "Modeling approach", "best_removal_pct": "Best measured removal (%)",
        "fit_quality_label": "Model fit",
    })[["#", "Pair", "Pollutant(s)", "Adsorbent", "Modeling approach", "Best measured removal (%)", "Model fit"]]
    display_df["Best measured removal (%)"] = display_df["Best measured removal (%)"].map(
        lambda v: f"{v:.1f}" if pd.notna(v) else "—"
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.plotly_chart(_removal_chart(df), use_container_width=True)

    st.info(
        "\U0001F449 Use the **Select Pollutant–Adsorbent System** dropdown in the sidebar to open "
        "any pair's full detail view — predictions, plots, data and (where one exists) the model's "
        "own fit-quality and uncertainty-band breakdown."
    )
