"""
Plotly Visualizations for Adsorption Systems.

Provides interactive, publication-quality Plotly figures for:
- C28 equilibrium isotherms and dosage-removal curves.
- Silversol 2D dose-response saturation curves, baseline curves, and domain indicators.
- Batch simulation contour and surface plots.
- Comparison plots (experimental vs. predicted, benchmark vs. refitted).
"""

from typing import Dict, Any, Optional, Sequence
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from models.isotherms import langmuir, freundlich, sips, saturation, shared_saturation
from models.solvers import solve_batch_mass_balance_brent, solve_dose_response_mass_balance
from models.uncertainty import mc_param_draws, percentile_band


# Standardized color palette for scientific consistency
COLORS = {
    'experimental': '#1E293B',   # Slate dark
    'sips': '#2563EB',           # Royal blue
    'langmuir': '#10B981',       # Emerald green
    'freundlich': '#F59E0B',     # Amber
    'shared_100': '#0284C7',     # Sky blue
    'shared_300': '#6366F1',     # Indigo
    'shared_500': '#8B5CF6',     # Purple
    'custom_c0': '#EC4899',      # Pink
    'operating_point': '#DC2626', # Red
    'separate_baseline': '#64748B', # Slate grey
    'domain_box': 'rgba(34, 197, 94, 0.10)',
    'domain_border': 'rgba(34, 197, 94, 0.35)',
    'extrap_box': 'rgba(239, 68, 68, 0.08)',
}

# Legend order: experimental data first, then models, then the operating point.
RANK_EXPERIMENTAL = 10
RANK_MODEL = 20
RANK_EXTRA = 30
RANK_OPERATING = 40


def _apply_clean_layout(
    fig: go.Figure,
    title: str,
    subtitle: str,
    x_title: str,
    y_title: str,
    y_range: Optional[Sequence[float]] = None,
) -> go.Figure:
    """Shared layout: short title + grey subtitle top-left, one tidy legend row below the plot."""
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:12px;color:#64748B'>{subtitle}</span>",
            x=0.0, xanchor='left', y=0.96, yanchor='top',
            font=dict(size=15),
        ),
        xaxis=dict(title=x_title, gridcolor='rgba(150, 150, 150, 0.2)', zeroline=False),
        yaxis=dict(title=y_title, gridcolor='rgba(150, 150, 150, 0.2)', zeroline=False),
        legend=dict(
            orientation='h',
            yanchor='top', y=-0.17,
            xanchor='center', x=0.5,
            font=dict(size=11),
            traceorder='normal',
            bgcolor='rgba(0,0,0,0)',
        ),
        template='plotly_white',
        hovermode='closest',
        height=480,
        margin=dict(l=60, r=20, t=75, b=105),
    )
    if y_range is not None:
        fig.update_yaxes(range=list(y_range))
    return fig


def _operating_point_trace(x: float, y: float, label: str, hover: str, right: bool = True) -> go.Scatter:
    """Red diamond marking the current slider condition."""
    return go.Scatter(
        x=[x], y=[y],
        mode='markers+text',
        name='Current operating point',
        legendrank=RANK_OPERATING,
        text=[label],
        textposition='top right' if right else 'top left',
        textfont=dict(size=11, color=COLORS['operating_point']),
        marker=dict(color=COLORS['operating_point'], size=14, symbol='diamond',
                    line=dict(color='black', width=1.5)),
        hovertemplate=hover,
    )


def _band_trace(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, color: str, name: str) -> go.Scatter:
    """
    A shaded 90% uncertainty band (one filled trace: up along `hi`, back along
    `lo`), drawn as a single legend entry. `color` is an 'rgba(...)' fill.
    """
    x_band = np.concatenate([x, x[::-1]])
    y_band = np.concatenate([hi, lo[::-1]])
    return go.Scatter(
        x=x_band, y=y_band,
        mode='lines', fill='toself',
        fillcolor=color, line=dict(width=0),
        name=name, legendrank=RANK_MODEL - 1,
        hoverinfo='skip',
    )


def plot_c28_isotherms(
    system,
    current_ce: Optional[float] = None,
    current_qe: Optional[float] = None,
    active_model: str = "Sips",
    params: Optional[Dict[str, Any]] = None,
    band_source: Optional[Dict[str, Any]] = None,
    show_band: bool = True,
) -> go.Figure:
    """
    Generate interactive equilibrium isotherm plot for C28 Methylene Blue.

    Plots experimental (Ce, qe) observations alongside fitted Langmuir,
    Freundlich, and Sips continuous curves, highlighting the current operating point.

    `band_source`, when given, is a refit-results dict (same shape as
    `system.refit_models()`) holding each model's covariance matrix; a shaded
    90% uncertainty band is drawn around the *active* model's curve only,
    sampled from that covariance. It never changes which curve is drawn --
    only adds a band around it.
    """
    df_exp = system.get_experimental_data()
    ce_max = max(df_exp['Ce (mg/L)'].max() * 1.15, 350.0)
    if current_ce is not None and current_ce > ce_max:
        ce_max = current_ce * 1.15

    # Dense continuous evaluation grid
    ce_grid = np.linspace(0.05, ce_max, 400)
    ce_grid_zero = np.insert(ce_grid, 0, 0.0)

    # Retrieve parameters (benchmark or custom/refitted)
    if params is None:
        params = system.get_benchmark_parameters()

    p_lang = params['Langmuir']['parameters']
    p_freund = params['Freundlich']['parameters']
    p_sips = params['Sips']['parameters']

    qe_lang = np.insert(langmuir(ce_grid, *p_lang), 0, 0.0)
    qe_freund = np.insert(freundlich(ce_grid, *p_freund), 0, 0.0)
    qe_sips = np.insert(sips(ce_grid, *p_sips), 0, 0.0)

    fig = go.Figure()

    # Experimental observations
    fig.add_trace(go.Scatter(
        x=df_exp['Ce (mg/L)'],
        y=df_exp['qe (mg/g)'],
        mode='markers',
        name='Experimental data',
        legendrank=RANK_EXPERIMENTAL,
        marker=dict(color=COLORS['experimental'], size=11, symbol='circle',
                    line=dict(color='white', width=1.5)),
        hovertemplate="<b>Experimental point</b><br>Ce: %{x:.2f} mg/L<br>qe: %{y:.2f} mg/g<extra></extra>"
    ))

    # Uncertainty band for the active model only (drawn before its curve, so it sits behind it)
    if show_band and band_source is not None and active_model in band_source:
        fn_map = {'Sips': sips, 'Freundlich': freundlich, 'Langmuir': langmuir}
        active_fn = fn_map[active_model]
        active_mean = params[active_model]['parameters']
        active_cov = band_source[active_model].get('covariance')
        if active_cov is not None:
            # Clip to the same positivity bound the original curve_fit used:
            # a drawn parameter at/below 0 is not physically valid for these
            # isotherms (negative capacity or affinity) and would give NaN.
            draws = np.clip(mc_param_draws(active_mean, active_cov, n_draws=1500), 1e-12, None)
            curves_mc = np.array([active_fn(ce_grid, *p) for p in draws])
            lo, hi = percentile_band(curves_mc)
            lo = np.insert(lo, 0, 0.0)
            hi = np.insert(hi, 0, 0.0)
            fig.add_trace(_band_trace(
                ce_grid_zero, lo, hi,
                color='rgba(37, 99, 235, 0.15)',
                name=f"{active_model} 90% band",
            ))

    # Fitted isotherms (active model drawn thicker and labelled)
    curves = [
        ('Sips', qe_sips, COLORS['sips'], 'solid'),
        ('Freundlich', qe_freund, COLORS['freundlich'], 'dash'),
        ('Langmuir', qe_lang, COLORS['langmuir'], 'dot'),
    ]
    for rank, (m_name, qe_curve, color, dash) in enumerate(curves):
        is_active = (m_name == active_model)
        fig.add_trace(go.Scatter(
            x=ce_grid_zero,
            y=qe_curve,
            mode='lines',
            name=f"{m_name} (R² = {params[m_name]['R_squared']:.4f})" + (" ◀ active" if is_active else ""),
            legendrank=RANK_MODEL + rank,
            line=dict(color=color, width=3.5 if is_active else 1.8, dash=dash),
            hovertemplate=f"<b>{m_name} model</b><br>Ce: %{{x:.2f}} mg/L<br>qe: %{{y:.2f}} mg/g<extra></extra>"
        ))

    # Current Operating Point indicator
    if current_ce is not None and current_qe is not None:
        fig.add_trace(_operating_point_trace(
            current_ce, current_qe,
            f"  Ce={current_ce:.2f}, qe={current_qe:.2f}",
            "<b>Current operating point</b><br>Ce: %{x:.2f} mg/L<br>qe: %{y:.2f} mg/g<extra></extra>",
        ))

    return _apply_clean_layout(
        fig,
        title="Equilibrium isotherm",
        subtitle=f"Methylene Blue on C28 · lines = fitted isotherms, points = experiment · active model: {active_model}",
        x_title="Equilibrium concentration, Cₑ (mg/L)",
        y_title="Adsorption capacity, qₑ (mg/g)",
    )


def plot_c28_dosage_removal_curve(
    system,
    c0: float,
    current_dosage: Optional[float] = None,
    current_removal: Optional[float] = None,
    active_model: str = "Sips",
    params: Optional[Dict[str, Any]] = None,
    band_source: Optional[Dict[str, Any]] = None,
    show_band: bool = True,
) -> go.Figure:
    """
    Generate interactive Removal % vs. Dosage curve for C28 at a specified C0.

    `band_source`/`show_band`: see `plot_c28_isotherms`. The band here is
    built by solving the same implicit mass-balance equation once per Monte
    Carlo parameter draw (fewer draws than the isotherm band, since each one
    costs a root-find at every dosage grid point).
    """
    d_max = max(5.0, (current_dosage * 1.25) if current_dosage else 5.0)
    dosage_grid = np.linspace(0.0, d_max, 80)

    if params is None:
        params = system.get_benchmark_parameters()

    fn = system._MODEL_SPECS[active_model]['function']
    p = params[active_model]['parameters']

    rem_list = []
    for d in dosage_grid:
        _, _, r = solve_batch_mass_balance_brent(c0, d, fn, p)
        rem_list.append(r)

    fig = go.Figure()

    # Uncertainty band (drawn first, so it sits behind the curve)
    if show_band and band_source is not None and active_model in band_source:
        active_cov = band_source[active_model].get('covariance')
        if active_cov is not None:
            draws = np.clip(mc_param_draws(p, active_cov, n_draws=200), 1e-12, None)
            rem_rows = []
            for draw in draws:
                try:
                    row = [solve_batch_mass_balance_brent(c0, d, fn, draw)[2] for d in dosage_grid]
                except (ValueError, RuntimeError):
                    # A wild parameter draw occasionally fails to bracket a root;
                    # skip that one draw rather than fail the whole band.
                    continue
                rem_rows.append(row)
            rem_mc = np.array(rem_rows) if rem_rows else np.tile(rem_list, (1, 1))
            lo, hi = percentile_band(rem_mc)
            fig.add_trace(_band_trace(
                dosage_grid, lo, hi,
                color='rgba(37, 99, 235, 0.15)',
                name=f"{active_model} 90% band",
            ))

    fig.add_trace(go.Scatter(
        x=dosage_grid,
        y=rem_list,
        mode='lines',
        name=f"Predicted removal ({active_model})",
        legendrank=RANK_MODEL,
        line=dict(color=COLORS['sips'], width=3),
        hovertemplate="Dosage: %{x:.2f} g/L<br>Removal: %{y:.2f}%<extra></extra>"
    ))

    if current_dosage is not None and current_removal is not None:
        fig.add_trace(_operating_point_trace(
            current_dosage, current_removal,
            f"  D={current_dosage:.2f} g/L, R={current_removal:.1f}%",
            "<b>Current operating point</b><br>Dosage: %{x:.2f} g/L<br>Removal: %{y:.2f}%<extra></extra>",
            right=not (current_dosage > d_max * 0.6),
        ))

    # Reference domain shading (0.1 to 5.0 g/L)
    fig.add_vrect(
        x0=0.1, x1=min(5.0, d_max),
        fillcolor=COLORS['domain_box'],
        layer='below',
        line=dict(color=COLORS['domain_border'], width=1, dash='dot'),
        annotation_text="Evaluated range 0.1–5 g/L",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color='#15803D'),
    )

    return _apply_clean_layout(
        fig,
        title="Removal % vs adsorbent dosage",
        subtitle=f"Methylene Blue on C28 · C₀ = {c0:.1f} mg/L · {active_model} isotherm + mass balance",
        x_title="Adsorbent dosage, D (g/L)",
        y_title="Removal (%)",
        y_range=[0, 105],
    )


def plot_silversol_removal_curves(
    system,
    current_c0: Optional[float] = None,
    current_dosage: Optional[float] = None,
    current_removal: Optional[float] = None,
    show_separate_baselines: bool = False,
    params: Optional[Dict[str, Any]] = None,
    band_source: Optional[Dict[str, Any]] = None,
    show_band: bool = True,
) -> go.Figure:
    """
    Generate interactive 2D Dose-Response Removal curves for Silversol Pb(II).

    Plots experimental points, shared concentration-aware continuous curves for
    C0 = 100, 300, 500 mg/L, optional custom C0 curve, and highlights the
    validated experimental domain [5, 35] g/L vs. extrapolation zones.
    """
    df_exp = system.get_experimental_data()
    d_max = max(45.0, (current_dosage * 1.25) if current_dosage else 45.0)
    d_grid = np.linspace(0.1, d_max, 250)

    if params is None:
        params = system.get_benchmark_parameters()

    a, b, k = params['Shared Concentration-Aware']['parameters']

    fig = go.Figure()

    # Uncertainty band around the curve for the *currently selected* C0 only
    # (drawn first, so it sits behind everything else) -- banding all three
    # standard curves plus a custom one would just be visual noise.
    if show_band and current_c0 is not None and band_source is not None:
        shared_cov = band_source.get('Shared Concentration-Aware', {}).get('covariance')
        if shared_cov is not None:
            draws = mc_param_draws((a, b, k), shared_cov, n_draws=1500)
            rem_mc = np.array([shared_saturation((d_grid, current_c0), *draw) for draw in draws])
            lo, hi = percentile_band(rem_mc)
            fig.add_trace(_band_trace(
                d_grid, lo, hi,
                color='rgba(220, 38, 38, 0.10)',
                name="90% band (selected C₀)",
            ))

    # Validated experimental domain shading (5 to 35 g/L)
    fig.add_vrect(
        x0=5.0, x1=35.0,
        fillcolor=COLORS['domain_box'],
        layer='below',
        line=dict(color=COLORS['domain_border'], width=1.5, dash='dash'),
        annotation_text="Validated range 5–35 g/L",
        annotation_position="top left",
        annotation_font=dict(size=10, color='#15803D'),
    )

    conc_configs = [
        (100.0, COLORS['shared_100']),
        (300.0, COLORS['shared_300']),
        (500.0, COLORS['shared_500']),
    ]

    # Experimental observations (one legend entry toggles all points; colour = C0)
    for i, (c0_val, col) in enumerate(conc_configs):
        sub = df_exp[df_exp['C0 (mg/L)'] == c0_val]
        fig.add_trace(go.Scatter(
            x=sub['Dosage (g/L)'],
            y=sub['Removal experimental (%)'],
            mode='markers',
            name="Experimental data (colour = C₀)",
            legendgroup='experimental',
            showlegend=(i == 0),
            legendrank=RANK_EXPERIMENTAL,
            marker=dict(color=col, size=12, symbol='circle', line=dict(color='black', width=1.5)),
            hovertemplate=f"<b>Experimental, C₀ = {int(c0_val)} mg/L</b><br>Dosage: %{{x:.1f}} g/L<br>Removal: %{{y:.2f}}%<extra></extra>"
        ))

    # Shared model curves for the three tested C0 levels (one legend entry for
    # all three -- otherwise the legend grows to 7 one-per-row entries in this
    # narrow column, which is the main thing that looked cluttered here).
    for i, (c0_val, col) in enumerate(conc_configs):
        r_shared = shared_saturation((d_grid, c0_val), a, b, k)
        fig.add_trace(go.Scatter(
            x=d_grid,
            y=r_shared,
            mode='lines',
            name="Reference C₀ = 100/300/500 mg/L",
            legendgroup='reference_curves',
            showlegend=(i == 0),
            legendrank=RANK_MODEL,
            line=dict(color=col, width=2.5),
            hovertemplate=f"<b>Model, C₀ = {int(c0_val)} mg/L</b><br>Dosage: %{{x:.2f}} g/L<br>Removal: %{{y:.2f}}%<extra></extra>"
        ))

    # Optional separate baseline fits (one legend entry for all three)
    if show_separate_baselines and 'Separate Baselines' in params:
        for i, (c0_val, col) in enumerate(conc_configs):
            sep = params['Separate Baselines'][c0_val]
            r_sep = saturation(d_grid, sep['Rmax'], sep['k'])
            fig.add_trace(go.Scatter(
                x=d_grid,
                y=r_sep,
                mode='lines',
                name="Separate baselines (dotted)",
                legendgroup='separate',
                showlegend=(i == 0),
                legendrank=RANK_EXTRA,
                line=dict(color=col, width=1.5, dash='dot'),
                hovertemplate=f"<b>Separate baseline, C₀ = {int(c0_val)} mg/L</b><br>Dosage: %{{x:.2f}} g/L<br>Removal: %{{y:.2f}}%<extra></extra>"
            ))

    # Custom C0 curve if different from standard levels
    if current_c0 is not None and not np.isclose(current_c0, [100.0, 300.0, 500.0], atol=1e-3).any():
        r_custom = shared_saturation((d_grid, current_c0), a, b, k)
        fig.add_trace(go.Scatter(
            x=d_grid,
            y=r_custom,
            mode='lines',
            name=f"Selected C₀ = {current_c0:.0f} mg/L",
            legendrank=RANK_EXTRA + 1,
            line=dict(color=COLORS['custom_c0'], width=3, dash='dash'),
            hovertemplate=f"<b>Model, C₀ = {current_c0:.1f} mg/L</b><br>Dosage: %{{x:.2f}} g/L<br>Removal: %{{y:.2f}}%<extra></extra>"
        ))

    # Current Operating Condition indicator
    if current_dosage is not None and current_removal is not None and current_c0 is not None:
        fig.add_trace(_operating_point_trace(
            current_dosage, current_removal,
            f"  D={current_dosage:.1f} g/L, R={current_removal:.1f}%",
            "<b>Current operating point</b><br>Dosage: %{x:.2f} g/L<br>Removal: %{y:.2f}%<extra></extra>",
            right=not (current_dosage > 20),
        ))

    return _apply_clean_layout(
        fig,
        title="Removal % vs adsorbent dosage",
        subtitle="Pb(II) on nano-silversol-coated carbon · shared concentration-aware dose-response model",
        x_title="Adsorbent dosage, D (g/L)",
        y_title="Pb(II) removal (%)",
        y_range=[0, 105],
    )


def plot_silversol_capacity_curves(
    system,
    current_c0: Optional[float] = None,
    current_dosage: Optional[float] = None,
    current_qe: Optional[float] = None,
    params: Optional[Dict[str, Any]] = None,
    band_source: Optional[Dict[str, Any]] = None,
    show_band: bool = True,
) -> go.Figure:
    """
    Generate interactive Equilibrium Capacity (qe) vs. Dosage curves for Silversol Pb(II).
    Demonstrates the characteristic hyperbola-like drop in capacity as dosage increases.
    """
    d_max = max(45.0, (current_dosage * 1.25) if current_dosage else 45.0)
    d_grid = np.linspace(1.0, d_max, 200)

    if params is None:
        params = system.get_benchmark_parameters()

    a, b, k = params['Shared Concentration-Aware']['parameters']

    fig = go.Figure()

    # Uncertainty band around the curve for the currently selected C0 only
    if show_band and current_c0 is not None and band_source is not None:
        shared_cov = band_source.get('Shared Concentration-Aware', {}).get('covariance')
        if shared_cov is not None:
            draws = mc_param_draws((a, b, k), shared_cov, n_draws=1500)
            qe_mc = np.array([
                (current_c0 * shared_saturation((d_grid, current_c0), *draw)) / (100.0 * d_grid)
                for draw in draws
            ])
            lo, hi = percentile_band(qe_mc)
            fig.add_trace(_band_trace(
                d_grid, lo, hi,
                color='rgba(220, 38, 38, 0.10)',
                name="90% band (selected C₀)",
            ))

    # Validated experimental domain shading (5 to 35 g/L)
    fig.add_vrect(
        x0=5.0, x1=35.0,
        fillcolor=COLORS['domain_box'],
        layer='below',
        line=dict(color=COLORS['domain_border'], width=1.5, dash='dash'),
        annotation_text="Validated range 5–35 g/L",
        annotation_position="top right",
        annotation_font=dict(size=10, color='#15803D'),
    )

    conc_configs = [
        (100.0, COLORS['shared_100']),
        (300.0, COLORS['shared_300']),
        (500.0, COLORS['shared_500']),
    ]

    # One legend entry for all three reference curves (same consolidation as
    # the removal chart, for the same reason -- fewer one-per-row legend
    # lines in this narrow column).
    for i, (c0_val, col) in enumerate(conc_configs):
        rem = shared_saturation((d_grid, c0_val), a, b, k)
        qe = (c0_val * rem) / (100.0 * d_grid)
        fig.add_trace(go.Scatter(
            x=d_grid,
            y=qe,
            mode='lines',
            name="Reference C₀ = 100/300/500 mg/L",
            legendgroup='reference_curves',
            showlegend=(i == 0),
            legendrank=RANK_MODEL,
            line=dict(color=col, width=2.5),
            hovertemplate=f"<b>C₀ = {int(c0_val)} mg/L</b><br>Dosage: %{{x:.2f}} g/L<br>Capacity qₑ: %{{y:.2f}} mg/g<extra></extra>"
        ))

    if current_c0 is not None and not np.isclose(current_c0, [100.0, 300.0, 500.0], atol=1e-3).any():
        rem_custom = shared_saturation((d_grid, current_c0), a, b, k)
        qe_custom = (current_c0 * rem_custom) / (100.0 * d_grid)
        fig.add_trace(go.Scatter(
            x=d_grid,
            y=qe_custom,
            mode='lines',
            name=f"Selected C₀ = {current_c0:.0f} mg/L",
            legendrank=RANK_EXTRA,
            line=dict(color=COLORS['custom_c0'], width=3, dash='dash'),
            hovertemplate=f"<b>C₀ = {current_c0:.1f} mg/L</b><br>Dosage: %{{x:.2f}} g/L<br>Capacity qₑ: %{{y:.2f}} mg/g<extra></extra>"
        ))

    if current_dosage is not None and current_qe is not None:
        fig.add_trace(_operating_point_trace(
            current_dosage, current_qe,
            f"  D={current_dosage:.1f} g/L, qe={current_qe:.2f} mg/g",
            "<b>Current operating point</b><br>Dosage: %{x:.2f} g/L<br>Capacity qₑ: %{y:.2f} mg/g<extra></extra>",
        ))

    return _apply_clean_layout(
        fig,
        title="Adsorption capacity vs adsorbent dosage",
        subtitle="Pb(II) on nano-silversol-coated carbon · qₑ derived from predicted removal by mass balance",
        x_title="Adsorbent dosage, D (g/L)",
        y_title="Adsorption capacity, qₑ (mg/g)",
    )


def plot_batch_heatmap(
    batch_df: pd.DataFrame,
    system_id: str,
    metric_col: str = "Removal (%)"
) -> go.Figure:
    """
    Generate an interactive 2D heatmap / contour plot of batch simulation results.
    """
    # Pivot for 2D representation
    if 'Model' in batch_df.columns and len(batch_df['Model'].unique()) > 1:
        # Default to Sips for C28 if multiple models are in batch_df
        df_plot = batch_df[batch_df['Model'] == 'Sips'].copy()
    else:
        df_plot = batch_df.copy()

    pivot = df_plot.pivot(
        index='Dosage (g/L)',
        columns='C0 (mg/L)',
        values=metric_col
    )

    fig = go.Figure(data=go.Contour(
        z=pivot.values,
        x=pivot.columns.values,
        y=pivot.index.values,
        colorscale='Viridis',
        contours=dict(
            coloring='heatmap',
            showlabels=True,
            labelfont=dict(size=11, color='white')
        ),
        colorbar=dict(title=f"<b>{metric_col}</b>")
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>Simulation Heatmap: {metric_col} across Dosage & Initial Concentration</b>",
            font=dict(size=15)
        ),
        xaxis=dict(title="<b>Initial Concentration, C₀ (mg/L)</b>"),
        yaxis=dict(title="<b>Adsorbent Dosage, D (g/L)</b>"),
        template='plotly_white',
        margin=dict(l=60, r=40, t=60, b=60)
    )

    return fig


def plot_batch_surface_3d(
    batch_df: pd.DataFrame,
    metric_col: str = "Removal (%)"
) -> go.Figure:
    """
    Generate an interactive 3D Surface Plot of batch simulation results.
    """
    if 'Model' in batch_df.columns and len(batch_df['Model'].unique()) > 1:
        df_plot = batch_df[batch_df['Model'] == 'Sips'].copy()
    else:
        df_plot = batch_df.copy()

    pivot = df_plot.pivot(
        index='Dosage (g/L)',
        columns='C0 (mg/L)',
        values=metric_col
    )

    fig = go.Figure(data=[go.Surface(
        z=pivot.values,
        x=pivot.columns.values,
        y=pivot.index.values,
        colorscale='Viridis',
        colorbar=dict(title=f"<b>{metric_col}</b>")
    )])

    fig.update_layout(
        title=dict(
            text=f"<b>3D Response Surface: {metric_col}</b>",
            font=dict(size=15)
        ),
        scene=dict(
            xaxis_title="C₀ (mg/L)",
            yaxis_title="Dosage (g/L)",
            zaxis_title=metric_col,
            camera=dict(eye=dict(x=-1.5, y=-1.5, z=1.2))
        ),
        template='plotly_white',
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig
