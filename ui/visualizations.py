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


def plot_c28_isotherms(
    system,
    current_ce: Optional[float] = None,
    current_qe: Optional[float] = None,
    active_model: str = "Sips",
    params: Optional[Dict[str, Any]] = None
) -> go.Figure:
    """
    Generate interactive equilibrium isotherm plot for C28 Methylene Blue.

    Plots experimental (Ce, qe) observations alongside fitted Langmuir,
    Freundlich, and Sips continuous curves, highlighting the current operating point.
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

    # Model curves
    # Sips (Recommended)
    fig.add_trace(go.Scatter(
        x=ce_grid_zero,
        y=qe_sips,
        mode='lines',
        name=f"Sips (Best Fit, R²={params['Sips']['R_squared']:.4f})",
        line=dict(
            color=COLORS['sips'],
            width=3.5 if active_model == 'Sips' else 1.8,
            dash='solid'
        ),
        hovertemplate="<b>Sips Model</b><br>Ce: %{x:.2f} mg/L<br>qe: %{y:.2f} mg/g<extra></extra>"
    ))

    # Freundlich
    fig.add_trace(go.Scatter(
        x=ce_grid_zero,
        y=qe_freund,
        mode='lines',
        name=f"Freundlich (R²={params['Freundlich']['R_squared']:.4f})",
        line=dict(
            color=COLORS['freundlich'],
            width=3.5 if active_model == 'Freundlich' else 1.8,
            dash='dash'
        ),
        hovertemplate="<b>Freundlich Model</b><br>Ce: %{x:.2f} mg/L<br>qe: %{y:.2f} mg/g<extra></extra>"
    ))

    # Langmuir
    fig.add_trace(go.Scatter(
        x=ce_grid_zero,
        y=qe_lang,
        mode='lines',
        name=f"Langmuir (R²={params['Langmuir']['R_squared']:.4f})",
        line=dict(
            color=COLORS['langmuir'],
            width=3.5 if active_model == 'Langmuir' else 1.8,
            dash='dot'
        ),
        hovertemplate="<b>Langmuir Model</b><br>Ce: %{x:.2f} mg/L<br>qe: %{y:.2f} mg/g<extra></extra>"
    ))

    # Experimental observations
    fig.add_trace(go.Scatter(
        x=df_exp['Ce (mg/L)'],
        y=df_exp['qe (mg/g)'],
        mode='markers',
        name='Experimental Observations (Cell 1)',
        marker=dict(
            color=COLORS['experimental'],
            size=11,
            symbol='circle',
            line=dict(color='white', width=1.5)
        ),
        hovertemplate="<b>Experimental Point</b><br>Ce: %{x:.2f} mg/L<br>qe: %{y:.2f} mg/g<extra></extra>"
    ))

    # Current Operating Point indicator
    if current_ce is not None and current_qe is not None:
        fig.add_trace(go.Scatter(
            x=[current_ce],
            y=[current_qe],
            mode='markers+text',
            name=f'Current Operating State ({active_model})',
            text=[f"  Ce={current_ce:.2f}, qe={current_qe:.2f}"],
            textposition='top right',
            marker=dict(
                color=COLORS['operating_point'],
                size=15,
                symbol='diamond',
                line=dict(color='black', width=2)
            ),
            hovertemplate="<b>Current Operating Point</b><br>Ce: %{x:.2f} mg/L<br>qe: %{y:.2f} mg/g<extra></extra>"
        ))

    fig.update_layout(
        title=dict(
            text=f"<b>C28 Methylene Blue Equilibrium Isotherm Comparison</b> (Active Model: {active_model})",
            font=dict(size=16)
        ),
        xaxis=dict(
            title="<b>Equilibrium Concentration, Cₑ (mg/L)</b>",
            gridcolor='rgba(150, 150, 150, 0.2)',
            zeroline=True,
            zerolinecolor='rgba(150, 150, 150, 0.4)'
        ),
        yaxis=dict(
            title="<b>Adsorption Capacity, qₑ (mg/g)</b>",
            gridcolor='rgba(150, 150, 150, 0.2)',
            zeroline=True,
            zerolinecolor='rgba(150, 150, 150, 0.4)'
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1,
            bgcolor='rgba(255, 255, 255, 0.7)'
        ),
        template='plotly_white',
        hovermode='closest',
        margin=dict(l=60, r=40, t=80, b=60)
    )

    return fig


def plot_c28_dosage_removal_curve(
    system,
    c0: float,
    current_dosage: Optional[float] = None,
    current_removal: Optional[float] = None,
    active_model: str = "Sips",
    params: Optional[Dict[str, Any]] = None
) -> go.Figure:
    """
    Generate interactive Removal % vs. Dosage curve for C28 at a specified C0.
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

    fig.add_trace(go.Scatter(
        x=dosage_grid,
        y=rem_list,
        mode='lines',
        name=f"Predicted Removal ({active_model}, C₀={c0:.1f} mg/L)",
        line=dict(color=COLORS['sips'], width=3),
        hovertemplate="Dosage: %{x:.2f} g/L<br>Removal: %{y:.2f}%<extra></extra>"
    ))

    if current_dosage is not None and current_removal is not None:
        fig.add_trace(go.Scatter(
            x=[current_dosage],
            y=[current_removal],
            mode='markers+text',
            name='Current Operating Condition',
            text=[f"  D={current_dosage:.2f} g/L, R={current_removal:.1f}%"],
            textposition='top left' if current_dosage > d_max * 0.6 else 'top right',
            marker=dict(
                color=COLORS['operating_point'],
                size=14,
                symbol='diamond',
                line=dict(color='black', width=2)
            ),
            hovertemplate="<b>Current Operating Point</b><br>Dosage: %{x:.2f} g/L<br>Removal: %{y:.2f}%<extra></extra>"
        ))

    # Reference domain shading (0.1 to 5.0 g/L)
    fig.add_vrect(
        x0=0.1, x1=min(5.0, d_max),
        fillcolor=COLORS['domain_box'],
        layer='below',
        line=dict(color=COLORS['domain_border'], width=1, dash='dot'),
        annotation_text="Typical Evaluated Domain (0.1–5.0 g/L)",
        annotation_position="bottom right"
    )

    fig.update_layout(
        title=dict(
            text=f"<b>C28 Removal Efficiency vs. Adsorbent Dosage</b> (C₀ = {c0:.1f} mg/L)",
            font=dict(size=15)
        ),
        xaxis=dict(
            title="<b>Adsorbent Dosage, D (g/L)</b>",
            gridcolor='rgba(150, 150, 150, 0.2)',
            zeroline=True
        ),
        yaxis=dict(
            title="<b>Pollutant Removal (%)</b>",
            range=[0, 105],
            gridcolor='rgba(150, 150, 150, 0.2)',
            zeroline=True
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1
        ),
        template='plotly_white',
        hovermode='closest',
        margin=dict(l=60, r=40, t=80, b=60)
    )

    return fig


def plot_silversol_removal_curves(
    system,
    current_c0: Optional[float] = None,
    current_dosage: Optional[float] = None,
    current_removal: Optional[float] = None,
    show_separate_baselines: bool = False,
    params: Optional[Dict[str, Any]] = None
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

    # Validated experimental domain shading (5 to 35 g/L)
    fig.add_vrect(
        x0=5.0, x1=35.0,
        fillcolor=COLORS['domain_box'],
        layer='below',
        line=dict(color=COLORS['domain_border'], width=1.5, dash='dash'),
        annotation_text="Validated Domain (5–35 g/L)",
        annotation_position="top left"
    )

    # Standard concentration curves (100, 300, 500 mg/L)
    conc_configs = [
        (100.0, "C₀ = 100 mg/L", COLORS['shared_100']),
        (300.0, "C₀ = 300 mg/L", COLORS['shared_300']),
        (500.0, "C₀ = 500 mg/L", COLORS['shared_500']),
    ]

    for c0_val, label, col in conc_configs:
        r_shared = shared_saturation((d_grid, c0_val), a, b, k)
        fig.add_trace(go.Scatter(
            x=d_grid,
            y=r_shared,
            mode='lines',
            name=f"Shared Model: {label}",
            line=dict(color=col, width=2.5),
            hovertemplate=f"<b>{label}</b><br>Dosage: %{{x:.2f}} g/L<br>Removal: %{{y:.2f}}%<extra></extra>"
        ))

        # Optional separate baseline fits
        if show_separate_baselines and 'Separate Baselines' in params:
            sep = params['Separate Baselines'][c0_val]
            r_sep = saturation(d_grid, sep['Rmax'], sep['k'])
            fig.add_trace(go.Scatter(
                x=d_grid,
                y=r_sep,
                mode='lines',
                name=f"Separate Baseline: {label}",
                line=dict(color=col, width=1.5, dash='dot'),
                hovertemplate=f"<b>Separate Baseline {label}</b><br>Dosage: %{{x:.2f}} g/L<br>Removal: %{{y:.2f}}%<extra></extra>"
            ))

    # Custom C0 curve if different from standard levels
    if current_c0 is not None and not np.isclose(current_c0, [100.0, 300.0, 500.0], atol=1e-3).any():
        r_custom = shared_saturation((d_grid, current_c0), a, b, k)
        fig.add_trace(go.Scatter(
            x=d_grid,
            y=r_custom,
            mode='lines',
            name=f"Current C₀ = {current_c0:.1f} mg/L",
            line=dict(color=COLORS['custom_c0'], width=3, dash='dash'),
            hovertemplate=f"<b>Current C₀ = {current_c0:.1f} mg/L</b><br>Dosage: %{{x:.2f}} g/L<br>Removal: %{{y:.2f}}%<extra></extra>"
        ))

    # Experimental observations (Cell 4 & 5)
    for c0_val, col in [(100.0, COLORS['shared_100']), (300.0, COLORS['shared_300']), (500.0, COLORS['shared_500'])]:
        sub = df_exp[df_exp['C0 (mg/L)'] == c0_val]
        fig.add_trace(go.Scatter(
            x=sub['Dosage (g/L)'],
            y=sub['Removal experimental (%)'],
            mode='markers',
            name=f"Exp Data: C₀={int(c0_val)} mg/L",
            marker=dict(
                color=col,
                size=12,
                symbol='circle',
                line=dict(color='black', width=1.5)
            ),
            hovertemplate=f"<b>Exp Point (C₀={int(c0_val)})</b><br>Dosage: %{{x:.1f}} g/L<br>Removal: %{{y:.2f}}%<extra></extra>"
        ))

    # Current Operating Condition indicator
    if current_dosage is not None and current_removal is not None and current_c0 is not None:
        fig.add_trace(go.Scatter(
            x=[current_dosage],
            y=[current_removal],
            mode='markers+text',
            name='Current Operating Condition',
            text=[f"  D={current_dosage:.1f} g/L, R={current_removal:.1f}%"],
            textposition='top left' if current_dosage > 20 else 'top right',
            marker=dict(
                color=COLORS['operating_point'],
                size=15,
                symbol='diamond',
                line=dict(color='black', width=2)
            ),
            hovertemplate="<b>Current Operating Point</b><br>Dosage: %{x:.2f} g/L<br>Removal: %{y:.2f}%<extra></extra>"
        ))

    fig.update_layout(
        title=dict(
            text="<b>Silversol Pb(II) Concentration-Aware Dose-Response Removal Curves</b>",
            font=dict(size=16)
        ),
        xaxis=dict(
            title="<b>Adsorbent Dosage, D (g/L)</b>",
            gridcolor='rgba(150, 150, 150, 0.2)',
            zeroline=True
        ),
        yaxis=dict(
            title="<b>Pb(II) Removal Efficiency (%)</b>",
            range=[0, 105],
            gridcolor='rgba(150, 150, 150, 0.2)',
            zeroline=True
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1,
            bgcolor='rgba(255, 255, 255, 0.7)'
        ),
        template='plotly_white',
        hovermode='closest',
        margin=dict(l=60, r=40, t=80, b=60)
    )

    return fig


def plot_silversol_capacity_curves(
    system,
    current_c0: Optional[float] = None,
    current_dosage: Optional[float] = None,
    current_qe: Optional[float] = None,
    params: Optional[Dict[str, Any]] = None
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

    # Validated experimental domain shading (5 to 35 g/L)
    fig.add_vrect(
        x0=5.0, x1=35.0,
        fillcolor=COLORS['domain_box'],
        layer='below',
        line=dict(color=COLORS['domain_border'], width=1.5, dash='dash'),
        annotation_text="Validated Domain (5–35 g/L)",
        annotation_position="top right"
    )

    conc_configs = [
        (100.0, "C₀ = 100 mg/L", COLORS['shared_100']),
        (300.0, "C₀ = 300 mg/L", COLORS['shared_300']),
        (500.0, "C₀ = 500 mg/L", COLORS['shared_500']),
    ]

    for c0_val, label, col in conc_configs:
        rem = shared_saturation((d_grid, c0_val), a, b, k)
        qe = (c0_val * rem) / (100.0 * d_grid)
        fig.add_trace(go.Scatter(
            x=d_grid,
            y=qe,
            mode='lines',
            name=f"Derived qₑ: {label}",
            line=dict(color=col, width=2.5),
            hovertemplate=f"<b>{label}</b><br>Dosage: %{{x:.2f}} g/L<br>Capacity qₑ: %{{y:.2f}} mg/g<extra></extra>"
        ))

    if current_c0 is not None and not np.isclose(current_c0, [100.0, 300.0, 500.0], atol=1e-3).any():
        rem_custom = shared_saturation((d_grid, current_c0), a, b, k)
        qe_custom = (current_c0 * rem_custom) / (100.0 * d_grid)
        fig.add_trace(go.Scatter(
            x=d_grid,
            y=qe_custom,
            mode='lines',
            name=f"Current C₀ = {current_c0:.1f} mg/L",
            line=dict(color=COLORS['custom_c0'], width=3, dash='dash'),
            hovertemplate=f"<b>Current C₀ = {current_c0:.1f} mg/L</b><br>Dosage: %{{x:.2f}} g/L<br>Capacity qₑ: %{{y:.2f}} mg/g<extra></extra>"
        ))

    if current_dosage is not None and current_qe is not None:
        fig.add_trace(go.Scatter(
            x=[current_dosage],
            y=[current_qe],
            mode='markers+text',
            name='Current Operating Condition',
            text=[f"  D={current_dosage:.1f} g/L, qe={current_qe:.2f} mg/g"],
            textposition='top right',
            marker=dict(
                color=COLORS['operating_point'],
                size=15,
                symbol='diamond',
                line=dict(color='black', width=2)
            ),
            hovertemplate="<b>Current Operating Point</b><br>Dosage: %{x:.2f} g/L<br>Capacity qₑ: %{y:.2f} mg/g<extra></extra>"
        ))

    fig.update_layout(
        title=dict(
            text="<b>Silversol Pb(II) Equilibrium Adsorption Capacity vs. Dosage</b>",
            font=dict(size=16)
        ),
        xaxis=dict(
            title="<b>Adsorbent Dosage, D (g/L)</b>",
            gridcolor='rgba(150, 150, 150, 0.2)',
            zeroline=True
        ),
        yaxis=dict(
            title="<b>Adsorption Capacity, qₑ (mg/g)</b>",
            gridcolor='rgba(150, 150, 150, 0.2)',
            zeroline=True
        ),
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=1.02,
            xanchor='right',
            x=1,
            bgcolor='rgba(255, 255, 255, 0.7)'
        ),
        template='plotly_white',
        hovermode='closest',
        margin=dict(l=60, r=40, t=80, b=60)
    )

    return fig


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
