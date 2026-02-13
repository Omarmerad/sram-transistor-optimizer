"""
visualizer.py - Interactive Plotly visualisations for SRAM analysis.

Generates five professional, research-grade HTML plots:
  1. Access Transistor Optimization Abaque
  2. 3-D Optimization Surface (Area / Stability)
  3. Comparative Performance Dashboard (4 panels)
  4. SPICE Model Comparison Abaque
  5. Temperature Sensitivity Analysis
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.performance_analyzer import (
    find_optimal_access_transistor,
    analyze_stability_vs_area_tradeoff,
    compare_spice_models,
    temperature_sensitivity_analysis,
    calculate_design_margins,
    find_pareto_optimal,
    SPEC_TIME_NS,
)

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728',
          '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
TEMPLATE = 'plotly_white'


def _save(fig, path):
    """Write HTML and print confirmation."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.write_html(path, include_plotlyjs='cdn')
    print(f"  [✓] Saved → {path}")


# Plot 1 – Access Transistor Optimization Abaque


def create_access_optimization_abaque(df: pd.DataFrame, out_dir: str):
    """
    Line plot: Width (µm) vs tLH (ns) for each SPICE model,
    with 15 ns spec line, green passing zone, optimal-point annotations,
    and a dropdown to switch temperature.
    """
    sub = df[df['Transistor_Type'] == 'Access_NMOS'].copy()
    temps = sorted(sub['Temperature_C'].unique())
    models = sorted(sub['SPICE_Model'].unique())

    fig = go.Figure()
    visibility_map = []  # (temp, model) per trace

    for temp in temps:
        for i, model in enumerate(models):
            grp = sub[(sub['Temperature_C'] == temp) &
                      (sub['SPICE_Model'] == model)]
            agg = grp.groupby('Width_um').agg(
                tLH_med=('Charge_Time_ns', 'median'),
                tLH_min=('Charge_Time_ns', 'min'),
                tLH_max=('Charge_Time_ns', 'max'),
                area=('Area_um2', 'first'),
            ).reset_index().sort_values('Width_um')

            visible = (temp == 25)  # default view: 25 °C

            # Shaded error band
            fig.add_trace(go.Scatter(
                x=pd.concat([agg['Width_um'], agg['Width_um'][::-1]]),
                y=pd.concat([agg['tLH_min'], agg['tLH_max'][::-1]]),
                fill='toself', fillcolor=f'rgba({",".join(str(int(c)) for c in px.colors.hex_to_rgb(COLORS[i]))},0.12)',
                line=dict(width=0),
                showlegend=False,
                hoverinfo='skip',
                visible=visible,
            ))
            visibility_map.append((temp, 'band'))

            # Main curve
            fig.add_trace(go.Scatter(
                x=agg['Width_um'], y=agg['tLH_med'],
                mode='lines+markers',
                name=f'{model}',
                line=dict(color=COLORS[i], width=2.5),
                marker=dict(size=8),
                customdata=np.column_stack([agg['area'], [model]*len(agg),
                                            [temp]*len(agg)]),
                hovertemplate=(
                    '<b>W = %{x:.0f} µm</b><br>'
                    'tLH = %{y:.2f} ns<br>'
                    'Area = %{customdata[0]:.0f} µm²<br>'
                    'Model: %{customdata[1]}<br>'
                    'Temp: %{customdata[2]}°C'
                    '<extra></extra>'
                ),
                visible=visible,
            ))
            visibility_map.append((temp, 'line'))

    # Spec limit line (always visible)
    fig.add_hline(y=SPEC_TIME_NS, line_dash='dash', line_color='red',
                  annotation_text='Spec limit: 15 ns',
                  annotation_position='top left')

    # Green passing zone
    fig.add_hrect(y0=0, y1=SPEC_TIME_NS,
                  fillcolor='rgba(44,160,44,0.07)',
                  line_width=0, layer='below')

    # Annotations for optimal points at 25 °C
    for model in models:
        opt = find_optimal_access_transistor(df, model, 25)
        if opt:
            fig.add_annotation(
                x=opt['width_um'], y=opt['tLH_ns'],
                text=f"Optimal: W={opt['width_um']:.0f} µm<br>"
                     f"tLH={opt['tLH_ns']:.1f} ns",
                showarrow=True, arrowhead=2, arrowsize=1.2,
                ax=40, ay=-40,
                font=dict(size=11),
                bgcolor='white', bordercolor=COLORS[0], borderwidth=1,
            )

    # Dropdown for temperature
    buttons = []
    for temp in temps:
        vis = []
        for vm_temp, _ in visibility_map:
            vis.append(vm_temp == temp)
        buttons.append(dict(
            label=f'{temp}°C',
            method='update',
            args=[{'visible': vis}],
        ))

    fig.update_layout(
        template=TEMPLATE,
        title=dict(
            text='Optimization Abaque: Access Transistor Sizing',
            font=dict(size=18),
        ),
        xaxis=dict(title='Width W (µm)', dtick=1, range=[1.5, 10.5]),
        yaxis=dict(title='Charge Time tLH (ns)', rangemode='tozero'),
        legend=dict(x=1.02, y=1, bordercolor='grey', borderwidth=1),
        updatemenus=[dict(
            buttons=buttons,
            direction='down', x=0.02, y=0.98,
            xanchor='left', yanchor='top',
            bgcolor='white',
            pad=dict(r=10, t=10),
            showactive=True,
            active=temps.index(25) if 25 in temps else 0,
        )],
        margin=dict(r=160),
        hovermode='x unified',
    )

    _save(fig, os.path.join(out_dir, 'access_optimization_abaque.html'))
    return fig


# Plot 2 – 3-D Optimization Surface

def create_3d_optimization_surface(df: pd.DataFrame, out_dir: str):
    """
    3-D surface: Driver width × Load width × Area,
    coloured by stability score.
    """
    # Build a synthetic grid: one row per (W_driver, W_load) combination
    driver = df[(df['Transistor_Type'] == 'Driver_NMOS') &
                (df['SPICE_Model'] == 'SPICE3') &
                (df['Temperature_C'] == 25)]
    load = df[(df['Transistor_Type'] == 'Load_PMOS') &
              (df['SPICE_Model'] == 'SPICE3') &
              (df['Temperature_C'] == 25)]

    drv_widths = sorted(driver['Width_um'].unique())
    ld_widths = sorted(load['Width_um'].unique())

    drv_stab = driver.groupby('Width_um')['Stability_Score'].median()
    ld_stab = load.groupby('Width_um')['Stability_Score'].median()

    # Meshgrid
    W_drv, W_ld = np.meshgrid(drv_widths, ld_widths)
    Area = W_drv * 2 * 2 + W_ld * 2 * 2  # area = W*L*2 per pair

    # Combined stability (geometric mean)
    Stab_drv = np.array([drv_stab.get(w, 80) for w in W_drv.ravel()]).reshape(W_drv.shape)
    Stab_ld = np.array([ld_stab.get(w, 85) for w in W_ld.ravel()]).reshape(W_ld.shape)
    Stability = np.sqrt(Stab_drv * Stab_ld)

    fig = go.Figure(data=[go.Surface(
        x=W_drv, y=W_ld, z=Area,
        surfacecolor=Stability,
        colorscale=[[0, '#d62728'], [0.5, '#ff7f0e'], [1.0, '#2ca02c']],
        colorbar=dict(title='Stability (%)', len=0.6),
        hovertemplate=(
            'Driver W: %{x:.0f} µm<br>'
            'Load W: %{y:.0f} µm<br>'
            'Area: %{z:.0f} µm²<br>'
            'Stability: %{surfacecolor:.1f}%'
            '<extra></extra>'
        ),
    )])

    fig.update_layout(
        template=TEMPLATE,
        title=dict(text='3-D Trade-off Surface: Area vs Stability',
                   font=dict(size=18)),
        scene=dict(
            xaxis_title='Driver NMOS Width (µm)',
            yaxis_title='Load PMOS Width (µm)',
            zaxis_title='Total Cell Area (µm²)',
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
        ),
        margin=dict(l=10, r=10, t=60, b=10),
    )

    _save(fig, os.path.join(out_dir, '3d_tradeoff_surface.html'))
    return fig


# Plot 3 – Performance Dashboard (4 subplots)

def create_performance_dashboard(df: pd.DataFrame, out_dir: str):
    """
    4-panel dashboard:
      1. Bar – optimal W per transistor type
      2. Heatmap – tLH across temps & widths
      3. Scatter – Area vs Speed (Pareto)
      4. Box – measurement variability across teams
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            'Optimal Width per Transistor Type',
            'Charge Time vs Temperature & Width',
            'Area vs Speed Trade-off (Pareto)',
            'Measurement Variability Across Teams',
        ],
        specs=[[{'type': 'bar'}, {'type': 'heatmap'}],
               [{'type': 'scatter'}, {'type': 'box'}]],
        horizontal_spacing=0.12,
        vertical_spacing=0.14,
    )

    # ── Panel 1: Bar chart 
    margins_data = calculate_design_margins(df)
    types = [m['transistor_type'] for m in margins_data]
    widths = [m['width_um'] for m in margins_data]
    bar_colors = [COLORS[i % len(COLORS)] for i in range(len(types))]

    fig.add_trace(go.Bar(
        x=types, y=widths, marker_color=bar_colors,
        text=[f'{w:.0f} µm' for w in widths], textposition='outside',
        showlegend=False,
        hovertemplate='%{x}<br>W = %{y:.0f} µm<extra></extra>',
    ), row=1, col=1)
    fig.update_yaxes(title_text='Width (µm)', row=1, col=1)

    # ── Panel 2: Heatmap 
    access = df[(df['Transistor_Type'] == 'Access_NMOS') &
                (df['SPICE_Model'] == 'SPICE3')]
    heat = access.groupby(['Width_um', 'Temperature_C'])['Charge_Time_ns'] \
                 .median().reset_index()
    heat_pivot = heat.pivot(index='Width_um', columns='Temperature_C',
                            values='Charge_Time_ns')

    fig.add_trace(go.Heatmap(
        z=heat_pivot.values,
        x=[f'{t}°C' for t in heat_pivot.columns],
        y=[f'{w} µm' for w in heat_pivot.index],
        colorscale=[[0, '#2ca02c'], [0.6, '#ff7f0e'], [1, '#d62728']],
        colorbar=dict(title='tLH (ns)', x=1.0, len=0.4, y=0.82),
        hovertemplate='W=%{y}, T=%{x}<br>tLH=%{z:.1f} ns<extra></extra>',
    ), row=1, col=2)

    # ── Panel 3: Scatter – Area vs Speed with Pareto 
    all_data, pareto_data = analyze_stability_vs_area_tradeoff(df)
    fig.add_trace(go.Scatter(
        x=all_data['Area_um2'], y=all_data['Stability_Score'],
        mode='markers', marker=dict(size=7, color=COLORS[0], opacity=0.5),
        name='All configs', showlegend=False,
        hovertemplate='Area=%{x:.0f} µm²<br>Stability=%{y:.1f}%<extra></extra>',
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=pareto_data['Area_um2'], y=pareto_data['Stability_Score'],
        mode='markers+lines',
        marker=dict(size=10, color=COLORS[3], symbol='star'),
        line=dict(color=COLORS[3], dash='dash'),
        name='Pareto front', showlegend=False,
        hovertemplate='<b>Pareto</b><br>Area=%{x:.0f} µm²<br>'
                      'Stability=%{y:.1f}%<extra></extra>',
    ), row=2, col=1)
    fig.update_xaxes(title_text='Area (µm²)', row=2, col=1)
    fig.update_yaxes(title_text='Stability (%)', row=2, col=1)

    # ── Panel 4: Box plot per team 
    access_all = df[df['Transistor_Type'] == 'Access_NMOS']
    teams = sorted(access_all['Team_ID'].unique())
    for i, team in enumerate(teams):
        team_data = access_all[access_all['Team_ID'] == team]
        fig.add_trace(go.Box(
            y=team_data['Charge_Time_ns'],
            name=team,
            marker_color=COLORS[i % len(COLORS)],
            showlegend=False,
        ), row=2, col=2)
    fig.update_yaxes(title_text='tLH (ns)', row=2, col=2)

    fig.update_layout(
        template=TEMPLATE,
        title=dict(text='SRAM Performance Dashboard', font=dict(size=18)),
        height=750, width=1100,
        margin=dict(t=80),
    )

    _save(fig, os.path.join(out_dir, 'performance_dashboard.html'))
    return fig


# Plot 4 – SPICE Model Comparison Abaque

def create_spice_comparison_abaque(df: pd.DataFrame, out_dir: str):
    """Side-by-side lines for SPICE1 vs SPICE3 at 25 °C."""
    cmp = compare_spice_models(df)
    if cmp is None:
        print("  [!] Not enough data for SPICE comparison plot")
        return None

    pw = cmp['per_width']

    fig = go.Figure()

    for i, model in enumerate(['SPICE1', 'SPICE3']):
        fig.add_trace(go.Scatter(
            x=pw['Width_um'], y=pw[model],
            mode='lines+markers',
            name=model,
            line=dict(color=COLORS[i], width=3),
            marker=dict(size=9),
            hovertemplate=f'<b>{model}</b><br>'
                          'W=%{x:.0f} µm<br>tLH=%{y:.2f} ns<extra></extra>',
        ))

    # Shaded gap between models
    fig.add_trace(go.Scatter(
        x=pd.concat([pw['Width_um'], pw['Width_um'][::-1]]),
        y=pd.concat([pw['SPICE1'], pw['SPICE3'][::-1]]),
        fill='toself',
        fillcolor='rgba(255,127,14,0.15)',
        line=dict(width=0),
        name='Prediction gap',
        hoverinfo='skip',
    ))

    # Spec line
    fig.add_hline(y=SPEC_TIME_NS, line_dash='dash', line_color='red',
                  annotation_text='Spec limit: 15 ns')

    # Annotation for mean gap
    mid_w = pw['Width_um'].median()
    mid_s1 = pw.loc[pw['Width_um'] == pw['Width_um'].median(), 'SPICE1']
    fig.add_annotation(
        x=mid_w, y=SPEC_TIME_NS + 2,
        text=f"Avg gap: {cmp['mean_delta_pct']:.0f}%<br>"
             f"MAE: {cmp['MAE_ns']:.1f} ns",
        showarrow=False,
        font=dict(size=12, color=COLORS[1]),
        bgcolor='white', bordercolor=COLORS[1], borderwidth=1,
    )

    fig.update_layout(
        template=TEMPLATE,
        title=dict(
            text='SPICE Model Comparison: SPICE1 vs SPICE3 (Access NMOS, 25°C)',
            font=dict(size=18),
        ),
        xaxis=dict(title='Width W (µm)', dtick=1),
        yaxis=dict(title='Charge Time tLH (ns)', rangemode='tozero'),
        legend=dict(x=1.02, y=1, bordercolor='grey', borderwidth=1),
        margin=dict(r=160),
        hovermode='x unified',
    )

    _save(fig, os.path.join(out_dir, 'spice_model_comparison.html'))
    return fig


# Plot 5 – Temperature Sensitivity

def create_temperature_sensitivity_plot(df: pd.DataFrame, out_dir: str):
    """
    Grouped bar chart: tLH at each temperature for selected widths.
    """
    temp_data = temperature_sensitivity_analysis(df, 'Access_NMOS')
    if temp_data.empty:
        print("  [!] Not enough data for temperature plot")
        return None

    # Pick a few representative widths
    all_widths = sorted(temp_data['Width_um'].unique())
    selected_widths = all_widths[::max(1, len(all_widths) // 5)]  # ~5 widths
    temp_data = temp_data[temp_data['Width_um'].isin(selected_widths)]

    fig = go.Figure()

    for i, w in enumerate(selected_widths):
        wd = temp_data[temp_data['Width_um'] == w].sort_values('Temperature_C')
        fig.add_trace(go.Bar(
            x=[f'{t}°C' for t in wd['Temperature_C']],
            y=wd['tLH_median'],
            name=f'W = {w:.0f} µm',
            marker_color=COLORS[i % len(COLORS)],
            hovertemplate=f'W={w:.0f} µm<br>'
                          'T=%{x}<br>tLH=%{y:.2f} ns<extra></extra>',
        ))

    # Spec line
    fig.add_hline(y=SPEC_TIME_NS, line_dash='dash', line_color='red',
                  annotation_text='Spec limit: 15 ns',
                  annotation_position='top right')

    # Green zone
    fig.add_hrect(y0=0, y1=SPEC_TIME_NS,
                  fillcolor='rgba(44,160,44,0.06)', line_width=0,
                  layer='below')

    fig.update_layout(
        template=TEMPLATE,
        title=dict(
            text='Temperature Sensitivity: Access NMOS tLH (SPICE3)',
            font=dict(size=18),
        ),
        xaxis=dict(title='Temperature'),
        yaxis=dict(title='Charge Time tLH (ns)', rangemode='tozero'),
        barmode='group',
        legend=dict(title='Transistor Width',
                    x=1.02, y=1, bordercolor='grey', borderwidth=1),
        margin=dict(r=180),
    )

    _save(fig, os.path.join(out_dir, 'temperature_analysis.html'))
    return fig


# Convenience – generate all plots

def generate_all_plots(df: pd.DataFrame, out_dir: str):
    """Run all five visualisation functions."""
    print("\n  Generating visualisations …")
    create_access_optimization_abaque(df, out_dir)
    create_3d_optimization_surface(df, out_dir)
    create_performance_dashboard(df, out_dir)
    create_spice_comparison_abaque(df, out_dir)
    create_temperature_sensitivity_plot(df, out_dir)
    print("  All plots generated ✓")
