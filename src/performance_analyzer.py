"""
performance_analyzer.py - Analyse SRAM transistor measurement data.

Provides functions to:
  • find optimal access-transistor width
  • evaluate stability-vs-area trade-offs (Pareto front)
  • compare SPICE model predictions
  • assess temperature sensitivity
  • calculate design margins
"""

import numpy as np
import pandas as pd

# TP specification limits
SPEC_TIME_NS = 15.0        # max charge / discharge time
SPEC_STABILITY_MIN = 80.0  # minimum stability score (%)


# 1. Optimal access transistor


def find_optimal_access_transistor(df: pd.DataFrame,
                                   spice_model: str = 'SPICE3',
                                   temp_c: float = 25.0):
    """
    Find the minimum access-transistor width that meets both
    tLH < 15 ns and tHL < 15 ns for the given model & temperature.

    Returns
    -------
    dict  – {width, tLH, tHL, area, margin_pct}  or None if no config passes
    """
    sub = df[
        (df['Transistor_Type'] == 'Access_NMOS') &
        (df['SPICE_Model'] == spice_model) &
        (df['Temperature_C'] == temp_c)
    ].copy()

    if sub.empty:
        return None

    # Aggregate by width (median across teams)
    agg = sub.groupby('Width_um').agg(
        tLH=('Charge_Time_ns', 'median'),
        tHL=('Discharge_Time_ns', 'median'),
        area=('Area_um2', 'first'),
    ).reset_index()

    # Filter configs that pass both timing specs
    passing = agg[(agg['tLH'] < SPEC_TIME_NS) & (agg['tHL'] < SPEC_TIME_NS)]

    if passing.empty:
        return None

    # Choose smallest width (minimises area)
    best = passing.sort_values('Width_um').iloc[0]
    margin = (SPEC_TIME_NS - best['tLH']) / SPEC_TIME_NS * 100

    return {
        'width_um': best['Width_um'],
        'tLH_ns': round(best['tLH'], 2),
        'tHL_ns': round(best['tHL'], 2),
        'area_um2': best['area'],
        'margin_pct': round(margin, 1),
    }


# 2. Stability vs Area trade-off (Pareto front)

def find_pareto_optimal(df: pd.DataFrame,
                        obj_min: str = 'Area_um2',
                        obj_max: str = 'Stability_Score'):
    """
    Multi-objective optimisation: minimise *obj_min*, maximise *obj_max*.

    Returns indices of Pareto-optimal rows (non-dominated set).
    """
    costs = df[[obj_min, obj_max]].values.copy()
    # We want to *minimise* both columns → negate the one to maximise
    costs[:, 1] = -costs[:, 1]

    n = len(costs)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        for j in range(n):
            if i == j or not is_pareto[j]:
                continue
            # j dominates i if j <= i in ALL objectives and < in at least one
            if np.all(costs[j] <= costs[i]) and np.any(costs[j] < costs[i]):
                is_pareto[i] = False
                break
    return df.index[is_pareto]


def analyze_stability_vs_area_tradeoff(df: pd.DataFrame):
    """
    For driver NMOS at 25 °C / SPICE3, return the Pareto-front rows
    along with all data for plotting.

    Returns
    -------
    (all_data, pareto_data) – two DataFrames
    """
    sub = df[
        (df['Transistor_Type'] == 'Driver_NMOS') &
        (df['SPICE_Model'] == 'SPICE3') &
        (df['Temperature_C'] == 25)
    ].copy().reset_index(drop=True)

    pareto_idx = find_pareto_optimal(sub)
    pareto_df = sub.loc[pareto_idx].sort_values('Area_um2')
    return sub, pareto_df


# 3. SPICE model comparison


def compare_spice_models(df: pd.DataFrame):
    """
    Compare SPICE1 vs SPICE3 charge-time predictions for access transistors
    at 25 °C.

    Returns
    -------
    dict with comparison metrics & per-width data
    """
    sub = df[
        (df['Transistor_Type'] == 'Access_NMOS') &
        (df['Temperature_C'] == 25)
    ]

    pivot = sub.groupby(['Width_um', 'SPICE_Model'])['Charge_Time_ns'] \
               .median().unstack(fill_value=np.nan)

    if 'SPICE1' not in pivot.columns or 'SPICE3' not in pivot.columns:
        return None

    comparison = pivot.dropna()
    comparison['Delta_ns'] = comparison['SPICE3'] - comparison['SPICE1']
    comparison['Delta_pct'] = (
        comparison['Delta_ns'] / comparison['SPICE1'] * 100
    )

    mae = comparison['Delta_ns'].abs().mean()
    mean_pct = comparison['Delta_pct'].mean()

    return {
        'per_width': comparison.reset_index(),
        'MAE_ns': round(mae, 2),
        'mean_delta_pct': round(mean_pct, 1),
    }


# 4. Temperature sensitivity

def temperature_sensitivity_analysis(df: pd.DataFrame,
                                     transistor_type: str = 'Access_NMOS'):
    """
    For each temperature point, compute median tLH grouped by width.

    Returns
    -------
    pd.DataFrame with columns [Width_um, Temperature_C, tLH_median, tHL_median]
    """
    sub = df[
        (df['Transistor_Type'] == transistor_type) &
        (df['SPICE_Model'] == 'SPICE3')
    ]

    agg = sub.groupby(['Width_um', 'Temperature_C']).agg(
        tLH_median=('Charge_Time_ns', 'median'),
        tHL_median=('Discharge_Time_ns', 'median'),
    ).reset_index()

    return agg


# 5. Design margins


def calculate_design_margins(df: pd.DataFrame):
    """
    Compute safety margins for each transistor type at worst-case
    temperature (+125 °C) with SPICE3.

    Returns
    -------
    list of dicts  – one per transistor type
    """
    results = []
    for t_type in df['Transistor_Type'].unique():
        sub = df[
            (df['Transistor_Type'] == t_type) &
            (df['SPICE_Model'] == 'SPICE3') &
            (df['Temperature_C'] == 125)
        ]
        if sub.empty:
            continue

        agg = sub.groupby('Width_um').agg(
            tLH=('Charge_Time_ns', 'median'),
            tHL=('Discharge_Time_ns', 'median'),
            stability=('Stability_Score', 'median'),
            area=('Area_um2', 'first'),
        ).reset_index()

        # Pick the row with best balance (passes timing AND max stability)
        passing = agg[(agg['tLH'] < SPEC_TIME_NS) & (agg['tHL'] < SPEC_TIME_NS)]
        if passing.empty:
            best = agg.sort_values('tLH').iloc[0]
        else:
            best = passing.sort_values('stability', ascending=False).iloc[0]

        speed_margin = (SPEC_TIME_NS - best['tLH']) / SPEC_TIME_NS * 100
        stab_margin = (best['stability'] - SPEC_STABILITY_MIN) / 20.0 * 100

        results.append({
            'transistor_type': t_type,
            'width_um': best['Width_um'],
            'tLH_ns': round(best['tLH'], 2),
            'tHL_ns': round(best['tHL'], 2),
            'stability': round(best['stability'], 1),
            'area_um2': best['area'],
            'speed_margin_pct': round(speed_margin, 1),
            'stability_margin_pct': round(stab_margin, 1),
        })

    return results


# 6. Full report helper

def generate_analysis_report(df: pd.DataFrame) -> str:
    """
    Build the complete text analysis report.

    Returns
    -------
    str – formatted multi-line report
    """
    lines = []
    sep = "=" * 60

    lines.append(sep)
    lines.append("  SRAM TRANSISTOR OPTIMIZATION ANALYSIS REPORT")
    lines.append(sep)
    lines.append("")

    # Dataset summary
    lines.append("DATASET SUMMARY:")
    lines.append(f"  Total measurements  : {len(df)}")
    lines.append(f"  Teams contributing  : {df['Team_ID'].nunique()}")
    lines.append(f"  SPICE models        : {', '.join(sorted(df['SPICE_Model'].unique()))}")
    temps = sorted(df['Temperature_C'].unique())
    lines.append(f"  Temperature range   : {temps[0]}°C to {temps[-1]}°C")
    lines.append("")

    # Optimal access transistor for each SPICE model
    lines.append("OPTIMAL CONFIGURATIONS FOUND:")
    lines.append("-" * 40)
    lines.append("Access Transistors (M1, M6):")
    for model in ['SPICE1', 'SPICE3']:
        opt = find_optimal_access_transistor(df, spice_model=model, temp_c=25)
        if opt:
            check = "✓" if opt['tLH_ns'] < SPEC_TIME_NS else "✗"
            lines.append(
                f"  {model}: W = {opt['width_um']:.0f} µm → "
                f"tLH = {opt['tLH_ns']:.1f} ns {check}"
            )
        else:
            lines.append(f"  {model}: No configuration meets spec")

    # Driver NMOS
    lines.append("")
    lines.append("Driver NMOS (M2, M4):")
    driver_sub = df[
        (df['Transistor_Type'] == 'Driver_NMOS') &
        (df['SPICE_Model'] == 'SPICE3') &
        (df['Temperature_C'] == 25)
    ]
    if not driver_sub.empty:
        best_drv = driver_sub.sort_values('Stability_Score', ascending=False).iloc[0]
        lines.append(
            f"  Optimal: W = {best_drv['Width_um']:.0f} µm "
            f"(stability = {best_drv['Stability_Score']:.0f}%, "
            f"area = {best_drv['Area_um2']:.0f} µm²)"
        )

    # Load PMOS
    lines.append("")
    lines.append("Load PMOS (M3, M5):")
    load_sub = df[
        (df['Transistor_Type'] == 'Load_PMOS') &
        (df['SPICE_Model'] == 'SPICE3') &
        (df['Temperature_C'] == 25)
    ]
    if not load_sub.empty:
        best_ld = load_sub.sort_values('Stability_Score', ascending=False).iloc[0]
        lines.append(
            f"  Optimal: W = {best_ld['Width_um']:.0f} µm "
            f"(balanced write capability)"
        )

    # Total cell area estimate
    lines.append("")
    opt_s3 = find_optimal_access_transistor(df, 'SPICE3', 25)
    area_access = opt_s3['area_um2'] if opt_s3 else 0
    area_driver = best_drv['Area_um2'] if not driver_sub.empty else 0
    area_load = best_ld['Area_um2'] if not load_sub.empty else 0
    total_area = area_access + area_driver + area_load
    lines.append(f"TOTAL CELL AREA: {total_area:.0f} µm²")
    lines.append("")

    # Design margins at worst-case temperature
    lines.append("PERFORMANCE MARGINS (worst-case +125°C, SPICE3):")
    lines.append("-" * 40)
    margins = calculate_design_margins(df)
    for m in margins:
        lines.append(
            f"  {m['transistor_type']:20s}  W={m['width_um']:.0f} µm  "
            f"tLH={m['tLH_ns']:.1f} ns  "
            f"speed margin={m['speed_margin_pct']:+.1f}%  "
            f"stability margin={m['stability_margin_pct']:+.1f}%"
        )
    lines.append("")

    # Temperature robustness
    lines.append("TEMPERATURE ROBUSTNESS:")
    lines.append("-" * 40)
    temp_data = temperature_sensitivity_analysis(df, 'Access_NMOS')
    if not temp_data.empty:
        worst = temp_data.loc[temp_data['tLH_median'].idxmax()]
        lines.append(
            f"  Worst case: T={worst['Temperature_C']:.0f}°C, "
            f"W={worst['Width_um']:.0f} µm → tLH={worst['tLH_median']:.1f} ns"
        )
        # Check if optimal config still passes at 125 C
        if opt_s3:
            hot = temp_data[
                (temp_data['Width_um'] == opt_s3['width_um']) &
                (temp_data['Temperature_C'] == 125)
            ]
            if not hot.empty:
                t125 = hot['tLH_median'].values[0]
                status = "PASS ✓" if t125 < SPEC_TIME_NS else "FAIL ✗"
                lines.append(
                    f"  Optimal config at +125°C: tLH={t125:.1f} ns  [{status}]"
                )
    lines.append("")

    # SPICE comparison
    lines.append("SPICE MODEL COMPARISON:")
    lines.append("-" * 40)
    cmp = compare_spice_models(df)
    if cmp:
        lines.append(
            f"  Mean absolute difference: {cmp['MAE_ns']:.1f} ns"
        )
        lines.append(
            f"  SPICE3 predicts on avg. {cmp['mean_delta_pct']:.0f}% "
            f"slower charge times than SPICE1"
        )
        lines.append(
            "  → SPICE3 requires larger W to meet same specs"
        )
        lines.append(
            "  → SPICE3 recommended for final validation"
        )
    lines.append("")
    lines.append(sep)
    lines.append("  Report generated by SRAM Transistor Optimizer")
    lines.append(sep)

    return "\n".join(lines)

if __name__ == '__main__':
    import os
    from data_loader import load_experimental_data
    from data_cleaner import clean_dataset

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    df = load_experimental_data(os.path.join(base, 'data', 'raw_measurements.csv'))
    df = clean_dataset(df)
    print("\n" + generate_analysis_report(df))
