"""
data_generator.py - Generate realistic SRAM transistor measurement data.

Simulates experimental results from 12 student teams at Polytech Nantes,
each testing different transistor dimension combinations using SPICE1 and
SPICE3 simulators across multiple temperature points.

Physics basis:
    t_charge = k_model * (C * Vdd) / (0.5 * mu * Cox * (W/L) * (Vdd - Vth)^2)
    Temperature affects mobility (mu) and threshold voltage (Vth).
"""

import numpy as np
import pandas as pd
import json
import os

# ---------------------------------------------------------------------------
# Physical constants & technology parameters
# ---------------------------------------------------------------------------
VDD = 5.0           # Supply voltage (V)
C_LOAD = 1e-12      # Load capacitance 1 pF
COX = 7e-3          # Oxide capacitance F/m^2 (typical for 2 um tech)
MU_N_BASE = 600     # Electron mobility cm^2/V.s at 25 C
MU_P_BASE = 240     # Hole mobility cm^2/V.s at 25 C
L_FIXED = 2.0       # Fixed length in um

# Reproducible randomness
RNG = np.random.RandomState(42)


# ---------------------------------------------------------------------------
# Helper physics functions
# ---------------------------------------------------------------------------

def _temperature_mobility_factor(temp_c: float) -> float:
    """Effective mobility temperature factor: (300/T)^0.6."""
    return (300.0 / (temp_c + 273.15)) ** 0.6


def _threshold_voltage(temp_c: float) -> float:
    """Vth decreases ~2 mV/°C from 0.7 V at 25 °C."""
    return 0.7 - 0.002 * (temp_c - 25.0)


def _leakage_current(w_um: float, temp_c: float) -> float:
    """Sub-threshold leakage model (exponential with temperature)."""
    base_leak = 0.01 * w_um  # uA at 25 C
    temp_factor = np.exp(0.014 * (temp_c - 25.0))
    return base_leak * temp_factor * RNG.normal(1.0, 0.10)


def calculate_charge_time(w_um, l_um, model='SPICE3', temp_c=25.0):
    """
    Compute tLH for an NMOS transistor with given dimensions.

    Parameters
    ----------
    w_um : float   – Width in micrometers
    l_um : float   – Length in micrometers
    model : str    – 'SPICE1' or 'SPICE3'
    temp_c : float – Temperature in °C

    Returns
    -------
    float – charge time in nanoseconds
    """
    mu_n = MU_N_BASE * _temperature_mobility_factor(temp_c)
    vth = _threshold_voltage(temp_c)

    # Model complexity factor
    k_model = 1.0 if model == 'SPICE1' else 1.65

    # Convert to SI-friendly intermediate (keep result in ns directly)
    # Calibrated so SPICE1 optimal access W ≈ 4 µm (tLH ≈ 11 ns)
    #            and SPICE3 optimal access W ≈ 6 µm (tLH ≈ 13 ns)
    K_CAL = 1.38e5  # calibration constant

    t_ns = k_model * K_CAL * (C_LOAD * 1e12) * l_um / (
        mu_n * (w_um / l_um) * (VDD - vth) ** 2
    )

    # Process variation noise
    t_ns *= RNG.normal(1.0, 0.08)
    return max(t_ns, 0.5)


def calculate_discharge_time(t_lh):
    """tHL is ~50-70 % of tLH (NMOS pull-down is stronger)."""
    ratio = RNG.uniform(0.50, 0.70)
    return t_lh * ratio


def calculate_stability_score(w_driver, w_access):
    """
    Stability depends on the driver/access width ratio.

    Ratio < 2.0  → 60-70 % (fails spec)
    Ratio 2-2.5  → 80-90 %
    Ratio > 2.5  → 95-100 %
    """
    ratio = w_driver / w_access
    if ratio < 2.0:
        score = RNG.uniform(60, 70)
    elif ratio < 2.5:
        score = RNG.uniform(80, 90)
    else:
        score = RNG.uniform(95, 100)
    return round(score, 1)


# ---------------------------------------------------------------------------
# Main data generator
# ---------------------------------------------------------------------------

def generate_team_data(team_id: int, transistor_type: str,
                       widths, spice_models, temperatures):
    """Generate rows for one team / one transistor type."""
    rows = []
    for w in widths:
        for model in spice_models:
            for temp in temperatures:
                t_lh = calculate_charge_time(w, L_FIXED, model, temp)
                t_hl = calculate_discharge_time(t_lh)
                area = w * L_FIXED * 2  # two transistors per type

                # Driver stability (use a representative access width of 6 um)
                if transistor_type == 'Driver_NMOS':
                    stability = calculate_stability_score(w, 6.0)
                elif transistor_type == 'Access_NMOS':
                    stability = calculate_stability_score(12.0, w)
                else:
                    stability = RNG.uniform(85, 98)

                leakage = _leakage_current(w, temp)

                # Random decimal precision (mimics real lab notebooks)
                precision = RNG.choice([1, 2])
                t_lh = round(t_lh, precision)
                t_hl = round(t_hl, precision)
                leakage = round(leakage, 3)

                rows.append({
                    'Team_ID': f'Team_{team_id:02d}',
                    'Transistor_Type': transistor_type,
                    'Width_um': w,
                    'Length_um': L_FIXED,
                    'SPICE_Model': model,
                    'Temperature_C': temp,
                    'Charge_Time_ns': t_lh,
                    'Discharge_Time_ns': t_hl,
                    'Area_um2': area,
                    'Stability_Score': round(stability, 1),
                    'Leakage_uA': abs(leakage),
                })
    return rows


def _inject_outliers(df: pd.DataFrame, n_outliers: int = 8):
    """Insert a few obviously bad data points (human / probe errors)."""
    indices = RNG.choice(df.index, size=n_outliers, replace=False)
    for idx in indices:
        col = RNG.choice(['Charge_Time_ns', 'Discharge_Time_ns'])
        df.loc[idx, col] = df.loc[idx, col] * RNG.uniform(3.0, 6.0)
    return df


def generate_full_dataset(output_path: str = None) -> pd.DataFrame:
    """
    Build the complete experimental dataset (~180-200 rows).

    Parameters
    ----------
    output_path : str, optional
        If given, save CSV to this path.

    Returns
    -------
    pd.DataFrame
    """
    spice_models = ['SPICE1', 'SPICE3']
    temperatures = [-50, 25, 125]

    # Width ranges per transistor type
    config = {
        'Access_NMOS':  list(range(2, 11)),       # 2-10 um
        'Driver_NMOS':  list(range(8, 17)),        # 8-16 um
        'Load_PMOS':    list(range(10, 23, 2)),    # 10-22 um step 2
    }

    all_rows = []
    team_id = 1

    for t_type, widths in config.items():
        # Each team tests a subset of widths (overlapping for reliability)
        for start in range(0, len(widths), 2):
            team_widths = widths[start:start + 4]
            if not team_widths:
                continue
            rows = generate_team_data(team_id, t_type,
                                      team_widths, spice_models, temperatures)
            all_rows.extend(rows)
            team_id += 1
            if team_id > 12:
                team_id = 1  # wrap around team IDs

    df = pd.DataFrame(all_rows)

    # Inject a few outliers for realism
    df = _inject_outliers(df, n_outliers=8)

    # Shuffle rows (each team submitted data in different order)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"  [✓] Dataset saved → {output_path}  ({len(df)} rows)")

    return df


# ---------------------------------------------------------------------------
# SPICE model parameter export
# ---------------------------------------------------------------------------

def generate_spice_models_json(output_path: str):
    """Write SPICE model parameters to JSON for reference."""
    models = {
        "SPICE1": {
            "description": "Level-1 Shichman-Hodges MOS model",
            "parameters": {
                "VTH0": 0.7,
                "KP_NMOS": 110e-6,
                "KP_PMOS": 44e-6,
                "LAMBDA": 0.04,
                "TOX": 50e-9,
                "model_complexity_factor": 1.0,
            },
        },
        "SPICE3": {
            "description": "BSIM3v3 short-channel MOS model",
            "parameters": {
                "VTH0": 0.7,
                "K1": 0.53,
                "K2": -0.0186,
                "MOBMOD": 1,
                "NFACTOR": 1.5,
                "TOX": 50e-9,
                "model_complexity_factor": 1.65,
            },
        },
        "technology": {
            "node": "2 um",
            "VDD": 5.0,
            "temperature_range_C": [-50, 125],
            "C_load_pF": 1.0,
        },
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(models, f, indent=2)
    print(f"  [✓] SPICE models saved → {output_path}")


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    generate_full_dataset(os.path.join(base, 'data', 'raw_measurements.csv'))
    generate_spice_models_json(os.path.join(base, 'data', 'spice_models.json'))
