"""
data_loader.py - Load and validate experimental SRAM measurement data.

Ensures that the CSV file has the expected schema, that all values fall
within physically reasonable ranges, and provides summary statistics.
"""

import pandas as pd
import os

# Expected columns and their data-type families
REQUIRED_COLUMNS = [
    'Team_ID', 'Transistor_Type', 'Width_um', 'Length_um',
    'SPICE_Model', 'Temperature_C', 'Charge_Time_ns',
    'Discharge_Time_ns', 'Area_um2', 'Stability_Score', 'Leakage_uA',
]

# Physically plausible value bounds
VALUE_BOUNDS = {
    'Width_um':           (1.0, 30.0),
    'Length_um':          (1.0, 10.0),
    'Temperature_C':      (-60, 150),
    'Charge_Time_ns':     (0.1, 500.0),
    'Discharge_Time_ns':  (0.1, 500.0),
    'Area_um2':           (1.0, 500.0),
    'Stability_Score':    (0.0, 100.0),
    'Leakage_uA':         (0.0, 100.0),
}


def load_experimental_data(filepath: str) -> pd.DataFrame:
    """
    Load the CSV file and perform basic validation.

    Parameters
    ----------
    filepath : str
        Path to raw_measurements.csv

    Returns
    -------
    pd.DataFrame – validated dataset

    Raises
    ------
    FileNotFoundError, ValueError
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")

    df = pd.read_csv(filepath)

    # --- Check required columns -------------------------------------------
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    # --- Check value ranges -----------------------------------------------
    warnings_list = []
    for col, (lo, hi) in VALUE_BOUNDS.items():
        out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
        if out_of_range:
            warnings_list.append(
                f"  ⚠  {col}: {out_of_range} values outside [{lo}, {hi}]"
            )

    if warnings_list:
        print("  Data validation warnings:")
        for w in warnings_list:
            print(w)
    else:
        print("  [✓] All values within expected ranges")

    print(f"  [✓] Loaded {len(df)} rows, {df['Team_ID'].nunique()} teams")
    return df


def get_dataset_summary(df: pd.DataFrame) -> str:
    """
    Build a human-readable summary of the dataset.

    Returns
    -------
    str – formatted summary text
    """
    lines = [
        "DATASET SUMMARY",
        "=" * 50,
        f"Total measurements      : {len(df)}",
        f"Teams contributing       : {df['Team_ID'].nunique()}",
        f"Transistor types         : {', '.join(df['Transistor_Type'].unique())}",
        f"SPICE models             : {', '.join(df['SPICE_Model'].unique())}",
        f"Temperature points (°C)  : {sorted(int(t) for t in df['Temperature_C'].unique())}",
        "",
        "Width ranges (µm):",
    ]

    for t_type in df['Transistor_Type'].unique():
        sub = df[df['Transistor_Type'] == t_type]
        lo, hi = sub['Width_um'].min(), sub['Width_um'].max()
        lines.append(f"  {t_type:20s}: {lo:.0f} – {hi:.0f}")

    lines += [
        "",
        "Timing ranges (ns):",
        f"  Charge time  (tLH) : {df['Charge_Time_ns'].min():.1f} – "
        f"{df['Charge_Time_ns'].max():.1f}",
        f"  Discharge time (tHL): {df['Discharge_Time_ns'].min():.1f} – "
        f"{df['Discharge_Time_ns'].max():.1f}",
        "",
        f"Stability score range : {df['Stability_Score'].min():.1f} – "
        f"{df['Stability_Score'].max():.1f}",
        f"Total area range (µm²): {df['Area_um2'].min():.1f} – "
        f"{df['Area_um2'].max():.1f}",
    ]

    summary = "\n".join(lines)
    return summary


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, 'data', 'raw_measurements.csv')
    df = load_experimental_data(path)
    print()
    print(get_dataset_summary(df))
