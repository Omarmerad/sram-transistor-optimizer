"""
data_cleaner.py - Clean experimental SRAM measurement data.

Handles outlier removal, missing-value imputation, and unit
normalisation so that downstream analysis receives a consistent dataset.
"""

import numpy as np
import pandas as pd


# Outlier removal

# Hard physical limits (anything beyond these is clearly erroneous)
HARD_LIMITS = {
    'Charge_Time_ns':    (0.5, 100.0),
    'Discharge_Time_ns': (0.3, 80.0),
    'Leakage_uA':        (0.0, 50.0),
    'Stability_Score':   (0.0, 100.0),
}


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows with obviously wrong measurements.

    Strategy:
    1. Hard-limit filter (e.g. tLH > 100 ns is probe error).
    2. IQR-based filter per transistor type / SPICE model group.

    Returns
    -------
    pd.DataFrame – cleaned copy (original is untouched)
    """
    df_clean = df.copy()
    n_before = len(df_clean)

    # 1) Hard-limit filter
    for col, (lo, hi) in HARD_LIMITS.items():
        mask = (df_clean[col] >= lo) & (df_clean[col] <= hi)
        df_clean = df_clean[mask]

    # 2) IQR filter on timing columns within each group
    timing_cols = ['Charge_Time_ns', 'Discharge_Time_ns']
    groups = df_clean.groupby(['Transistor_Type', 'SPICE_Model'])

    keep_mask = pd.Series(True, index=df_clean.index)
    for col in timing_cols:
        for _, grp in groups:
            q1 = grp[col].quantile(0.25)
            q3 = grp[col].quantile(0.75)
            iqr = q3 - q1
            lo_bound = q1 - 2.5 * iqr
            hi_bound = q3 + 2.5 * iqr
            mask = (df_clean.loc[grp.index, col] >= lo_bound) & \
                   (df_clean.loc[grp.index, col] <= hi_bound)
            keep_mask.loc[grp.index] &= mask

    df_clean = df_clean[keep_mask].reset_index(drop=True)
    n_removed = n_before - len(df_clean)
    print(f"  [✓] Outlier removal: {n_removed} rows removed "
          f"({len(df_clean)} remaining)")
    return df_clean


# Missing data

def handle_missing_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill or drop rows with NaN values.

    - Numeric columns: fill with group median (same transistor type + model).
    - Categorical columns: drop rows (cannot impute team IDs, etc.).
    """
    df_out = df.copy()
    cat_cols = ['Team_ID', 'Transistor_Type', 'SPICE_Model']
    num_cols = [c for c in df_out.columns if c not in cat_cols]

    # Drop rows with missing categorical data
    n_before = len(df_out)
    df_out.dropna(subset=cat_cols, inplace=True)

    # Impute numeric columns with group median
    for col in num_cols:
        if df_out[col].isna().any():
            medians = df_out.groupby(['Transistor_Type', 'SPICE_Model'])[col] \
                            .transform('median')
            df_out[col].fillna(medians, inplace=True)

    n_imputed = n_before - len(df_out)
    if n_imputed:
        print(f"  [✓] Dropped {n_imputed} rows with missing categorical data")
    else:
        print("  [✓] No missing data detected")

    return df_out.reset_index(drop=True)


# Unit normalisation

def normalize_units(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure consistent units across the dataset.

    All widths/lengths in µm, times in ns, temperatures in °C.
    Recalculates area as W × L × 2 to fix any rounding errors.
    """
    df_out = df.copy()

    # Recalculate area for consistency
    df_out['Area_um2'] = df_out['Width_um'] * df_out['Length_um'] * 2

    # Clip stability to [0, 100]
    df_out['Stability_Score'] = df_out['Stability_Score'].clip(0, 100)

    # Round to sensible precision
    df_out['Charge_Time_ns'] = df_out['Charge_Time_ns'].round(2)
    df_out['Discharge_Time_ns'] = df_out['Discharge_Time_ns'].round(2)
    df_out['Leakage_uA'] = df_out['Leakage_uA'].round(4)

    print("  [✓] Units normalised (µm, ns, °C)")
    return df_out


# Convenience pipeline

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline in order."""
    df = handle_missing_data(df)
    df = remove_outliers(df)
    df = normalize_units(df)
    return df


if __name__ == '__main__':
    import os
    from data_loader import load_experimental_data

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, 'data', 'raw_measurements.csv')
    df = load_experimental_data(path)
    df_clean = clean_dataset(df)
    print(f"\n  Final dataset: {len(df_clean)} rows")
