"""
main.py - SRAM Transistor Dimensioning Optimization Tool
=========================================================

Complete analysis pipeline:
  1. Generate (or load) experimental data
  2. Clean & validate
  3. Run performance analyses
  4. Generate interactive HTML visualisations
  5. Write text analysis report

Usage:
    python main.py            # generate data + full analysis
    python main.py --load     # load existing CSV + full analysis
"""

import os
import sys
import time

# Ensure the project root is on sys.path so `src.*` imports work.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_generator import generate_full_dataset, generate_spice_models_json
from src.data_loader import load_experimental_data, get_dataset_summary
from src.data_cleaner import clean_dataset
from src.performance_analyzer import generate_analysis_report
from src.visualizer import generate_all_plots

# ── Paths ────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
CSV_PATH = os.path.join(DATA_DIR, 'raw_measurements.csv')
SPICE_JSON = os.path.join(DATA_DIR, 'spice_models.json')
FIGURES_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'figures')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'reports')
REPORT_PATH = os.path.join(REPORTS_DIR, 'analysis_report.txt')


def _banner():
    print()
    print("=" * 70)
    print("   SRAM TRANSISTOR DIMENSIONING OPTIMIZATION TOOL")
    print("   Based on Polytech Nantes Microelectronics TP Data")
    print("=" * 70)
    print()


def main():
    t0 = time.time()
    _banner()

    load_existing = '--load' in sys.argv

    # ── Step 1: Data acquisition ─────────────────────────────────────
    print("[1/5] Data acquisition")
    if load_existing and os.path.exists(CSV_PATH):
        df_raw = load_experimental_data(CSV_PATH)
    else:
        print("  Generating simulated experimental dataset …")
        df_raw = generate_full_dataset(CSV_PATH)
        generate_spice_models_json(SPICE_JSON)
    print()

    # ── Step 2: Data cleaning ────────────────────────────────────────
    print("[2/5] Data cleaning & validation")
    df = clean_dataset(df_raw)
    print()

    # ── Step 3: Dataset overview ─────────────────────────────────────
    print("[3/5] Dataset summary")
    summary = get_dataset_summary(df)
    print(summary)
    print()

    # ── Step 4: Visualisations ───────────────────────────────────────
    print("[4/5] Generating interactive visualisations")
    generate_all_plots(df, FIGURES_DIR)
    print()

    # ── Step 5: Text report ──────────────────────────────────────────
    print("[5/5] Writing analysis report")
    report = generate_analysis_report(df)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"  [✓] Report saved → {REPORT_PATH}")
    print()

    # ── Done ─────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("─" * 70)
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print()
    print("  Generated outputs:")
    print(f"    • Data    : {CSV_PATH}")
    print(f"    • Figures : {FIGURES_DIR}")
    for fn in sorted(os.listdir(FIGURES_DIR)):
        print(f"                 └─ {fn}")
    print(f"    • Report  : {REPORT_PATH}")
    print("─" * 70)
    print()

    # Print the report to console as well
    print(report)


if __name__ == '__main__':
    main()
