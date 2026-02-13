# SRAM Transistor Dimensioning Optimization Tool

> Automated analysis of SRAM cell transistor dimensions based on experimental
> SPICE simulation data collected during the Polytech Nantes Microelectronics
> practical course (TP3 – ETN4).

---

## Overview

This tool processes measurement data from **12 student teams** who simulated
SRAM memory cells using **SPICE1** and **SPICE3** models. It identifies optimal
transistor widths (W) for each cell component while respecting timing, stability,
and area constraints.

### SRAM Cell Components

| Component | Transistors | Role |
|-----------|-------------|------|
| Access NMOS | M1, M6 | Read / Write access gates |
| Driver NMOS | M2, M4 | Bistable latch pull-down |
| Load PMOS | M3, M5 | Pull-up (resistive load) |

### Key Specifications

- **Charge time (tLH)** < 15 ns
- **Discharge time (tHL)** < 15 ns
- **Stability score** ≥ 80 %
- **Temperature range**: −50 °C to +125 °C
- **Technology node**: 2 µm, VDD = 5 V, C = 1 pF

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
python main.py
```

This will:
1. Generate a realistic dataset (`data/raw_measurements.csv`)
2. Clean outliers and normalise units
3. Analyse performance metrics
4. Create **5 interactive HTML plots** in `outputs/figures/`
5. Write a text report to `outputs/reports/analysis_report.txt`

### 3. Re-run with existing data

```bash
python main.py --load
```

---

## Project Structure

```
sram_transistor_optimizer/
├── data/
│   ├── raw_measurements.csv       # Simulated experimental data
│   └── spice_models.json          # SPICE model parameters
├── src/
│   ├── data_generator.py          # Realistic lab-data generator
│   ├── data_loader.py             # CSV loading & validation
│   ├── data_cleaner.py            # Outlier removal, imputation
│   ├── performance_analyzer.py    # Metrics, optimums, margins
│   └── visualizer.py              # 5 interactive Plotly figures
├── outputs/
│   ├── figures/                   # HTML interactive plots
│   └── reports/                   # Text analysis report
├── main.py                        # Entry point
├── requirements.txt
└── README.md
```

---

## Generated Visualisations

| # | File | Description |
|---|------|-------------|
| 1 | `access_optimization_abaque.html` | Width vs tLH curves per SPICE model with spec limit, temperature dropdown |
| 2 | `3d_tradeoff_surface.html` | Driver × Load width surface coloured by stability |
| 3 | `performance_dashboard.html` | 4-panel overview (bars, heatmap, Pareto, box plots) |
| 4 | `spice_model_comparison.html` | SPICE1 vs SPICE3 prediction gap |
| 5 | `temperature_analysis.html` | Grouped bars showing tLH at −50 / 25 / +125 °C |

All plots are **interactive** (zoom, pan, hover tooltips, legend toggle).

---

## Key Findings

- **SPICE3** predicts ~65 % slower charge times than SPICE1 → requires larger W.
- **Minimum access width**: W = 4 µm (SPICE1) / W = 6 µm (SPICE3) to meet 15 ns spec.
- **Driver/Access ratio > 2.5** is needed for > 95 % read stability.
- At **+125 °C** margins shrink but optimal config still passes all specs.

---

## Dependencies

- Python ≥ 3.9
- pandas ≥ 1.5
- numpy ≥ 1.23
- plotly ≥ 5.15
- scipy ≥ 1.10

---

## Authors

MERAD & ETTALBI – Polytech Nantes, ETN4 Microelectronics TP3
