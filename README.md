# Global Weather Trend Forecasting & Climate Analytics

> **PM Accelerator Mission**  
> **Product Manager Accelerator (PM Accelerator):** The Product Manager Accelerator Program is designed to support PM professionals through every stage of their careers—from aspiring product managers and career switchers to experienced leaders—by helping them master product management, build real-world AI and technical product portfolios, and land top-tier product roles.  
> Website: [https://www.pmaccelerator.io](https://www.pmaccelerator.io)

---

## Project Overview
This repository implements the **Advanced Data Science Tech Assessment** on Kaggle's **World Weather Repository** (`GlobalWeatherRepository.csv` — 108,353 daily weather & air-quality observations across 211 countries and 254 cities, spanning May 2024 – November 2025).

### Assessment Coverage (Basic + Advanced)
- **Data Cleaning & Preprocessing (`src/preprocessing.py`):**
  - Timestamp parsing (`last_updated`), same-day city deduplication (`245` duplicates resolved), physical sensor glitch flagging/capping (`wind_kph`, `gust_kph`, `pressure_mb`), negative air-quality sentinel imputation (`-9999`), text standardization, imperial unit removal, cyclical encoding (`sin_doy`, `cos_doy`), and Z-score / Robust normalization.
- **Basic & Advanced EDA + Anomaly Detection (`src/eda_anomalies.py`):**
  - Temperature & precipitation distributions, monthly global trends, meteorological correlation matrix, univariate IQR analysis, and multivariate **Isolation Forest** anomaly detection (`1,082` anomalies profiled).
- **Multi-Model Forecasting & Stacked Ensemble (`src/forecasting.py`):**
  - Strict chronological **70% Train / 15% Validation / 15% Out-of-Time Test** split using 27 past-only lag/rolling features (`104,421` samples).
  - Benchmarks **Persistence Baseline**, **Ridge Regression**, **Random Forest**, **XGBoost**, **LightGBM**, **MLP Neural Network**, and a **Stacked Ridge Ensemble**.
- **Five Unique Analyses (`src/unique_analyses.py`):**
  1. **Climate Analysis:** Latitude climate zones & Northern/Southern Hemisphere seasonal inversion.
  2. **Environmental Impact:** Air quality (`CO`, `O3`, `NO2`, `SO2`, `PM2.5`, `PM10`) vs. weather parameters & wind dispersion effect.
  3. **Feature Importance:** LightGBM Gain, Permutation RMSE Importance, and SHAP (`TreeExplainer`).
  4. **Spatial Analysis:** Global city-level maps (static + interactive Plotly HTML).
  5. **Geographical Patterns:** Continent and country comparisons across temperature, precipitation, and air pollution.

---

## Key Results Summary

| Model (Out-of-Time Test: `2025-09-04` – `2025-11-23`) | MAE (°C) | RMSE (°C) | $R^2$ | Skill vs. Persistence |
| :--- | :---: | :---: | :---: | :---: |
| **Stacked Ensemble** | **1.5191** | **2.1209** | **0.9325** | **+12.81%** |
| LightGBM | 1.5104 | 2.1215 | 0.9325 | +12.79% |
| XGBoost | 1.5126 | 2.1282 | 0.9320 | +12.51% |
| MLP Neural Network | 1.5517 | 2.1673 | 0.9295 | +10.90% |
| Random Forest | 1.5472 | 2.1810 | 0.9286 | +10.34% |
| Ridge Regression | 1.5831 | 2.2127 | 0.9265 | +9.03% |
| Persistence Baseline | 1.6830 | 2.4325 | 0.9112 | 0.00% |

Full technical narrative and visualizations are available in [reports/report.md](reports/report.md).

---

## Repository Structure

```text
pm-accelerator-weather-forecasting/
├── app.py                              # Interactive Streamlit dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation & PM Accelerator mission
├── data/
│   └── GlobalWeatherRepository.csv     # Raw dataset
├── notebooks/
│   ├── 01_cleaning_eda_anomalies.ipynb # Executed notebook: cleaning, EDA & anomalies
│   ├── 02_forecasting_and_ensemble.ipynb # Executed notebook: forecasting & ensemble
│   └── 03_unique_analyses.ipynb        # Executed notebook: 5 unique analyses
├── reports/
│   ├── report.md                       # Comprehensive technical report
│   ├── spatial_map.html                # Interactive Plotly global weather map
│   ├── model_metrics.csv / .json       # Out-of-time model evaluation metrics
│   ├── feature_importance.csv          # Gain, Permutation, and SHAP importance
│   ├── top_anomalies.csv               # Top 25 Isolation Forest anomalies
│   ├── sensor_glitches.csv             # Flagged impossible sensor records
│   └── figures/                        # High-DPI visualizations (01–11)
└── src/
    ├── config.py                       # Paths, constants, PM Accelerator mission
    ├── preprocessing.py                # Cleaning, imputation, feature engineering
    ├── eda_anomalies.py                # Basic EDA + IQR & Isolation Forest
    ├── forecasting.py                  # Multi-model training, stacking & SHAP
    ├── unique_analyses.py              # Climate, environment, spatial & geo analyses
    ├── build_notebooks.py              # Reproducible notebook generator
    └── main.py                         # Full end-to-end pipeline runner
```

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
```bash
python -m src.main
```

### 3. Launch the Interactive Dashboard
```bash
streamlit run app.py
```

### 4. View Executed Notebooks & Report
- Open `reports/report.md` for the complete written report with embedded figures.
- Open `notebooks/01_cleaning_eda_anomalies.ipynb`, `02_forecasting_and_ensemble.ipynb`, or `03_unique_analyses.ipynb` in JupyterLab or VS Code.
- Open `reports/spatial_map.html` in any browser for the interactive world map.
