# Weather Trend Forecasting & Global Climate Analytics — Technical Report

> **PM Accelerator Mission**  
> *Product Manager Accelerator (PM Accelerator)* — The Product Manager Accelerator Program is designed to support PM professionals through every stage of their careers—from aspiring product managers and career switchers to experienced leaders—by helping them master product management, build real-world AI and technical product portfolios, and land top-tier product roles. ([pmaccelerator.io](https://www.pmaccelerator.io))

---

## 1. Executive Summary
This report presents an end-to-end **Advanced Data Science Assessment** analyzing `GlobalWeatherRepository.csv` (**108,353 raw observations** across **211 countries** and **254 cities**, spanning **2024-05-16 to 2025-11-24**).

Key highlights:
- **Rigorous Data Cleaning:** Caught and remediated physically impossible sensor spikes (`wind_kph`, `gust_kph`, `pressure_mb`), negative air-quality sentinel values (`-9999.0` in CO/SO₂ and negative PM10), 245 same-day duplicate city records, inconsistent `condition_text` casing, and 7 redundant imperial unit columns.
- **Multivariate Anomaly Detection:** Isolation Forest (`1.0%` contamination) isolated **1,082 extreme weather & pollution events**, characterized by **11.3× higher precipitation** (`1.438 mm` vs. `0.127 mm`) and **8.0× higher PM2.5** (`188.6 µg/m³` vs. `23.6 µg/m³`).
- **Time-Aware Forecasting & Ensemble:** Using strict past-only lag and rolling features anchored on `last_updated` with a chronological **70% / 15% / 15%** Train/Validation/Test split (`104,421` valid sequences), our **Stacked Ridge Ensemble** achieved an out-of-time test **RMSE of 2.1209 °C ($R^2 = 0.9325$)**, outperforming every individual model and cutting error by **12.81%** vs. the Persistence Baseline (`2.4325 °C`).
- **All Five Unique Analyses Completed:** Climate zone seasonality & hemispheric inversion, air quality vs. meteorology correlations, multi-method feature importance (Gain, Permutation, SHAP), global spatial mapping, and continental/country comparisons.

---

## 2. Data Cleaning & Preprocessing Audit
Running `src/preprocessing.py` transformed `108,353 × 41` raw rows into `108,108 × 58` clean, feature-enriched daily city records (`557` unique dates):

| Check / Transformation | Findings & Action Taken |
| :--- | :--- |
| **Missing & Duplicate Check** | `0` raw `NaN`s and `0` exact row duplicates, but **245 same-day duplicate city readings** resolved by keeping the latest `last_updated_epoch`. |
| **Physical Sensor Glitches** | Flagged and bounded **8 anomalous sensor rows** (`wind_kph`: 3, `gust_kph`: 1, `pressure_mb`: 2 — e.g., wind > 2,900 km/h and pressure > 3,000 mb) archived in `reports/sensor_glitches.csv`. |
| **Sentinel Air Quality Values** | Detected negative sentinel values (`-9999.0` in CO & SO₂, `-1848.15` in PM10), replaced with `NaN`, and imputed via per-city then global medians. |
| **Text & Unit Normalization** | Standardized `condition_text` casing (e.g., merging `"Partly cloudy"` and `"Partly Cloudy"`), dropped 7 redundant imperial columns, and computed `StandardScaler` & `RobustScaler` normalized features. |
| **Feature Enrichment** | Parsed `last_updated` into calendar & cyclical features (`sin_doy`, `cos_doy`), plus `continent`, `hemisphere`, and latitude-based `climate_zone`. |

---

## 3. Basic & Advanced EDA + Anomaly Detection

### 3.1 Temperature & Precipitation Patterns
- **Temperature:** Global mean `22.50 °C` (median `24.40 °C`, SD `8.91 °C`, range `-24.9 °C` to `49.2 °C`).
- **Precipitation:** Strongly zero-inflated — **66.39%** of observations report `0.0 mm` rain (overall mean `0.1405 mm`; rainy-day mean `0.4180 mm`; max `42.24 mm`).
- **Dominant Weather Conditions:** *Partly Cloudy* (39,176), *Sunny* (33,028), *Patchy Rain Nearby* (8,995), *Overcast* (5,362), and *Clear* (4,787).

![Temperature EDA](figures/01_temperature_eda.png)
![Precipitation EDA](figures/02_precipitation_eda.png)
![Weather Correlation Heatmap](figures/03_weather_correlation_heatmap.png)

### 3.2 Multivariate Anomaly Detection (IQR & Isolation Forest)
Alongside univariate IQR outlier profiling (`precip_mm`: 20,391; `visibility_km`: 21,219; `air_quality_Carbon_Monoxide`: 9,787; `air_quality_PM2.5`: 9,189), a Robust-scaled **Isolation Forest** (`n_estimators=200`, `contamination=0.01`) flagged **1,082 multivariate anomalies**:
- **Asia (2.57%)** and **South America (2.05%)** show the highest anomaly rates — driven heavily by severe particulate/CO spikes in **Indonesia (246)**, **Chile (150)**, **China (92)**, **Iran (63)**, and **India (49)**.
- Anomalous days average **188.61 µg/m³ PM2.5** (vs. `23.61 µg/m³` normal), **4,774 µg/m³ CO** (vs. `455 µg/m³` normal), and **7.16 km visibility** (vs. `9.64 km` normal).

![Anomaly Detection](figures/04_anomaly_detection.png)

---

## 4. Multi-Model Weather Forecasting & Stacked Ensemble

### 4.1 Time-Aware Problem Formulation (`last_updated`)
To prevent any data leakage, all sequences were sorted chronologically per `(country, location_name, date)` to predict **next-day temperature (`target_temp_next_day`)** using 27 strictly past-only features (lags `1, 2, 3, 7`, rolling 3/7/14-day means & stds, pressure/temp 1-day deltas, cyclical `sin_doy`/`cos_doy`, coordinates, and current meteorology).

Chronological split across `104,421` consecutive daily observations:
- **Train:** `2024-05-29` to `2025-06-14` (`73,008` samples)
- **Validation (Ensemble Meta-Training):** `2025-06-15` to `2025-09-03` (`15,680` samples)
- **Out-of-Time Test:** `2025-09-04` to `2025-11-23` (`15,733` samples)

### 4.2 Out-of-Time Test Benchmark

| Model | MAE (°C) | RMSE (°C) | $R^2$ | RMSE Skill vs. Persistence |
| :--- | :---: | :---: | :---: | :---: |
| **Stacked Ensemble** | **1.5191** | **2.1209** | **0.9325** | **+12.81%** |
| LightGBM | 1.5104 | 2.1215 | 0.9325 | +12.79% |
| XGBoost | 1.5126 | 2.1282 | 0.9320 | +12.51% |
| MLP Neural Network | 1.5517 | 2.1673 | 0.9295 | +10.90% |
| Random Forest | 1.5472 | 2.1810 | 0.9286 | +10.34% |
| Ridge Regression | 1.5831 | 2.2127 | 0.9265 | +9.03% |
| Persistence Baseline | 1.6830 | 2.4325 | 0.9112 | 0.00% |

The non-negative **Stacked Ridge Ensemble** learned complementary weights across diverse model families (`MLP`: `0.4052`, `XGBoost`: `0.2394`, `LightGBM`: `0.2271`, `Ridge`: `0.1092`, `Random Forest`: `0.0105`), achieving the lowest overall RMSE (`2.1209 °C`).

![Model Comparison](figures/05_model_comparison.png)
![Forecast Diagnostics](figures/06_forecast_diagnostics.png)

---

## 5. Five Unique Analyses

### 5.1 Climate Analysis
- **Tropical Zone (`|lat| < 23.5°`):** Warmest (`25.80 °C` mean) and most thermally stable (`SD = 4.82 °C`) with the highest mean precipitation (`0.197 mm`).
- **Temperate Zone (`35° ≤ |lat| < 55°`):** Exhibits the largest seasonal variance (`SD = 10.13 °C`, mean `17.42 °C`).
- **Hemispheric Inversion:** Northern and Southern Hemisphere monthly curves mirror each other inversely across boreal summer (Jul–Aug) and austral summer (Dec–Feb).

![Climate Analysis](figures/07_climate_analysis.png)

### 5.2 Environmental Impact (Air Quality vs. Weather)
- **Photochemical Ozone Formation:** Ozone ($O_3$) correlates positively with **UV Index ($r = +0.343$)** and **Temperature ($r = +0.267$)**, and negatively with **Humidity ($r = -0.429$)**.
- **Wind Dispersion Effect:** Moving from Calm (`Q1`) to Windy (`Q4`) conditions reduces mean **PM2.5 by 21.5%** (`28.55` → `22.40 µg/m³`) and **NO₂ by 53.8%** (`19.68` → `9.09 µg/m³`).

![Environmental Impact](figures/09_environmental_impact.png)

### 5.3 Feature Importance (LightGBM Gain, Permutation & SHAP)
Across all three interpretability methods, short-term thermal inertia (`feels_like_celsius`, `temperature_celsius`, `temp_roll_mean_3`) combined with 14-day local baseline (`temp_roll_mean_14`), `humidity`, `latitude`, and `pressure_mb` drive forecast accuracy:

| Rank | Feature | Mean \|SHAP\| (°C) | Permutation RMSE Importance (°C) | LightGBM Gain Share |
| :---: | :--- | :---: | :---: | :---: |
| 1 | `feels_like_celsius` | 2.9732 | 2.0016 | 0.4887 |
| 2 | `temperature_celsius` | 2.1837 | 2.4911 | 0.3594 |
| 3 | `temp_roll_mean_14` | 1.0547 | 0.9032 | 0.0346 |
| 4 | `temp_roll_mean_3` | 0.6042 | 0.2369 | 0.0843 |
| 5 | `humidity` | 0.2975 | 0.1069 | 0.0013 |
| 6 | `latitude` | 0.2174 | 0.1697 | 0.0022 |

![Feature Importance & SHAP](figures/08_feature_importance_shap.png)

### 5.4 Spatial Analysis
Global city-level spatial aggregation confirms a strong negative latitude–temperature gradient ($r = -0.4835$ between $|\text{latitude}|$ and mean city temperature) and highlights localized urban air-pollution corridors across South/East Asia, the Middle East, and Andean basins (interactive map saved in `reports/spatial_map.html`).

![Spatial Analysis](figures/10_spatial_analysis.png)

### 5.5 Geographical Patterns
- **Continents:** **Africa** (`26.04 °C`) and **Asia** (`25.77 °C`) record the highest mean temperatures; **Asia** exhibits the widest thermal range (`-24.9 °C` to `49.2 °C`) and highest particulate pollution (`42.48 µg/m³` PM2.5), whereas **Oceania** has the cleanest air (`7.20 µg/m³` PM2.5) and highest mean precipitation (`0.28 mm`).
- **Warmest Countries:** Qatar (`34.33 °C`), UAE (`34.14 °C`), Kuwait (`34.01 °C`), Saudi Arabia (`33.61 °C`).
- **Highest PM2.5 Hotspots:** Chile (`180.74 µg/m³`), Saudi Arabia (`141.52 µg/m³`), China (`137.56 µg/m³`), India (`110.49 µg/m³`).

![Geographical Patterns](figures/11_geographical_patterns.png)

---

## 6. Key Recommendations
1. **Deploy Ensemble + Lag Pipeline in Production:** Combining gradient-boosted trees (`LightGBM`/`XGBoost`) with a neural network (`MLP`) reduces out-of-time temperature forecast error by **12.81%** over persistence without future leakage.
2. **Automate Sensor Validation Rules:** Enforce physical bounds (`wind_kph <= 250`, `pressure_mb in [870, 1085]`) and non-negative air-quality assertions at ingestion time before feeding forecasting models.
3. **Integrate Air-Quality Alerts with Weather Forecasts:** Because calm winds (`Q1`) and high UV/low-humidity conditions strongly amplify PM2.5, NO₂, and Ozone accumulation, weather forecasting pipelines should co-publish pollution risk advisories.
