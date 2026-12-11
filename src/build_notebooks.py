"""Generate structured Jupyter notebooks for the Weather Trend Forecasting assessment."""

from __future__ import annotations

from pathlib import Path
import textwrap
import nbformat as nbf

from src.config import NOTEBOOKS_DIR


def _md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def _code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def build_notebooks(notebooks_dir: Path = NOTEBOOKS_DIR) -> None:
    notebooks_dir.mkdir(parents=True, exist_ok=True)

    # Notebook 1: Cleaning, Basic/Advanced EDA & Anomaly Detection
    nb1 = nbf.v4.new_notebook()
    nb1.cells = [
        _md(
            """
            # 01 — Data Cleaning, Exploratory Data Analysis & Anomaly Detection
            **PM Accelerator Tech Assessment: Weather Trend Forecasting**

            > **PM Accelerator Mission:** The Product Manager Accelerator Program is designed to support PM professionals through every stage of their careers—from aspiring product managers and career switchers to experienced leaders—by helping them master product management, build real-world AI and technical product portfolios, and land top-tier product roles. ([pmaccelerator.io](https://www.pmaccelerator.io))
            """
        ),
        _code(
            """
            import sys
            from pathlib import Path
            PROJECT_ROOT = Path.cwd().parent
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            import json
            import pandas as pd
            from IPython.display import Image, display
            from src.preprocessing import clean_weather_data
            from src.eda_anomalies import run_all_eda
            """
        ),
        _md("## 1. Data Cleaning & Preprocessing Audit"),
        _code(
            """
            clean_df, clean_summary = clean_weather_data()
            print(json.dumps(clean_summary, indent=2))
            clean_df.head(3)
            """
        ),
        _md(
            """
            ### Key Cleaning Findings
            - Resolved same-day duplicate `(country, location_name, date)` entries keeping the latest timestamp (`last_updated_epoch`).
            - Detected and handled physically impossible sensor spikes (`wind_kph`, `gust_kph`, `pressure_mb`) and negative air quality sentinels (`-9999.0` in CO/SO2 and negative PM10).
            - Standardized `condition_text` casing, dropped redundant imperial unit columns, and engineered cyclical calendar features (`sin_doy`, `cos_doy`) plus Z-score and Robust-scaled columns.
            """
        ),
        _md("## 2. Basic EDA: Temperature, Precipitation & Meteorological Correlations"),
        _code(
            """
            eda_summary = run_all_eda()
            print(json.dumps(eda_summary["basic_eda"], indent=2))
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "01_temperature_eda.png")))
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "02_precipitation_eda.png")))
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "03_weather_correlation_heatmap.png")))
            """
        ),
        _md("## 3. Advanced EDA: Multivariate Isolation Forest & IQR Anomaly Detection"),
        _code(
            """
            print(json.dumps(eda_summary["anomaly_detection"], indent=2))
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "04_anomaly_detection.png")))
            pd.read_csv(PROJECT_ROOT / "reports" / "top_anomalies.csv").head(10)
            """
        ),
    ]
    nbf.write(nb1, notebooks_dir / "01_cleaning_eda_anomalies.ipynb")

    # Notebook 2: Multi-Model Forecasting & Stacked Ensemble
    nb2 = nbf.v4.new_notebook()
    nb2.cells = [
        _md(
            """
            # 02 — Time-Aware Multi-Model Weather Forecasting & Stacked Ensemble
            **PM Accelerator Tech Assessment: Weather Trend Forecasting**

            This notebook builds strict past-only lag and rolling features anchored on `last_updated`, splits chronologically (**70% Train / 15% Validation / 15% Out-of-Time Test**), benchmarks 6 diverse individual models against a Persistence Baseline, and combines them into a **Stacked Ridge Ensemble**.
            """
        ),
        _code(
            """
            import sys
            from pathlib import Path
            PROJECT_ROOT = Path.cwd().parent
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            import json
            import pandas as pd
            from IPython.display import Image, display
            from src.forecasting import run_forecasting_pipeline
            """
        ),
        _md("## 1. Model Training, Chronological Split & Stacked Ensemble Evaluation"),
        _code(
            """
            forecast_summary = run_forecasting_pipeline()
            metrics_df = pd.read_csv(PROJECT_ROOT / "reports" / "model_metrics.csv")
            print("Ensemble Weights:", json.dumps(forecast_summary["ensemble_weights"], indent=2))
            metrics_df
            """
        ),
        _md("## 2. Visual Model Comparison & Forecast Diagnostics"),
        _code(
            """
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "05_model_comparison.png")))
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "06_forecast_diagnostics.png")))
            """
        ),
    ]
    nbf.write(nb2, notebooks_dir / "02_forecasting_and_ensemble.ipynb")

    # Notebook 3: Five Unique Analyses
    nb3 = nbf.v4.new_notebook()
    nb3.cells = [
        _md(
            """
            # 03 — Five Unique Analyses: Climate, Environment, SHAP, Spatial & Geographical Patterns
            **PM Accelerator Tech Assessment: Weather Trend Forecasting**
            """
        ),
        _code(
            """
            import sys
            from pathlib import Path
            PROJECT_ROOT = Path.cwd().parent
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            import json
            import pandas as pd
            from IPython.display import Image, display
            from src.unique_analyses import run_all_unique_analyses
            """
        ),
        _code(
            """
            unique_summary = run_all_unique_analyses()
            """
        ),
        _md("## 1. Climate Analysis (Latitude Zones & Hemispheric Inversion)"),
        _code(
            """
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "07_climate_analysis.png")))
            pd.DataFrame(unique_summary["climate_analysis"]["climate_zone_summary"]).T
            """
        ),
        _md("## 2. Environmental Impact (Air Quality vs. Weather Parameters)"),
        _code(
            """
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "09_environmental_impact.png")))
            """
        ),
        _md("## 3. Feature Importance (LightGBM Gain, Permutation & SHAP)"),
        _code(
            """
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "08_feature_importance_shap.png")))
            pd.read_csv(PROJECT_ROOT / "reports" / "feature_importance.csv").head(12)
            """
        ),
        _md("## 4. Spatial Analysis & 5. Geographical Patterns"),
        _code(
            """
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "10_spatial_analysis.png")))
            display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / "11_geographical_patterns.png")))
            pd.DataFrame(unique_summary["geographical_patterns"]["continent_summary"]).T
            """
        ),
    ]
    nbf.write(nb3, notebooks_dir / "03_unique_analyses.ipynb")
    print("Notebooks generated successfully.")


if __name__ == "__main__":
    build_notebooks()
