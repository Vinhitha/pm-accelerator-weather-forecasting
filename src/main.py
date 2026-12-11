"""End-to-end pipeline entrypoint for the PM Accelerator Weather Trend Forecasting project."""

from __future__ import annotations

import json

from src.eda_anomalies import run_all_eda
from src.forecasting import run_forecasting_pipeline
from src.preprocessing import clean_weather_data
from src.unique_analyses import run_all_unique_analyses


def main() -> None:
    print("[1/4] Cleaning & preprocessing dataset...")
    _, clean_summary = clean_weather_data()
    print(f"      Clean rows: {clean_summary['clean_rows']:,}, cols: {clean_summary['clean_cols']}")

    print("[2/4] Running Basic & Advanced EDA + Anomaly Detection...")
    eda_summary = run_all_eda()
    print(
        f"      Isolation Forest anomalies: {eda_summary['anomaly_detection']['total_anomalies']:,}"
    )

    print("[3/4] Running Time-Aware Multi-Model Forecasting & Stacked Ensemble...")
    forecast_summary = run_forecasting_pipeline()
    print("      Top models by RMSE:")
    print(json.dumps(forecast_summary["metrics_table"][:3], indent=2))

    print("[4/4] Running Five Unique Analyses (Climate, Env, Importance, Spatial, Geo)...")
    run_all_unique_analyses()
    print("Pipeline complete! Outputs saved under data/ and reports/.")


if __name__ == "__main__":
    main()
