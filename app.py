"""Interactive Streamlit Dashboard for Weather Trend Forecasting (PM Accelerator Assessment)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CLEAN_DATA_PATH,
    FIGURES_DIR,
    PM_ACCELERATOR_MISSION,
    PM_ACCELERATOR_TITLE,
    PM_ACCELERATOR_URL,
    REPORTS_DIR,
)

st.set_page_config(
    page_title="Global Weather Trend Forecasting | PM Accelerator",
    page_icon="🌦️",
    layout="wide",
)


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    df = pd.read_csv(CLEAN_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_json(path: Path) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def main() -> None:
    st.sidebar.title("🌦️ Weather Forecasting")
    st.sidebar.markdown(
        f"### {PM_ACCELERATOR_TITLE}\n"
        f"> {PM_ACCELERATOR_MISSION}\n\n"
        f"🔗 [Official Website]({PM_ACCELERATOR_URL})"
    )
    st.sidebar.divider()

    page = st.sidebar.radio(
        "Navigate",
        [
            "1. Executive Overview & Mission",
            "2. Basic & Advanced EDA + Anomalies",
            "3. Multi-Model Forecasting & Ensemble",
            "4. Five Unique Analyses",
        ],
    )

    clean_summary = load_json(REPORTS_DIR / "cleaning_summary.json")
    eda_summary = load_json(REPORTS_DIR / "eda_summary.json")
    model_summary = load_json(REPORTS_DIR / "model_metrics.json")

    if page == "1. Executive Overview & Mission":
        st.title("Global Weather Trend Forecasting & Climate Analytics")
        st.info(f"**{PM_ACCELERATOR_TITLE} Mission:** {PM_ACCELERATOR_MISSION} ({PM_ACCELERATOR_URL})")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Clean Observations", f"{clean_summary.get('clean_rows', 0):,}")
        c2.metric("Countries / Cities", f"{clean_summary.get('unique_countries', 0)} / {clean_summary.get('unique_locations', 0)}")
        c3.metric("Date Span (Days)", f"{clean_summary.get('unique_dates', 0)}")
        best_rmse = model_summary.get("metrics_table", [{}])[0].get("RMSE", "—")
        c4.metric("Best Test RMSE (°C)", f"{best_rmse}")

        st.markdown(
            """
            ### Assessment Coverage
            - **Data Cleaning & Preprocessing:** Sensor glitch detection (`wind_kph`, `pressure_mb`), negative air quality sentinel imputation (`-9999`), same-day deduplication, metric standardization, and feature scaling.
            - **Basic & Advanced EDA:** Global temperature & precipitation trends plus multivariate **Isolation Forest** anomaly detection.
            - **Time-Aware Forecasting & Ensemble:** Chronological train/validation/test split using `last_updated`, benchmarking Persistence Baseline, Ridge, Random Forest, XGBoost, LightGBM, MLP Neural Network, and a **Stacked Ridge Ensemble**.
            - **Five Unique Analyses:** Climate Zones & Hemispheric Seasonality, Environmental Impact (Air Quality vs. Weather), Feature Importance (Gain + Permutation + SHAP), Global Spatial Mapping, and Geographical Patterns.
            """
        )

    elif page == "2. Basic & Advanced EDA + Anomalies":
        st.title("Exploratory Data Analysis & Multivariate Anomaly Detection")
        col1, col2 = st.columns(2)
        if (FIGURES_DIR / "01_temperature_eda.png").exists():
            col1.image(str(FIGURES_DIR / "01_temperature_eda.png"), caption="Global & Continental Temperature Distribution")
        if (FIGURES_DIR / "02_precipitation_eda.png").exists():
            col2.image(str(FIGURES_DIR / "02_precipitation_eda.png"), caption="Precipitation & Monthly Global Trends")

        if (FIGURES_DIR / "03_weather_correlation_heatmap.png").exists():
            st.image(str(FIGURES_DIR / "03_weather_correlation_heatmap.png"), width=750)

        st.subheader("Isolation Forest Anomaly Detection")
        if (FIGURES_DIR / "04_anomaly_detection.png").exists():
            st.image(str(FIGURES_DIR / "04_anomaly_detection.png"), use_container_width=True)

        top_anom = load_csv(REPORTS_DIR / "top_anomalies.csv")
        if not top_anom.empty:
            st.markdown("**Top 25 Most Extreme Multivariate Anomalies**")
            st.dataframe(top_anom, use_container_width=True)

    elif page == "3. Multi-Model Forecasting & Ensemble":
        st.title("Time-Aware Next-Day Temperature Forecasting & Ensemble")
        metrics_df = load_csv(REPORTS_DIR / "model_metrics.csv")
        if not metrics_df.empty:
            st.subheader("Out-of-Time Test Benchmark")
            st.dataframe(metrics_df, use_container_width=True)

        if (FIGURES_DIR / "05_model_comparison.png").exists():
            st.image(str(FIGURES_DIR / "05_model_comparison.png"), use_container_width=True)
        if (FIGURES_DIR / "06_forecast_diagnostics.png").exists():
            st.image(str(FIGURES_DIR / "06_forecast_diagnostics.png"), use_container_width=True)

        preds_df = load_csv(REPORTS_DIR / "test_predictions.csv")
        if not preds_df.empty:
            preds_df["date"] = pd.to_datetime(preds_df["date"])
            st.subheader("Interactive City Forecast Explorer (Out-of-Time Test Set)")
            cities = sorted(preds_df["location_name"].unique())
            selected_city = st.selectbox("Select a City", cities, index=0)
            sub = preds_df[preds_df["location_name"] == selected_city].sort_values("date")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sub["date"], y=sub["target_temp_next_day"], name="Actual (°C)", mode="lines+markers"))
            fig.add_trace(go.Scatter(x=sub["date"], y=sub["pred_stacked_ensemble"], name="Stacked Ensemble (°C)", mode="lines"))
            fig.add_trace(go.Scatter(x=sub["date"], y=sub["pred_persistence_baseline"], name="Persistence Baseline (°C)", mode="lines", line=dict(dash="dot")))
            fig.update_layout(title=f"Next-Day Temperature Forecast — {selected_city}", xaxis_title="Date", yaxis_title="Temperature (°C)")
            st.plotly_chart(fig, use_container_width=True)

    elif page == "4. Five Unique Analyses":
        st.title("Five Unique Analyses")
        df = load_clean_data()

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Climate Analysis",
            "Environmental Impact",
            "Feature Importance (SHAP)",
            "Spatial Analysis",
            "Geographical Patterns",
        ])

        with tab1:
            if (FIGURES_DIR / "07_climate_analysis.png").exists():
                st.image(str(FIGURES_DIR / "07_climate_analysis.png"), use_container_width=True)
        with tab2:
            if (FIGURES_DIR / "09_environmental_impact.png").exists():
                st.image(str(FIGURES_DIR / "09_environmental_impact.png"), use_container_width=True)
        with tab3:
            if (FIGURES_DIR / "08_feature_importance_shap.png").exists():
                st.image(str(FIGURES_DIR / "08_feature_importance_shap.png"), use_container_width=True)
            fi_df = load_csv(REPORTS_DIR / "feature_importance.csv")
            if not fi_df.empty:
                st.dataframe(fi_df, use_container_width=True)
        with tab4:
            city_agg = (
                df.groupby(["country", "location_name", "continent", "latitude", "longitude"])
                .agg(
                    mean_temp=("temperature_celsius", "mean"),
                    mean_precip=("precip_mm", "mean"),
                    mean_pm25=("air_quality_PM2.5", "mean"),
                )
                .reset_index()
                .round(2)
            )
            metric_choice = st.selectbox("Map Color Metric", ["mean_temp", "mean_precip", "mean_pm25"])
            fig_map = px.scatter_geo(
                city_agg,
                lat="latitude",
                lon="longitude",
                color=metric_choice,
                hover_name="location_name",
                hover_data=["country", "continent", "mean_temp", "mean_precip", "mean_pm25"],
                projection="natural earth",
                color_continuous_scale="RdYlBu_r" if metric_choice == "mean_temp" else "YlOrRd",
            )
            st.plotly_chart(fig_map, use_container_width=True)
        with tab5:
            if (FIGURES_DIR / "11_geographical_patterns.png").exists():
                st.image(str(FIGURES_DIR / "11_geographical_patterns.png"), use_container_width=True)


if __name__ == "__main__":
    main()
