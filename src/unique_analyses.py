"""Five Unique Analyses: Climate, Environmental Impact, Feature Importance, Spatial, and Geographical Patterns."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

from src.config import (
    AIR_QUALITY_COLS,
    CLEAN_DATA_PATH,
    FIGURES_DIR,
    REPORTS_DIR,
)

sns.set_theme(style="whitegrid", context="notebook")


def run_climate_analysis(df: pd.DataFrame, figures_dir: Path) -> dict[str, Any]:
    """Study long-term climate patterns across latitude zones and hemispheres."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].dt.to_period("M").astype(str)

    zone_monthly = (
        df.groupby(["year_month", "climate_zone"])["temperature_celsius"]
        .mean()
        .reset_index()
    )
    hemi_monthly = (
        df.groupby(["year_month", "hemisphere"])["temperature_celsius"]
        .mean()
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), dpi=300)

    zone_order = ["Tropical", "Subtropical", "Temperate", "Polar / Subpolar"]
    sns.lineplot(
        data=zone_monthly,
        x="year_month",
        y="temperature_celsius",
        hue="climate_zone",
        hue_order=zone_order,
        marker="o",
        linewidth=2.2,
        ax=axes[0],
    )
    ticks = sorted(zone_monthly["year_month"].unique())[::2]
    axes[0].set_xticks(ticks)
    axes[0].set_xticklabels(ticks, rotation=38, ha="right")
    axes[0].set_title("Monthly Mean Temperature by Climate Zone", fontweight="bold")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Mean Temperature (°C)")
    axes[0].legend(title="Climate Zone", frameon=True)

    sns.lineplot(
        data=hemi_monthly,
        x="year_month",
        y="temperature_celsius",
        hue="hemisphere",
        palette={"Northern": "#C53030", "Southern": "#2B6CB0"},
        marker="s",
        linewidth=2.3,
        ax=axes[1],
    )
    axes[1].set_xticks(ticks)
    axes[1].set_xticklabels(ticks, rotation=38, ha="right")
    axes[1].set_title("Hemispheric Seasonal Inversion (Northern vs. Southern)", fontweight="bold")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Mean Temperature (°C)")
    axes[1].legend(title="Hemisphere", frameon=True)

    plt.tight_layout()
    plt.savefig(figures_dir / "07_climate_analysis.png", bbox_inches="tight")
    plt.close(fig)

    zone_stats = (
        df.groupby("climate_zone")
        .agg(
            mean_temp_c=("temperature_celsius", "mean"),
            std_temp_c=("temperature_celsius", "std"),
            mean_humidity=("humidity", "mean"),
            mean_precip_mm=("precip_mm", "mean"),
        )
        .round(3)
        .to_dict(orient="index")
    )
    return {"climate_zone_summary": zone_stats}


def run_environmental_impact(df: pd.DataFrame, figures_dir: Path) -> dict[str, Any]:
    """Analyze air quality pollutants and their relationship with weather parameters."""
    weather_cols = [
        "temperature_celsius",
        "humidity",
        "wind_kph",
        "pressure_mb",
        "precip_mm",
        "visibility_km",
        "uv_index",
    ]
    aq_short = {
        "air_quality_Carbon_Monoxide": "CO",
        "air_quality_Ozone": "Ozone (O3)",
        "air_quality_Nitrogen_dioxide": "NO2",
        "air_quality_Sulphur_dioxide": "SO2",
        "air_quality_PM2.5": "PM2.5",
        "air_quality_PM10": "PM10",
        "air_quality_us-epa-index": "US EPA Index",
    }
    aq_cols = list(aq_short.keys())

    cross_corr = df[aq_cols + weather_cols].corr().loc[aq_cols, weather_cols]
    cross_corr.index = [aq_short[c] for c in cross_corr.index]
    cross_corr.columns = [
        "Temp (°C)",
        "Humidity (%)",
        "Wind (kph)",
        "Pressure (mb)",
        "Precip (mm)",
        "Visibility (km)",
        "UV Index",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), dpi=300)

    sns.heatmap(
        cross_corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-0.45,
        vmax=0.45,
        linewidths=0.5,
        ax=axes[0],
    )
    axes[0].set_title("Air Quality vs. Weather Parameter Correlations", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)

    # Mean PM2.5 & Ozone across wind-speed quartiles (dispersion effect)
    df_tmp = df.copy()
    df_tmp["wind_quartile"] = pd.qcut(
        df_tmp["wind_kph"], q=4, labels=["Q1 (Calm)", "Q2 (Light)", "Q3 (Moderate)", "Q4 (Windy)"]
    )
    wind_aq = (
        df_tmp.groupby("wind_quartile", observed=False)
        .agg(mean_pm25=("air_quality_PM2.5", "mean"), mean_no2=("air_quality_Nitrogen_dioxide", "mean"))
        .reset_index()
    )
    x = np.arange(len(wind_aq))
    width = 0.36
    axes[1].bar(x - width / 2, wind_aq["mean_pm25"], width, label="Mean PM2.5 (µg/m³)", color="#C53030")
    axes[1].bar(x + width / 2, wind_aq["mean_no2"], width, label="Mean NO2 (µg/m³)", color="#DD6B20")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(wind_aq["wind_quartile"])
    axes[1].set_title("Pollutant Dispersion Across Wind Speed Quartiles", fontweight="bold")
    axes[1].set_ylabel("Concentration (µg/m³)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(figures_dir / "09_environmental_impact.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "aq_weather_correlations": cross_corr.round(3).to_dict(),
        "wind_quartile_pollutants": wind_aq.round(3).to_dict(orient="records"),
    }


def run_spatial_analysis(
    df: pd.DataFrame,
    figures_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Analyze and visualize spatial patterns across all global cities."""
    city_agg = (
        df.groupby(["country", "location_name", "continent", "latitude", "longitude"])
        .agg(
            mean_temp=("temperature_celsius", "mean"),
            mean_precip=("precip_mm", "mean"),
            mean_pm25=("air_quality_PM2.5", "mean"),
            observations=("temperature_celsius", "count"),
        )
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), dpi=300)

    sc1 = axes[0].scatter(
        city_agg["longitude"],
        city_agg["latitude"],
        c=city_agg["mean_temp"],
        cmap="RdYlBu_r",
        s=28,
        alpha=0.88,
        edgecolors="#2D3748",
        linewidths=0.3,
    )
    plt.colorbar(sc1, ax=axes[0], label="Mean Temperature (°C)", shrink=0.82)
    axes[0].axhline(0, color="#718096", linestyle="--", linewidth=0.8, alpha=0.7)
    axes[0].set_title("Spatial Distribution of Mean Temperature (254 Cities)", fontweight="bold")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    axes[0].set_xlim(-180, 185)
    axes[0].set_ylim(-55, 75)

    sc2 = axes[1].scatter(
        city_agg["longitude"],
        city_agg["latitude"],
        c=np.log1p(city_agg["mean_pm25"]),
        cmap="YlOrRd",
        s=28,
        alpha=0.88,
        edgecolors="#2D3748",
        linewidths=0.3,
    )
    plt.colorbar(sc2, ax=axes[1], label="log(1 + Mean PM2.5 µg/m³)", shrink=0.82)
    axes[1].axhline(0, color="#718096", linestyle="--", linewidth=0.8, alpha=0.7)
    axes[1].set_title("Spatial Distribution of Particulate Air Pollution (PM2.5)", fontweight="bold")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    axes[1].set_xlim(-180, 185)
    axes[1].set_ylim(-55, 75)

    plt.tight_layout()
    plt.savefig(figures_dir / "10_spatial_analysis.png", bbox_inches="tight")
    plt.close(fig)

    # Interactive Plotly Geo Map
    fig_geo = px.scatter_geo(
        city_agg.round(2),
        lat="latitude",
        lon="longitude",
        color="mean_temp",
        size="mean_pm25",
        hover_name="location_name",
        hover_data=["country", "continent", "mean_temp", "mean_precip", "mean_pm25"],
        color_continuous_scale="RdYlBu_r",
        title="Global Weather & Air Quality Spatial Map (Mean Temp & PM2.5)",
        projection="natural earth",
    )
    fig_geo.write_html(str(reports_dir / "spatial_map.html"), include_plotlyjs="cdn")

    lat_temp_corr = float(city_agg["latitude"].abs().corr(city_agg["mean_temp"]))
    return {
        "unique_cities_mapped": int(len(city_agg)),
        "abs_latitude_vs_mean_temp_corr": round(lat_temp_corr, 4),
    }


def run_geographical_patterns(df: pd.DataFrame, figures_dir: Path) -> dict[str, Any]:
    """Compare weather conditions and air quality across continents and countries."""
    cont_summary = (
        df.groupby("continent")
        .agg(
            countries=("country", "nunique"),
            cities=("location_name", "nunique"),
            mean_temp=("temperature_celsius", "mean"),
            min_temp=("temperature_celsius", "min"),
            max_temp=("temperature_celsius", "max"),
            mean_humidity=("humidity", "mean"),
            mean_precip=("precip_mm", "mean"),
            mean_pm25=("air_quality_PM2.5", "mean"),
        )
        .round(2)
        .sort_values("mean_temp", ascending=False)
    )

    country_agg = (
        df.groupby("country")
        .agg(
            mean_temp=("temperature_celsius", "mean"),
            mean_pm25=("air_quality_PM2.5", "mean"),
            mean_precip=("precip_mm", "mean"),
            n_obs=("temperature_celsius", "count"),
        )
    )
    country_agg = country_agg[country_agg["n_obs"] >= 100]

    warmest = country_agg.sort_values("mean_temp", ascending=False).head(10)
    polluted = country_agg.sort_values("mean_pm25", ascending=False).head(10)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), dpi=300)

    cont_plot = cont_summary.reset_index()
    sns.barplot(
        data=cont_plot,
        x="continent",
        y="mean_pm25",
        hue="continent",
        palette="viridis",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Mean PM2.5 Concentration by Continent", fontweight="bold")
    axes[0].set_xlabel("Continent")
    axes[0].set_ylabel("Mean PM2.5 (µg/m³)")
    axes[0].tick_params(axis="x", rotation=22)

    warm_plot = warmest.iloc[::-1]
    axes[1].barh(warm_plot.index, warm_plot["mean_temp"], color="#DD6B20")
    axes[1].set_title("Top 10 Warmest Countries (Mean Temp °C)", fontweight="bold")
    axes[1].set_xlabel("Mean Temperature (°C)")

    pol_plot = polluted.iloc[::-1]
    axes[2].barh(pol_plot.index, pol_plot["mean_pm25"], color="#9B2C2C")
    axes[2].set_title("Top 10 Countries by Mean PM2.5 (µg/m³)", fontweight="bold")
    axes[2].set_xlabel("Mean PM2.5 (µg/m³)")

    plt.tight_layout()
    plt.savefig(figures_dir / "11_geographical_patterns.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "continent_summary": cont_summary.to_dict(orient="index"),
        "top_10_warmest_countries": warmest["mean_temp"].round(2).to_dict(),
        "top_10_highest_pm25_countries": polluted["mean_pm25"].round(2).to_dict(),
    }


def run_all_unique_analyses(
    clean_path: Path = CLEAN_DATA_PATH,
    figures_dir: Path = FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(clean_path)

    fi_path = reports_dir / "feature_importance.csv"
    fi_top = (
        pd.read_csv(fi_path).head(10).to_dict(orient="records")
        if fi_path.exists()
        else []
    )

    summary = {
        "climate_analysis": run_climate_analysis(df, figures_dir),
        "environmental_impact": run_environmental_impact(df, figures_dir),
        "feature_importance_summary": fi_top,
        "spatial_analysis": run_spatial_analysis(df, figures_dir, reports_dir),
        "geographical_patterns": run_geographical_patterns(df, figures_dir),
    }

    with open(reports_dir / "unique_analyses_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    out = run_all_unique_analyses()
    print(json.dumps(out, indent=2))
