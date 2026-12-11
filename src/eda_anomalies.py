"""Basic & Advanced EDA and multivariate anomaly detection pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from src.config import CLEAN_DATA_PATH, FIGURES_DIR, RANDOM_SEED, REPORTS_DIR

sns.set_theme(style="whitegrid", context="notebook")


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["last_updated_dt"] = pd.to_datetime(df["last_updated_dt"])
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    return df


def run_basic_eda(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> dict[str, Any]:
    """Generate core temperature, precipitation, and correlation visualizations & stats."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    df = _prepare_df(df)

    # 1. Temperature Distribution & Regional Comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)

    sns.histplot(
        df["temperature_celsius"],
        bins=50,
        kde=True,
        color="#2B6CB0",
        edgecolor="white",
        alpha=0.8,
        ax=axes[0],
    )
    t_mean = df["temperature_celsius"].mean()
    t_med = df["temperature_celsius"].median()
    axes[0].axvline(t_mean, color="#E53E3E", linestyle="--", linewidth=1.8, label=f"Mean: {t_mean:.1f} °C")
    axes[0].axvline(t_med, color="#38A169", linestyle=":", linewidth=2.0, label=f"Median: {t_med:.1f} °C")
    axes[0].set_title("Global Temperature Distribution", fontweight="bold")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Observation Count")
    axes[0].legend()

    order = (
        df.groupby("continent")["temperature_celsius"]
        .median()
        .sort_values(ascending=False)
        .index
    )
    sns.boxplot(
        data=df,
        x="continent",
        y="temperature_celsius",
        order=order,
        hue="continent",
        palette="Set2",
        legend=False,
        fliersize=1.5,
        ax=axes[1],
    )
    axes[1].set_title("Temperature Distribution by Continent", fontweight="bold")
    axes[1].set_xlabel("Continent")
    axes[1].set_ylabel("Temperature (°C)")
    axes[1].tick_params(axis="x", rotation=18)

    plt.tight_layout()
    plt.savefig(figures_dir / "01_temperature_eda.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Precipitation Analysis & Monthly Global Trends
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)

    rainy = df[df["precip_mm"] > 0]["precip_mm"]
    dry_pct = float((df["precip_mm"] == 0).mean() * 100.0)
    sns.histplot(
        np.log1p(rainy),
        bins=40,
        kde=True,
        color="#00A3C4",
        edgecolor="white",
        alpha=0.85,
        ax=axes[0],
    )
    axes[0].set_title(
        f"Rainy-Day Precipitation Distribution (Dry Days: {dry_pct:.1f}%)",
        fontweight="bold",
    )
    axes[0].set_xlabel("log(1 + Precipitation in mm)")
    axes[0].set_ylabel("Rainy Observation Count")

    monthly = (
        df.groupby("year_month")
        .agg(mean_temp=("temperature_celsius", "mean"), mean_precip=("precip_mm", "mean"))
        .reset_index()
    )
    ax_temp = axes[1]
    ax_precip = ax_temp.twinx()

    x = np.arange(len(monthly))
    ax_precip.bar(
        x,
        monthly["mean_precip"],
        color="#63B3ED",
        alpha=0.55,
        label="Mean Precipitation (mm)",
    )
    ax_temp.plot(
        x,
        monthly["mean_temp"],
        color="#C53030",
        marker="o",
        linewidth=2.2,
        label="Mean Temperature (°C)",
    )
    ax_temp.set_xticks(x[::2])
    ax_temp.set_xticklabels(monthly["year_month"].iloc[::2], rotation=40, ha="right")
    ax_temp.set_title("Monthly Global Mean Temperature & Precipitation", fontweight="bold")
    ax_temp.set_ylabel("Mean Temperature (°C)", color="#C53030")
    ax_precip.set_ylabel("Mean Precipitation (mm)", color="#2B6CB0")
    ax_precip.grid(False)

    lines_1, labels_1 = ax_temp.get_legend_handles_labels()
    lines_2, labels_2 = ax_precip.get_legend_handles_labels()
    ax_temp.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig(figures_dir / "02_precipitation_eda.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Core Meteorological Correlation Heatmap
    corr_cols = [
        "temperature_celsius",
        "feels_like_celsius",
        "humidity",
        "precip_mm",
        "cloud",
        "wind_kph",
        "gust_kph",
        "pressure_mb",
        "visibility_km",
        "uv_index",
    ]
    corr_mat = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    mask = np.triu(np.ones_like(corr_mat, dtype=bool))
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Meteorological Feature Correlation Matrix", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(figures_dir / "03_weather_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    top_conditions = df["condition_text_clean"].value_counts().head(10).to_dict()
    return {
        "temperature_stats": {
            "mean": round(float(t_mean), 3),
            "median": round(float(t_med), 3),
            "std": round(float(df["temperature_celsius"].std()), 3),
            "min": round(float(df["temperature_celsius"].min()), 3),
            "max": round(float(df["temperature_celsius"].max()), 3),
        },
        "precipitation_stats": {
            "dry_observation_pct": round(dry_pct, 2),
            "mean_all_mm": round(float(df["precip_mm"].mean()), 4),
            "mean_rainy_mm": round(float(rainy.mean()), 4),
            "max_mm": round(float(df["precip_mm"].max()), 3),
        },
        "top_10_conditions": top_conditions,
    }


def run_anomaly_detection(
    df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Detect univariate (IQR) and multivariate (Isolation Forest) weather anomalies."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    df = _prepare_df(df)

    # Univariate IQR outlier counts across core indicators
    iqr_features = [
        "temperature_celsius",
        "wind_kph",
        "pressure_mb",
        "precip_mm",
        "humidity",
        "visibility_km",
        "air_quality_PM2.5",
        "air_quality_Carbon_Monoxide",
    ]
    iqr_counts: dict[str, int] = {}
    for col in iqr_features:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_counts[col] = int(((df[col] < lo) | (df[col] > hi)).sum())

    # Multivariate Isolation Forest on scaled meteorological + air quality features
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(df[iqr_features])
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.01,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    preds = iso.fit_predict(X_scaled)
    scores = iso.decision_function(X_scaled)  # Lower score = more anomalous

    df["anomaly_flag"] = (preds == -1).astype(int)
    df["anomaly_score"] = scores

    anomalies = df[df["anomaly_flag"] == 1].sort_values("anomaly_score")
    top_anomalies = anomalies.head(25)[
        [
            "country",
            "location_name",
            "continent",
            "last_updated",
            "condition_text_clean",
            "temperature_celsius",
            "wind_kph",
            "pressure_mb",
            "precip_mm",
            "visibility_km",
            "air_quality_PM2.5",
            "air_quality_Carbon_Monoxide",
            "anomaly_score",
        ]
    ]
    top_anomalies.to_csv(reports_dir / "top_anomalies.csv", index=False)

    # Visualize multivariate anomalies (Wind vs Pressure & PM2.5 vs Temperature + Anomaly Rates)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)

    sample_norm = df[df["anomaly_flag"] == 0].sample(
        n=min(12000, int((df["anomaly_flag"] == 0).sum())),
        random_state=RANDOM_SEED,
    )
    axes[0].scatter(
        sample_norm["temperature_celsius"],
        sample_norm["precip_mm"],
        s=10,
        alpha=0.25,
        color="#4A5568",
        label="Normal Observations",
    )
    axes[0].scatter(
        anomalies["temperature_celsius"],
        anomalies["precip_mm"],
        s=22,
        alpha=0.75,
        color="#E53E3E",
        label=f"Anomalies (n={len(anomalies):,}, 1.0%)",
    )
    axes[0].set_title("Isolation Forest Anomalies: Temperature vs. Precipitation", fontweight="bold")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Precipitation (mm)")
    axes[0].legend(frameon=True)

    cont_rate = (
        df.groupby("continent")["anomaly_flag"]
        .mean()
        .mul(100.0)
        .sort_values(ascending=True)
    )
    cont_rate.plot(kind="barh", color="#DD6B20", ax=axes[1])
    axes[1].set_title("Multivariate Anomaly Rate by Continent (%)", fontweight="bold")
    axes[1].set_xlabel("Anomalous Observations (%)")
    axes[1].set_ylabel("Continent")
    for idx, val in enumerate(cont_rate.values):
        axes[1].text(val + 0.03, idx, f"{val:.2f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(figures_dir / "04_anomaly_detection.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "iqr_outlier_counts": iqr_counts,
        "isolation_forest_contamination": 0.01,
        "total_anomalies": int(len(anomalies)),
        "anomaly_rate_by_continent_pct": {
            k: round(float(v), 3) for k, v in cont_rate.to_dict().items()
        },
        "top_anomaly_countries": anomalies["country"].value_counts().head(10).to_dict(),
        "anomaly_means_vs_normal": {
            col: {
                "normal_mean": round(float(df.loc[df["anomaly_flag"] == 0, col].mean()), 3),
                "anomaly_mean": round(float(anomalies[col].mean()), 3),
            }
            for col in iqr_features
        },
    }

    with open(reports_dir / "anomaly_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def run_all_eda(
    clean_path: Path = CLEAN_DATA_PATH,
    figures_dir: Path = FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    df = pd.read_csv(clean_path)
    basic_stats = run_basic_eda(df, figures_dir=figures_dir)
    anomaly_stats = run_anomaly_detection(df, figures_dir=figures_dir, reports_dir=reports_dir)
    combined = {"basic_eda": basic_stats, "anomaly_detection": anomaly_stats}
    with open(reports_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    return combined


if __name__ == "__main__":
    result = run_all_eda()
    print(json.dumps(result, indent=2))
