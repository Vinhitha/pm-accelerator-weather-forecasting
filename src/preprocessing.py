"""Data cleaning, validation, feature engineering, and normalization pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import (
    AIR_QUALITY_CONCENTRATION_COLS,
    CLEAN_DATA_PATH,
    PHYSICAL_BOUNDS,
    RAW_DATA_PATH,
    REDUNDANT_IMPERIAL_COLS,
    REPORTS_DIR,
    SOUTH_AMERICA_COUNTRIES,
)


def _assign_continent(row: pd.Series) -> str:
    """Map IANA timezone prefix and country into a clean 6-continent taxonomy."""
    tz_prefix = str(row["timezone"]).split("/")[0]
    country = str(row["country"]).strip()

    if tz_prefix in {"Asia", "Europe", "Africa"}:
        return tz_prefix
    if tz_prefix in {"Australia", "Pacific"}:
        return "Oceania"
    if tz_prefix == "America":
        if country in SOUTH_AMERICA_COUNTRIES or float(row["latitude"]) < 12.0 and float(row["longitude"]) > -82.0:
            return "South America"
        return "North America"
    if tz_prefix == "Atlantic":
        return "Europe" if "Iceland" in country else "Africa"
    if tz_prefix == "Indian":
        return "Asia" if "Maldives" in country else "Africa"
    return "Other"


def _assign_climate_zone(abs_lat: float) -> str:
    """Assign broad latitude-based climate zone."""
    if abs_lat < 23.5:
        return "Tropical"
    if abs_lat < 35.0:
        return "Subtropical"
    if abs_lat < 55.0:
        return "Temperate"
    return "Polar / Subpolar"


def clean_weather_data(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = CLEAN_DATA_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, audit, clean, deduplicate, and enrich the Global Weather Repository dataset."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    raw_rows, raw_cols = df.shape
    raw_missing_total = int(df.isna().sum().sum())
    raw_exact_dups = int(df.duplicated().sum())

    # Parse timestamps from last_updated
    df["last_updated_dt"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df = df.dropna(subset=["last_updated_dt"]).copy()
    df["date"] = df["last_updated_dt"].dt.normalize()

    # Standardize text fields
    df["country"] = df["country"].astype(str).str.strip()
    df["location_name"] = df["location_name"].astype(str).str.strip()
    df["condition_text_clean"] = (
        df["condition_text"].astype(str).str.strip().str.lower().str.title()
    )

    # Flag and archive impossible physical sensor glitches before capping
    glitch_mask = pd.Series(False, index=df.index)
    glitch_details: dict[str, int] = {}
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col in df.columns:
            bad = (df[col] < lo) | (df[col] > hi)
            count = int(bad.sum())
            if count > 0:
                glitch_details[col] = count
            glitch_mask = glitch_mask | bad

    # Flag negative air quality sentinel values (e.g. -9999.0)
    aq_negative_counts: dict[str, int] = {}
    aq_neg_mask = pd.Series(False, index=df.index)
    for col in AIR_QUALITY_CONCENTRATION_COLS:
        if col in df.columns:
            neg = df[col] < 0
            cnt = int(neg.sum())
            if cnt > 0:
                aq_negative_counts[col] = cnt
            aq_neg_mask = aq_neg_mask | neg

    df["had_sensor_glitch"] = glitch_mask
    df["had_negative_aq"] = aq_neg_mask

    sensor_glitches_df = df.loc[
        glitch_mask | aq_neg_mask,
        [
            "country",
            "location_name",
            "last_updated",
            "temperature_celsius",
            "wind_kph",
            "gust_kph",
            "pressure_mb",
            "air_quality_Carbon_Monoxide",
            "air_quality_Sulphur_dioxide",
            "air_quality_PM10",
            "had_sensor_glitch",
            "had_negative_aq",
        ],
    ]
    sensor_glitches_df.to_csv(reports_dir / "sensor_glitches.csv", index=False)

    # Replace negative air quality values with NaN and impute with city then global median
    for col in AIR_QUALITY_CONCENTRATION_COLS:
        if col in df.columns:
            df.loc[df[col] < 0, col] = np.nan
            city_med = df.groupby(["country", "location_name"])[col].transform("median")
            df[col] = df[col].fillna(city_med).fillna(df[col].median())

    # Clip physical sensor glitches to valid meteorological bounds
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=lo, upper=hi)

    # Also treat IQR-capped copy / keep raw cleaned values, and resolve same-day duplicates
    df = df.sort_values(["country", "location_name", "date", "last_updated_epoch"])
    same_day_dups_removed = int(
        df.duplicated(subset=["country", "location_name", "date"], keep="last").sum()
    )
    df = df.drop_duplicates(
        subset=["country", "location_name", "date"], keep="last"
    ).reset_index(drop=True)

    # Drop redundant imperial columns to keep metric units consistent
    cols_to_drop = [c for c in REDUNDANT_IMPERIAL_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Temporal, cyclical, and geographical enrichment
    df["year"] = df["last_updated_dt"].dt.year
    df["month"] = df["last_updated_dt"].dt.month
    df["day_of_year"] = df["last_updated_dt"].dt.dayofyear
    df["hour"] = df["last_updated_dt"].dt.hour
    df["sin_doy"] = np.sin(2.0 * np.pi * df["day_of_year"] / 365.25)
    df["cos_doy"] = np.cos(2.0 * np.pi * df["day_of_year"] / 365.25)

    df["continent"] = df.apply(_assign_continent, axis=1)
    df["hemisphere"] = np.where(df["latitude"] >= 0, "Northern", "Southern")
    df["climate_zone"] = df["latitude"].abs().map(_assign_climate_zone)

    # Normalized target/feature preview columns (Robust + Standard) for downstream reference
    scaler_std = StandardScaler()
    scaler_rob = RobustScaler()
    norm_cols = ["temperature_celsius", "humidity", "pressure_mb", "wind_kph", "precip_mm"]
    std_vals = scaler_std.fit_transform(df[norm_cols])
    rob_vals = scaler_rob.fit_transform(df[norm_cols])
    for idx, col in enumerate(norm_cols):
        df[f"{col}_zscore"] = std_vals[:, idx]
        df[f"{col}_robust"] = rob_vals[:, idx]

    df.to_csv(output_path, index=False)

    summary = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "raw_missing_total": raw_missing_total,
        "raw_exact_duplicates": raw_exact_dups,
        "same_day_duplicates_removed": same_day_dups_removed,
        "clean_rows": int(df.shape[0]),
        "clean_cols": int(df.shape[1]),
        "date_min": str(df["last_updated_dt"].min()),
        "date_max": str(df["last_updated_dt"].max()),
        "unique_dates": int(df["date"].nunique()),
        "unique_countries": int(df["country"].nunique()),
        "unique_locations": int(df["location_name"].nunique()),
        "redundant_imperial_cols_dropped": cols_to_drop,
        "physical_glitch_counts": glitch_details,
        "negative_aq_counts": aq_negative_counts,
        "total_flagged_glitch_rows": int(len(sensor_glitches_df)),
        "continent_counts": df["continent"].value_counts().to_dict(),
        "climate_zone_counts": df["climate_zone"].value_counts().to_dict(),
    }

    with open(reports_dir / "cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return df, summary


if __name__ == "__main__":
    clean_df, clean_summary = clean_weather_data()
    print(json.dumps(clean_summary, indent=2))
