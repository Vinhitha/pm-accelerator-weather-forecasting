"""Time-aware multi-model weather forecasting and stacked ensemble pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import shap
from xgboost import XGBRegressor

from src.config import CLEAN_DATA_PATH, FIGURES_DIR, RANDOM_SEED, REPORTS_DIR

sns.set_theme(style="whitegrid", context="notebook")

FEATURE_COLS = [
    "temperature_celsius",
    "feels_like_celsius",
    "humidity",
    "pressure_mb",
    "wind_kph",
    "precip_mm",
    "cloud",
    "visibility_km",
    "uv_index",
    "latitude",
    "longitude",
    "sin_doy",
    "cos_doy",
    "temp_lag_1",
    "temp_lag_2",
    "temp_lag_3",
    "temp_lag_7",
    "temp_diff_1",
    "pressure_diff_1",
    "temp_roll_mean_3",
    "temp_roll_std_3",
    "temp_roll_mean_7",
    "temp_roll_std_7",
    "temp_roll_mean_14",
    "temp_roll_std_14",
    "precip_roll_sum_7",
    "humidity_roll_mean_7",
]


def build_forecasting_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Create strict past-only lag/rolling features and 1-day-ahead temperature target."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["country", "location_name", "date"]).reset_index(drop=True)

    grp = df.groupby(["country", "location_name"], sort=False)

    # Target: strictly next calendar day's temperature
    df["next_date"] = grp["date"].shift(-1)
    df["target_temp_next_day"] = grp["temperature_celsius"].shift(-1)
    df["next_day_gap"] = (df["next_date"] - df["date"]).dt.days

    # Strict past-only lags and differences
    df["temp_lag_1"] = grp["temperature_celsius"].shift(1)
    df["temp_lag_2"] = grp["temperature_celsius"].shift(2)
    df["temp_lag_3"] = grp["temperature_celsius"].shift(3)
    df["temp_lag_7"] = grp["temperature_celsius"].shift(7)
    df["temp_diff_1"] = df["temperature_celsius"] - df["temp_lag_1"]
    df["pressure_diff_1"] = df["pressure_mb"] - grp["pressure_mb"].shift(1)

    # Rolling windows ending at current day t (no future leakage)
    for w in (3, 7, 14):
        df[f"temp_roll_mean_{w}"] = grp["temperature_celsius"].transform(
            lambda s: s.rolling(w, min_periods=w).mean()
        )
        df[f"temp_roll_std_{w}"] = grp["temperature_celsius"].transform(
            lambda s: s.rolling(w, min_periods=w).std()
        )

    df["precip_roll_sum_7"] = grp["precip_mm"].transform(
        lambda s: s.rolling(7, min_periods=7).sum()
    )
    df["humidity_roll_mean_7"] = grp["humidity"].transform(
        lambda s: s.rolling(7, min_periods=7).mean()
    )

    # Keep only valid consecutive 1-day-ahead pairs with complete lag history
    model_df = df[df["next_day_gap"] == 1].dropna(
        subset=FEATURE_COLS + ["target_temp_next_day"]
    ).copy()
    return model_df.reset_index(drop=True)


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, baseline_rmse: float) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    skill_pct = float((1.0 - rmse / baseline_rmse) * 100.0)
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "RMSE_Skill_vs_Persistence_Pct": round(skill_pct, 2),
    }


def run_forecasting_pipeline(
    clean_path: Path = CLEAN_DATA_PATH,
    figures_dir: Path = FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Train, evaluate, ensemble, and explain multiple weather forecasting models."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(clean_path)
    model_df = build_forecasting_dataset(df)

    # Chronological 70% Train / 15% Validation / 15% Out-of-Time Test split
    unique_dates = np.sort(model_df["date"].unique())
    n_dates = len(unique_dates)
    train_cutoff = unique_dates[int(n_dates * 0.70)]
    val_cutoff = unique_dates[int(n_dates * 0.85)]

    train_mask = model_df["date"] <= train_cutoff
    val_mask = (model_df["date"] > train_cutoff) & (model_df["date"] <= val_cutoff)
    test_mask = model_df["date"] > val_cutoff

    X_train = model_df.loc[train_mask, FEATURE_COLS]
    y_train = model_df.loc[train_mask, "target_temp_next_day"].to_numpy()
    X_val = model_df.loc[val_mask, FEATURE_COLS]
    y_val = model_df.loc[val_mask, "target_temp_next_day"].to_numpy()
    X_test = model_df.loc[test_mask, FEATURE_COLS]
    y_test = model_df.loc[test_mask, "target_temp_next_day"].to_numpy()

    # 1. Persistence Baseline
    val_pred_persist = X_val["temperature_celsius"].to_numpy()
    test_pred_persist = X_test["temperature_celsius"].to_numpy()
    baseline_rmse = float(root_mean_squared_error(y_test, test_pred_persist))

    models: dict[str, Any] = {
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=10.0, random_state=RANDOM_SEED)),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=120,
            max_depth=16,
            min_samples_leaf=5,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=350,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        ),
        "MLP Neural Network": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=120,
                early_stopping=True,
                random_state=RANDOM_SEED,
            )),
        ]),
    }

    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {"Persistence Baseline": test_pred_persist}
    metrics_rows: list[dict[str, Any]] = [
        {"Model": "Persistence Baseline", **_eval_metrics(y_test, test_pred_persist, baseline_rmse)}
    ]

    for name, model in models.items():
        model.fit(X_train, y_train)
        val_preds[name] = model.predict(X_val)
        test_preds[name] = model.predict(X_test)
        metrics_rows.append(
            {"Model": name, **_eval_metrics(y_test, test_preds[name], baseline_rmse)}
        )

    # Stacked Ridge Ensemble fitted strictly on Validation predictions
    stack_names = list(models.keys())
    Z_val = np.column_stack([val_preds[m] for m in stack_names])
    Z_test = np.column_stack([test_preds[m] for m in stack_names])

    meta_model = Ridge(alpha=10.0, positive=True, random_state=RANDOM_SEED)
    meta_model.fit(Z_val, y_val)
    test_pred_ensemble = meta_model.predict(Z_test)
    test_preds["Stacked Ensemble"] = test_pred_ensemble

    metrics_rows.append(
        {
            "Model": "Stacked Ensemble",
            **_eval_metrics(y_test, test_pred_ensemble, baseline_rmse),
        }
    )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE").reset_index(drop=True)
    metrics_df.to_csv(reports_dir / "model_metrics.csv", index=False)

    ensemble_weights = {
        name: round(float(w), 4) for name, w in zip(stack_names, meta_model.coef_)
    }
    ensemble_intercept = round(float(meta_model.intercept_), 4)

    # Save test predictions for downstream reporting & dashboard
    pred_out = model_df.loc[
        test_mask,
        ["country", "location_name", "continent", "date", "temperature_celsius", "target_temp_next_day"],
    ].copy()
    for name, preds in test_preds.items():
        col_slug = name.lower().replace(" ", "_")
        pred_out[f"pred_{col_slug}"] = np.round(preds, 3)
    pred_out.to_csv(reports_dir / "test_predictions.csv", index=False)

    # Save LightGBM & meta weights for reproducibility
    joblib.dump(models["LightGBM"], reports_dir / "lgbm_forecaster.joblib")

    # Feature Importance (LightGBM Gain + Permutation + SHAP on 2,000 test sample)
    lgbm = models["LightGBM"]
    lgbm_gain = lgbm.booster_.feature_importance(importance_type="gain")
    lgbm_gain_norm = lgbm_gain / np.sum(lgbm_gain)

    sample_idx = np.random.default_rng(RANDOM_SEED).choice(
        len(X_test), size=min(2500, len(X_test)), replace=False
    )
    X_test_sample = X_test.iloc[sample_idx]
    y_test_sample = y_test[sample_idx]

    perm = permutation_importance(
        lgbm,
        X_test_sample,
        y_test_sample,
        n_repeats=5,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        scoring="neg_root_mean_squared_error",
    )

    explainer = shap.TreeExplainer(lgbm)
    shap_values = explainer.shap_values(X_test_sample)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    fi_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "lgbm_gain_share": np.round(lgbm_gain_norm, 4),
        "permutation_rmse_importance": np.round(perm.importances_mean, 4),
        "mean_abs_shap": np.round(mean_abs_shap, 4),
    }).sort_values("mean_abs_shap", ascending=False)
    fi_df.to_csv(reports_dir / "feature_importance.csv", index=False)

    # Figure 5: Model Comparison (RMSE & MAE)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
    plot_order = metrics_df.sort_values("RMSE", ascending=True)
    palette = [
        "#2F855A" if m == "Stacked Ensemble" else ("#A0AEC0" if "Baseline" in m else "#3182CE")
        for m in plot_order["Model"]
    ]
    axes[0].barh(plot_order["Model"], plot_order["RMSE"], color=palette)
    axes[0].invert_yaxis()
    axes[0].set_title("Out-of-Time Test RMSE (°C) — Lower is Better", fontweight="bold")
    axes[0].set_xlabel("RMSE (°C)")
    for idx, val in enumerate(plot_order["RMSE"]):
        axes[0].text(val + 0.02, idx, f"{val:.3f}", va="center", fontsize=9)

    axes[1].barh(plot_order["Model"], plot_order["MAE"], color=palette)
    axes[1].invert_yaxis()
    axes[1].set_title("Out-of-Time Test MAE (°C) — Lower is Better", fontweight="bold")
    axes[1].set_xlabel("MAE (°C)")
    for idx, val in enumerate(plot_order["MAE"]):
        axes[1].text(val + 0.02, idx, f"{val:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(figures_dir / "05_model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 6: Ensemble Actual vs Predicted & Residuals + Sample City Trajectory
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=300)

    sample_plot = pred_out.sample(n=min(6000, len(pred_out)), random_state=RANDOM_SEED)
    axes[0].scatter(
        sample_plot["target_temp_next_day"],
        sample_plot["pred_stacked_ensemble"],
        s=10,
        alpha=0.3,
        color="#2B6CB0",
    )
    lims = [
        min(sample_plot["target_temp_next_day"].min(), sample_plot["pred_stacked_ensemble"].min()),
        max(sample_plot["target_temp_next_day"].max(), sample_plot["pred_stacked_ensemble"].max()),
    ]
    axes[0].plot(lims, lims, "r--", linewidth=1.8, label="Perfect Forecast (y = x)")
    axes[0].set_title("Stacked Ensemble: Actual vs. Predicted", fontweight="bold")
    axes[0].set_xlabel("Actual Next-Day Temperature (°C)")
    axes[0].set_ylabel("Predicted Next-Day Temperature (°C)")
    axes[0].legend()

    residuals = pred_out["target_temp_next_day"] - pred_out["pred_stacked_ensemble"]
    sns.histplot(residuals, bins=50, kde=True, color="#38A169", ax=axes[1])
    axes[1].axvline(0, color="#E53E3E", linestyle="--", linewidth=1.5)
    axes[1].set_title(
        f"Ensemble Residuals (Mean={residuals.mean():.2f}°C, SD={residuals.std():.2f}°C)",
        fontweight="bold",
    )
    axes[1].set_xlabel("Residual: Actual - Predicted (°C)")
    axes[1].set_ylabel("Count")

    # Pick a representative city with full test coverage (e.g., London or Tokyo)
    top_city = pred_out["location_name"].value_counts().index[0]
    city_ts = pred_out[pred_out["location_name"] == top_city].sort_values("date").tail(45)
    axes[2].plot(
        city_ts["date"],
        city_ts["target_temp_next_day"],
        label="Actual",
        color="#1A202C",
        linewidth=2.0,
    )
    axes[2].plot(
        city_ts["date"],
        city_ts["pred_stacked_ensemble"],
        label="Stacked Ensemble",
        color="#3182CE",
        linestyle="--",
        linewidth=2.0,
    )
    axes[2].set_title(f"Out-of-Time Trajectory: {top_city}", fontweight="bold")
    axes[2].set_ylabel("Next-Day Temperature (°C)")
    axes[2].tick_params(axis="x", rotation=35)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(figures_dir / "06_forecast_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 8 (Feature Importance Comparison + SHAP Summary)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
    top_fi = fi_df.head(12).iloc[::-1]
    axes[0].barh(top_fi["feature"], top_fi["mean_abs_shap"], color="#805AD5")
    axes[0].set_title("Top 12 Predictors by Mean |SHAP Value|", fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP| Impact on Forecast (°C)")

    axes[1].barh(top_fi["feature"], top_fi["permutation_rmse_importance"], color="#DD6B20")
    axes[1].set_title("Top 12 Predictors by Permutation RMSE Importance", fontweight="bold")
    axes[1].set_xlabel("RMSE Increase When Feature Permuted (°C)")

    plt.tight_layout()
    plt.savefig(figures_dir / "08_feature_importance_shap.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "total_forecasting_samples": int(len(model_df)),
        "train_samples": int(train_mask.sum()),
        "val_samples": int(val_mask.sum()),
        "test_samples": int(test_mask.sum()),
        "train_date_range": [
            str(model_df.loc[train_mask, "date"].min().date()),
            str(model_df.loc[train_mask, "date"].max().date()),
        ],
        "val_date_range": [
            str(model_df.loc[val_mask, "date"].min().date()),
            str(model_df.loc[val_mask, "date"].max().date()),
        ],
        "test_date_range": [
            str(model_df.loc[test_mask, "date"].min().date()),
            str(model_df.loc[test_mask, "date"].max().date()),
        ],
        "ensemble_weights": ensemble_weights,
        "ensemble_intercept": ensemble_intercept,
        "metrics_table": metrics_df.to_dict(orient="records"),
        "top_10_features_by_shap": fi_df.head(10).to_dict(orient="records"),
    }

    with open(reports_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    out = run_forecasting_pipeline()
    print(json.dumps(out, indent=2))
