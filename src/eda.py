"""Exploratory Data Analysis (EDA) module for AgriSense ML (CSE431 Section 3A)."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import CLASS_NAMES, FEATURE_COLUMNS, PROJECT_ROOT, load_raw_dataframe

PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots" / "eda"
REPORTS_DIR = PROJECT_ROOT / "reports"


def compute_missing_and_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Compute missing value counts, finite checks, and IQR outlier statistics per feature."""
    rows = []
    for col in FEATURE_COLUMNS:
        series = df[col]
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum())

        rows.append({
            "feature": col,
            "missing_count": int(series.isna().sum()),
            "non_finite_count": int((~np.isfinite(series)).sum()),
            "mean": round(float(series.mean()), 5),
            "std": round(float(series.std()), 5),
            "min": round(float(series.min()), 5),
            "median": round(float(series.median()), 5),
            "max": round(float(series.max()), 5),
            "iqr_outlier_count": outlier_count,
            "iqr_outlier_pct": round(outlier_count / len(df) * 100, 2),
        })
    return pd.DataFrame(rows)


def plot_class_distribution(df: pd.DataFrame) -> None:
    """Plot class counts stratified by pure interior vs. mixed boundary pixels."""
    plot_df = df.copy()
    plot_df["Class"] = plot_df["y_true"].map(CLASS_NAMES)
    plot_df["Pixel Type"] = plot_df["is_pure"].map({1: "Pure Interior", 0: "Mixed Boundary", True: "Pure Interior", False: "Mixed Boundary"})

    plt.figure(figsize=(8.5, 5), dpi=300)
    sns.countplot(data=plot_df, x="Class", hue="Pixel Type", palette=["#059669", "#f59e0b"])
    plt.title("Land-Cover Class Distribution (Pure vs. Mixed Pixels)")
    plt.xlabel("Land-Cover Class")
    plt.ylabel("Pixel Sample Count")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "class_distribution.png", dpi=300)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Plot 21x21 Pearson correlation heatmap across all spectral and seasonal features."""
    corr = df[FEATURE_COLUMNS].corr()
    plt.figure(figsize=(13, 10.5), dpi=300)
    sns.heatmap(corr, cmap="RdBu_r", center=0, linewidths=0.3, annot=False)
    plt.title("Feature Correlation Matrix (21 Sentinel-2 Spectral & Temporal Features)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()


def plot_outlier_boxplots(df: pd.DataFrame) -> None:
    """Plot normalized boxplots for key agricultural and spectral features."""
    key_cols = [
        "Blue_B02", "Red_B04", "NIR_B08", "SWIR1_B11",
        "NDVI_Rabi", "NDWI_McFeeters", "NDMI_Moisture",
        "NDBI_Rabi", "BSI_Rabi", "NDVI_Seasonal_Amplitude",
    ]
    scaled = (df[key_cols] - df[key_cols].mean()) / df[key_cols].std()
    plt.figure(figsize=(11, 5.5), dpi=300)
    sns.boxplot(data=scaled, orient="h", color="#10b981", fliersize=2)
    plt.title("Standardized Feature Distributions & Outliers (Key Sentinel-2 Features)")
    plt.xlabel("Z-Score Standardized Value")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_boxplots_outliers.png", dpi=300)
    plt.close()


def plot_spatial_blocks(df: pd.DataFrame) -> None:
    """Visualize the latitudinal Train / Validation / Holdout spatial partitions."""
    rows = df["row"].values
    p60 = np.percentile(rows, 60)
    p80 = np.percentile(rows, 80)

    split_labels = np.where(rows < p60, "Train (North 60%)", np.where(rows < p80, "Validation (Central 20%)", "Holdout Test (South 20%)"))
    plot_df = pd.DataFrame({"col": df["col"], "row": df["row"], "Spatial Block": split_labels})

    plt.figure(figsize=(8, 6), dpi=300)
    sns.scatterplot(
        data=plot_df,
        x="col",
        y="row",
        hue="Spatial Block",
        hue_order=["Train (North 60%)", "Validation (Central 20%)", "Holdout Test (South 20%)"],
        palette=["#059669", "#2563eb", "#dc2626"],
        s=10,
        alpha=0.65,
    )
    plt.gca().invert_yaxis()
    plt.title("Leakage-Free Latitudinal Spatial Block Partitions (Godagari Study Area)")
    plt.xlabel("Raster Column (X)")
    plt.ylabel("Raster Row (Y)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "spatial_blocks_map.png", dpi=300)
    plt.close()


def run_eda() -> dict:
    """Run complete EDA pipeline and save summary reports and plots."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataframe()
    stats_df = compute_missing_and_outliers(df)
    stats_df.to_csv(REPORTS_DIR / "missing_and_outliers.csv", index=False)

    summary = {
        "total_rows": int(len(df)),
        "feature_count": len(FEATURE_COLUMNS),
        "duplicate_rows": int(df.duplicated(subset=FEATURE_COLUMNS).sum()),
        "total_missing_in_features": int(stats_df["missing_count"].sum()),
        "class_distribution": {
            CLASS_NAMES[int(k)]: int(v) for k, v in df["y_true"].value_counts().sort_index().items()
        },
        "pure_pixel_count": int((df["is_pure"] == 1).sum()),
        "mixed_pixel_count": int((df["is_pure"] == 0).sum()),
    }
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_class_distribution(df)
    plot_correlation_heatmap(df)
    plot_outlier_boxplots(df)
    plot_spatial_blocks(df)
    return summary


if __name__ == "__main__":
    result = run_eda()
    print("EDA completed:", json.dumps(result, indent=2))
