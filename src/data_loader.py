"""Dataset download, loading, and leakage-guard utilities for AgriSense ML."""

from pathlib import Path
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "barind_sentinel2_features.csv"

DATASET_URL = (
    "https://raw.githubusercontent.com/ASHIK311/agrisense-fusion/HEAD/"
    "research/member_01_satellite_gis/reports/final_audit/block_c_holdout_6000_features.csv"
)

CLASS_NAMES = {
    0: "Cropland",
    1: "Tree_Cover",
    2: "Permanent_Water",
    3: "Built_Up",
}

FEATURE_COLUMNS = [
    "Blue_B02",
    "Green_B03",
    "Red_B04",
    "NIR_B08",
    "SWIR1_B11",
    "NDVI_Rabi",
    "NDWI_McFeeters",
    "NDMI_Moisture",
    "EVI_Rabi",
    "Delta_NDVI_Kharif_Rabi",
    "NDVI_Seasonal_Min",
    "NDVI_Seasonal_Max",
    "NDVI_Seasonal_Amplitude",
    "NDMI_Seasonal_Mean",
    "EVI_Temporal_Change",
    "NDBI_Rabi",
    "BSI_Rabi",
    "MNDWI_Rabi",
    "NDVI_Seasonal_Std",
    "NDWI_Seasonal_Max",
    "NDMI_Seasonal_Min",
]

META_COLUMNS = ["row", "col", "is_pure"]
DROPPED_LEAKAGE_COLUMNS = [
    "sample_idx",
    "pred_full_21feat_250t",
    "pred_full_15feat_180t",
]


def download_dataset(force: bool = False) -> Path:
    """Download the real-world Sentinel-2 Barind dataset if not already cached."""
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_DATA_PATH.exists() and not force:
        return RAW_DATA_PATH

    resp = requests.get(DATASET_URL, timeout=60)
    resp.raise_for_status()
    RAW_DATA_PATH.write_bytes(resp.content)
    return RAW_DATA_PATH


def load_raw_dataframe() -> pd.DataFrame:
    """Load the raw dataset CSV after ensuring it exists locally."""
    path = download_dataset()
    df = pd.read_csv(path)
    return df


def load_clean_features() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return (X, y, meta) with metadata and prior prediction columns stripped from X."""
    df = load_raw_dataframe()

    missing_cols = [c for c in FEATURE_COLUMNS + ["y_true"] + META_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    y = df["y_true"].astype(int).copy()
    meta = df[META_COLUMNS].copy()
    return X, y, meta


if __name__ == "__main__":
    X, y, meta = load_clean_features()
    print(f"Loaded dataset: {X.shape[0]} samples x {X.shape[1]} features")
    print("Class counts:")
    for cls_id, count in y.value_counts().sort_index().items():
        print(f"  {cls_id} ({CLASS_NAMES[cls_id]}): {count}")
