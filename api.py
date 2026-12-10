"""Lightweight FastAPI REST API for AgriSense ML real-time inference (CSE431 Section 3F)."""

import json
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.agronomy import compute_irrigation_impact
from src.data_loader import CLASS_NAMES, FEATURE_COLUMNS, PROJECT_ROOT

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

app = FastAPI(
    title="AgriSense ML REST API",
    description="Explainable Machine Learning Decision-Support API for Smart Agriculture",
    version="1.0.0",
)

_pipeline = joblib.load(MODELS_DIR / "best_pipeline.joblib")
_metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))


class PixelPredictRequest(BaseModel):
    Blue_B02: float = Field(0.1580, description="Sentinel-2 Blue reflectance")
    Green_B03: float = Field(0.1896, description="Sentinel-2 Green reflectance")
    Red_B04: float = Field(0.1816, description="Sentinel-2 Red reflectance")
    NIR_B08: float = Field(0.3236, description="Sentinel-2 NIR reflectance")
    SWIR1_B11: float = Field(0.2604, description="Sentinel-2 SWIR-1 reflectance")
    NDVI_Rabi: float = 0.2524
    NDWI_McFeeters: float = -0.2437
    NDMI_Moisture: float = 0.1265
    EVI_Rabi: float = 0.2521
    Delta_NDVI_Kharif_Rabi: float = 0.0885
    NDVI_Seasonal_Min: float = 0.1243
    NDVI_Seasonal_Max: float = 0.5594
    NDVI_Seasonal_Amplitude: float = 0.4344
    NDMI_Seasonal_Mean: float = 0.0811
    EVI_Temporal_Change: float = 0.1174
    NDBI_Rabi: float = -0.1265
    BSI_Rabi: float = -0.0536
    MNDWI_Rabi: float = -0.1896
    NDVI_Seasonal_Std: float = 0.1492
    NDWI_Seasonal_Max: float = -0.1665
    NDMI_Seasonal_Min: float = -0.1039
    area_ha: float = Field(2.4, ge=0.1)
    cropping_system: str = "Boro Rice Monoculture"


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "project": "AgriSense ML",
        "selected_model": _metadata["selected_model"],
        "holdout_accuracy_pct": _metadata["test_accuracy_pct"],
    }


@app.get("/models")
def list_models():
    df = pd.read_csv(REPORTS_DIR / "baseline_model_comparison.csv")
    return {"total_models": len(df), "models": df.to_dict(orient="records")}


@app.post("/predict")
def predict_land_cover(payload: PixelPredictRequest):
    data = payload.model_dump()
    row_df = pd.DataFrame([[data[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    pred_idx = int(_pipeline.predict(row_df)[0])
    probs = _pipeline.predict_proba(row_df)[0]
    pred_label = CLASS_NAMES[pred_idx]

    return {
        "predicted_class": pred_label,
        "confidence_pct": round(float(probs[pred_idx] * 100), 2),
        "probabilities_pct": {CLASS_NAMES[i]: round(float(probs[i] * 100), 2) for i in range(4)},
        "fao56_agronomy": compute_irrigation_impact(pred_label, payload.area_ha, payload.cropping_system),
    }
