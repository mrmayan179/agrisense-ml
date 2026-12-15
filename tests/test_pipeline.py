"""Automated unit and integration tests for AgriSense ML pipeline and SQLite database."""

import json
import sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

import api
from src.agronomy import compute_irrigation_impact, derive_indices_from_bands, simulate_godagari_crops
from src.data_loader import FEATURE_COLUMNS, PROJECT_ROOT, load_clean_features
from src.database import (
    authenticate_user,
    clear_user_history,
    delete_prediction_log,
    get_user_history,
    init_db,
    register_user,
    save_prediction_log,
)
from src.i18n_voice import (
    build_voice_context,
    display_class_name,
    format_fao_rec_bilingual,
    preset_banner_text,
    summarize_shap_bilingual,
    tr,
)
from src.preprocessing import build_feature_pipeline, load_spatial_splits


def test_no_leakage_columns_in_features():
    X, y, meta = load_clean_features()
    assert list(X.columns) == FEATURE_COLUMNS
    for forbidden in ["sample_idx", "row", "col", "is_pure", "y_true", "pred_full_21feat_250t"]:
        assert forbidden not in X.columns
    assert len(X) == len(y) == len(meta) == 6000


def test_spatial_splits_have_zero_row_overlap():
    splits = load_spatial_splits()
    max_train_row = splits.meta_train["row"].max()
    min_val_row = splits.meta_val["row"].min()
    max_val_row = splits.meta_val["row"].max()
    min_test_row = splits.meta_test["row"].min()

    assert max_train_row < min_val_row
    assert max_val_row < min_test_row
    assert set(splits.y_test.unique()) == {0, 1, 2, 3}


def test_preprocessing_pipeline_outputs_finite_array():
    splits = load_spatial_splits()
    prep = build_feature_pipeline()
    X_tr = prep.fit_transform(splits.X_train)
    X_te = prep.transform(splits.X_test)
    assert X_tr.shape[1] == 23
    assert X_te.shape[1] == 23
    assert np.all(np.isfinite(X_tr))
    assert np.all(np.isfinite(X_te))


def test_saved_best_pipeline_predicts_valid_probabilities():
    model_path = PROJECT_ROOT / "models" / "best_pipeline.joblib"
    meta_path = PROJECT_ROOT / "models" / "model_metadata.json"
    assert model_path.exists()
    assert meta_path.exists()

    pipe = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["test_accuracy_pct"] > 70.0

    X, _, _ = load_clean_features()
    probs = pipe.predict_proba(X.iloc[:5])
    assert probs.shape == (5, 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_sqlite_auth_and_history(tmp_path, monkeypatch):
    test_db = tmp_path / "test_agrisense.db"
    monkeypatch.setattr("src.database.DB_PATH", test_db)

    init_db()
    demo = authenticate_user("demo@agrisense.local", "demo1234")
    assert demo is not None
    assert demo["role"] == "Agronomist"

    ok, _ = register_user("Test Farmer", "farmer@example.com", "pass123", "Farmer")
    assert ok is True
    user = authenticate_user("farmer@example.com", "pass123")
    assert user is not None

    save_prediction_log(user["id"], "Test Plot", "Cropland", 91.5, {"Cropland": 91.5}, {"NDVI_Rabi": 0.45})
    hist = get_user_history(user["id"])
    assert len(hist) == 1
    assert hist[0]["Predicted Class"] == "Cropland"

    assert delete_prediction_log(user["id"], hist[0]["ID"]) is True
    assert len(get_user_history(user["id"])) == 0

    save_prediction_log(user["id"], "Test Plot 2", "Tree_Cover", 96.0, {"Tree_Cover": 96.0}, {"NDVI_Rabi": 0.33})
    assert clear_user_history(user["id"]) == 1
    assert len(get_user_history(user["id"])) == 0


def test_agronomy_physics_and_irrigation_calculator():
    indices = derive_indices_from_bands(0.15, 0.18, 0.17, 0.35, 0.25)
    assert -1.0 <= indices["NDVI_Rabi"] <= 1.0
    assert indices["NDVI_Rabi"] > 0.0

    impact = compute_irrigation_impact("Cropland", area_ha=2.0, cropping_system="Boro Rice Monoculture")
    assert impact["is_cropland"] is True
    assert impact["savings_pct"] == 41.6
    assert impact["total_water_m3"] > impact["potential_savings_m3"] > 0

    crop_df = simulate_godagari_crops(area_ha=2.0, cost_per_m3_bdt=3.5)
    assert len(crop_df) == 5
    assert crop_df.loc[crop_df["Crop"] == "Boro Rice", "Water Volume (m3)"].iloc[0] > crop_df.loc[crop_df["Crop"] == "Aman Rice", "Water Volume (m3)"].iloc[0]


def test_fastapi_endpoints():
    health = api.health_check()
    assert health["status"] == "ok"

    models_resp = api.list_models()
    assert models_resp["total_models"] == 9

    req = api.PixelPredictRequest()
    pred_resp = api.predict_land_cover(req)
    assert pred_resp["predicted_class"] == "Cropland"
    assert abs(sum(pred_resp["probabilities_pct"].values()) - 100.0) < 0.2


def test_scientific_experiment_reports_exist():
    for fname in ["ablation_study.csv", "spatial_buffer_results.csv", "holdout_predictions_map.csv", "error_sample_summary.json"]:
        assert (PROJECT_ROOT / "reports" / fname).exists()
    abl = pd.read_csv(PROJECT_ROOT / "reports" / "ablation_study.csv")
    assert len(abl) == 3
    assert abl.iloc[2]["holdout_accuracy_pct"] > abl.iloc[0]["holdout_accuracy_pct"]


def test_i18n_and_voice_helpers():
    assert tr("en", "kpi_1")
    assert tr("bn", "kpi_1")
    assert tr("en", "kpi_1") != tr("bn", "kpi_1")
    assert len(tr("bn", "tabs")) == 7
    assert "ফসলি জমি" in display_class_name("bn", "Cropland")
    assert display_class_name("en", "Cropland") == "Cropland"

    impact = compute_irrigation_impact("Cropland", area_ha=2.4, cropping_system="Boro Rice Monoculture")
    shap_df = pd.DataFrame(
        [
            {"Feature": "NDVI_Rabi", "SHAP Impact": 0.142},
            {"Feature": "MNDWI_Kharif1", "SHAP Impact": 0.088},
            {"Feature": "NDBI_Rabi", "SHAP Impact": -0.025},
        ]
    )

    rec_bn = format_fao_rec_bilingual(impact, "Cropland", 2.4, "bn")
    assert "41.6%" in rec_bn
    assert "29,875" in rec_bn or "29," in rec_bn or "m³" in rec_bn

    summary_bn = summarize_shap_bilingual(shap_df, "Cropland", "bn")
    assert "NDVI_Rabi" in summary_bn
    assert "ফসলি জমি" in summary_bn

    ctx_bn = build_voice_context("bn", "Cropland", 99.2, 4, 4, shap_df, impact, 2.4)
    assert ctx_bn["lang"] == "bn"
    assert ctx_bn["verdict_speech"]
    assert "Cropland" in ctx_bn["verdict_speech"]
    assert len(ctx_bn["chips"]) == 4
    assert ctx_bn["savings_pct"] == 41.6

    p_title_bn, p_desc_bn = preset_banner_text(
        {"name": "Godagari Irrigated Boro Cropland", "crop_context": "English fallback"},
        "bn",
    )
    assert "বোরো" in p_title_bn and "FAO-56" in p_desc_bn
