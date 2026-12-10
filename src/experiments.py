"""Scientific experiments: Feature Ablation, Spatial Buffer Check, and Error Inspection."""

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.data_loader import CLASS_NAMES, PROJECT_ROOT
from src.preprocessing import (
    build_feature_pipeline,
    get_engineered_feature_names,
    load_spatial_splits,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"

RAW_BANDS_5 = ["Blue_B02", "Green_B03", "Red_B04", "NIR_B08", "SWIR1_B11"]
STATIC_INDICES_7 = [
    "NDVI_Rabi", "NDWI_McFeeters", "NDMI_Moisture", "EVI_Rabi",
    "NDBI_Rabi", "BSI_Rabi", "MNDWI_Rabi",
]


def run_feature_ablation() -> pd.DataFrame:
    """Compare performance across 5 raw bands, 12 static features, and 23 full features."""
    splits = load_spatial_splits()
    experiments = [
        ("Exp 1: Raw Spectral Bands Only", RAW_BANDS_5, False),
        ("Exp 2: Bands + Single-Date Indices", RAW_BANDS_5 + STATIC_INDICES_7, False),
        ("Exp 3: Full Multi-Temporal + Engineered Ratios", list(splits.X_train.columns), True),
    ]

    rows = []
    for label, cols, use_full_pipe in experiments:
        prep = build_feature_pipeline() if use_full_pipe else Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ])
        pipe = Pipeline([
            ("prep", prep),
            ("clf", RandomForestClassifier(n_estimators=120, max_features="sqrt", random_state=42, n_jobs=-1)),
        ])
        pipe.fit(splits.X_train[cols], splits.y_train)
        preds = pipe.predict(splits.X_test[cols])
        n_feats = 23 if use_full_pipe else len(cols)
        rows.append({
            "experiment": label,
            "feature_count": n_feats,
            "holdout_accuracy_pct": round(accuracy_score(splits.y_test, preds) * 100, 2),
            "balanced_acc_pct": round(balanced_accuracy_score(splits.y_test, preds) * 100, 2),
            "macro_f1": round(f1_score(splits.y_test, preds, average="macro"), 4),
        })

    df_ablation = pd.DataFrame(rows)
    df_ablation.to_csv(REPORTS_DIR / "ablation_study.csv", index=False)
    return df_ablation


def run_spatial_buffer_check() -> pd.DataFrame:
    """Evaluate Holdout accuracy after excluding buffer zones near the boundary seam."""
    splits = load_spatial_splits()
    best_pipe = joblib.load(MODELS_DIR / "best_pipeline.joblib")
    preds = best_pipe.predict(splits.X_test)
    seam_row = float(splits.meta_val["row"].max())
    row_dist = splits.meta_test["row"].to_numpy() - seam_row

    # Sentinel-2 10m pixel spacing: 10 rows ~= 100 m
    rows = []
    for buf_px in [0, 25, 50, 100]:
        mask = row_dist >= buf_px
        n_kept = int(mask.sum())
        if n_kept == 0:
            continue
        acc = accuracy_score(splits.y_test.iloc[mask], preds[mask]) * 100
        macro = f1_score(splits.y_test.iloc[mask], preds[mask], average="macro")
        rows.append({
            "buffer_pixels": buf_px,
            "buffer_meters": buf_px * 10,
            "samples_evaluated": n_kept,
            "holdout_accuracy_pct": round(acc, 2),
            "macro_f1": round(macro, 4),
        })

    df_buf = pd.DataFrame(rows)
    df_buf.to_csv(REPORTS_DIR / "spatial_buffer_results.csv", index=False)
    return df_buf


def generate_error_inspection() -> dict:
    """Export Holdout prediction map coordinates and SHAP waterfall for a misclassified boundary pixel."""
    splits = load_spatial_splits()
    best_pipe = joblib.load(MODELS_DIR / "best_pipeline.joblib")

    y_pred = best_pipe.predict(splits.X_test)
    y_prob = best_pipe.predict_proba(splits.X_test)
    conf_pct = np.max(y_prob, axis=1) * 100

    map_df = pd.DataFrame({
        "row": splits.meta_test["row"].to_numpy(),
        "col": splits.meta_test["col"].to_numpy(),
        "is_pure": splits.meta_test["is_pure"].astype(bool).to_numpy(),
        "y_true": splits.y_test.to_numpy(),
        "y_pred": y_pred,
        "true_label": [CLASS_NAMES[int(v)] for v in splits.y_test],
        "pred_label": [CLASS_NAMES[int(v)] for v in y_pred],
        "confidence_pct": np.round(conf_pct, 2),
        "correct": (splits.y_test.to_numpy() == y_pred),
    })
    map_df.to_csv(REPORTS_DIR / "holdout_predictions_map.csv", index=False)

    # Pick a misclassified mixed-boundary pixel for deep SHAP explanation
    mis_mixed = map_df[(~map_df["correct"]) & (~map_df["is_pure"])]
    err_idx = int(mis_mixed.index[0]) if not mis_mixed.empty else int(map_df[~map_df["correct"]].index[0])

    prep = best_pipe.named_steps["prep"]
    clf = best_pipe.named_steps["clf"]
    feature_names = get_engineered_feature_names()
    x_row = prep.transform(splits.X_test.iloc[[err_idx]])

    pred_cls = int(y_pred[err_idx])
    true_cls = int(splits.y_test.iloc[err_idx])

    explainer = shap.TreeExplainer(clf)
    raw_vals = explainer.shap_values(x_row)
    expected = explainer.expected_value

    if isinstance(raw_vals, list):
        vals = np.asarray(raw_vals[pred_cls])[0]
        base_val = float(expected[pred_cls])
    else:
        arr = np.asarray(raw_vals)
        vals = arr[0, :, pred_cls] if arr.ndim == 3 else arr[0]
        base_val = float(expected[pred_cls]) if np.ndim(expected) > 0 else float(expected)

    exp = shap.Explanation(
        values=vals,
        base_values=base_val,
        data=x_row[0],
        feature_names=feature_names,
    )
    plt.figure(figsize=(9, 5.2), dpi=300)
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.title(
        f"Error Analysis SHAP: True={CLASS_NAMES[true_cls]} vs Predicted={CLASS_NAMES[pred_cls]} "
        f"(Mixed Boundary Pixel)"
    )
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_misclassified_sample.png", dpi=300, bbox_inches="tight")
    plt.close()

    summary = {
        "total_holdout": int(len(map_df)),
        "total_errors": int((~map_df["correct"]).sum()),
        "mixed_pixel_errors": int(((~map_df["correct"]) & (~map_df["is_pure"])).sum()),
        "pure_pixel_errors": int(((~map_df["correct"]) & (map_df["is_pure"])).sum()),
        "sample_error_index": err_idx,
        "sample_true_class": CLASS_NAMES[true_cls],
        "sample_pred_class": CLASS_NAMES[pred_cls],
        "sample_confidence_pct": float(map_df.loc[err_idx, "confidence_pct"]),
        "sample_is_pure": bool(map_df.loc[err_idx, "is_pure"]),
    }
    (REPORTS_DIR / "error_sample_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_all_scientific_experiments() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df_abl = run_feature_ablation()
    df_buf = run_spatial_buffer_check()
    err_sum = generate_error_inspection()
    print("Ablation Study:\n", df_abl.to_string(index=False))
    print("\nSpatial Buffer Check:\n", df_buf.to_string(index=False))
    print("\nError Inspection:", json.dumps(err_sum, indent=2))


if __name__ == "__main__":
    run_all_scientific_experiments()
