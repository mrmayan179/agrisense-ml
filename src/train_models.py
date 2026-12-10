"""Train and compare 9 ML models across 6 distinct algorithm families (CSE431 Section 3C)."""

import time
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data_loader import PROJECT_ROOT
from src.preprocessing import build_feature_pipeline, load_spatial_splits

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"


def build_model_registry() -> list[tuple[str, str, str, object]]:
    """Return (model_name, family, origin, estimator) for 9 models across 6 families."""
    return [
        (
            "LogisticRegression",
            "Linear / Generalized Linear",
            "New (Added)",
            LogisticRegression(max_iter=1000, random_state=42),
        ),
        (
            "KNeighborsClassifier",
            "Distance-Based",
            "New (Added)",
            KNeighborsClassifier(n_neighbors=7, weights="distance"),
        ),
        (
            "SVC_RBF",
            "Kernel / Margin-Based",
            "New (Added)",
            SVC(kernel="rbf", probability=True, random_state=42),
        ),
        (
            "DecisionTree",
            "Single Decision Tree",
            "New (Added)",
            DecisionTreeClassifier(max_depth=12, random_state=42),
        ),
        (
            "RandomForest",
            "Bagging Ensemble",
            "Existing (NASA Repo)",
            RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        ),
        (
            "ExtraTrees",
            "Bagging Ensemble",
            "Existing (NASA Repo)",
            ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        ),
        (
            "LightGBM",
            "Boosting Ensemble",
            "Existing (NASA Repo)",
            LGBMClassifier(n_estimators=150, random_state=42, n_jobs=-1, verbose=-1),
        ),
        (
            "XGBoost",
            "Boosting Ensemble",
            "Existing (NASA Repo)",
            XGBClassifier(n_estimators=150, random_state=42, n_jobs=-1, eval_metric="mlogloss"),
        ),
        (
            "MLPClassifier",
            "Neural Network",
            "New (Added)",
            MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=300, early_stopping=True, random_state=42),
        ),
    ]


def evaluate_predictions(y_true, y_pred, y_prob) -> dict:
    """Compute standard multi-class evaluation metrics."""
    return {
        "accuracy_pct": round(accuracy_score(y_true, y_pred) * 100, 2),
        "balanced_acc_pct": round(balanced_accuracy_score(y_true, y_pred) * 100, 2),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted"), 4),
        "roc_auc_ovr": round(roc_auc_score(y_true, y_prob, multi_class="ovr"), 4),
        "log_loss": round(log_loss(y_true, y_prob), 4),
    }


def train_and_benchmark_baselines() -> pd.DataFrame:
    """Fit all 9 baseline pipelines on Train and score on Validation and Holdout."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_spatial_splits()
    records = []
    fitted_pipelines = {}

    for name, family, origin, estimator in build_model_registry():
        pipe = Pipeline([
            ("prep", build_feature_pipeline()),
            ("clf", estimator),
        ])

        t0 = time.perf_counter()
        pipe.fit(splits.X_train, splits.y_train)
        fit_sec = round(time.perf_counter() - t0, 2)

        val_pred = pipe.predict(splits.X_val)
        val_prob = pipe.predict_proba(splits.X_val)
        val_metrics = evaluate_predictions(splits.y_val, val_pred, val_prob)

        test_pred = pipe.predict(splits.X_test)
        test_prob = pipe.predict_proba(splits.X_test)
        test_metrics = evaluate_predictions(splits.y_test, test_pred, test_prob)

        records.append({
            "model_name": name,
            "algorithm_family": family,
            "source": origin,
            "val_accuracy_pct": val_metrics["accuracy_pct"],
            "val_macro_f1": val_metrics["macro_f1"],
            "test_accuracy_pct": test_metrics["accuracy_pct"],
            "test_balanced_acc_pct": test_metrics["balanced_acc_pct"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_weighted_f1": test_metrics["weighted_f1"],
            "test_roc_auc": test_metrics["roc_auc_ovr"],
            "test_log_loss": test_metrics["log_loss"],
            "fit_time_sec": fit_sec,
        })
        fitted_pipelines[name] = pipe
        print(f"[{name:<20}] Family={family:<27} | Val F1={val_metrics['macro_f1']:.4f} | Test Acc={test_metrics['accuracy_pct']:.2f}%")

    results_df = pd.DataFrame(records).sort_values(by="test_macro_f1", ascending=False)
    results_df.to_csv(REPORTS_DIR / "baseline_model_comparison.csv", index=False)
    joblib.dump(fitted_pipelines, MODELS_DIR / "baseline_pipelines.joblib", compress=3)
    return results_df


if __name__ == "__main__":
    df_res = train_and_benchmark_baselines()
    print("\nBaseline Model Leaderboard:")
    print(df_res.to_string(index=False))
