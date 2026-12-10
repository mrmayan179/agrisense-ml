"""Final evaluation, Pure vs. Mixed stratification, Permutation Importance, and SHAP explainability."""

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.data_loader import CLASS_NAMES, PROJECT_ROOT
from src.preprocessing import get_engineered_feature_names, load_spatial_splits

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"


def plot_confusion_matrix(y_true, y_pred, model_label: str) -> None:
    """Save 300 DPI normalized confusion matrix heatmap."""
    labels = [CLASS_NAMES[i] for i in range(4)]
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    plt.figure(figsize=(7.5, 6), dpi=300)
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Greens", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix — {model_label}\n(Spatial Holdout Test Set)")
    plt.ylabel("True Class (ESA WorldCover)")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=300)
    plt.close()


def plot_multiclass_roc(y_true, y_prob, model_label: str) -> None:
    """Save one-vs-rest ROC curves for all 4 land-cover classes."""
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    plt.figure(figsize=(7.5, 5.5), dpi=300)
    colors = ["#059669", "#0ea5e9", "#2563eb", "#d97706"]

    for idx in range(4):
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_prob[:, idx])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[idx], lw=2, label=f"{CLASS_NAMES[idx]} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Multi-Class ROC Curves — {model_label}")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "roc_curves.png", dpi=300)
    plt.close()


def compute_shap_values_unified(pipeline, X_train_raw: pd.DataFrame, X_explain_raw: pd.DataFrame):
    """Compute SHAP values cleanly for either tree-based or general pipelines."""
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    feature_names = get_engineered_feature_names()

    X_train_t = prep.transform(X_train_raw)
    X_explain_t = prep.transform(X_explain_raw)

    # Use fast TreeExplainer when estimator is a single tree/forest/GBM
    clf_name = type(clf).__name__
    if clf_name in {"RandomForestClassifier", "ExtraTreesClassifier", "LGBMClassifier", "XGBClassifier", "DecisionTreeClassifier"}:
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(X_explain_t)
        expected = explainer.expected_value
    else:
        bg = shap.kmeans(X_train_t, 30)
        explainer = shap.KernelExplainer(clf.predict_proba, bg)
        raw_vals = explainer.shap_values(X_explain_t, nsamples=120)
        expected = explainer.expected_value

    # Normalize output across SHAP versions into shape (n_samples, n_features, n_classes)
    if isinstance(raw_vals, list):
        shap_arr = np.stack(raw_vals, axis=-1)
    else:
        shap_arr = np.asarray(raw_vals)

    return shap_arr, np.asarray(expected), pd.DataFrame(X_explain_t, columns=feature_names), X_train_t


def save_shap_plots(shap_arr: np.ndarray, expected: np.ndarray, X_explain_df: pd.DataFrame, y_explain: np.ndarray) -> None:
    """Save global beeswarm, global importance bar, and local cropland waterfall plots."""
    # Class 0 = Cropland (primary agricultural target)
    crop_shap = shap_arr[:, :, 0]
    crop_base = float(expected[0]) if np.ndim(expected) > 0 else float(expected)

    plt.figure(figsize=(9, 6), dpi=300)
    shap.summary_plot(crop_shap, X_explain_df, show=False, max_display=14)
    plt.title("SHAP Global Summary (Class: Cropland)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_summary_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Mean |SHAP| across all 4 classes
    mean_abs = np.mean(np.abs(shap_arr), axis=(0, 2))
    imp_df = pd.DataFrame({"feature": X_explain_df.columns, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=True)

    plt.figure(figsize=(8.5, 6.5), dpi=300)
    plt.barh(imp_df["feature"], imp_df["mean_abs_shap"], color="#059669")
    plt.xlabel("Mean |SHAP Value| (Average Impact Across All Classes)")
    plt.title("Global Feature Importance via SHAP")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_feature_importance_bar.png", dpi=300)
    plt.close()

    # Local waterfall for a sample Cropland pixel
    crop_indices = np.where(y_explain == 0)[0]
    sample_idx = int(crop_indices[0]) if len(crop_indices) > 0 else 0
    exp = shap.Explanation(
        values=crop_shap[sample_idx],
        base_values=crop_base,
        data=X_explain_df.iloc[sample_idx].to_numpy(),
        feature_names=list(X_explain_df.columns),
    )
    plt.figure(figsize=(9, 5.5), dpi=300)
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.title("Local SHAP Explanation — Sample High Barind Cropland Pixel")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_local_waterfall.png", dpi=300, bbox_inches="tight")
    plt.close()


def run_evaluation_and_explainability() -> dict:
    """Evaluate best pipeline on Holdout and generate Permutation + SHAP outputs."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_spatial_splits()
    best_pipe = joblib.load(MODELS_DIR / "best_pipeline.joblib")
    meta_info = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    model_label = meta_info["selected_model"]

    y_pred = best_pipe.predict(splits.X_test)
    y_prob = best_pipe.predict_proba(splits.X_test)

    plot_confusion_matrix(splits.y_test, y_pred, model_label)
    plot_multiclass_roc(splits.y_test, y_prob, model_label)

    # Pure vs Mixed stratification report
    is_pure = splits.meta_test["is_pure"].astype(bool).to_numpy()
    strat_summary = {
        "overall_holdout_acc_pct": round(accuracy_score(splits.y_test, y_pred) * 100, 2),
        "pure_interior_n": int(is_pure.sum()),
        "pure_interior_acc_pct": round(accuracy_score(splits.y_test[is_pure], y_pred[is_pure]) * 100, 2),
        "mixed_boundary_n": int((~is_pure).sum()),
        "mixed_boundary_acc_pct": round(accuracy_score(splits.y_test[~is_pure], y_pred[~is_pure]) * 100, 2),
    }

    cls_rep = classification_report(
        splits.y_test,
        y_pred,
        target_names=[CLASS_NAMES[i] for i in range(4)],
        output_dict=True,
    )
    pd.DataFrame(cls_rep).T.to_csv(REPORTS_DIR / "per_class_metrics.csv")

    # Permutation Importance on raw input features
    perm = permutation_importance(best_pipe, splits.X_test, splits.y_test, n_repeats=10, random_state=42, n_jobs=-1)
    perm_df = pd.DataFrame({
        "feature": list(splits.X_test.columns),
        "importance_mean": np.round(perm.importances_mean, 5),
        "importance_std": np.round(perm.importances_std, 5),
    }).sort_values("importance_mean", ascending=False)
    perm_df.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)

    # SHAP on representative 200 holdout samples for crisp & fast plotting
    sample_n = min(200, len(splits.X_test))
    X_explain = splits.X_test.iloc[:sample_n].copy()
    y_explain = splits.y_test.iloc[:sample_n].to_numpy()

    shap_arr, expected, X_explain_df, X_train_t = compute_shap_values_unified(best_pipe, splits.X_train, X_explain)
    save_shap_plots(shap_arr, expected, X_explain_df, y_explain)

    # Save compact background matrix (40 k-means summary rows) for real-time Streamlit SHAP
    bg_kmeans = shap.kmeans(X_train_t, 40).data
    joblib.dump(bg_kmeans, MODELS_DIR / "shap_background.joblib", compress=3)

    (REPORTS_DIR / "evaluation_summary.json").write_text(json.dumps(strat_summary, indent=2), encoding="utf-8")
    print("Evaluation & SHAP complete:", json.dumps(strat_summary, indent=2))
    return strat_summary


if __name__ == "__main__":
    run_evaluation_and_explainability()
