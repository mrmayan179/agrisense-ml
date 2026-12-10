"""Systematic hyperparameter tuning with spatial GroupKFold (CSE431 Section 3D)."""

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.data_loader import PROJECT_ROOT
from src.preprocessing import build_feature_pipeline, get_engineered_feature_names, load_spatial_splits
from src.train_models import evaluate_predictions

REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"


def get_tuning_configs() -> list[tuple[str, object, dict]]:
    """Define 4 diverse models and parameter search spaces."""
    return [
        (
            "RandomForest",
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "clf__n_estimators": [120, 200, 280],
                "clf__max_depth": [12, 18, 24, None],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", 0.5],
            },
        ),
        (
            "LightGBM",
            LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1),
            {
                "clf__n_estimators": [120, 200, 280],
                "clf__learning_rate": [0.03, 0.06, 0.1],
                "clf__num_leaves": [20, 31, 45],
                "clf__subsample": [0.8, 1.0],
                "clf__colsample_bytree": [0.8, 1.0],
            },
        ),
        (
            "SVC_RBF",
            SVC(kernel="rbf", probability=True, random_state=42),
            {
                "clf__C": [0.5, 1.0, 3.0, 10.0],
                "clf__gamma": ["scale", 0.05, 0.1],
            },
        ),
        (
            "MLPClassifier",
            MLPClassifier(max_iter=350, early_stopping=True, random_state=42),
            {
                "clf__hidden_layer_sizes": [(64, 32), (128, 64, 32), (128, 64)],
                "clf__alpha": [1e-4, 1e-3, 1e-2],
                "clf__learning_rate_init": [5e-4, 1e-3, 3e-3],
            },
        ),
    ]


def plot_tuning_comparison(df_compare: pd.DataFrame) -> None:
    """Save grouped bar plot showing Before vs. After tuning Macro-F1 and Accuracy."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    x = np.arange(len(df_compare))
    width = 0.35

    ax.bar(x - width / 2, df_compare["before_accuracy_pct"], width, label="Before Tuning", color="#94a3b8")
    ax.bar(x + width / 2, df_compare["after_accuracy_pct"], width, label="After Tuning", color="#059669")

    for idx, row in df_compare.iterrows():
        ax.text(idx - width / 2, row["before_accuracy_pct"] + 0.5, f"{row['before_accuracy_pct']:.1f}%", ha="center", fontsize=8.5)
        ax.text(idx + width / 2, row["after_accuracy_pct"] + 0.5, f"{row['after_accuracy_pct']:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df_compare["model_name"])
    ax.set_ylim(0, 102)
    ax.set_ylabel("Holdout Test Accuracy (%)")
    ax.set_title("Hyperparameter Tuning Impact: Before vs. After (Spatial Holdout)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "tuning_before_after.png", dpi=300)
    plt.close()


def run_tuning() -> pd.DataFrame:
    """Tune 4 models via Spatial GroupKFold, compare Before vs. After, and save best pipeline."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_spatial_splits()
    cv = GroupKFold(n_splits=5)

    baseline_path = REPORTS_DIR / "baseline_model_comparison.csv"
    baseline_df = pd.read_csv(baseline_path) if baseline_path.exists() else pd.DataFrame()

    tuned_pipelines = {}
    compare_rows = []
    final_rows = []

    for name, base_est, param_dist in get_tuning_configs():
        pipe = Pipeline([
            ("prep", build_feature_pipeline()),
            ("clf", base_est),
        ])

        # Evaluate before tuning on Holdout for apples-to-apples comparison
        if not baseline_df.empty and name in baseline_df["model_name"].values:
            b_row = baseline_df.loc[baseline_df["model_name"] == name].iloc[0]
            before_acc = float(b_row["test_accuracy_pct"])
            before_f1 = float(b_row["test_macro_f1"])
            before_loss = float(b_row["test_log_loss"])
        else:
            pipe.fit(splits.X_train, splits.y_train)
            bp = pipe.predict(splits.X_test)
            bprob = pipe.predict_proba(splits.X_test)
            bm = evaluate_predictions(splits.y_test, bp, bprob)
            before_acc, before_f1, before_loss = bm["accuracy_pct"], bm["macro_f1"], bm["log_loss"]

        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=10,
            scoring="f1_macro",
            cv=cv,
            random_state=42,
            n_jobs=-1,
        )
        search.fit(splits.X_train, splits.y_train, groups=splits.train_groups)
        best_pipe = search.best_estimator_
        tuned_pipelines[name] = best_pipe

        val_m = evaluate_predictions(splits.y_val, best_pipe.predict(splits.X_val), best_pipe.predict_proba(splits.X_val))
        test_m = evaluate_predictions(splits.y_test, best_pipe.predict(splits.X_test), best_pipe.predict_proba(splits.X_test))

        compare_rows.append({
            "model_name": name,
            "before_accuracy_pct": before_acc,
            "after_accuracy_pct": test_m["accuracy_pct"],
            "accuracy_delta_pct": round(test_m["accuracy_pct"] - before_acc, 2),
            "before_macro_f1": before_f1,
            "after_macro_f1": test_m["macro_f1"],
            "before_log_loss": before_loss,
            "after_log_loss": test_m["log_loss"],
            "best_cv_macro_f1": round(float(search.best_score_), 4),
            "best_params": json.dumps(search.best_params_),
        })

        final_rows.append({
            "model_name": f"{name} (Tuned)",
            "val_accuracy_pct": val_m["accuracy_pct"],
            "val_macro_f1": val_m["macro_f1"],
            **{f"test_{k}": v for k, v in test_m.items()},
        })
        print(
            f"[Tuned {name:<14}] Before Acc={before_acc:.2f}% -> After Acc={test_m['accuracy_pct']:.2f}% | "
            f"Macro-F1: {before_f1:.4f} -> {test_m['macro_f1']:.4f}"
        )

    # Also build a Tuned Soft-Voting Ensemble combining the top 3 diverse tuned estimators
    voting_est = VotingClassifier(
        estimators=[
            ("rf", tuned_pipelines["RandomForest"].named_steps["clf"]),
            ("lgb", tuned_pipelines["LightGBM"].named_steps["clf"]),
            ("svc", tuned_pipelines["SVC_RBF"].named_steps["clf"]),
        ],
        voting="soft",
        n_jobs=-1,
    )
    voting_pipe = Pipeline([("prep", build_feature_pipeline()), ("clf", voting_est)])
    voting_pipe.fit(splits.X_train, splits.y_train)
    tuned_pipelines["VotingEnsemble"] = voting_pipe

    v_val = evaluate_predictions(splits.y_val, voting_pipe.predict(splits.X_val), voting_pipe.predict_proba(splits.X_val))
    v_test = evaluate_predictions(splits.y_test, voting_pipe.predict(splits.X_test), voting_pipe.predict_proba(splits.X_test))
    final_rows.append({
        "model_name": "VotingEnsemble (RF+LGBM+SVC)",
        "val_accuracy_pct": v_val["accuracy_pct"],
        "val_macro_f1": v_val["macro_f1"],
        **{f"test_{k}": v for k, v in v_test.items()},
    })

    df_compare = pd.DataFrame(compare_rows)
    df_compare.to_csv(REPORTS_DIR / "tuning_before_after.csv", index=False)
    plot_tuning_comparison(df_compare)

    df_final = pd.DataFrame(final_rows).sort_values(by="val_macro_f1", ascending=False).reset_index(drop=True)
    df_final.to_csv(REPORTS_DIR / "tuned_model_leaderboard.csv", index=False)

    # Select winning model strictly by Validation Block Macro-F1
    winner_label = df_final.iloc[0]["model_name"]
    winner_key = "VotingEnsemble" if winner_label.startswith("VotingEnsemble") else winner_label.replace(" (Tuned)", "")
    best_model = tuned_pipelines[winner_key]

    joblib.dump(best_model, MODELS_DIR / "best_pipeline.joblib", compress=3)
    joblib.dump(tuned_pipelines, MODELS_DIR / "tuned_pipelines.joblib", compress=3)

    metadata = {
        "selected_model": winner_label,
        "selected_key": winner_key,
        "feature_names_engineered": get_engineered_feature_names(),
        "val_accuracy_pct": float(df_final.iloc[0]["val_accuracy_pct"]),
        "val_macro_f1": float(df_final.iloc[0]["val_macro_f1"]),
        "test_accuracy_pct": float(df_final.iloc[0]["test_accuracy_pct"]),
        "test_balanced_acc_pct": float(df_final.iloc[0]["test_balanced_acc_pct"]),
        "test_macro_f1": float(df_final.iloc[0]["test_macro_f1"]),
        "test_roc_auc": float(df_final.iloc[0]["test_roc_auc_ovr"]),
        "test_log_loss": float(df_final.iloc[0]["test_log_loss"]),
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSelected best pipeline on Validation Block: {winner_label} (Holdout Acc={metadata['test_accuracy_pct']:.2f}%)")
    return df_compare


if __name__ == "__main__":
    run_tuning()
