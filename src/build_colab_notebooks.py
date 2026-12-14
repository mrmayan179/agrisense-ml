"""Generate and locally execute 4 self-contained Google Colab notebooks (.ipynb) for CSE431 Group 02.

Notebooks created under notebooks/:
  1. 01_AgriSense_ML_EDA.ipynb
  2. 02_AgriSense_ML_Preprocessing.ipynb
  3. 03_AgriSense_ML_Model_Training.ipynb
  4. 04_AgriSense_ML_Tuning_Explainability.ipynb

Each notebook loads data from the public repository URL when run in Google Colab
(or from ../data/raw/barind_sentinel2_features.csv locally) and stores executed
outputs and inline PNG figures directly inside the .ipynb file.
"""

import base64
import contextlib
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"

DATA_URL = (
    "https://raw.githubusercontent.com/mrmayan179/agrisense-ml/main/"
    "data/raw/barind_sentinel2_features.csv"
)

HEADER_MD = """**Project:** AgriSense ML — Explainable ML Decision-Support for Smart Agriculture (High Barind Tract, AEZ-26)  
**Course:** CSE431 Machine Learning · Fall 2026 · Section `65_I` · Daffodil International University  
**Group 02:** Mynuddin Ahmed (`232-15-179`) · Tanvir Kabir (`232-15-753`) · Rifah Sunjidah Remu (`232-15-130`) · Sabbir Raihan (`232-15-382`) · Md Nazmus Sakib (`232-15-777`)  
**Live App:** https://agrisense-ml.streamlit.app · **GitHub:** https://github.com/mrmayan179/agrisense-ml"""


SHARED_LOAD_CODE = f"""from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_URL = "{DATA_URL}"
LOCAL_CANDIDATES = [
    Path("data/raw/barind_sentinel2_features.csv"),
    Path("../data/raw/barind_sentinel2_features.csv"),
]

local_hit = next((p for p in LOCAL_CANDIDATES if p.exists()), None)
if local_hit is not None:
    df = pd.read_csv(local_hit)
    print(f"Loaded local dataset: {{local_hit}} -> {{df.shape}}")
else:
    df = pd.read_csv(DATA_URL)
    print(f"Loaded dataset from GitHub -> {{df.shape}}")

CLASS_NAMES = {{0: "Cropland", 1: "Tree_Cover", 2: "Permanent_Water", 3: "Built_Up"}}
FEATURE_COLUMNS = [
    "Blue_B02", "Green_B03", "Red_B04", "NIR_B08", "SWIR1_B11",
    "NDVI_Rabi", "NDWI_McFeeters", "NDMI_Moisture", "EVI_Rabi",
    "Delta_NDVI_Kharif_Rabi", "NDVI_Seasonal_Min", "NDVI_Seasonal_Max",
    "NDVI_Seasonal_Amplitude", "NDMI_Seasonal_Mean", "EVI_Temporal_Change",
    "NDBI_Rabi", "BSI_Rabi", "MNDWI_Rabi",
    "NDVI_Seasonal_Std", "NDWI_Seasonal_Max", "NDMI_Seasonal_Min",
]
META_COLUMNS = ["row", "col", "is_pure"]
"""


def _colab_badge(nb_name: str) -> str:
    url = f"https://colab.research.google.com/github/mrmayan179/agrisense-ml/blob/main/notebooks/{nb_name}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def _execute_notebook(cells: list[dict], out_path: Path) -> None:
    """Execute all code cells in an isolated namespace, capturing stdout and PNG figures."""
    ns: dict = {"__name__": "__main__"}
    exec_num = 1
    captured_figs: list[str] = []

    def _capture_show(*args, **kwargs):
        for fnum in plt.get_fignums():
            fig = plt.figure(fnum)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=115, bbox_inches="tight", facecolor="#FFFFFF")
            captured_figs.append(base64.b64encode(buf.getvalue()).decode("ascii"))
            plt.close(fig)

    orig_show = plt.show
    plt.show = _capture_show
    try:
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            stdout_buf = io.StringIO()
            captured_figs = []
            with contextlib.redirect_stdout(stdout_buf):
                exec(compile(code, f"{out_path.name}#cell{exec_num}", "exec"), ns)
            _capture_show()
            outputs = []
            txt = stdout_buf.getvalue()
            if txt:
                outputs.append({
                    "output_type": "stream",
                    "name": "stdout",
                    "text": [line + "\n" for line in txt.splitlines()],
                })
            for b64_png in captured_figs:
                outputs.append({
                    "output_type": "display_data",
                    "data": {
                        "image/png": b64_png,
                        "text/plain": ["<Figure>"],
                    },
                    "metadata": {},
                })
            cell["execution_count"] = exec_num
            cell["outputs"] = outputs
            exec_num += 1
    finally:
        plt.show = orig_show

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"EXECUTED & SAVED: {out_path.name} ({out_path.stat().st_size:,} bytes, {exec_num - 1} code cells)")


def build_nb1_eda() -> None:
    name = "01_AgriSense_ML_EDA.ipynb"
    cells = [
        _md_cell(f"# 01 · AgriSense ML — Dataset & Exploratory Data Analysis (EDA)\n{_colab_badge(name)}\n\n{HEADER_MD}"),
        _md_cell("## 1. Load Real-World Sentinel-2 L2A & ESA WorldCover Dataset\nLoads 6,000 labeled 10m pixels for Godagari Upazila (High Barind Tract, AEZ-26)."),
        _code_cell(SHARED_LOAD_CODE),
        _md_cell("## 2. Data Quality, Missing Values, Duplicates & Class Balance"),
        _code_cell("""X = df[FEATURE_COLUMNS].copy()
y = df["y_true"].astype(int).copy()
meta = df[META_COLUMNS].copy()

print("Feature matrix:", X.shape)
print("Total missing values in features:", int(X.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
print("Pure interior pixels:", int(meta["is_pure"].sum()), "| Mixed boundary pixels:", int((~meta["is_pure"].astype(bool)).sum()))
print("\\nClass Distribution:")
for k, cnt in y.value_counts().sort_index().items():
    print(f"  {k} ({CLASS_NAMES[k]:15s}): {cnt:4d} ({cnt/len(y)*100:.1f}%)")
print("\\nFirst 5 feature rows:")
print(X.iloc[:5, :6].round(4).to_string())"""),
        _md_cell("## 3. Class Distribution (Pure Interior vs. Mixed Boundary Pixels)"),
        _code_cell("""plot_df = pd.DataFrame({"Class": y.map(CLASS_NAMES), "Pixel Type": np.where(meta["is_pure"].astype(bool), "Pure Interior", "Mixed Boundary")})
ct = pd.crosstab(plot_df["Class"], plot_df["Pixel Type"]).reindex(["Cropland", "Tree_Cover", "Permanent_Water", "Built_Up"])

fig, ax = plt.subplots(figsize=(7.6, 4.2))
ct.plot(kind="bar", stacked=True, color=["#f59e0b", "#059669"], ax=ax, width=0.62)
ax.set_title("Land-Cover Class Distribution (Pure vs. Mixed Pixels)", fontweight="bold")
ax.set_ylabel("Pixel Count")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", linestyle="--", alpha=0.45)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()"""),
        _md_cell("## 4. IQR Outlier Audit & Standardized Feature Distributions"),
        _code_cell("""q1 = X.quantile(0.25)
q3 = X.quantile(0.75)
iqr = q3 - q1
outlier_counts = ((X < (q1 - 1.5 * iqr)) | (X > (q3 + 1.5 * iqr))).sum()
print("Top 8 features with IQR extreme values (genuine physical water/roof extremes):")
print(outlier_counts.sort_values(ascending=False).head(8).to_string())

sample_cols = ["Blue_B02", "Red_B04", "NIR_B08", "SWIR1_B11", "NDVI_Rabi", "NDWI_McFeeters", "NDMI_Moisture", "NDBI_Rabi", "BSI_Rabi", "NDVI_Seasonal_Amplitude"]
z_df = (X[sample_cols] - X[sample_cols].mean()) / (X[sample_cols].std() + 1e-9)

fig, ax = plt.subplots(figsize=(8.6, 4.5))
ax.boxplot([z_df[c].to_numpy() for c in sample_cols], vert=False, patch_artist=True,
           boxprops=dict(facecolor="#a7f3d0", color="#065f46"), medianprops=dict(color="#022c22", linewidth=1.6))
ax.set_yticklabels(sample_cols)
ax.set_title("Standardized Feature Distributions & Physical Extremes (Key Sentinel-2 Features)", fontweight="bold")
ax.set_xlabel("Z-Score Standardized Value")
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()"""),
        _md_cell("## 5. 21×21 Feature Correlation Matrix"),
        _code_cell("""corr = X.corr()
fig, ax = plt.subplots(figsize=(9.5, 7.6))
im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURE_COLUMNS)))
ax.set_yticks(range(len(FEATURE_COLUMNS)))
ax.set_xticklabels(FEATURE_COLUMNS, rotation=90, fontsize=7.5)
ax.set_yticklabels(FEATURE_COLUMNS, fontsize=7.5)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Feature Correlation Matrix (21 Sentinel-2 Multi-Temporal Features)", fontweight="bold")
plt.tight_layout()
plt.show()"""),
        _md_cell("## 6. Geographic Spatial Overview (Godagari Raster Coordinates)"),
        _code_cell("""fig, ax = plt.subplots(figsize=(7.6, 5.2))
colors = {0: "#059669", 1: "#0d9488", 2: "#2563eb", 3: "#d97706"}
for cid, cname in CLASS_NAMES.items():
    mask = y == cid
    ax.scatter(meta.loc[mask, "col"], meta.loc[mask, "row"], s=9, alpha=0.72, color=colors[cid], label=cname)
ax.invert_yaxis()
ax.set_title("Spatial Distribution of 6,000 Labeled Pixels (Godagari Upazila)", fontweight="bold")
ax.set_xlabel("Raster Column (X)")
ax.set_ylabel("Raster Row (Y)")
ax.legend(markerscale=2.0, frameon=True)
plt.tight_layout()
plt.show()"""),
    ]
    _execute_notebook(cells, NB_DIR / name)


def build_nb2_preprocessing() -> None:
    name = "02_AgriSense_ML_Preprocessing.ipynb"
    cells = [
        _md_cell(f"# 02 · AgriSense ML — Preprocessing, Feature Engineering & Spatial Split\n{_colab_badge(name)}\n\n{HEADER_MD}"),
        _md_cell("## 1. Load Raw Dataset & Strip Leakage Columns\nMetadata (`row`, `col`, `is_pure`), IDs (`sample_idx`), targets (`y_true`), and prior prediction columns are strictly excluded from `X`."),
        _code_cell(SHARED_LOAD_CODE + """
FORBIDDEN = ["sample_idx", "row", "col", "is_pure", "y_true", "pred_full_21feat_250t", "pred_full_15feat_180t"]
X = df[FEATURE_COLUMNS].copy()
y = df["y_true"].astype(int).copy()
meta = df[META_COLUMNS].copy()

assert not any(c in X.columns for c in FORBIDDEN), "Leakage column detected!"
print("Verified ZERO leakage columns in X. Shape:", X.shape)"""),
        _md_cell("## 2. Leakage-Free Spatial Block Splitting (North → Central → South)\nRandom pixel splitting leaks spatially adjacent 10m pixels across train and test. We partition strictly along the latitudinal `row` coordinate (`p60`, `p80`) and build 5 spatial CV groups."),
        _code_cell("""rows = meta["row"].to_numpy()
p60, p80 = np.percentile(rows, 60), np.percentile(rows, 80)

train_mask = rows < p60
val_mask = (rows >= p60) & (rows < p80)
test_mask = rows >= p80

X_train, y_train = X.loc[train_mask].reset_index(drop=True), y.loc[train_mask].reset_index(drop=True)
X_val, y_val = X.loc[val_mask].reset_index(drop=True), y.loc[val_mask].reset_index(drop=True)
X_test, y_test = X.loc[test_mask].reset_index(drop=True), y.loc[test_mask].reset_index(drop=True)
meta_train, meta_val, meta_test = meta.loc[train_mask], meta.loc[val_mask], meta.loc[test_mask]
train_groups = pd.qcut(pd.Series(rows[train_mask]), q=5, labels=False, duplicates="drop").to_numpy()

assert meta_train["row"].max() < meta_val["row"].min()
assert meta_val["row"].max() < meta_test["row"].min()
print(f"Train (North 60%):   {len(X_train)} rows | max row = {meta_train['row'].max()}")
print(f"Val   (Central 20%): {len(X_val)} rows | rows = [{meta_val['row'].min()}, {meta_val['row'].max()}]")
print(f"Test  (South 20%):   {len(X_test)} rows | min row = {meta_test['row'].min()}")
print("Zero row overlap verified! CV spatial groups:", np.unique(train_groups))

fig, ax = plt.subplots(figsize=(7.2, 5.0))
ax.scatter(meta_train["col"], meta_train["row"], s=9, alpha=0.65, color="#059669", label=f"Train North ({len(X_train)})")
ax.scatter(meta_val["col"], meta_val["row"], s=9, alpha=0.72, color="#0284c7", label=f"Val Central ({len(X_val)})")
ax.scatter(meta_test["col"], meta_test["row"], s=9, alpha=0.72, color="#d97706", label=f"Holdout South ({len(X_test)})")
ax.invert_yaxis()
ax.set_title("Leakage-Free Spatial Block Split (Godagari Upazila)", fontweight="bold")
ax.set_xlabel("Raster Column (X)")
ax.set_ylabel("Raster Row (Y)")
ax.legend(markerscale=2.0)
plt.tight_layout()
plt.show()"""),
        _md_cell("## 3. Biophysical Feature Engineering (21 → 23) & sklearn `Pipeline`\nAdds two row-wise ratios inside a custom `TransformerMixin`, followed by `SimpleImputer(strategy='median')` and `RobustScaler()` fitted strictly on `X_train`."),
        _code_cell("""from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

class AgroSpectralFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, base_features=None):
        self.base_features = base_features or list(FEATURE_COLUMNS)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=self.base_features).copy()
        frame["NIR_Red_Ratio"] = frame["NIR_B08"] / (frame["Red_B04"].abs() + 1e-4)
        frame["SWIR_NIR_Stress_Ratio"] = frame["SWIR1_B11"] / (frame["NIR_B08"].abs() + 1e-4)
        return frame.to_numpy(dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else list(self.base_features)
        return np.array(base + ["NIR_Red_Ratio", "SWIR_NIR_Stress_Ratio"], dtype=object)

prep_pipeline = Pipeline([
    ("engineer", AgroSpectralFeatureEngineer()),
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler()),
])

X_train_t = prep_pipeline.fit_transform(X_train)
X_val_t = prep_pipeline.transform(X_val)
X_test_t = prep_pipeline.transform(X_test)
eng_names = list(AgroSpectralFeatureEngineer().get_feature_names_out())

assert X_train_t.shape[1] == X_val_t.shape[1] == X_test_t.shape[1] == 23
assert np.all(np.isfinite(X_train_t)) and np.all(np.isfinite(X_val_t)) and np.all(np.isfinite(X_test_t))
print("Engineered feature count:", len(eng_names))
print("New engineered ratios:", eng_names[-2:])
print("Transformed shapes -> Train:", X_train_t.shape, "| Val:", X_val_t.shape, "| Test:", X_test_t.shape)
print("All transformed values finite: True")"""),
    ]
    _execute_notebook(cells, NB_DIR / name)


def build_nb3_models() -> None:
    name = "03_AgriSense_ML_Model_Training.ipynb"
    cells = [
        _md_cell(f"# 03 · AgriSense ML — 9 Models Across 6+ Algorithm Families\n{_colab_badge(name)}\n\n{HEADER_MD}"),
        _md_cell("## 1. Install Dependencies (Colab) & Prepare Spatial Splits"),
        _code_cell("""# Uncomment if running in a fresh Colab runtime missing LightGBM or XGBoost:
# !pip -q install lightgbm xgboost scikit-learn matplotlib pandas numpy
""" + SHARED_LOAD_CODE + """
import time
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score, roc_curve, auc
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

class AgroSpectralFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        f = pd.DataFrame(X, columns=FEATURE_COLUMNS).copy()
        f["NIR_Red_Ratio"] = f["NIR_B08"] / (f["Red_B04"].abs() + 1e-4)
        f["SWIR_NIR_Stress_Ratio"] = f["SWIR1_B11"] / (f["NIR_B08"].abs() + 1e-4)
        return f.to_numpy(dtype=np.float64)

def make_prep():
    return Pipeline([("engineer", AgroSpectralFeatureEngineer()), ("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())])

X, y, meta = df[FEATURE_COLUMNS].copy(), df["y_true"].astype(int).copy(), df[META_COLUMNS].copy()
rows = meta["row"].to_numpy()
p60, p80 = np.percentile(rows, 60), np.percentile(rows, 80)
tr, va, te = rows < p60, (rows >= p60) & (rows < p80), rows >= p80
X_train, y_train = X.loc[tr].reset_index(drop=True), y.loc[tr].reset_index(drop=True)
X_val, y_val = X.loc[va].reset_index(drop=True), y.loc[va].reset_index(drop=True)
X_test, y_test = X.loc[te].reset_index(drop=True), y.loc[te].reset_index(drop=True)
print(f"Spatial Splits Ready -> Train: {len(X_train)}, Val: {len(X_val)}, Holdout Test: {len(X_test)}")"""),
        _md_cell("## 2. Train & Compare All 9 Models (Exceeds CSE431 ≥8 Models / ≥5 Families)"),
        _code_cell("""models = [
    ("LogisticRegression", "Linear / Generalized Linear", LogisticRegression(max_iter=1000, random_state=42)),
    ("KNeighborsClassifier", "Distance-Based", KNeighborsClassifier(n_neighbors=7, weights="distance")),
    ("SVC_RBF", "Kernel / Margin-Based", SVC(kernel="rbf", probability=True, random_state=42)),
    ("DecisionTree", "Single Decision Tree", DecisionTreeClassifier(max_depth=12, random_state=42)),
    ("RandomForest", "Bagging Ensemble", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
    ("ExtraTrees", "Bagging Ensemble", ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
    ("LightGBM", "Boosting Ensemble", LGBMClassifier(n_estimators=150, random_state=42, n_jobs=-1, verbose=-1)),
    ("XGBoost", "Boosting Ensemble", XGBClassifier(n_estimators=150, random_state=42, n_jobs=-1, eval_metric="mlogloss")),
    ("MLPClassifier", "Neural Network", MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=300, early_stopping=True, random_state=42)),
]

records = []
fitted_pipes = {}
for name, family, clf in models:
    pipe = Pipeline([("prep", make_prep()), ("clf", clf)])
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_sec = round(time.perf_counter() - t0, 2)
    vp = pipe.predict(X_val)
    tp = pipe.predict(X_test)
    tprob = pipe.predict_proba(X_test)
    fitted_pipes[name] = pipe
    records.append({
        "model_name": name,
        "algorithm_family": family,
        "val_acc_%": round(accuracy_score(y_val, vp) * 100, 2),
        "val_macro_f1": round(f1_score(y_val, vp, average="macro"), 4),
        "test_acc_%": round(accuracy_score(y_test, tp) * 100, 2),
        "bal_acc_%": round(balanced_accuracy_score(y_test, tp) * 100, 2),
        "macro_f1": round(f1_score(y_test, tp, average="macro"), 4),
        "roc_auc": round(roc_auc_score(y_test, tprob, multi_class="ovr", average="macro"), 4),
        "log_loss": round(log_loss(y_test, tprob), 4),
        "fit_sec": fit_sec,
    })

res_df = pd.DataFrame(records).sort_values("test_acc_%", ascending=False).reset_index(drop=True)
print(res_df.to_string(index=False))"""),
        _md_cell("## 3. 9-Model Leaderboard Chart"),
        _code_cell("""ordered = res_df.sort_values("test_acc_%", ascending=True)
fig, ax = plt.subplots(figsize=(8.4, 4.8))
bars = ax.barh(ordered["model_name"], ordered["test_acc_%"], color="#059669", height=0.62)
ax.set_xlim(82, 95.5)
ax.set_xlabel("Spatial Holdout Accuracy (%)")
ax.set_title("9-Model Baseline Benchmark Across 6+ Algorithm Families", fontweight="bold")
ax.grid(axis="x", linestyle="--", alpha=0.45)
ax.set_axisbelow(True)
for b, v in zip(bars, ordered["test_acc_%"]):
    ax.text(v + 0.15, b.get_y() + b.get_height()/2, f"{v:.2f}%", va="center", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.show()"""),
        _md_cell("## 4. Confusion Matrix & Multi-Class ROC Curves (Top Model: RandomForest)"),
        _code_cell("""best_name = res_df.iloc[0]["model_name"]
best_pipe = fitted_pipes[best_name]
y_pred = best_pipe.predict(X_test)
y_prob = best_pipe.predict_proba(X_test)
labels = [CLASS_NAMES[i] for i in range(4)]

cm = confusion_matrix(y_test, y_pred)
cm_norm = cm / cm.sum(axis=1, keepdims=True) * 100
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))

ax1.imshow(cm_norm, cmap="Greens", vmin=0, vmax=100)
ax1.set_xticks(range(4)); ax1.set_yticks(range(4))
ax1.set_xticklabels(labels, rotation=20, fontsize=8.5)
ax1.set_yticklabels(labels, fontsize=8.5)
for i in range(4):
    for j in range(4):
        txt_col = "white" if cm_norm[i, j] > 55 else "#062317"
        ax1.text(j, i, f"{cm[i,j]}\\n({cm_norm[i,j]:.1f}%)", ha="center", va="center", color=txt_col, fontsize=8.2, fontweight="bold")
ax1.set_title(f"Confusion Matrix — {best_name}", fontweight="bold")
ax1.set_ylabel("True Class"); ax1.set_xlabel("Predicted Class")

y_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
for idx, col in enumerate(["#059669", "#0d9488", "#2563eb", "#d97706"]):
    fpr, tpr, _ = roc_curve(y_bin[:, idx], y_prob[:, idx])
    ax2.plot(fpr, tpr, color=col, linewidth=2.2, label=f"{CLASS_NAMES[idx]} (AUC={auc(fpr, tpr):.3f})")
ax2.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1.2)
ax2.set_title(f"Multi-Class ROC Curves — {best_name}", fontweight="bold")
ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
ax2.legend(fontsize=8.5, loc="lower right")
ax2.grid(alpha=0.35)
plt.tight_layout()
plt.show()"""),
    ]
    _execute_notebook(cells, NB_DIR / name)


def build_nb4_tuning_shap() -> None:
    name = "04_AgriSense_ML_Tuning_Explainability.ipynb"
    cells = [
        _md_cell(f"# 04 · AgriSense ML — Hyperparameter Tuning, Validation & SHAP\n{_colab_badge(name)}\n\n{HEADER_MD}"),
        _md_cell("## 1. Setup & Spatial GroupKFold Splits"),
        _code_cell("""# Uncomment if running in a fresh Colab runtime missing LightGBM or SHAP:
# !pip -q install lightgbm shap scikit-learn matplotlib pandas numpy
""" + SHARED_LOAD_CODE + """
import shap
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

class AgroSpectralFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        f = pd.DataFrame(X, columns=FEATURE_COLUMNS).copy()
        f["NIR_Red_Ratio"] = f["NIR_B08"] / (f["Red_B04"].abs() + 1e-4)
        f["SWIR_NIR_Stress_Ratio"] = f["SWIR1_B11"] / (f["NIR_B08"].abs() + 1e-4)
        return f.to_numpy(dtype=np.float64)

ENG_NAMES = FEATURE_COLUMNS + ["NIR_Red_Ratio", "SWIR_NIR_Stress_Ratio"]

def make_prep():
    return Pipeline([("engineer", AgroSpectralFeatureEngineer()), ("imputer", SimpleImputer(strategy="median")), ("scaler", RobustScaler())])

X, y, meta = df[FEATURE_COLUMNS].copy(), df["y_true"].astype(int).copy(), df[META_COLUMNS].copy()
rows = meta["row"].to_numpy()
p60, p80 = np.percentile(rows, 60), np.percentile(rows, 80)
tr, va, te = rows < p60, (rows >= p60) & (rows < p80), rows >= p80
X_train, y_train = X.loc[tr].reset_index(drop=True), y.loc[tr].reset_index(drop=True)
X_val, y_val = X.loc[va].reset_index(drop=True), y.loc[va].reset_index(drop=True)
X_test, y_test = X.loc[te].reset_index(drop=True), y.loc[te].reset_index(drop=True)
meta_test = meta.loc[te].reset_index(drop=True)
train_groups = pd.qcut(pd.Series(rows[tr]), q=5, labels=False, duplicates="drop").to_numpy()
cv = GroupKFold(n_splits=5)
print("5-Fold Spatial GroupKFold Ready -> Train:", len(X_train), "| Val:", len(X_val), "| Test:", len(X_test))"""),
        _md_cell("## 2. Before vs. After Tuning (4 Diverse Models)"),
        _code_cell("""configs = [
    ("RandomForest", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
     {"clf__n_estimators": [120, 200], "clf__max_depth": [18, None], "clf__min_samples_leaf": [1, 2], "clf__max_features": ["sqrt"]}),
    ("LightGBM", LGBMClassifier(n_estimators=150, random_state=42, n_jobs=-1, verbose=-1),
     {"clf__n_estimators": [120, 200], "clf__learning_rate": [0.06, 0.1], "clf__num_leaves": [31, 45]}),
    ("SVC_RBF", SVC(kernel="rbf", probability=True, random_state=42),
     {"clf__C": [1.0, 3.0, 10.0], "clf__gamma": ["scale", 0.05]}),
    ("MLPClassifier", MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=350, early_stopping=True, random_state=42),
     {"clf__hidden_layer_sizes": [(64, 32), (128, 64)], "clf__alpha": [0.0001, 0.001], "clf__learning_rate_init": [0.001, 0.003]}),
]

rows_cmp = []
tuned_pipes = {}
for mname, base_clf, grid in configs:
    base_pipe = Pipeline([("prep", make_prep()), ("clf", base_clf)]).fit(X_train, y_train)
    b_acc = accuracy_score(y_test, base_pipe.predict(X_test)) * 100
    b_ll = log_loss(y_test, base_pipe.predict_proba(X_test))

    search = RandomizedSearchCV(
        Pipeline([("prep", make_prep()), ("clf", base_clf)]),
        param_distributions=grid, n_iter=4, scoring="f1_macro", cv=cv, random_state=42, n_jobs=1,
    )
    search.fit(X_train, y_train, groups=train_groups)
    best = search.best_estimator_
    tuned_pipes[mname] = best
    a_acc = accuracy_score(y_test, best.predict(X_test)) * 100
    a_f1 = f1_score(y_test, best.predict(X_test), average="macro")
    a_ll = log_loss(y_test, best.predict_proba(X_test))
    rows_cmp.append({"model": mname, "before_acc_%": round(b_acc, 2), "after_acc_%": round(a_acc, 2),
                     "delta_%": round(a_acc - b_acc, 2), "after_macro_f1": round(a_f1, 4),
                     "log_loss_delta": round(a_ll - b_ll, 4), "best_params": search.best_params_})

tune_df = pd.DataFrame(rows_cmp)
print(tune_df[["model", "before_acc_%", "after_acc_%", "delta_%", "after_macro_f1", "log_loss_delta"]].to_string(index=False))

x = np.arange(len(tune_df))
fig, ax = plt.subplots(figsize=(8.0, 4.2))
ax.bar(x - 0.18, tune_df["before_acc_%"], width=0.35, color="#94a3b8", label="Before Tuning")
ax.bar(x + 0.18, tune_df["after_acc_%"], width=0.35, color="#059669", label="After Tuning")
ax.set_xticks(x); ax.set_xticklabels(tune_df["model"])
ax.set_ylim(85, 95); ax.set_ylabel("Holdout Accuracy (%)")
ax.set_title("Hyperparameter Tuning Impact: Before vs. After (Spatial GroupKFold)", fontweight="bold")
ax.legend(); ax.grid(axis="y", linestyle="--", alpha=0.45)
plt.tight_layout()
plt.show()"""),
        _md_cell("## 3. Pure Interior vs. Mixed Boundary Error Breakdown"),
        _code_cell("""rf_best = tuned_pipes["RandomForest"]
preds = rf_best.predict(X_test)
pure_mask = meta_test["is_pure"].astype(bool).to_numpy()
print(f"Overall Holdout Accuracy: {accuracy_score(y_test, preds)*100:.2f}% (n={len(y_test)})")
print(f"Pure Interior Centroids:  {accuracy_score(y_test[pure_mask], preds[pure_mask])*100:.2f}% (n={pure_mask.sum()})")
print(f"Mixed Boundary Pixels:    {accuracy_score(y_test[~pure_mask], preds[~pure_mask])*100:.2f}% (n={(~pure_mask).sum()})")"""),
        _md_cell("## 4. Explainable AI — Global & Local SHAP Analysis (RandomForest)"),
        _code_cell("""prep = rf_best.named_steps["prep"]
clf = rf_best.named_steps["clf"]
X_test_t = pd.DataFrame(prep.transform(X_test), columns=ENG_NAMES)
shap_sample = X_test_t.iloc[:150]

explainer = shap.TreeExplainer(clf)
raw_vals = explainer.shap_values(shap_sample)
if isinstance(raw_vals, list):
    sv_crop = np.asarray(raw_vals[0])
    mean_abs = np.mean([np.abs(np.asarray(v)).mean(axis=0) for v in raw_vals], axis=0)
else:
    arr = np.asarray(raw_vals)
    sv_crop = arr[:, :, 0]
    mean_abs = np.abs(arr).mean(axis=(0, 2))

imp = pd.Series(mean_abs, index=ENG_NAMES).sort_values(ascending=True).tail(12)
fig, ax = plt.subplots(figsize=(8.2, 4.7))
ax.barh(imp.index, imp.values, color="#059669")
ax.set_title("Global SHAP Mean |Impact| — Top 12 Features (4 Classes)", fontweight="bold")
ax.set_xlabel("Mean |SHAP value|")
ax.grid(axis="x", linestyle="--", alpha=0.45)
plt.tight_layout()
plt.show()

crop_idx = int(np.where(preds == 0)[0][0])
local_vals = raw_vals[0][crop_idx] if isinstance(raw_vals, list) else np.asarray(raw_vals)[crop_idx, :, 0]
loc_s = pd.Series(local_vals, index=ENG_NAMES)
loc_top = loc_s.reindex(loc_s.abs().sort_values(ascending=False).head(10).index).sort_values()

fig, ax = plt.subplots(figsize=(8.2, 4.3))
bar_cols = ["#059669" if v >= 0 else "#dc2626" for v in loc_top.values]
ax.barh(loc_top.index, loc_top.values, color=bar_cols)
ax.axvline(0, color="#064e3b", linewidth=1.0)
ax.set_title(f"Local SHAP Drivers for Holdout Cropland Pixel #{crop_idx}", fontweight="bold")
ax.set_xlabel("SHAP Contribution (+ pushes toward Cropland)")
plt.tight_layout()
plt.show()"""),
    ]
    _execute_notebook(cells, NB_DIR / name)


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    build_nb1_eda()
    build_nb2_preprocessing()
    build_nb3_models()
    build_nb4_tuning_shap()


if __name__ == "__main__":
    main()
