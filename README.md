<div align="center">
  <img src="assets/agrisense_ml_logo.jpg" alt="AgriSense ML Logo" width="180" />
  <h1>AgriSense ML</h1>
  <p><strong>An Explainable Machine Learning Decision-Support System for Smart Agriculture</strong></p>
  <p>
    <strong>CSE431 — Machine Learning (Fall 2026)</strong> &bull;
    <strong>Group 02</strong> &bull;
    <strong>Daffodil International University</strong> &bull;
    <strong>Domain: Agriculture</strong>
  </p>
  <p><em>Study Area: High Barind Tract &mdash; Godagari Upazila, Rajshahi, Bangladesh (AEZ-26)</em></p>
  <p>
    <a href="https://agrisense-ml.streamlit.app">
      <img src="https://img.shields.io/badge/Live%20Web%20App-Streamlit%20Cloud-059669?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open Live App" />
    </a>
    &nbsp;
    <img src="https://img.shields.io/badge/Holdout%20Accuracy-91.54%25-0f172a?style=for-the-badge" alt="Holdout Accuracy 91.54%" />
    &nbsp;
    <img src="https://img.shields.io/badge/Pure%20Pixel%20Acc-94.37%25-064e3b?style=for-the-badge" alt="Pure Pixel Accuracy 94.37%" />
  </p>
  <p>
    <strong>Live Demo:</strong> <a href="https://agrisense-ml.streamlit.app">https://agrisense-ml.streamlit.app</a>
    &bull; <code>demo@agrisense.local</code> / <code>demo1234</code>
  </p>
</div>

---

## Table of Contents
1. [Project Overview & Industry Problem](#1-project-overview--industry-problem)
2. [Group 02 — Team Members](#2-group-02--team-members)
3. [Dataset, Spatial Split & Leakage Prevention](#3-dataset-spatial-split--leakage-prevention)
4. [Benchmark Results (9 Models Across 6 Families)](#4-benchmark-results-9-models-across-6-families)
5. [Hyperparameter Tuning, Ablation & Spatial Validation](#5-hyperparameter-tuning-ablation--spatial-validation)
6. [Explainability & Visual Results](#6-explainability--visual-results)
7. [Application Architecture (Streamlit + FastAPI + SQLite)](#7-application-architecture-streamlit--fastapi--sqlite)
8. [Local Setup & Quickstart (Windows PowerShell)](#8-local-setup--quickstart-windows-powershell)
9. [Project Directory Structure](#9-project-directory-structure)
10. [References & Acknowledgements](#10-references--acknowledgements)

---

## 1. Project Overview & Industry Problem

Agriculture in Northern Bangladesh's **High Barind Tract** (*Godagari Upazila, Rajshahi · Agro-Ecological Zone 26*) experiences severe dry-season groundwater stress driven by intensive irrigated Boro rice cultivation, contributing to long-term water-table decline (~`0.65 m/year`). Reliable field-level separation between active seasonal **Cropland**, perennial **Tree Cover** (mango orchards), **Permanent Water** reserves, and rural **Built-Up** settlements is essential for equitable FAO-56 irrigation planning and crop diversification.

**AgriSense ML** addresses this end-to-end by combining:
- **Multi-temporal Earth Observation ML:** Classifies 10 m Copernicus Sentinel-2 spectral reflectance bands, vegetation/moisture indices, and seasonal phenology metrics against ESA WorldCover labels.
- **Leakage-Safe Spatial Validation:** Enforces strict North-to-South latitudinal block splitting (`Train` / `Validation` / `Holdout`) and inside-pipeline preprocessing (`SimpleImputer` + `RobustScaler` + biophysical ratios).
- **9-Model, 6-Family Comparison & Tuning:** Benchmarks Linear, Distance, Kernel, Single-Tree, Bagging/Boosting Ensembles, and Neural Network (MLP) families with 5-fold Spatial `GroupKFold` tuning.
- **Transparent SHAP Explanations:** Quantifies exactly how seasonal NDVI dynamics (`NDVI_Seasonal_Min`, `NDVI_Seasonal_Std`, `NDVI_Seasonal_Amplitude`) and moisture indices (`NDWI`, `NDMI`) drive each prediction.
- **FAO-56 Irrigation Decision Support:** Estimates seasonal plot-level water requirements across five real Godagari cropping systems (`1,244.8 mm/ha` for Boro rice monoculture vs. `726.5 mm/ha` for `Wheat -> Aus -> Aman`, representing **41.6% groundwater savings**).

---

## 2. Group 02 — Team Members

<table>
  <tr>
    <td align="center" width="20%">
      <img src="assets/team/mynuddin_ahmed.jpg" alt="Mynuddin Ahmed" width="120" /><br/>
      <strong>Mynuddin Ahmed</strong><br/>
      <code>232-15-179</code><br/>
      <sub><b>Role:</b> Industry Problem & Dataset</sub><br/>
      <sub><code>src/data_loader.py</code>, <code>src/agronomy.py</code></sub>
    </td>
    <td align="center" width="20%">
      <img src="assets/team/tanvir_kabir.jpg" alt="Tanvir Kabir" width="120" /><br/>
      <strong>Tanvir Kabir</strong><br/>
      <code>232-15-753</code><br/>
      <sub><b>Role:</b> EDA & Preprocessing</sub><br/>
      <sub><code>src/eda.py</code>, <code>src/preprocessing.py</code></sub>
    </td>
    <td align="center" width="20%">
      <img src="assets/team/rifah_sunjidah_remu.jpg" alt="Rifah Sunjidah Remu" width="120" /><br/>
      <strong>Rifah Sunjidah Remu</strong><br/>
      <code>232-15-130</code><br/>
      <sub><b>Role:</b> Model Development</sub><br/>
      <sub><code>src/train_models.py</code> (9 Models / 6 Families)</sub>
    </td>
    <td align="center" width="20%">
      <img src="assets/team/sabbir_raihan.jpg" alt="Sabbir Raihan" width="120" /><br/>
      <strong>Sabbir Raihan</strong><br/>
      <code>232-15-382</code><br/>
      <sub><b>Role:</b> Tuning, SHAP & Experiments</sub><br/>
      <sub><code>src/tune_models.py</code>, <code>src/evaluate_and_explain.py</code>, <code>src/experiments.py</code></sub>
    </td>
    <td align="center" width="20%">
      <img src="assets/team/md_nazmus_sakib.jpg" alt="Md Nazmus Sakib" width="120" /><br/>
      <strong>Md Nazmus Sakib</strong><br/>
      <code>232-15-777</code><br/>
      <sub><b>Role:</b> Application & Integration</sub><br/>
      <sub><code>src/database.py</code>, <code>src/ui_charts.py</code>, <code>app.py</code>, <code>api.py</code></sub>
    </td>
  </tr>
</table>

---

## 3. Dataset, Spatial Split & Leakage Prevention

* **Source Dataset:** Real-world Copernicus Sentinel-2 L2A multi-temporal observations paired with ESA WorldCover 10 m labels (`data/raw/barind_sentinel2_features.csv`).
* **Scale & Quality:** `6,000` labeled samples &times; `21` base features (`+ 2` engineered ratios inside the sklearn `Pipeline` = `23` features total); `0` missing values, `0` duplicate rows; `4,015` pure interior pixels and `1,985` mixed boundary pixels.
* **Target Class Distribution (`4` classes):**
  * `Permanent_Water`: `2,746`
  * `Tree_Cover`: `1,242`
  * `Built_Up`: `1,055`
  * `Cropland`: `957`
* **Spatial Partitioning (Leakage Guardrail):** Instead of random row shuffling (which leaks adjacent correlated 10 m pixels across folds), data is partitioned strictly by latitude (`row`):
  * **Train Block (North):** `3,594` samples
  * **Validation Block (Central):** `1,201` samples
  * **Holdout Test Block (South):** `1,205` samples
* **Leakage Mitigation:** Pre-existing model output columns (`pred_full_21feat_250t`, `pred_full_15feat_180t`) and row identifiers (`sample_idx`) are stripped before preprocessing. `SimpleImputer(strategy="median")`, `BiophysicalFeatureEngineer` (`NIR_Red_Ratio`, `SWIR_NIR_Stress_Ratio`), and `RobustScaler()` are encapsulated strictly inside scikit-learn `Pipeline`.

---

## 4. Benchmark Results (9 Models Across 6 Families)

| Model | Algorithm Family | Val Acc (%) | Val Macro-F1 | Holdout Acc (%) | Balanced Acc (%) | Holdout Macro-F1 | ROC-AUC | Log-Loss | Fit Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RandomForest` | Bagging Ensemble | 88.09 | 0.8558 | **91.62** | 80.80 | **0.8222** | **0.9741** | 0.2918 | 0.18 |
| `XGBoost` | Boosting Ensemble | 87.26 | 0.8452 | 91.45 | **80.86** | 0.8205 | 0.9660 | 0.3360 | 0.48 |
| `ExtraTrees` | Bagging Ensemble | 87.51 | 0.8491 | 91.12 | 79.86 | 0.8137 | 0.9727 | **0.2692** | 0.11 |
| `LightGBM` | Boosting Ensemble | 87.59 | 0.8493 | 90.04 | 80.53 | 0.8046 | 0.9681 | 0.3919 | 0.22 |
| `SVC_RBF` | Kernel / Margin-Based | 87.76 | 0.8504 | 90.37 | 79.54 | 0.8035 | 0.9634 | 0.2780 | 0.25 |
| `LogisticRegression` | Linear / Generalized Linear | 86.01 | 0.8330 | 90.12 | 78.61 | 0.7967 | 0.9636 | 0.2906 | 0.10 |
| `MLPClassifier` | Neural Network | 87.59 | 0.8493 | 89.05 | 78.85 | 0.7863 | 0.9701 | 0.2748 | 0.25 |
| `KNeighborsClassifier` | Distance-Based | 87.51 | 0.8505 | 88.63 | 78.06 | 0.7820 | 0.9527 | 1.0846 | **0.01** |
| `DecisionTree` | Single Decision Tree | 83.60 | 0.8004 | 87.05 | 78.19 | 0.7635 | 0.8768 | 3.7887 | 0.05 |

---

## 5. Hyperparameter Tuning, Ablation & Spatial Validation

### Before vs. After Hyperparameter Tuning (5-Fold Spatial `GroupKFold`)

| Model | Before Acc (%) | After Acc (%) | Acc Delta (%) | Before Macro-F1 | After Macro-F1 | Before Log-Loss | After Log-Loss | Best CV Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RandomForest` | 91.62 | 91.54 | -0.08 | 0.8222 | 0.8206 | 0.2918 | **0.2906** | 0.8574 |
| `LightGBM` | 90.04 | **91.12** | **+1.08** | 0.8046 | **0.8114** | 0.3919 | **0.3050** | 0.8528 |
| `SVC_RBF` | 90.37 | 89.71 | -0.66 | 0.8035 | 0.7987 | 0.2780 | 0.2806 | **0.8614** |
| `MLPClassifier` | 89.05 | **89.38** | **+0.33** | 0.7863 | 0.7842 | 0.2748 | **0.2723** | 0.8603 |

### Tuned Leaderboard & Final Selected Pipeline

| Deployed / Candidate Model | Val Acc (%) | Val Macro-F1 | Holdout Acc (%) | Balanced Acc (%) | Holdout Macro-F1 | ROC-AUC (OvR) | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RandomForest (Tuned)` *(Primary)*** | **88.18** | **0.8571** | 91.54 | 80.72 | 0.8206 | **0.9741** | 0.2906 |
| `VotingEnsemble (RF+LGBM+SVC)` | 88.09 | 0.8560 | **91.62** | **81.15** | **0.8222** | **0.9741** | **0.2451** |
| `LightGBM (Tuned)` | 87.01 | 0.8420 | 91.12 | 80.42 | 0.8114 | 0.9706 | 0.3050 |
| `SVC_RBF (Tuned)` | 87.84 | 0.8520 | 89.71 | 79.88 | 0.7987 | 0.9633 | 0.2806 |
| `MLPClassifier (Tuned)` | 87.51 | 0.8471 | 89.38 | 78.29 | 0.7842 | 0.9688 | 0.2723 |

* **Per-Class Holdout Breakdown (`RandomForest (Tuned)`):**
  * `Cropland` (`n=101`): Precision `0.7528`, Recall `0.6634`, F1 `0.7053`
  * `Tree_Cover` (`n=178`): Precision `0.8199`, Recall `0.7416`, F1 `0.7788`
  * `Permanent_Water` (`n=801`): Precision `0.9686`, Recall `1.0000`, F1 `0.9840`
  * `Built_Up` (`n=125`): Precision `0.8047`, Recall `0.8240`, F1 `0.8142`
* **Pure Interior vs. Mixed Boundary Accuracy:** **`94.37%`** on pure interior pixels (`n=853`) vs. **`84.66%`** on mixed 10 m boundary pixels (`n=352`). Across `102` total holdout errors, `54` occur on mixed boundary pixels and `48` on pure pixels.

### Feature Ablation & Spatial Buffer Sensitivity

| Ablation Experiment | Features | Holdout Acc (%) | Balanced Acc (%) | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| Exp 1: Raw Spectral Bands Only | 5 | 84.65 | 73.31 | 0.7187 |
| Exp 2: Bands + Single-Date Indices | 12 | 81.33 | 69.51 | 0.6731 |
| **Exp 3: Full Multi-Temporal + Engineered Ratios** | **23** | **91.54** | **80.72** | **0.8206** |

| Spatial Exclusion Buffer | Samples Evaluated | Holdout Acc (%) | Macro-F1 |
| :--- | :---: | :---: | :---: |
| `0 px` (`0 m`) | 1,205 | 91.54 | 0.8206 |
| `25 px` (`250 m`) | 908 | 91.41 | 0.8295 |
| `50 px` (`500 m`) | 669 | 91.33 | 0.8396 |
| `100 px` (`1,000 m`) | 450 | 93.11 | 0.7948 |

> Spatial buffer filtering up to `500 m` holds accuracy virtually constant (`91.54%` &rarr; `91.33%`), confirming genuine geographic generalization rather than spatial adjacency overfitting.

---

## 6. Explainability & Visual Results

<table>
  <tr>
    <td align="center" width="50%">
      <img src="outputs/plots/eda/spatial_blocks_map.png" alt="Spatial Partitioning Map" width="100%" /><br/>
      <sub><b>Spatial Block Partitioning (North Train / Central Val / South Holdout)</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="outputs/plots/tuning_before_after.png" alt="Tuning Before vs After" width="100%" /><br/>
      <sub><b>Before vs. After Hyperparameter Tuning Comparison</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="outputs/plots/confusion_matrix.png" alt="Confusion Matrix" width="100%" /><br/>
      <sub><b>Holdout Confusion Matrix — RandomForest (Tuned)</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="outputs/plots/shap_summary_beeswarm.png" alt="Global SHAP Beeswarm" width="100%" /><br/>
      <sub><b>Global SHAP Summary Beeswarm (Cropland Class)</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="outputs/plots/shap_misclassified_sample.png" alt="Misclassified Pixel SHAP Waterfall" width="75%" /><br/>
  <sub><b>Local SHAP Error Inspection: Holdout Pixel #12 (True: Cropland &rarr; Predicted: Permanent_Water at 75.0% confidence)</b></sub>
</p>

---

## 7. Application Architecture (Streamlit + FastAPI + SQLite)

1. **Streamlit Interactive Workspace (`app.py`):**
   * **Authentication & SQLite Persistence (`src/database.py`):** PBKDF2-SHA256 hashed login/registration (`database/agrisense_ml.db`) with pre-seeded demo account (`demo@agrisense.local` / `demo1234`), verified High Barind presets, and per-user prediction history (`CSV` export, delete log by ID, clear history).
   * **Live Predictor & 4-Family Consensus:** Physics Auto-Sync from raw Sentinel-2 reflectance bands (`B02`, `B03`, `B04`, `B08`, `B11`), real-time SHAP top drivers, `RandomForest` + `LightGBM` + `SVC_RBF` + `MLPClassifier` consensus agreement, and **FAO-56 Barind Irrigation Advisor**.
   * **Scenario Comparator:** Side-by-side comparison across two field profiles (`Scenario A` vs. `Scenario B`), probability shift delta charts, and Crop Water Budget simulator across 5 Godagari cropping rotations.
   * **Spatial Map & Batch CSV Analyzer:** Interactive `carto-positron` / `open-street-map` basemap over Godagari (`src/ui_charts.py`), Pure vs. Mixed error hotspot highlighting with inline misclassified-pixel SHAP inspector, 1-click sample test CSV download, and bulk CSV classification.
   * **EDA, Ablation & Benchmark Tabs:** Full visual audit of feature correlations, ablation gains, spatial buffer checks, ROC curves, confusion matrix, and global SHAP plots.
2. **FastAPI REST Endpoint (`api.py`):** Exposes `/health`, `/models`, and `/predict` for programmatic inference.
3. **Google Colab Notebook (`notebooks/AgriSense_ML_Colab_Training.ipynb`):** Optional GPU workflow for scaling up beyond local hardware.

---

## 8. Local Setup & Quickstart (Windows PowerShell)

```powershell
# 1. Navigate to the project root
cd E:\mayan\cse431-ml-project

# 2. (First-time setup) Create & activate virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 3. Reproduce the complete end-to-end ML & experiments pipeline
.\.venv\Scripts\python.exe -m src.data_loader
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.train_models
.\.venv\Scripts\python.exe -m src.tune_models
.\.venv\Scripts\python.exe -m src.evaluate_and_explain
.\.venv\Scripts\python.exe -m src.experiments

# 4. Run automated unit & inference tests
.\.venv\Scripts\pytest.exe tests/test_pipeline.py -v

# 5. Launch the Streamlit application (http://localhost:8501)
.\.venv\Scripts\streamlit.exe run app.py

# 6. Optional: Launch the FastAPI REST service (http://127.0.0.1:8000/docs)
.\.venv\Scripts\uvicorn.exe api:app --host 127.0.0.1 --port 8000
```

> **Quick Demo Credentials:** Email `demo@agrisense.local` &bull; Password `demo1234` (or register a new account directly on the Login page).

---

## 9. Project Directory Structure

```text
E:\mayan\cse431-ml-project\
├── app.py                                # Streamlit web UI (Auth + 7 analytical tabs)
├── api.py                                # FastAPI REST prediction service
├── requirements.txt                      # Python dependencies
├── pyproject.toml                        # Project metadata
├── run_app.bat                           # One-click Windows launcher
├── REPORT_DRAFT.md                       # Structured 17-section CSE431 report draft
├── assets/
│   ├── agrisense_ml_logo.jpg             # AgriSense ML official logo
│   ├── agrisense_ml_icon.png             # 128x128 app favicon
│   └── team/                             # Group 02 member portraits
├── data/raw/barind_sentinel2_features.csv
├── database/agrisense_ml.db              # Auto-initialized local SQLite database
├── models/                               # Saved joblib pipelines, metadata & SHAP background
├── notebooks/
│   └── AgriSense_ML_Colab_Training.ipynb # Optional Google Colab notebook
├── outputs/plots/                        # High-resolution EDA, tuning, ROC, CM & SHAP plots
├── reports/                              # CSV & JSON experiment tables
├── src/
│   ├── data_loader.py                    # Dataset loader & spatial partitioner
│   ├── eda.py                            # Exploratory data analysis & plots
│   ├── preprocessing.py                  # BiophysicalFeatureEngineer & sklearn pipeline
│   ├── train_models.py                   # 9-model benchmark across 6 algorithm families
│   ├── tune_models.py                    # 5-fold Spatial GroupKFold RandomizedSearchCV & Voting
│   ├── evaluate_and_explain.py           # Evaluation metrics, ROC, CM & SHAP plots
│   ├── experiments.py                    # Ablation study, spatial buffer & error inspection
│   ├── agronomy.py                       # Band-to-index math & FAO-56 Barind water calculator
│   ├── database.py                       # SQLite auth, presets & history persistence
│   └── ui_charts.py                      # Plotly interactive charts & Godagari basemaps
└── tests/
    └── test_pipeline.py                  # End-to-end automated verification tests
```

---

## 10. References & Acknowledgements

1. Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). *Crop evapotranspiration: Guidelines for computing crop water requirements.* FAO Irrigation and Drainage Paper No. 56, Rome.
2. Jahan, C. S., Mazumder, Q. H., Islam, A. T. M. M., & Adham, M. I. (2010). Impact of irrigation in Barind area, NW Bangladesh — An evaluation based on the meteorological and hydrological parameters. *Journal of the Geological Society of India*, 76(2), 134–142.
3. Bangladesh Rice Research Institute (BRRI). (2020). *Modern Rice Cultivation (Adhunik Dhaner Chash).* 23rd Edition, Gazipur.
4. Bangladesh Agricultural Research Institute (BARI). (2019). *Krishi Projukti Hathboi.* 8th Edition, Gazipur.
5. Soil Resource Development Institute (SRDI). (2014). *Land and Soil Resource Utilization Guide: Godagari Upazila, Rajshahi.* Ministry of Agriculture, Bangladesh.
6. Zanaga, D., et al. (2022). *ESA WorldCover 10 m 2021 v200* & Copernicus Sentinel-2 L2A Earth Observation Archive. Historical benchmark baselines adapted from our prior open-source repository (`ASHIK311/agrisense-fusion`).
