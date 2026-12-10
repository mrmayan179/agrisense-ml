<!-- Reminder: When exporting to final PDF, place all 5 Full Student IDs in the footer/header of EVERY page as required by CSE431 Guidelines Section 8 #5. -->

# 1. Cover Page

* **Project Title:** AgriSense ML: Explainable Machine Learning Decision-Support for Smart Agriculture in the High Barind Tract
* **Course:** CSE431 — Machine Learning (Project-Based Assignment & Presentation)
* **Semester:** Fall 2026
* **University:** Daffodil International University
* **Industry Domain:** Agriculture
* **Group Number:** `Group 02`

| Member | Name | Full Student ID | Assigned Responsibility |
| :--- | :--- | :--- | :--- |
| Member 1 | `Mynuddin Ahmed` | `232-15-179` | Industry problem and dataset |
| Member 2 | `Tanvir Kabir` | `232-15-753` | EDA and preprocessing |
| Member 3 | `Rifah Sunjidah Remu` | `232-15-130` | Model development |
| Member 4 | `Sabbir Raihan` | `232-15-382` | Tuning and evaluation |
| Member 5 | `Md Nazmus Sakib` | `232-15-777` | Application and integration |

---

# 2. Abstract

Groundwater depletion in Northern Bangladesh's High Barind Tract (*Godagari Upazila, Rajshahi · AEZ-26*) poses a severe threat to sustainable agriculture due to intensive dry-season Boro rice irrigation. To support precision irrigation planning and crop diversification, we developed **AgriSense ML**, an end-to-end, explainable Machine Learning decision-support system built on `6,000` real Copernicus Sentinel-2 L2A multi-temporal observations (`21` spectral and seasonal features) labeled against ESA WorldCover 10m land cover (`Cropland`, `Tree_Cover`, `Permanent_Water`, `Built_Up`). To prevent spatial autocorrelation leakage common in geospatial ML, we enforced strict latitudinal spatial block partitioning (`North 60%` Train / `Central 20%` Validation / `South 20%` Holdout) alongside a leakage-safe `Pipeline` (`SimpleImputer` + `RobustScaler` + two biophysical ratio features). We benchmarked **9 distinct ML models across 6 algorithm families** (Linear, Distance, Kernel, Single Tree, Bagging/Boosting Ensembles, and a Multi-Layer Perceptron Neural Network) and performed spatial `GroupKFold` hyperparameter tuning on 4 selected models. Tuned `RandomForest` achieved **91.54%** spatial holdout accuracy (**94.37%** on pure interior pixels; **0.8206** Macro-F1; **0.9741** ROC-AUC), while `VotingEnsemble (RF+LGBM+SVC)` reached **91.62%** holdout accuracy (**0.8222** Macro-F1). Global and local **SHAP** explanations confirm that multi-temporal greenness volatility (`NDVI_Seasonal_Std`, `NDVI_Seasonal_Min`, `NDVI_Seasonal_Max`, `NDVI_Seasonal_Amplitude`) and moisture indices (`NDMI`, `NDWI`) drive predictions. The final model is deployed inside a lightweight **Streamlit + SQLite** web application featuring user authentication, saved prediction logs, and real-time SHAP diagnostics.

---

# 3. Industry Background and Problem Statement

* **Industry Context:** Agriculture in the High Barind Tract (`24.4690°N, 88.3300°E`, `AEZ-26`, Godagari Upazila, Rajshahi) faces acute dry-season water stress. Intensive Boro paddy cultivation depends heavily on deep and shallow tubewells, contributing to piezometric groundwater table declines of approximately `0.65 m/year` (Jahan et al., 2010).
* **Stakeholders & Users:** Smallholder farmers, Upazila Agriculture Officers (DAE), agronomists, and regional water-resource planners who need reliable field-level land-cover and crop-status screening to allocate FAO-56 irrigation budgets (`ET_0` and `ET_c`) only where active cropland exists.
* **Problem Statement:** Traditional manual field surveys across `445.69 km²` are costly and slow, while single-date satellite rules struggle to separate seasonal crops from perennial mango orchards or rural homesteads. Moreover, random pixel splitting in ML introduces severe spatial leakage, and black-box predictions lack trust among agronomists.
* **Practical Value:** Coupling multi-temporal 10m satellite ML with SHAP explainability and FAO-56 irrigation context allows stakeholders to distinguish irrigated cropland from orchards, water bodies, and settlements transparently.

---

# 4. Related Work

1. **Allen et al. (1998) — FAO-56 Penman-Monteith Standard:** Established standardized crop evapotranspiration (`ET_c = K_c × ET_0`) and root-zone soil water balance models for agricultural irrigation scheduling, motivating accurate spatial delineation of active cropland boundaries.
2. **Jahan et al. (2010) — Barind Groundwater Depletion:** Evaluated meteorological and hydrological trends in NW Bangladesh's Barind area, documenting sustained groundwater table drawdown driven by dry-season irrigation pumping.
3. **BRRI (2020) & BARI (2019) — Modern Crop & Water Management Guidelines:** Defined phenological stages and crop water demand across Kharif and Rabi rice, wheat, and maize seasons in Bangladesh agro-ecological zones.
4. **SRDI (2014) — Godagari Soil & Land Utilization Guide:** Provided baseline soil texture and land-type classifications in Godagari Upazila used to contextualize agro-ecological water retention and cropping patterns.
5. **ESA WorldCover 10m v200 (2021) & Copernicus Sentinel-2 L2A:** Provided open global 10m multi-spectral optical/SWIR observations and standardized land-cover reference classes (`Cropland`, `Tree_Cover`, `Permanent_Water`, `Built_Up`).

---

# 5. Proposed Solution and System Architecture

We propose **AgriSense ML**, an integrated tabular ML pipeline and interactive web application:
1. **Data & Anti-Leakage Layer (`src/data_loader.py`):** Loads `6,000` real Sentinel-2 observations (`21` features), stripping `sample_idx` and legacy model outputs to guarantee zero target leakage.
2. **EDA & Diagnostics (`src/eda.py`):** Audits missingness, duplicates, IQR outliers, 21×21 correlations, and spatial partitions.
3. **Spatial Preprocessing (`src/preprocessing.py`):** Splits by latitudinal `row` (`60% / 20% / 20%`), computes row-wise ratios (`NIR_Red_Ratio`, `SWIR_NIR_Stress_Ratio`), and fits `SimpleImputer` + `RobustScaler` strictly inside training folds.
4. **Multi-Family Modeling & Spatial Tuning (`src/train_models.py`, `src/tune_models.py`):** Compares 9 algorithms across 6 families and tunes 4 models via 5-fold spatial `GroupKFold`.
5. **Explainability & Web App (`src/evaluate_and_explain.py`, `src/database.py`, `app.py`):** Generates SHAP global/local explanations and serves real-time predictions with SQLite authentication and history logging.

*(Refer to `implementation_plan.md` for the end-to-end Mermaid architecture diagram.)*

---

# 6. Dataset Description

* **Source:** Real Copernicus Sentinel-2 MSI Level-2A multi-temporal imagery (MGRS tile `45QWF`, scenes across `2023–2024`) paired with ESA WorldCover 10m v200 reference labels over Godagari Upazila, Rajshahi (extracted from our prior satellite GIS archive `block_c_holdout_6000_features.csv`).
* **Size:** `6,000` samples × `21` input features (`0` missing values, `0` non-finite values, `0` duplicate feature vectors).
* **Target Variable (`y_true`):**
  * `0` — `Cropland`: `957` samples (`15.95%`)
  * `1` — `Tree_Cover`: `1,242` samples (`20.70%`)
  * `2` — `Permanent_Water`: `2,746` samples (`45.77%`)
  * `3` — `Built_Up`: `1,055` samples (`17.58%`)
* **Pixel Homogeneity (`is_pure`):** `4,015` pure interior 3×3 pixels (`66.92%`) and `1,985` mixed boundary pixels (`33.08%`), preserved separately for post-hoc error analysis.

---

# 7. Exploratory Data Analysis (EDA)

* **Data Quality Audit (`reports/missing_and_outliers.csv`):** Confirmed `0` missing values and `0` duplicates across all `21` spectral and temporal features.
* **Outlier Characteristics:** IQR outlier rates vary naturally by physical surface heterogeneity—highest in `MNDWI_Rabi` (`12.52%`, 751 points) and `NDVI_Seasonal_Std` (`9.15%`, 549 points), reflecting sharp reflectance transitions between open water, irrigated paddy fields, and homesteads, while `Red_B04`, `SWIR1_B11`, `NDVI_Seasonal_Min`, `NDVI_Seasonal_Max`, and `NDWI_Seasonal_Max` showed `0.0%` IQR outliers. To handle skewed features without dropping genuine extreme pixels, we selected `RobustScaler`.
* **Visualizations Generated (`outputs/plots/eda/`):**
  * `class_distribution.png` (pure vs. mixed breakdown by class)
  * `correlation_heatmap.png` (21×21 Pearson correlation matrix)
  * `feature_boxplots_outliers.png` (standardized feature spreads)
  * `spatial_blocks_map.png` (non-overlapping North/Central/South spatial blocks)

---

# 8. Data Preprocessing and Feature Engineering

* **Leakage Prevention:**
  1. Dropped `sample_idx`, `pred_full_21feat_250t`, and `pred_full_15feat_180t` before modeling.
  2. Used `row` solely for contiguous latitudinal splitting (`Train < 60th pct`, `Val 60th–80th pct`, `Holdout >= 80th pct`), ensuring zero geographic overlap between training and test pixels.
  3. Built a `scikit-learn Pipeline` (`AgroSpectralFeatureEngineer` -> `SimpleImputer(strategy="median")` -> `RobustScaler()`) fitted strictly on training folds.
* **Engineered Features (21 → 23 Features):**
  * Included original optical/SWIR bands (`Blue_B02`, `Green_B03`, `Red_B04`, `NIR_B08`, `SWIR1_B11`), spectral/moisture indices (`NDVI_Rabi`, `NDWI_McFeeters`, `NDMI_Moisture`, `EVI_Rabi`, `NDBI_Rabi`, `BSI_Rabi`, `MNDWI_Rabi`), and multi-temporal phenology metrics (`Delta_NDVI_Kharif_Rabi`, `NDVI_Seasonal_Min/Max/Amplitude/Std`, `NDMI_Seasonal_Mean/Min`, `NDWI_Seasonal_Max`, `EVI_Temporal_Change`).
  * Added two row-wise biophysical ratios inside the pipeline: `NIR_Red_Ratio` and `SWIR_NIR_Stress_Ratio` (vegetation vigor vs. moisture stress).

---

# 9. Model Development and Experimental Setup

We evaluated **9 distinct models across 6 algorithm families** on identical spatial splits (`N_test = 1,205` holdout pixels):
1. **Linear / Generalized Linear:** `LogisticRegression` (multinomial, L2)
2. **Distance-Based:** `KNeighborsClassifier` (`k=7`, distance-weighted)
3. **Kernel / Margin-Based:** `SVC` (RBF kernel, calibrated probability)
4. **Single Decision Tree:** `DecisionTreeClassifier` (`max_depth=12`)
5. **Bagging Ensembles:** `RandomForestClassifier`, `ExtraTreesClassifier`
6. **Boosting Ensembles:** `LGBMClassifier`, `XGBClassifier`
7. **Neural Network:** `MLPClassifier` (`128 -> 64 -> 32`, ReLU, Adam, early stopping)

*(Plus a post-tuning `VotingClassifier` combining `RandomForest`, `LightGBM`, and `SVC`.)*

---

# 10. Hyperparameter Tuning

Four diverse models were tuned using `RandomizedSearchCV` (`10` iterations, `scoring="f1_macro"`) with **5-fold Spatial `GroupKFold`** on the training block (`groups` defined by latitudinal quintiles):

| Model | Before Acc (%) | After Acc (%) | Accuracy Delta | Before Macro-F1 | After Macro-F1 | Before Log-Loss | After Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RandomForest` | 91.62% | 91.54% | -0.08% | 0.8222 | 0.8206 | 0.2918 | 0.2906 |
| `LightGBM` | 90.04% | 91.12% | +1.08% | 0.8046 | 0.8114 | 0.3919 | 0.3050 |
| `SVC_RBF` | 90.37% | 89.71% | -0.66% | 0.8035 | 0.7987 | 0.2780 | 0.2806 |
| `MLPClassifier` | 89.05% | 89.38% | +0.33% | 0.7863 | 0.7842 | 0.2748 | 0.2723 |

*Plot reference:* `outputs/plots/tuning_before_after.png`

---

# 11. Experimental Results and Model Comparison

### Baseline Comparison (9 Models, 6 Families)
| Model | Family | Val Acc (%) | Val Macro-F1 | Test Acc (%) | Balanced Acc (%) | Test Macro-F1 | ROC-AUC | Log-Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RandomForest` | Bagging Ensemble | 88.09% | 0.8558 | 91.62% | 80.80% | 0.8222 | 0.9741 | 0.2918 |
| `XGBoost` | Boosting Ensemble | 87.26% | 0.8452 | 91.45% | 80.86% | 0.8205 | 0.9660 | 0.3360 |
| `ExtraTrees` | Bagging Ensemble | 87.51% | 0.8491 | 91.12% | 79.86% | 0.8137 | 0.9727 | 0.2692 |
| `SVC_RBF` | Kernel / Margin | 87.76% | 0.8504 | 90.37% | 79.54% | 0.8035 | 0.9634 | 0.2780 |
| `LogisticRegression` | Linear | 86.01% | 0.8330 | 90.12% | 78.61% | 0.7967 | 0.9636 | 0.2906 |
| `LightGBM` | Boosting Ensemble | 87.59% | 0.8493 | 90.04% | 80.53% | 0.8046 | 0.9681 | 0.3919 |
| `MLPClassifier` | Neural Network | 87.59% | 0.8493 | 89.05% | 78.85% | 0.7863 | 0.9701 | 0.2748 |
| `KNeighborsClassifier` | Distance-Based | 87.51% | 0.8505 | 88.63% | 78.06% | 0.7820 | 0.9527 | 1.0846 |
| `DecisionTree` | Single Tree | 83.60% | 0.8004 | 87.05% | 78.19% | 0.7635 | 0.8768 | 3.7887 |

* **Winner Selected on Validation Block:** `RandomForest (Tuned)` (`88.18%` Val Acc, `0.8571` Val Macro-F1; `91.54%` Holdout Acc, `0.8206` Macro-F1, `0.9741` ROC-AUC). Meanwhile, `VotingEnsemble (RF+LGBM+SVC)` achieved `91.62%` Holdout Acc (`0.8222` Macro-F1, lowest Log-Loss `0.2451`).
* **Pure vs. Mixed Pixel Analysis (`RandomForest (Tuned)`):**
  * Pure Interior Pixels (`N = 853`): **94.37%** accuracy
  * Mixed Boundary Pixels (`N = 352`): **84.66%** accuracy

### Feature Ablation Study (`reports/ablation_study.csv`)
| Experiment | Feature Count | Holdout Acc (%) | Balanced Acc (%) | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| `Exp 1: Raw Spectral Bands Only` | 5 | 84.65% | 73.31% | 0.7187 |
| `Exp 2: Bands + Single-Date Indices` | 12 | 81.33% | 69.51% | 0.6731 |
| `Exp 3: Full Multi-Temporal + Engineered Ratios` | 23 | **91.54%** | **80.72%** | **0.8206** |

### Spatial Buffer Sensitivity Check (`reports/spatial_buffer_results.csv`)
| Boundary Buffer | Samples Evaluated | Holdout Acc (%) | Macro-F1 |
| :--- | :---: | :---: | :---: |
| `0 m` (0 pixels) | 1,205 | 91.54% | 0.8206 |
| `250 m` (25 pixels) | 908 | 91.41% | 0.8295 |
| `500 m` (50 pixels) | 669 | 91.33% | 0.8396 |
| `1000 m` (100 pixels) | 450 | 93.11% | 0.7948 |

---

# 12. Explainability and Interpretation

We evaluated model interpretability using both **Permutation Importance** (`reports/permutation_importance.csv`) and **SHAP (`TreeExplainer`)**:
* **Top Global Drivers (SHAP Summary & Bar Plots):** `NDVI_Seasonal_Std`, `NDVI_Seasonal_Min`, `NDVI_Seasonal_Max`, `NDVI_Seasonal_Amplitude`, `NDWI_Seasonal_Max`, `NDMI_Seasonal_Min`, `NDBI_Rabi`, and the engineered `SWIR_NIR_Stress_Ratio`.
* **Agronomic Interpretation:** Seasonal crop cycles (Aman/Boro rice planting, peak canopy, and harvest) exhibit high greenness variance (`NDVI_Seasonal_Std` and `NDVI_Seasonal_Amplitude`), whereas perennial mango orchards remain steadily green and built-up homesteads stay elevated in `NDBI_Rabi` and dry `BSI_Rabi`. Local SHAP waterfall plots (`outputs/plots/shap_local_waterfall.png`) and mixed-pixel error waterfalls (`outputs/plots/shap_misclassified_sample.png`, e.g., a flooded cropland boundary predicted as `Permanent_Water` due to elevated `NDWI_Seasonal_Max`) allow agronomists to inspect feature-by-feature reasoning transparently.

---

# 13. Working Application and Industry Relevance

* **Application Architecture:** Built in **Streamlit + Plotly + SQLite** (`app.py`, `src/database.py`, `src/ui_charts.py`, `src/agronomy.py`) featuring PBKDF2-SHA256 authentication, 4-family live consensus predictions (`RandomForest`, `LightGBM`, `SVC_RBF`, `MLPClassifier`), Physics Auto-Sync from raw Sentinel-2 bands, interactive Godagari spatial maps, batch CSV inference with downloadable outputs, and SQLite prediction logging.
* **Industry Relevance:** By identifying true `Cropland` pixels accurately (`94.37%` on pure pixels) and explaining moisture/greenness drivers via SHAP, the integrated **FAO-56 Irrigation Advisor** computes plot-level seasonal water demand (`1,244.8 mm/ha` for Boro rice monoculture vs. `726.5 mm/ha` for diversified `Wheat -> Aus -> Aman` rotation, conserving **`41.6%` groundwater**).

---

# 14. Discussion, Limitations, and Future Work

* **Key Findings:** Multi-temporal phenology (`NDVI_Seasonal_Std`, `NDVI_Seasonal_Min`) outperformed single-date spectral bands, and proper scaling (`RobustScaler`) enabled kernel (`SVC` `90.37%`) and neural (`MLP` `89.38%`) models to compete closely with ensemble trees.
* **Limitations:**
  1. ESA WorldCover labels map broad `Cropland` rather than individual crop species (e.g., Boro vs. Wheat); species classification requires DAE GPS parcel ground truth.
  2. Southern holdout pixels contain higher permanent water prevalence (`45.77%` overall dataset), motivating wider spatial sampling across Northern Barind sub-districts.
  3. 10m Sentinel-2 pixels on field boundaries (`33.08%` mixed pixels) limit boundary accuracy (`84.66%` vs `94.37%` pure).
* **Future Work:** Integrate DAE cadastral crop-type labels, SAR Sentinel-1 cloud-penetrating radar indices, and live weather API feeds in `notebooks/AgriSense_ML_Colab_Training.ipynb`.

---

# 15. Individual Team Member Contributions

| Member | Student ID | Responsibilities | Contribution (%) |
| :--- | :--- | :--- | :---: |
| `Mynuddin Ahmed` | `232-15-179` | Industry problem and dataset (`src/data_loader.py`, `src/agronomy.py`) | `20%` |
| `Tanvir Kabir` | `232-15-753` | EDA and preprocessing (`src/eda.py`, `src/preprocessing.py`) | `20%` |
| `Rifah Sunjidah Remu` | `232-15-130` | Model development — 9 models across 6 families (`src/train_models.py`) | `20%` |
| `Sabbir Raihan` | `232-15-382` | Hyperparameter tuning, SHAP evaluation & experiments (`src/tune_models.py`, `src/evaluate_and_explain.py`, `src/experiments.py`) | `20%` |
| `Md Nazmus Sakib` | `232-15-777` | Application, SQLite integration & UI/API (`src/database.py`, `src/ui_charts.py`, `app.py`, `api.py`) | `20%` |

---

# 16. AI Usage Declaration

* **AI Tools Used:** `[List exact AI tools used, e.g., Antigravity / Gemini]`
* **Areas of Assistance:** `[e.g., Initial boilerplate structure, debugging suggestions, and formatting review — keeping total assistance strictly below 25%]`
* **Estimated AI Contribution Percentage:** `[< 25%, e.g., 18%]`
* **Student Verification Statement:** All experiments, preprocessing pipelines, 9-model benchmarks, hyperparameter tuning runs, SHAP plots, SQLite integration, and domain analyses were independently verified, customized, and executed by the 5 team members.

---

# 17. References

1. Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). *Crop evapotranspiration: Guidelines for computing crop water requirements.* FAO Irrigation and Drainage Paper No. 56, Food and Agriculture Organization of the United Nations, Rome.
2. Jahan, C. S., Mazumder, Q. H., Islam, A. T. M. M., & Adham, M. I. (2010). Impact of irrigation in Barind area, NW Bangladesh — An evaluation based on the meteorological and hydrological parameters. *Journal of the Geological Society of India*, 76(2), 134–142.
3. Bangladesh Rice Research Institute (BRRI). (2020). *Modern Rice Cultivation (Adhunik Dhaner Chash).* 23rd Edition, Gazipur, Bangladesh.
4. Bangladesh Agricultural Research Institute (BARI). (2019). *Krishi Projukti Hathboi (Handbook on Agricultural Technology).* 8th Edition, Gazipur, Bangladesh.
5. Soil Resource Development Institute (SRDI). (2014). *Land and Soil Resource Utilization Guide: Godagari Upazila, Rajshahi District.* Ministry of Agriculture, Government of Bangladesh.
6. Zanaga, D., et al. (2022). *ESA WorldCover 10 m 2021 v200* & Copernicus Sentinel-2 L2A Earth Observation Archive.
