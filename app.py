"""AgriSense ML — Explainable Machine Learning Decision-Support Web App (Streamlit + SQLite)."""

import base64
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

from src.agronomy import compute_irrigation_impact, derive_indices_from_bands, simulate_godagari_crops
from src.cartographic_navigator import render_cartographic_navigator
from src.data_loader import CLASS_NAMES, FEATURE_COLUMNS, PROJECT_ROOT, load_clean_features
from src.database import (
    authenticate_user,
    clear_user_history,
    delete_prediction_log,
    get_presets,
    get_user_history,
    init_db,
    register_user,
    save_prediction_log,
)
from src.intro_preloader import render_intro_preloader
from src.preprocessing import get_engineered_feature_names, load_spatial_splits
import importlib
from src import i18n_voice as _i18n_voice
from src import ui_charts as _ui_charts

if (
    not hasattr(_i18n_voice, "render_voice_assistant")
    or not hasattr(_i18n_voice, "build_voice_context")
    or not hasattr(_i18n_voice, "preset_banner_text")
    or getattr(_i18n_voice, "UI_VERSION", 0) != 3
):
    _i18n_voice = importlib.reload(_i18n_voice)
if not hasattr(_ui_charts, "chart_class_probabilities") or not hasattr(_ui_charts, "chart_spectral_signature"):
    _ui_charts = importlib.reload(_ui_charts)

PRESET_LABELS = _i18n_voice.PRESET_LABELS
build_voice_context = _i18n_voice.build_voice_context
class_meta = _i18n_voice.class_meta
display_class_name = _i18n_voice.display_class_name
format_fao_rec_bilingual = _i18n_voice.format_fao_rec_bilingual
preset_banner_text = _i18n_voice.preset_banner_text
render_voice_assistant = _i18n_voice.render_voice_assistant
summarize_shap_bilingual = _i18n_voice.summarize_shap_bilingual
tr = _i18n_voice.tr

chart_ablation_study = _ui_charts.chart_ablation_study
chart_batch_distribution = _ui_charts.chart_batch_distribution
chart_batch_pie = _ui_charts.chart_batch_pie
chart_class_probabilities = _ui_charts.chart_class_probabilities
chart_confusion_matrix_interactive = _ui_charts.chart_confusion_matrix_interactive
chart_godagari_crop_water = _ui_charts.chart_godagari_crop_water
chart_live_shap_bars = _ui_charts.chart_live_shap_bars
chart_model_leaderboard = _ui_charts.chart_model_leaderboard
chart_model_radar = _ui_charts.chart_model_radar
chart_multiclass_roc = _ui_charts.chart_multiclass_roc
chart_per_class_metrics = _ui_charts.chart_per_class_metrics
chart_spatial_holdout_map = _ui_charts.chart_spatial_holdout_map
chart_spectral_signature = _ui_charts.chart_spectral_signature
chart_tuning_before_after = _ui_charts.chart_tuning_before_after

LOGO_JPG_PATH = PROJECT_ROOT / "assets" / "agrisense_ml_logo.jpg"
ICON_PNG_PATH = PROJECT_ROOT / "assets" / "agrisense_ml_icon.png"
TEAM_DIR = PROJECT_ROOT / "assets" / "team"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"

st.set_page_config(
    page_title="AgriSense ML · Smart Agriculture Decision Support",
    page_icon=str(ICON_PNG_PATH) if ICON_PNG_PATH.exists() else "🌱",
    layout="wide",
)

CONSENSUS_MODELS = [
    ("RandomForest", "Bagging Ensemble"),
    ("LightGBM", "Boosting Ensemble"),
    ("SVC_RBF", "Kernel SVM"),
    ("MLPClassifier", "Neural Network"),
]

PRESET_SHORT_LABELS = [
    ("Godagari Irrigated Boro Cropland", "🌾 Boro Cropland"),
    ("Barind Mango Orchard / Tree Cover", "🥭 Mango Orchard"),
    ("Padma / Beel Surface Water Body", "💧 Padma Water"),
    ("Rural Homestead / Built-Up Settlement", "🏘️ Settlement"),
]


def load_image_data_uri(img_path: Path) -> str:
    if not img_path.exists():
        return ""
    ext = img_path.suffix.lstrip(".").lower()
    mime = "jpeg" if ext == "jpg" else ext
    encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{encoded}"


def inject_clean_styles() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"], .stApp {
            background: linear-gradient(180deg, #eef7f2 0%, #f5fbf7 100%);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #041b12 0%, #072c1d 55%, #052015 100%) !important;
            border-right: 1px solid rgba(52, 211, 153, 0.25);
        }
        [data-testid="stSidebar"] * {
            color: #ecfdf5 !important;
        }
        [data-testid="stSidebar"] code {
            background: rgba(16, 185, 129, 0.22) !important;
            color: #6ee7b7 !important;
            border: 1px solid rgba(52, 211, 153, 0.35);
            padding: 2px 6px;
            border-radius: 6px;
        }
        [data-testid="stSidebar"] a {
            color: #6ee7b7 !important;
        }
        [data-testid="stSidebar"] img {
            background: #ffffff;
            border-radius: 14px;
            padding: 5px;
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.28);
        }
        [data-testid="stSidebar"] [data-testid="stMetric"] {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(52, 211, 153, 0.3);
            border-radius: 10px;
            padding: 8px 12px;
        }
        [data-testid="stSidebar"] [data-testid="stMetricValue"] {
            color: #34d399 !important;
        }
        [data-testid="stSidebar"] button {
            background: rgba(16, 185, 129, 0.18) !important;
            border: 1px solid rgba(52, 211, 153, 0.45) !important;
            color: #ecfdf5 !important;
            border-radius: 10px !important;
        }
        [data-testid="stSidebar"] button:hover {
            background: rgba(16, 185, 129, 0.34) !important;
            border-color: #6ee7b7 !important;
        }
        .brand-bar {
            display: flex;
            align-items: center;
            gap: 16px;
            padding: 15px 22px;
            border-radius: 16px;
            background: linear-gradient(135deg, #022419 0%, #064e3b 58%, #047857 100%);
            border: 1px solid rgba(52, 211, 153, 0.38);
            color: #f8fafc;
            margin-bottom: 14px;
            box-shadow: 0 10px 26px rgba(4, 47, 33, 0.22);
        }
        .brand-logo-box {
            background: #ffffff;
            border-radius: 12px;
            padding: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.22);
        }
        .brand-title { font-size: 1.65rem; font-weight: 700; margin: 0; line-height: 1.2; color: #ffffff; }
        .brand-sub { font-size: 0.94rem; color: #a7f3d0; margin: 3px 0 0 0; }
        .pill {
            display: inline-block;
            background: rgba(16, 185, 129, 0.22);
            border: 1px solid rgba(52, 211, 153, 0.5);
            color: #d1fae5;
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.76rem;
            margin-top: 6px;
        }
        .kpi-card {
            background: linear-gradient(145deg, #ffffff 0%, #f0fdf6 100%);
            border: 1px solid #a7f3d0;
            border-left: 4px solid #10b981;
            border-radius: 12px;
            padding: 11px 14px;
            margin-bottom: 12px;
            box-shadow: 0 4px 14px rgba(6, 78, 59, 0.06);
        }
        .kpi-label { font-size: 0.75rem; color: #065f46; margin: 0; font-weight: 600; word-break: normal; overflow-wrap: normal; }
        .kpi-val { font-size: 1.32rem; color: #022c22; margin: 2px 0 0 0; font-weight: 700; }
        [data-testid="stTabs"] [role="tablist"],
        [data-baseweb="tab-list"] {
            background: linear-gradient(180deg, #ecf9f1 0%, #d4f0e0 100%) !important;
            padding: 7px 8px !important;
            border-radius: 14px !important;
            border: 1.5px solid #6ee7b7 !important;
            box-shadow: 0 6px 18px rgba(6, 78, 59, 0.10) !important;
            gap: 6px !important;
            flex-wrap: wrap !important;
            overflow-x: visible !important;
            align-items: center !important;
            margin-bottom: 6px !important;
        }
        [data-testid="stTabs"] [role="tablist"]::after {
            display: none !important;
            content: none !important;
        }
        [data-testid="stTab"],
        [data-baseweb="tab"] {
            height: auto !important;
            min-height: 38px !important;
            border-radius: 10px !important;
            padding: 8px 14px !important;
            background: rgba(255, 255, 255, 0.82) !important;
            border: 1px solid #a7f3d0 !important;
            color: #064e3b !important;
            font-size: 0.86rem !important;
            font-weight: 700 !important;
            box-shadow: 0 1px 4px rgba(6, 78, 59, 0.06) !important;
            transition: all 160ms ease !important;
            cursor: pointer !important;
        }
        [data-testid="stTab"]:hover,
        [data-baseweb="tab"]:hover {
            background: #ffffff !important;
            border-color: #10b981 !important;
            color: #022c22 !important;
            transform: translateY(-1px) !important;
            box-shadow: 0 4px 10px rgba(5, 150, 105, 0.16) !important;
        }
        [data-testid="stTab"][aria-selected="true"],
        [data-testid="stTab"][data-selected="true"],
        [data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #022c22 0%, #047857 58%, #059669 100%) !important;
            border-color: #34d399 !important;
            color: #ffffff !important;
            box-shadow: 0 5px 14px rgba(4, 120, 87, 0.34) !important;
        }
        [data-testid="stTab"][aria-selected="true"]:hover,
        [data-testid="stTab"][data-selected="true"]:hover {
            color: #ffffff !important;
        }
        [data-testid="stTab"] .react-aria-SelectionIndicator {
            display: none !important;
        }
        [data-testid="stTab"] p,
        [data-testid="stTab"] span,
        [data-testid="stTab"] div {
            color: inherit !important;
            font-weight: inherit !important;
            font-size: inherit !important;
            margin: 0 !important;
        }
        [data-testid="stForm"] [data-testid="stTabs"] [role="tablist"] {
            background: #eefaf3 !important;
            padding: 5px 6px !important;
            border-radius: 11px !important;
            border: 1px solid #a7f3d0 !important;
            box-shadow: none !important;
            gap: 5px !important;
        }
        [data-testid="stForm"] [data-testid="stTab"] {
            min-height: 32px !important;
            padding: 5px 11px !important;
            font-size: 0.79rem !important;
            border-radius: 8px !important;
        }
        [data-testid="stTabsScrollLeft"],
        [data-testid="stTabsScrollRight"] {
            background: #ecfdf5 !important;
            border: 1px solid #6ee7b7 !important;
            color: #064e3b !important;
            border-radius: 999px !important;
        }
        [data-testid="stMainBlockContainer"] [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #bbf7d0;
            border-radius: 10px;
            padding: 10px 12px;
            box-shadow: 0 2px 8px rgba(6, 78, 59, 0.05);
        }
        [data-testid="stPlotlyChart"] {
            background: #ffffff;
            border: 1px solid #bbf7d0;
            border-radius: 12px;
            padding: 6px 8px;
            box-shadow: 0 3px 12px rgba(6, 78, 59, 0.05);
        }
        .viva-flow {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 8px;
            margin: 6px 0 12px 0;
        }
        .viva-step {
            background: #e3f5eb;
            border: 1px solid #a7f3d0;
            border-radius: 10px;
            padding: 7px 10px;
            font-size: 0.77rem;
            color: #064e3b;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 7px;
        }
        .viva-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 20px;
            height: 20px;
            border-radius: 999px;
            background: #059669;
            color: #ffffff;
            font-size: 0.72rem;
            font-weight: 700;
            flex-shrink: 0;
        }
        .index-chip-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 7px;
            margin: 8px 0 10px 0;
        }
        .index-chip {
            background: linear-gradient(145deg, #05261a 0%, #093a27 100%);
            border: 1px solid rgba(52, 211, 153, 0.35);
            border-radius: 10px;
            padding: 7px 8px;
            text-align: center;
        }
        .index-chip-lbl {
            font-size: 0.67rem;
            color: #a7f3d0;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .index-chip-val {
            font-size: 0.98rem;
            color: #ffffff;
            font-weight: 700;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            margin-top: 1px;
        }
        .verdict-card {
            background: linear-gradient(135deg, #032116 0%, #064e3b 60%, #047857 100%);
            border: 1px solid rgba(52, 211, 153, 0.45);
            border-radius: 14px;
            padding: 15px 18px;
            color: #ecfdf5;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            box-shadow: 0 10px 24px rgba(4, 47, 33, 0.22);
            margin-bottom: 10px;
            flex-wrap: wrap;
        }
        .verdict-eyebrow {
            font-size: 0.7rem;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #6ee7b7;
            font-weight: 700;
            margin: 0;
        }
        .verdict-title {
            font-size: 1.55rem;
            font-weight: 800;
            color: #ffffff;
            margin: 2px 0 0 0;
            line-height: 1.15;
        }
        .verdict-sub {
            font-size: 0.78rem;
            color: #d1fae5;
            margin: 3px 0 0 0;
        }
        .verdict-right {
            text-align: right;
        }
        .verdict-conf {
            font-size: 1.85rem;
            font-weight: 800;
            color: #34d399;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            line-height: 1.05;
        }
        .verdict-badge {
            display: inline-block;
            margin-top: 4px;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.7rem;
            font-weight: 700;
            background: rgba(52, 211, 153, 0.2);
            border: 1px solid rgba(110, 231, 183, 0.5);
            color: #ecfdf5;
        }
        .verdict-badge.warn {
            background: rgba(245, 158, 11, 0.25);
            border-color: rgba(251, 191, 36, 0.65);
            color: #fef3c7;
        }
        .consensus-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin: 12px 0 8px 0;
        }
        .consensus-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #062317;
            margin: 0;
        }
        .consensus-pill {
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            background: #d1fae5;
            color: #065f46;
            border: 1px solid #34d399;
        }
        .consensus-pill.split {
            background: #fef3c7;
            color: #92400e;
            border-color: #f59e0b;
        }
        .consensus-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 9px;
            margin-bottom: 12px;
        }
        .consensus-card {
            background: linear-gradient(155deg, #ffffff 0%, #f1fbf5 100%);
            border: 1px solid #a7f3d0;
            border-radius: 12px;
            padding: 10px 12px;
            box-shadow: 0 3px 10px rgba(6, 78, 59, 0.05);
            min-width: 0;
            overflow: hidden;
        }
        .consensus-card.dissent {
            background: #fffbeb;
            border-color: #fcd34d;
        }
        .consensus-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 6px;
        }
        .consensus-model {
            font-size: 0.85rem;
            font-weight: 700;
            color: #062317;
        }
        .consensus-fam {
            font-size: 0.7rem;
            color: #047857;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .vote-badge {
            font-size: 0.68rem;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 999px;
            background: #dcfce7;
            color: #065f46;
            border: 1px solid #6ee7b7;
            white-space: nowrap;
        }
        .vote-badge.dissent {
            background: #fef3c7;
            color: #92400e;
            border-color: #fbbf24;
        }
        .consensus-bar-track {
            width: 100%;
            height: 7px;
            border-radius: 999px;
            background: #d1fae5;
            overflow: hidden;
            margin: 6px 0 4px 0;
        }
        .consensus-bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #059669 0%, #34d399 100%);
        }
        .consensus-bar-fill.dissent {
            background: linear-gradient(90deg, #d97706 0%, #fbbf24 100%);
        }
        .consensus-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.72rem;
            color: #065f46;
            font-weight: 600;
        }
        .fao-card {
            background: linear-gradient(145deg, #042015 0%, #073524 100%);
            border: 1px solid rgba(52, 211, 153, 0.35);
            border-radius: 13px;
            padding: 13px 15px;
            color: #ecfdf5;
            margin-top: 8px;
        }
        .fao-eyebrow {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #6ee7b7;
            font-weight: 700;
            margin: 0 0 6px 0;
        }
        .fao-metrics {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 8px;
        }
        .fao-tile {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(52, 211, 153, 0.3);
            border-radius: 10px;
            padding: 8px 11px;
        }
        .fao-tile-lbl {
            font-size: 0.69rem;
            color: #a7f3d0;
            font-weight: 600;
        }
        .fao-tile-val {
            font-size: 1.15rem;
            color: #ffffff;
            font-weight: 800;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            margin-top: 2px;
        }
        .fao-rec {
            font-size: 0.79rem;
            color: #d1fae5;
            line-height: 1.4;
            margin: 0;
        }
        @media (max-width: 900px) {
            .viva-flow, .consensus-grid, .index-chip-grid, .fao-metrics {
                grid-template-columns: 1fr 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header(lang: str = "en") -> None:
    logo_uri = load_image_data_uri(LOGO_JPG_PATH)
    img_html = f'<div class="brand-logo-box"><img src="{logo_uri}" width="64" height="64" style="border-radius:8px;" alt="AgriSense ML" /></div>' if logo_uri else ""
    st.markdown(
        f"""
        <div class="brand-bar">
            {img_html}
            <div>
                <p class="brand-title">AgriSense ML</p>
                <p class="brand-sub">{tr(lang, "brand_sub")}</p>
                <span class="pill">{tr(lang, "brand_pill")}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _rebuild_tuned_artifacts():
    """Deterministically refit tuned pipelines from saved params if cross-OS joblib unpickling fails."""
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.svm import SVC
    from src.preprocessing import build_feature_pipeline

    splits = load_spatial_splits()
    tune_df = pd.read_csv(REPORTS_DIR / "tuning_before_after.csv")
    best_params_map = {}
    for _, row in tune_df.iterrows():
        raw_p = json.loads(row["best_params"])
        clean_p = {}
        for k, v in raw_p.items():
            key = k.replace("clf__", "")
            clean_p[key] = tuple(v) if key == "hidden_layer_sizes" and isinstance(v, list) else v
        best_params_map[row["model_name"]] = clean_p

    builders = {
        "RandomForest": lambda p: RandomForestClassifier(random_state=42, n_jobs=1, **p),
        "LightGBM": lambda p: LGBMClassifier(random_state=42, n_jobs=1, verbose=-1, **p),
        "SVC_RBF": lambda p: SVC(kernel="rbf", probability=True, random_state=42, **p),
        "MLPClassifier": lambda p: MLPClassifier(max_iter=350, early_stopping=True, random_state=42, **p),
    }

    tuned_dict = {}
    for name, fn in builders.items():
        pipe = Pipeline([("prep", build_feature_pipeline()), ("clf", fn(best_params_map.get(name, {})))])
        pipe.fit(splits.X_train, splits.y_train)
        tuned_dict[name] = pipe

    voting_est = VotingClassifier(
        estimators=[
            ("rf", tuned_dict["RandomForest"].named_steps["clf"]),
            ("lgb", tuned_dict["LightGBM"].named_steps["clf"]),
            ("svc", tuned_dict["SVC_RBF"].named_steps["clf"]),
        ],
        voting="soft",
        n_jobs=1,
    )
    voting_pipe = Pipeline([("prep", build_feature_pipeline()), ("clf", voting_est)])
    voting_pipe.fit(splits.X_train, splits.y_train)
    tuned_dict["VotingEnsemble"] = voting_pipe

    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    best_key = metadata.get("selected_key", "RandomForest")
    best_pipe = tuned_dict.get(best_key, tuned_dict["RandomForest"])

    X_train_t = best_pipe.named_steps["prep"].transform(splits.X_train)
    bg_data = shap.kmeans(X_train_t, 40).data
    return best_pipe, tuned_dict, metadata, bg_data


@st.cache_resource
def load_ml_artifacts():
    metadata = json.loads((MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    try:
        best_pipe = joblib.load(MODELS_DIR / "best_pipeline.joblib")
        tuned_dict = joblib.load(MODELS_DIR / "tuned_pipelines.joblib") if (MODELS_DIR / "tuned_pipelines.joblib").exists() else {}
        bg_data = joblib.load(MODELS_DIR / "shap_background.joblib") if (MODELS_DIR / "shap_background.joblib").exists() else None
        smoke_df = pd.DataFrame([get_presets()[0]["features"]])
        _ = best_pipe.predict_proba(smoke_df)
        for m in tuned_dict.values():
            _ = m.predict_proba(smoke_df)
        if bg_data is None:
            raise ValueError("Missing SHAP background matrix")
        return best_pipe, tuned_dict, metadata, bg_data
    except Exception:
        return _rebuild_tuned_artifacts()


@st.cache_data
def load_holdout_eval_data():
    splits = load_spatial_splits()
    return splits.X_test, splits.y_test


def explain_single_prediction(pipeline, bg_data, input_df: pd.DataFrame, pred_idx: int) -> pd.DataFrame:
    """Compute top-10 local SHAP feature contributions for a single input row."""
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    feature_names = get_engineered_feature_names()
    x_trans = prep.transform(input_df)

    clf_name = type(clf).__name__
    if clf_name in {"RandomForestClassifier", "ExtraTreesClassifier", "LGBMClassifier", "XGBClassifier", "DecisionTreeClassifier"}:
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(x_trans)
    else:
        explainer = shap.KernelExplainer(clf.predict_proba, bg_data)
        raw_vals = explainer.shap_values(x_trans, nsamples=80)

    if isinstance(raw_vals, list):
        vals = np.asarray(raw_vals[pred_idx])[0]
    else:
        arr = np.asarray(raw_vals)
        vals = arr[0, :, pred_idx] if arr.ndim == 3 else arr[0]

    df_exp = pd.DataFrame({"Feature": feature_names, "SHAP Impact": vals})
    df_exp["abs_impact"] = df_exp["SHAP Impact"].abs()
    return df_exp.sort_values("abs_impact", ascending=False).head(10).sort_values("SHAP Impact")


def summarize_shap_plain_english(shap_df: pd.DataFrame, pred_label: str) -> str:
    """Turn top SHAP contributions into a concise plain-English viva explanation."""
    top_pos = shap_df[shap_df["SHAP Impact"] > 0].sort_values("SHAP Impact", ascending=False).head(2)
    top_neg = shap_df[shap_df["SHAP Impact"] < 0].sort_values("SHAP Impact", ascending=True).head(1)
    pos_txt = ", ".join(f"`{r['Feature']}` ({r['SHAP Impact']:+.3f})" for _, r in top_pos.iterrows())
    msg = f"Model predicted **{pred_label}** mainly because {pos_txt or 'overall spectral balance'} pushed strongly toward `{pred_label}`."
    if not top_neg.empty:
        nr = top_neg.iloc[0]
        msg += f" Only `{nr['Feature']}` ({nr['SHAP Impact']:+.3f}) slightly pulled away from this class."
    return msg


def run_consensus_votes(tuned_dict: dict, input_df: pd.DataFrame, primary_label: str) -> tuple[pd.DataFrame, int]:
    """Evaluate 4 diverse ML families on the same input row."""
    rows = []
    for m_key, fam_lbl in CONSENSUS_MODELS:
        if m_key in tuned_dict:
            mp = int(tuned_dict[m_key].predict(input_df)[0])
            mprob = float(tuned_dict[m_key].predict_proba(input_df)[0][mp] * 100)
            rows.append({"Model": m_key, "Family": fam_lbl, "Vote": CLASS_NAMES[mp], "Confidence (%)": round(mprob, 1)})
    cons_df = pd.DataFrame(rows)
    agree = int((cons_df["Vote"] == primary_label).sum()) if not cons_df.empty else 0
    return cons_df, agree


def render_auth_page() -> None:
    """Render clean Login and Register interface backed by local SQLite."""
    _, col_c, _ = st.columns([1, 1.25, 1])
    with col_c:
        if LOGO_JPG_PATH.exists():
            c_l, c_m, c_r = st.columns([1, 1.2, 1])
            c_m.image(str(LOGO_JPG_PATH), width=170)

        st.subheader("Sign In to AgriSense ML")
        st.caption("Authenticate to access live ML predictions, 4-family consensus, Godagari maps, and saved history.")
        tab_in, tab_up = st.tabs(["Sign In", "Create Account"])

        with tab_in:
            with st.form("login_form"):
                email = st.text_input("Email", placeholder="demo@agrisense.local")
                password = st.text_input("Password", type="password", placeholder="••••••••")
                if st.form_submit_button("Sign In", use_container_width=True, type="primary"):
                    user = authenticate_user(email, password)
                    if user:
                        st.session_state["user"] = user
                        st.rerun()
                    else:
                        st.error("Invalid email or password.")
            st.info("Demo Account: `demo@agrisense.local` / `demo1234`")

        with tab_up:
            with st.form("register_form"):
                full_name = st.text_input("Full Name")
                reg_email = st.text_input("Email")
                role = st.selectbox("Role", ["Farmer", "Agronomist", "Student / Evaluator"])
                reg_pass = st.text_input("Password (min 4 chars)", type="password")
                if st.form_submit_button("Register Account", use_container_width=True):
                    ok, msg = register_user(full_name, reg_email, reg_pass, role)
                    st.success(msg) if ok else st.error(msg)

        if st.button("Replay Particle Intro", use_container_width=True, key="replay_intro_btn"):
            st.session_state["intro_done"] = False
            st.rerun()


def render_kpi_strip(metadata: dict, eval_sum: dict, lang: str = "en") -> None:
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (tr(lang, "kpi_1"), f"{metadata['test_accuracy_pct']:.2f}%"),
        (tr(lang, "kpi_2"), f"{eval_sum.get('pure_interior_acc_pct', 94.37):.2f}%"),
        (tr(lang, "kpi_3"), tr(lang, "kpi_3_val")),
        (tr(lang, "kpi_4"), metadata["selected_model"]),
    ]
    for col, (lbl, val) in zip([c1, c2, c3, c4], cards):
        col.markdown(
            f'<div class="kpi-card"><p class="kpi-label">{lbl}</p><p class="kpi-val">{val}</p></div>',
            unsafe_allow_html=True,
        )


def render_predictor_tab(user: dict, best_pipe, tuned_dict: dict, bg_data, presets: list[dict], lang: str = "en") -> None:
    steps = tr(lang, "steps")
    st.subheader(tr(lang, "pred_title"))
    st.markdown(
        f"""
        <div class="viva-flow">
            <div class="viva-step"><span class="viva-num">1</span>{steps[0]}</div>
            <div class="viva-step"><span class="viva-num">2</span>{steps[1]}</div>
            <div class="viva-step"><span class="viva-num">3</span>{steps[2]}</div>
            <div class="viva-step"><span class="viva-num">4</span>{steps[3]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = presets[0]["name"]

    st.caption(tr(lang, "presets_caption"))
    btn_cols = st.columns(4)
    for col, (full_name, short_lbl) in zip(btn_cols, PRESET_LABELS.get(lang, PRESET_LABELS["en"])):
        is_active = st.session_state["active_preset"] == full_name
        if col.button(short_lbl, key=f"btn_{full_name}", type="primary" if is_active else "secondary", use_container_width=True):
            st.session_state["active_preset"] = full_name
            st.rerun()

    selected_name = st.session_state["active_preset"]
    preset = next(p for p in presets if p["name"] == selected_name)
    defaults = preset["features"]
    slug = selected_name.split()[0].lower()

    col_in, col_out = st.columns([1.0, 1.28])

    with col_in:
        scen_title, scen_desc = preset_banner_text(preset, lang)
        st.info(f"**{tr(lang, 'active_scenario')}:** {scen_title}  \n_{scen_desc}_")
        auto_sync = st.checkbox(
            tr(lang, "auto_sync"),
            value=True,
            help=tr(lang, "auto_sync_help"),
        )

        with st.form("prediction_form"):
            ftabs = tr(lang, "form_tabs")
            in_t1, in_t2, in_t3 = st.tabs(ftabs)
            with in_t1:
                r1c1, r1c2 = st.columns(2)
                b02 = r1c1.slider("Blue (B02)", 0.05, 0.45, float(defaults["Blue_B02"]), 0.005, key=f"{slug}_b02")
                b03 = r1c2.slider("Green (B03)", 0.05, 0.45, float(defaults["Green_B03"]), 0.005, key=f"{slug}_b03")
                r2c1, r2c2 = st.columns(2)
                b04 = r2c1.slider("Red (B04)", 0.05, 0.45, float(defaults["Red_B04"]), 0.005, key=f"{slug}_b04")
                b08 = r2c2.slider("NIR (B08)", 0.05, 0.65, float(defaults["NIR_B08"]), 0.005, key=f"{slug}_b08")
                b11 = st.slider("SWIR-1 (B11)", 0.05, 0.65, float(defaults["SWIR1_B11"]), 0.005, key=f"{slug}_b11")

            with in_t2:
                st.caption("Active when Physics Auto-Sync is unchecked:")
                i1c1, i1c2 = st.columns(2)
                ndvi = i1c1.slider("NDVI (Rabi)", -0.5, 0.9, float(defaults["NDVI_Rabi"]), 0.01, key=f"{slug}_ndvi")
                ndwi = i1c2.slider("NDWI (McFeeters)", -0.7, 0.7, float(defaults["NDWI_McFeeters"]), 0.01, key=f"{slug}_ndwi")
                i2c1, i2c2 = st.columns(2)
                ndmi = i2c1.slider("NDMI (Moisture)", -0.5, 0.6, float(defaults["NDMI_Moisture"]), 0.01, key=f"{slug}_ndmi")
                evi = i2c2.slider("EVI (Rabi)", -0.4, 0.9, float(defaults["EVI_Rabi"]), 0.01, key=f"{slug}_evi")
                i3c1, i3c2 = st.columns(2)
                ndbi = i3c1.slider("NDBI (Built-Up)", -0.6, 0.6, float(defaults["NDBI_Rabi"]), 0.01, key=f"{slug}_ndbi")
                bsi = i3c2.slider("BSI (Bare Soil)", -0.5, 0.5, float(defaults["BSI_Rabi"]), 0.01, key=f"{slug}_bsi")

            with in_t3:
                s1c1, s1c2 = st.columns(2)
                delta_ndvi = s1c1.slider("Delta NDVI (Kh−Ra)", -0.6, 0.6, float(defaults["Delta_NDVI_Kharif_Rabi"]), 0.01, key=f"{slug}_dndvi")
                ndvi_min = s1c2.slider("NDVI Seasonal Min", -0.5, 0.6, float(defaults["NDVI_Seasonal_Min"]), 0.01, key=f"{slug}_nmin")
                s2c1, s2c2 = st.columns(2)
                ndvi_max = s2c1.slider("NDVI Seasonal Max", -0.2, 0.9, float(defaults["NDVI_Seasonal_Max"]), 0.01, key=f"{slug}_nmax")
                ndvi_amp = s2c2.slider("NDVI Amplitude", 0.0, 0.9, float(defaults["NDVI_Seasonal_Amplitude"]), 0.01, key=f"{slug}_namp")
                s3c1, s3c2 = st.columns(2)
                ndvi_std = s3c1.slider("NDVI Seasonal Std", 0.0, 0.35, float(defaults["NDVI_Seasonal_Std"]), 0.005, key=f"{slug}_nstd")
                ndmi_mean = s3c2.slider("NDMI Seasonal Mean", -0.4, 0.5, float(defaults["NDMI_Seasonal_Mean"]), 0.01, key=f"{slug}_ndmean")

                p_c1, p_c2 = st.columns(2)
                plot_area_ha = p_c1.number_input("Plot Area (ha)", 0.1, 500.0, 2.4, 0.2, key=f"{slug}_area")
                pump_cost = p_c2.number_input("Water Cost (BDT/m³)", 0.5, 20.0, 3.5, 0.5, key=f"{slug}_cost")
                crop_sys = st.selectbox(
                    "Cropping System",
                    ["Boro Rice Monoculture", "Diversified Rotation (Wheat -> Aus -> Aman)"],
                    key=f"{slug}_sys",
                )

            run_btn = st.form_submit_button(tr(lang, "run_btn"), type="primary", use_container_width=True)

        row_values = dict(defaults)
        row_values.update({
            "Blue_B02": b02, "Green_B03": b03, "Red_B04": b04, "NIR_B08": b08, "SWIR1_B11": b11,
            "Delta_NDVI_Kharif_Rabi": delta_ndvi, "NDVI_Seasonal_Min": ndvi_min,
            "NDVI_Seasonal_Max": ndvi_max, "NDVI_Seasonal_Amplitude": ndvi_amp,
            "NDVI_Seasonal_Std": ndvi_std, "NDMI_Seasonal_Mean": ndmi_mean,
        })
        if auto_sync:
            row_values.update(derive_indices_from_bands(b02, b03, b04, b08, b11))
        else:
            row_values.update({
                "NDVI_Rabi": ndvi, "NDWI_McFeeters": ndwi, "NDMI_Moisture": ndmi,
                "EVI_Rabi": evi, "NDBI_Rabi": ndbi, "BSI_Rabi": bsi,
            })

        st.caption(tr(lang, "live_indices_derived") if auto_sync else tr(lang, "live_indices_manual"))
        st.markdown(
            f"""
            <div class="index-chip-grid">
                <div class="index-chip"><div class="index-chip-lbl">NDVI</div><div class="index-chip-val">{row_values['NDVI_Rabi']:+.2f}</div></div>
                <div class="index-chip"><div class="index-chip-lbl">NDWI</div><div class="index-chip-val">{row_values['NDWI_McFeeters']:+.2f}</div></div>
                <div class="index-chip"><div class="index-chip-lbl">NDMI</div><div class="index-chip-val">{row_values['NDMI_Moisture']:+.2f}</div></div>
                <div class="index-chip"><div class="index-chip-lbl">NDBI</div><div class="index-chip-val">{row_values['NDBI_Rabi']:+.2f}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    input_df = pd.DataFrame([[row_values[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    pred_idx = int(best_pipe.predict(input_df)[0])
    probs = best_pipe.predict_proba(input_df)[0]
    pred_label = CLASS_NAMES[pred_idx]
    conf_pct = float(probs[pred_idx] * 100)
    prob_dict = {CLASS_NAMES[i]: round(float(probs[i] * 100), 2) for i in range(4)}

    with col_in:
        st.plotly_chart(chart_spectral_signature(b02, b03, b04, b08, b11, pred_label), use_container_width=True)

    if run_btn:
        save_prediction_log(user["id"], selected_name, pred_label, conf_pct, prob_dict, row_values)
        st.toast(tr(lang, "logged_toast"))

    impact = compute_irrigation_impact(pred_label, plot_area_ha, crop_sys)
    agree_count, total_fam = 0, 0

    with col_out:
        icon_sym, class_desc = class_meta(lang, pred_label)
        disp_cls = display_class_name(lang, pred_label)
        if conf_pct >= 85.0:
            cert_lbl, cert_cls = tr(lang, "cert_high"), ""
        elif conf_pct >= 65.0:
            cert_lbl, cert_cls = tr(lang, "cert_mod"), ""
        else:
            cert_lbl, cert_cls = tr(lang, "cert_low"), "warn"

        st.markdown(
            f"""
            <div class="verdict-card">
                <div>
                    <p class="verdict-eyebrow">{tr(lang, "verdict_eyebrow")}</p>
                    <p class="verdict-title">{icon_sym} {disp_cls}</p>
                    <p class="verdict-sub">{class_desc}</p>
                </div>
                <div class="verdict-right">
                    <div class="verdict-conf">{conf_pct:.1f}%</div>
                    <span class="verdict-badge {cert_cls}">{cert_lbl}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if conf_pct < 65.0:
            st.warning(tr(lang, "low_conf_warn"))

        st.plotly_chart(chart_class_probabilities(prob_dict, pred_label), use_container_width=True)

        if tuned_dict:
            cons_df, agree_count = run_consensus_votes(tuned_dict, input_df, pred_label)
            total_fam = len(cons_df)
            pill_lbl = f"{agree_count}/{total_fam} {tr(lang, 'cons_unanimous')}" if agree_count == total_fam else f"{agree_count}/{total_fam} {tr(lang, 'cons_majority')}"
            pill_cls = "" if agree_count == total_fam else "split"
            cards_html = []
            for _, row in cons_df.iterrows():
                matched = row["Vote"] == pred_label
                d_cls = "" if matched else "dissent"
                v_txt = tr(lang, "agree_txt") if matched else tr(lang, "dissent_txt")
                conf_w = max(4.0, min(100.0, float(row["Confidence (%)"])))
                cards_html.append(
                    f'<div class="consensus-card {d_cls}">'
                    f'<div class="consensus-top"><span class="consensus-model">{row["Model"]}</span>'
                    f'<span class="vote-badge {d_cls}">{v_txt}</span></div>'
                    f'<div class="consensus-fam">{row["Family"]}</div>'
                    f'<div class="consensus-bar-track"><div class="consensus-bar-fill {d_cls}" style="width:{conf_w:.1f}%;"></div></div>'
                    f'<div class="consensus-meta"><span>{tr(lang, "vote_lbl")}: {row["Vote"]}</span><span>{row["Confidence (%)"]:.1f}%</span></div>'
                    f'</div>'
                )
            st.markdown(
                f'<div class="consensus-head"><p class="consensus-title">{tr(lang, "cons_title")}</p>'
                f'<span class="consensus-pill {pill_cls}">{pill_lbl}</span></div>'
                f'<div class="consensus-grid">{"".join(cards_html)}</div>',
                unsafe_allow_html=True,
            )

        shap_df = explain_single_prediction(best_pipe, bg_data, input_df, pred_idx)
        st.plotly_chart(chart_live_shap_bars(shap_df, pred_label), use_container_width=True)
        st.info(summarize_shap_bilingual(shap_df, pred_label, lang))

        fao_rec_txt = format_fao_rec_bilingual(impact, pred_label, plot_area_ha, lang)
        if impact["is_cropland"]:
            fao_metrics_html = (
                f'<div class="fao-metrics">'
                f'<div class="fao-tile"><div class="fao-tile-lbl">{tr(lang, "fao_net")} ({plot_area_ha:.1f} ha)</div>'
                f'<div class="fao-tile-val">{impact["total_water_m3"]:,.0f} m³</div></div>'
                f'<div class="fao-tile"><div class="fao-tile-lbl">{tr(lang, "fao_save")}</div>'
                f'<div class="fao-tile-val">{impact["potential_savings_m3"]:,.0f} m³ ({impact["savings_pct"]}%)</div></div>'
                f'</div>'
            )
        else:
            fao_metrics_html = ""
        st.markdown(
            f'<div class="fao-card"><p class="fao-eyebrow">{tr(lang, "fao_title")}</p>'
            f'{fao_metrics_html}<p class="fao-rec">{fao_rec_txt}</p></div>',
            unsafe_allow_html=True,
        )

    voice_ctx = build_voice_context(
        lang, pred_label, conf_pct, agree_count, total_fam or 4, shap_df, impact, plot_area_ha
    )
    render_voice_assistant(voice_ctx)

    with st.expander(tr(lang, "sim_expander"), expanded=False):
        crop_df = simulate_godagari_crops(plot_area_ha, pump_cost)
        g_c1, g_c2 = st.columns([1.15, 1])
        g_c1.plotly_chart(chart_godagari_crop_water(crop_df), use_container_width=True)
        g_c2.dataframe(crop_df, use_container_width=True, hide_index=True)

    with st.expander(tr(lang, "api_expander"), expanded=False):
        st.code("uvicorn api:app --host 127.0.0.1 --port 8000", language="powershell")
        api_c1, api_c2 = st.columns(2)
        api_c1.markdown("**Sample Request Payload**")
        api_c1.json({**{k: round(float(v), 4) for k, v in row_values.items()}, "area_ha": plot_area_ha, "cropping_system": crop_sys})
        api_c2.markdown("**Live JSON Response**")
        api_c2.json({"predicted_class": pred_label, "confidence_pct": round(conf_pct, 2), "probabilities_pct": prob_dict, "fao56_agronomy": impact})


def render_comparator_tab(best_pipe, tuned_dict: dict, bg_data, presets: list[dict]) -> None:
    st.subheader("Side-by-Side Field Scenario Comparator")
    st.caption("Compare two Barind field conditions simultaneously—including optional drought/moisture stress simulation on Scenario B.")

    preset_names = [p["name"] for p in presets]
    s_c1, s_c2, s_c3 = st.columns([1.2, 1.2, 1])
    name_a = s_c1.selectbox("Scenario A (Baseline Field)", preset_names, index=0)
    name_b = s_c2.selectbox("Scenario B (Comparison Field)", preset_names, index=1)
    stress_shift = s_c3.slider("Scenario B Moisture/NIR Shift (%)", -40, 40, 0, 5)

    p_a = next(p for p in presets if p["name"] == name_a)
    p_b = next(p for p in presets if p["name"] == name_b)

    feats_a = dict(p_a["features"])
    feats_b = dict(p_b["features"])
    if stress_shift != 0:
        factor = 1.0 + (stress_shift / 100.0)
        feats_b["NIR_B08"] = round(max(0.05, min(0.65, feats_b["NIR_B08"] * factor)), 4)
        feats_b["NDMI_Moisture"] = round(max(-0.5, min(0.6, feats_b["NDMI_Moisture"] + (stress_shift / 200.0))), 4)
        feats_b["NDVI_Rabi"] = round(max(-0.5, min(0.9, feats_b["NDVI_Rabi"] * factor)), 4)

    col_a, col_b = st.columns(2)
    for col, title, feats in [(col_a, f"Scenario A: {name_a}", feats_a), (col_b, f"Scenario B: {name_b}", feats_b)]:
        with col:
            df_in = pd.DataFrame([[feats[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
            idx = int(best_pipe.predict(df_in)[0])
            conf = float(best_pipe.predict_proba(df_in)[0][idx] * 100)
            lbl = CLASS_NAMES[idx]
            col.markdown(f"#### {title}")
            col.metric("Predicted Class", lbl, f"{conf:.1f}% confidence")
            if tuned_dict:
                cons_df, agree = run_consensus_votes(tuned_dict, df_in, lbl)
                col.caption(f"4-Family Consensus: **{agree}/{len(cons_df)}** agree")
            shap_df = explain_single_prediction(best_pipe, bg_data, df_in, idx)
            col.plotly_chart(chart_live_shap_bars(shap_df, lbl), use_container_width=True)


def render_map_and_batch_tab(best_pipe, bg_data) -> None:
    st.subheader("Space-to-Field Cartographic Navigator & Godagari Holdout Map")
    render_cartographic_navigator()

    st.divider()
    st.markdown("### Holdout Spatial Classification Map & Mixed-Boundary Error Inspector")
    map_path = REPORTS_DIR / "holdout_predictions_map.csv"
    X_test, y_test = load_holdout_eval_data()

    if map_path.exists():
        map_df = pd.read_csv(map_path)
        pure_mask = map_df["is_pure"].astype(bool)
        overall_acc = float(map_df["correct"].mean() * 100)
        pure_acc = float(map_df.loc[pure_mask, "correct"].mean() * 100)
        mixed_acc = float(map_df.loc[~pure_mask, "correct"].mean() * 100)
        total_err = int((~map_df["correct"]).sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Overall Holdout Acc", f"{overall_acc:.2f}%", f"{len(map_df)} pixels")
        k2.metric("Pure Interior Acc", f"{pure_acc:.2f}%", f"{int(pure_mask.sum())} pixels")
        k3.metric("Mixed Boundary Acc", f"{mixed_acc:.2f}%", f"{int((~pure_mask).sum())} pixels")
        k4.metric("Misclassified Pixels", f"{total_err}", f"{int((~map_df['correct'] & ~pure_mask).sum())} mixed")

        ctrl_1, ctrl_2 = st.columns([2, 1])
        view_mode = ctrl_1.radio(
            "Select Spatial Map Layer:",
            ["Predicted Class", "True Ground Truth", "Error Hotspots (Pure vs Mixed)"],
            horizontal=True,
        )
        basemap_style = ctrl_2.selectbox("Geographic Basemap Tiles:", ["carto-positron", "carto-darkmatter", "open-street-map"])

        err_df = map_df[~map_df["correct"]].copy()
        mixed_only = err_df[~err_df["is_pure"].astype(bool)]
        inspect_pool = mixed_only if not mixed_only.empty else err_df

        selected_err_idx = None
        if not inspect_pool.empty:
            selected_err_idx = st.selectbox(
                "Inspect Misclassified Boundary Pixel (highlight & explain via SHAP):",
                list(inspect_pool.index),
                format_func=lambda idx: (
                    f"Pixel #{idx} · True: {map_df.loc[idx, 'true_label']} -> "
                    f"Pred: {map_df.loc[idx, 'pred_label']} ({map_df.loc[idx, 'confidence_pct']:.1f}%)"
                ),
                key="inspect_err_pixel",
            )

        st.plotly_chart(
            chart_spatial_holdout_map(
                map_df,
                view_mode,
                basemap_style=basemap_style,
                highlight_idx=selected_err_idx if view_mode == "Error Hotspots (Pure vs Mixed)" else None,
            ),
            use_container_width=True,
        )

        if selected_err_idx is not None and selected_err_idx < len(X_test):
            with st.expander(f"SHAP Root-Cause Diagnosis for Misclassified Pixel #{selected_err_idx}", expanded=True):
                row_info = map_df.loc[selected_err_idx]
                pred_cls_id = int(row_info["y_pred"])
                shap_err = explain_single_prediction(best_pipe, bg_data, X_test.iloc[[selected_err_idx]], pred_cls_id)

                s_c1, s_c2 = st.columns([1.4, 1])
                s_c1.plotly_chart(chart_live_shap_bars(shap_err, f"{row_info['pred_label']} (Predicted)"), use_container_width=True)
                with s_c2:
                    pix_type = "Pure Interior" if bool(row_info["is_pure"]) else "Mixed Boundary"
                    st.warning(
                        f"**True Class:** `{row_info['true_label']}`  \n"
                        f"**Predicted Class:** `{row_info['pred_label']}` (`{row_info['confidence_pct']:.1f}%`)  \n"
                        f"**Pixel Type:** {pix_type} (row `{int(row_info['row'])}`, col `{int(row_info['col'])}`)"
                    )
                    st.markdown("**Top Confusing SHAP Drivers:**")
                    for _, d_row in shap_err.sort_values("abs_impact", ascending=False).head(4).iterrows():
                        direction = "pushed toward" if d_row["SHAP Impact"] >= 0 else "pushed against"
                        st.write(f"- `{d_row['Feature']}` ({d_row['SHAP Impact']:+.3f}): {direction} `{row_info['pred_label']}`")

    st.divider()
    st.markdown("### Batch Field CSV Analyzer (Godagari Multi-Pixel Inference)")
    sample_idx = y_test.groupby(y_test, group_keys=False).apply(lambda s: s.sample(n=min(15, len(s)), random_state=42)).index
    sample_batch = X_test.loc[sample_idx].sample(frac=1.0, random_state=42).reset_index(drop=True)
    sample_csv = sample_batch.to_csv(index=False).encode("utf-8")

    b_top1, b_top2 = st.columns([1, 2])
    b_top1.download_button("Download Sample Field CSV", sample_csv, "godagari_sample_60_pixels.csv", "text/csv", use_container_width=True)
    b_top2.caption("Includes 60 balanced Godagari Sentinel-2 test samples (without labels) ready for instant upload.")

    uploaded = st.file_uploader("Upload a Field CSV containing the 21 Sentinel-2 feature columns", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in FEATURE_COLUMNS if c not in batch_df.columns]
        if missing:
            st.error(f"Uploaded CSV is missing required columns: {missing[:5]}...")
            return

        X_batch = batch_df[FEATURE_COLUMNS]
        preds = best_pipe.predict(X_batch)
        probs = best_pipe.predict_proba(X_batch)

        out_df = batch_df.copy()
        out_df["predicted_class"] = [CLASS_NAMES[int(p)] for p in preds]
        out_df["confidence_pct"] = np.round(np.max(probs, axis=1) * 100, 2)

        counts = out_df["predicted_class"].value_counts().reset_index()
        counts.columns = ["Class", "Pixel Count"]
        cropland_pct = float((out_df["predicted_class"] == "Cropland").mean() * 100)
        mean_conf = float(out_df["confidence_pct"].mean())

        bk1, bk2, bk3 = st.columns(3)
        bk1.metric("Pixels Classified", len(out_df))
        bk2.metric("Predicted Cropland Share", f"{cropland_pct:.1f}%")
        bk3.metric("Mean Model Confidence", f"{mean_conf:.1f}%")

        b_c1, b_c2 = st.columns(2)
        b_c1.plotly_chart(chart_batch_distribution(counts), use_container_width=True)
        b_c2.plotly_chart(chart_batch_pie(counts), use_container_width=True)

        st.dataframe(out_df[["predicted_class", "confidence_pct"] + FEATURE_COLUMNS[:5]].head(20), use_container_width=True, hide_index=True)
        st.download_button(
            "Download Predictions CSV",
            out_df.to_csv(index=False).encode("utf-8"),
            "agrisense_batch_predictions.csv",
            "text/csv",
            type="primary",
        )


def render_history_tab(user: dict) -> None:
    st.subheader("Saved Prediction History & Analytics (Local SQLite)")
    history = get_user_history(user["id"], limit=100)
    if not history:
        st.info("No predictions logged yet. Click 'Run Prediction, Consensus & SHAP' in the first tab to log one.")
        return

    hist_df = pd.DataFrame(history)
    hk1, hk2, hk3 = st.columns(3)
    hk1.metric("Total Logged Runs", len(hist_df))
    hk2.metric("Cropland Share", f"{(hist_df['Predicted Class'] == 'Cropland').mean() * 100:.1f}%")
    hk3.metric("Mean Confidence", f"{hist_df['Confidence (%)'].mean():.1f}%")

    f_col1, f_col2, f_col3 = st.columns([1.4, 1, 1])
    cls_filter = f_col1.selectbox("Filter by Class:", ["All"] + list(CLASS_NAMES.values()))
    del_id = f_col2.number_input("Delete Log ID", min_value=1, step=1, value=int(hist_df.iloc[0]["ID"]))
    if f_col2.button("Delete Selected ID", use_container_width=True):
        if delete_prediction_log(user["id"], int(del_id)):
            st.success(f"Deleted log #{int(del_id)}.")
            st.rerun()
        else:
            st.warning("Log ID not found for your account.")

    if f_col3.button("Clear All My History", use_container_width=True):
        removed = clear_user_history(user["id"])
        st.success(f"Cleared {removed} log entries.")
        st.rerun()

    view_df = hist_df if cls_filter == "All" else hist_df[hist_df["Predicted Class"] == cls_filter]
    st.dataframe(view_df, use_container_width=True, hide_index=True)
    st.download_button("Export Filtered History CSV", view_df.to_csv(index=False).encode("utf-8"), "agrisense_ml_history.csv", "text/csv")


def render_eda_and_experiments_tab() -> None:
    st.subheader("EDA, Feature Ablation, Spatial Buffer & Error Inspector")
    if (REPORTS_DIR / "eda_summary.json").exists():
        eda_sum = json.loads((REPORTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Samples", f"{eda_sum['total_rows']:,}")
        m2.metric("Input Features", eda_sum["feature_count"])
        m3.metric("Missing / Duplicates", f"{eda_sum['total_missing_in_features']} / {eda_sum['duplicate_rows']}")
        m4.metric("Pure vs. Mixed Pixels", f"{eda_sum['pure_pixel_count']} / {eda_sum['mixed_pixel_count']}")

    if (REPORTS_DIR / "ablation_study.csv").exists():
        st.markdown("### Feature Ablation Study (Why Multi-Temporal Features Matter)")
        abl_df = pd.read_csv(REPORTS_DIR / "ablation_study.csv")
        c_a1, c_a2 = st.columns([1.2, 1])
        c_a1.plotly_chart(chart_ablation_study(abl_df), use_container_width=True)
        c_a2.dataframe(abl_df, use_container_width=True, hide_index=True)

    c_err1, c_err2 = st.columns(2)
    with c_err1:
        if (REPORTS_DIR / "spatial_buffer_results.csv").exists():
            st.markdown("### Spatial Buffer Sensitivity (Leakage Verification)")
            st.dataframe(pd.read_csv(REPORTS_DIR / "spatial_buffer_results.csv"), use_container_width=True, hide_index=True)
        if (REPORTS_DIR / "evaluation_summary.json").exists():
            ev = json.loads((REPORTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
            st.info(
                f"Pure Interior Centroids ({ev['pure_interior_n']}): **{ev['pure_interior_acc_pct']}%** accuracy vs. "
                f"Mixed Boundary Pixels ({ev['mixed_boundary_n']}): **{ev['mixed_boundary_acc_pct']}%** accuracy."
            )
    with c_err2:
        if (PLOTS_DIR / "shap_misclassified_sample.png").exists():
            st.markdown("### Misclassified Boundary Pixel SHAP Inspector")
            st.image(str(PLOTS_DIR / "shap_misclassified_sample.png"))

    with st.expander("View Full Missing/Outlier Table & Static EDA Plots"):
        if (REPORTS_DIR / "missing_and_outliers.csv").exists():
            st.dataframe(pd.read_csv(REPORTS_DIR / "missing_and_outliers.csv"), use_container_width=True, hide_index=True)
        p1, p2 = st.columns(2)
        if (PLOTS_DIR / "eda" / "correlation_heatmap.png").exists():
            p1.image(str(PLOTS_DIR / "eda" / "correlation_heatmap.png"), caption="21x21 Correlation Heatmap")
        if (PLOTS_DIR / "eda" / "feature_boxplots_outliers.png").exists():
            p2.image(str(PLOTS_DIR / "eda" / "feature_boxplots_outliers.png"), caption="Feature Distributions & Outliers")


def render_benchmark_tab(best_pipe) -> None:
    st.subheader("9-Model Benchmark (6 Families), Tuning & Interactive Diagnostics")
    if (REPORTS_DIR / "baseline_model_comparison.csv").exists():
        base_df = pd.read_csv(REPORTS_DIR / "baseline_model_comparison.csv")
        b_c1, b_c2 = st.columns([1.25, 1])
        b_c1.plotly_chart(chart_model_leaderboard(base_df), use_container_width=True)
        b_c2.plotly_chart(chart_model_radar(base_df), use_container_width=True)
        with st.expander("View Full 9-Model Numeric Table"):
            st.dataframe(base_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    if (REPORTS_DIR / "tuning_before_after.csv").exists():
        tune_df = pd.read_csv(REPORTS_DIR / "tuning_before_after.csv")
        c1.plotly_chart(chart_tuning_before_after(tune_df), use_container_width=True)

    X_test, y_test = load_holdout_eval_data()
    y_pred = best_pipe.predict(X_test)
    y_prob = best_pipe.predict_proba(X_test)
    c2.plotly_chart(chart_multiclass_roc(y_test, y_prob, "RandomForest (Tuned)"), use_container_width=True)

    c3, c4 = st.columns(2)
    c3.plotly_chart(chart_confusion_matrix_interactive(y_test, y_pred, "RandomForest (Tuned)"), use_container_width=True)
    if (REPORTS_DIR / "per_class_metrics.csv").exists():
        per_cls = pd.read_csv(REPORTS_DIR / "per_class_metrics.csv")
        c4.plotly_chart(chart_per_class_metrics(per_cls), use_container_width=True)

    if (PLOTS_DIR / "shap_summary_beeswarm.png").exists():
        with st.expander("View Global SHAP Summary Beeswarm & Permutation Importance", expanded=True):
            g1, g2 = st.columns([1.2, 1])
            g1.image(str(PLOTS_DIR / "shap_summary_beeswarm.png"), caption="Global SHAP Summary (Cropland)")
            if (REPORTS_DIR / "permutation_importance.csv").exists():
                g2.dataframe(pd.read_csv(REPORTS_DIR / "permutation_importance.csv").head(12), use_container_width=True, hide_index=True)


def render_user_panel(user: dict) -> None:
    best_pipe, tuned_dict, metadata, bg_data = load_ml_artifacts()
    presets = get_presets()
    eval_sum = json.loads((REPORTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8")) if (REPORTS_DIR / "evaluation_summary.json").exists() else {}

    with st.sidebar:
        if LOGO_JPG_PATH.exists():
            st.image(str(LOGO_JPG_PATH), width=130)
        st.markdown(f"### {user['full_name']}")
        lang = st.radio(
            "Language / ভাষা",
            ["en", "bn"],
            format_func=lambda code: "English" if code == "en" else "বাংলা (Bangla)",
            horizontal=True,
            key="lang",
        )
        st.write(f"**{tr(lang, 'role')}:** {user['role']}  \n**{tr(lang, 'email')}:** {user['email']}")
        st.divider()
        st.write(f"**{tr(lang, 'active_pipe')}:** `{metadata['selected_model']}`")
        st.metric(tr(lang, "holdout_acc"), f"{metadata['test_accuracy_pct']:.2f}%")
        st.metric(tr(lang, "roc_auc"), f"{metadata['test_roc_auc']:.4f}")
        st.divider()
        if st.button(tr(lang, "sign_out"), use_container_width=True):
            st.session_state.pop("user", None)
            st.rerun()

    render_kpi_strip(metadata, eval_sum, lang)

    t_pred, t_comp, t_map, t_hist, t_eda, t_bench, t_team = st.tabs(tr(lang, "tabs"))

    with t_pred:
        render_predictor_tab(user, best_pipe, tuned_dict, bg_data, presets, lang)
    with t_comp:
        render_comparator_tab(best_pipe, tuned_dict, bg_data, presets)
    with t_map:
        render_map_and_batch_tab(best_pipe, bg_data)
    with t_hist:
        render_history_tab(user)
    with t_eda:
        render_eda_and_experiments_tab()
    with t_bench:
        render_benchmark_tab(best_pipe)
    with t_team:
        st.subheader("Industry Relevance, Architecture & 5-Member Team Breakdown")
        st.markdown(
            """
            * **Problem:** High Barind Tract (`Godagari, AEZ-26`) groundwater declines by ~0.65 m/year due to intensive Boro paddy pumping.
            * **Actionable ML Solution:** Multi-temporal Sentinel-2 classification (`94.37%` accuracy on pure parcels) separates active cropland from mango orchards, water reserves, and settlements, enabling **FAO-56 water budgeting** (`41.6%` groundwater savings via diversified rotations) backed by transparent **SHAP** explanations and both **Streamlit + FastAPI** deployment.
            """
        )
        team_members = [
            {
                "Member": "Member 1",
                "Name": "Mynuddin Ahmed",
                "Student ID": "232-15-179",
                "Responsibility": "Industry problem and dataset",
                "Modules": "src/data_loader.py, src/agronomy.py",
                "Contribution (%)": "20%",
                "Photo": "mynuddin_ahmed.jpg",
            },
            {
                "Member": "Member 2",
                "Name": "Tanvir Kabir",
                "Student ID": "232-15-753",
                "Responsibility": "EDA and preprocessing",
                "Modules": "src/eda.py, src/preprocessing.py",
                "Contribution (%)": "20%",
                "Photo": "tanvir_kabir.jpg",
            },
            {
                "Member": "Member 3",
                "Name": "Rifah Sunjidah Remu",
                "Student ID": "232-15-130",
                "Responsibility": "Model development",
                "Modules": "src/train_models.py",
                "Contribution (%)": "20%",
                "Photo": "rifah_sunjidah_remu.jpg",
            },
            {
                "Member": "Member 4",
                "Name": "Sabbir Raihan",
                "Student ID": "232-15-382",
                "Responsibility": "Tuning and evaluation",
                "Modules": "src/tune_models.py, src/evaluate_and_explain.py, src/experiments.py",
                "Contribution (%)": "20%",
                "Photo": "sabbir_raihan.jpg",
            },
            {
                "Member": "Member 5",
                "Name": "Md Nazmus Sakib",
                "Student ID": "232-15-777",
                "Responsibility": "Application and integration",
                "Modules": "src/database.py, src/ui_charts.py, app.py, api.py",
                "Contribution (%)": "20%",
                "Photo": "md_nazmus_sakib.jpg",
            },
        ]
        st.markdown("### Group 02 — Team Members")
        cols = st.columns(5)
        for col, member in zip(cols, team_members):
            with col:
                photo_path = TEAM_DIR / member["Photo"]
                if photo_path.exists():
                    st.image(str(photo_path), width=135)
                st.markdown(f"**{member['Name']}**  \n`{member['Student ID']}`  \n_{member['Responsibility']}_")
        team_df = pd.DataFrame([
            {k: v for k, v in m.items() if k != "Photo"} for m in team_members
        ])
        st.table(team_df)


def main() -> None:
    init_db()
    inject_clean_styles()
    if not st.session_state.get("intro_done", False):
        if render_intro_preloader():
            st.session_state["intro_done"] = True
            st.rerun()
        return
    lang = st.session_state.get("lang", "en")
    render_brand_header(lang)
    if "user" not in st.session_state:
        render_auth_page()
    else:
        render_user_panel(st.session_state["user"])
    st.caption(tr(lang, "footer"))


if __name__ == "__main__":
    main()
