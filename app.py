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
from src.ui_charts import (
    chart_ablation_study,
    chart_batch_distribution,
    chart_batch_pie,
    chart_confusion_matrix_interactive,
    chart_godagari_crop_water,
    chart_live_shap_bars,
    chart_model_leaderboard,
    chart_model_radar,
    chart_multiclass_roc,
    chart_per_class_metrics,
    chart_spatial_holdout_map,
    chart_tuning_before_after,
)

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
        .kpi-label { font-size: 0.78rem; color: #065f46; margin: 0; font-weight: 600; }
        .kpi-val { font-size: 1.32rem; color: #022c22; margin: 2px 0 0 0; font-weight: 700; }
        [data-baseweb="tab-list"] {
            background: #dff3e8;
            padding: 5px 6px;
            border-radius: 12px;
            border: 1px solid #a7f3d0;
            gap: 4px;
        }
        [data-baseweb="tab"] {
            border-radius: 9px !important;
            padding: 6px 12px !important;
            color: #064e3b !important;
            font-weight: 600 !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #047857 0%, #10b981 100%) !important;
            color: #ffffff !important;
            box-shadow: 0 3px 10px rgba(5, 150, 105, 0.3) !important;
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
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header() -> None:
    logo_uri = load_image_data_uri(LOGO_JPG_PATH)
    img_html = f'<div class="brand-logo-box"><img src="{logo_uri}" width="64" height="64" style="border-radius:8px;" alt="AgriSense ML" /></div>' if logo_uri else ""
    st.markdown(
        f"""
        <div class="brand-bar">
            {img_html}
            <div>
                <p class="brand-title">AgriSense ML</p>
                <p class="brand-sub">Explainable Machine Learning Decision-Support for Smart Agriculture</p>
                <span class="pill">CSE431 Machine Learning · High Barind Tract Study · Daffodil International University</span>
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


def render_kpi_strip(metadata: dict, eval_sum: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    cards = [
        ("Spatial Holdout Accuracy", f"{metadata['test_accuracy_pct']:.2f}%"),
        ("Pure Interior Centroid Acc", f"{eval_sum.get('pure_interior_acc_pct', 94.37):.2f}%"),
        ("Models / Algorithm Families", "9 Models / 6 Families"),
        ("Primary Deployed Pipeline", metadata["selected_model"]),
    ]
    for col, (lbl, val) in zip([c1, c2, c3, c4], cards):
        col.markdown(
            f'<div class="kpi-card"><p class="kpi-label">{lbl}</p><p class="kpi-val">{val}</p></div>',
            unsafe_allow_html=True,
        )


def render_predictor_tab(user: dict, best_pipe, tuned_dict: dict, bg_data, presets: list[dict]) -> None:
    st.subheader("Live Predictor, 4-Family Consensus & Godagari Crop Simulator")

    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = presets[0]["name"]

    st.caption("1-Click High Barind Tract Field Presets:")
    btn_cols = st.columns(4)
    for col, (full_name, short_lbl) in zip(btn_cols, PRESET_SHORT_LABELS):
        is_active = st.session_state["active_preset"] == full_name
        if col.button(short_lbl, key=f"btn_{full_name}", type="primary" if is_active else "secondary", use_container_width=True):
            st.session_state["active_preset"] = full_name
            st.rerun()

    selected_name = st.session_state["active_preset"]
    preset = next(p for p in presets if p["name"] == selected_name)
    defaults = preset["features"]
    slug = selected_name.split()[0].lower()

    col_in, col_out = st.columns([1.02, 1.28])

    with col_in:
        st.info(f"**Active Scenario:** {selected_name}  \n_{preset['crop_context']}_")
        auto_sync = st.checkbox(
            "Physics Auto-Sync (compute indices from Sentinel-2 bands)",
            value=True,
            help="Automatically derives NDVI, NDWI, NDMI, EVI, NDBI, BSI, and MNDWI from B02-B11.",
        )

        with st.form("prediction_form"):
            in_t1, in_t2, in_t3 = st.tabs(["1. Bands", "2. Indices", "3. Seasonal & Plot"])
            with in_t1:
                b02 = st.slider("Blue (B02)", 0.05, 0.45, float(defaults["Blue_B02"]), 0.005, key=f"{slug}_b02")
                b03 = st.slider("Green (B03)", 0.05, 0.45, float(defaults["Green_B03"]), 0.005, key=f"{slug}_b03")
                b04 = st.slider("Red (B04)", 0.05, 0.45, float(defaults["Red_B04"]), 0.005, key=f"{slug}_b04")
                b08 = st.slider("NIR (B08)", 0.05, 0.65, float(defaults["NIR_B08"]), 0.005, key=f"{slug}_b08")
                b11 = st.slider("SWIR-1 (B11)", 0.05, 0.65, float(defaults["SWIR1_B11"]), 0.005, key=f"{slug}_b11")

            with in_t2:
                st.caption("Active when Physics Auto-Sync is unchecked:")
                ndvi = st.slider("NDVI (Rabi)", -0.5, 0.9, float(defaults["NDVI_Rabi"]), 0.01, key=f"{slug}_ndvi")
                ndwi = st.slider("NDWI (McFeeters)", -0.7, 0.7, float(defaults["NDWI_McFeeters"]), 0.01, key=f"{slug}_ndwi")
                ndmi = st.slider("NDMI (Moisture)", -0.5, 0.6, float(defaults["NDMI_Moisture"]), 0.01, key=f"{slug}_ndmi")
                evi = st.slider("EVI (Rabi)", -0.4, 0.9, float(defaults["EVI_Rabi"]), 0.01, key=f"{slug}_evi")
                ndbi = st.slider("NDBI (Built-Up)", -0.6, 0.6, float(defaults["NDBI_Rabi"]), 0.01, key=f"{slug}_ndbi")
                bsi = st.slider("BSI (Bare Soil)", -0.5, 0.5, float(defaults["BSI_Rabi"]), 0.01, key=f"{slug}_bsi")

            with in_t3:
                delta_ndvi = st.slider("Delta NDVI (Kharif - Rabi)", -0.6, 0.6, float(defaults["Delta_NDVI_Kharif_Rabi"]), 0.01, key=f"{slug}_dndvi")
                ndvi_min = st.slider("NDVI Seasonal Min", -0.5, 0.6, float(defaults["NDVI_Seasonal_Min"]), 0.01, key=f"{slug}_nmin")
                ndvi_max = st.slider("NDVI Seasonal Max", -0.2, 0.9, float(defaults["NDVI_Seasonal_Max"]), 0.01, key=f"{slug}_nmax")
                ndvi_amp = st.slider("NDVI Seasonal Amplitude", 0.0, 0.9, float(defaults["NDVI_Seasonal_Amplitude"]), 0.01, key=f"{slug}_namp")
                ndvi_std = st.slider("NDVI Seasonal Std", 0.0, 0.35, float(defaults["NDVI_Seasonal_Std"]), 0.005, key=f"{slug}_nstd")
                ndmi_mean = st.slider("NDMI Seasonal Mean", -0.4, 0.5, float(defaults["NDMI_Seasonal_Mean"]), 0.01, key=f"{slug}_ndmean")

                p_c1, p_c2 = st.columns(2)
                plot_area_ha = p_c1.number_input("Plot Area (ha)", 0.1, 500.0, 2.4, 0.2, key=f"{slug}_area")
                pump_cost = p_c2.number_input("Water Cost (BDT/m³)", 0.5, 20.0, 3.5, 0.5, key=f"{slug}_cost")
                crop_sys = st.selectbox(
                    "Cropping System",
                    ["Boro Rice Monoculture", "Diversified Rotation (Wheat -> Aus -> Aman)"],
                    key=f"{slug}_sys",
                )

            run_btn = st.form_submit_button("Run Prediction, Consensus & SHAP", type="primary", use_container_width=True)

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

    input_df = pd.DataFrame([[row_values[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    pred_idx = int(best_pipe.predict(input_df)[0])
    probs = best_pipe.predict_proba(input_df)[0]
    pred_label = CLASS_NAMES[pred_idx]
    conf_pct = float(probs[pred_idx] * 100)
    prob_dict = {CLASS_NAMES[i]: round(float(probs[i] * 100), 2) for i in range(4)}

    if run_btn:
        save_prediction_log(user["id"], selected_name, pred_label, conf_pct, prob_dict, row_values)
        st.toast("Prediction logged to SQLite history!")

    with col_out:
        st.success(f"**Primary Prediction:** `{pred_label}` ({conf_pct:.1f}% confidence)")
        if conf_pct < 65.0:
            st.warning("Low-confidence boundary signature detected; manual field verification recommended.")

        shap_df = explain_single_prediction(best_pipe, bg_data, input_df, pred_idx)
        st.plotly_chart(chart_live_shap_bars(shap_df, pred_label), use_container_width=True)
        st.info(summarize_shap_plain_english(shap_df, pred_label))

        if tuned_dict:
            cons_df, agree = run_consensus_votes(tuned_dict, input_df, pred_label)
            st.markdown(f"**Live 4-Family Model Consensus ({agree}/{len(cons_df)} agree)**")
            st.dataframe(cons_df, use_container_width=True, hide_index=True)

        impact = compute_irrigation_impact(pred_label, plot_area_ha, crop_sys)
        st.markdown("**FAO-56 Barind Irrigation Advisor**")
        if impact["is_cropland"]:
            m1, m2 = st.columns(2)
            m1.metric("Seasonal Net Irrigation", f"{impact['total_water_m3']:,.0f} m³")
            m2.metric("Groundwater Savings Potential", f"{impact['potential_savings_m3']:,.0f} m³ ({impact['savings_pct']}%)")
        st.caption(impact["recommendation"])

    with st.expander("Godagari 5-Crop What-If & Pumping Cost Simulator (BARC + FAO-56 Data)", expanded=False):
        crop_df = simulate_godagari_crops(plot_area_ha, pump_cost)
        g_c1, g_c2 = st.columns([1.15, 1])
        g_c1.plotly_chart(chart_godagari_crop_water(crop_df), use_container_width=True)
        g_c2.dataframe(crop_df, use_container_width=True, hide_index=True)

    with st.expander("Developer REST API Preview (FastAPI `POST /predict`)", expanded=False):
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
        st.write(f"**Role:** {user['role']}  \n**Email:** {user['email']}")
        st.divider()
        st.write(f"**Active Pipeline:** `{metadata['selected_model']}`")
        st.metric("Holdout Accuracy", f"{metadata['test_accuracy_pct']:.2f}%")
        st.metric("ROC-AUC (OvR)", f"{metadata['test_roc_auc']:.4f}")
        st.divider()
        if st.button("Sign Out", use_container_width=True):
            st.session_state.pop("user", None)
            st.rerun()

    render_kpi_strip(metadata, eval_sum)

    t_pred, t_comp, t_map, t_hist, t_eda, t_bench, t_team = st.tabs([
        "Live Predictor & Consensus",
        "Compare Scenarios",
        "Spatial Map & Batch CSV",
        "My History",
        "EDA, Ablation & Errors",
        "9-Model Benchmark & SHAP",
        "Industry & Team",
    ])

    with t_pred:
        render_predictor_tab(user, best_pipe, tuned_dict, bg_data, presets)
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
    render_brand_header()
    if "user" not in st.session_state:
        render_auth_page()
    else:
        render_user_panel(st.session_state["user"])
    st.caption("AgriSense ML · Explainable Smart Agriculture Platform (CSE431, Fall 2026)")


if __name__ == "__main__":
    main()
