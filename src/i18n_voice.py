"""Bilingual (English / Bangla) UI strings and zero-API-key Voice Assistant for AgriSense ML."""

import json
import streamlit.components.v1 as components

UI_VERSION = 3


CLASS_BN = {
    "Cropland": "ফসলি জমি (Cropland)",
    "Tree_Cover": "গাছপালা / আমবাগান (Tree_Cover)",
    "Permanent_Water": "স্থায়ী জলাশয় / পানি (Permanent_Water)",
    "Built_Up": "বসতি / স্থাপনা (Built_Up)",
}

CLASS_DESC = {
    "en": {
        "Cropland": ("🌾", "Active Irrigated Cropland · FAO-56 Priority"),
        "Tree_Cover": ("🥭", "Perennial Orchard / Canopy · Low Pumping Demand"),
        "Permanent_Water": ("💧", "Surface Water Body · Padma / Beel Reserve"),
        "Built_Up": ("🏘️", "Rural Homestead / Impervious Settlement"),
    },
    "bn": {
        "Cropland": ("🌾", "সক্রিয় সেচনির্ভর ফসলি জমি · FAO-56 অগ্রাধিকার"),
        "Tree_Cover": ("🥭", "বহুবর্ষজীবী আমবাগান / বৃক্ষরাজি · কম সেচ চাহিদা"),
        "Permanent_Water": ("💧", "স্থায়ী জলাশয় · পদ্মা / বিল পানির উৎস"),
        "Built_Up": ("🏘️", "গ্রামীণ বসতভিটা / পাকা স্থাপনা"),
    },
}

PRESET_LABELS = {
    "en": [
        ("Godagari Irrigated Boro Cropland", "🌾 Boro Cropland"),
        ("Barind Mango Orchard / Tree Cover", "🥭 Mango Orchard"),
        ("Padma / Beel Surface Water Body", "💧 Padma Water"),
        ("Rural Homestead / Built-Up Settlement", "🏘️ Settlement"),
    ],
    "bn": [
        ("Godagari Irrigated Boro Cropland", "🌾 বোরো ফসলি জমি"),
        ("Barind Mango Orchard / Tree Cover", "🥭 আমবাগান"),
        ("Padma / Beel Surface Water Body", "💧 পদ্মার পানি"),
        ("Rural Homestead / Built-Up Settlement", "🏘️ বসতি"),
    ],
}

PRESET_BN_INFO = {
    "Godagari Irrigated Boro Cropland": (
        "গোদাগাড়ী সেচনির্ভর বোরো ফসলি জমি",
        "উচ্চ বরেন্দ্র রবি বোরো ধান — FAO-56 সেচ পরিকল্পনা প্রয়োজন (পিক মৌসুমে ~১,২৪৫ মিমি/হেক্টর)।",
    ),
    "Barind Mango Orchard / Tree Cover": (
        "বরেন্দ্র আমবাগান / বৃক্ষরাজি",
        "বহুবর্ষজীবী আমবাগান — গভীর শিকড় থাকায় পাম্পিং সেচের চাহিদা তুলনামূলক কম।",
    ),
    "Padma / Beel Surface Water Body": (
        "পদ্মা / বিল স্থায়ী জলাশয়",
        "ভূপৃষ্ঠের স্থায়ী জলাশয় — ভূগর্ভস্থ পানি রিচার্জ ও সংরক্ষণের গুরুত্বপূর্ণ উৎস।",
    ),
    "Rural Homestead / Built-Up Settlement": (
        "গ্রামীণ বসতভিটা / পাকা স্থাপনা",
        "বসতি ও অবকাঠামো এলাকা — এটি কৃষি সেচ বাজেটের আওতায় পড়ে না।",
    ),
}

TEXTS = {
    "en": {
        "brand_sub": "Explainable Machine Learning Decision-Support for Smart Agriculture",
        "brand_pill": "CSE431 Machine Learning · High Barind Tract Study · Daffodil International University",
        "lang_label": "Language / ভাষা",
        "role": "Role",
        "email": "Email",
        "active_pipe": "Active Pipeline",
        "holdout_acc": "Holdout Accuracy",
        "roc_auc": "ROC-AUC (OvR)",
        "sign_out": "Sign Out",
        "kpi_1": "Spatial Holdout Accuracy",
        "kpi_2": "Pure Interior Centroid Acc",
        "kpi_3": "Models / Algorithm Families",
        "kpi_4": "Primary Deployed Pipeline",
        "kpi_3_val": "9 Models / 6 Families",
        "tabs": [
            "🎯 Live Predictor & Consensus",
            "⚖️ Compare Scenarios",
            "🗺️ Spatial Map & Batch CSV",
            "🕒 My History",
            "📊 EDA, Ablation & Errors",
            "🏆 9-Model Benchmark & SHAP",
            "👥 Industry & Team",
        ],
        "pred_title": "Live Predictor, 4-Family Consensus & Godagari Crop Simulator",
        "steps": ["Pick Field Preset", "Tune Sentinel-2 Bands", "Verify 4-Family Vote & SHAP", "Check Water Savings"],
        "presets_caption": "1-Click High Barind Tract Field Presets:",
        "active_scenario": "Active Scenario",
        "auto_sync": "Physics Auto-Sync (derive indices from Sentinel-2 bands)",
        "auto_sync_help": "Automatically computes NDVI, NDWI, NDMI, EVI, NDBI, BSI, and MNDWI from B02–B11.",
        "form_tabs": ["1. Bands", "2. Indices", "3. Seasonal & Plot"],
        "run_btn": "Run Prediction, Consensus & SHAP",
        "logged_toast": "Prediction logged to SQLite history!",
        "live_indices_derived": "Live Spectral Indices (Derived Physics):",
        "live_indices_manual": "Live Spectral Indices (Manual):",
        "verdict_eyebrow": "Primary Tuned Pipeline Verdict",
        "cert_high": "High Certainty",
        "cert_mod": "Moderate Certainty",
        "cert_low": "Low Certainty · Verify",
        "low_conf_warn": "Low-confidence boundary signature detected; manual field verification recommended.",
        "cons_title": "Live 4-Family Model Consensus",
        "cons_unanimous": "Unanimous Consensus",
        "cons_majority": "Majority Agreement",
        "agree_txt": "✓ Agree",
        "dissent_txt": "⚠ Dissent",
        "vote_lbl": "Vote",
        "fao_title": "FAO-56 Barind Irrigation Advisor",
        "fao_net": "Seasonal Net Irrigation",
        "fao_save": "Groundwater Savings Potential",
        "sim_expander": "Godagari 5-Crop What-If & Pumping Cost Simulator (BARC + FAO-56 Data)",
        "api_expander": "Developer REST API Preview (FastAPI `POST /predict`)",
        "footer": "AgriSense ML · Explainable Smart Agriculture Platform (CSE431, Fall 2026)",
    },
    "bn": {
        "brand_sub": "স্মার্ট কৃষির জন্য ব্যাখ্যাযোগ্য মেশিন লার্নিং সিদ্ধান্ত সহায়তা ব্যবস্থা",
        "brand_pill": "CSE431 মেশিন লার্নিং · উচ্চ বরেন্দ্রভূমি গবেষণা · ড্যাফোডিল ইন্টারন্যাশনাল ইউনিভার্সিটি",
        "lang_label": "Language / ভাষা",
        "role": "ভূমিকা",
        "email": "ইমেইল",
        "active_pipe": "সক্রিয় মডেল",
        "holdout_acc": "হোল্ডআউট একিউরেসি",
        "roc_auc": "ROC-AUC (OvR)",
        "sign_out": "সাইন আউট",
        "kpi_1": "স্পেশিয়াল হোল্ডআউট একিউরেসি",
        "kpi_2": "বিশুদ্ধ (Pure) জমির একিউরেসি",
        "kpi_3": "মডেল / অ্যালগরিদম ফ্যামিলি",
        "kpi_4": "প্রধান ডিপ্লয়েড পাইপলাইন",
        "kpi_3_val": "৯ মডেল / ৬ ফ্যামিলি",
        "tabs": [
            "🎯 লাইভ প্রেডিক্টর ও কনসেনসাস",
            "⚖️ দৃশ্যপট তুলনা",
            "🗺️ স্পেশিয়াল ম্যাপ ও ব্যাচ CSV",
            "🕒 আমার ইতিহাস",
            "📊 EDA, অ্যাবলেশন ও ত্রুটি",
            "🏆 ৯-মডেল বেঞ্চমার্ক ও SHAP",
            "👥 ইন্ডাস্ট্রি ও টিম",
        ],
        "pred_title": "লাইভ প্রেডিক্টর, ৪-ফ্যামিলি কনসেনসাস ও গোদাগাড়ী ফসল সিমুলেটর",
        "steps": ["ফিল্ড প্রিসেট বাছুন", "Sentinel-2 ব্যান্ড টিউন", "৪-মডেল ভোট ও SHAP দেখুন", "পানি সাশ্রয় দেখুন"],
        "presets_caption": "১-ক্লিকে উচ্চ বরেন্দ্রভূমির মাঠের নমুনা বেছে নিন:",
        "active_scenario": "বর্তমান দৃশ্যপট",
        "auto_sync": "ফিজিক্স অটো-সিঙ্ক (Sentinel-2 ব্যান্ড থেকে সূচক হিসাব করুন)",
        "auto_sync_help": "B02–B11 ব্যান্ড থেকে স্বয়ংক্রিয়ভাবে NDVI, NDWI, NDMI, EVI, NDBI, BSI ও MNDWI হিসাব করে।",
        "form_tabs": ["১. ব্যান্ড", "২. সূচক", "৩. মৌসুম ও জমি"],
        "run_btn": "প্রেডিকশন, কনসেনসাস ও SHAP চালান",
        "logged_toast": "প্রেডিকশনটি SQLite ইতিহাসে সেভ হয়েছে!",
        "live_indices_derived": "লাইভ স্পেকট্রাল সূচক (অটো-হিসাবকৃত):",
        "live_indices_manual": "লাইভ স্পেকট্রাল সূচক (ম্যানুয়াল):",
        "verdict_eyebrow": "প্রধান টিউনড মডেলের ফলাফল",
        "cert_high": "উচ্চ নিশ্চয়তা",
        "cert_mod": "মাঝারি নিশ্চয়তা",
        "cert_low": "কম নিশ্চয়তা · যাচাই করুন",
        "low_conf_warn": "সীমান্তবর্তী (mixed) জমির লক্ষণ দেখা গেছে; সরেজমিনে যাচাই করার পরামর্শ দেওয়া হলো।",
        "cons_title": "লাইভ ৪-ফ্যামিলি মডেল কনসেনসাস",
        "cons_unanimous": "সর্বসম্মত মতামত",
        "cons_majority": "সংখ্যাগরিষ্ঠ মতামত",
        "agree_txt": "✓ একমত",
        "dissent_txt": "⚠ ভিন্নমত",
        "vote_lbl": "ভোট",
        "fao_title": "FAO-56 বরেন্দ্র সেচ পরামর্শক",
        "fao_net": "মৌসুমি মোট সেচ পানি",
        "fao_save": "ভূগর্ভস্থ পানি সাশ্রয়ের সম্ভাবনা",
        "sim_expander": "গোদাগাড়ী ৫-ফসল তুলনা ও পাম্পিং খরচ সিমুলেটর (BARC + FAO-56)",
        "api_expander": "ডেভেলপার REST API প্রিভিউ (FastAPI `POST /predict`)",
        "footer": "AgriSense ML · ব্যাখ্যাযোগ্য স্মার্ট কৃষি প্ল্যাটফর্ম (CSE431, ফল ২০২৬)",
    },
}


def tr(lang: str, key: str):
    return TEXTS.get(lang, TEXTS["en"]).get(key, TEXTS["en"].get(key, key))


def display_class_name(lang: str, cls_name: str) -> str:
    if lang == "bn":
        return CLASS_BN.get(cls_name, cls_name)
    return cls_name


def class_meta(lang: str, cls_name: str) -> tuple[str, str]:
    table = CLASS_DESC.get(lang, CLASS_DESC["en"])
    return table.get(cls_name, ("🌱", "Classified Godagari Land Cover" if lang == "en" else "চিহ্নিত গোদাগাড়ী ভূমি শ্রেণি"))


def preset_banner_text(preset: dict, lang: str) -> tuple[str, str]:
    if lang == "bn" and preset["name"] in PRESET_BN_INFO:
        return PRESET_BN_INFO[preset["name"]]
    return preset["name"], preset["crop_context"]


def summarize_shap_bilingual(shap_df, pred_label: str, lang: str) -> str:
    """Turn top SHAP contributions into a crisp English or Bangla viva explanation."""
    top_pos = shap_df[shap_df["SHAP Impact"] > 0].sort_values("SHAP Impact", ascending=False).head(2)
    top_neg = shap_df[shap_df["SHAP Impact"] < 0].sort_values("SHAP Impact", ascending=True).head(1)
    pos_txt = ", ".join(f"`{r['Feature']}` ({r['SHAP Impact']:+.3f})" for _, r in top_pos.iterrows())
    disp_cls = display_class_name(lang, pred_label)
    if lang == "bn":
        msg = f"মডেলটি **{disp_cls}** বলেছে মূলত {pos_txt or 'সামগ্রিক স্পেকট্রাল বৈশিষ্ট্য'} এই শ্রেণির পক্ষে জোরালো প্রভাব ফেলায়।"
        if not top_neg.empty:
            nr = top_neg.iloc[0]
            msg += f" শুধুমাত্র `{nr['Feature']}` ({nr['SHAP Impact']:+.3f}) সামান্য বিপরীত দিকে টেনেছে।"
        return msg
    msg = f"Model predicted **{pred_label}** mainly because {pos_txt or 'overall spectral balance'} pushed strongly toward `{pred_label}`."
    if not top_neg.empty:
        nr = top_neg.iloc[0]
        msg += f" Only `{nr['Feature']}` ({nr['SHAP Impact']:+.3f}) slightly pulled away from this class."
    return msg


def format_fao_rec_bilingual(impact: dict, pred_label: str, plot_area_ha: float, lang: str) -> str:
    if lang != "bn":
        return impact["recommendation"]
    if impact["is_cropland"]:
        return (
            f"এই {plot_area_ha:.1f} হেক্টর জমিতে বোরো ধানের জন্য মৌসুমে প্রায় {impact['total_water_m3']:,.0f} m³ পানি লাগে। "
            f"বোরো ধানের বদলে গম → আউশ → আমন শস্য পর্যায় অনুসরণ করলে মৌসুমে প্রায় "
            f"{impact['potential_savings_m3']:,.0f} m³ ({impact['savings_pct']}%) ভূগর্ভস্থ পানি বাঁচানো সম্ভব।"
        )
    if pred_label == "Tree_Cover":
        return "আমবাগান বা বৃক্ষরাজি শনাক্ত হয়েছে; এখানে পাম্পিং সেচের চাহিদা কম, তাই ড্রিপ বা পরিমিত সেচই যথেষ্ট।"
    if pred_label == "Permanent_Water":
        return "স্থায়ী জলাশয় বা পানির উৎস শনাক্ত হয়েছে; বৃষ্টির পানি সংরক্ষণ করে ভূগর্ভস্থ স্তর রিচার্জে গুরুত্ব দিন।"
    return "বসতি বা পাকা স্থাপনা শনাক্ত হয়েছে; এটি কৃষি সেচ বাজেটের আওতায় পড়ে না।"


def build_voice_context(
    lang: str,
    pred_label: str,
    conf_pct: float,
    agree: int,
    total_models: int,
    shap_df,
    impact: dict,
    plot_area_ha: float,
) -> dict:
    """Create a strictly verified JSON context payload for the browser voice assistant."""
    top_pos = shap_df[shap_df["SHAP Impact"] > 0].sort_values("SHAP Impact", ascending=False).head(2)
    top_feats = [f"{r['Feature']} ({r['SHAP Impact']:+.3f})" for _, r in top_pos.iterrows()]
    top_feats_str = ", ".join(top_feats) if top_feats else "overall spectral balance"
    disp_cls = display_class_name(lang, pred_label)
    fao_text = format_fao_rec_bilingual(impact, pred_label, plot_area_ha, lang)

    if lang == "bn":
        verdict_speech = (
            f"মডেলের ফলাফল: {pred_label}, নিশ্চয়তা {conf_pct:.1f} শতাংশ। "
            f"৪টির মধ্যে {agree}টি মডেল একমত হয়েছে। {fao_text}"
        )
        chips = [
            "কেন এই ফলাফল?",
            "কত পানি বাঁচবে?",
            "৪ মডেল কি একমত?",
            "একিউরেসি কত?",
        ]
    else:
        verdict_speech = (
            f"Primary prediction is {pred_label} with {conf_pct:.1f} percent confidence. "
            f"{agree} out of {total_models} model families agree. {fao_text}"
        )
        chips = [
            "Why this class?",
            "Water savings?",
            "Model consensus?",
            "Model accuracy?",
        ]

    return {
        "lang": lang,
        "pred_label": pred_label,
        "disp_cls": disp_cls,
        "conf_pct": round(conf_pct, 1),
        "agree": int(agree),
        "total_models": int(total_models),
        "top_feats": top_feats_str,
        "is_cropland": bool(impact.get("is_cropland", False)),
        "total_water_m3": round(float(impact.get("total_water_m3", 0.0)), 0),
        "savings_m3": round(float(impact.get("potential_savings_m3", 0.0)), 0),
        "savings_pct": float(impact.get("savings_pct", 0.0)),
        "fao_text": fao_text,
        "verdict_speech": verdict_speech,
        "area_ha": round(float(plot_area_ha), 1),
        "chips": chips,
    }


def render_voice_assistant(ctx: dict) -> None:
    """Render a compact, zero-API-key Voice Readout & Q&A assistant styled in forest emerald."""
    payload = json.dumps(ctx, ensure_ascii=False).replace("</", "<\\/")
    is_bn = ctx["lang"] == "bn"
    heading = "AgriSense ভয়েস ও প্রশ্নোত্তর সহায়ক" if is_bn else "AgriSense Voice & Q&A Assistant"
    sub = "ফলাফল শুনুন অথবা মাইকে/লিখে প্রশ্ন করুন।" if is_bn else "Listen to the verdict aloud, or ask by voice or text."
    btn_speak = "🔊 ফলাফল শুনুন" if is_bn else "🔊 Speak Verdict"
    btn_stop = "⏹ থামান" if is_bn else "⏹ Stop"
    btn_mic = "🎤 মাইকে প্রশ্ন" if is_bn else "🎤 Ask by Voice"
    btn_ask = "উত্তর দেখুন" if is_bn else "Ask"
    placeholder = "যেমন: কত পানি বাঁচবে? / কেন ফসলি জমি?" if is_bn else "e.g., How much water is saved? Why this class?"

    chips_html = "".join(
        f'<button type="button" class="chip-btn" data-q="{c}">{c}</button>'
        for c in ctx["chips"]
    )

    html = f"""<!DOCTYPE html>
<html lang="{'bn' if is_bn else 'en'}">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    font-family: "Inter", "Noto Sans Bengali", "Segoe UI", system-ui, sans-serif;
    color: #ecfdf5;
    padding: 2px;
  }}
  .va-card {{
    background: linear-gradient(145deg, #031d13 0%, #073322 100%);
    border: 1px solid rgba(52, 211, 153, 0.42);
    border-radius: 14px;
    padding: 13px 15px;
    box-shadow: 0 8px 22px rgba(2, 26, 17, 0.25);
  }}
  .va-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 4px;
  }}
  .va-title {{
    font-size: 0.90rem;
    font-weight: 700;
    color: #6ee7b7;
  }}
  .va-status {{
    font-size: 0.71rem;
    color: #a7f3d0;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.35);
    padding: 2px 9px;
    border-radius: 999px;
  }}
  .va-sub {{
    font-size: 0.76rem;
    color: #d1fae5;
    margin-bottom: 10px;
  }}
  .va-actions {{
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
    margin-bottom: 9px;
  }}
  .va-btn {{
    padding: 6px 12px;
    border-radius: 999px;
    border: 1px solid rgba(52, 211, 153, 0.5);
    background: rgba(16, 185, 129, 0.18);
    color: #ecfdf5;
    font-size: 0.76rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 150ms ease;
  }}
  .va-btn:hover {{
    background: rgba(16, 185, 129, 0.36);
    border-color: #6ee7b7;
  }}
  .va-btn.primary {{
    background: linear-gradient(135deg, #059669 0%, #34d399 100%);
    color: #022c22;
    border-color: #6ee7b7;
    font-weight: 700;
  }}
  .va-btn.listening {{
    background: rgba(239, 68, 68, 0.35);
    border-color: #f87171;
    color: #fef2f2;
  }}
  .va-row {{
    display: flex;
    gap: 7px;
    margin-bottom: 8px;
  }}
  .va-input {{
    flex: 1;
    padding: 7px 11px;
    border-radius: 10px;
    border: 1px solid rgba(52, 211, 153, 0.35);
    background: rgba(2, 20, 13, 0.78);
    color: #ffffff;
    font-size: 0.80rem;
    outline: none;
  }}
  .va-input::placeholder {{ color: #86efac; opacity: 0.65; }}
  .chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 9px;
  }}
  .chip-btn {{
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid rgba(110, 231, 183, 0.3);
    background: rgba(255, 255, 255, 0.06);
    color: #d1fae5;
    font-size: 0.72rem;
    cursor: pointer;
  }}
  .chip-btn:hover {{
    background: rgba(52, 211, 153, 0.2);
    color: #ffffff;
  }}
  .va-answer {{
    background: rgba(2, 20, 13, 0.72);
    border-left: 3px solid #34d399;
    border-radius: 9px;
    padding: 9px 12px;
    font-size: 0.80rem;
    line-height: 1.44;
    color: #ecfdf5;
    min-height: 44px;
  }}
  @media (max-width: 560px) {{
    .va-card {{ padding: 10px 11px; }}
    .va-title {{ font-size: 0.82rem; }}
    .va-status {{ font-size: 0.66rem; padding: 2px 7px; }}
    .va-sub {{ font-size: 0.72rem; margin-bottom: 7px; }}
    .va-actions {{ gap: 5px; margin-bottom: 7px; }}
    .va-btn {{ padding: 5px 9px; font-size: 0.72rem; }}
    .va-row {{ margin-bottom: 6px; }}
    .va-input {{ padding: 6px 9px; font-size: 0.75rem; }}
    .chips {{ gap: 4px; margin-bottom: 6px; }}
    .chip-btn {{ padding: 3px 8px; font-size: 0.69rem; }}
    .va-answer {{ padding: 7px 10px; font-size: 0.74rem; line-height: 1.38; min-height: 38px; }}
  }}
</style>
</head>
<body>
  <div class="va-card">
    <div class="va-head">
      <span class="va-title">{heading}</span>
      <span id="va-status" class="va-status">{'ফ্রি · প্রস্তুত' if is_bn else 'Free · Ready'}</span>
    </div>
    <p class="va-sub">{sub}</p>
    <div class="va-actions">
      <button id="btn-speak" class="va-btn primary" type="button">{btn_speak}</button>
      <button id="btn-mic" class="va-btn" type="button">{btn_mic}</button>
      <button id="btn-stop" class="va-btn" type="button">{btn_stop}</button>
    </div>
    <div class="va-row">
      <input id="va-input" class="va-input" type="text" placeholder="{placeholder}" />
      <button id="btn-ask" class="va-btn primary" type="button">{btn_ask}</button>
    </div>
    <div class="chips">{chips_html}</div>
    <div id="va-answer" class="va-answer">{ctx['verdict_speech']}</div>
  </div>

<script>
(function () {{
  const CTX = {payload};
  const isBn = CTX.lang === 'bn';
  const statusEl = document.getElementById('va-status');
  const ansEl = document.getElementById('va-answer');
  const inputEl = document.getElementById('va-input');
  const micBtn = document.getElementById('btn-mic');

  function setStatus(msg) {{
    statusEl.textContent = msg;
  }}

  function speakText(text) {{
    if (!('speechSynthesis' in window)) {{
      setStatus(isBn ? 'ভয়েস সাপোর্ট নেই' : 'TTS unavailable');
      return;
    }}
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const voices = window.speechSynthesis.getVoices() || [];
    if (isBn) {{
      const bnVoice = voices.find((v) => /^bn/i.test(v.lang));
      if (bnVoice) {{
        utter.voice = bnVoice;
        utter.lang = bnVoice.lang;
      }} else {{
        utter.lang = 'bn-BD';
      }}
    }} else {{
      const enVoice = voices.find((v) => /^en/i.test(v.lang));
      if (enVoice) utter.voice = enVoice;
      utter.lang = 'en-US';
    }}
    utter.rate = 0.96;
    utter.onstart = () => setStatus(isBn ? 'বলছে...' : 'Speaking...');
    utter.onend = () => setStatus(isBn ? 'প্রস্তুত' : 'Ready');
    utter.onerror = () => setStatus(isBn ? 'অডিও বন্ধ' : 'Audio stopped');
    window.speechSynthesis.speak(utter);
  }}

  function answerQuestion(qRaw) {{
    const q = (qRaw || '').toLowerCase();
    let ans = '';
    if (/water|পানি|সেচ|irrigat|save|বাঁচ/.test(q)) {{
      ans = CTX.fao_text;
    }} else if (/why|কেন|shap|কারণ|reason|explain|ব্যাখ্যা/.test(q)) {{
      ans = isBn
        ? `মডেলটি ${{CTX.pred_label}} (${{CTX.conf_pct}}%) বলেছে মূলত ${{CTX.top_feats}} বৈশিষ্ট্যগুলোর কারণে।`
        : `The model predicted ${{CTX.pred_label}} (${{CTX.conf_pct}}%) mainly due to ${{CTX.top_feats}}.`;
    }} else if (/acc|একিউরেসি|score|স্কোর|f1|auc|best|সেরা/.test(q)) {{
      ans = isBn
        ? `আমাদের নির্বাচিত RandomForest (Tuned) মডেলের স্পেশিয়াল হোল্ডআউট একিউরেসি ৯১.৫৪%, বিশুদ্ধ জমিতে ৯৪.৩৭%, ROC-AUC ০.৯৭৪১ এবং VotingEnsemble ৯১.৬২% একিউরেসি পেয়েছে।`
        : `Our selected RandomForest (Tuned) achieved 91.54% spatial holdout accuracy (94.37% on pure interior plots) and 0.9741 ROC-AUC. VotingEnsemble reached 91.62%.`;
    }} else if (/consensus|একমত|vote|ভোট|4|৪|family|মডেল/.test(q)) {{
      ans = isBn
        ? `${{CTX.total_models}}টি ভিন্ন অ্যালগরিদম ফ্যামিলির মধ্যে ${{CTX.agree}}টি মডেল ${{CTX.pred_label}} শ্রেণিতে একমত হয়েছে (RandomForest, LightGBM, SVC_RBF ও MLPClassifier)।`
        : `${{CTX.agree}} out of ${{CTX.total_models}} model families (RandomForest, LightGBM, SVC_RBF, and MLPClassifier) agree on ${{CTX.pred_label}}.`;
    }} else if (/problem|সমস্যা|purpose|উদ্দেশ্য|barind|বরেন্দ্র|godagari|গোদাগাড়ী/.test(q)) {{
      ans = isBn
        ? `বরেন্দ্রভূমির গোদাগাড়ীতে বোরো ধানে অতিরিক্ত সেচে ভূগর্ভস্থ পানি বছরে প্রায় ০.৬৫ মিটার নামছে। AgriSense ML স্যাটেলাইট ডেটা দেখে ফসল শনাক্ত করে ও ৪১.৬% পানি সাশ্রয়ের পরামর্শ দেয়।`
        : `In Godagari (High Barind Tract), groundwater drops ~0.65 m/year due to Boro rice pumping. AgriSense ML maps 4 land-cover classes and guides up to 41.6% groundwater savings.`;
    }} else if (/hi|hello|হ্যালো|salam|সালাম/.test(q)) {{
      ans = isBn
        ? `ওয়ালাইকুম আসসালাম! আমি AgriSense সহায়ক। বর্তমান প্রেডিকশন, SHAP কারণ, ৪-মডেল কনসেনসাস বা পানি সাশ্রয় নিয়ে প্রশ্ন করতে পারেন।`
        : `Hello! I am the AgriSense assistant. Ask me about the current prediction, SHAP drivers, 4-family consensus, model accuracy, or FAO-56 water savings.`;
    }} else {{
      ans = isBn
        ? `বর্তমান ফলাফল: ${{CTX.pred_label}} (${{CTX.conf_pct}}%, ${{CTX.agree}}/${{CTX.total_models}} মডেল একমত)। নিচের বাটন দিয়ে "কেন এই ফলাফল?", "কত পানি বাঁচবে?" বা "একিউরেসি কত?" জিজ্ঞাসা করুন।`
        : `Current verdict: ${{CTX.pred_label}} (${{CTX.conf_pct}}%, ${{CTX.agree}}/${{CTX.total_models}} agree). Try asking: "Why this class?", "Water savings?", "Model consensus?", or "Model accuracy?".`;
    }}
    ansEl.textContent = ans;
    speakText(ans);
  }}

  document.getElementById('btn-speak').onclick = () => {{
    ansEl.textContent = CTX.verdict_speech;
    speakText(CTX.verdict_speech);
  }};
  document.getElementById('btn-stop').onclick = () => {{
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    setStatus(isBn ? 'থামানো হয়েছে' : 'Stopped');
  }};
  document.getElementById('btn-ask').onclick = () => answerQuestion(inputEl.value);
  inputEl.addEventListener('keydown', (e) => {{
    if (e.key === 'Enter') answerQuestion(inputEl.value);
  }});
  document.querySelectorAll('.chip-btn').forEach((btn) => {{
    btn.onclick = () => {{
      const q = btn.getAttribute('data-q');
      inputEl.value = q;
      answerQuestion(q);
    }};
  }});

  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {{
    micBtn.disabled = true;
    micBtn.style.opacity = '0.55';
    micBtn.title = isBn ? 'Chrome বা Edge ব্রাউজারে মাইক ব্যবহার করুন' : 'Use Chrome or Edge for mic input';
  }} else {{
    micBtn.onclick = () => {{
      const rec = new SpeechRec();
      rec.lang = isBn ? 'bn-BD' : 'en-US';
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      micBtn.classList.add('listening');
      setStatus(isBn ? 'শুনছি...' : 'Listening...');
      rec.onresult = (evt) => {{
        const spoken = evt.results[0][0].transcript;
        inputEl.value = spoken;
        answerQuestion(spoken);
      }};
      rec.onerror = () => setStatus(isBn ? 'মাইক পাওয়া যায়নি' : 'Mic error/denied');
      rec.onend = () => micBtn.classList.remove('listening');
      rec.start();
    }};
  }}
}})();
</script>
</body>
</html>
"""
    components.html(html, height=286, scrolling=True)
