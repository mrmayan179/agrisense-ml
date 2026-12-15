"""Build the official 24-slide CSE431 Group 02 AgriSense ML presentation (.pptx).

Aligned 100% with the teacher's BLC '7. Presentation Guidelines' (10 mandatory topics
and all 5 mandatory instructions, including ALL FIVE full student IDs in a readable
footer on EVERY slide) and the team's exact 5-member tab assignment:
  1. Mynuddin Ahmed      (232-15-179) — Live Predictor & Consensus          [Slides 3–6]
  2. Tanvir Kabir        (232-15-753) — Compare Scenarios                   [Slides 7–10]
  3. Rifah Sunjidah Remu (232-15-130) — Spatial Map & Batch CSV             [Slides 11–14]
  4. Md Nazmus Sakib     (232-15-777) — EDA, Ablation & Errors              [Slides 15–18]
  5. Sabbir Raihan       (232-15-382) — 9-Model Benchmark & SHAP            [Slides 19–22]
  Slide 23: Individual Contributions & AI Usage Declaration (<25% policy)
  Slide 24: Conclusion, Live Demo Links & Thank You / Q&A
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
PLOTS = ROOT / "outputs" / "plots"
EDA_PLOTS = PLOTS / "eda"
TEAM_DIR = ROOT / "assets" / "team"
PRES_ASSETS = ROOT / "assets" / "presentation"
LOGO_PATH = ROOT / "assets" / "agrisense_ml_logo.jpg"
DOCS_DIR = ROOT / "docs"
OUTPUT_PPTX = DOCS_DIR / "AgriSense_ML_Presentation.pptx"
CHART_DIR = PLOTS / "pptx_charts"

LIVE_PRED_SHOT = PRES_ASSETS / "live_predictor.png"
LIVE_BANGLA_VOICE_SHOT = PRES_ASSETS / "live_bangla_voice_crop.png"
COMPARE_SHOT = PRES_ASSETS / "compare_scenarios.png"
LIVE_NAV_SHOT = PRES_ASSETS / "cartographic_map.png"
LIVE_DEMO_URL = "https://agrisense-ml.streamlit.app/"
GITHUB_URL = "https://github.com/mrmayan179/agrisense-ml"

# Botanical Greenery / Forest-Emerald Theme Palette
C_DARK = RGBColor(0x03, 0x20, 0x16)
C_DARK_MID = RGBColor(0x06, 0x4E, 0x3B)
C_EMERALD = RGBColor(0x05, 0x96, 0x69)
C_EMERALD_LT = RGBColor(0x34, 0xD3, 0x99)
C_BG_LIGHT = RGBColor(0xF1, 0xF9, 0xF4)
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)
C_CARD_ALT = RGBColor(0xE6, 0xF5, 0xEC)
C_BORDER = RGBColor(0xA7, 0xF3, 0xD0)
C_TEXT = RGBColor(0x06, 0x23, 0x17)
C_MUTED = RGBColor(0x3B, 0x55, 0x4A)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_MINT_TEXT = RGBColor(0xD1, 0xFA, 0xE5)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FONT = "Segoe UI"
TOTAL_SLIDES = 24

# Exact mandatory footer string with ALL FIVE full student IDs (readable on every slide)
ALL_IDS_FOOTER = (
    "CSE431 Group 02 (65_I)  ·  IDs: "
    "232-15-179  |  232-15-753  |  232-15-130  |  232-15-777  |  232-15-382"
)

TEAM = [
    {
        "num": 1,
        "name": "Mynuddin Ahmed",
        "id": "232-15-179",
        "tab": "Live Predictor & Consensus",
        "report_role": "Problem scope, dataset curation, data loader & FAO-56 context",
        "photo": "mynuddin_ahmed.jpg",
        "slides": "Slides 3–6",
        "guide": "#1, #2, #8, #9",
        "focus": [
            "High Barind groundwater problem, objectives & proposed solution",
            "Live Predictor demo: presets, band sliders & Hero Verdict",
            "4-Family Consensus cards, live SHAP & FAO-56 water savings",
        ],
    },
    {
        "num": 2,
        "name": "Tanvir Kabir",
        "id": "232-15-753",
        "tab": "Compare Scenarios",
        "report_role": "EDA, spatial splitting, quality audit & preprocessing",
        "photo": "tanvir_kabir.jpg",
        "slides": "Slides 7–10",
        "guide": "#8, #9",
        "focus": [
            "Side-by-side Scenario A vs. Scenario B live comparator",
            "Drought & moisture stress shift (-30% NIR/NDMI test)",
            "Practical industry benefits for farmers & extension teams",
        ],
    },
    {
        "num": 3,
        "name": "Rifah Sunjidah Remu",
        "id": "232-15-130",
        "tab": "Spatial Map & Batch CSV",
        "report_role": "Development & benchmarking of 9 models (6 families)",
        "photo": "rifah_sunjidah_remu.jpg",
        "slides": "Slides 11–14",
        "guide": "#6, #8",
        "focus": [
            "6-Stage Sentinel-2 Cartographic Navigator (Orbit → Parcels)",
            "Holdout Spatial Map: Pure (94.37%) vs. Mixed (84.66%)",
            "Batch Field CSV analyzer & layered web/API architecture",
        ],
    },
    {
        "num": 4,
        "name": "Md Nazmus Sakib",
        "id": "232-15-777",
        "tab": "EDA, Ablation & Errors",
        "report_role": "Streamlit UI, SQLite, FastAPI endpoint & visual integration",
        "photo": "md_nazmus_sakib.jpg",
        "slides": "Slides 15–18",
        "guide": "#3, #4, #9",
        "focus": [
            "Dataset audit (6,000 px), class balance & outlier inspection",
            "Correlations, spatial blocking & 23-feature RobustScaler pipeline",
            "Feature ablation, spatial buffer check, limitations & future work",
        ],
    },
    {
        "num": 5,
        "name": "Sabbir Raihan",
        "id": "232-15-382",
        "tab": "9-Model Benchmark & SHAP",
        "report_role": "Spatial GroupKFold tuning, SHAP explainability & ablation",
        "photo": "sabbir_raihan.jpg",
        "slides": "Slides 19–22",
        "guide": "#4, #5, #6, #7",
        "focus": [
            "9 classifiers across 6+ families & VotingEnsemble comparison",
            "5-fold Spatial GroupKFold tuning, Confusion Matrix & ROC",
            "Global SHAP beeswarm & local mixed-boundary error waterfall",
        ],
    },
]


def _generate_charts() -> tuple[Path, Path, Path]:
    """Generate crisp 300-DPI emerald-styled charts from verified project data."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Baseline 9-model horizontal leaderboard
    base_df = pd.read_csv(REPORTS / "baseline_model_comparison.csv").sort_values(
        "test_accuracy_pct", ascending=True
    )
    fam_colors = {
        "Bagging Ensemble": "#059669",
        "Boosting Ensemble": "#047857",
        "Kernel / Margin-Based": "#0284c7",
        "Linear / Generalized Linear": "#0d9488",
        "Neural Network": "#6366f1",
        "Distance-Based": "#64748b",
        "Single Decision Tree": "#d97706",
    }
    colors = [fam_colors.get(f, "#059669") for f in base_df["algorithm_family"]]
    fig, ax = plt.subplots(figsize=(6.6, 4.15), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FCFA")
    bars = ax.barh(base_df["model_name"], base_df["test_accuracy_pct"], color=colors, height=0.64)
    ax.set_xlim(82, 95.6)
    ax.set_xlabel("Spatial Holdout Accuracy (%)", fontsize=10, color="#062317", fontweight="bold")
    ax.set_title("9-Model Baseline Accuracy (6+ Families)", fontsize=11.5, color="#062317", fontweight="bold", pad=8)
    ax.grid(axis="x", color="#D1FAE5", linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, base_df["test_accuracy_pct"]):
        ax.text(val + 0.16, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.4, fontweight="bold", color="#062317")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#A7F3D0")
    ax.spines["bottom"].set_color("#A7F3D0")
    ax.tick_params(colors="#062317", labelsize=8.8)
    plt.tight_layout()
    lead_path = CHART_DIR / "leaderboard_9models.png"
    fig.savefig(lead_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # 2. Ablation & Buffer side-by-side figure
    abl_df = pd.read_csv(REPORTS / "ablation_study.csv")
    buf_df = pd.read_csv(REPORTS / "spatial_buffer_results.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.25), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    labels_abl = ["Raw Bands\n(5 feats)", "Bands+Static\n(12 feats)", "Full Temporal\n(23 feats)"]
    b1 = ax1.bar(labels_abl, abl_df["holdout_accuracy_pct"], color=["#64748b", "#0284c7", "#059669"], width=0.55)
    ax1.set_ylim(68, 99)
    ax1.set_facecolor("#F8FCFA")
    ax1.set_ylabel("Holdout Accuracy (%)", fontsize=9.5, fontweight="bold", color="#062317")
    ax1.set_title("Feature Ablation Study", fontsize=11.5, fontweight="bold", color="#062317")
    ax1.grid(axis="y", color="#D1FAE5", linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    for bar, v, mf in zip(b1, abl_df["holdout_accuracy_pct"], abl_df["macro_f1"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.2f}%\n(F1 {mf:.3f})", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#062317")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(buf_df["buffer_meters"], buf_df["holdout_accuracy_pct"], marker="o", linewidth=2.6, markersize=8, color="#059669")
    ax2.set_ylim(86, 96.5)
    ax2.set_facecolor("#F8FCFA")
    ax2.set_xlabel("Exclusion Buffer from Train Block (meters)", fontsize=9.5, fontweight="bold", color="#062317")
    ax2.set_ylabel("Holdout Accuracy (%)", fontsize=9.5, fontweight="bold", color="#062317")
    ax2.set_title("Spatial Buffer Leakage Check", fontsize=11.5, fontweight="bold", color="#062317")
    ax2.grid(color="#D1FAE5", linestyle="--", linewidth=0.8)
    for x, y, n in zip(buf_df["buffer_meters"], buf_df["holdout_accuracy_pct"], buf_df["samples_evaluated"]):
        ax2.text(x, y + 0.48, f"{y:.2f}%\n(n={n})", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#062317")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout(w_pad=3.2)
    ab_path = CHART_DIR / "ablation_and_buffer.png"
    fig.savefig(ab_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # 3. Verified Scenario & Drought Stress Comparison Chart (Tanvir Slide 9)
    scen_labels = [
        "Boro Cropland\n(0% Baseline)",
        "Mango Orchard\n(0% Baseline)",
        "Mango Orchard\n(-30% Drought)",
        "Padma Water\n(0% Baseline)",
        "Settlement\n(0% Baseline)",
    ]
    scen_confs = [98.3, 96.7, 75.8, 98.3, 100.0]
    scen_cols = ["#059669", "#0d9488", "#d97706", "#0284c7", "#475569"]
    fig, ax = plt.subplots(figsize=(7.2, 4.15), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FCFA")
    bars = ax.bar(scen_labels, scen_confs, color=scen_cols, width=0.58)
    ax.axhline(65, color="#dc2626", linestyle="--", linewidth=1.2, label="Manual Verification Alert (65%)")
    ax.set_ylim(50, 109)
    ax.set_ylabel("Model Confidence (%)", fontsize=10, fontweight="bold", color="#062317")
    ax.set_title("RandomForest Confidence Across Field Scenarios & Drought Stress", fontsize=11.2, fontweight="bold", color="#062317", pad=8)
    ax.grid(axis="y", color="#D1FAE5", linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, v in zip(bars, scen_confs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#062317")
    ax.tick_params(axis="x", labelsize=8.5, colors="#062317")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    drought_path = CHART_DIR / "drought_stress_comparison.png"
    fig.savefig(drought_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    return lead_path, ab_path, drought_path


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(slide, x, y, w, h, fill=C_CARD, line=C_BORDER, line_pt=1.0, rounded=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, x, y, w, h)
    if rounded:
        sh.adjustments[0] = 0.05
    if fill is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    else:
        sh.fill.background()
    if line is not None:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    return sh


def _add_text(slide, x, y, w, h, text: str, size=14, bold=False, italic=False, color=C_TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = FONT
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.italic = italic
    p.font.color.rgb = color
    return tb


def _add_link_line(slide, x, y, w, h, label: str, url: str, size=11, label_color=C_MINT_TEXT, link_color=C_EMERALD_LT, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = align
    r1 = p.add_run()
    r1.text = f"{label}  "
    r1.font.name = FONT
    r1.font.size = Pt(size)
    r1.font.bold = True
    r1.font.color.rgb = label_color
    r2 = p.add_run()
    r2.text = url
    r2.font.name = FONT
    r2.font.size = Pt(size)
    r2.font.bold = True
    r2.font.color.rgb = link_color
    r2.hyperlink.address = url
    return tb


def _add_bullets(slide, x, y, w, h, items: list[str], size=13, color=C_TEXT, space_after=8):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"▸  {item}"
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.space_after = Pt(space_after)
    return tb


def _add_image_fit(slide, img_path: Path, x, y, w, h, add_frame=True):
    if not img_path.exists():
        _add_rect(slide, x, y, w, h, fill=C_CARD_ALT, line=C_BORDER)
        _add_text(slide, x + Inches(0.2), y + h / 2 - Inches(0.2), w - Inches(0.4), Inches(0.4), f"[Missing: {img_path.name}]", size=11, color=C_MUTED, align=PP_ALIGN.CENTER)
        return
    if add_frame:
        _add_rect(slide, x - Inches(0.04), y - Inches(0.04), w + Inches(0.08), h + Inches(0.08), fill=C_CARD, line=C_BORDER, line_pt=1.0)
    with Image.open(img_path) as im:
        iw, ih = im.size
    box_ratio = float(w) / float(h)
    img_ratio = iw / max(ih, 1)
    if img_ratio > box_ratio:
        draw_w, draw_h = w, w / img_ratio
        draw_x, draw_y = x, y + (h - draw_h) / 2
    else:
        draw_h, draw_w = h, h * img_ratio
        draw_x, draw_y = x + (w - draw_w) / 2, y
    slide.shapes.add_picture(str(img_path), draw_x, draw_y, width=draw_w, height=draw_h)


def _add_footer_all_ids(slide, slide_no: int, dark: bool = False) -> None:
    """Mandatory readable footer containing ALL FIVE full student IDs on every slide."""
    bg_col = C_DARK_MID if dark else C_CARD_ALT
    line_col = C_EMERALD_LT if dark else C_BORDER
    txt_col = C_MINT_TEXT if dark else C_DARK_MID
    pg_col = C_EMERALD_LT if dark else C_DARK
    _add_rect(slide, Inches(0), Inches(7.06), SLIDE_W, Inches(0.44), fill=bg_col, line=line_col, line_pt=0.6, rounded=False)
    _add_text(slide, Inches(0.45), Inches(7.09), Inches(11.15), Inches(0.38), ALL_IDS_FOOTER, size=9.6, bold=True, color=txt_col, valign=MSO_ANCHOR.MIDDLE)
    _add_text(slide, Inches(11.75), Inches(7.09), Inches(1.15), Inches(0.38), f"{slide_no} / {TOTAL_SLIDES}", size=9.6, bold=True, color=pg_col, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)


def _add_header_footer(slide, section_tag: str, title: str, speaker: dict | None, slide_no: int, notes: str = ""):
    _set_bg(slide, C_BG_LIGHT)
    _add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.95), fill=C_DARK, line=None, rounded=False)
    _add_rect(slide, Inches(0), Inches(0.95), SLIDE_W, Inches(0.05), fill=C_EMERALD_LT, line=None, rounded=False)

    _add_rect(slide, Inches(0.55), Inches(0.14), Inches(3.35), Inches(0.24), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=0.75)
    _add_text(slide, Inches(0.60), Inches(0.14), Inches(3.25), Inches(0.24), section_tag.upper(), size=8.4, bold=True, color=C_EMERALD_LT, valign=MSO_ANCHOR.MIDDLE)
    _add_text(slide, Inches(0.55), Inches(0.41), Inches(9.65), Inches(0.46), title, size=21, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    if speaker is not None:
        _add_rect(slide, Inches(10.30), Inches(0.19), Inches(2.53), Inches(0.56), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=0.75)
        _add_text(slide, Inches(10.38), Inches(0.22), Inches(2.37), Inches(0.25), f"P{speaker['num']}: {speaker['name']}", size=9.3, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        _add_text(slide, Inches(10.38), Inches(0.47), Inches(2.37), Inches(0.23), f"ID: {speaker['id']}", size=8.5, color=C_EMERALD_LT, align=PP_ALIGN.CENTER)

    _add_footer_all_ids(slide, slide_no, dark=False)
    if notes:
        slide.notes_slide.notes_text_frame.text = notes


def _add_speaker_divider(prs: Presentation, speaker: dict, slide_no: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, C_DARK)
    _add_rect(slide, Inches(8.7), Inches(0), Inches(4.633), Inches(7.06), fill=C_DARK_MID, line=None, rounded=False)
    _add_rect(slide, Inches(8.64), Inches(0), Inches(0.06), Inches(7.06), fill=C_EMERALD_LT, line=None, rounded=False)

    _add_rect(slide, Inches(0.85), Inches(1.05), Inches(3.2), Inches(0.42), fill=C_EMERALD, line=None)
    _add_text(slide, Inches(0.85), Inches(1.05), Inches(3.2), Inches(0.42), f"PERSON {speaker['num']}  ·  {speaker['slides'].upper()}", size=10.8, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    _add_text(slide, Inches(0.85), Inches(1.80), Inches(7.4), Inches(0.82), f"ID: {speaker['id']}", size=44, bold=True, color=C_EMERALD_LT)
    _add_text(slide, Inches(0.85), Inches(2.68), Inches(7.4), Inches(0.62), speaker["name"], size=32, bold=True, color=C_WHITE)
    _add_text(slide, Inches(0.85), Inches(3.34), Inches(7.4), Inches(0.45), f"Assigned Section: {speaker['tab']}  (Guideline {speaker['guide']})", size=15.5, italic=True, color=C_MINT_TEXT)

    _add_rect(slide, Inches(0.85), Inches(4.02), Inches(6.9), Inches(0.04), fill=C_EMERALD_LT, line=None, rounded=False)
    _add_text(slide, Inches(0.85), Inches(4.24), Inches(6.9), Inches(0.32), "WHAT I WILL EXPLAIN:", size=11, bold=True, color=C_EMERALD_LT)
    _add_bullets(slide, Inches(0.85), Inches(4.64), Inches(7.2), Inches(2.05), speaker["focus"], size=15, color=C_WHITE, space_after=11)

    _add_rect(slide, Inches(9.55), Inches(1.65), Inches(2.95), Inches(3.65), fill=C_CARD, line=C_EMERALD_LT, line_pt=2.5)
    _add_image_fit(slide, TEAM_DIR / speaker["photo"], Inches(9.72), Inches(1.82), Inches(2.61), Inches(2.90), add_frame=False)
    _add_text(slide, Inches(9.55), Inches(4.82), Inches(2.95), Inches(0.36), f"Member {speaker['num']} · Group 02", size=11, bold=True, color=C_DARK_MID, align=PP_ALIGN.CENTER)

    _add_footer_all_ids(slide, slide_no, dark=True)
    slide.notes_slide.notes_text_frame.text = f"Handover to {speaker['name']} ({speaker['id']}) presenting {speaker['tab']}."


def _style_table(table, col_widths, headers, rows, font_size=10, highlight_row=None):
    for i, w in enumerate(col_widths):
        table.columns[i].width = w
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_DARK_MID
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.font.name = FONT
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = C_WHITE
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER

    for r_idx, row in enumerate(rows, start=1):
        is_hl = highlight_row is not None and r_idx - 1 == highlight_row
        bg_c = RGBColor(0xD1, 0xFA, 0xE5) if is_hl else (C_CARD if r_idx % 2 == 1 else RGBColor(0xF0, 0xFA, 0xF4))
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = FONT
            p.font.size = Pt(font_size)
            p.font.bold = is_hl or (c_idx == 0)
            p.font.color.rgb = C_DARK if is_hl else C_TEXT
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER


def _add_kpi_tile(slide, x, y, w, h, label: str, val: str, sub: str = "", dark=False):
    _add_rect(slide, x, y, w, h, fill=C_DARK_MID if dark else C_CARD, line=C_EMERALD_LT if dark else C_BORDER, line_pt=1.2)
    _add_rect(slide, x, y, Inches(0.08), h, fill=C_EMERALD_LT if dark else C_EMERALD, line=None, rounded=False)
    _add_text(slide, x + Inches(0.18), y + Inches(0.11), w - Inches(0.28), Inches(0.23), label.upper(), size=8.2, bold=True, color=C_MINT_TEXT if dark else C_MUTED)
    _add_text(slide, x + Inches(0.18), y + Inches(0.35), w - Inches(0.28), Inches(0.42), val, size=21, bold=True, color=C_WHITE if dark else C_DARK)
    if sub:
        _add_text(slide, x + Inches(0.18), y + Inches(0.79), w - Inches(0.28), Inches(0.24), sub, size=8.8, color=C_EMERALD_LT if dark else C_EMERALD)


def build_deck() -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    lead_chart, ab_chart, drought_chart = _generate_charts()

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # =========================================================================
    # SLIDE 1 — COVER SLIDE (Guideline #1 + All 5 IDs on title & footer)
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s1, C_DARK)
    _add_rect(s1, Inches(8.15), Inches(0), Inches(5.183), Inches(7.06), fill=C_DARK_MID, line=None, rounded=False)
    _add_rect(s1, Inches(8.10), Inches(0), Inches(0.05), Inches(7.06), fill=C_EMERALD_LT, line=None, rounded=False)

    _add_rect(s1, Inches(0.75), Inches(0.65), Inches(1.20), Inches(1.20), fill=C_WHITE, line=C_EMERALD_LT, line_pt=2.0)
    _add_image_fit(s1, LOGO_PATH, Inches(0.84), Inches(0.74), Inches(1.02), Inches(1.02), add_frame=False)

    _add_rect(s1, Inches(2.16), Inches(0.86), Inches(4.75), Inches(0.36), fill=C_EMERALD, line=None)
    _add_text(s1, Inches(2.16), Inches(0.86), Inches(4.75), Inches(0.36), "CSE431  ·  MACHINE LEARNING  ·  GROUP 02", size=10.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    _add_text(s1, Inches(2.16), Inches(1.30), Inches(5.5), Inches(0.32), "Fall 2026  ·  Section 65_I  ·  Industry: Agriculture", size=12, bold=True, color=C_EMERALD_LT)

    _add_text(s1, Inches(0.75), Inches(2.15), Inches(7.0), Inches(0.95), "AgriSense ML", size=50, bold=True, color=C_WHITE)
    _add_text(s1, Inches(0.75), Inches(3.12), Inches(6.95), Inches(1.10), "An Explainable Machine Learning Decision-Support System for Smart Agriculture in the High Barind Tract", size=19, color=C_MINT_TEXT)
    _add_rect(s1, Inches(0.75), Inches(4.44), Inches(6.6), Inches(0.04), fill=C_EMERALD_LT, line=None, rounded=False)
    _add_text(s1, Inches(0.75), Inches(4.68), Inches(6.9), Inches(0.85), "Multi-Temporal Sentinel-2 (6,000 px)  ·  9 Models / 6+ Families  ·  RobustScaler\n5-Fold Spatial GroupKFold  ·  SHAP  ·  FAO-56  ·  English / বাংলা Voice Q&A", size=12.6, color=C_WHITE)
    _add_link_line(s1, Inches(0.75), Inches(5.68), Inches(6.95), Inches(0.30), "Live Demo:", LIVE_DEMO_URL, size=10.5, label_color=C_WHITE, link_color=C_EMERALD_LT)
    _add_link_line(s1, Inches(0.75), Inches(5.98), Inches(6.95), Inches(0.30), "GitHub:", GITHUB_URL, size=10.5, label_color=C_WHITE, link_color=C_EMERALD_LT)
    _add_text(s1, Inches(0.75), Inches(6.38), Inches(6.9), Inches(0.42), "Daffodil International University  ·  Department of CSE", size=11.5, bold=True, color=C_MINT_TEXT)

    _add_text(s1, Inches(8.56), Inches(0.72), Inches(4.3), Inches(0.30), "SUBMITTED TO", size=10.2, bold=True, color=C_EMERALD_LT)
    _add_rect(s1, Inches(8.56), Inches(1.06), Inches(4.30), Inches(1.02), fill=C_DARK, line=C_EMERALD_LT, line_pt=1.0)
    _add_text(s1, Inches(8.76), Inches(1.18), Inches(3.9), Inches(0.34), "Md. Shahriar Shakil", size=16.5, bold=True, color=C_WHITE)
    _add_text(s1, Inches(8.76), Inches(1.54), Inches(3.9), Inches(0.42), "Lecturer (Senior Scale)\nDept. of CSE, Daffodil International University", size=10.2, color=C_MINT_TEXT)

    _add_text(s1, Inches(8.56), Inches(2.40), Inches(4.3), Inches(0.30), "SUBMITTED BY  ·  GROUP 02 (ALL 5 MEMBERS)", size=10.2, bold=True, color=C_EMERALD_LT)
    for idx, m in enumerate(TEAM):
        yy = Inches(2.78 + idx * 0.80)
        _add_rect(s1, Inches(8.56), yy, Inches(4.30), Inches(0.68), fill=C_DARK, line=C_EMERALD, line_pt=0.9)
        _add_rect(s1, Inches(8.56), yy, Inches(0.46), Inches(0.68), fill=C_EMERALD, line=None)
        _add_text(s1, Inches(8.56), yy, Inches(0.46), Inches(0.68), str(m["num"]), size=13, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_text(s1, Inches(9.14), yy + Inches(0.06), Inches(3.60), Inches(0.28), m["name"], size=12.2, bold=True, color=C_WHITE)
        _add_text(s1, Inches(9.14), yy + Inches(0.34), Inches(3.60), Inches(0.24), f"ID: {m['id']}  ·  {m['tab']}", size=9.0, color=C_EMERALD_LT)

    _add_footer_all_ids(s1, 1, dark=True)
    s1.notes_slide.notes_text_frame.text = "Guideline #1: Project title, Agriculture industry, instructor, and all 5 Group 02 names & full IDs."

    # =========================================================================
    # SLIDE 2 — PRESENTATION ROADMAP & GUIDELINE CHECKLIST
    # =========================================================================
    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s2, "Roadmap & Coverage", "Team Division & Teacher Guideline Mapping (10/10 Covered)", None, 2,
                       "Show exact 5-member presentation order aligned to the live app tabs and all 10 BLC presentation criteria.")

    card_w, gap, start_x = Inches(2.28), Inches(0.20), Inches(0.55)
    for idx, m in enumerate(TEAM):
        cx = start_x + idx * (card_w + gap)
        _add_rect(s2, cx, Inches(1.30), card_w, Inches(3.96), fill=C_CARD, line=C_BORDER, line_pt=1.2)
        _add_rect(s2, cx, Inches(1.30), card_w, Inches(0.38), fill=C_DARK_MID, line=None)
        _add_text(s2, cx, Inches(1.30), card_w, Inches(0.38), f"P{m['num']}  ·  {m['slides']}", size=9.5, bold=True, color=C_EMERALD_LT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_image_fit(s2, TEAM_DIR / m["photo"], cx + Inches(0.42), Inches(1.82), Inches(1.44), Inches(1.50), add_frame=False)
        _add_text(s2, cx + Inches(0.08), Inches(3.40), card_w - Inches(0.16), Inches(0.32), m["name"], size=11.0, bold=True, color=C_DARK, align=PP_ALIGN.CENTER)
        _add_text(s2, cx + Inches(0.08), Inches(3.72), card_w - Inches(0.16), Inches(0.24), m["id"], size=9.4, bold=True, color=C_EMERALD, align=PP_ALIGN.CENTER)
        _add_text(s2, cx + Inches(0.10), Inches(4.02), card_w - Inches(0.20), Inches(0.56), m["tab"], size=10.2, bold=True, color=C_DARK_MID, align=PP_ALIGN.CENTER)
        _add_rect(s2, cx + Inches(0.22), Inches(4.68), card_w - Inches(0.44), Inches(0.38), fill=C_CARD_ALT, line=C_EMERALD, line_pt=0.8)
        _add_text(s2, cx + Inches(0.22), Inches(4.68), card_w - Inches(0.44), Inches(0.38), f"Topics {m['guide']}", size=9.0, bold=True, color=C_DARK_MID, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    kpis = [
        ("Dataset", "6,000 px", "10m Sentinel-2 L2A"),
        ("Pipeline", "21 → 23", "RobustScaler + Ratios"),
        ("Models", "9 + Vote", "6+ algorithm families"),
        ("Selected RF", "91.54%", "Val Macro-F1: 0.8571"),
        ("Voting Ens.", "91.62%", "Holdout LogLoss 0.2451"),
    ]
    for i, (lbl, val, sub) in enumerate(kpis):
        _add_kpi_tile(s2, start_x + i * (card_w + gap), Inches(5.58), card_w, Inches(1.16), lbl, val, sub, dark=(i == 3))

    # =========================================================================
    # PERSON 1: MYNUDDIN AHMED (232-15-179) — Live Predictor & Consensus [3–6]
    # =========================================================================
    p1 = TEAM[0]
    _add_speaker_divider(prs, p1, 3)

    # Slide 4 — Guideline #2: Industry Problem, Objectives & Proposed Solution
    s4 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s4, "Guideline #2 · Problem & Solution", "Industry Problem, Objectives & Proposed Solution", p1, 4,
                       "Cover Godagari AEZ-26 groundwater decline (~0.65m/yr), objectives, and end-to-end AgriSense ML solution.")
    _add_kpi_tile(s4, Inches(0.55), Inches(1.22), Inches(2.90), Inches(1.06), "Study Area", "445.69 km²", "Godagari Upazila, AEZ-26")
    _add_kpi_tile(s4, Inches(3.65), Inches(1.22), Inches(2.90), Inches(1.06), "Water Table Decline", "~0.65 m/yr", "Jahan et al. (2010)", dark=True)
    _add_kpi_tile(s4, Inches(6.75), Inches(1.22), Inches(2.90), Inches(1.06), "Boro Net Irrigation", "1,244.8 mm", "Peak demand / ha / season")
    _add_kpi_tile(s4, Inches(9.85), Inches(1.22), Inches(2.93), Inches(1.06), "Water Saving", "41.6%", "Wheat → Aus → Aman shift")

    _add_rect(s4, Inches(0.55), Inches(2.50), Inches(5.50), Inches(4.26), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s4, Inches(0.80), Inches(2.68), Inches(5.0), Inches(0.34), "Problem Statement & Objectives", size=15, bold=True, color=C_DARK_MID)
    _add_bullets(s4, Inches(0.80), Inches(3.08), Inches(5.0), Inches(3.55), [
        "Problem: Intensive dry-season Boro rice pumping accelerates Barind aquifer depletion, while ground surveys are slow and costly.",
        "Single-date satellite thresholds confuse winter crops with orchards or mixed homestead pixels; random pixel splits cause spatial leakage.",
        "Objective 1: Build a leakage-free spatial ML pipeline classifying 6,000 Sentinel-2 pixels across 4 land-cover classes.",
        "Objective 2: Benchmark 9 models (6+ families), tune via Spatial GroupKFold, explain with SHAP & deliver FAO-56 water advice.",
    ], size=11.9, space_after=9)

    _add_image_fit(s4, PLOTS / "agrisense_decision_pipeline.png", Inches(6.28), Inches(2.52), Inches(6.50), Inches(3.96))
    _add_text(s4, Inches(6.28), Inches(6.54), Inches(6.50), Inches(0.28), "Proposed Solution: AgriSense ML End-to-End Decision-Support Flow", size=9.4, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Slide 5 — Guideline #8: Live Predictor UI Demo
    s5 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s5, "Guideline #8 · Live Demo", "Live Predictor & 4-Step Defense Demo (Interactive App)", p1, 5,
                       "Demo live on agrisense-ml.streamlit.app: switch presets, move NIR band slider, show Hero Verdict & Probabilities.")
    _add_image_fit(s5, LIVE_PRED_SHOT, Inches(0.55), Inches(1.24), Inches(7.70), Inches(5.26))
    _add_text(s5, Inches(0.55), Inches(6.56), Inches(7.70), Inches(0.28), "Live capture: agrisense-ml.streamlit.app — Pill Navigation, Language Toggle & Hero Verdict", size=9.0, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    _add_rect(s5, Inches(8.48), Inches(1.24), Inches(4.30), Inches(5.52), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
    _add_text(s5, Inches(8.72), Inches(1.42), Inches(3.82), Inches(0.36), "How Live Predictor Works", size=15.5, bold=True, color=C_EMERALD_LT)
    _add_bullets(s5, Inches(8.72), Inches(1.88), Inches(3.82), Inches(4.70), [
        "1. Guided 4-Step Strip: Preset → Sentinel-2 Bands → 4-Family Vote & SHAP → Water Savings.",
        "2. 1-Click Godagari Presets: Boro Cropland, Mango Orchard, Padma Water & Settlement.",
        "3. Physics Auto-Sync derives NDVI, NDWI, NDMI & NDBI chips plus the B02–B11 Reflectance Curve live.",
        "4. Hero Verdict Card displays Cropland (99.2% · High Certainty) & 4-Class Probabilities.",
        "5. Forest-Emerald Pill Tabs + 1-Click English / বাংলা sidebar toggle for Bangladeshi farmers.",
    ], size=11.4, color=C_WHITE, space_after=9)

    # Slide 6 — Guideline #8 & #9: Live 4-Family Consensus & FAO-56 Impact
    s6 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s6, "Guideline #8 & #9 · Consensus", "4-Family Model Consensus, Live SHAP & FAO-56 Impact", p1, 6,
                       "Walk through 4/4 Unanimous Consensus on Boro Cropland (Auto-Sync ON) and 41.6% groundwater savings on 2.4 ha.")
    _add_text(s6, Inches(0.55), Inches(1.20), Inches(8.85), Inches(0.38), "Live 4-Family Model Consensus — Boro Cropland (Auto-Sync ON)", size=14.5, bold=True, color=C_DARK_MID, valign=MSO_ANCHOR.MIDDLE)
    _add_rect(s6, Inches(9.68), Inches(1.20), Inches(3.10), Inches(0.38), fill=C_CARD_ALT, line=C_EMERALD, line_pt=1.2)
    _add_text(s6, Inches(9.68), Inches(1.20), Inches(3.10), Inches(0.38), "✓  4 / 4  UNANIMOUS CONSENSUS", size=10.5, bold=True, color=C_DARK_MID, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    consensus_items = [
        ("RandomForest", "Bagging Ensemble", "Cropland", 99.2),
        ("LightGBM", "Boosting Ensemble", "Cropland", 99.9),
        ("SVC_RBF", "Kernel / Margin SVM", "Cropland", 96.5),
        ("MLPClassifier", "Neural Network", "Cropland", 95.4),
    ]
    cw, cgap = Inches(2.90), Inches(0.21)
    for i, (mname, fam, vote, conf) in enumerate(consensus_items):
        cx = Inches(0.55) + i * (cw + cgap)
        _add_rect(s6, cx, Inches(1.72), cw, Inches(1.66), fill=C_CARD, line=C_EMERALD, line_pt=1.2)
        _add_rect(s6, cx, Inches(1.72), cw, Inches(0.08), fill=C_EMERALD, line=None, rounded=False)
        _add_text(s6, cx + Inches(0.16), Inches(1.88), Inches(1.85), Inches(0.30), mname, size=13, bold=True, color=C_DARK)
        _add_rect(s6, cx + Inches(2.02), Inches(1.90), Inches(0.74), Inches(0.25), fill=C_CARD_ALT, line=C_EMERALD, line_pt=0.75)
        _add_text(s6, cx + Inches(2.02), Inches(1.90), Inches(0.74), Inches(0.25), "✓ Agree", size=8, bold=True, color=C_DARK_MID, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_text(s6, cx + Inches(0.16), Inches(2.18), Inches(2.58), Inches(0.24), fam, size=9.8, color=C_EMERALD)
        bar_w = Inches(2.56)
        _add_rect(s6, cx + Inches(0.16), Inches(2.55), bar_w, Inches(0.14), fill=C_CARD_ALT, line=None)
        _add_rect(s6, cx + Inches(0.16), Inches(2.55), bar_w * (conf / 100.0), Inches(0.14), fill=C_EMERALD, line=None)
        _add_text(s6, cx + Inches(0.16), Inches(2.82), Inches(1.65), Inches(0.30), f"Vote: {vote}", size=10.5, bold=True, color=C_TEXT)
        _add_text(s6, cx + Inches(1.85), Inches(2.82), Inches(0.90), Inches(0.30), f"{conf:.1f}%", size=12, bold=True, color=C_DARK_MID, align=PP_ALIGN.RIGHT)

    _add_rect(s6, Inches(0.55), Inches(3.64), Inches(5.95), Inches(3.12), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s6, Inches(0.82), Inches(3.82), Inches(5.4), Inches(0.34), "Consensus, SHAP & Free Voice Assistant", size=14.6, bold=True, color=C_DARK_MID)
    _add_bullets(s6, Inches(0.82), Inches(4.22), Inches(5.4), Inches(2.40), [
        "Cross-family voting prevents trusting one model blindly on ambiguous pixels.",
        "Live SHAP bars & plain-language summary explain top 2 drivers clearly.",
        "Low confidence (< 65%) automatically flags plots for manual verification.",
        "NEW — Free English / বাংলা Voice & Q&A Assistant: reads verdicts aloud & answers water/SHAP/accuracy questions (zero API key).",
    ], size=11.4, space_after=8)

    _add_image_fit(s6, LIVE_BANGLA_VOICE_SHOT, Inches(6.80), Inches(3.64), Inches(5.98), Inches(2.86))
    _add_text(s6, Inches(6.80), Inches(6.54), Inches(5.98), Inches(0.24), "Live Bangla capture: FAO-56 (29,875 → 12,439 m³, 41.6% saved) + Voice Q&A Assistant", size=8.8, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # =========================================================================
    # PERSON 2: TANVIR KABIR (232-15-753) — Compare Scenarios [7–10]
    # =========================================================================
    p2 = TEAM[1]
    _add_speaker_divider(prs, p2, 7)

    # Slide 8 — Guideline #8: Live Compare Scenarios Tab
    s8 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s8, "Guideline #8 · Live Demo", "Compare Scenarios: Side-by-Side Field Analysis", p2, 8,
                       "Explain how Scenario A (Boro Cropland) vs Scenario B (Mango Orchard at -30% moisture/NIR stress) compare live.")
    _add_image_fit(s8, COMPARE_SHOT, Inches(0.55), Inches(1.22), Inches(8.15), Inches(5.32))
    _add_text(s8, Inches(0.55), Inches(6.58), Inches(8.15), Inches(0.28), "Live capture: agrisense-ml.streamlit.app — Compare Scenarios (-30% Drought Stress on Scenario B)", size=9.2, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    _add_rect(s8, Inches(8.92), Inches(1.22), Inches(3.86), Inches(5.54), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
    _add_text(s8, Inches(9.16), Inches(1.42), Inches(3.38), Inches(0.36), "How Comparator Works", size=15, bold=True, color=C_EMERALD_LT)
    _add_bullets(s8, Inches(9.16), Inches(1.90), Inches(3.38), Inches(4.55), [
        "Select any two Godagari presets side-by-side (Scenario A baseline vs. Scenario B target).",
        "Adjust 'Moisture/NIR Shift' from -40% (severe drought) to +40% (wet canopy).",
        "Updates NIR_B08, NDMI_Moisture & NDVI_Rabi dynamically and reruns RandomForest + 4-Family Consensus.",
        "Dual SHAP charts reveal how feature importance shifts under stress.",
    ], size=12.0, color=C_WHITE, space_after=11)

    # Slide 9 — Drought & Moisture Stress Test (Verified numbers!)
    s9 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s9, "Scenario Testing", "Quantitative Drought & Moisture Stress Simulation", p2, 9,
                       "Walk through exact confidence shift from Mango Orchard 0% (96.7%) down to -30% stress (75.8%).")
    _add_image_fit(s9, drought_chart, Inches(0.55), Inches(1.28), Inches(7.25), Inches(5.18))
    _add_text(s9, Inches(0.55), Inches(6.54), Inches(7.25), Inches(0.28), "Verified via models/tuned_pipelines.joblib (RandomForest Tuned, preset features without Auto-Sync)", size=9.0, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    _add_rect(s9, Inches(8.04), Inches(1.28), Inches(4.74), Inches(2.44), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s9, Inches(8.30), Inches(1.46), Inches(4.2), Inches(0.34), "Stress-Test Highlights", size=15, bold=True, color=C_DARK_MID)
    _add_bullets(s9, Inches(8.30), Inches(1.88), Inches(4.2), Inches(1.7), [
        "Baseline Boro Cropland: 98.3% (4/4 agree).",
        "Healthy Mango Orchard (0%): 96.7% Tree_Cover.",
        "Under -30% NIR/Moisture drought: confidence drops -20.9 pts → 75.8%.",
    ], size=12.0, space_after=8)

    _add_rect(s9, Inches(8.04), Inches(3.94), Inches(4.74), Inches(2.52), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
    _add_text(s9, Inches(8.30), Inches(4.12), Inches(4.2), Inches(0.34), "Why Agronomists Need This", size=15, bold=True, color=C_EMERALD_LT)
    _add_bullets(s9, Inches(8.30), Inches(4.54), Inches(4.2), Inches(1.75), [
        "Early Warning: Detects moisture-stressed canopies before total crop failure.",
        "Action Trigger: Dropping confidence (< 65% threshold) alerts field officers to inspect in person.",
        "Zero Risk: Test 'what-if' climate shocks without waiting for next season.",
    ], size=11.8, color=C_WHITE, space_after=8)

    # Slide 10 — Guideline #9: Industry Benefits
    s10 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s10, "Guideline #9 · Industry Benefits", "Practical Benefits for High Barind Smart Agriculture", p2, 10,
                       "Connect Compare Scenarios and AgriSense ML outputs to real-world savings for farmers, researchers, and policy planners.")
    b_cards = [
        ("Farmers & Cooperatives", "Accessible Plot Screening", [
            "Replaces slow physical surveys with instant Sentinel-2 classification.",
            "English / বাংলা toggle + free Voice Q&A helps local farmers use verdicts easily.",
            "Compares Boro vs. Wheat/Aus/Aman (41.6% water saved) & BDT/m³ pumping costs.",
        ], C_CARD, C_TEXT, C_DARK_MID, C_BORDER),
        ("Extension Officers & DAE", "Explainable Water Budgeting", [
            "Separates active cropland (94.37% pure accuracy) from perennial orchards.",
            "4-Family Consensus & SHAP prevent black-box irrigation decisions.",
            "Saved SQLite history logs track plot trends across visits.",
        ], C_DARK_MID, C_WHITE, C_EMERALD_LT, C_EMERALD_LT),
        ("Industry & AgTech Teams", "API & Cloud Ready", [
            "Live Streamlit Cloud app with 24/7 Playwright keep-alive workflow.",
            "FastAPI REST endpoint (/predict, /health, /models) ready for mobile apps.",
            "9/9 automated pytest checks verify leakage, agronomy & bilingual helpers.",
        ], C_CARD, C_TEXT, C_DARK_MID, C_BORDER),
    ]
    bw, bgap = Inches(3.90), Inches(0.26)
    for i, (tag, btitle, bullets, bg, fg, tc, bd) in enumerate(b_cards):
        bx = Inches(0.55) + i * (bw + bgap)
        _add_rect(s10, bx, Inches(1.42), bw, Inches(4.56), fill=bg, line=bd, line_pt=1.3)
        _add_rect(s10, bx, Inches(1.42), bw, Inches(0.08), fill=C_EMERALD_LT if bg == C_DARK_MID else C_EMERALD, line=None, rounded=False)
        _add_text(s10, bx + Inches(0.22), Inches(1.66), bw - Inches(0.44), Inches(0.26), tag.upper(), size=9.2, bold=True, color=tc)
        _add_text(s10, bx + Inches(0.22), Inches(1.94), bw - Inches(0.44), Inches(0.40), btitle, size=16.5, bold=True, color=fg)
        _add_bullets(s10, bx + Inches(0.22), Inches(2.50), bw - Inches(0.44), Inches(3.2), bullets, size=12.2, color=fg, space_after=11)

    _add_rect(s10, Inches(0.55), Inches(6.22), Inches(12.23), Inches(0.62), fill=C_CARD_ALT, line=C_EMERALD)
    _add_text(s10, Inches(0.80), Inches(6.28), Inches(11.7), Inches(0.50), "Impact Summary: AgriSense ML bridges research ML and field usability — turning 10m multi-temporal Earth observation into transparent, water-saving advisory decisions aligned with Barind sustainability goals.", size=11.0, bold=True, color=C_DARK_MID, valign=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)

    # =========================================================================
    # PERSON 3: RIFAH SUNJIDAH REMU (232-15-130) — Spatial Map & Batch CSV [11–14]
    # =========================================================================
    p3 = TEAM[2]
    _add_speaker_divider(prs, p3, 11)

    # Slide 12 — 6-Stage Cartographic Navigator
    s12 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s12, "Guideline #8 · GIS Twin", "Interactive 6-Stage Cartographic Navigator (Orbit → Parcels)", p3, 12,
                       "Demo clicking 01 Earth Orbit through 06 Field Parcels on Esri True Color satellite tiles.")
    _add_rect(s12, Inches(0.55), Inches(1.26), Inches(5.15), Inches(5.48), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s12, Inches(0.82), Inches(1.48), Inches(4.6), Inches(0.36), "Space-to-Field Storytelling Map", size=15.5, bold=True, color=C_DARK_MID)
    _add_bullets(s12, Inches(0.82), Inches(1.96), Inches(4.6), Inches(4.5), [
        "6 Smooth Leaflet Stages: 01 Earth Orbit → 02 South Asia → 03 Bangladesh → 04 Rajshahi → 05 Godagari → 06 Field Parcels.",
        "Basemap Switcher: Esri True Color satellite imagery, Carto Dark Emerald & OpenStreetMap.",
        "Auto Tour & Animated Sentinel-2 MSI Swath (786 km orbit pass overlay).",
        "4 Validation Plots in Godagari (Cropland, Mango Orchard, Padma Water & Settlement) with NDVI & FAO-56 hover tooltips.",
    ], size=12.4, space_after=11)
    _add_image_fit(s12, LIVE_NAV_SHOT, Inches(5.98), Inches(1.26), Inches(6.80), Inches(5.18))
    _add_text(s12, Inches(5.98), Inches(6.52), Inches(6.80), Inches(0.30), "Live capture: agrisense-ml.streamlit.app — 6-Stage Cartographic Navigator (06. Field Parcels)", size=9.2, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Slide 13 — Holdout Spatial Classification Map & Error Hotspots
    s13 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s13, "Spatial Evaluation", "Holdout Spatial Map: Pure Interior vs. Mixed Boundaries", p3, 13,
                       "Walk through verified holdout_predictions_map.csv metrics: 1,205 test pixels, 94.37% pure vs 84.66% mixed.")
    _add_kpi_tile(s13, Inches(0.55), Inches(1.22), Inches(2.90), Inches(1.06), "Holdout Pixels", "1,205 px", "Overall acc: 91.54%")
    _add_kpi_tile(s13, Inches(3.65), Inches(1.22), Inches(2.90), Inches(1.06), "Pure Interior", "94.37%", "853 px · 48 errors", dark=True)
    _add_kpi_tile(s13, Inches(6.75), Inches(1.22), Inches(2.90), Inches(1.06), "Mixed Boundary", "84.66%", "352 px · 54 errors")
    _add_kpi_tile(s13, Inches(9.85), Inches(1.22), Inches(2.93), Inches(1.06), "Total Errors", "102 px", "52.9% at parcel edges")

    _add_image_fit(s13, EDA_PLOTS / "spatial_blocks_map.png", Inches(0.55), Inches(2.48), Inches(6.10), Inches(4.30))
    _add_rect(s13, Inches(6.92), Inches(2.48), Inches(5.86), Inches(4.30), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s13, Inches(7.18), Inches(2.70), Inches(5.35), Inches(0.36), "Interactive Map Features in Live App", size=15.5, bold=True, color=C_DARK_MID)
    _add_bullets(s13, Inches(7.18), Inches(3.18), Inches(5.35), Inches(3.35), [
        "3 Map Layers: Predicted Class, True Ground Truth & Error Hotspots (Pure vs. Mixed).",
        "Geo Basemap Selector: carto-positron, carto-darkmatter & open-street-map tiles mapped to Godagari WGS84 coords.",
        "Distinct diamond/cross markers highlight all 102 misclassified pixels with hover confidence %.",
        "Inspect Misclassified Boundary Pixel selector runs live local SHAP diagnosis directly below the map.",
    ], size=12.4, space_after=11)

    # Slide 14 — Batch Field CSV Analyzer & System Architecture
    s14 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s14, "Batch Inference & Stack", "Batch Field CSV Analyzer & System Architecture", p3, 14,
                       "Explain multi-pixel CSV scoring workflow and how the spatial tab integrates with the full AgriSense ML architecture.")
    _add_rect(s14, Inches(0.55), Inches(1.26), Inches(4.55), Inches(5.52), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
    _add_text(s14, Inches(0.80), Inches(1.48), Inches(4.05), Inches(0.36), "Batch Field CSV Workflow", size=15.5, bold=True, color=C_EMERALD_LT)
    _add_bullets(s14, Inches(0.80), Inches(1.98), Inches(4.05), Inches(4.55), [
        "1-Click Sample Download: Balanced 60-pixel Godagari test CSV (unlabeled, 21 features).",
        "Instant Validation: Checks required Sentinel-2 feature columns before running batch inference.",
        "Visual Summaries: KPI metrics (Pixels Classified, Cropland Share, Mean Confidence) + Bar & Pie charts.",
        "Export Ready: Download 'agrisense_batch_predictions.csv' with predicted class & confidence %.",
        "Integrated with SQLite History, FastAPI (/predict) & Streamlit Cloud auto-deploy.",
    ], size=12.0, color=C_WHITE, space_after=11)

    _add_image_fit(s14, PLOTS / "system_architecture_diagram.png", Inches(5.36), Inches(1.28), Inches(7.42), Inches(5.16))
    _add_text(s14, Inches(5.36), Inches(6.50), Inches(7.42), Inches(0.28), "AgriSense ML Layered Architecture — Offline ML Pipeline → Web App, Batch CSV & FastAPI", size=9.2, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # =========================================================================
    # PERSON 4: MD NAZMUS SAKIB (232-15-777) — EDA, Ablation & Errors [15–18]
    # =========================================================================
    p4 = TEAM[3]
    _add_speaker_divider(prs, p4, 15)

    # Slide 16 — Guideline #3: Dataset & EDA
    s16 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s16, "Guideline #3 · Dataset & EDA", "Dataset Quality, Class Balance & Outlier Analysis", p4, 16,
                       "Audit 6,000 Sentinel-2 L2A pixels, 0 missing/duplicates, class imbalance (Water 45.8%), and genuine physical extremes.")
    _add_kpi_tile(s16, Inches(0.55), Inches(1.22), Inches(2.90), Inches(1.06), "Total Samples", "6,000 px", "ESA WorldCover labels")
    _add_kpi_tile(s16, Inches(3.65), Inches(1.22), Inches(2.90), Inches(1.06), "Missing / Duplicates", "0 / 0", "Clean source matrix")
    _add_kpi_tile(s16, Inches(6.75), Inches(1.22), Inches(2.90), Inches(1.06), "Pure Interior", "4,015 px", "66.9% homogeneous")
    _add_kpi_tile(s16, Inches(9.85), Inches(1.22), Inches(2.93), Inches(1.06), "Mixed Boundary", "1,985 px", "33.1% edge pixels", dark=True)

    _add_image_fit(s16, EDA_PLOTS / "class_distribution.png", Inches(0.55), Inches(2.48), Inches(5.85), Inches(3.98))
    _add_image_fit(s16, EDA_PLOTS / "feature_boxplots_outliers.png", Inches(6.65), Inches(2.48), Inches(6.13), Inches(3.98))
    _add_text(s16, Inches(0.55), Inches(6.54), Inches(12.23), Inches(0.38), "Source: Copernicus Sentinel-2 L2A (10m) + ESA WorldCover. Water = 2,746 (45.8%), Tree_Cover = 1,242, Built_Up = 1,055, Cropland = 957 → Macro-F1 & Balanced Acc tracked alongside Accuracy. Heavy tails reflect real surfaces (water vs. roofs), kept via RobustScaler.", size=9.8, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Slide 17 — Guideline #3 & #4: Correlations, Preprocessing & Feature Engineering
    s17 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s17, "Guideline #3 & #4 · Preprocessing", "Correlations, Spatial Split & 23-Feature RobustScaler Pipeline", p4, 17,
                       "Match Final Report verbatim: AgroSpectralFeatureEngineer adds 2 ratios (21 -> 23), median imputation, RobustScaler inside Pipeline.")
    _add_image_fit(s17, EDA_PLOTS / "correlation_heatmap.png", Inches(0.55), Inches(1.26), Inches(6.75), Inches(5.48))

    _add_rect(s17, Inches(7.56), Inches(1.26), Inches(5.22), Inches(2.60), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s17, Inches(7.82), Inches(1.44), Inches(4.7), Inches(0.34), "Correlation & Leakage Prevention", size=14.8, bold=True, color=C_DARK_MID)
    _add_bullets(s17, Inches(7.82), Inches(1.86), Inches(4.7), Inches(1.85), [
        "Seasonal NDVI/NDWI differ sharply from single-date bands, distinguishing Boro rice from mango orchards.",
        "Dropped metadata & legacy predictions: sample_idx, row, col, is_pure, y_true, pred_*.",
        "North (60%) → Central (20%) → South (20%) block split guarantees ZERO row overlap.",
    ], size=11.6, space_after=7)

    _add_rect(s17, Inches(7.56), Inches(4.06), Inches(5.22), Inches(2.68), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
    _add_text(s17, Inches(7.82), Inches(4.24), Inches(4.7), Inches(0.34), "sklearn Pipeline (21 → 23 Features)", size=14.8, bold=True, color=C_EMERALD_LT)
    _add_bullets(s17, Inches(7.82), Inches(4.66), Inches(4.7), Inches(1.90), [
        "1. AgroSpectralFeatureEngineer: adds NIR_Red_Ratio (B08/B04) & SWIR_NIR_Stress_Ratio (B11/B08).",
        "2. SimpleImputer(strategy='median') handles missing values safely.",
        "3. RobustScaler() scales using IQR/median (outlier-resilient), fitted ONLY on training folds.",
    ], size=11.6, color=C_WHITE, space_after=8)

    # Slide 18 — Ablation, Buffer Verification, Limitations & Future Work (Guideline #4 & #9)
    s18 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s18, "Guideline #4 & #9 · Validation", "Feature Ablation, Buffer Check, Limitations & Future Work", p4, 18,
                       "Prove multi-temporal value (+6.89% acc) and zero leakage across 0–1000m buffers; candidly state limitations & future work.")
    _add_image_fit(s18, ab_chart, Inches(0.55), Inches(1.22), Inches(12.23), Inches(3.38))

    _add_rect(s18, Inches(0.55), Inches(4.78), Inches(5.95), Inches(2.04), fill=C_CARD, line=C_AMBER, line_pt=1.3)
    _add_text(s18, Inches(0.80), Inches(4.94), Inches(5.45), Inches(0.32), "Key Findings & Honest Limitations", size=14.2, bold=True, color=C_AMBER)
    _add_bullets(s18, Inches(0.80), Inches(5.30), Inches(5.45), Inches(1.40), [
        "Multi-temporal + engineered ratios boost accuracy 84.65% → 91.54% (+6.89%).",
        "1,000m exclusion buffer still holds 93.11% (n=450) — no spatial memorization.",
        "Mixed 10m edges drop to 84.66%; optical bands affected by monsoon clouds; screening tool only.",
    ], size=10.9, space_after=6)

    _add_rect(s18, Inches(6.80), Inches(4.78), Inches(5.98), Inches(2.04), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.3)
    _add_text(s18, Inches(7.06), Inches(4.94), Inches(5.45), Inches(0.32), "Future Work & Scalability", size=14.2, bold=True, color=C_EMERALD_LT)
    _add_bullets(s18, Inches(7.06), Inches(5.30), Inches(5.45), Inches(1.40), [
        "Fuse Sentinel-1 SAR radar for cloud-free monsoon crop monitoring.",
        "Integrate live IoT soil moisture probes & local weather stations.",
        "Extend live Bangla/Voice web advisory into an offline Android app & SMS alert bot.",
    ], size=10.9, color=C_WHITE, space_after=6)

    # =========================================================================
    # PERSON 5: SABBIR RAIHAN (232-15-382) — 9-Model Benchmark & SHAP [19–22]
    # =========================================================================
    p5 = TEAM[4]
    _add_speaker_divider(prs, p5, 19)

    # Slide 20 — Guideline #4 & #6: Model Development & 9-Model Comparison
    s20 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s20, "Guideline #4 & #6 · Benchmark", "9 Classifiers (6+ Families) & Soft-Voting Comparison", p5, 20,
                       "Match Final Report verbatim: RandomForest (Tuned) chosen by Central-Val Macro-F1 (0.8571); VotingEnsemble highest holdout (91.62%, LogLoss 0.2451).")
    base_df = pd.read_csv(REPORTS / "baseline_model_comparison.csv")
    rows_20 = [
        [r["model_name"], r["algorithm_family"].split(" / ")[0], f"{r['val_accuracy_pct']:.2f}%", f"{r['test_accuracy_pct']:.2f}%", f"{r['test_macro_f1']:.4f}", f"{r['test_roc_auc']:.4f}"]
        for _, r in base_df.iterrows()
    ]
    rows_20.append(["VotingEnsemble*", "Soft-Voting Ens.", "—", "91.62%", "0.8222", "—"])
    t20 = s20.shapes.add_table(11, 6, Inches(0.55), Inches(1.24), Inches(6.25), Inches(4.78))
    _style_table(
        t20.table,
        [Inches(1.62), Inches(1.28), Inches(0.82), Inches(0.86), Inches(0.86), Inches(0.81)],
        ["Model", "Family", "Val Acc", "Test Acc", "Macro-F1", "AUC"],
        rows_20,
        font_size=9.2,
        highlight_row=0,
    )
    _add_image_fit(s20, lead_chart, Inches(7.00), Inches(1.26), Inches(5.78), Inches(4.36))
    _add_rect(s20, Inches(0.55), Inches(6.14), Inches(12.23), Inches(0.68), fill=C_CARD_ALT, line=C_EMERALD)
    _add_text(s20, Inches(0.78), Inches(6.20), Inches(11.75), Inches(0.56), "Report Consistency: RandomForest (Tuned) selected for deployment via highest Central-Val Macro-F1 (0.8571). *VotingEnsemble (RF+LightGBM+SVC_RBF) achieved highest holdout Acc (91.62%), Balanced Acc (81.15%), Macro-F1 (0.8222) & lowest Log Loss (0.2451).", size=9.8, bold=True, color=C_DARK_MID, valign=MSO_ANCHOR.MIDDLE)

    # Slide 21 — Guideline #5 & #6: Hyperparameter Tuning & Diagnostic Curves
    s21 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s21, "Guideline #5 & #6 · Tuning", "5-Fold Spatial GroupKFold Tuning, Confusion Matrix & ROC", p5, 21,
                       "Walk through Before vs After tuning deltas (LightGBM +1.08%, MLP +0.33%) plus Confusion Matrix & ROC-AUC = 0.9741.")
    tune_df = pd.read_csv(REPORTS / "tuning_before_after.csv")
    rows_21 = [
        [r["model_name"], f"{r['before_accuracy_pct']:.2f}%", f"{r['after_accuracy_pct']:.2f}%", f"{r['accuracy_delta_pct']:+.2f}%", f"{r['before_log_loss']:.3f}→{r['after_log_loss']:.3f}", f"{r['best_cv_macro_f1']:.4f}"]
        for _, r in tune_df.iterrows()
    ]
    t21 = s21.shapes.add_table(5, 6, Inches(0.55), Inches(1.24), Inches(6.05), Inches(2.26))
    _style_table(
        t21.table,
        [Inches(1.36), Inches(0.84), Inches(0.84), Inches(0.80), Inches(1.25), Inches(0.96)],
        ["Model", "Before", "After", "Δ Acc", "LogLoss", "CV F1"],
        rows_21,
        font_size=9.5,
        highlight_row=0,
    )
    _add_image_fit(s21, PLOTS / "tuning_before_after.png", Inches(6.82), Inches(1.24), Inches(5.96), Inches(2.28))

    _add_image_fit(s21, PLOTS / "confusion_matrix.png", Inches(0.55), Inches(3.72), Inches(5.95), Inches(3.10))
    _add_image_fit(s21, PLOTS / "roc_curves.png", Inches(6.82), Inches(3.72), Inches(5.96), Inches(3.10))

    # Slide 22 — Guideline #7: SHAP Explainability & Interpretation
    s22 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s22, "Guideline #7 · Explainability", "Global & Local SHAP Interpretation (Why the Model Decides)", p5, 22,
                       "Explain top seasonal NDVI/NDWI drivers globally and the exact true Cropland pixel predicted as Permanent_Water due to elevated NDWI.")
    _add_image_fit(s22, PLOTS / "shap_summary_beeswarm.png", Inches(0.55), Inches(1.24), Inches(5.98), Inches(4.56))
    _add_image_fit(s22, PLOTS / "shap_misclassified_sample.png", Inches(6.78), Inches(1.24), Inches(6.00), Inches(4.56))
    _add_rect(s22, Inches(0.55), Inches(5.94), Inches(12.23), Inches(0.90), fill=C_CARD, line=C_BORDER)
    _add_bullets(s22, Inches(0.82), Inches(6.02), Inches(11.7), Inches(0.76), [
        "Global SHAP: Seasonal NDVI min/std/amplitude & NDWI_Seasonal_Max dominate separation of Cropland, Tree_Cover, Water & Built_Up.",
        "Local Error Diagnosis: A true Cropland mixed-boundary pixel was mispredicted as Permanent_Water (75.0%) due to elevated NDWI-seasonal behavior — confirming physical ambiguity at flooded field edges.",
    ], size=11.0, space_after=4)

    # =========================================================================
    # SLIDE 23 — GUIDELINE #10: INDIVIDUAL CONTRIBUTIONS & AI USAGE DECLARATION
    # =========================================================================
    s23 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(s23, "Guideline #10 · Ethics & Team", "Individual Team Contributions & AI Usage Declaration", None, 23,
                       "Mandatory Guideline #10 slide matching Final Report Tables 19 & 20 verbatim (~18% AI contribution, strictly <25% policy).")

    _add_text(s23, Inches(0.55), Inches(1.24), Inches(7.15), Inches(0.36), "Individual Contributions — Group 02 (20% Each)", size=15.5, bold=True, color=C_DARK_MID)
    t23 = s23.shapes.add_table(6, 4, Inches(0.55), Inches(1.66), Inches(7.35), Inches(4.35))
    contrib_rows = [
        [m["name"], m["id"], f"{m['tab']}\n({m['report_role']})", "20%"]
        for m in TEAM
    ]
    _style_table(
        t23.table,
        [Inches(1.80), Inches(1.18), Inches(3.67), Inches(0.70)],
        ["Member", "Student ID", "Presentation Tab & Report Role", "Share"],
        contrib_rows,
        font_size=9.8,
    )
    _add_rect(s23, Inches(0.55), Inches(6.18), Inches(7.35), Inches(0.60), fill=C_CARD_ALT, line=C_EMERALD)
    _add_text(s23, Inches(0.76), Inches(6.24), Inches(6.95), Inches(0.48), "All 5 members participate in the live in-class demonstration and explain their assigned section & ML evidence.", size=10.2, bold=True, color=C_DARK_MID, valign=MSO_ANCHOR.MIDDLE)

    # Right panel: Mandatory AI Usage Declaration (<25% Policy)
    _add_rect(s23, Inches(8.18), Inches(1.24), Inches(4.60), Inches(5.54), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.5)
    _add_text(s23, Inches(8.46), Inches(1.46), Inches(4.04), Inches(0.34), "MANDATORY AI USAGE DECLARATION", size=11.5, bold=True, color=C_EMERALD_LT)
    _add_kpi_tile(s23, Inches(8.46), Inches(1.90), Inches(4.04), Inches(1.06), "Estimated AI Contribution", "~18%", "Strictly below 25% course limit", dark=True)
    _add_text(s23, Inches(8.46), Inches(3.16), Inches(4.04), Inches(0.28), "AI Tools Used:", size=10.5, bold=True, color=C_EMERALD_LT)
    _add_text(s23, Inches(8.46), Inches(3.44), Inches(4.04), Inches(0.34), "Google Antigravity / Gemini AI Assistant", size=11.5, bold=True, color=C_WHITE)
    _add_text(s23, Inches(8.46), Inches(3.90), Inches(4.04), Inches(0.28), "Areas of Assistance:", size=10.5, bold=True, color=C_EMERALD_LT)
    _add_text(s23, Inches(8.46), Inches(4.18), Inches(4.04), Inches(0.88), "Initial modular boilerplate, debugging Streamlit Cloud cross-OS model loading, plot/diagram formatting, bilingual/voice UI polish & slide layout review.", size=10.4, color=C_MINT_TEXT)
    _add_text(s23, Inches(8.46), Inches(5.16), Inches(4.04), Inches(0.28), "Student Verification Statement:", size=10.5, bold=True, color=C_EMERALD_LT)
    _add_text(s23, Inches(8.46), Inches(5.44), Inches(4.04), Inches(1.16), "All experiments, spatial splits, 9-model benchmarks, tuning runs, SHAP outputs, SQLite logs, FAO-56 metrics & 9/9 tests were independently executed and verified by all five members of Group 02.", size=10.2, color=C_WHITE)

    # =========================================================================
    # SLIDE 24 — CONCLUSION, LIVE DEMO LINKS & THANK YOU / Q&A
    # =========================================================================
    s24 = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s24, C_DARK)
    _add_rect(s24, Inches(6.02), Inches(0.68), Inches(1.30), Inches(1.30), fill=C_WHITE, line=C_EMERALD_LT, line_pt=2.0)
    _add_image_fit(s24, LOGO_PATH, Inches(6.12), Inches(0.78), Inches(1.10), Inches(1.10), add_frame=False)

    _add_text(s24, Inches(1.2), Inches(2.18), Inches(10.93), Inches(0.82), "Thank You!", size=52, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    _add_text(s24, Inches(1.2), Inches(3.00), Inches(10.93), Inches(0.48), "Live Application Demonstration & Q&A Welcome", size=20.5, color=C_EMERALD_LT, align=PP_ALIGN.CENTER)

    end_cards = [
        ("91.54% Selected RF", "91.62% VotingEnsemble · 0.9741 ROC-AUC"),
        ("Transparent & Verified", "SHAP + 0–1,000m spatial checks · 9/9 pytest"),
        ("Actionable & Accessible", "41.6% saved · Free Bangla & Voice Q&A"),
    ]
    for i, (et, ed) in enumerate(end_cards):
        ex = Inches(1.15 + i * 3.82)
        _add_rect(s24, ex, Inches(3.86), Inches(3.40), Inches(1.18), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
        _add_text(s24, ex + Inches(0.18), Inches(4.04), Inches(3.04), Inches(0.38), et, size=16, bold=True, color=C_EMERALD_LT, align=PP_ALIGN.CENTER)
        _add_text(s24, ex + Inches(0.18), Inches(4.48), Inches(3.04), Inches(0.40), ed, size=10.5, color=C_MINT_TEXT, align=PP_ALIGN.CENTER)

    _add_link_line(s24, Inches(0.8), Inches(5.42), Inches(11.73), Inches(0.42), "Live Demo:", LIVE_DEMO_URL, size=14.5, label_color=C_WHITE, link_color=C_EMERALD_LT, align=PP_ALIGN.CENTER)
    _add_link_line(s24, Inches(0.8), Inches(5.86), Inches(11.73), Inches(0.38), "GitHub Repo:", GITHUB_URL, size=13.5, label_color=C_MINT_TEXT, link_color=C_EMERALD_LT, align=PP_ALIGN.CENTER)
    _add_text(s24, Inches(0.8), Inches(6.34), Inches(11.73), Inches(0.36), "Submitted To: Md. Shahriar Shakil  ·  Lecturer (Senior Scale), Dept. of CSE, DIU", size=11, color=C_MINT_TEXT, align=PP_ALIGN.CENTER)

    _add_footer_all_ids(s24, 24, dark=True)
    s24.notes_slide.notes_text_frame.text = "Thank Md. Shahriar Shakil and invite questions while switching to https://agrisense-ml.streamlit.app/."

    prs.save(OUTPUT_PPTX)
    return OUTPUT_PPTX


if __name__ == "__main__":
    out = build_deck()
    print(f"SAVED: {out} ({out.stat().st_size:,} bytes)")
