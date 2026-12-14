"""Build the official 23-slide CSE431 Group 02 AgriSense ML presentation (.pptx).

Structure mirrors the team's demo pattern:
  - Slide 1: Cover Slide (Title, Instructor, Course/Section, Group 02 Roster)
  - Slide 2: Team Roadmap & Key KPIs
  - Members 1–5: Each gets 1 Speaker Divider (ID + Photo + Scope) + 3 Content Slides
  - Slide 23: Conclusion, Live Links & Thank You / Q&A
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
LOGO_PATH = ROOT / "assets" / "agrisense_ml_logo.jpg"
DOCS_DIR = ROOT / "docs"
OUTPUT_PPTX = DOCS_DIR / "AgriSense_ML_Presentation.pptx"
CHART_DIR = PLOTS / "pptx_charts"

PRES_ASSETS = ROOT / "assets" / "presentation"
LIVE_NAV_SHOT = PRES_ASSETS / "cartographic_map.png"
LIVE_PRED_SHOT = PRES_ASSETS / "live_predictor.png"

# Botanical Greenery / Forest-Emerald Theme Palette
C_DARK = RGBColor(0x03, 0x20, 0x16)       # Deep Forest
C_DARK_MID = RGBColor(0x06, 0x4E, 0x3B)   # Emerald Deep
C_EMERALD = RGBColor(0x05, 0x96, 0x69)    # Primary Emerald
C_EMERALD_LT = RGBColor(0x34, 0xD3, 0x99) # Bright Mint Accent
C_BG_LIGHT = RGBColor(0xF1, 0xF9, 0xF4)   # Soft Botanical Canvas
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)       # Crisp White Card
C_CARD_ALT = RGBColor(0xE6, 0xF5, 0xEC)   # Pale Sage Card
C_BORDER = RGBColor(0xA7, 0xF3, 0xD0)     # Soft Emerald Border
C_TEXT = RGBColor(0x06, 0x23, 0x17)       # Dark Forest Ink
C_MUTED = RGBColor(0x3B, 0x55, 0x4A)      # Muted Sage Text
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_MINT_TEXT = RGBColor(0xD1, 0xFA, 0xE5)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_BLUE = RGBColor(0x02, 0x84, 0xC7)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
FONT = "Segoe UI"

TEAM = [
    {
        "num": 1,
        "name": "Mynuddin Ahmed",
        "id": "232-15-179",
        "role": "Problem, Live Predictor & 4-Family Consensus",
        "photo": "mynuddin_ahmed.jpg",
        "slides": "Slides 3–6",
        "focus": [
            "High Barind groundwater crisis & Godagari study scope",
            "Live Predictor UI, presets, bands & Hero Verdict demo",
            "4-Family Consensus, live SHAP & FAO-56 water savings",
        ],
    },
    {
        "num": 2,
        "name": "Tanvir Kabir",
        "id": "232-15-753",
        "role": "EDA, Spatial Splitting & Preprocessing",
        "photo": "tanvir_kabir.jpg",
        "slides": "Slides 7–10",
        "focus": [
            "Class distribution, zero missing values & pixel purity",
            "21-feature correlation structure & spectral cues",
            "Spatial blocking & 23-feature leakage-free pipeline",
        ],
    },
    {
        "num": 3,
        "name": "Rifah Sunjidah Remu",
        "id": "232-15-130",
        "role": "Model Development & Benchmarking",
        "photo": "rifah_sunjidah_remu.jpg",
        "slides": "Slides 11–14",
        "focus": [
            "9 classifiers across 6 distinct algorithm families",
            "Spatial holdout benchmark & model ranking",
            "Confusion matrix & multi-class ROC-AUC diagnostics",
        ],
    },
    {
        "num": 4,
        "name": "Sabbir Raihan",
        "id": "232-15-382",
        "role": "Tuning, Scientific Validation & SHAP",
        "photo": "sabbir_raihan.jpg",
        "slides": "Slides 15–18",
        "focus": [
            "5-fold Spatial GroupKFold tuning (Before vs. After)",
            "Feature ablation & spatial buffer leakage checks",
            "Global SHAP drivers & mixed-boundary error analysis",
        ],
    },
    {
        "num": 5,
        "name": "Md Nazmus Sakib",
        "id": "232-15-777",
        "role": "Architecture, 6-Stage Map, API & Deployment",
        "photo": "md_nazmus_sakib.jpg",
        "slides": "Slides 19–22",
        "focus": [
            "End-to-end layered system architecture & tech stack",
            "Forest-Emerald UI, Auth & 6-Stage Cartographic Map",
            "FastAPI, SQLite, 8/8 pytest & Cloud deployment",
        ],
    },
]


def _generate_emerald_charts() -> tuple[Path, Path]:
    """Generate two crisp 300-DPI emerald-styled charts from verified CSV reports."""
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
    fig, ax = plt.subplots(figsize=(6.7, 4.35), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FCFA")
    bars = ax.barh(base_df["model_name"], base_df["test_accuracy_pct"], color=colors, height=0.64)
    ax.set_xlim(82, 95.5)
    ax.set_xlabel("Spatial Holdout Accuracy (%)", fontsize=10, color="#062317", fontweight="bold")
    ax.set_title("9-Model Baseline Accuracy (6 Families)", fontsize=12, color="#062317", fontweight="bold", pad=10)
    ax.grid(axis="x", color="#D1FAE5", linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    for bar, val, fam in zip(bars, base_df["test_accuracy_pct"], base_df["algorithm_family"]):
        ax.text(val + 0.16, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5, fontweight="bold", color="#062317")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#A7F3D0")
    ax.spines["bottom"].set_color("#A7F3D0")
    ax.tick_params(colors="#062317", labelsize=9)
    plt.tight_layout()
    lead_path = CHART_DIR / "leaderboard_9models.png"
    fig.savefig(lead_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # 2. Ablation & Buffer side-by-side figure
    abl_df = pd.read_csv(REPORTS / "ablation_study.csv")
    buf_df = pd.read_csv(REPORTS / "spatial_buffer_results.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.35), dpi=300)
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
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.2f}%\n(F1 {mf:.3f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#062317")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot(buf_df["buffer_meters"], buf_df["holdout_accuracy_pct"], marker="o", linewidth=2.6, markersize=8, color="#059669", label="Accuracy (%)")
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

    return lead_path, ab_path


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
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


def _add_bullets(slide, x, y, w, h, items: list[str], size=13.5, color=C_TEXT, space_after=8):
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
    """Place an image inside (x, y, w, h) preserving exact aspect ratio without stretching."""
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
        draw_w = w
        draw_h = w / img_ratio
        draw_x = x
        draw_y = y + (h - draw_h) / 2
    else:
        draw_h = h
        draw_w = h * img_ratio
        draw_x = x + (w - draw_w) / 2
        draw_y = y
    slide.shapes.add_picture(str(img_path), draw_x, draw_y, width=draw_w, height=draw_h)


def _add_header_footer(slide, section_tag: str, title: str, speaker: dict, slide_no: int, total_slides: int, notes: str = ""):
    _set_bg(slide, C_BG_LIGHT)
    # Top slim dark forest strip
    _add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.95), fill=C_DARK, line=None, rounded=False)
    _add_rect(slide, Inches(0), Inches(0.95), SLIDE_W, Inches(0.05), fill=C_EMERALD_LT, line=None, rounded=False)

    # Section tag pill
    pill = _add_rect(slide, Inches(0.55), Inches(0.14), Inches(3.2), Inches(0.24), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=0.75)
    _add_text(slide, Inches(0.6), Inches(0.14), Inches(3.1), Inches(0.24), section_tag.upper(), size=8.5, bold=True, color=C_EMERALD_LT, valign=MSO_ANCHOR.MIDDLE)

    # Title
    _add_text(slide, Inches(0.55), Inches(0.41), Inches(9.7), Inches(0.45), title, size=22, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    # Speaker chip (top-right)
    _add_rect(slide, Inches(10.35), Inches(0.20), Inches(2.48), Inches(0.54), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=0.75)
    _add_text(slide, Inches(10.45), Inches(0.23), Inches(2.28), Inches(0.24), f"P{speaker['num']}: {speaker['name']}", size=9.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    _add_text(slide, Inches(10.45), Inches(0.47), Inches(2.28), Inches(0.22), f"ID: {speaker['id']}", size=8.5, color=C_EMERALD_LT, align=PP_ALIGN.CENTER)

    # Footer bar
    _add_rect(slide, Inches(0), Inches(7.12), SLIDE_W, Inches(0.38), fill=C_CARD_ALT, line=C_BORDER, line_pt=0.5, rounded=False)
    _add_text(slide, Inches(0.55), Inches(7.15), Inches(9.8), Inches(0.3), "AgriSense ML  ·  CSE431 Machine Learning  ·  Group 02 (Section 65_I)  ·  Fall 2026  ·  Daffodil International University", size=9, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE)
    _add_text(slide, Inches(11.6), Inches(7.15), Inches(1.2), Inches(0.3), f"{slide_no} / {total_slides}", size=9.5, bold=True, color=C_DARK_MID, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)

    if notes:
        slide.notes_slide.notes_text_frame.text = notes


def _add_speaker_divider(prs: Presentation, speaker: dict, slide_no: int, total_slides: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, C_DARK)
    # Decorative right accent panel
    _add_rect(slide, Inches(8.7), Inches(0), Inches(4.633), SLIDE_H, fill=C_DARK_MID, line=None, rounded=False)
    _add_rect(slide, Inches(8.64), Inches(0), Inches(0.06), SLIDE_H, fill=C_EMERALD_LT, line=None, rounded=False)

    # Left: Part pill + huge ID + Name + Role + 3 talking bullets
    _add_rect(slide, Inches(0.85), Inches(1.15), Inches(2.5), Inches(0.42), fill=C_EMERALD, line=None)
    _add_text(slide, Inches(0.85), Inches(1.15), Inches(2.5), Inches(0.42), f"PERSON {speaker['num']}  ·  {speaker['slides'].upper()}", size=11, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    _add_text(slide, Inches(0.85), Inches(1.90), Inches(7.4), Inches(0.85), f"ID: {speaker['id']}", size=44, bold=True, color=C_EMERALD_LT)
    _add_text(slide, Inches(0.85), Inches(2.78), Inches(7.4), Inches(0.65), speaker["name"], size=32, bold=True, color=C_WHITE)
    _add_text(slide, Inches(0.85), Inches(3.45), Inches(7.4), Inches(0.45), speaker["role"], size=17, italic=True, color=C_MINT_TEXT)

    _add_rect(slide, Inches(0.85), Inches(4.15), Inches(6.9), Inches(0.04), fill=C_EMERALD_LT, line=None, rounded=False)
    _add_text(slide, Inches(0.85), Inches(4.36), Inches(6.9), Inches(0.35), "WHAT I WILL COVER:", size=11, bold=True, color=C_EMERALD_LT)
    _add_bullets(slide, Inches(0.85), Inches(4.76), Inches(7.2), Inches(1.9), speaker["focus"], size=15.5, color=C_WHITE, space_after=11)

    # Right: Member Portrait Card
    photo_path = TEAM_DIR / speaker["photo"]
    _add_rect(slide, Inches(9.55), Inches(1.75), Inches(2.95), Inches(3.65), fill=C_CARD, line=C_EMERALD_LT, line_pt=2.5)
    _add_image_fit(slide, photo_path, Inches(9.72), Inches(1.92), Inches(2.61), Inches(2.90), add_frame=False)
    _add_text(slide, Inches(9.55), Inches(4.92), Inches(2.95), Inches(0.36), f"Member {speaker['num']} · Group 02", size=11, bold=True, color=C_DARK_MID, align=PP_ALIGN.CENTER)

    _add_text(slide, Inches(0.85), Inches(6.95), Inches(7.4), Inches(0.32), "AgriSense ML  ·  CSE431 Machine Learning  ·  DIU", size=10, color=C_MINT_TEXT)
    _add_text(slide, Inches(11.6), Inches(6.95), Inches(1.2), Inches(0.32), f"{slide_no} / {total_slides}", size=10, bold=True, color=C_EMERALD_LT, align=PP_ALIGN.RIGHT)
    slide.notes_slide.notes_text_frame.text = f"Handover slide for {speaker['name']} (ID: {speaker['id']}). Introduce your section: {speaker['role']}."


def _style_table(table, col_widths, headers, rows, font_size=10.5, highlight_row=None):
    for i, w in enumerate(col_widths):
        table.columns[i].width = w
    # Header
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
    _add_text(slide, x + Inches(0.18), y + Inches(0.12), w - Inches(0.28), Inches(0.24), label.upper(), size=8.5, bold=True, color=C_MINT_TEXT if dark else C_MUTED)
    _add_text(slide, x + Inches(0.18), y + Inches(0.36), w - Inches(0.28), Inches(0.45), val, size=22, bold=True, color=C_WHITE if dark else C_DARK)
    if sub:
        _add_text(slide, x + Inches(0.18), y + Inches(0.82), w - Inches(0.28), Inches(0.24), sub, size=9, color=C_EMERALD_LT if dark else C_EMERALD)


def build_deck() -> Path:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    lead_chart, ab_chart = _generate_emerald_charts()

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    TOTAL = 23

    # =========================================================================
    # SLIDE 1 — COVER SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s1, C_DARK)
    _add_rect(s1, Inches(8.15), Inches(0), Inches(5.183), SLIDE_H, fill=C_DARK_MID, line=None, rounded=False)
    _add_rect(s1, Inches(8.10), Inches(0), Inches(0.05), SLIDE_H, fill=C_EMERALD_LT, line=None, rounded=False)

    # Logo tile
    _add_rect(s1, Inches(0.75), Inches(0.70), Inches(1.22), Inches(1.22), fill=C_WHITE, line=C_EMERALD_LT, line_pt=2.0)
    _add_image_fit(s1, LOGO_PATH, Inches(0.84), Inches(0.79), Inches(1.04), Inches(1.04), add_frame=False)

    _add_rect(s1, Inches(2.20), Inches(0.92), Inches(4.5), Inches(0.36), fill=C_EMERALD, line=None)
    _add_text(s1, Inches(2.20), Inches(0.92), Inches(4.5), Inches(0.36), "CSE431  ·  MACHINE LEARNING  ·  GROUP 02", size=10.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    _add_text(s1, Inches(2.20), Inches(1.36), Inches(5.2), Inches(0.32), "Fall 2026  ·  Section 65_I  ·  Agriculture Domain", size=12, color=C_EMERALD_LT)

    _add_text(s1, Inches(0.75), Inches(2.30), Inches(7.0), Inches(1.0), "AgriSense ML", size=50, bold=True, color=C_WHITE)
    _add_text(s1, Inches(0.75), Inches(3.26), Inches(6.95), Inches(1.15), "An Explainable Machine Learning Decision-Support System for Smart Agriculture in the High Barind Tract", size=19, color=C_MINT_TEXT)

    _add_rect(s1, Inches(0.75), Inches(4.62), Inches(6.6), Inches(0.04), fill=C_EMERALD_LT, line=None, rounded=False)
    _add_text(s1, Inches(0.75), Inches(4.86), Inches(6.9), Inches(0.7), "Multi-Temporal Sentinel-2  ·  9 Models / 6 Families  ·  Spatial Validation\nSHAP Explainability  ·  FAO-56 Water Advisor  ·  Live Cloud App", size=13, color=C_WHITE)
    _add_text(s1, Inches(0.75), Inches(6.25), Inches(6.9), Inches(0.5), "Daffodil International University\nDepartment of Computer Science and Engineering", size=12.5, bold=True, color=C_EMERALD_LT)

    # Right Panel: Submitted To & Team Roster
    _add_text(s1, Inches(8.60), Inches(0.78), Inches(4.2), Inches(0.32), "SUBMITTED TO", size=10.5, bold=True, color=C_EMERALD_LT)
    _add_rect(s1, Inches(8.60), Inches(1.14), Inches(4.25), Inches(1.05), fill=C_DARK, line=C_EMERALD_LT, line_pt=1.0)
    _add_text(s1, Inches(8.80), Inches(1.26), Inches(3.9), Inches(0.35), "Md. Shahriar Shakil", size=16.5, bold=True, color=C_WHITE)
    _add_text(s1, Inches(8.80), Inches(1.62), Inches(3.9), Inches(0.45), "Lecturer (Senior Scale)\nDept. of CSE, Daffodil International University", size=10.5, color=C_MINT_TEXT)

    _add_text(s1, Inches(8.60), Inches(2.58), Inches(4.2), Inches(0.32), "SUBMITTED BY  ·  GROUP 02 (SECTION 65_I)", size=10.5, bold=True, color=C_EMERALD_LT)
    for idx, m in enumerate(TEAM):
        yy = Inches(2.98 + idx * 0.78)
        _add_rect(s1, Inches(8.60), yy, Inches(4.25), Inches(0.66), fill=C_DARK, line=C_EMERALD, line_pt=0.9)
        _add_rect(s1, Inches(8.60), yy, Inches(0.46), Inches(0.66), fill=C_EMERALD, line=None)
        _add_text(s1, Inches(8.60), yy, Inches(0.46), Inches(0.66), str(m["num"]), size=13, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_text(s1, Inches(9.18), yy + Inches(0.06), Inches(3.55), Inches(0.28), m["name"], size=12.5, bold=True, color=C_WHITE)
        _add_text(s1, Inches(9.18), yy + Inches(0.34), Inches(3.55), Inches(0.24), f"ID: {m['id']}", size=10, color=C_EMERALD_LT)

    s1.notes_slide.notes_text_frame.text = "Welcome! Group 02 presents AgriSense ML, an explainable ML decision-support system for smart agriculture in the High Barind Tract (Godagari Upazila, AEZ-26)."

    # =========================================================================
    # SLIDE 2 — TEAM ROADMAP & KEY METRICS
    # =========================================================================
    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s2, C_BG_LIGHT)
    _add_rect(s2, Inches(0), Inches(0), SLIDE_W, Inches(0.95), fill=C_DARK, line=None, rounded=False)
    _add_rect(s2, Inches(0), Inches(0.95), SLIDE_W, Inches(0.05), fill=C_EMERALD_LT, line=None, rounded=False)
    _add_text(s2, Inches(0.55), Inches(0.22), Inches(12.2), Inches(0.5), "Presentation Roadmap  ·  5 Team Members (3 Content Slides Each)", size=24, bold=True, color=C_WHITE, valign=MSO_ANCHOR.MIDDLE)

    card_w = Inches(2.28)
    gap = Inches(0.20)
    start_x = Inches(0.55)
    for idx, m in enumerate(TEAM):
        cx = start_x + idx * (card_w + gap)
        _add_rect(s2, cx, Inches(1.40), card_w, Inches(3.85), fill=C_CARD, line=C_BORDER, line_pt=1.2)
        _add_rect(s2, cx, Inches(1.40), card_w, Inches(0.38), fill=C_DARK_MID, line=None)
        _add_text(s2, cx, Inches(1.40), card_w, Inches(0.38), f"PERSON {m['num']}  ·  {m['slides']}", size=9.5, bold=True, color=C_EMERALD_LT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_image_fit(s2, TEAM_DIR / m["photo"], cx + Inches(0.42), Inches(1.94), Inches(1.44), Inches(1.52), add_frame=False)
        _add_text(s2, cx + Inches(0.10), Inches(3.56), card_w - Inches(0.20), Inches(0.34), m["name"], size=11.5, bold=True, color=C_DARK, align=PP_ALIGN.CENTER)
        _add_text(s2, cx + Inches(0.10), Inches(3.88), card_w - Inches(0.20), Inches(0.26), m["id"], size=9.5, bold=True, color=C_EMERALD, align=PP_ALIGN.CENTER)
        _add_text(s2, cx + Inches(0.14), Inches(4.20), card_w - Inches(0.28), Inches(0.92), m["role"], size=10, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Bottom KPI Strip
    kpis = [
        ("Dataset Size", "6,000 px", "10m Sentinel-2 L2A"),
        ("Features", "21 → 23", "2 engineered ratios"),
        ("Benchmark", "9 Models", "6 algorithm families"),
        ("Holdout Acc", "91.54%", "ROC-AUC: 0.9741"),
        ("Pure Parcels", "94.37%", "84.66% mixed edge"),
    ]
    kw = Inches(2.28)
    for i, (lbl, val, sub) in enumerate(kpis):
        _add_kpi_tile(s2, start_x + i * (kw + gap), Inches(5.58), kw, Inches(1.16), lbl, val, sub, dark=(i == 3))

    _add_rect(s2, Inches(0), Inches(7.12), SLIDE_W, Inches(0.38), fill=C_CARD_ALT, line=C_BORDER, line_pt=0.5, rounded=False)
    _add_text(s2, Inches(0.55), Inches(7.15), Inches(10), Inches(0.3), "AgriSense ML  ·  CSE431 Machine Learning  ·  Group 02 (Section 65_I)", size=9, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE)
    _add_text(s2, Inches(11.6), Inches(7.15), Inches(1.2), Inches(0.3), f"2 / {TOTAL}", size=9.5, bold=True, color=C_DARK_MID, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)
    s2.notes_slide.notes_text_frame.text = "Each of our 5 members owns one stage of the ML lifecycle and presents 3 focused slides."

    # =========================================================================
    # PERSON 1: MYNUDDIN AHMED (Slides 3–6) — Problem, Live Predictor & Consensus
    # =========================================================================
    p1 = TEAM[0]
    _add_speaker_divider(prs, p1, 3, TOTAL)

    # Slide 4: Problem Hook, Dataset & Solution Overview
    s4 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s4, "Problem & Overview", "High Barind Crisis & AgriSense ML Overview (Godagari, AEZ-26)", p1, 4, TOTAL,
        "Open with the Barind groundwater problem (~0.65m/yr decline), then introduce our Sentinel-2 + WorldCover dataset and live solution."
    )
    _add_kpi_tile(s4, Inches(0.55), Inches(1.24), Inches(2.90), Inches(1.08), "Study Area", "445.69 km²", "Godagari Upazila, AEZ-26")
    _add_kpi_tile(s4, Inches(3.65), Inches(1.24), Inches(2.90), Inches(1.08), "Water Table Decline", "~0.65 m/yr", "Dry-season pumping stress", dark=True)
    _add_kpi_tile(s4, Inches(6.75), Inches(1.24), Inches(2.90), Inches(1.08), "Boro Net Irrigation", "1,244.8 mm", "Peak seasonal demand / ha")
    _add_kpi_tile(s4, Inches(9.85), Inches(1.24), Inches(2.93), Inches(1.08), "Potential Saving", "41.6%", "Wheat → Aus → Aman shift")

    _add_rect(s4, Inches(0.55), Inches(2.56), Inches(5.35), Inches(4.24), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s4, Inches(0.80), Inches(2.74), Inches(4.85), Inches(0.36), "Why AgriSense ML Matters", size=15.5, bold=True, color=C_DARK_MID)
    _add_bullets(s4, Inches(0.80), Inches(3.18), Inches(4.85), Inches(3.45), [
        "Heavy Boro rice pumping depletes Barind aquifers; agencies need timely maps of seasonal cropland vs. orchards, water & settlements.",
        "Single-date satellite rules fail on mixed 10m edges, while random pixel splits leak spatial autocorrelation.",
        "Dataset: 6,000 labeled 10m Sentinel-2 L2A pixels paired with ESA WorldCover across 4 land-cover classes.",
        "Goal: An explainable, live ML platform turning satellite bands into actionable FAO-56 water advice.",
    ], size=12.4, space_after=10)

    _add_image_fit(s4, PLOTS / "agrisense_decision_pipeline.png", Inches(6.14), Inches(2.58), Inches(6.64), Inches(4.02))
    _add_text(s4, Inches(6.14), Inches(6.62), Inches(6.64), Inches(0.28), "AgriSense ML End-to-End Decision-Support Flow", size=9.5, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Slide 5: Mynuddin's Upgraded Live Predictor Demo (with fresh widescreen screenshot!)
    s5 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s5, "Live Predictor UI", "Live Predictor & 4-Step Defense Demo (Interactive App)", p1, 5, TOTAL,
        "Walk evaluators through YOUR live screen on agrisense-ml.streamlit.app: Step 1 Pick Preset -> Step 2 Tune Bands -> Hero Verdict -> Class Probabilities."
    )
    _add_image_fit(s5, LIVE_PRED_SHOT, Inches(0.55), Inches(1.26), Inches(7.70), Inches(5.26))
    _add_text(s5, Inches(0.55), Inches(6.58), Inches(7.70), Inches(0.30), "Live screenshot: agrisense-ml.streamlit.app — Upgraded Live Predictor & Hero Verdict (Boro Cropland)", size=9.2, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    _add_rect(s5, Inches(8.48), Inches(1.26), Inches(4.30), Inches(5.52), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
    _add_text(s5, Inches(8.72), Inches(1.46), Inches(3.82), Inches(0.36), "How I Demo This Live", size=15.5, bold=True, color=C_EMERALD_LT)
    _add_bullets(s5, Inches(8.72), Inches(1.94), Inches(3.82), Inches(4.6), [
        "1. 4-Step Viva Flow Strip guides judges from field preset to water savings.",
        "2. 1-Click Field Presets: Boro Cropland, Mango Orchard, Padma Water & Settlement.",
        "3. Compact 2-Column Sliders + Physics Auto-Sync update live NDVI, NDWI, NDMI & NDBI chips plus the B02–B11 Band Curve.",
        "4. Hero Verdict Card shows Cropland (99.2% · High Certainty) alongside the 4-Class Probability bar chart.",
    ], size=12.0, color=C_WHITE, space_after=11)

    # Slide 6: 4-Family Model Consensus, Live SHAP & FAO-56 Impact (exact Auto-Sync verified values!)
    s6 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s6, "Consensus & Impact", "4-Family Model Consensus, Live SHAP & FAO-56 Water Savings", p1, 6, TOTAL,
        "Explain the 4/4 Unanimous Consensus on Boro Cropland (exact Auto-Sync values), how live SHAP explains each slider change, and the 41.6% groundwater savings."
    )
    # Header + Unanimous pill
    _add_text(s6, Inches(0.55), Inches(1.22), Inches(8.85), Inches(0.38), "Live 4-Family Model Consensus — Boro Cropland (Auto-Sync ON)", size=14.5, bold=True, color=C_DARK_MID, valign=MSO_ANCHOR.MIDDLE)
    _add_rect(s6, Inches(9.68), Inches(1.22), Inches(3.10), Inches(0.38), fill=C_CARD_ALT, line=C_EMERALD, line_pt=1.2)
    _add_text(s6, Inches(9.68), Inches(1.22), Inches(3.10), Inches(0.38), "✓  4 / 4  UNANIMOUS CONSENSUS", size=10.5, bold=True, color=C_DARK_MID, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    consensus_items = [
        ("RandomForest", "Bagging Ensemble", "Cropland", 99.2),
        ("LightGBM", "Boosting Ensemble", "Cropland", 99.9),
        ("SVC_RBF", "Kernel / Margin SVM", "Cropland", 96.5),
        ("MLPClassifier", "Neural Network", "Cropland", 95.4),
    ]
    cw = Inches(2.90)
    cgap = Inches(0.21)
    for i, (mname, fam, vote, conf) in enumerate(consensus_items):
        cx = Inches(0.55) + i * (cw + cgap)
        _add_rect(s6, cx, Inches(1.74), cw, Inches(1.68), fill=C_CARD, line=C_EMERALD, line_pt=1.2)
        _add_rect(s6, cx, Inches(1.74), cw, Inches(0.08), fill=C_EMERALD, line=None, rounded=False)
        _add_text(s6, cx + Inches(0.16), Inches(1.90), Inches(1.85), Inches(0.30), mname, size=13, bold=True, color=C_DARK)
        _add_rect(s6, cx + Inches(2.02), Inches(1.92), Inches(0.74), Inches(0.25), fill=C_CARD_ALT, line=C_EMERALD, line_pt=0.75)
        _add_text(s6, cx + Inches(2.02), Inches(1.92), Inches(0.74), Inches(0.25), "✓ Agree", size=8, bold=True, color=C_DARK_MID, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_text(s6, cx + Inches(0.16), Inches(2.20), Inches(2.58), Inches(0.24), fam, size=9.8, color=C_EMERALD)
        # Progress bar track + fill
        bar_w = Inches(2.56)
        _add_rect(s6, cx + Inches(0.16), Inches(2.58), bar_w, Inches(0.14), fill=C_CARD_ALT, line=None)
        _add_rect(s6, cx + Inches(0.16), Inches(2.58), bar_w * (conf / 100.0), Inches(0.14), fill=C_EMERALD, line=None)
        _add_text(s6, cx + Inches(0.16), Inches(2.84), Inches(1.65), Inches(0.30), f"Vote: {vote}", size=10.5, bold=True, color=C_TEXT)
        _add_text(s6, cx + Inches(1.85), Inches(2.84), Inches(0.90), Inches(0.30), f"{conf:.1f}%", size=12, bold=True, color=C_DARK_MID, align=PP_ALIGN.RIGHT)

    # Bottom Row: Live SHAP + Spectral Explanation Card  |  FAO-56 Water Advisor Card
    _add_rect(s6, Inches(0.55), Inches(3.68), Inches(5.95), Inches(3.10), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s6, Inches(0.82), Inches(3.88), Inches(5.4), Inches(0.36), "Explainability: Live SHAP & Band Curve", size=15, bold=True, color=C_DARK_MID)
    _add_bullets(s6, Inches(0.82), Inches(4.32), Inches(5.4), Inches(2.25), [
        "Local SHAP Bars show which features pushed toward Cropland (green) or pulled away (red) for that exact pixel.",
        "Plain-English Viva Summary automatically translates top 2 SHAP drivers into a readable sentence.",
        "Live Sentinel-2 Curve (B02–B11) visualizes the NIR peak for healthy crops vs. low SWIR/NIR over Padma water.",
        "Switching presets (e.g., Padma Water) updates Verdict, 4-Family votes & SHAP in real time.",
    ], size=11.9, space_after=9)

    _add_rect(s6, Inches(6.80), Inches(3.68), Inches(5.98), Inches(3.10), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.3)
    _add_text(s6, Inches(7.06), Inches(3.88), Inches(5.45), Inches(0.34), "FAO-56 Barind Irrigation Advisor (2.4 ha Plot)", size=14.5, bold=True, color=C_EMERALD_LT)
    _add_kpi_tile(s6, Inches(7.06), Inches(4.36), Inches(2.60), Inches(1.18), "Seasonal Net Irrigation", "29,875 m³", "Boro Rice Monoculture", dark=True)
    _add_kpi_tile(s6, Inches(9.90), Inches(4.36), Inches(2.60), Inches(1.18), "Groundwater Saving", "12,439 m³", "41.6% reduction", dark=True)
    _add_text(s6, Inches(7.06), Inches(5.72), Inches(5.45), Inches(0.86), "Switching a 2.4 ha Boro Rice plot to Diversified Rotation (Wheat → Aus → Aman) saves 12,439 m³ per season (41.6%). Expandable 5-Crop What-If Simulator compares pumping costs in BDT/m³.", size=11.3, color=C_MINT_TEXT)

    # =========================================================================
    # PERSON 2: TANVIR KABIR (Slides 7–10)
    # =========================================================================
    p2 = TEAM[1]
    _add_speaker_divider(prs, p2, 7, TOTAL)

    # Slide 8: EDA Class Balance & Outliers
    s8 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s8, "Exploratory Data Analysis", "Class Distribution, Data Quality & Outlier Inspection", p2, 8, TOTAL,
        "Emphasize zero missing values, zero duplicates, moderate imbalance handled by Macro-F1 & Balanced Acc, and 1,985 mixed edge pixels."
    )
    _add_kpi_tile(s8, Inches(0.55), Inches(1.22), Inches(2.90), Inches(1.06), "Total Samples", "6,000 px", "4 land-cover classes")
    _add_kpi_tile(s8, Inches(3.65), Inches(1.22), Inches(2.90), Inches(1.06), "Missing / Duplicates", "0 / 0", "Clean feature matrix")
    _add_kpi_tile(s8, Inches(6.75), Inches(1.22), Inches(2.90), Inches(1.06), "Pure Interior", "4,015 px", "66.9% homogeneous plots")
    _add_kpi_tile(s8, Inches(9.85), Inches(1.22), Inches(2.93), Inches(1.06), "Mixed Boundary", "1,985 px", "33.1% edge transition", dark=True)

    _add_image_fit(s8, EDA_PLOTS / "class_distribution.png", Inches(0.55), Inches(2.48), Inches(5.85), Inches(4.02))
    _add_image_fit(s8, EDA_PLOTS / "feature_boxplots_outliers.png", Inches(6.65), Inches(2.48), Inches(6.13), Inches(4.02))
    _add_text(s8, Inches(0.55), Inches(6.58), Inches(12.23), Inches(0.36), "Key EDA Takeaway: Permanent_Water is the largest class (2,746 px; 45.8%), so Macro-F1 and Balanced Accuracy are tracked alongside Accuracy. Extreme reflectance points reflect genuine physical extremes (water vs. bright roofs) rather than sensor errors.", size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Slide 9: Correlation Heatmap & Multi-Temporal Insights
    s9 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s9, "Feature Relationships", "21×21 Correlation Heatmap & Spectral Insights", p2, 9, TOTAL,
        "Explain strong collinearity among vegetation indices (NDVI/EVI) vs orthogonal seasonal/moisture indicators."
    )
    _add_image_fit(s9, EDA_PLOTS / "correlation_heatmap.png", Inches(0.55), Inches(1.26), Inches(7.45), Inches(5.52))
    _add_rect(s9, Inches(8.25), Inches(1.26), Inches(4.53), Inches(5.52), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s9, Inches(8.52), Inches(1.50), Inches(4.0), Inches(0.38), "What the Heatmap Reveals", size=15.5, bold=True, color=C_DARK_MID)
    _add_bullets(s9, Inches(8.52), Inches(2.00), Inches(4.0), Inches(4.55), [
        "Raw optical bands (B02, B03, B04) correlate strongly over bright settlements and bare soil.",
        "NDVI_Rabi and EVI_Rabi track canopy greenness, while NDWI & MNDWI isolate surface water.",
        "Seasonal features (Delta_NDVI, Amplitude, Std) behave differently from single-date snapshots—separating dynamic Boro cropland from evergreen mango orchards.",
        "Implication: Use regularized linear/SVM pipelines with StandardScaler and tree ensembles naturally robust to multicollinearity.",
    ], size=12.4, space_after=12)

    # Slide 10: Spatial Splitting & Preprocessing Pipeline
    s10 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s10, "Preprocessing & Split", "Zero-Leakage Spatial Blocking & 23-Feature Pipeline", p2, 10, TOTAL,
        "Show why North->Central->South splits beat random train_test_split and explain our 2 engineered stress ratios."
    )
    _add_image_fit(s10, EDA_PLOTS / "spatial_blocks_map.png", Inches(0.55), Inches(1.26), Inches(6.05), Inches(5.48))

    _add_rect(s10, Inches(6.88), Inches(1.26), Inches(5.90), Inches(2.60), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s10, Inches(7.14), Inches(1.44), Inches(5.4), Inches(0.34), "Leakage-Free Spatial Block Split", size=15, bold=True, color=C_DARK_MID)
    _add_bullets(s10, Inches(7.14), Inches(1.84), Inches(5.4), Inches(1.85), [
        "Excluded metadata columns: sample_idx, row, col, is_pure, y_true, baseline predictions.",
        "Geographic North → Central → South split guarantees ZERO row overlap between Train, Validation & Test.",
        "Prevents adjacent 10m pixels from inflating holdout metrics (verified by unit tests).",
    ], size=12, space_after=8)

    _add_rect(s10, Inches(6.88), Inches(4.06), Inches(5.90), Inches(2.68), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
    _add_text(s10, Inches(7.14), Inches(4.24), Inches(5.4), Inches(0.34), "sklearn Pipeline & Feature Engineering (21 → 23)", size=14.5, bold=True, color=C_EMERALD_LT)
    _add_bullets(s10, Inches(7.14), Inches(4.66), Inches(5.4), Inches(1.9), [
        "Step 1 — Biophysical Ratios: Added NIR_Red_Ratio (B08 / B04) & SWIR_NIR_Stress_Ratio (B11 / B08).",
        "Step 2 — SimpleImputer(strategy='median') + StandardScaler() inside ColumnTransformer.",
        "Step 3 — Fitted strictly on training fold to prevent data leakage into Val/Test.",
    ], size=12, color=C_WHITE, space_after=9)

    # =========================================================================
    # PERSON 3: RIFAH SUNJIDAH REMU (Slides 11–14)
    # =========================================================================
    p3 = TEAM[2]
    _add_speaker_divider(prs, p3, 11, TOTAL)

    # Slide 12: 9 Models Across 6 Families
    s12 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s12, "Model Development", "9 Classifiers Spanning 6 Distinct Algorithm Families", p3, 12, TOTAL,
        "Point out how we exceed CSE431 requirements (≥8 models, ≥5 families, ≥1 ensemble, ≥1 neural network)."
    )
    t_shape = s12.shapes.add_table(7, 4, Inches(0.55), Inches(1.36), Inches(12.23), Inches(3.85))
    _style_table(
        t_shape.table,
        [Inches(2.85), Inches(3.05), Inches(1.15), Inches(5.18)],
        ["Algorithm Family", "Trained Models", "Count", "Why Included in AgriSense ML"],
        [
            ["1. Bagging Ensemble", "RandomForest, ExtraTrees", "2", "Reduces variance across correlated spectral indices & noisy edges"],
            ["2. Boosting Ensemble", "XGBoost, LightGBM", "2", "Sequentially targets hard mixed-boundary pixels"],
            ["3. Kernel / Margin-Based", "SVC_RBF", "1", "Captures smooth nonlinear decision surfaces in 23D feature space"],
            ["4. Linear / Generalized Linear", "LogisticRegression", "1", "Interpretable multinomial baseline (strong ROC-AUC calibration)"],
            ["5. Neural Network", "MLPClassifier", "1", "Feed-forward deep baseline required by CSE431 guideline"],
            ["6. Distance & Single Tree", "KNeighborsClassifier, DecisionTree", "2", "Local similarity & single-tree interpretability baselines"],
        ],
        font_size=11.5,
    )
    _add_rect(s12, Inches(0.55), Inches(5.52), Inches(12.23), Inches(1.22), fill=C_CARD_ALT, line=C_EMERALD, line_pt=1.2)
    _add_text(s12, Inches(0.85), Inches(5.68), Inches(11.6), Inches(0.32), "CSE431 MODEL REQUIREMENT CHECKLIST — 100% SATISFIED & EXCEEDED", size=12, bold=True, color=C_DARK_MID)
    _add_text(s12, Inches(0.85), Inches(6.05), Inches(11.6), Inches(0.52), "✓  9 Models (required ≥ 8)       ✓  6+ Families (required ≥ 5)       ✓  4 Ensemble Models (required ≥ 1)       ✓  MLP Neural Net (required ≥ 1)\nAll models evaluated on the exact same spatial block split using Accuracy, Balanced Accuracy, Macro-F1, ROC-AUC, and Log Loss.", size=11.8, color=C_TEXT)

    # Slide 13: Full 9-Model Benchmark Results
    s13 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s13, "Model Benchmark", "Full 9-Model Spatial Holdout Comparison", p3, 13, TOTAL,
        "Walk through top performers: RandomForest (91.62%), XGBoost (91.45%), ExtraTrees (91.12%), vs single DecisionTree (87.05%)."
    )
    base_df = pd.read_csv(REPORTS / "baseline_model_comparison.csv")
    t13 = s13.shapes.add_table(10, 5, Inches(0.55), Inches(1.30), Inches(5.55), Inches(4.85))
    rows_13 = [
        [
            r["model_name"],
            f"{r['val_accuracy_pct']:.2f}%",
            f"{r['test_accuracy_pct']:.2f}%",
            f"{r['test_macro_f1']:.4f}",
            f"{r['test_roc_auc']:.4f}",
        ]
        for _, r in base_df.iterrows()
    ]
    _style_table(
        t13.table,
        [Inches(1.85), Inches(0.90), Inches(0.98), Inches(0.92), Inches(0.90)],
        ["Model", "Val Acc", "Test Acc", "Macro-F1", "ROC-AUC"],
        rows_13,
        font_size=10,
        highlight_row=0,
    )
    _add_image_fit(s13, lead_chart, Inches(6.30), Inches(1.30), Inches(6.48), Inches(4.55))
    _add_rect(s13, Inches(0.55), Inches(6.30), Inches(12.23), Inches(0.60), fill=C_CARD_ALT, line=C_BORDER)
    _add_text(s13, Inches(0.80), Inches(6.37), Inches(11.7), Inches(0.45), "Key Insight: Tree ensembles outperform single trees by +4.57% accuracy (91.62% vs 87.05%) and lower Log Loss sharply (0.29 vs 3.79). Linear (90.12%) and Kernel SVM (90.37%) confirm strong linear/smooth separability in the engineered 23-feature space.", size=10.5, color=C_TEXT, valign=MSO_ANCHOR.MIDDLE)

    # Slide 14: Confusion Matrix & ROC Curves
    s14 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s14, "Diagnostic Curves", "Confusion Matrix & Multi-Class ROC-AUC Analysis", p3, 14, TOTAL,
        "Explain strong diagonal classification and OvR AUC = 0.9741 across all 4 land-cover classes."
    )
    _add_image_fit(s14, PLOTS / "confusion_matrix.png", Inches(0.55), Inches(1.26), Inches(5.95), Inches(4.55))
    _add_image_fit(s14, PLOTS / "roc_curves.png", Inches(6.75), Inches(1.26), Inches(6.03), Inches(4.55))

    _add_rect(s14, Inches(0.55), Inches(5.96), Inches(12.23), Inches(0.92), fill=C_CARD, line=C_BORDER)
    _add_bullets(s14, Inches(0.82), Inches(6.06), Inches(11.7), Inches(0.76), [
        "Holdout ROC-AUC (One-vs-Rest) reaches 0.9741 for the tuned RandomForest pipeline, showing crisp probability ranking across all 4 classes.",
        "Errors cluster primarily along mixed parcel boundaries (Cropland ↔ Tree_Cover / Built_Up), explored in detail by SHAP next.",
    ], size=11.8, space_after=4)

    # =========================================================================
    # PERSON 4: SABBIR RAIHAN (Slides 15–18)
    # =========================================================================
    p4 = TEAM[3]
    _add_speaker_divider(prs, p4, 15, TOTAL)

    # Slide 16: Hyperparameter Tuning
    s16 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s16, "Hyperparameter Tuning", "5-Fold Spatial GroupKFold Tuning (Before vs. After)", p4, 16, TOTAL,
        "Note LightGBM jumped +1.08% accuracy and MLP +0.33%; RandomForest (Tuned) selected via central validation Macro-F1 (0.8571) & lowest balanced error."
    )
    tune_df = pd.read_csv(REPORTS / "tuning_before_after.csv")
    t16 = s16.shapes.add_table(5, 6, Inches(0.55), Inches(1.30), Inches(5.78), Inches(3.20))
    rows_16 = [
        [
            r["model_name"],
            f"{r['before_accuracy_pct']:.2f}%",
            f"{r['after_accuracy_pct']:.2f}%",
            f"{r['accuracy_delta_pct']:+.2f}%",
            f"{r['before_log_loss']:.3f}→{r['after_log_loss']:.3f}",
            f"{r['best_cv_macro_f1']:.4f}",
        ]
        for _, r in tune_df.iterrows()
    ]
    _style_table(
        t16.table,
        [Inches(1.38), Inches(0.84), Inches(0.84), Inches(0.80), Inches(1.06), Inches(0.86)],
        ["Model", "Before", "After", "Δ Acc", "LogLoss", "CV F1"],
        rows_16,
        font_size=9.8,
        highlight_row=0,
    )
    _add_rect(s16, Inches(0.55), Inches(4.74), Inches(5.78), Inches(2.04), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.0)
    _add_text(s16, Inches(0.80), Inches(4.92), Inches(5.28), Inches(0.32), "Selected Deployed Pipeline: RandomForest (Tuned)", size=13, bold=True, color=C_EMERALD_LT)
    _add_bullets(s16, Inches(0.80), Inches(5.30), Inches(5.28), Inches(1.35), [
        "Selection rule: Central-validation Macro-F1 (0.8571, Val Acc 88.18%).",
        "Params: n_estimators=120, max_features='sqrt', min_samples_leaf=1.",
        "Holdout: 91.54% Acc  |  0.8206 Macro-F1  |  0.9741 ROC-AUC  |  0.2906 Log Loss.",
    ], size=11, color=C_WHITE, space_after=6)

    _add_image_fit(s16, PLOTS / "tuning_before_after.png", Inches(6.58), Inches(1.30), Inches(6.20), Inches(5.48))

    # Slide 17: Feature Ablation & Spatial Buffer Verification
    s17 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s17, "Scientific Validation", "Feature Ablation Study & Spatial Buffer Leakage Check", p4, 17, TOTAL,
        "Prove two scientific claims: (1) Multi-temporal features add +6.89% accuracy, (2) Performance holds steady across 0–1000m buffers."
    )
    _add_image_fit(s17, ab_chart, Inches(0.55), Inches(1.26), Inches(12.23), Inches(3.65))

    _add_kpi_tile(s17, Inches(0.55), Inches(5.16), Inches(2.90), Inches(1.18), "Multi-Temporal Gain", "+6.89%", "84.65% → 91.54% vs raw")
    _add_kpi_tile(s17, Inches(3.65), Inches(5.16), Inches(2.90), Inches(1.18), "Macro-F1 Jump", "+0.102", "0.7187 → 0.8206")
    _add_kpi_tile(s17, Inches(6.75), Inches(5.16), Inches(2.90), Inches(1.18), "Pure Interior Acc", "94.37%", "853 homogeneous pixels", dark=True)
    _add_kpi_tile(s17, Inches(9.85), Inches(5.16), Inches(2.93), Inches(1.18), "Mixed Boundary Acc", "84.66%", "352 edge pixels")
    _add_text(s17, Inches(0.55), Inches(6.52), Inches(12.23), Inches(0.42), "Even after deleting 1,000 meters (100 pixels) between train and holdout blocks, accuracy remains 93.11% (n=450)—confirming real generalization rather than spatial memorization.", size=10.8, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Slide 18: SHAP Explainability & Error Diagnosis
    s18 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s18, "Explainable AI (SHAP)", "Global Feature Attribution & Mixed-Boundary Error Diagnosis", p4, 18, TOTAL,
        "Left: global beeswarm shows seasonal NDVI/NDWI/NDMI dominate decisions. Right: local SHAP reveals why an edge pixel was confused."
    )
    _add_image_fit(s18, PLOTS / "shap_summary_beeswarm.png", Inches(0.55), Inches(1.26), Inches(5.98), Inches(4.62))
    _add_image_fit(s18, PLOTS / "shap_misclassified_sample.png", Inches(6.78), Inches(1.26), Inches(6.00), Inches(4.62))
    _add_rect(s18, Inches(0.55), Inches(6.00), Inches(12.23), Inches(0.88), fill=C_CARD, line=C_BORDER)
    _add_bullets(s18, Inches(0.82), Inches(6.08), Inches(11.7), Inches(0.72), [
        "Global SHAP: Seasonal NDVI min/std/amplitude & NDWI_Seasonal_Max cleanly separate Cropland, Orchards, Water, and Built-Up surfaces.",
        "Error Transparency: Local SHAP explains misclassified mixed-edge pixels where canopy + soil reflectance overlap within 10m.",
    ], size=11.8, space_after=4)

    # =========================================================================
    # PERSON 5: MD NAZMUS SAKIB (Slides 19–22) — Architecture, 6-Stage Map & Deployment
    # =========================================================================
    p5 = TEAM[4]
    _add_speaker_divider(prs, p5, 19, TOTAL)

    # Slide 20: System Architecture & Tech Stack
    s20 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s20, "System Architecture", "Layered ML Architecture & End-to-End Engineering Stack", p5, 20, TOTAL,
        "Highlight modularity: reproducible training pipeline in src/ feeding Streamlit Cloud, FastAPI, and SQLite."
    )
    _add_image_fit(s20, PLOTS / "system_architecture_diagram.png", Inches(0.55), Inches(1.24), Inches(12.23), Inches(4.52))
    arch_notes = [
        ("Data & Physics Layer", "Sentinel-2 L2A bands, multi-temporal indices & FAO-56 agronomy equations (src/data_loader.py, src/agronomy.py)."),
        ("ML & Explainability Core", "Spatial blocking, 23-feature ColumnTransformer, 9 models, GroupKFold tuning & Tree/Kernel SHAP."),
        ("Deployment & Persistence", "Forest-Emerald Streamlit UI, SQLite auth/history, FastAPI REST API & 8/8 automated pytest suite."),
    ]
    aw = Inches(3.88)
    for i, (atitle, adesc) in enumerate(arch_notes):
        ax = Inches(0.55 + i * 4.17)
        _add_rect(s20, ax, Inches(5.92), aw, Inches(1.02), fill=C_CARD, line=C_BORDER, line_pt=1.0)
        _add_rect(s20, ax, Inches(5.92), aw, Inches(0.06), fill=C_EMERALD, line=None, rounded=False)
        _add_text(s20, ax + Inches(0.16), Inches(6.04), aw - Inches(0.32), Inches(0.28), atitle, size=12, bold=True, color=C_DARK_MID)
        _add_text(s20, ax + Inches(0.16), Inches(6.34), aw - Inches(0.32), Inches(0.52), adesc, size=9.8, color=C_MUTED)

    # Slide 21: Forest-Emerald UI, Auth & 6-Stage Cartographic Map
    s21 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s21, "Web App & GIS Map", "Forest-Emerald UI, Preloader, Auth & 6-Stage Spatial Map", p5, 21, TOTAL,
        "Demo the supporting application features: particle intro preloader, SQLite login/history, 6-stage Leaflet Sentinel-2 navigator & Batch CSV."
    )
    _add_rect(s21, Inches(0.55), Inches(1.28), Inches(5.15), Inches(5.52), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s21, Inches(0.82), Inches(1.48), Inches(4.6), Inches(0.36), "Platform & Geospatial Modules", size=15.5, bold=True, color=C_DARK_MID)
    _add_bullets(s21, Inches(0.82), Inches(1.96), Inches(4.6), Inches(4.55), [
        "Custom Particle Preloader: Full-screen canvas morph (Leaf Crest → AGRISENSE ML) with Skip Intro & Replay button.",
        "SQLite User Panel: Sign In / Create Account, hashed passwords, saved prediction logs, filter, delete & CSV export.",
        "6-Stage Cartographic Navigator: Interactive Leaflet zoom from Earth Orbit (01) → South Asia → Bangladesh → Rajshahi → Godagari → Field Parcels (06) on Esri satellite tiles.",
        "Batch Field CSV Analyzer: 1-click Godagari sample CSV, multi-pixel inference & distribution charts.",
        "Consistent Forest-Emerald AgriSense ML branding across every view.",
    ], size=12.4, space_after=11)

    _add_image_fit(s21, LIVE_NAV_SHOT, Inches(5.98), Inches(1.30), Inches(6.80), Inches(5.18))
    _add_text(s21, Inches(5.98), Inches(6.55), Inches(6.80), Inches(0.32), "Live screenshot: agrisense-ml.streamlit.app — 6-Stage Cartographic Navigator (06. Field Parcels)", size=9.2, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Slide 22: Deployment, Testing, Limitations & Future Work
    s22 = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_footer(
        s22, "Engineering & Outlook", "Deployment, Automated Testing, Limitations & Future Work", p5, 22, TOTAL,
        "Highlight production readiness (Cloud + FastAPI + 8/8 pytest) plus honest academic limitations & next steps."
    )
    _add_rect(s22, Inches(0.55), Inches(1.30), Inches(5.95), Inches(5.45), fill=C_CARD, line=C_BORDER, line_pt=1.2)
    _add_text(s22, Inches(0.82), Inches(1.50), Inches(5.4), Inches(0.36), "Deployment & Quality Assurance", size=15.5, bold=True, color=C_DARK_MID)
    _add_bullets(s22, Inches(0.82), Inches(1.98), Inches(5.4), Inches(4.5), [
        "Live Cloud Hosting: https://agrisense-ml.streamlit.app (auto-deployed from GitHub main).",
        "Cross-OS Resilience: Deterministic fallback refit protects against Windows → Linux joblib unpickle errors.",
        "FastAPI REST Endpoint: /health, /models, and POST /predict serving probabilities + FAO-56 advisories.",
        "Automated Testing: 8/8 pytest checks passing (no leakage columns, zero row overlap, finite outputs, valid probabilities, SQLite CRUD, agronomy physics, FastAPI & reports).",
        "Repository: github.com/mrmayan179/agrisense-ml (MIT License).",
    ], size=12.3, space_after=10)

    _add_rect(s22, Inches(6.80), Inches(1.30), Inches(5.98), Inches(2.58), fill=C_CARD, line=C_AMBER, line_pt=1.2)
    _add_text(s22, Inches(7.07), Inches(1.48), Inches(5.45), Inches(0.34), "Honest Limitations", size=15, bold=True, color=C_AMBER)
    _add_bullets(s22, Inches(7.07), Inches(1.88), Inches(5.45), Inches(1.85), [
        "Mixed 10m edge pixels yield 84.66% accuracy vs. 94.37% on pure interior plots.",
        "Screening tool—does not replace physical soil sampling or cadastral surveys.",
        "Optical Sentinel-2 imagery can be cloud-occluded during peak monsoon.",
    ], size=12, space_after=8)

    _add_rect(s22, Inches(6.80), Inches(4.12), Inches(5.98), Inches(2.63), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
    _add_text(s22, Inches(7.07), Inches(4.30), Inches(5.45), Inches(0.34), "Future Work", size=15, bold=True, color=C_EMERALD_LT)
    _add_bullets(s22, Inches(7.07), Inches(4.70), Inches(5.45), Inches(1.9), [
        "Fuse Sentinel-1 SAR radar for cloud-free monsoon crop monitoring.",
        "Connect live IoT soil moisture probes & field weather stations.",
        "Launch a lightweight Bangla mobile advisory interface for Barind farmers.",
    ], size=12, color=C_WHITE, space_after=8)

    # =========================================================================
    # SLIDE 23 — CONCLUSION & THANK YOU
    # =========================================================================
    s23 = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(s23, C_DARK)
    _add_rect(s23, Inches(0), Inches(6.85), SLIDE_W, Inches(0.65), fill=C_DARK_MID, line=None, rounded=False)
    _add_rect(s23, Inches(0), Inches(6.80), SLIDE_W, Inches(0.05), fill=C_EMERALD_LT, line=None, rounded=False)

    _add_rect(s23, Inches(6.02), Inches(0.75), Inches(1.30), Inches(1.30), fill=C_WHITE, line=C_EMERALD_LT, line_pt=2.0)
    _add_image_fit(s23, LOGO_PATH, Inches(6.12), Inches(0.85), Inches(1.10), Inches(1.10), add_frame=False)

    _add_text(s23, Inches(1.2), Inches(2.28), Inches(10.93), Inches(0.85), "Thank You!", size=52, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    _add_text(s23, Inches(1.2), Inches(3.12), Inches(10.93), Inches(0.50), "Questions & Live Demonstration Welcome", size=21, color=C_EMERALD_LT, align=PP_ALIGN.CENTER)

    end_cards = [
        ("91.54% Holdout Acc", "0.9741 ROC-AUC · 9 models / 6 families"),
        ("Transparent & Verified", "SHAP explanations · 0–1,000m spatial checks"),
        ("Real Agricultural Impact", "41.6% groundwater savings potential (FAO-56)"),
    ]
    for i, (et, ed) in enumerate(end_cards):
        ex = Inches(1.15 + i * 3.82)
        _add_rect(s23, ex, Inches(4.02), Inches(3.40), Inches(1.18), fill=C_DARK_MID, line=C_EMERALD_LT, line_pt=1.2)
        _add_text(s23, ex + Inches(0.18), Inches(4.20), Inches(3.04), Inches(0.40), et, size=16.5, bold=True, color=C_EMERALD_LT, align=PP_ALIGN.CENTER)
        _add_text(s23, ex + Inches(0.18), Inches(4.62), Inches(3.04), Inches(0.42), ed, size=10.8, color=C_MINT_TEXT, align=PP_ALIGN.CENTER)

    _add_text(s23, Inches(1.2), Inches(5.65), Inches(10.93), Inches(0.42), "Live App:  https://agrisense-ml.streamlit.app     |     GitHub:  https://github.com/mrmayan179/agrisense-ml", size=13, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    _add_text(s23, Inches(0.6), Inches(6.95), Inches(10.8), Inches(0.4), "CSE431 Group 02 (Section 65_I, Fall 2026)  ·  Mynuddin · Tanvir · Rifah · Sabbir · Nazmus Sakib  ·  DIU", size=10.5, color=C_MINT_TEXT, valign=MSO_ANCHOR.MIDDLE)
    _add_text(s23, Inches(11.6), Inches(6.95), Inches(1.2), Inches(0.4), f"{TOTAL} / {TOTAL}", size=10.5, bold=True, color=C_EMERALD_LT, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)
    s23.notes_slide.notes_text_frame.text = "Thank Md. Shahriar Shakil and audience. Offer to switch to https://agrisense-ml.streamlit.app for live demo."

    prs.save(OUTPUT_PPTX)
    return OUTPUT_PPTX


if __name__ == "__main__":
    out = build_deck()
    print(f"SAVED: {out} ({out.stat().st_size:,} bytes)")
