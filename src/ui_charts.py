"""Clean interactive Plotly chart builders for the AgriSense ML dashboard."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize

from src.data_loader import CLASS_NAMES

CLASS_COLORS = {
    "Cropland": "#059669",
    "Tree_Cover": "#0d9488",
    "Permanent_Water": "#2563eb",
    "Built_Up": "#d97706",
}

# Godagari Upazila WGS84 bounding box (from study_area_config.json) & 10m raster dimensions
GODAGARI_LON_MIN, GODAGARI_LAT_MIN = 88.303856, 24.3633524
GODAGARI_LON_MAX, GODAGARI_LAT_MAX = 88.5525131, 24.6014565
RASTER_ROWS_MAX = 2640.0
RASTER_COLS_MAX = 2520.0


def raster_to_latlon(df: pd.DataFrame) -> pd.DataFrame:
    """Project Sentinel-2 10m (row, col) pixel indices onto Godagari WGS84 coordinates."""
    out = df.copy()
    out["lat"] = GODAGARI_LAT_MAX - (out["row"] / RASTER_ROWS_MAX) * (GODAGARI_LAT_MAX - GODAGARI_LAT_MIN)
    out["lon"] = GODAGARI_LON_MIN + (out["col"] / RASTER_COLS_MAX) * (GODAGARI_LON_MAX - GODAGARI_LON_MIN)
    out["pixel_type"] = np.where(out["is_pure"], "Pure Interior", "Mixed Boundary")
    return out


def chart_model_leaderboard(df: pd.DataFrame) -> go.Figure:
    """Interactive horizontal bar chart comparing all 9 models across 6 families."""
    ordered = df.sort_values("test_accuracy_pct", ascending=True)
    fig = px.bar(
        ordered,
        x="test_accuracy_pct",
        y="model_name",
        color="algorithm_family",
        orientation="h",
        text=ordered["test_accuracy_pct"].map(lambda v: f"{v:.2f}%"),
        hover_data=["source", "test_macro_f1", "test_roc_auc", "test_log_loss", "fit_time_sec"],
        title="9-Model Benchmark Across 6 Algorithm Families (Spatial Holdout)",
        labels={"test_accuracy_pct": "Holdout Accuracy (%)", "model_name": "Model"},
    )
    fig.update_layout(height=420, margin=dict(l=10, r=20, t=45, b=20), xaxis_range=[0, 102])
    return fig


def chart_tuning_before_after(df: pd.DataFrame) -> go.Figure:
    """Interactive grouped bar chart comparing Before vs. After hyperparameter tuning."""
    fig = go.Figure(
        data=[
            go.Bar(
                name="Before Tuning",
                x=df["model_name"],
                y=df["before_accuracy_pct"],
                marker_color="#94a3b8",
                text=df["before_accuracy_pct"].map(lambda v: f"{v:.2f}%"),
                textposition="outside",
            ),
            go.Bar(
                name="After Tuning",
                x=df["model_name"],
                y=df["after_accuracy_pct"],
                marker_color="#059669",
                text=df["after_accuracy_pct"].map(lambda v: f"{v:.2f}%"),
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Hyperparameter Tuning Impact: Before vs. After (Spatial GroupKFold)",
        yaxis_title="Holdout Accuracy (%)",
        yaxis_range=[0, 105],
        height=390,
        margin=dict(l=10, r=20, t=45, b=20),
    )
    return fig


def chart_ablation_study(df: pd.DataFrame) -> go.Figure:
    """Interactive chart showing how multi-temporal features boost accuracy and F1."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["experiment"],
                y=df["holdout_accuracy_pct"],
                name="Holdout Accuracy (%)",
                marker_color=["#64748b", "#0ea5e9", "#059669"],
                text=df["holdout_accuracy_pct"].map(lambda v: f"{v:.2f}%"),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Feature Ablation Study: Raw Bands vs. Static vs. Full Multi-Temporal",
        yaxis_title="Holdout Accuracy (%)",
        yaxis_range=[0, 105],
        height=370,
        margin=dict(l=10, r=20, t=45, b=20),
    )
    return fig


def chart_spatial_holdout_map(
    map_df: pd.DataFrame,
    view_mode: str,
    basemap_style: str = "carto-positron",
    highlight_idx: int | None = None,
) -> go.Figure:
    """Interactive Godagari geographic map with real basemap tiles and error hotspots."""
    df_geo = raster_to_latlon(map_df)
    center = dict(lat=float(df_geo["lat"].mean()), lon=float(df_geo["lon"].mean()))

    if view_mode in {"Predicted Class", "True Ground Truth"}:
        color_col = "pred_label" if view_mode == "Predicted Class" else "true_label"
        title = f"Godagari Spatial Holdout Map — {view_mode}"
        fig = px.scatter_map(
            df_geo,
            lat="lat",
            lon="lon",
            color=color_col,
            color_discrete_map=CLASS_COLORS,
            hover_name=color_col,
            custom_data=["true_label", "pred_label", "confidence_pct", "pixel_type"],
            map_style=basemap_style,
            center=center,
            zoom=11.0,
            opacity=0.84,
            title=title,
        )
        fig.update_traces(
            marker=dict(size=7),
            hovertemplate=(
                "<b>%{hovertext}</b><br>"
                "True Class: %{customdata[0]}<br>"
                "Predicted Class: %{customdata[1]}<br>"
                "Confidence: %{customdata[2]:.1f}%<br>"
                "Pixel Type: %{customdata[3]}<extra></extra>"
            ),
        )
    else:
        fig = go.Figure()
        correct_df = df_geo[df_geo["correct"]]
        err_mixed = df_geo[(~df_geo["correct"]) & (~df_geo["is_pure"])]
        err_pure = df_geo[(~df_geo["correct"]) & (df_geo["is_pure"])]

        hover_tpl = (
            "<b>Pixel #%{customdata[4]}</b><br>"
            "True Class: %{customdata[0]}<br>"
            "Predicted Class: %{customdata[1]}<br>"
            "Confidence: %{customdata[2]:.1f}%<br>"
            "Type: %{customdata[3]}<extra></extra>"
        )

        # 1. Subtle correct baseline pixels
        fig.add_trace(
            go.Scattermap(
                lat=correct_df["lat"],
                lon=correct_df["lon"],
                mode="markers",
                name=f"Correct ({len(correct_df)})",
                marker=dict(size=6, color="#10b981", opacity=0.45),
                customdata=np.column_stack([
                    correct_df["true_label"],
                    correct_df["pred_label"],
                    correct_df["confidence_pct"],
                    correct_df["pixel_type"],
                    correct_df.index,
                ]),
                hovertemplate=hover_tpl,
            )
        )

        # 2. Dark outer border + bright cross marker for misclassified pixels
        for err_sub, label, fill_hex in [
            (err_mixed, f"Mixed Boundary Error ({len(err_mixed)})", "#ef4444"),
            (err_pure, f"Pure Interior Error ({len(err_pure)})", "#f59e0b"),
        ]:
            if err_sub.empty:
                continue
            fig.add_trace(
                go.Scattermap(
                    lat=err_sub["lat"],
                    lon=err_sub["lon"],
                    mode="markers",
                    marker=dict(size=16, color="#0f172a", opacity=0.95),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scattermap(
                    lat=err_sub["lat"],
                    lon=err_sub["lon"],
                    mode="markers+text",
                    name=label,
                    text=["✕"] * len(err_sub),
                    textfont=dict(color="#ffffff", size=9),
                    marker=dict(size=11, color=fill_hex, opacity=1.0),
                    customdata=np.column_stack([
                        err_sub["true_label"],
                        err_sub["pred_label"],
                        err_sub["confidence_pct"],
                        err_sub["pixel_type"],
                        err_sub.index,
                    ]),
                    hovertemplate=hover_tpl,
                )
            )

        # 3. Highlight currently inspected error pixel with a distinct ring
        if highlight_idx is not None and highlight_idx in df_geo.index:
            sel = df_geo.loc[[highlight_idx]]
            fig.add_trace(
                go.Scattermap(
                    lat=sel["lat"],
                    lon=sel["lon"],
                    mode="markers",
                    name=f"Inspected Pixel #{highlight_idx}",
                    marker=dict(size=22, color="#38bdf8", opacity=0.9),
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scattermap(
                    lat=sel["lat"],
                    lon=sel["lon"],
                    mode="markers+text",
                    text=["✕"],
                    textfont=dict(color="#ffffff", size=11),
                    marker=dict(size=13, color="#dc2626", opacity=1.0),
                    showlegend=False,
                    customdata=np.column_stack([
                        sel["true_label"],
                        sel["pred_label"],
                        sel["confidence_pct"],
                        sel["pixel_type"],
                        sel.index,
                    ]),
                    hovertemplate=hover_tpl,
                )
            )

        fig.update_layout(
            map_style=basemap_style,
            map_center=center,
            map_zoom=11.0,
            title="Godagari Error Hotspots (Pure Interior vs. Mixed Boundary)",
        )

    fig.update_layout(height=500, margin=dict(l=10, r=10, t=45, b=10), legend=dict(orientation="h", y=1.02))
    return fig


def chart_live_shap_bars(shap_df: pd.DataFrame, pred_label: str) -> go.Figure:
    """Interactive horizontal bar chart for live single-prediction SHAP explanations."""
    vals = shap_df["SHAP Impact"].astype(float)
    colors = ["#10b981" if v >= 0 else "#ef4444" for v in vals]
    min_v = float(vals.min())
    max_v = float(vals.max())
    pad_left = min(min_v * 1.32, -0.008) if min_v < 0 else -0.004
    pad_right = max(max_v * 1.32, 0.025) if max_v > 0 else 0.01

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=shap_df["Feature"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(6, 78, 59, 0.15)", width=0.8)),
            text=vals.map(lambda v: f"{v:+.3f}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>SHAP Impact: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#065f46")
    fig.update_layout(
        title=dict(text=f"Local SHAP Feature Impact → {pred_label}", font=dict(size=14, color="#062317")),
        xaxis=dict(
            title="SHAP Value (Green supports · Red pulls away)",
            range=[pad_left, pad_right],
            gridcolor="#e2f2e9",
            zeroline=False,
        ),
        yaxis=dict(tickfont=dict(size=11, color="#064e3b")),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        height=325,
        margin=dict(l=12, r=56, t=42, b=34),
    )
    return fig


def chart_class_probabilities(prob_dict: dict[str, float], pred_label: str) -> go.Figure:
    """Compact horizontal bar chart showing probabilities across all 4 land-cover classes."""
    ordered = sorted(prob_dict.items(), key=lambda kv: kv[1])
    classes = [k for k, _ in ordered]
    scores = [float(v) for _, v in ordered]
    bar_colors = [
        CLASS_COLORS.get(c, "#10b981") if c == pred_label else "#94a3b8"
        for c in classes
    ]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=classes,
            orientation="h",
            marker=dict(color=bar_colors),
            text=[f"{v:.1f}%" for v in scores],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Probability: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="4-Class Probability Breakdown (%)", font=dict(size=13, color="#062317")),
        xaxis=dict(range=[0, 118], showgrid=True, gridcolor="#e2f2e9", ticksuffix="%"),
        yaxis=dict(tickfont=dict(size=11, color="#064e3b")),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        height=205,
        margin=dict(l=10, r=42, t=34, b=22),
    )
    return fig


def chart_spectral_signature(
    b02: float,
    b03: float,
    b04: float,
    b08: float,
    b11: float,
    pred_label: str,
) -> go.Figure:
    """Interactive Sentinel-2 multispectral reflectance curve (B02 to B11)."""
    bands = ["B02 Blue\n(490nm)", "B03 Green\n(560nm)", "B04 Red\n(665nm)", "B08 NIR\n(842nm)", "B11 SWIR-1\n(1610nm)"]
    vals = [float(b02), float(b03), float(b04), float(b08), float(b11)]
    line_hex = CLASS_COLORS.get(pred_label, "#059669")
    fill_rgba = {
        "Cropland": "rgba(5, 150, 105, 0.16)",
        "Tree_Cover": "rgba(13, 148, 136, 0.16)",
        "Permanent_Water": "rgba(37, 99, 235, 0.15)",
        "Built_Up": "rgba(217, 119, 6, 0.16)",
    }.get(pred_label, "rgba(16, 185, 129, 0.16)")

    fig = go.Figure(
        go.Scatter(
            x=bands,
            y=vals,
            mode="lines+markers+text",
            line=dict(color=line_hex, width=3, shape="spline"),
            marker=dict(size=9, color="#ffffff", line=dict(color=line_hex, width=2.5)),
            text=[f"{v:.2f}" for v in vals],
            textposition="top center",
            textfont=dict(size=10, color="#064e3b"),
            fill="tozeroy",
            fillcolor=fill_rgba,
            hovertemplate="<b>%{x}</b><br>Reflectance: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Sentinel-2 Spectral Reflectance Fingerprint", font=dict(size=13, color="#062317")),
        yaxis=dict(title="Reflectance", range=[0, max(0.72, max(vals) * 1.24)], gridcolor="#e2f2e9"),
        xaxis=dict(tickfont=dict(size=10, color="#064e3b")),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        height=245,
        margin=dict(l=12, r=16, t=36, b=28),
    )
    return fig


def chart_multiclass_roc(y_true, y_prob, model_label: str) -> go.Figure:
    """Interactive one-vs-rest ROC curve plot across all 4 land-cover classes."""
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    fig = go.Figure()
    for idx in range(4):
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_prob[:, idx])
        score = auc(fpr, tpr)
        name = CLASS_NAMES[idx]
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{name} (AUC = {score:.3f})",
                line=dict(color=CLASS_COLORS[name], width=2.5),
            )
        )
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(color="#94a3b8", dash="dash"))
    )
    fig.update_layout(
        title=f"Interactive Multi-Class ROC Curves — {model_label}",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=390,
        margin=dict(l=10, r=20, t=45, b=20),
    )
    return fig


def chart_batch_distribution(counts_df: pd.DataFrame) -> go.Figure:
    """Clean horizontal bar + share chart summarizing batch predicted crop/land cover."""
    total = int(counts_df["Pixel Count"].sum())
    df_plot = counts_df.copy()
    df_plot["Share (%)"] = (df_plot["Pixel Count"] / max(total, 1) * 100).round(1)
    df_plot["Label"] = df_plot.apply(lambda r: f"{r['Pixel Count']} ({r['Share (%)']}%)", axis=1)

    fig = px.bar(
        df_plot.sort_values("Pixel Count"),
        x="Pixel Count",
        y="Class",
        color="Class",
        color_discrete_map=CLASS_COLORS,
        orientation="h",
        text="Label",
        title="Predicted Land-Cover Distribution Summary",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=340,
        showlegend=False,
        xaxis_range=[0, max(df_plot["Pixel Count"].max() * 1.25, 5)],
        margin=dict(l=10, r=30, t=45, b=20),
    )
    return fig


def chart_batch_pie(counts_df: pd.DataFrame) -> go.Figure:
    """Donut chart summarizing predicted land-cover share across uploaded batch rows."""
    fig = px.pie(
        counts_df,
        names="Class",
        values="Pixel Count",
        color="Class",
        color_discrete_map=CLASS_COLORS,
        hole=0.48,
        title="Land-Cover Share (%)",
    )
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
    return fig


def chart_model_radar(base_df: pd.DataFrame) -> go.Figure:
    """Multi-metric Radar chart comparing top 5 models across 4 evaluation metrics."""
    top5 = base_df.sort_values("test_macro_f1", ascending=False).head(5)
    categories = ["Accuracy (%)", "Balanced Acc (%)", "Macro-F1 (%)", "ROC-AUC (%)"]
    palette = ["#059669", "#2563eb", "#0ea5e9", "#d97706", "#8b5cf6"]

    fig = go.Figure()
    for i, (_, row) in enumerate(top5.iterrows()):
        vals = [
            float(row["test_accuracy_pct"]),
            float(row["test_balanced_acc_pct"]),
            float(row["test_macro_f1"]) * 100.0,
            float(row["test_roc_auc"]) * 100.0,
        ]
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                opacity=0.22,
                name=row["model_name"],
                line=dict(color=palette[i % len(palette)], width=2),
            )
        )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[70, 100])),
        title="Top 5 Models — Multi-Metric Radar Comparison",
        height=410,
        margin=dict(l=40, r=40, t=55, b=30),
    )
    return fig


def chart_confusion_matrix_interactive(y_true, y_pred, model_label: str) -> go.Figure:
    """Interactive Plotly normalized confusion matrix with raw pixel counts."""
    labels = [CLASS_NAMES[i] for i in range(4)]
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100.0

    text_grid = [[f"{cm[i, j]}<br>({cm_norm[i, j]:.1f}%)" for j in range(4)] for i in range(4)]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm_norm,
            x=labels,
            y=labels,
            text=text_grid,
            texttemplate="%{text}",
            colorscale="Greens",
            zmin=0,
            zmax=100,
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Row Share: %{z:.1f}%<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", title="True Class (ESA WorldCover)")
    fig.update_xaxes(title="Predicted Class")
    fig.update_layout(title=f"Interactive Confusion Matrix — {model_label}", height=410, margin=dict(l=20, r=20, t=45, b=20))
    return fig


def chart_per_class_metrics(per_class_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of Precision, Recall, and F1-Score for each land-cover class."""
    classes_only = per_class_df[per_class_df.iloc[:, 0].isin(CLASS_NAMES.values())].copy()
    classes_only.columns = ["Class", "Precision", "Recall", "F1-Score", "Support"]
    melted = classes_only.melt(id_vars=["Class", "Support"], value_vars=["Precision", "Recall", "F1-Score"], var_name="Metric", value_name="Score")
    melted["Score (%)"] = (melted["Score"] * 100).round(1)

    fig = px.bar(
        melted,
        x="Class",
        y="Score (%)",
        color="Metric",
        barmode="group",
        color_discrete_sequence=["#0ea5e9", "#059669", "#0f172a"],
        text=melted["Score (%)"].map(lambda v: f"{v:.1f}%"),
        title="Per-Class Precision, Recall & F1-Score (Spatial Holdout)",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(yaxis_range=[0, 112], height=390, margin=dict(l=10, r=20, t=45, b=20))
    return fig


def chart_godagari_crop_water(crop_df: pd.DataFrame) -> go.Figure:
    """Compare Net Irrigation Water Volume and BARC Suitability across 5 Godagari crops."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Net Irrigation Volume (m³)",
            x=crop_df["Crop"],
            y=crop_df["Water Volume (m3)"],
            marker_color=["#059669", "#f59e0b", "#0ea5e9", "#14b8a6", "#dc2626"],
            text=crop_df["Water Volume (m3)"].map(lambda v: f"{v:,.0f} m³"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Godagari 5-Crop Irrigation Demand Comparison (Lower = More Water Saved)",
        yaxis_title="Net Irrigation Water (m³)",
        yaxis_range=[0, crop_df["Water Volume (m3)"].max() * 1.22],
        height=370,
        margin=dict(l=10, r=20, t=45, b=20),
    )
    return fig
