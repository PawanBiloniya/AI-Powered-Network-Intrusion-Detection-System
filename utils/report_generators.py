"""
utils/report_generators.py
==========================================================
Report Generation Module (PDF/Excel half) + Export Module.

Pure data-in / file-out functions -- no Flask objects are touched
here, so every generator can be unit tested (and was tested)
without a running Flask app. routes/report_routes.py is a thin
wrapper that gathers data from the database/JSON reports and
calls these functions.

Four report types, matching the project spec's REPORTS section:
    - Prediction Report PDF     generate_prediction_pdf()
    - Prediction Report Excel   generate_prediction_excel()
    - Training Report PDF       generate_training_report_pdf()
    - Performance Report PDF    generate_performance_report_pdf()
(CSV export was already implemented in Phase 4.)
==========================================================
"""

import io
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")  # non-interactive backend -- safe for a web server process
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
)

# Fixed per-attack-class colors, kept in sync with static/js/charts.js
# ATTACK_CLASS_COLORS so a given class is the same color in the app
# UI and in every exported document.
CLASS_COLORS = {
    "Normal": "#34D399", "DoS": "#FB7185", "DDoS": "#F43F5E",
    "Brute Force": "#FB923C", "Port Scan": "#FBBF24", "Botnet": "#A78BFA",
    "Web Attack": "#F472B6", "Unauthorized Access": "#22D3EE",
}
DEFAULT_CLASS_COLOR = "#8B96AB"

_styles = getSampleStyleSheet()
_title_style = ParagraphStyle(
    "ReportTitle", parent=_styles["Title"], textColor=colors.HexColor("#0F172A"), spaceAfter=4,
)
_subtitle_style = ParagraphStyle(
    "ReportSubtitle", parent=_styles["Normal"], textColor=colors.HexColor("#64748B"), fontSize=9.5,
)
_h2_style = ParagraphStyle(
    "ReportH2", parent=_styles["Heading2"], textColor=colors.HexColor("#0F172A"),
    spaceBefore=14, spaceAfter=6,
)
_body_style = ParagraphStyle("ReportBody", parent=_styles["Normal"], fontSize=9.5, leading=13)


def _now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _class_color_hex(label: str) -> str:
    return CLASS_COLORS.get(label, DEFAULT_CLASS_COLOR)


def _fig_to_image(fig, width=6.2 * inch) -> Image:
    """Renders a matplotlib figure to an in-memory PNG and wraps it as a reportlab Image flowable."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    img = Image(buffer)
    aspect = img.imageHeight / float(img.imageWidth)
    img.drawWidth = width
    img.drawHeight = width * aspect
    return img


def _report_header(title: str, subtitle: str) -> list:
    return [
        Paragraph(title, _title_style),
        Paragraph(subtitle, _subtitle_style),
        Paragraph(f"Generated {_now_str()} &nbsp;|&nbsp; AI-Powered Network IDS", _subtitle_style),
        Spacer(1, 14),
    ]


def _styled_table(data_rows, col_widths=None, header_bg="#0F172A") -> Table:
    table = Table(data_rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


# ==================================================================
# Prediction Report -- PDF
# ==================================================================
def generate_prediction_pdf(predictions: list, filepath: str, filters: dict = None) -> str:
    """
    `predictions`: list of dicts with keys id, predicted_class,
    confidence, model_used, input_source, created_at.
    """
    doc = SimpleDocTemplate(
        filepath, pagesize=letter,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
    )
    story = []
    subtitle = "Prediction History Report"
    if filters and filters.get("predicted_class"):
        subtitle += f" -- filtered to class: {filters['predicted_class']}"
    story += _report_header("Prediction Report", subtitle)

    total = len(predictions)
    class_counts: dict = {}
    for p in predictions:
        class_counts[p["predicted_class"]] = class_counts.get(p["predicted_class"], 0) + 1

    story.append(Paragraph(f"<b>{total}</b> predictions included in this report.", _body_style))
    story.append(Spacer(1, 10))

    if class_counts:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        labels = list(class_counts.keys())
        values = [class_counts[l] for l in labels]
        bar_colors = [_class_color_hex(l) for l in labels]
        ax.bar(labels, values, color=bar_colors)
        ax.set_ylabel("Count")
        ax.set_title("Predicted Class Distribution")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
        fig.tight_layout()
        story.append(_fig_to_image(fig))
        story.append(Spacer(1, 14))

    story.append(Paragraph("Predictions", _h2_style))
    table_data = [["ID", "Predicted Class", "Confidence", "Model", "Source", "Created At"]]
    for p in predictions[:500]:  # cap to keep the PDF a sane size; full data is in the CSV/Excel export
        table_data.append([
            str(p["id"]), p["predicted_class"], f"{p['confidence'] * 100:.1f}%",
            p["model_used"], p["input_source"], str(p["created_at"])[:19],
        ])
    if len(predictions) > 500:
        story.append(Paragraph(
            f"Showing the first 500 of {len(predictions)} predictions. "
            "Use the Excel or CSV export for the complete dataset.", _body_style,
        ))
        story.append(Spacer(1, 6))

    story.append(_styled_table(table_data, col_widths=[0.5 * inch, 1.5 * inch, 0.9 * inch, 1.4 * inch, 0.9 * inch, 1.6 * inch]))
    doc.build(story)
    return filepath


# ==================================================================
# Prediction Report -- Excel
# ==================================================================
def generate_prediction_excel(predictions: list, filepath: str) -> str:
    import pandas as pd

    df = pd.DataFrame(predictions)
    if df.empty:
        df = pd.DataFrame(columns=["id", "predicted_class", "confidence", "model_used", "input_source", "created_at"])

    summary = (
        df["predicted_class"].value_counts().rename_axis("attack_class").reset_index(name="count")
        if not df.empty else pd.DataFrame(columns=["attack_class", "count"])
    )

    with pd.ExcelWriter(filepath, engine="xlsxwriter") as writer:
        df.to_excel(writer, sheet_name="Predictions", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)

        workbook = writer.book
        header_fmt = workbook.add_format({
            "bold": True, "bg_color": "#0F172A", "font_color": "white", "border": 1,
        })

        pred_sheet = writer.sheets["Predictions"]
        for col_idx, col_name in enumerate(df.columns):
            pred_sheet.write(0, col_idx, col_name, header_fmt)
            width = max(12, min(40, df[col_name].astype(str).map(len).max() if len(df) else 12))
            pred_sheet.set_column(col_idx, col_idx, width)

        summary_sheet = writer.sheets["Summary"]
        for col_idx, col_name in enumerate(summary.columns):
            summary_sheet.write(0, col_idx, col_name, header_fmt)
        summary_sheet.set_column(0, 1, 20)

        if not summary.empty:
            chart = workbook.add_chart({"type": "pie"})
            n = len(summary)
            chart.add_series({
                "name": "Predicted Class Distribution",
                "categories": ["Summary", 1, 0, n, 0],
                "values": ["Summary", 1, 1, n, 1],
            })
            chart.set_title({"name": "Predicted Class Distribution"})
            summary_sheet.insert_chart("D2", chart)

    return filepath


# ==================================================================
# Training Report -- PDF (architecture / accuracy focus)
# ==================================================================
def generate_training_report_pdf(comparison_report: dict, filepath: str) -> str:
    doc = SimpleDocTemplate(
        filepath, pagesize=letter,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
    )
    story = []
    story += _report_header("Training Report", "Model architecture comparison and accuracy metrics")

    results = comparison_report.get("results", [])
    best = comparison_report.get("best_model")
    completed = [r for r in results if r.get("status") == "completed"]

    if best:
        story.append(Paragraph(
            f"<b>Best model:</b> {best['display_name']} "
            f"(selected by {best['selection_metric']} = {best['selection_metric_value']:.4f})",
            _body_style,
        ))
        story.append(Spacer(1, 10))

    if completed:
        fig, ax = plt.subplots(figsize=(6.2, 3.4))
        labels = [r["display_name"] for r in completed]
        x = range(len(labels))
        width = 0.25
        ax.bar([i - width for i in x], [r["accuracy"] for r in completed], width, label="Accuracy", color="#0E7490")
        ax.bar(list(x), [r["f1_score"] for r in completed], width, label="F1 Score", color="#7C3AED")
        ax.bar([i + width for i in x], [r["roc_auc"] or 0 for r in completed], width, label="ROC-AUC", color="#D97706")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.set_title("Accuracy vs F1 vs ROC-AUC by Model")
        fig.tight_layout()
        story.append(_fig_to_image(fig))
        story.append(Spacer(1, 14))

    if best and best.get("metrics", {}).get("confusion_matrix"):
        story.append(Paragraph("Best Model Confusion Matrix", _h2_style))
        cm = best["metrics"]["confusion_matrix"]
        class_labels = sorted(CLASS_COLORS.keys())[: len(cm)]
        fig, ax = plt.subplots(figsize=(5, 4.6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(class_labels)))
        ax.set_yticks(range(len(class_labels)))
        ax.set_xticklabels(class_labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(class_labels, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        max_val = max(max(row) for row in cm) if cm else 1
        for i, row in enumerate(cm):
            for j, val in enumerate(row):
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val > max_val * 0.55 else "black", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        story.append(_fig_to_image(fig, width=4.6 * inch))
        story.append(Spacer(1, 14))

    story.append(Paragraph("All Architectures", _h2_style))
    table_data = [["Model", "Status", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
    for r in results:
        if r.get("status") == "completed":
            table_data.append([
                r["display_name"], r["status"],
                f"{r['accuracy']:.4f}", f"{r['precision']:.4f}",
                f"{r['recall']:.4f}", f"{r['f1_score']:.4f}",
                f"{r['roc_auc']:.4f}" if r.get("roc_auc") is not None else "-",
            ])
        else:
            table_data.append([r["display_name"], r.get("status", "-"), "-", "-", "-", "-", "-"])
    story.append(_styled_table(table_data))

    doc.build(story)
    return filepath


# ==================================================================
# Performance Report -- PDF (timing / efficiency focus)
# ==================================================================
def generate_performance_report_pdf(comparison_report: dict, filepath: str) -> str:
    doc = SimpleDocTemplate(
        filepath, pagesize=letter,
        topMargin=0.6 * inch, bottomMargin=0.6 * inch, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
    )
    story = []
    story += _report_header("Performance Report", "Training time, prediction latency, and deployment recommendation")

    results = comparison_report.get("results", [])
    completed = [r for r in results if r.get("status") == "completed"]

    if completed:
        fastest_pred = min(completed, key=lambda r: r["prediction_time_ms"])
        fastest_train = min(completed, key=lambda r: r["training_time_sec"])
        story.append(Paragraph(
            f"<b>Fastest inference:</b> {fastest_pred['display_name']} "
            f"({fastest_pred['prediction_time_ms']:.3f} ms/sample) &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Fastest training:</b> {fastest_train['display_name']} "
            f"({fastest_train['training_time_sec']:.2f} s)",
            _body_style,
        ))
        story.append(Spacer(1, 10))

        fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2))
        labels = [r["display_name"] for r in completed]

        axes[0].barh(labels, [r["training_time_sec"] for r in completed], color="#0E7490")
        axes[0].set_title("Training Time (s)", fontsize=9)
        axes[0].tick_params(labelsize=7)

        axes[1].barh(labels, [r["prediction_time_ms"] for r in completed], color="#7C3AED")
        axes[1].set_title("Prediction Time (ms/sample)", fontsize=9)
        axes[1].tick_params(labelsize=7)

        fig.tight_layout()
        story.append(_fig_to_image(fig))
        story.append(Spacer(1, 14))

        story.append(Paragraph(
            "A lower prediction time per sample matters most for real-time deployment "
            "(inline traffic classification); training time matters most for how often the "
            "model can practically be retrained on fresh data. The two do not always favor "
            "the same architecture -- consider both against your deployment constraints "
            "rather than optimizing for accuracy alone.", _body_style,
        ))
        story.append(Spacer(1, 12))

    story.append(Paragraph("Timing By Model", _h2_style))
    table_data = [["Model", "Status", "Training Time (s)", "Prediction Time (ms/sample)"]]
    for r in results:
        if r.get("status") == "completed":
            table_data.append([
                r["display_name"], r["status"],
                f"{r['training_time_sec']:.3f}", f"{r['prediction_time_ms']:.4f}",
            ])
        else:
            table_data.append([r["display_name"], r.get("status", "-"), "-", "-"])
    story.append(_styled_table(table_data))

    doc.build(story)
    return filepath
