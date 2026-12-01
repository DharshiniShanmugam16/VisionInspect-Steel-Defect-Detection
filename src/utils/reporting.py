"""Structured inspection report generation (PDF, CSV, and JSON)."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from src.utils.helpers import get_defect_metadata, resolve_path

EXPERIMENTAL_DISCLAIMER = (
    "This system is an experimental machine learning inspection tool and is not a "
    "certified industrial quality-control system. Predictions should be reviewed by "
    "qualified personnel."
)


def build_inspection_summary(
    predicted_class: str,
    confidence: float,
    model_name: str,
    gradcam_layer: str | None = None,
) -> str:
    """Generate a concise human-readable inspection summary based on prediction confidence."""
    metadata = get_defect_metadata().get(predicted_class, {})
    visual_pattern = metadata.get("visual_pattern", "")
    if confidence >= 0.85:
        tier = "High-confidence"
    elif confidence >= 0.60:
        tier = "Moderate-confidence"
    else:
        tier = "Low-confidence (manual review recommended)"

    gradcam_note = (
        f" Grad-CAM attention map computed at layer '{gradcam_layer}'."
        if gradcam_layer
        else ""
    )
    return (
        f"{tier} detection of '{predicted_class}' ({confidence * 100:.2f}%) using {model_name}. "
        f"Typical morphology: {visual_pattern}{gradcam_note}"
    )


def create_report_payload(
    filename: str,
    model_name: str,
    predicted_class: str,
    confidence: float,
    probabilities: dict[str, float],
    image_width: int,
    image_height: int,
    gradcam_layer: str | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Build a complete structured inspection report dictionary."""
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    summary = build_inspection_summary(
        predicted_class=predicted_class,
        confidence=confidence,
        model_name=model_name,
        gradcam_layer=gradcam_layer,
    )
    return {
        "project_name": "VisionInspect — AI-Powered Industrial Surface Inspection",
        "timestamp": ts,
        "filename": filename,
        "image_dimensions": f"{image_width} x {image_height} px",
        "model_selected": model_name,
        "predicted_defect_category": predicted_class,
        "prediction_confidence": round(float(confidence), 6),
        "prediction_confidence_pct": f"{confidence * 100:.2f}%",
        "class_probabilities": {k: round(float(v), 6) for k, v in probabilities.items()},
        "gradcam_used": bool(gradcam_layer),
        "gradcam_target_layer": gradcam_layer or "Not generated",
        "inspection_summary": summary,
        "disclaimer": EXPERIMENTAL_DISCLAIMER,
    }


def generate_report_json_bytes(report: dict[str, Any]) -> bytes:
    """Serialize an inspection report dictionary to UTF-8 JSON bytes."""
    return json.dumps(report, indent=2).encode("utf-8")


def generate_report_csv_bytes(report: dict[str, Any]) -> bytes:
    """Serialize an inspection report dictionary to CSV bytes."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Field", "Value"])
    writer.writerow(["Project Name", report["project_name"]])
    writer.writerow(["Inspection Timestamp", report["timestamp"]])
    writer.writerow(["Image Filename", report["filename"]])
    writer.writerow(["Image Dimensions", report["image_dimensions"]])
    writer.writerow(["Selected Model", report["model_selected"]])
    writer.writerow(["Predicted Defect Category", report["predicted_defect_category"]])
    writer.writerow(["Prediction Confidence", report["prediction_confidence_pct"]])
    writer.writerow(["Grad-CAM Layer", report["gradcam_target_layer"]])
    writer.writerow(["Inspection Summary", report["inspection_summary"]])
    writer.writerow(["Disclaimer", report["disclaimer"]])
    writer.writerow([])
    writer.writerow(["Defect Class", "Probability"])
    for cls_name, prob in report["class_probabilities"].items():
        writer.writerow([cls_name, f"{prob:.6f}"])
    return output.getvalue().encode("utf-8")


def generate_report_pdf_bytes(
    report: dict[str, Any],
    original_rgb: np.ndarray | None = None,
    gradcam_overlay_rgb: np.ndarray | None = None,
) -> bytes:
    """Render a structured single-page PDF inspection report using Matplotlib's PdfPages."""
    buffer = io.BytesIO()
    fig = plt.figure(figsize=(8.5, 11.0), dpi=150)
    fig.patch.set_facecolor("white")

    # Title banner
    fig.text(0.06, 0.955, "VisionInspect", fontsize=20, fontweight="bold", color="#0f172a")
    fig.text(
        0.06,
        0.932,
        "AI-Powered Industrial Surface Inspection — Automated Inspection Report",
        fontsize=10.5,
        color="#475569",
    )
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.918, 0.918], color="#cbd5e1", linewidth=1.2))

    # Metadata block
    meta_lines = [
        ("Timestamp:", report["timestamp"]),
        ("Filename:", report["filename"]),
        ("Dimensions:", report["image_dimensions"]),
        ("Model Used:", report["model_selected"]),
        ("Predicted Defect:", f"{report['predicted_defect_category']} ({report['prediction_confidence_pct']})"),
        ("Grad-CAM Layer:", report["gradcam_target_layer"]),
    ]
    y_cursor = 0.892
    for label, value in meta_lines:
        fig.text(0.06, y_cursor, label, fontsize=9.5, fontweight="bold", color="#1e293b")
        fig.text(0.24, y_cursor, str(value), fontsize=9.5, color="#0f172a")
        y_cursor -= 0.024

    # Original and Grad-CAM images
    if original_rgb is not None:
        ax_orig = fig.add_axes([0.06, 0.48, 0.41, 0.24])
        ax_orig.imshow(original_rgb)
        ax_orig.set_title("Original Surface Image", fontsize=10, fontweight="bold", color="#1e293b")
        ax_orig.axis("off")

    if gradcam_overlay_rgb is not None:
        ax_cam = fig.add_axes([0.53, 0.48, 0.41, 0.24])
        ax_cam.imshow(gradcam_overlay_rgb)
        ax_cam.set_title("Grad-CAM Attention Overlay", fontsize=10, fontweight="bold", color="#1e293b")
        ax_cam.axis("off")
    elif original_rgb is not None:
        ax_note = fig.add_axes([0.53, 0.48, 0.41, 0.24])
        ax_note.text(
            0.5,
            0.5,
            "Grad-CAM overlay\nnot generated",
            ha="center",
            va="center",
            fontsize=10,
            color="#64748b",
        )
        ax_note.set_xticks([])
        ax_note.set_yticks([])

    # Class probability bar chart
    probs = report["class_probabilities"]
    classes = list(probs.keys())
    values = [probs[c] * 100.0 for c in classes]
    ax_bar = fig.add_axes([0.22, 0.23, 0.70, 0.20])
    colors = [
        "#2563eb" if c == report["predicted_defect_category"] else "#94a3b8" for c in classes
    ]
    bars = ax_bar.barh(classes[::-1], values[::-1], color=colors[::-1])
    ax_bar.set_xlim(0, 108)
    ax_bar.set_xlabel("Confidence (%)", fontsize=9)
    ax_bar.set_title("Class Probability Distribution", fontsize=10, fontweight="bold", color="#1e293b")
    ax_bar.tick_params(labelsize=8.5)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, values[::-1]):
        ax_bar.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8)

    # Summary & Disclaimer
    fig.text(0.06, 0.165, "Inspection Summary", fontsize=10, fontweight="bold", color="#1e293b")
    fig.text(
        0.06,
        0.145,
        report["inspection_summary"],
        fontsize=9,
        color="#334155",
        wrap=True,
        va="top",
    )

    fig.add_artist(plt.Line2D([0.06, 0.94], [0.088, 0.088], color="#cbd5e1", linewidth=1.0))
    fig.text(
        0.06,
        0.074,
        report["disclaimer"],
        fontsize=7.8,
        color="#64748b",
        wrap=True,
        va="top",
    )

    with PdfPages(buffer) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return buffer.getvalue()


def save_report_files(
    report: dict[str, Any],
    output_dir: str | Path = "reports",
    stem: str = "inspection_report",
    original_rgb: np.ndarray | None = None,
    gradcam_overlay_rgb: np.ndarray | None = None,
) -> dict[str, Path]:
    """Write JSON, CSV, and PDF report files to output_dir and return their Paths."""
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"
    pdf_path = out_dir / f"{stem}.pdf"

    json_path.write_bytes(generate_report_json_bytes(report))
    csv_path.write_bytes(generate_report_csv_bytes(report))
    pdf_path.write_bytes(
        generate_report_pdf_bytes(
            report,
            original_rgb=original_rgb,
            gradcam_overlay_rgb=gradcam_overlay_rgb,
        )
    )
    return {"json": json_path, "csv": csv_path, "pdf": pdf_path}
