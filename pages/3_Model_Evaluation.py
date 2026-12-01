"""Model Evaluation page: compare Custom CNN and ResNet50 using saved test metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.helpers import get_available_models, load_json, resolve_path
from src.utils.ui import init_app_page, render_header

config = init_app_page("Model Evaluation")
render_header(
    "Model Evaluation & Comparison",
    "Quantitative test-split comparison across Custom CNN and ResNet50 architectures",
)

summary_path = resolve_path(config["evaluation"]["summary_file"])
if not summary_path.exists():
    st.info(
        "No saved evaluation results found at `results/evaluation_summary.json`.\n\n"
        "After training your models, run:\n"
        "```powershell\n"
        "python scripts/evaluate_models.py\n"
        "```"
    )
    st.stop()

summary = load_json(summary_path)
models_data = summary.get("models", {})
if not models_data:
    st.warning("Evaluation summary file exists but contains no model entries.")
    st.stop()

st.caption(
    f"Evaluated on **{summary.get('test_samples', 0)}** held-out test images | "
    f"Timestamp: `{summary.get('evaluated_at', 'N/A')}`"
)
st.info(summary.get("averaging_note", ""))

# Overall comparison table
st.markdown("### Overall Performance Comparison")
overview_rows = []
for name, metrics in models_data.items():
    overview_rows.append(
        {
            "Model": name,
            "Accuracy": round(metrics["accuracy"], 4),
            "Macro Precision": round(metrics["macro_precision"], 4),
            "Macro Recall": round(metrics["macro_recall"], 4),
            "Macro F1": round(metrics["macro_f1"], 4),
            "Weighted Precision": round(metrics["weighted_precision"], 4),
            "Weighted Recall": round(metrics["weighted_recall"], 4),
            "Weighted F1": round(metrics["weighted_f1"], 4),
        }
    )
st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)

# Saved comparison charts
artifacts = summary.get("artifacts", {})
chart_c1, chart_c2 = st.columns(2)
with chart_c1:
    comp_plot = artifacts.get("model_comparison_plot")
    if comp_plot and Path(comp_plot).exists():
        st.image(comp_plot, caption="Test-Split Metric Comparison", use_container_width=True)
with chart_c2:
    train_comp_plot = artifacts.get("training_comparison_plot")
    if train_comp_plot and Path(train_comp_plot).exists():
        st.image(train_comp_plot, caption="Validation Loss & Accuracy Progression", use_container_width=True)

# Per-model detailed breakdown
st.markdown("### Detailed Per-Model Analysis")
tabs = st.tabs(list(models_data.keys()))
available_meta = {m["display_name"]: m for m in get_available_models(config)}

for tab, (name, metrics) in zip(tabs, models_data.items()):
    with tab:
        left, right = st.columns([1.0, 1.15])
        with left:
            cm_path = metrics.get("confusion_matrix_plot")
            if cm_path and Path(cm_path).exists():
                st.image(cm_path, caption=f"Confusion Matrix — {name}", use_container_width=True)
        with right:
            st.markdown("**Per-Class Precision, Recall, F1-Score & Support**")
            per_class_rows = [
                {
                    "Class": cls_name,
                    "Precision": vals["precision"],
                    "Recall": vals["recall"],
                    "F1-Score": vals["f1_score"],
                    "Support": vals["support"],
                }
                for cls_name, vals in metrics.get("per_class", {}).items()
            ]
            st.dataframe(pd.DataFrame(per_class_rows), use_container_width=True, hide_index=True)

            with st.expander("Raw Scikit-learn Classification Report"):
                st.code(metrics.get("classification_report_text", ""), language="text")

        # Training curve for this specific model if available
        meta = available_meta.get(name)
        if meta:
            curve_name = {
                "cnn": "cnn_training_curves.png",
                "resnet50": "resnet50_training_curves.png",
                "resnet50_finetuned": "resnet50_finetuned_training_curves.png",
            }.get(meta["key"])
            if curve_name:
                curve_path = resolve_path(config["evaluation"]["results_dir"]) / curve_name
                if curve_path.exists():
                    st.image(str(curve_path), caption=f"Training History — {name}", use_container_width=True)
