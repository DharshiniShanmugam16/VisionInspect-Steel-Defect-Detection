"""Dashboard page: project overview, defect taxonomy, model readiness, and live stats."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.history import list_inspections
from src.utils.helpers import (
    get_available_models,
    get_defect_metadata,
    load_json,
    resolve_path,
)
from src.utils.ui import init_app_page, render_header, render_kpi_card

config = init_app_page("Dashboard")
render_header(
    "VisionInspect — Inspection Overview",
    "AI-Powered Industrial Steel Surface Defect Classification & Grad-CAM Explainability",
)

models = get_available_models(config)
trained_models = [m for m in models if m["exists"]]

analysis_path = resolve_path(config["dataset"]["analysis_file"])
eval_path = resolve_path(config["evaluation"]["summary_file"])
dataset_analysis = load_json(analysis_path) if analysis_path.exists() else None
eval_summary = load_json(eval_path) if eval_path.exists() else None
recent_inspections = list_inspections(config["database"]["sqlite_path"], limit=500)

# Top KPI row (strictly reflecting actual disk/DB state)
col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi_card("Defect Categories", "6 Classes", "NEU Steel Surface Taxonomy")
with col2:
    render_kpi_card(
        "Trained Models",
        f"{len(trained_models)} / {len(models)}",
        "Custom CNN & ResNet50",
    )
with col3:
    if dataset_analysis and dataset_analysis.get("installed"):
        render_kpi_card(
            "Dataset Images",
            str(dataset_analysis["total_images"]),
            f"{dataset_analysis['unique_images']} unique images",
        )
    else:
        render_kpi_card("Dataset Status", "Not Analyzed", "Place NEU data & run scripts")
with col4:
    render_kpi_card(
        "Logged Inspections",
        str(len(recent_inspections)),
        "Stored in local SQLite DB",
    )

st.markdown("### System Workflow")
st.write(
    "VisionInspect assists quality engineers and ML practitioners in inspecting hot-rolled steel "
    "strip images across six defect categories using two distinct deep learning architectures "
    "(a Custom CNN trained from scratch and a ResNet50 transfer learning model) paired with "
    "Grad-CAM visual attention overlays and automated PDF/CSV/JSON reporting."
)

if hasattr(st, "page_link"):
    st.markdown("### Quick Navigation")
    nav_c1, nav_c2, nav_c3, nav_c4 = st.columns(4)
    with nav_c1:
        st.page_link("pages/2_Image_Inspection.py", label="Image Inspection", icon="🔬")
    with nav_c2:
        st.page_link("pages/3_Model_Evaluation.py", label="Model Evaluation", icon="📈")
    with nav_c3:
        st.page_link("pages/4_Dataset_Explorer.py", label="Dataset Explorer", icon="🗂️")
    with nav_c4:
        st.page_link("pages/5_Inspection_History.py", label="Inspection History", icon="🧾")

left_col, right_col = st.columns([1.15, 1.0])

with left_col:
    st.markdown("### Supported Steel Surface Defect Classes")
    defect_meta = get_defect_metadata()
    rows = [
        {
            "Defect Class": cls_name,
            "Code": meta["code"],
            "Visual Morphology": meta["visual_pattern"],
            "Typical Industrial Cause": meta["typical_cause"],
        }
        for cls_name, meta in defect_meta.items()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with right_col:
    st.markdown("### Model Readiness")
    model_rows = []
    for m in models:
        model_rows.append(
            {
                "Model": m["display_name"],
                "Status": "Trained & Ready" if m["exists"] else "Not Trained",
                "Artifact Path": str(m["path"].relative_to(PROJECT_ROOT)),
            }
        )
    st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    if not trained_models:
        st.info(
            "No trained models are saved yet. After installing the dataset in `data/dataset/`, run:\n"
            "1. `python scripts/prepare_dataset.py`\n"
            "2. `python scripts/train_cnn.py`\n"
            "3. `python scripts/train_resnet.py`\n"
            "4. `python scripts/evaluate_models.py`"
        )

st.markdown("### Saved Model Evaluation Snapshot")
if eval_summary and eval_summary.get("models"):
    perf_rows = []
    for name, metrics in eval_summary["models"].items():
        perf_rows.append(
            {
                "Model": name,
                "Test Samples": metrics["num_samples"],
                "Accuracy": f"{metrics['accuracy'] * 100:.2f}%",
                "Macro Precision": f"{metrics['macro_precision']:.4f}",
                "Macro Recall": f"{metrics['macro_recall']:.4f}",
                "Macro F1": f"{metrics['macro_f1']:.4f}",
            }
        )
    st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)
    st.caption(f"Evaluated at: {eval_summary.get('evaluated_at', 'N/A')}")
else:
    st.info(
        "No evaluation summary found at `results/evaluation_summary.json`. "
        "Train at least one model and run `python scripts/evaluate_models.py` to populate live test metrics."
    )

st.markdown(
    '<div class="vi-disclaimer">'
    "<strong>Notice:</strong> This system is an experimental machine learning inspection tool "
    "and is not a certified industrial quality-control system. Predictions should be reviewed "
    "by qualified personnel."
    "</div>",
    unsafe_allow_html=True,
)
