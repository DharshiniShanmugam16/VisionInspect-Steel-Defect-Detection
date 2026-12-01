"""Inspection History page: search, filter, inspect details, delete, and export SQLite logs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database.history import (
    delete_inspection,
    export_history_csv,
    get_inspection_by_id,
    list_inspections,
)
from src.utils.helpers import get_available_models
from src.utils.ui import init_app_page, render_header, render_kpi_card

config = init_app_page("Inspection History")
render_header(
    "Inspection History",
    "Searchable SQLite audit log of surface inspections, prediction confidences, and exports",
)

db_path = config["database"]["sqlite_path"]

# Filter controls
f1, f2, f3 = st.columns([1.4, 1.0, 1.0])
with f1:
    search_query = st.text_input("Search filename, defect class, or summary", placeholder="e.g., Sc_102.bmp")
with f2:
    defect_options = ["All"] + config["dataset"]["classes"]
    defect_filter = st.selectbox("Filter by Defect Class", defect_options)
with f3:
    model_options = ["All"] + [m["display_name"] for m in get_available_models(config)]
    model_filter = st.selectbox("Filter by Model", model_options)

records = list_inspections(
    db_path=db_path,
    search_query=search_query,
    defect_filter=defect_filter,
    model_filter=model_filter,
)

# Summary metrics
k1, k2, k3 = st.columns(3)
with k1:
    render_kpi_card("Matching Records", str(len(records)), "SQLite inspection log")
with k2:
    avg_conf = (
        sum(r["confidence"] for r in records) / len(records) * 100.0 if records else 0.0
    )
    render_kpi_card("Average Confidence", f"{avg_conf:.1f}%", "Across filtered records")
with k3:
    if records:
        top_cls = pd.Series([r["predicted_class"] for r in records]).mode()[0]
    else:
        top_cls = "N/A"
    render_kpi_card("Most Frequent Defect", top_cls, "In current selection")

# Export full CSV button
csv_data = export_history_csv(db_path)
st.download_button(
    "Export Full Inspection History (CSV)",
    data=csv_data.encode("utf-8"),
    file_name="visioninspect_history.csv",
    mime="text/csv",
)

if not records:
    st.info("No inspection records match your current filters. Run an inspection on the Image Inspection page.")
else:
    table_rows = [
        {
            "ID": r["id"],
            "Timestamp": r["timestamp"],
            "Filename": r["filename"],
            "Predicted Class": r["predicted_class"],
            "Confidence": f"{r['confidence'] * 100:.2f}%",
            "Model": r["model_name"],
            "Grad-CAM": "Yes" if r["gradcam_generated"] else "No",
        }
        for r in records
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.markdown("### Inspection Record Detail View")
    record_ids = [r["id"] for r in records]
    selected_id = st.selectbox("Select Inspection ID to Inspect", record_ids)
    detail = get_inspection_by_id(db_path, selected_id)
    if detail:
        d_left, d_right = st.columns([1.2, 1.0])
        with d_left:
            st.markdown(f"**Filename:** `{detail['filename']}`")
            st.markdown(f"**Timestamp:** `{detail['timestamp']}`")
            st.markdown(f"**Model:** {detail['model_name']}")
            st.markdown(
                f"**Predicted Defect:** `{detail['predicted_class']}` "
                f"({detail['confidence'] * 100:.2f}%)"
            )
            st.markdown(f"**Summary:** {detail['summary_text']}")
            if st.button(f"Delete Record #{detail['id']}", type="secondary"):
                delete_inspection(db_path, detail["id"])
                st.success(f"Deleted record #{detail['id']}.")
                st.rerun()
        with d_right:
            probs = detail.get("probabilities", {})
            if probs:
                prob_df = pd.DataFrame(
                    [
                        {"Class": k, "Probability (%)": round(v * 100, 2)}
                        for k, v in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
                    ]
                )
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

st.markdown(
    '<div class="vi-disclaimer">'
    "<strong>Image Storage & Privacy Behavior:</strong> By default "
    "(<code>save_uploaded_images: false</code> in <code>config/config.yaml</code>), "
    "uploaded images are processed strictly in memory and are NOT persisted on disk. "
    "Only prediction metadata, timestamps, and probability scores are logged to SQLite."
    "</div>",
    unsafe_allow_html=True,
)
