"""Dataset Explorer page: inspect dataset counts, splits, image dimensions, and sample grids."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_analysis import analyze_dataset
from src.data.dataset_loader import discover_dataset
from src.utils.helpers import load_json, resolve_path
from src.utils.ui import init_app_page, render_header, render_kpi_card

config = init_app_page("Dataset Explorer")
render_header(
    "Dataset Explorer",
    "Inspect NEU Steel Surface Defect class balance, image resolutions, and sample defects",
)

dataset_dir = resolve_path(config["dataset"]["raw_dir"])
splits_file = resolve_path(config["dataset"]["splits_file"])
analysis_file = resolve_path(config["dataset"]["analysis_file"])

analysis = load_json(analysis_file) if analysis_file.exists() else None
discovery = discover_dataset(dataset_dir)

if not discovery["exists"] or not discovery["records"]:
    st.warning(f"No supported dataset images found in `{dataset_dir}`.")
    st.markdown(
        """
        ### Dataset Setup Instructions
        1. Download the **NEU Surface Defect Database** (6 classes: `Crazing`, `Inclusion`,
           `Patches`, `Pitted Surface`, `Rolled-in Scale`, `Scratches`) from Kaggle or the
           Northeastern University release.
        2. Extract the files into `data/dataset/` (class subfolders, `train/validation` folders,
           flat `Cr_*.bmp` prefixes, or `labels.csv` are all supported).
        3. Run dataset preparation and analysis:
        ```powershell
        python scripts/prepare_dataset.py
        python scripts/analyze_dataset.py
        ```
        """
    )
    st.stop()

if analysis is None:
    if st.button("Run Dataset Analysis Now", type="primary"):
        analysis = analyze_dataset(
            dataset_dir=dataset_dir,
            splits_path=splits_file if splits_file.exists() else None,
            output_dir=config["evaluation"]["results_dir"],
            classes=config["dataset"]["classes"],
        )
        st.rerun()
    else:
        st.info(
            "Dataset images detected! Click **Run Dataset Analysis Now** or run "
            "`python scripts/analyze_dataset.py` to generate distribution charts and statistics."
        )

df = pd.DataFrame(discovery["records"])
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Valid Images", str(len(df)), f"Layout: {discovery['layout']}")
with k2:
    unique_count = int(df["sha256"].nunique())
    render_kpi_card("Unique Hashes", str(unique_count), f"{len(df) - unique_count} exact duplicates")
with k3:
    render_kpi_card(
        "Image Dimensions",
        f"{int(df['width'].mean())}×{int(df['height'].mean())} px",
        f"Range W: {df['width'].min()}–{df['width'].max()}",
    )
with k4:
    counts = df["label"].value_counts()
    ratio = round(float(counts.max() / counts.min()), 2) if len(counts) > 0 else 0.0
    render_kpi_card("Imbalance Ratio", f"{ratio}x", "Max class / Min class")

left_col, right_col = st.columns([1.1, 1.0])
with left_col:
    st.markdown("### Class Distribution")
    dist_plot = resolve_path(config["evaluation"]["results_dir"]) / "dataset_class_distribution.png"
    if dist_plot.exists():
        st.image(str(dist_plot), use_container_width=True)
    else:
        st.bar_chart(df["label"].value_counts())

with right_col:
    st.markdown("### Class Breakdown Table")
    cls_table = (
        df.groupby("label")
        .agg(
            Images=("filename", "count"),
            Mean_Width=("width", "mean"),
            Mean_Height=("height", "mean"),
        )
        .reset_index()
        .rename(columns={"label": "Defect Class", "Mean_Width": "Avg Width", "Mean_Height": "Avg Height"})
    )
    cls_table["Avg Width"] = cls_table["Avg Width"].round(1)
    cls_table["Avg Height"] = cls_table["Avg Height"].round(1)
    st.dataframe(cls_table, use_container_width=True, hide_index=True)

st.markdown("### Sample Surface Images by Class")
selected_cls = st.selectbox("Filter Class Samples", config["dataset"]["classes"])
cls_subset = df[df["label"] == selected_cls].head(6)
if cls_subset.empty:
    st.info(f"No samples available for '{selected_cls}'.")
else:
    cols = st.columns(min(3, len(cls_subset)))
    for idx, (_, row) in enumerate(cls_subset.iterrows()):
        with cols[idx % 3]:
            img_path = resolve_path(row["filepath"])
            with Image.open(img_path) as im:
                st.image(im.convert("RGB"), caption=f"{row['filename']} ({row['width']}×{row['height']})", use_container_width=True)
