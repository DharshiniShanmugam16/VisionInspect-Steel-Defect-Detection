"""Image Inspection page: upload surface image, run inference, view Grad-CAM, and export report."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocessing import load_image_rgb
from src.database.history import record_inspection
from src.explainability.gradcam import compute_gradcam_heatmap, overlay_gradcam_heatmap
from src.models.inference import DefectPredictor, load_keras_model
from src.utils.helpers import (
    check_tensorflow_availability,
    get_available_models,
    get_defect_metadata,
    resolve_path,
)
from src.utils.reporting import (
    create_report_payload,
    generate_report_csv_bytes,
    generate_report_json_bytes,
    generate_report_pdf_bytes,
)
from src.utils.ui import init_app_page, render_header, render_kpi_card

config = init_app_page("Image Inspection")
render_header(
    "Image Inspection & Grad-CAM",
    "Upload a steel surface image to classify defects, inspect class probabilities, and visualize model attention",
)


@st.cache_resource(show_spinner="Loading trained model...")
def _cached_load_model(model_path_str: str):
    return load_keras_model(model_path_str)


tf_ok, tf_msg = check_tensorflow_availability()
all_models = get_available_models(config)
trained_models = [m for m in all_models if m["exists"]]

if not tf_ok:
    st.error(tf_msg)
    st.info(
        "Inference requires TensorFlow. On Windows 11 ARM64 laptops where native Windows ARM64 "
        "TensorFlow wheels are unavailable and Windows Application Control blocks compiled Python "
        "extensions on the Windows host, run VisionInspect inside WSL2 Ubuntu ARM64 (Python 3.12) "
        "and open http://localhost:8501 in your Windows browser. See docs/ENVIRONMENT_SETUP.md."
    )
    st.stop()

if not trained_models:
    st.warning("No trained models were found in `models/saved/`.")
    st.markdown(
        """
        To enable live inspection:
        1. Place the NEU Surface Defect Database inside `data/dataset/`.
        2. Run `python scripts/prepare_dataset.py`
        3. Train a model: `python scripts/train_cnn.py` or `python scripts/train_resnet.py`
        4. Refresh this page.
        """
    )
    st.stop()

ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.4, 1.0, 1.0])
with ctrl_col1:
    uploaded_file = st.file_uploader(
        "Upload Steel Surface Image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        help="Images are processed in memory and not stored on disk unless configured.",
    )
with ctrl_col2:
    model_labels = {m["display_name"]: m for m in trained_models}
    selected_label = st.selectbox("Select Trained Model", list(model_labels.keys()))
    selected_model_meta = model_labels[selected_label]
with ctrl_col3:
    enable_gradcam = st.checkbox("Generate Grad-CAM Overlay", value=True)
    alpha = st.slider("Heatmap Opacity", min_value=0.15, max_value=0.75, value=0.45, step=0.05)

if uploaded_file is None:
    st.info("Upload a steel surface image above to start inspection.")
    st.stop()

image_bytes = uploaded_file.getvalue()
try:
    preview_rgb = load_image_rgb(image_bytes)
except ValueError as exc:
    st.error(f"Could not decode the uploaded file as a valid image: {exc}")
    st.stop()

run_button = st.button("Run Surface Inspection", type="primary", use_container_width=False)
current_file_key = f"{uploaded_file.name}:{len(image_bytes)}:{selected_model_meta['key']}"

last_state = st.session_state.get("last_inspection")
is_stale = last_state is None or last_state.get("file_key") != current_file_key

if not run_button and is_stale:
    st.image(preview_rgb, caption=f"Uploaded Preview: {uploaded_file.name}", width=340)
    st.info("Click **Run Surface Inspection** above to analyze this image.")
    st.stop()

if run_button:
    try:
        keras_model = _cached_load_model(str(selected_model_meta["path"]))
        predictor = DefectPredictor(
            model=keras_model,
            model_name=selected_model_meta["display_name"],
            model_type=selected_model_meta["model_type"],
            class_names=config["dataset"]["classes"],
            image_size=tuple(int(x) for x in config["dataset"]["image_size"]),
        )
        result = predictor.predict(preview_rgb)

        heatmap_rgb = None
        overlay_rgb = None
        gradcam_layer = None
        gradcam_error = None

        if enable_gradcam:
            try:
                preferred = (
                    config["explainability"]["resnet_target_layer"]
                    if selected_model_meta["model_type"] == "resnet50"
                    else config["explainability"]["cnn_target_layer"]
                )
                heatmap, gradcam_layer = compute_gradcam_heatmap(
                    model=keras_model,
                    preprocessed_batch=result["preprocessed_batch"],
                    class_index=result["predicted_index"],
                    target_layer_name=preferred,
                )
                heatmap_rgb, overlay_rgb = overlay_gradcam_heatmap(
                    original_rgb=result["original_rgb"],
                    heatmap=heatmap,
                    alpha=alpha,
                )
            except Exception as exc:
                gradcam_error = str(exc)

        report_payload = create_report_payload(
            filename=uploaded_file.name,
            model_name=result["model_name"],
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            image_width=result["image_width"],
            image_height=result["image_height"],
            gradcam_layer=gradcam_layer,
        )

        saved_path = None
        if config["database"].get("save_uploaded_images", False):
            upload_dir = resolve_path(config["database"]["uploaded_images_dir"])
            upload_dir.mkdir(parents=True, exist_ok=True)
            target_file = upload_dir / uploaded_file.name
            target_file.write_bytes(image_bytes)
            saved_path = str(target_file)

        record_id = record_inspection(
            db_path=config["database"]["sqlite_path"],
            filename=uploaded_file.name,
            model_name=result["model_name"],
            predicted_class=result["predicted_class"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            summary_text=report_payload["inspection_summary"],
            image_width=result["image_width"],
            image_height=result["image_height"],
            gradcam_generated=overlay_rgb is not None,
            gradcam_layer=gradcam_layer,
            saved_image_path=saved_path,
            timestamp=report_payload["timestamp"],
        )

        st.session_state["last_inspection"] = {
            "file_key": current_file_key,
            "record_id": record_id,
            "result": result,
            "heatmap_rgb": heatmap_rgb,
            "overlay_rgb": overlay_rgb,
            "gradcam_layer": gradcam_layer,
            "gradcam_error": gradcam_error,
            "report": report_payload,
        }
    except Exception as exc:
        st.error(f"Inspection failed: {exc}")
        st.stop()

state = st.session_state["last_inspection"]
result = state["result"]
report = state["report"]

# Prediction KPI Banner
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card("Predicted Defect", result["predicted_class"], "Top softmax prediction")
with k2:
    render_kpi_card("Confidence", f"{result['confidence'] * 100:.2f}%", "Predicted class probability")
with k3:
    render_kpi_card("Model Used", result["model_name"], f"{result['inference_time_ms']} ms")
with k4:
    render_kpi_card("History Record", f"ID #{state['record_id']}", "Saved to SQLite")

if state.get("gradcam_error"):
    st.warning(f"Grad-CAM could not be generated: {state['gradcam_error']}")

# Visual Inspection & Grad-CAM
st.markdown("### Visual Inspection & Grad-CAM Attention")
img_c1, img_c2, img_c3 = st.columns(3)
with img_c1:
    st.image(result["original_rgb"], caption="Original Surface Image", use_container_width=True)
with img_c2:
    if state["heatmap_rgb"] is not None:
        st.image(state["heatmap_rgb"], caption=f"Grad-CAM Heatmap ({state['gradcam_layer']})", use_container_width=True)
    else:
        st.info("Grad-CAM heatmap not enabled.")
with img_c3:
    if state["overlay_rgb"] is not None:
        st.image(state["overlay_rgb"], caption="Attention Overlay on Surface", use_container_width=True)
    else:
        st.info("Grad-CAM overlay not enabled.")

# Probabilities & Explanation
prob_col, exp_col = st.columns([1.15, 1.0])
with prob_col:
    st.markdown("### Class Probability Scores")
    probs = result["probabilities"]
    sorted_items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    df_probs = pd.DataFrame(
        [{"Defect Class": k, "Probability (%)": round(v * 100, 2)} for k, v in sorted_items]
    )

    fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=130)
    labels = [k for k, _ in sorted_items][::-1]
    vals = [v * 100.0 for _, v in sorted_items][::-1]
    bar_colors = ["#2563eb" if lbl == result["predicted_class"] else "#94a3b8" for lbl in labels]
    ax.barh(labels, vals, color=bar_colors)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Probability (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for idx, val in enumerate(vals):
        ax.text(val + 1.2, idx, f"{val:.1f}%", va="center", fontsize=8.5)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(df_probs, use_container_width=True, hide_index=True)

with exp_col:
    st.markdown("### Inspection Explanation")
    st.write(report["inspection_summary"])

    meta = get_defect_metadata().get(result["predicted_class"], {})
    if meta:
        st.markdown(f"- **Defect Code:** `{meta['code']}`")
        st.markdown(f"- **Typical Cause:** {meta['typical_cause']}")
        st.markdown(f"- **Inspection Guidance:** {meta['inspection_note']}")

    st.info(
        "**Grad-CAM Limitation:** Grad-CAM highlights convolutional regions that positively "
        "influenced the predicted class score. High activation does not guarantee the prediction "
        "is correct or serve as pixel-level defect segmentation."
    )

    st.markdown("### Download Inspection Report")
    d1, d2, d3 = st.columns(3)
    stem = Path(report["filename"]).stem
    with d1:
        st.download_button(
            "Download PDF",
            data=generate_report_pdf_bytes(
                report,
                original_rgb=result["original_rgb"],
                gradcam_overlay_rgb=state["overlay_rgb"],
            ),
            file_name=f"visioninspect_{stem}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "Download CSV",
            data=generate_report_csv_bytes(report),
            file_name=f"visioninspect_{stem}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "Download JSON",
            data=generate_report_json_bytes(report),
            file_name=f"visioninspect_{stem}.json",
            mime="application/json",
            use_container_width=True,
        )
