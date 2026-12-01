"""VisionInspect — Streamlit Application Entry Point."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="VisionInspect | Industrial Surface Inspection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

if hasattr(st, "navigation") and hasattr(st, "Page"):
    pages = [
        st.Page("pages/1_Dashboard.py", title="Dashboard", icon="📊", default=True),
        st.Page("pages/2_Image_Inspection.py", title="Image Inspection", icon="🔬"),
        st.Page("pages/3_Model_Evaluation.py", title="Model Evaluation", icon="📈"),
        st.Page("pages/4_Dataset_Explorer.py", title="Dataset Explorer", icon="🗂️"),
        st.Page("pages/5_Inspection_History.py", title="Inspection History", icon="🧾"),
    ]
    nav = st.navigation(pages)
    nav.run()
else:  # pragma: no cover - fallback for older Streamlit versions
    from pages import __doc__ as _unused  # noqa: F401
    import runpy

    runpy.run_path(str(PROJECT_ROOT / "pages" / "1_Dashboard.py"), run_name="__main__")
