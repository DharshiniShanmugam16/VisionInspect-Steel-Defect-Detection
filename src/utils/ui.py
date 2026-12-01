"""Shared Streamlit UI styling, navigation header, and system status sidebar."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.data.dataset_loader import discover_dataset
from src.database.db import init_db
from src.utils.helpers import (
    check_tensorflow_availability,
    get_available_models,
    load_config,
    resolve_path,
)

CUSTOM_CSS = """
<style>
    .vi-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #1d4ed8 100%);
        padding: 1.35rem 1.6rem;
        border-radius: 12px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
        border: 1px solid #334155;
    }
    .vi-header h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .vi-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #cbd5e1;
    }
    .vi-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    .vi-card-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .vi-card-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .vi-card-sub {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .vi-badge-ok {
        display: inline-block;
        background: #dcfce7;
        color: #166534;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .vi-badge-warn {
        display: inline-block;
        background: #fef3c7;
        color: #92400e;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .vi-disclaimer {
        background: #fffbeb;
        border-left: 4px solid #d97706;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        font-size: 0.85rem;
        color: #78350f;
        margin-top: 1rem;
    }
</style>
"""


def init_app_page(page_title: str, layout: str = "wide") -> dict[str, Any]:
    """Apply consistent page configuration, CSS, database initialization, and sidebar status."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    config = load_config()
    init_db(config["database"]["sqlite_path"])
    render_sidebar_status(config)
    return config


def render_header(title: str, subtitle: str) -> None:
    """Render a consistent industrial header banner."""
    st.markdown(
        f"""
        <div class="vi-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    """Render a clean KPI summary card."""
    st.markdown(
        f"""
        <div class="vi-card">
            <div class="vi-card-label">{label}</div>
            <div class="vi-card-value">{value}</div>
            <div class="vi-card-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status(config: dict[str, Any]) -> None:
    """Render compact environment, dataset, and model readiness status in the sidebar."""
    with st.sidebar:
        st.markdown("### VisionInspect")
        st.caption("AI-Powered Industrial Surface Inspection")
        st.divider()

        tf_ok, tf_msg = check_tensorflow_availability()
        models = get_available_models(config)
        trained_count = sum(1 for m in models if m["exists"])

        dataset_dir = resolve_path(config["dataset"]["raw_dir"])
        has_splits = resolve_path(config["dataset"]["splits_file"]).exists()
        # Lightweight check in sidebar without hashing every file on each rerun
        dataset_has_files = dataset_dir.exists() and any(
            p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
            for p in dataset_dir.rglob("*")
            if p.is_file()
        )

        st.markdown("**System Readiness**")
        st.markdown(
            f"- TensorFlow: {'Ready' if tf_ok else 'Unavailable'}\n"
            f"- Trained Models: {trained_count} / {len(models)}\n"
            f"- Dataset Files: {'Detected' if dataset_has_files else 'Not Installed'}\n"
            f"- Split Manifest: {'Ready' if has_splits else 'Pending'}"
        )

        if not tf_ok:
            st.warning(tf_msg)
        st.divider()
        st.caption(
            "This system is an experimental machine learning inspection tool and is not a "
            "certified industrial quality-control system. Predictions should be reviewed by "
            "qualified personnel."
        )
