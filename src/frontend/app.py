"""Main entry point for the IntelliGuard Streamlit dashboard.

Run locally:
    streamlit run src/frontend/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.frontend.api_client import IntelliGuardApiClient
from src.frontend.theme import get_palette, inject_theme_css
from src.frontend.views.explainability import render_explainability_page
from src.frontend.views.model_performance import render_model_performance_page
from src.frontend.views.monitoring import render_monitoring_page
from src.frontend.views.overview import render_overview_page
from src.frontend.views.predict import render_predict_page

st.set_page_config(
    page_title="IntelliGuard · Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "dark"

    with st.sidebar:
        st.markdown("## IntelliGuard")
        st.caption("Intelligent Payment Fraud Detection")
        st.markdown("---")

        page = st.radio(
            "Navigation",
            options=[
                "Overview",
                "Fraud Monitoring",
                "Live Transaction Scorer",
                "Model Performance",
                "SHAP Explainability",
            ],
            index=0,
        )

        st.markdown("---")
        is_dark = st.toggle("Dark Mode", value=(st.session_state["theme_mode"] == "dark"))
        st.session_state["theme_mode"] = "dark" if is_dark else "light"

        api_base_url = st.text_input(
            "FastAPI Base URL",
            value=os.getenv("API_BASE_URL", "http://localhost:8000"),
        )
        if st.button("Refresh Status", width="stretch"):
            st.rerun()

    palette = get_palette(st.session_state["theme_mode"])
    inject_theme_css(palette)

    client = IntelliGuardApiClient(base_url=api_base_url)
    health_res = client.get_health()
    health_data = health_res.data if health_res.data else None
    health_error = None if health_res.ok else health_res.error

    with st.sidebar:
        st.markdown("---")
        if health_res.ok and health_data:
            st.success("API Online")
            st.caption(f"Model: `{health_data.get('model_run_id')}`")
            db_label = "Connected" if health_data.get("database_connected") else "Not Configured"
            st.caption(f"PostgreSQL: `{db_label}`")
        else:
            st.warning("API Offline")
            st.caption("Start FastAPI for live scoring & DB views.")

    if page == "Overview":
        render_overview_page(client, health_data, health_error, palette)
    elif page == "Fraud Monitoring":
        render_monitoring_page(client, palette)
    elif page == "Live Transaction Scorer":
        render_predict_page(client, palette)
    elif page == "Model Performance":
        render_model_performance_page(palette)
    elif page == "SHAP Explainability":
        render_explainability_page(palette)


if __name__ == "__main__":
    main()
