"""Main Streamlit entry point for PromptLab."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure promptlab root is on sys.path regardless of launch working directory
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.settings import get_settings
from ui.pages import (
    render_dashboard_page,
    render_datasets_page,
    render_model_comparison_page,
    render_playground_page,
    render_regression_page,
    render_reports_page,
)

NAVIGATION_ITEMS = (
    "Dashboard",
    "Prompt Playground",
    "Model Comparison",
    "Evaluation Datasets",
    "Regression Testing",
    "Reports",
)


def main() -> None:
    """Configure Streamlit layout, sidebar navigation, and active page routing."""
    st.set_page_config(
        page_title="PromptLab — LLM Evaluation & Testing",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    settings = get_settings()
    status = settings.get_provider_status()

    with st.sidebar:
        st.title("PromptLab")
        st.caption("LLM Experimentation, Evaluation & Regression Platform")
        st.divider()

        page = st.radio("Navigation", options=NAVIGATION_ITEMS, index=0)

        st.divider()
        st.markdown("**Provider Status**")
        st.write(f"- OpenAI API: {'Configured' if status['openai'] else 'Not configured'}")
        st.write(f"- Gemini API: {'Configured' if status['gemini'] else 'Not configured'}")
        st.write("- Offline Demo Mode: Available")
        if settings.is_offline_only():
            st.info(
                "No live API keys detected. Running in Offline Demonstration Mode."
            )

    if page == "Dashboard":
        render_dashboard_page()
    elif page == "Prompt Playground":
        render_playground_page()
    elif page == "Model Comparison":
        render_model_comparison_page()
    elif page == "Evaluation Datasets":
        render_datasets_page()
    elif page == "Regression Testing":
        render_regression_page()
    elif page == "Reports":
        render_reports_page()


if __name__ == "__main__":
    main()
