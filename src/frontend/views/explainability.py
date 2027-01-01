"""SHAP Explainability view displaying real global & local attributions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.frontend.components.charts import (
    build_global_shap_bar,
    build_shap_waterfall_bar,
)
from src.frontend.components.ui import render_empty_state, render_hero, render_kpi_card
from src.frontend.data_loaders import (
    BEESWARM_IMAGE_PATH,
    load_global_shap,
    load_sample_explanations,
)
from src.frontend.theme import ThemePalette


def render_explainability_page(palette: ThemePalette) -> None:
    render_hero(
        "SHAP Explainability",
        "Verified TreeExplainer attributions for the actual trained model. Anonymized V1–V28 features are reported strictly without assumed real-world meanings.",
    )

    global_shap = load_global_shap()
    samples = load_sample_explanations()
    if not global_shap:
        render_empty_state(
            "SHAP Artifacts Not Found",
            "Run the SHAP explainability script to generate verified global and local explanations.",
            "python scripts/run_shap.py",
        )
        return

    comp = global_shap.get("sample_composition", {})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Explained Model", global_shap["model_family"], global_shap["model_run_id"])
    with c2:
        render_kpi_card(
            "Evaluation Sample",
            f"{comp.get('total', global_shap.get('sample_count', 0)):,}",
            f"{comp.get('fraud', 0)} fraud + {comp.get('legitimate', 0)} legit",
        )
    with c3:
        render_kpi_card("Base Value", f"{global_shap['base_value']:.4f}", "Expected fraud probability prior")
    with c4:
        render_kpi_card(
            "Max Additivity Error",
            f"{global_shap['max_additivity_abs_error']:.2e}",
            "|base + ΣSHAP − predict_proba|",
            value_color=palette.accent_success,
        )

    top_k = st.slider("Features to Display", min_value=5, max_value=30, value=15, step=1)
    ranked = global_shap.get("features_ranked", [])

    col_bar, col_bee = st.columns([1.15, 1.0])
    with col_bar:
        st.plotly_chart(build_global_shap_bar(ranked, palette, top_k=top_k), width="stretch")
    with col_bee:
        if BEESWARM_IMAGE_PATH.exists():
            st.image(str(BEESWARM_IMAGE_PATH), caption="SHAP Beeswarm Summary (Actual Trained Model)", width="stretch")
        else:
            st.info("Beeswarm plot image not found. Run scripts/run_shap.py.")

    with st.expander("Full Ranked Global Feature Importance Table", expanded=False):
        st.dataframe(pd.DataFrame(ranked), width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Individual Test Transaction Explanations")
    if not samples:
        render_empty_state(
            "No Saved Sample Explanations",
            "Run scripts/run_shap.py to generate representative TP/TN/FN explanations.",
        )
        return

    selected_idx = st.selectbox(
        "Select Representative Test Case",
        options=list(range(len(samples))),
        format_func=lambda i: f"{samples[i]['title']} (test idx {samples[i]['test_index']})",
    )
    case = samples[selected_idx]
    exp = case["explanation"]
    actual_txt = "Fraudulent (1)" if case["actual_label"] == 1 else "Legitimate (0)"
    pred_txt = "FRAUD" if exp["is_fraud"] else "LEGITIMATE"
    st.markdown(
        f"**Actual:** `{actual_txt}` · **Predicted:** **`{pred_txt}`** (`p = {exp['predicted_probability']:.4f}`, "
        f"`thr = {exp['threshold']:.4f}`, `base = {exp['base_value']:.4f}`, `additivity err = {exp['additivity_abs_error']:.2e}`)"
    )
    st.plotly_chart(
        build_shap_waterfall_bar(exp["top_features"], palette, title=case["title"]),
        width="stretch",
    )
