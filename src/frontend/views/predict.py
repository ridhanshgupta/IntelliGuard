"""Individual Transaction Prediction view connected live to FastAPI POST /predict."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_processing.preprocessing import ORDERED_FEATURE_COLUMNS
from src.frontend.api_client import IntelliGuardApiClient
from src.frontend.components.charts import build_risk_gauge, build_shap_waterfall_bar
from src.frontend.components.ui import render_empty_state, render_hero, render_kpi_card
from src.frontend.data_loaders import load_real_example_transaction
from src.frontend.theme import ThemePalette


def _init_form_state() -> None:
    if "scorer_values" not in st.session_state:
        st.session_state["scorer_values"] = {col: 0.0 for col in ORDERED_FEATURE_COLUMNS}


def render_predict_page(
    client: IntelliGuardApiClient,
    palette: ThemePalette,
) -> None:
    _init_form_state()
    render_hero(
        "Live Transaction Scorer",
        "Submit the exact 30-feature training schema (Time, V1–V28, Amount) to FastAPI for real-time fraud scoring & SHAP attribution.",
    )

    # Optional helpers loading genuine rows from creditcard.csv (never fabricated)
    b1, b2, b3, b4 = st.columns([1.2, 1.2, 1.0, 2.0])
    with b1:
        if st.button("Load Real Legit Example", width="stretch"):
            row = load_real_example_transaction(target_class=0, row_offset=0)
            if row:
                st.session_state["scorer_values"] = row
                st.toast("Loaded real legitimate row from creditcard.csv.")
            else:
                st.warning("data/raw/creditcard.csv not found.")
    with b2:
        if st.button("Load Real Fraud Example", width="stretch"):
            row = load_real_example_transaction(target_class=1, row_offset=0)
            if row:
                st.session_state["scorer_values"] = row
                st.toast("Loaded real fraud row from creditcard.csv.")
            else:
                st.warning("data/raw/creditcard.csv not found.")
    with b3:
        if st.button("Reset to Zeros", width="stretch"):
            st.session_state["scorer_values"] = {col: 0.0 for col in ORDERED_FEATURE_COLUMNS}

    vals: dict[str, float] = dict(st.session_state["scorer_values"])

    with st.form("live_predict_form"):
        c_top1, c_top2, c_top3, c_top4, c_top5 = st.columns([1.2, 1.2, 0.9, 0.9, 0.9])
        with c_top1:
            vals["Time"] = st.number_input("Time (elapsed seconds ≥ 0)", min_value=0.0, value=float(vals["Time"]), format="%.4f")
        with c_top2:
            vals["Amount"] = st.number_input("Amount (raw units ≥ 0)", min_value=0.0, value=float(vals["Amount"]), format="%.4f")
        with c_top3:
            include_shap = st.checkbox("Include SHAP", value=True)
        with c_top4:
            persist = st.checkbox("Persist to DB", value=True)
        with c_top5:
            top_n = st.number_input("Top N SHAP", min_value=3, max_value=20, value=8, step=1)

        with st.expander("Anonymized Components (V1 – V28)", expanded=False):
            cols = st.columns(4)
            for idx in range(1, 29):
                col_name = f"V{idx}"
                with cols[(idx - 1) % 4]:
                    vals[col_name] = st.number_input(
                        col_name,
                        value=float(vals[col_name]),
                        format="%.6f",
                    )

        submitted = st.form_submit_button("Score Transaction via FastAPI", type="primary", width="stretch")

    if submitted:
        st.session_state["scorer_values"] = vals
        with st.spinner("Calling POST /predict..."):
            res = client.predict_transaction(
                payload=vals,
                include_shap=include_shap,
                top_n=int(top_n),
                persist=persist,
            )
        if not res.ok:
            render_empty_state(
                "Prediction Request Failed",
                res.error or "Could not score transaction via FastAPI.",
                "uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --reload",
            )
            return
        st.session_state["last_prediction_result"] = res.data

    result = st.session_state.get("last_prediction_result")
    if not result:
        render_empty_state(
            "Ready to Score",
            "Enter transaction values or load a real dataset example above, then click 'Score Transaction via FastAPI'.",
        )
        return

    st.markdown("---")
    g_col, k_col = st.columns([1.05, 1.45])
    with g_col:
        st.plotly_chart(
            build_risk_gauge(
                risk_score=float(result["risk_score"]),
                risk_category=str(result["risk_category"]),
                threshold_pct=float(result["decision_threshold"]) * 100.0,
                palette=palette,
            ),
            width="stretch",
        )
    with k_col:
        r1, r2 = st.columns(2)
        with r1:
            is_fraud = result["predicted_class"] == 1
            render_kpi_card(
                "Predicted Class",
                str(result["predicted_label"]),
                f"Decision threshold: {result['decision_threshold']:.4f}",
                value_color=palette.accent_danger if is_fraud else palette.accent_success,
            )
        with r2:
            render_kpi_card(
                "Fraud Probability",
                f"{float(result['fraud_probability']) * 100.0:.2f}%",
                f"Model: {result['model_family']} ({result['model_run_id']})",
            )
        r3, r4 = st.columns(2)
        with r3:
            render_kpi_card("Risk Category", str(result["risk_category"]), "Low <30 · Med 30–69 · High ≥70")
        with r4:
            persisted_label = f"TX #{result['transaction_id']}" if result.get("persisted") else "Not Saved"
            alert_sub = f"Alert: {result['alert_status']}" if result.get("alert_status") else "No alert triggered"
            render_kpi_card("Database Persistence", persisted_label, alert_sub)

    shap_exp = result.get("shap_explanation") or {}
    if shap_exp.get("supported") and shap_exp.get("top_features"):
        st.plotly_chart(
            build_shap_waterfall_bar(
                shap_exp["top_features"],
                palette,
                title=f"Top {len(shap_exp['top_features'])} SHAP Drivers (base={shap_exp['base_value']:.4f}, additivity err={shap_exp['additivity_abs_error']:.2e})",
            ),
            width="stretch",
        )
        p_col, n_col = st.columns(2)
        with p_col:
            st.markdown("##### Positive Risk Drivers (↑ Fraud)")
            pos = shap_exp.get("top_positive_contributors") or []
            if pos:
                st.dataframe(pd.DataFrame(pos)[["feature", "raw_value", "shap_value"]], width="stretch", hide_index=True)
            else:
                st.info("No positive fraud-risk contributors in top features.")
        with n_col:
            st.markdown("##### Negative Risk Drivers (↓ Legitimate)")
            neg = shap_exp.get("top_negative_contributors") or []
            if neg:
                st.dataframe(pd.DataFrame(neg)[["feature", "raw_value", "shap_value"]], width="stretch", hide_index=True)
            else:
                st.info("No negative risk contributors in top features.")
    elif shap_exp.get("note"):
        st.info(shap_exp["note"])
