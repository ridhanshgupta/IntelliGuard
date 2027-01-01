"""Fraud Monitoring view: filterable transactions, high-risk queue & manual review."""

from __future__ import annotations

import streamlit as st

from src.frontend.api_client import IntelliGuardApiClient
from src.frontend.components.charts import (
    build_amount_vs_risk_scatter,
    build_shap_waterfall_bar,
)
from src.frontend.components.ui import (
    format_transaction_dataframe,
    render_empty_state,
    render_hero,
)
from src.frontend.theme import ThemePalette

ALERT_STATUS_OPTIONS = [
    "PENDING",
    "UNDER_REVIEW",
    "CONFIRMED_FRAUD",
    "FALSE_POSITIVE",
    "CLEARED",
]


def render_monitoring_page(
    client: IntelliGuardApiClient,
    palette: ThemePalette,
) -> None:
    render_hero(
        "Fraud Monitoring & Alert Queue",
        "Inspect persisted predictions, filter high-risk transactions, review SHAP drivers, and update analyst verdicts.",
    )

    tab_all, tab_high = st.tabs(["All Transactions", "High-Risk Queue"])

    with tab_all:
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            risk_filter = st.selectbox("Risk Tier", ["All", "Low", "Medium", "High"])
        with f2:
            class_filter = st.selectbox("Predicted Class", ["All", "FRAUD (1)", "LEGITIMATE (0)"])
        with f3:
            status_filter = st.selectbox("Alert Status", ["All", *ALERT_STATUS_OPTIONS])
        with f4:
            limit = st.number_input("Max Rows", min_value=10, max_value=500, value=100, step=10)

        pred_class_val = (
            1 if class_filter == "FRAUD (1)" else 0 if class_filter == "LEGITIMATE (0)" else None
        )
        res = client.get_transactions(
            limit=int(limit),
            risk_category=None if risk_filter == "All" else risk_filter,
            predicted_class=pred_class_val,
            alert_status=None if status_filter == "All" else status_filter,
        )
        if not res.ok:
            render_empty_state(
                "Unable to Fetch Transactions",
                res.error or "Ensure FastAPI and PostgreSQL are running and configured.",
                "cp .env.example .env  &&  python scripts/init_db.py",
            )
            return

        items = (res.data or {}).get("items", [])
        if not items:
            render_empty_state(
                "No Matching Transactions",
                "No persisted records match your current filter selection.",
                "Score transactions in 'Live Transaction Scorer' or broaden your filters.",
            )
        else:
            st.plotly_chart(build_amount_vs_risk_scatter(items, palette), width="stretch")
            st.dataframe(format_transaction_dataframe(items), width="stretch", hide_index=True)

            st.markdown("---")
            st.subheader("Transaction Detail & Manual Review")
            tx_ids = [int(i["transaction_id"]) for i in items]
            selected_tx_id = st.selectbox("Select Transaction ID", tx_ids)
            if selected_tx_id is not None:
                _render_detail_and_review(client, selected_tx_id, palette)

    with tab_high:
        c1, c2 = st.columns([1.0, 2.0])
        with c1:
            min_score = st.slider("Minimum Risk Score", min_value=0.0, max_value=100.0, value=70.0, step=5.0)
        high_res = client.get_high_risk_transactions(min_risk_score=float(min_score), limit=100)
        if not high_res.ok:
            render_empty_state(
                "High-Risk Queue Unavailable",
                high_res.error or "Check FastAPI and PostgreSQL connectivity.",
            )
            return

        high_items = (high_res.data or {}).get("items", [])
        if not high_items:
            render_empty_state(
                "No High-Risk Alerts",
                f"No persisted transactions currently have risk score ≥ {min_score:.0f} (or Risk Tier = High).",
            )
        else:
            st.dataframe(format_transaction_dataframe(high_items), width="stretch", hide_index=True)


def _render_detail_and_review(
    client: IntelliGuardApiClient,
    transaction_id: int,
    palette: ThemePalette,
) -> None:
    detail_res = client.get_transaction_detail(transaction_id)
    if not detail_res.ok or not detail_res.data:
        st.warning(detail_res.error or "Could not load transaction detail.")
        return

    detail = detail_res.data
    pred = detail.get("prediction") or {}
    alert = detail.get("alert") or {}

    col_info, col_form = st.columns([1.3, 1.0])
    with col_info:
        st.markdown(
            f"**TX #{detail['transaction_id']}** · Amount: `{detail['amount']:.2f}` · "
            f"Time: `{detail['time_seconds']:.1f}s`  \n"
            f"Prediction: **`{pred.get('predicted_label', '—')}`** · "
            f"Probability: `{float(pred.get('fraud_probability', 0.0)):.4f}` · "
            f"Risk Score: **`{float(pred.get('risk_score', 0.0)):.2f}` ({pred.get('risk_category', '—')})**"
        )
        shap_exp = pred.get("shap_explanation") or {}
        top_features = shap_exp.get("top_features") or []
        if shap_exp.get("supported") and top_features:
            st.plotly_chart(
                build_shap_waterfall_bar(
                    top_features,
                    palette,
                    title=f"SHAP Contributions — TX #{transaction_id}",
                ),
                width="stretch",
            )
        else:
            st.info(shap_exp.get("note") or "No SHAP explanation stored for this transaction.")

    with col_form:
        current_status = str(alert.get("alert_status") or "PENDING")
        default_idx = (
            ALERT_STATUS_OPTIONS.index(current_status)
            if current_status in ALERT_STATUS_OPTIONS
            else 0
        )
        with st.form(f"review_form_{transaction_id}"):
            st.markdown("#### Update Manual Review Status")
            new_status = st.selectbox("Review Verdict", ALERT_STATUS_OPTIONS, index=default_idx)
            notes = st.text_area(
                "Analyst Notes",
                value=str(alert.get("reviewer_notes") or ""),
                placeholder="Document evidence, cardholder verification, or escalation notes...",
            )
            submitted = st.form_submit_button("Save Review Decision", width="stretch")
            if submitted:
                upd = client.update_review(transaction_id, new_status, notes)
                if upd.ok:
                    st.success(f"Updated TX #{transaction_id} status to {new_status}.")
                    st.rerun()
                else:
                    st.error(upd.error or "Failed to update review status.")
