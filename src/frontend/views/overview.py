"""Overview view: real database KPIs, risk distribution, and recent transactions."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.frontend.api_client import IntelliGuardApiClient
from src.frontend.components.charts import (
    build_risk_distribution_chart,
    build_risk_tier_donut,
)
from src.frontend.components.ui import (
    format_transaction_dataframe,
    render_empty_state,
    render_hero,
    render_kpi_card,
    render_status_pills,
)
from src.frontend.theme import ThemePalette


def render_overview_page(
    client: IntelliGuardApiClient,
    health_data: dict[str, Any] | None,
    health_error: str | None,
    palette: ThemePalette,
) -> None:
    render_hero(
        "IntelliGuard · Fraud Intelligence Overview",
        "Real-time payment risk monitoring backed by FastAPI, PostgreSQL, and SHAP explainability.",
    )
    render_status_pills(health_data, health_error)
    st.write("")

    if health_data is None:
        render_empty_state(
            "FastAPI Backend Offline",
            health_error or "Start the FastAPI service to display live monitoring metrics.",
            "uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --reload",
        )
        return

    summary_res = client.get_summary()
    tx_res = client.get_transactions(limit=200)

    if not summary_res.ok:
        render_empty_state(
            "Database Not Connected",
            summary_res.error or "Configure PostgreSQL credentials in .env to view live transaction metrics.",
            "cp .env.example .env  &&  python scripts/init_db.py",
        )
        return

    summary = summary_res.data or {}
    total_tx = int(summary.get("total_transactions", 0))
    fraud_count = int(summary.get("fraud_flagged_count", 0))
    high_risk = int(summary.get("high_risk_count", 0))
    pending_alerts = int(summary.get("pending_alerts_count", 0))
    avg_risk = float(summary.get("average_risk_score", 0.0))

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Scored Transactions", f"{total_tx:,}", "Persisted in PostgreSQL")
    with c2:
        fraud_rate = (fraud_count / total_tx * 100.0) if total_tx else 0.0
        render_kpi_card(
            "Flagged Fraud",
            f"{fraud_count:,}",
            f"{fraud_rate:.2f}% of scored volume",
            value_color=palette.accent_danger if fraud_count > 0 else None,
        )
    with c3:
        render_kpi_card(
            "High Risk (≥70)",
            f"{high_risk:,}",
            "Requires priority review",
            value_color=palette.accent_warning if high_risk > 0 else None,
        )
    with c4:
        render_kpi_card("Pending Alerts", f"{pending_alerts:,}", "Awaiting analyst action")
    with c5:
        render_kpi_card("Avg Risk Score", f"{avg_risk:.2f}", "0–100 probability scale")

    items = (tx_res.data or {}).get("items", []) if tx_res.ok else []
    if total_tx == 0 or not items:
        render_empty_state(
            "No Transactions Scored Yet",
            "PostgreSQL is connected, but no payment predictions have been saved yet.",
            "Open 'Live Transaction Scorer' in the sidebar and score a transaction with Persist enabled.",
        )
        return

    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        st.plotly_chart(
            build_risk_distribution_chart(items, palette),
            width="stretch",
        )
    with col_right:
        st.plotly_chart(
            build_risk_tier_donut(items, palette),
            width="stretch",
        )

    st.subheader("Recent Scored Transactions")
    df_display = format_transaction_dataframe(items[:25])
    st.dataframe(df_display, width="stretch", hide_index=True)
