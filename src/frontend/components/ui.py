"""Reusable fintech UI primitives and transaction table formatters."""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import streamlit as st


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ig-hero">
            <div class="ig-hero-title">{escape(title)}</div>
            <div class="ig-hero-subtitle">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    value_color: str | None = None,
) -> None:
    color_style = f'style="color: {value_color};"' if value_color else ""
    st.markdown(
        f"""
        <div class="ig-kpi-card">
            <div class="ig-kpi-label">{escape(label)}</div>
            <div class="ig-kpi-value" {color_style}>{escape(value)}</div>
            <div class="ig-kpi-sub">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, hint: str | None = None) -> None:
    hint_html = f'<div class="ig-empty-hint">{escape(hint)}</div>' if hint else ""
    st.markdown(
        f"""
        <div class="ig-empty">
            <div class="ig-empty-title">{escape(title)}</div>
            <div class="ig-empty-msg">{escape(message)}</div>
            {hint_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_pills(health_data: dict[str, Any] | None, error_msg: str | None = None) -> None:
    if health_data is None:
        msg = escape(error_msg or "API Offline")
        st.markdown(f'<span class="ig-pill ig-pill-bad">API Offline</span> {msg}', unsafe_allow_html=True)
        return

    pills = []
    pills.append(
        '<span class="ig-pill ig-pill-ok">API Online</span>'
        if health_data.get("status") == "healthy"
        else '<span class="ig-pill ig-pill-bad">API Degraded</span>'
    )
    pills.append(
        '<span class="ig-pill ig-pill-ok">Model Loaded</span>'
        if health_data.get("model_loaded")
        else '<span class="ig-pill ig-pill-bad">Model Missing</span>'
    )
    pills.append(
        '<span class="ig-pill ig-pill-ok">SHAP Ready</span>'
        if health_data.get("shap_available")
        else '<span class="ig-pill ig-pill-warn">SHAP Unavailable</span>'
    )
    if health_data.get("database_connected"):
        pills.append('<span class="ig-pill ig-pill-ok">PostgreSQL Connected</span>')
    elif health_data.get("database_configured"):
        pills.append('<span class="ig-pill ig-pill-bad">PostgreSQL Unreachable</span>')
    else:
        pills.append('<span class="ig-pill ig-pill-warn">PostgreSQL Not Configured</span>')

    st.markdown("".join(pills), unsafe_allow_html=True)


def _risk_indicator(category: str) -> str:
    if category == "High":
        return "🔴 High"
    if category == "Medium":
        return "🟡 Medium"
    return "🟢 Low"


def format_transaction_dataframe(items: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert raw API transaction dicts into a crisp display DataFrame."""
    rows: list[dict[str, Any]] = []
    for item in items:
        pred = item.get("prediction") or {}
        alert = item.get("alert") or {}
        category = str(pred.get("risk_category", "Low"))
        rows.append(
            {
                "TX ID": item.get("transaction_id"),
                "Risk": _risk_indicator(category),
                "Risk Score": round(float(pred.get("risk_score", 0.0)), 2),
                "Fraud Prob": round(float(pred.get("fraud_probability", 0.0)), 4),
                "Prediction": pred.get("predicted_label", "—"),
                "Amount": round(float(item.get("amount", 0.0)), 2),
                "Time (s)": round(float(item.get("time_seconds", 0.0)), 1),
                "Alert Status": alert.get("alert_status") or "—",
                "Created At": str(item.get("created_at") or "")[:19].replace("T", " "),
            }
        )
    return pd.DataFrame(rows)
