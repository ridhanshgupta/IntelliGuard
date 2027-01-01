"""Fintech-grade Dark & Light theme palettes and CSS injection for IntelliGuard."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class ThemePalette:
    mode: str
    bg_app: str
    bg_sidebar: str
    bg_card: str
    border_card: str
    text_primary: str
    text_secondary: str
    accent_primary: str
    accent_success: str
    accent_warning: str
    accent_danger: str
    accent_info: str
    plotly_template: str
    grid_color: str


DARK_PALETTE = ThemePalette(
    mode="dark",
    bg_app="#0B1120",
    bg_sidebar="#0F172A",
    bg_card="#111C32",
    border_card="#1E293B",
    text_primary="#F1F5F9",
    text_secondary="#94A3B8",
    accent_primary="#3B82F6",
    accent_success="#10B981",
    accent_warning="#F59E0B",
    accent_danger="#EF4444",
    accent_info="#8B5CF6",
    plotly_template="plotly_dark",
    grid_color="rgba(148, 163, 184, 0.14)",
)

LIGHT_PALETTE = ThemePalette(
    mode="light",
    bg_app="#F8FAFC",
    bg_sidebar="#FFFFFF",
    bg_card="#FFFFFF",
    border_card="#E2E8F0",
    text_primary="#0F172A",
    text_secondary="#475569",
    accent_primary="#2563EB",
    accent_success="#059669",
    accent_warning="#D97706",
    accent_danger="#DC2626",
    accent_info="#7C3AED",
    plotly_template="plotly_white",
    grid_color="rgba(15, 23, 42, 0.08)",
)


def get_palette(mode: str) -> ThemePalette:
    return DARK_PALETTE if mode == "dark" else LIGHT_PALETTE


def inject_theme_css(palette: ThemePalette) -> None:
    """Inject clean fintech styling matched to the active Dark or Light palette."""
    css = f"""
    <style>
        .stApp {{
            background-color: {palette.bg_app};
            color: {palette.text_primary};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {palette.bg_sidebar};
            border-right: 1px solid {palette.border_card};
        }}
        section[data-testid="stSidebar"] * {{
            color: {palette.text_primary};
        }}
        h1, h2, h3, h4, h5, h6, p, label, span {{
            color: {palette.text_primary};
        }}
        .ig-hero {{
            background: {palette.bg_card};
            border: 1px solid {palette.border_card};
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.15rem;
        }}
        .ig-hero-title {{
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {palette.text_primary};
            margin: 0;
        }}
        .ig-hero-subtitle {{
            font-size: 0.92rem;
            color: {palette.text_secondary};
            margin-top: 0.35rem;
            margin-bottom: 0;
        }}
        .ig-kpi-card {{
            background: {palette.bg_card};
            border: 1px solid {palette.border_card};
            border-radius: 12px;
            padding: 1.05rem 1.15rem;
            margin-bottom: 0.75rem;
        }}
        .ig-kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {palette.text_secondary};
            margin-bottom: 0.35rem;
        }}
        .ig-kpi-value {{
            font-size: 1.75rem;
            font-weight: 700;
            line-height: 1.15;
            color: {palette.text_primary};
        }}
        .ig-kpi-sub {{
            font-size: 0.78rem;
            color: {palette.text_secondary};
            margin-top: 0.3rem;
        }}
        .ig-pill {{
            display: inline-block;
            padding: 0.24rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-bottom: 0.3rem;
            border: 1px solid transparent;
        }}
        .ig-pill-ok {{
            background: rgba(16, 185, 129, 0.14);
            color: {palette.accent_success};
            border-color: rgba(16, 185, 129, 0.35);
        }}
        .ig-pill-warn {{
            background: rgba(245, 158, 11, 0.14);
            color: {palette.accent_warning};
            border-color: rgba(245, 158, 11, 0.35);
        }}
        .ig-pill-bad {{
            background: rgba(239, 68, 68, 0.14);
            color: {palette.accent_danger};
            border-color: rgba(239, 68, 68, 0.35);
        }}
        .ig-empty {{
            background: {palette.bg_card};
            border: 1px dashed {palette.border_card};
            border-radius: 12px;
            padding: 2rem 1.5rem;
            text-align: center;
            margin: 0.75rem 0 1.25rem 0;
        }}
        .ig-empty-title {{
            font-size: 1.08rem;
            font-weight: 700;
            color: {palette.text_primary};
            margin-bottom: 0.35rem;
        }}
        .ig-empty-msg {{
            font-size: 0.9rem;
            color: {palette.text_secondary};
            margin-bottom: 0.5rem;
        }}
        .ig-empty-hint {{
            font-size: 0.8rem;
            color: {palette.accent_primary};
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid {palette.border_card};
            border-radius: 10px;
            overflow: hidden;
        }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
