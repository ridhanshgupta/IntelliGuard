"""Reusable Plotly chart builders styled for IntelliGuard Dark/Light themes."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from src.frontend.theme import ThemePalette


def _base_layout(fig: go.Figure, palette: ThemePalette, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        template=palette.plotly_template,
        title=dict(text=title, font=dict(size=15, color=palette.text_primary)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=palette.text_primary),
        height=height,
        margin=dict(l=28, r=28, t=54, b=36),
        xaxis=dict(gridcolor=palette.grid_color),
        yaxis=dict(gridcolor=palette.grid_color),
    )
    return fig


def build_risk_gauge(
    risk_score: float,
    risk_category: str,
    threshold_pct: float,
    palette: ThemePalette,
) -> go.Figure:
    """Circular 0–100 fraud risk score gauge with Low/Medium/High bands."""
    bar_color = (
        palette.accent_danger
        if risk_category == "High"
        else palette.accent_warning
        if risk_category == "Medium"
        else palette.accent_success
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            number={"suffix": " / 100", "font": {"size": 28, "color": palette.text_primary}},
            title={"text": f"Risk Score · {risk_category.upper()}", "font": {"size": 14, "color": palette.text_secondary}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": palette.text_secondary},
                "bar": {"color": bar_color, "thickness": 0.3},
                "bgcolor": palette.bg_card,
                "borderwidth": 1,
                "bordercolor": palette.border_card,
                "steps": [
                    {"range": [0, 30], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [30, 70], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [70, 100], "color": "rgba(239, 68, 68, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": palette.text_primary, "width": 3},
                    "thickness": 0.82,
                    "value": threshold_pct,
                },
            },
        )
    )
    fig.update_layout(
        template=palette.plotly_template,
        paper_bgcolor="rgba(0,0,0,0)",
        height=275,
        margin=dict(l=24, r=24, t=42, b=12),
    )
    return fig


def build_shap_waterfall_bar(
    top_features: list[dict[str, Any]],
    palette: ThemePalette,
    title: str = "Local SHAP Feature Contributions",
) -> go.Figure:
    """Horizontal diverging bar chart of positive/negative SHAP attributions."""
    ordered = list(reversed(top_features))
    labels = [
        f"{f['feature']} ({f['preprocessed_value']:.2f})"
        for f in ordered
    ]
    values = [float(f["shap_value"]) for f in ordered]
    colors = [
        palette.accent_danger if v > 0 else palette.accent_primary
        for v in values
    ]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{v:+.4f}" for v in values],
            textposition="outside",
            hovertemplate="%{y}<br>SHAP value: %{x:+.6f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.4, line_color=palette.text_secondary)
    max_abs = max((abs(v) for v in values), default=0.05)
    _base_layout(fig, palette, title=title, height=max(320, 34 * len(ordered) + 110))
    fig.update_layout(
        xaxis_title="SHAP Value (Red = pushes toward Fraud, Blue = toward Legitimate)",
        xaxis_range=[-(max_abs * 1.32), max_abs * 1.32],
    )
    return fig


def build_risk_distribution_chart(
    transactions: list[dict[str, Any]],
    palette: ThemePalette,
) -> go.Figure:
    """Histogram of actual persisted transaction risk scores."""
    scores = [
        float(item["prediction"]["risk_score"])
        for item in transactions
        if item.get("prediction")
    ]
    fig = go.Figure(
        go.Histogram(
            x=scores,
            nbinsx=20,
            marker_color=palette.accent_primary,
            opacity=0.88,
            hovertemplate="Risk score %{x}<br>Count: %{y}<extra></extra>",
        )
    )
    _base_layout(fig, palette, title="Persisted Risk Score Distribution", height=320)
    fig.update_layout(xaxis_title="Risk Score (0–100)", yaxis_title="Transactions", bargap=0.08)
    return fig


def build_risk_tier_donut(
    transactions: list[dict[str, Any]],
    palette: ThemePalette,
) -> go.Figure:
    """Donut chart of real persisted Low/Medium/High transaction counts."""
    counts = {"Low": 0, "Medium": 0, "High": 0}
    for item in transactions:
        pred = item.get("prediction")
        if pred and pred.get("risk_category") in counts:
            counts[pred["risk_category"]] += 1

    fig = go.Figure(
        go.Pie(
            labels=list(counts.keys()),
            values=list(counts.values()),
            hole=0.62,
            marker=dict(
                colors=[
                    palette.accent_success,
                    palette.accent_warning,
                    palette.accent_danger,
                ]
            ),
            textinfo="label+value",
            hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
        )
    )
    _base_layout(fig, palette, title="Transactions by Risk Tier", height=320)
    fig.update_layout(showlegend=True)
    return fig


def build_amount_vs_risk_scatter(
    transactions: list[dict[str, Any]],
    palette: ThemePalette,
) -> go.Figure:
    """Scatter plot of real persisted Amount vs. Risk Score."""
    tier_colors = {
        "Low": palette.accent_success,
        "Medium": palette.accent_warning,
        "High": palette.accent_danger,
    }
    fig = go.Figure()
    for tier in ["Low", "Medium", "High"]:
        subset = [
            item
            for item in transactions
            if item.get("prediction") and item["prediction"]["risk_category"] == tier
        ]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[float(i["amount"]) for i in subset],
                y=[float(i["prediction"]["risk_score"]) for i in subset],
                mode="markers",
                name=tier,
                marker=dict(color=tier_colors[tier], size=10, opacity=0.86),
                text=[f"TX #{i['transaction_id']} ({i['prediction']['predicted_label']})" for i in subset],
                hovertemplate="%{text}<br>Amount: %{x:.2f}<br>Risk Score: %{y:.2f}<extra></extra>",
            )
        )
    _base_layout(fig, palette, title="Amount vs. Fraud Risk Score", height=330)
    fig.update_layout(xaxis_title="Transaction Amount", yaxis_title="Risk Score (0–100)", yaxis_range=[-2, 104])
    return fig


def build_model_comparison_bar(
    supervised_results: list[dict[str, Any]],
    split_key: str,
    palette: ThemePalette,
) -> go.Figure:
    """Grouped bar chart of actual measured PR-AUC, Precision, Recall & F1."""
    run_ids = [r["run_id"] for r in supervised_results]
    metrics = [
        ("PR-AUC", "pr_auc", palette.accent_primary),
        ("Precision", "precision", palette.accent_success),
        ("Recall", "recall", palette.accent_warning),
        ("F1-Score", "f1", palette.accent_danger),
    ]
    fig = go.Figure()
    for label, key, color in metrics:
        fig.add_trace(
            go.Bar(
                name=label,
                x=run_ids,
                y=[float(r[split_key][key]) for r in supervised_results],
                marker_color=color,
                hovertemplate="%{x}<br>" + label + ": %{y:.4f}<extra></extra>",
            )
        )
    _base_layout(fig, palette, title="Model & Imbalance Strategy Comparison", height=400)
    fig.update_layout(
        barmode="group",
        yaxis_range=[0, 1.08],
        xaxis_tickangle=-25,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )
    return fig


def build_confusion_matrix_heatmap(
    cm: dict[str, int],
    title: str,
    palette: ThemePalette,
) -> go.Figure:
    """Annotated 2x2 confusion matrix heatmap."""
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    text = [
        [f"TN<br>{cm['tn']:,}", f"FP<br>{cm['fp']:,}"],
        [f"FN<br>{cm['fn']:,}", f"TP<br>{cm['tp']:,}"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted Legit", "Predicted Fraud"],
            y=["Actual Legit", "Actual Fraud"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale="Blues",
            showscale=False,
        )
    )
    _base_layout(fig, palette, title=title, height=320)
    fig.update_yaxes(autorange="reversed")
    return fig


def build_global_shap_bar(
    features_ranked: list[dict[str, Any]],
    palette: ThemePalette,
    top_k: int = 15,
) -> go.Figure:
    """Horizontal bar chart of actual mean |SHAP| global feature importance."""
    ordered = list(reversed(features_ranked[:top_k]))
    fig = go.Figure(
        go.Bar(
            x=[float(r["mean_abs_shap"]) for r in ordered],
            y=[r["feature"] for r in ordered],
            orientation="h",
            marker_color=palette.accent_primary,
            text=[f"{r['mean_abs_shap']:.4f} ({r['importance_share_pct']:.1f}%)" for r in ordered],
            textposition="outside",
            hovertemplate="%{y}<br>Mean |SHAP|: %{x:.6f}<extra></extra>",
        )
    )
    max_val = max((float(r["mean_abs_shap"]) for r in ordered), default=0.05)
    _base_layout(
        fig,
        palette,
        title=f"Global Feature Importance (Top {len(ordered)} by Mean |SHAP|)",
        height=max(380, 28 * len(ordered) + 110),
    )
    fig.update_layout(
        xaxis_title="Mean |SHAP Value| (Anonymized V1–V28 carry no assumed real-world meaning)",
        xaxis_range=[0, max_val * 1.28],
    )
    return fig
