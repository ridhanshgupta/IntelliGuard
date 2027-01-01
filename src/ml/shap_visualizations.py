"""SHAP visualization generators for global and individual fraud explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import shap

FRAUD_PUSH_COLOR = "#DC2626"  # Increases fraud risk (+)
LEGIT_PUSH_COLOR = "#2563EB"  # Decreases fraud risk (-)


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
        }
    )


def plot_global_feature_importance(
    global_summary: dict[str, Any],
    output_path: Path,
    top_k: int = 20,
) -> Path:
    """Horizontal bar chart of mean |SHAP| global feature importance."""
    ranked = global_summary["features_ranked"][:top_k][::-1]
    labels = [r["feature"] for r in ranked]
    values = [r["mean_abs_shap"] for r in ranked]
    shares = [r["importance_share_pct"] for r in ranked]

    fig, ax = plt.subplots(figsize=(10.2, 7.2))
    bars = ax.barh(labels, values, color="#1D4ED8", edgecolor="#0F172A", height=0.72)
    ax.set_xlabel("Mean |SHAP Value| (Average Impact on Fraud Probability)")
    ax.set_ylabel("Feature (V1–V28 are anonymized)")
    ax.set_title(
        f"IntelliGuard SHAP — Global Feature Importance (Top {top_k})\n"
        f"Model: {global_summary['model_family']} ({global_summary['model_run_id']}) | "
        f"n = {global_summary['sample_count']:,} test transactions"
    )
    ax.grid(axis="x", linestyle="--", alpha=0.45)

    max_val = max(values) if values else 0.01
    ax.set_xlim(0, max_val * 1.24)
    for bar, val, pct in zip(bars, values, shares):
        ax.text(
            val + max_val * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8,
            color="#0F172A",
        )

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_shap_beeswarm_summary(
    shap_matrix: np.ndarray,
    X_sample: np.ndarray,
    feature_names: list[str],
    model_label: str,
    output_path: Path,
    max_display: int = 20,
) -> Path:
    """Render official SHAP beeswarm summary plot showing direction & value."""
    plt.figure(figsize=(10.8, 7.6))
    shap.summary_plot(
        shap_matrix,
        features=X_sample,
        feature_names=feature_names,
        max_display=max_display,
        plot_type="dot",
        show=False,
    )
    plt.title(
        f"IntelliGuard SHAP Summary Plot (Beeswarm) — {model_label}\n"
        f"Positive SHAP → pushes toward Fraud (1) | Negative SHAP → pushes toward Legitimate (0)",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    plt.xlabel("SHAP Value (impact on fraud probability)")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
    return output_path


def plot_individual_explanation(
    explanation: dict[str, Any],
    case_title: str,
    actual_label: int,
    output_path: Path,
    top_k: int = 12,
) -> Path:
    """Plot diverging SHAP contributions for a single transaction."""
    features = explanation["top_features"][:top_k][::-1]
    labels = [
        f"{item['feature']} = {item['preprocessed_value']:.3f}"
        for item in features
    ]
    vals = [item["shap_value"] for item in features]
    colors = [
        FRAUD_PUSH_COLOR if v > 0 else LEGIT_PUSH_COLOR
        for v in vals
    ]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    bars = ax.barh(labels, vals, color=colors, edgecolor="#0F172A", height=0.68)
    ax.axvline(0.0, color="#0F172A", linewidth=1.1)
    ax.grid(axis="x", linestyle="--", alpha=0.45)

    max_abs = max((abs(v) for v in vals), default=0.05)
    pad = max_abs * 0.025
    ax.set_xlim(-(max_abs * 1.32), max_abs * 1.32)

    for bar, v in zip(bars, vals):
        ha = "left" if v >= 0 else "right"
        x_pos = v + pad if v >= 0 else v - pad
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.4f}",
            va="center",
            ha=ha,
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
        )

    actual_str = "Fraudulent (1)" if actual_label == 1 else "Legitimate (0)"
    pred_str = "FRAUD" if explanation["is_fraud"] else "LEGITIMATE"
    ax.set_xlabel("SHAP Contribution to Fraud Probability (red = higher risk, blue = lower risk)")
    ax.set_title(
        f"{case_title}\n"
        f"Actual: {actual_str} | Predicted: {pred_str} "
        f"(p={explanation['predicted_probability']:.4f}, thr={explanation['threshold']:.4f}, "
        f"base={explanation['base_value']:.4f})",
        fontsize=11,
        fontweight="bold",
    )

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_shap_report(
    global_summary: dict[str, Any],
    sample_cases: list[dict[str, Any]],
    sample_composition: dict[str, Any],
    output_path: Path,
) -> Path:
    """Write a concise, factual Markdown SHAP explainability report."""
    top_rows = "\n".join(
        f"| {r['rank']} | `{r['feature']}` | `{r['mean_abs_shap']:.6f}` | "
        f"{r['importance_share_pct']:.2f}% | `{r['mean_shap']:+.6f}` |"
        for r in global_summary["features_ranked"][:15]
    )

    case_sections = []
    for case in sample_cases:
        exp = case["explanation"]
        pos_lines = "\n".join(
            f"  - `{f['feature']}` (val `{f['preprocessed_value']:.3f}`): `{f['shap_value']:+.4f}`"
            for f in exp["top_positive_contributors"][:5]
        ) or "  - None in top contributors"
        neg_lines = "\n".join(
            f"  - `{f['feature']}` (val `{f['preprocessed_value']:.3f}`): `{f['shap_value']:+.4f}`"
            for f in exp["top_negative_contributors"][:5]
        ) or "  - None in top contributors"
        case_sections.append(
            f"### {case['title']}\n"
            f"- **Test Row Index:** `{case['test_index']}` | **Actual Class:** `{case['actual_label']}`\n"
            f"- **Model Output Probability:** `{exp['predicted_probability']:.6f}` "
            f"(Threshold: `{exp['threshold']:.6f}` → Predicted: **`{'FRAUD' if exp['is_fraud'] else 'LEGITIMATE'}`**)\n"
            f"- **SHAP Base Value:** `{exp['base_value']:.6f}` | **Base + Sum(SHAP):** `{exp['base_plus_shap_sum']:.6f}` "
            f"| **Additivity Error:** `{exp['additivity_abs_error']:.8f}`\n"
            f"- **Top Positive Risk Drivers (pushing toward Fraud):**\n{pos_lines}\n"
            f"- **Top Negative Risk Drivers (pushing toward Legitimate):**\n{neg_lines}\n\n"
            f"![{case['title']}](figures/{case['figure_name']})"
        )

    content = f"""# IntelliGuard — SHAP Explainability Report

**Explained Model:** `{global_summary['model_run_id']}` (**{global_summary['model_family']}**)  
**Artifact Path:** `models/best_fraud_model.joblib`  
**Explainer:** `shap.TreeExplainer` (direct tree-ensemble attributions on actual trained model)  
**Evaluation Sample:** `{sample_composition['total']}` untouched test transactions (`{sample_composition['fraud']}` fraud + `{sample_composition['legitimate']}` legitimate, seed `{sample_composition['random_state']}`)  
**Base Value (Expected Fraud Probability):** `{global_summary['base_value']:.6f}`  
**Additivity Verification:** Max `|base + sum(SHAP) - predict_proba|` = `{global_summary['max_additivity_abs_error']:.8f}` | Mean = `{global_summary['mean_additivity_abs_error']:.8f}`

> **Note on Anonymized Features:**  
> Columns `V1`–`V28` remain anonymized numerical components. SHAP attributions describe strictly how each numerical variable moves the trained model's fraud probability upward (`+`) or downward (`-`) without assuming real-world meanings.

---

## 1. Global Feature Importance (Top 15 by Mean |SHAP|)

| Rank | Feature | Mean `|SHAP|` | Share (%) | Mean Signed SHAP |
| ---: | --- | ---: | ---: | ---: |
{top_rows}

![Global Feature Importance](figures/01_shap_global_importance.png)

![SHAP Beeswarm Summary](figures/02_shap_beeswarm_summary.png)

---

## 2. Individual Transaction Explanations

{chr(10).join(case_sections)}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path
