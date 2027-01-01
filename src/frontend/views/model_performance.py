"""Model Performance view displaying strictly actual measured training results."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.frontend.components.charts import (
    build_confusion_matrix_heatmap,
    build_model_comparison_bar,
)
from src.frontend.components.ui import render_empty_state, render_hero, render_kpi_card
from src.frontend.data_loaders import (
    PR_CURVES_IMAGE_PATH,
    load_best_model_metadata,
    load_model_comparison_results,
)
from src.frontend.theme import ThemePalette


def render_model_performance_page(palette: ThemePalette) -> None:
    render_hero(
        "Model Performance & Benchmarking",
        "Actual measured metrics across Logistic Regression, Random Forest, XGBoost, and separately evaluated Isolation Forest.",
    )

    comp = load_model_comparison_results()
    meta = load_best_model_metadata()
    if not comp or not meta:
        render_empty_state(
            "Model Evaluation Artifacts Not Found",
            "Run the model training pipeline to generate actual measured comparison results.",
            "python scripts/run_training.py",
        )
        return

    test_m = meta["test_metrics_tuned"]
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Winning Model", meta["model_family"], f"{meta['model_run_id']}")
    with c2:
        render_kpi_card("Test PR-AUC", f"{test_m['pr_auc']:.4f}", f"Threshold: {meta['selected_threshold']:.4f}")
    with c3:
        render_kpi_card("Test Precision", f"{test_m['precision']:.4f}", f"FP = {test_m['confusion_matrix']['fp']}")
    with c4:
        render_kpi_card("Test Recall", f"{test_m['recall']:.4f}", f"TP = {test_m['confusion_matrix']['tp']}, FN = {test_m['confusion_matrix']['fn']}")
    with c5:
        render_kpi_card("Test F1-Score", f"{test_m['f1']:.4f}", "Untouched test split")

    split_choice = st.radio(
        "Evaluation Split View",
        options=[
            ("test_tuned", "Untouched Test Set (Validation-Tuned Threshold)"),
            ("test_default_0_5", "Untouched Test Set (Default 0.50 Threshold)"),
            ("validation_tuned", "Validation Set (Selection Split)"),
        ],
        format_func=lambda opt: opt[1],
        horizontal=True,
    )
    split_key = split_choice[0]

    supervised = comp.get("supervised_results", [])
    if supervised:
        st.plotly_chart(
            build_model_comparison_bar(supervised, split_key, palette),
            width="stretch",
        )

        rows = []
        for r in supervised:
            m = r[split_key]
            cm = m["confusion_matrix"]
            rows.append(
                {
                    "Run ID": r["run_id"],
                    "Model Family": r["model_family"],
                    "Strategy": r["strategy"],
                    "Threshold": round(float(m["threshold"]), 4),
                    "PR-AUC": m["pr_auc"],
                    "ROC-AUC": m["roc_auc"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1-Score": m["f1"],
                    "TP": cm["tp"],
                    "FP": cm["fp"],
                    "FN": cm["fn"],
                    "Fit (s)": r["train_seconds"],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    col_cm, col_pr = st.columns([1.0, 1.35])
    with col_cm:
        st.plotly_chart(
            build_confusion_matrix_heatmap(
                test_m["confusion_matrix"],
                f"Winner Confusion Matrix (Test, thr={meta['selected_threshold']:.4f})",
                palette,
            ),
            width="stretch",
        )
    with col_pr:
        if PR_CURVES_IMAGE_PATH.exists():
            st.image(str(PR_CURVES_IMAGE_PATH), caption="Measured Test Set Precision-Recall Curves", width="stretch")

    iso = comp.get("isolation_forest_separate")
    if iso:
        st.markdown("---")
        st.subheader("Separate Evaluation: Isolation Forest (Unsupervised Anomaly Detection)")
        iso_test = iso["test_native"]
        iso_tuned = iso["test_tuned_threshold"]
        iso_rows = [
            {
                "Mode": "Native predict() (contamination threshold)",
                "Split": "Test (untouched)",
                "PR-AUC": iso_test["pr_auc"],
                "ROC-AUC": iso_test["roc_auc"],
                "Precision": iso_test["precision"],
                "Recall": iso_test["recall"],
                "F1-Score": iso_test["f1"],
                "TP": iso_test["confusion_matrix"]["tp"],
                "FP": iso_test["confusion_matrix"]["fp"],
                "FN": iso_test["confusion_matrix"]["fn"],
            },
            {
                "Mode": f"Val-tuned score threshold ({iso['tuned_score_threshold']:.4f})",
                "Split": "Test (untouched)",
                "PR-AUC": iso_tuned["pr_auc"],
                "ROC-AUC": iso_tuned["roc_auc"],
                "Precision": iso_tuned["precision"],
                "Recall": iso_tuned["recall"],
                "F1-Score": iso_tuned["f1"],
                "TP": iso_tuned["confusion_matrix"]["tp"],
                "FP": iso_tuned["confusion_matrix"]["fp"],
                "FN": iso_tuned["confusion_matrix"]["fn"],
            },
        ]
        st.dataframe(pd.DataFrame(iso_rows), width="stretch", hide_index=True)
