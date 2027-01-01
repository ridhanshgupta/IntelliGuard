"""Matplotlib & Seaborn visualizations for IntelliGuard model evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import precision_recall_curve

COLORS = {
    "Logistic Regression": "#2563EB",
    "Random Forest": "#059669",
    "XGBoost": "#DC2626",
    "Isolation Forest": "#7C3AED",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
        }
    )


def plot_pr_curves_comparison(
    y_test: np.ndarray,
    test_probs_map: dict[str, np.ndarray],
    iso_test_scores: np.ndarray,
    iso_result: dict[str, Any],
    best_per_family: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot Precision-Recall curves comparing best model per family (+ IF reference)."""
    fig, ax = plt.subplots(figsize=(9.5, 6.2))

    for family, item in best_per_family.items():
        run_id = item["run_id"]
        probs = test_probs_map[run_id]
        pr_auc = item["test_tuned"]["pr_auc"]
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ax.plot(
            rec,
            prec,
            color=COLORS.get(family, "#334155"),
            linewidth=2.3,
            label=f"{family} ({item['strategy']}) — PR-AUC = {pr_auc:.4f}",
        )

    # Separate anomaly detection reference curve
    iso_prec, iso_rec, _ = precision_recall_curve(y_test, iso_test_scores)
    iso_auc = iso_result["test_native"]["pr_auc"]
    ax.plot(
        iso_rec,
        iso_prec,
        color=COLORS["Isolation Forest"],
        linewidth=1.9,
        linestyle="--",
        label=f"Isolation Forest (unsupervised, separate) — PR-AUC = {iso_auc:.4f}",
    )

    baseline_rate = float(np.mean(y_test))
    ax.axhline(
        baseline_rate,
        color="#64748B",
        linestyle=":",
        linewidth=1.3,
        label=f"No-skill baseline (fraud rate = {baseline_rate:.4f})",
    )

    ax.set_xlim(0.0, 1.01)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Recall (Fraud Capture Rate)")
    ax.set_ylabel("Precision (Alert Purity)")
    ax.set_title("IntelliGuard — Test Set Precision-Recall Curves (Best Variant per Family)")
    ax.legend(loc="lower left")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_model_metrics_comparison(
    results: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Bar chart comparing PR-AUC, Precision, Recall, and F1 across all 9 runs."""
    labels = [r["run_id"] for r in results]
    pr_aucs = [r["test_tuned"]["pr_auc"] for r in results]
    precisions = [r["test_tuned"]["precision"] for r in results]
    recalls = [r["test_tuned"]["recall"] for r in results]
    f1s = [r["test_tuned"]["f1"] for r in results]

    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14.5, 6.2))
    ax.bar(x - 1.5 * width, pr_aucs, width, label="PR-AUC", color="#1D4ED8")
    ax.bar(x - 0.5 * width, precisions, width, label="Precision (val-tuned thr)", color="#059669")
    ax.bar(x + 0.5 * width, recalls, width, label="Recall (val-tuned thr)", color="#D97706")
    ax.bar(x + 1.5 * width, f1s, width, label="F1-Score (val-tuned thr)", color="#DC2626")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (Untouched Test Set)")
    ax.set_title(
        "IntelliGuard — Supervised Model & Imbalance Strategy Comparison (Test Set, Val-Tuned Threshold)"
    )
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrices_supervised(
    best_per_family: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Side-by-side test confusion matrices for the best model of each family."""
    items = list(best_per_family.items())
    fig, axes = plt.subplots(1, len(items), figsize=(5.2 * len(items), 4.6))
    if len(items) == 1:
        axes = [axes]

    for ax, (family, item) in zip(axes, items):
        m = item["test_tuned"]
        cm = m["confusion_matrix"]
        matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])

        labels = np.array(
            [
                [f"TN\n{cm['tn']:,}", f"FP\n{cm['fp']:,}"],
                [f"FN\n{cm['fn']:,}", f"TP\n{cm['tp']:,}"],
            ]
        )
        sns.heatmap(
            matrix,
            annot=labels,
            fmt="",
            cmap="Blues",
            cbar=False,
            square=True,
            linewidths=1.5,
            linecolor="#1E293B",
            annot_kws={"fontsize": 11, "fontweight": "bold"},
            xticklabels=["Pred Legit", "Pred Fraud"],
            yticklabels=["Actual Legit", "Actual Fraud"],
            ax=ax,
        )
        ax.set_title(
            f"{family}\n({item['strategy']}, thr={item['tuned_threshold']:.3f})\n"
            f"P={m['precision']:.3f} | R={m['recall']:.3f} | F1={m['f1']:.3f}",
            fontsize=10.5,
        )

    fig.suptitle(
        "IntelliGuard — Test Set Confusion Matrices (Best Variant per Supervised Family)",
        fontsize=13.5,
        fontweight="bold",
        y=1.05,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_isolation_forest_evaluation(
    y_test: np.ndarray,
    iso_test_scores: np.ndarray,
    iso_result: dict[str, Any],
    output_path: Path,
) -> Path:
    """Dedicated evaluation figure for unsupervised Isolation Forest."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Anomaly score distribution
    legit_scores = iso_test_scores[y_test == 0]
    fraud_scores = iso_test_scores[y_test == 1]
    sns.histplot(
        legit_scores, bins=50, stat="density", color="#2563EB", alpha=0.45,
        element="step", label="Legitimate (0)", ax=axes[0],
    )
    sns.histplot(
        fraud_scores, bins=35, stat="density", color="#DC2626", alpha=0.50,
        element="step", label="Fraudulent (1)", ax=axes[0],
    )
    axes[0].axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.2, label="Native threshold (0.0)")
    axes[0].set_title("Anomaly Score Distribution")
    axes[0].set_xlabel("Anomaly Score (-decision_function)")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8)

    # Panel 2: Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_test, iso_test_scores)
    pr_auc = iso_result["test_native"]["pr_auc"]
    axes[1].plot(rec, prec, color=COLORS["Isolation Forest"], linewidth=2.2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].axhline(float(np.mean(y_test)), color="#64748B", linestyle=":", label="No-skill baseline")
    axes[1].set_xlim(0.0, 1.01)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_title("Precision-Recall Curve (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    # Panel 3: Native contamination-threshold confusion matrix
    m = iso_result["test_native"]
    cm = m["confusion_matrix"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    labels = np.array(
        [
            [f"TN\n{cm['tn']:,}", f"FP\n{cm['fp']:,}"],
            [f"FN\n{cm['fn']:,}", f"TP\n{cm['tp']:,}"],
        ]
    )
    sns.heatmap(
        matrix, annot=labels, fmt="", cmap="Purples", cbar=False, square=True,
        linewidths=1.5, linecolor="#1E293B", annot_kws={"fontsize": 11, "fontweight": "bold"},
        xticklabels=["Pred Legit", "Pred Fraud"],
        yticklabels=["Actual Legit", "Actual Fraud"],
        ax=axes[2],
    )
    axes[2].set_title(
        f"Native Threshold Confusion Matrix\n"
        f"P={m['precision']:.3f} | R={m['recall']:.3f} | F1={m['f1']:.3f}"
    )

    fig.suptitle(
        "IntelliGuard — Isolation Forest (Unsupervised Anomaly Detection, Evaluated Separately)",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_threshold_tradeoff_best_model(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    winner: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot Precision, Recall, and F1 vs. decision threshold on validation set."""
    prec, rec, thr = precision_recall_curve(y_val, val_probs)
    p, r = prec[:-1], rec[:-1]
    denom = p + r
    f1 = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    selected_thr = winner["tuned_threshold"]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(thr, p, color="#059669", linewidth=2.0, label="Precision")
    ax.plot(thr, r, color="#D97706", linewidth=2.0, label="Recall")
    ax.plot(thr, f1, color="#DC2626", linewidth=2.4, label="F1-Score")
    ax.axvline(
        selected_thr,
        color="#0F172A",
        linestyle="--",
        linewidth=1.6,
        label=f"Selected Val-Tuned Threshold = {selected_thr:.4f}",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel("Decision Threshold (Probability)")
    ax.set_ylabel("Score (Validation Split)")
    ax.set_title(
        f"Validation Threshold Trade-off — Selected Winner: {winner['model_family']} ({winner['strategy']})"
    )
    ax.legend(loc="lower left")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_modeling_charts(
    y_val: np.ndarray,
    y_test: np.ndarray,
    results: list[dict[str, Any]],
    selection: dict[str, Any],
    probs_bundle: dict[str, dict[str, np.ndarray]],
    iso_result: dict[str, Any],
    iso_test_scores: np.ndarray,
    figures_dir: Path = Path("docs/modeling/figures"),
) -> list[Path]:
    """Generate and save all model evaluation charts."""
    _configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    winner = selection["winner"]
    winner_id = winner["run_id"]

    return [
        plot_pr_curves_comparison(
            y_test=y_test,
            test_probs_map=probs_bundle["test_probs"],
            iso_test_scores=iso_test_scores,
            iso_result=iso_result,
            best_per_family=selection["best_per_family"],
            output_path=figures_dir / "01_pr_curves_comparison.png",
        ),
        plot_model_metrics_comparison(
            results=results,
            output_path=figures_dir / "02_model_metrics_comparison.png",
        ),
        plot_confusion_matrices_supervised(
            best_per_family=selection["best_per_family"],
            output_path=figures_dir / "03_confusion_matrices_supervised.png",
        ),
        plot_isolation_forest_evaluation(
            y_test=y_test,
            iso_test_scores=iso_test_scores,
            iso_result=iso_result,
            output_path=figures_dir / "04_isolation_forest_evaluation.png",
        ),
        plot_threshold_tradeoff_best_model(
            y_val=y_val,
            val_probs=probs_bundle["val_probs"][winner_id],
            winner=winner,
            output_path=figures_dir / "05_threshold_tradeoff_best_model.png",
        ),
    ]
