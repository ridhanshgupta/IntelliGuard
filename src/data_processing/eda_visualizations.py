"""Matplotlib and Seaborn visualizations for IntelliGuard EDA.

All figures are rendered cleanly with the non-interactive ``Agg`` backend and
saved to disk without altering the source dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

LEGIT_COLOR = "#2563EB"  # Professional blue
FRAUD_COLOR = "#DC2626"  # Alert crimson
NEUTRAL_COLOR = "#475569"
ACCENT_COLOR = "#0F766E"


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


def plot_class_imbalance(
    analysis: dict[str, Any], output_path: Path
) -> Path:
    """Plot legitimate vs. fraudulent counts on linear and logarithmic scales."""
    imbalance = analysis["class_imbalance"]
    labels = ["Legitimate (0)", "Fraudulent (1)"]
    counts = [imbalance["legitimate_count"], imbalance["fraud_count"]]
    pcts = [imbalance["legitimate_pct"], imbalance["fraud_pct"]]
    colors = [LEGIT_COLOR, FRAUD_COLOR]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for idx, (ax, scale, title) in enumerate(
        zip(
            axes,
            ["linear", "log"],
            ["Transaction Counts (Linear Scale)", "Transaction Counts (Log Scale)"],
        )
    ):
        bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="#1E293B")
        ax.set_yscale(scale)
        ax.set_title(title)
        ax.set_ylabel("Number of Transactions" + (" (log)" if scale == "log" else ""))
        for bar, count, pct in zip(bars, counts, pcts):
            offset = count * (0.02 if scale == "linear" else 0.18)
            y_pos = count + offset if count > 0 else 1
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{count:,}\n({pct:.3f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0F172A",
            )
        if scale == "linear":
            ax.set_ylim(0, max(counts) * 1.18)
        else:
            ax.set_ylim(1, max(counts) * 4.5)

    ratio = imbalance["imbalance_ratio_legit_to_fraud"]
    fig.suptitle(
        f"IntelliGuard EDA — Severe Class Imbalance (Ratio ≈ {ratio:,.1f} : 1)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_data_quality_summary(
    analysis: dict[str, Any], output_path: Path
) -> Path:
    """Visualize missing values check and duplicate row breakdown by class."""
    dups = analysis["duplicates"]
    missing = analysis["missing_values"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left panel: Redundant duplicate rows by class
    labels = ["Legitimate (0)", "Fraudulent (1)"]
    dup_counts = [
        dups["redundant_by_class"]["legitimate_0"]["count"],
        dups["redundant_by_class"]["fraud_1"]["count"],
    ]
    dup_pcts = [
        dups["redundant_by_class"]["legitimate_0"]["pct_of_class"],
        dups["redundant_by_class"]["fraud_1"]["pct_of_class"],
    ]
    bars = axes[0].bar(
        labels, dup_counts, color=[LEGIT_COLOR, FRAUD_COLOR], width=0.5, edgecolor="#1E293B"
    )
    axes[0].set_title("Exact Duplicate Rows (Redundant Copies)")
    axes[0].set_ylabel("Redundant Duplicate Rows")
    axes[0].set_ylim(0, max(dup_counts + [1]) * 1.25)
    for bar, count, pct in zip(bars, dup_counts, dup_pcts):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            count + max(dup_counts + [1]) * 0.03,
            f"{count:,}\n({pct:.2f}% of class)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    # Right panel: Compact data integrity checklist graphic
    axes[1].axis("off")
    axes[1].set_title("Dataset Integrity Summary")
    total_rows = analysis["overview"]["row_count"]
    summary_lines = [
        f"Total Rows:                  {total_rows:,}",
        f"Total Columns:               {analysis['overview']['column_count']}",
        f"Missing (NaN) Cells:         {missing['total_missing_cells']:,}",
        f"Infinite Numeric Cells:      {missing['total_infinite_cells']:,}",
        f"Redundant Exact Duplicates:  {dups['redundant_duplicate_rows']:,} "
        f"({dups['redundant_duplicate_pct']:.3f}%)",
        f"Unique Rows Remaining:       {dups['unique_row_count']:,}",
        f"Conflicting-Label Feature    ",
        f"  Duplicate Groups:          {dups['conflicting_label_feature_groups']:,}",
    ]
    box_text = "\n".join(summary_lines)
    axes[1].text(
        0.06,
        0.5,
        box_text,
        va="center",
        ha="left",
        family="monospace",
        fontsize=10.5,
        color="#0F172A",
        bbox={
            "boxstyle": "round,pad=0.9",
            "facecolor": "#F1F5F9",
            "edgecolor": "#CBD5E1",
            "linewidth": 1.2,
        },
        transform=axes[1].transAxes,
    )

    fig.suptitle(
        "IntelliGuard EDA — Data Quality & Duplicate Audit",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_amount_distribution(
    df: pd.DataFrame, output_path: Path, target_col: str = "Class"
) -> Path:
    """Plot log-scaled Amount density, zoomed boxplot, and ECDF by class."""
    legit_amt = df.loc[df[target_col] == 0, "Amount"]
    fraud_amt = df.loc[df[target_col] == 1, "Amount"]
    p99_display = float(df["Amount"].quantile(0.99))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))

    # Panel 1: log1p(Amount) density overlay
    sns.histplot(
        np.log1p(legit_amt),
        bins=50,
        stat="density",
        color=LEGIT_COLOR,
        alpha=0.45,
        label="Legitimate (0)",
        ax=axes[0],
        element="step",
    )
    sns.histplot(
        np.log1p(fraud_amt),
        bins=40,
        stat="density",
        color=FRAUD_COLOR,
        alpha=0.50,
        label="Fraudulent (1)",
        ax=axes[0],
        element="step",
    )
    axes[0].set_title("log(1 + Amount) Distribution")
    axes[0].set_xlabel("log1p(Amount)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    # Panel 2: Boxplot zoomed to 99th percentile for readability
    plot_df = df[[target_col, "Amount"]].copy()
    plot_df["ClassLabel"] = plot_df[target_col].map(
        {0: "Legitimate (0)", 1: "Fraudulent (1)"}
    )
    sns.boxplot(
        data=plot_df,
        x="ClassLabel",
        y="Amount",
        hue="ClassLabel",
        palette={"Legitimate (0)": LEGIT_COLOR, "Fraudulent (1)": FRAUD_COLOR},
        showfliers=False,
        legend=False,
        width=0.5,
        ax=axes[1],
    )
    axes[1].set_ylim(-10, min(p99_display * 0.65, 650))
    axes[1].set_title("Transaction Amount Boxplot\n(Outliers hidden for scale clarity)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Amount")

    # Panel 3: ECDF on log1p(Amount)
    sns.ecdfplot(
        np.log1p(legit_amt),
        color=LEGIT_COLOR,
        linewidth=2.2,
        label="Legitimate (0)",
        ax=axes[2],
    )
    sns.ecdfplot(
        np.log1p(fraud_amt),
        color=FRAUD_COLOR,
        linewidth=2.2,
        label="Fraudulent (1)",
        ax=axes[2],
    )
    axes[2].set_title("Cumulative Distribution (ECDF)")
    axes[2].set_xlabel("log1p(Amount)")
    axes[2].set_ylabel("Cumulative Proportion")
    axes[2].legend()

    fig.suptitle(
        "IntelliGuard EDA — Transaction Amount Distributions",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_time_distribution(
    df: pd.DataFrame,
    analysis: dict[str, Any],
    output_path: Path,
    target_col: str = "Class",
) -> Path:
    """Plot elapsed Time density and 24-hour cycle volume vs. fraud rate."""
    legit_hours = df.loc[df[target_col] == 0, "Time"] / 3600.0
    fraud_hours = df.loc[df[target_col] == 1, "Time"] / 3600.0
    hourly = pd.DataFrame(analysis["time_analysis"]["hourly_breakdown"])

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))

    # Panel 1: Elapsed hours density across ~48h window
    sns.histplot(
        legit_hours,
        bins=48,
        stat="density",
        color=LEGIT_COLOR,
        alpha=0.45,
        label="Legitimate (0)",
        ax=axes[0],
        element="step",
    )
    sns.histplot(
        fraud_hours,
        bins=48,
        stat="density",
        color=FRAUD_COLOR,
        alpha=0.50,
        label="Fraudulent (1)",
        ax=axes[0],
        element="step",
    )
    axes[0].axvline(24, color=NEUTRAL_COLOR, linestyle="--", linewidth=1.2, label="24h mark")
    axes[0].set_title("Elapsed Time Density (~48-Hour Window)")
    axes[0].set_xlabel("Elapsed Time (Hours from First Transaction)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    # Panel 2: Hourly transaction volume (bars) vs. fraud rate (line)
    ax_vol = axes[1]
    ax_vol.bar(
        hourly["hour_of_day"],
        hourly["total"],
        color="#93C5FD",
        edgecolor="#2563EB",
        alpha=0.85,
        label="Total Transactions",
    )
    ax_vol.set_xlabel("Relative Hour of Day (Time / 3600 mod 24)")
    ax_vol.set_ylabel("Total Transaction Volume", color=LEGIT_COLOR)
    ax_vol.set_xticks(range(0, 24, 2))
    ax_vol.tick_params(axis="y", labelcolor=LEGIT_COLOR)
    ax_vol.set_title("24-Hour Cycle: Volume vs. Fraud Rate")

    ax_rate = ax_vol.twinx()
    ax_rate.plot(
        hourly["hour_of_day"],
        hourly["fraud_rate_pct"],
        color=FRAUD_COLOR,
        marker="o",
        linewidth=2.2,
        markersize=5,
        label="Fraud Rate (%)",
    )
    ax_rate.set_ylabel("Fraud Rate (%)", color=FRAUD_COLOR)
    ax_rate.tick_params(axis="y", labelcolor=FRAUD_COLOR)
    ax_rate.grid(False)

    lines_1, labels_1 = ax_vol.get_legend_handles_labels()
    lines_2, labels_2 = ax_rate.get_legend_handles_labels()
    ax_vol.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")

    fig.suptitle(
        "IntelliGuard EDA — Temporal Transaction Patterns",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_correlation_with_class(
    analysis: dict[str, Any], output_path: Path
) -> Path:
    """Horizontal bar chart of Pearson correlation of every feature with Class."""
    corr_dict = analysis["correlations_and_patterns"]["pearson_with_class"]
    corr_series = pd.Series(corr_dict).sort_values()

    colors = [FRAUD_COLOR if val > 0 else LEGIT_COLOR for val in corr_series.values]

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    ax.barh(corr_series.index, corr_series.values, color=colors, edgecolor="#1E293B", height=0.72)
    ax.axvline(0, color="#0F172A", linewidth=1.0)
    ax.set_title(
        "Pearson Correlation with Fraud Label (Class)\n"
        "(V1–V28 are anonymized features; no real-world meaning assumed)"
    )
    ax.set_xlabel("Pearson Correlation Coefficient (r)")
    ax.set_ylabel("Feature")

    pad = 0.008
    for i, (feat, val) in enumerate(corr_series.items()):
        ha = "left" if val >= 0 else "right"
        x_pos = val + pad if val >= 0 else val - pad
        ax.text(x_pos, i, f"{val:+.3f}", va="center", ha=ha, fontsize=7.5, color="#1E293B")

    xlim = max(abs(corr_series.min()), abs(corr_series.max())) * 1.24
    ax.set_xlim(-xlim, xlim)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    analysis: dict[str, Any],
    output_path: Path,
    target_col: str = "Class",
) -> Path:
    """Save a two-panel figure: full correlation matrix & top-feature zoom."""
    top_abs = [
        item["feature"]
        for item in analysis["correlations_and_patterns"][
            "top_absolute_class_correlations"
        ]
    ]
    focus_cols = [*top_abs, "Amount", "Time", target_col]
    # Deduplicate while preserving order
    focus_cols = list(dict.fromkeys(focus_cols))
    focus_corr = corr_matrix.loc[focus_cols, focus_cols]

    fig, axes = plt.subplots(
        1, 2, figsize=(18, 7.6), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0,
        vmin=-0.6,
        vmax=0.6,
        square=True,
        cbar_kws={"shrink": 0.72, "label": "Pearson r"},
        xticklabels=True,
        yticklabels=True,
        ax=axes[0],
    )
    axes[0].set_title("Full Correlation Matrix (All 31 Columns)")
    axes[0].tick_params(axis="both", labelsize=7)

    sns.heatmap(
        focus_corr,
        cmap="coolwarm",
        center=0,
        vmin=-0.6,
        vmax=0.6,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        square=True,
        cbar_kws={"shrink": 0.72, "label": "Pearson r"},
        ax=axes[1],
    )
    axes[1].set_title("Zoomed Matrix: Top Correlated Features, Amount, Time & Class")
    axes[1].tick_params(axis="both", labelsize=8.5)

    fig.suptitle(
        "IntelliGuard EDA — Feature Correlation Heatmaps (Anonymized V1–V28)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_top_anonymized_features(
    df: pd.DataFrame,
    analysis: dict[str, Any],
    output_path: Path,
    target_col: str = "Class",
) -> Path:
    """Plot KDE distributions for the top 6 anonymized features by |r| with Class."""
    top_features = analysis["correlations_and_patterns"][
        "top_6_anonymized_features_by_abs_corr"
    ]
    corr_map = analysis["correlations_and_patterns"]["pearson_with_class"]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    axes_flat = axes.ravel()

    legit_df = df.loc[df[target_col] == 0]
    fraud_df = df.loc[df[target_col] == 1]

    for ax, feat in zip(axes_flat, top_features):
        # Clip plot x-limits strictly to 0.5–99.5% of combined distribution for visibility
        low_q, high_q = df[feat].quantile([0.005, 0.995]).tolist()
        # Ensure fraud extremes remain partially visible if shifted strongly
        f_low, f_high = fraud_df[feat].quantile([0.05, 0.95]).tolist()
        x_min = min(low_q, f_low)
        x_max = max(high_q, f_high)

        sns.kdeplot(
            legit_df[feat],
            color=LEGIT_COLOR,
            fill=True,
            alpha=0.28,
            linewidth=2.0,
            label="Legitimate (0)",
            ax=ax,
            warn_singular=False,
        )
        sns.kdeplot(
            fraud_df[feat],
            color=FRAUD_COLOR,
            fill=True,
            alpha=0.32,
            linewidth=2.0,
            label="Fraudulent (1)",
            ax=ax,
            warn_singular=False,
        )
        ax.set_xlim(x_min, x_max)
        ax.set_title(f"Anonymized {feat} (r = {corr_map[feat]:+.3f})")
        ax.set_xlabel(f"{feat} (anonymized component)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    fig.suptitle(
        "IntelliGuard EDA — Top 6 Anonymized Features by Correlation with Class",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_amount_vs_time_and_buckets(
    df: pd.DataFrame,
    analysis: dict[str, Any],
    output_path: Path,
    target_col: str = "Class",
) -> Path:
    """Plot Amount vs Time hexbin/overlay and fraud rate across Amount buckets."""
    buckets = pd.DataFrame(analysis["amount_analysis"]["amount_buckets"])

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # Panel 1: Legitimate hexbin density + all Fraud transactions overlaid
    legit = df.loc[df[target_col] == 0]
    fraud = df.loc[df[target_col] == 1]

    hb = axes[0].hexbin(
        legit["Time"] / 3600.0,
        np.log1p(legit["Amount"]),
        gridsize=45,
        cmap="Blues",
        mincnt=1,
        bins="log",
    )
    cbar = fig.colorbar(hb, ax=axes[0], shrink=0.85)
    cbar.set_label("Legitimate Txn Count (log10)")

    axes[0].scatter(
        fraud["Time"] / 3600.0,
        np.log1p(fraud["Amount"]),
        color=FRAUD_COLOR,
        s=14,
        alpha=0.78,
        edgecolors="white",
        linewidths=0.3,
        label=f"Fraudulent ({len(fraud):,} txns)",
    )
    axes[0].set_title("Elapsed Time vs. log1p(Amount)")
    axes[0].set_xlabel("Elapsed Time (Hours)")
    axes[0].set_ylabel("log1p(Amount)")
    axes[0].legend(loc="upper right")

    # Panel 2: Fraud rate by Amount bucket
    bars = axes[1].bar(
        buckets["bucket"],
        buckets["fraud_rate_pct"],
        color=ACCENT_COLOR,
        edgecolor="#1E293B",
        width=0.68,
    )
    axes[1].set_title("Fraud Rate (%) by Transaction Amount Bucket")
    axes[1].set_xlabel("Amount Bucket")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].tick_params(axis="x", rotation=30)
    y_max = max(buckets["fraud_rate_pct"].max(), 0.1) * 1.25
    axes[1].set_ylim(0, y_max)
    for bar, (_, row) in zip(bars, buckets.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + y_max * 0.02,
            f"{row['fraud_rate_pct']:.2f}%\n(n={int(row['fraud'])})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )

    fig.suptitle(
        "IntelliGuard EDA — Amount & Time Interaction Patterns",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_visualizations(
    df: pd.DataFrame,
    analysis: dict[str, Any],
    corr_matrix: pd.DataFrame,
    figures_dir: str | Path,
    target_col: str = "Class",
) -> list[Path]:
    """Generate and save all EDA charts, returning list of saved file paths."""
    _configure_style()
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths = [
        plot_class_imbalance(analysis, out_dir / "01_class_imbalance.png"),
        plot_data_quality_summary(analysis, out_dir / "02_data_quality_summary.png"),
        plot_amount_distribution(
            df, out_dir / "03_amount_distribution.png", target_col=target_col
        ),
        plot_time_distribution(
            df, analysis, out_dir / "04_time_distribution.png", target_col=target_col
        ),
        plot_correlation_with_class(
            analysis, out_dir / "05_correlation_with_class.png"
        ),
        plot_correlation_heatmap(
            corr_matrix,
            analysis,
            out_dir / "06_correlation_heatmap.png",
            target_col=target_col,
        ),
        plot_top_anonymized_features(
            df,
            analysis,
            out_dir / "07_top_anonymized_features.png",
            target_col=target_col,
        ),
        plot_amount_vs_time_and_buckets(
            df,
            analysis,
            out_dir / "08_amount_vs_time_and_buckets.png",
            target_col=target_col,
        ),
    ]
    return saved_paths
