"""Generate Markdown EDA report and JSON summary from statistical results."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def save_json_summary(analysis: dict[str, Any], output_path: Path) -> Path:
    """Persist structured EDA metrics as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(analysis, fh, indent=2)
    return output_path


def _format_stats_table(
    overall: dict[str, Any],
    legit: dict[str, Any],
    fraud: dict[str, Any],
) -> str:
    rows = [
        ("Count", f"{overall['count']:,}", f"{legit['count']:,}", f"{fraud['count']:,}"),
        ("Mean", f"{overall['mean']:,.4f}", f"{legit['mean']:,.4f}", f"{fraud['mean']:,.4f}"),
        ("Std Dev", f"{overall['std']:,.4f}", f"{legit['std']:,.4f}", f"{fraud['std']:,.4f}"),
        ("Min", f"{overall['min']:,.4f}", f"{legit['min']:,.4f}", f"{fraud['min']:,.4f}"),
        ("Q1 (25%)", f"{overall['q1_p25']:,.4f}", f"{legit['q1_p25']:,.4f}", f"{fraud['q1_p25']:,.4f}"),
        ("Median (50%)", f"{overall['median_p50']:,.4f}", f"{legit['median_p50']:,.4f}", f"{fraud['median_p50']:,.4f}"),
        ("Q3 (75%)", f"{overall['q3_p75']:,.4f}", f"{legit['q3_p75']:,.4f}", f"{fraud['q3_p75']:,.4f}"),
        ("95th Pct", f"{overall['p95']:,.4f}", f"{legit['p95']:,.4f}", f"{fraud['p95']:,.4f}"),
        ("99th Pct", f"{overall['p99']:,.4f}", f"{legit['p99']:,.4f}", f"{fraud['p99']:,.4f}"),
        ("Max", f"{overall['max']:,.4f}", f"{legit['max']:,.4f}", f"{fraud['max']:,.4f}"),
        ("IQR", f"{overall['iqr']:,.4f}", f"{legit['iqr']:,.4f}", f"{fraud['iqr']:,.4f}"),
        ("Skewness", f"{overall['skewness']}", f"{legit['skewness']}", f"{fraud['skewness']}"),
        ("IQR Outliers", f"{overall['iqr_outlier_count']:,} ({overall['iqr_outlier_pct']:.2f}%)",
         f"{legit['iqr_outlier_count']:,} ({legit['iqr_outlier_pct']:.2f}%)",
         f"{fraud['iqr_outlier_count']:,} ({fraud['iqr_outlier_pct']:.2f}%)"),
    ]
    lines = [
        "| Statistic | Overall | Legitimate (`Class=0`) | Fraudulent (`Class=1`) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, ov, lg, fr in rows:
        lines.append(f"| {label} | {ov} | {lg} | {fr} |")
    return "\n".join(lines)


def build_markdown_report(
    analysis: dict[str, Any],
    dataset_path: str,
    sha256_before: str,
    sha256_after: str,
) -> str:
    """Render a comprehensive, data-driven Markdown EDA report."""
    ov = analysis["overview"]
    mv = analysis["missing_values"]
    dp = analysis["duplicates"]
    im = analysis["class_imbalance"]
    am = analysis["amount_analysis"]
    tm = analysis["time_analysis"]
    cr = analysis["correlations_and_patterns"]

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    integrity_status = "UNCHANGED (verified)" if sha256_before == sha256_after else "MISMATCH"

    top_neg_rows = "\n".join(
        f"| `{row['feature']}` | `{row['pearson_r']:+.4f}` |"
        for row in cr["top_negative_class_correlations"][:8]
    )
    top_pos_rows = "\n".join(
        f"| `{row['feature']}` | `{row['pearson_r']:+.4f}` |"
        for row in cr["top_positive_class_correlations"][:8]
    )
    top_abs_rows = "\n".join(
        f"| `{row['feature']}` | `{row['pearson_r']:+.4f}` | `{row['spearman_rho']:+.4f}` |"
        for row in cr["top_absolute_class_correlations"][:10]
    )
    sep_rows = "\n".join(
        f"| `{row['feature']}` | {row['legit_mean']:+.4f} | {row['fraud_mean']:+.4f} | "
        f"{row['legit_median']:+.4f} | {row['fraud_median']:+.4f} | `{row['cohens_d']:+.4f}` |"
        for row in cr["class_separation_ranked"][:10]
    )
    bucket_rows = "\n".join(
        f"| `{b['bucket']}` | {b['total']:,} | {b['fraud']:,} | {b['fraud_rate_pct']:.4f}% |"
        for b in am["amount_buckets"]
    )
    day_rows = "\n".join(
        f"| {d['day']} | {d['total']:,} | {d['fraud']:,} | {d['fraud_rate_pct']:.4f}% |"
        for d in tm["day_comparison"]
    )
    strong_pair_rows = (
        "\n".join(
            f"| `{p['feature_a']}` | `{p['feature_b']}` | `{p['pearson_r']:+.4f}` |"
            for p in cr["strong_inter_feature_pairs"]
        )
        if cr["strong_inter_feature_pairs"]
        else "| None | — | No non-target feature pairs with |r| >= 0.25 |"
    )

    return f"""# IntelliGuard — Exploratory Data Analysis (EDA) Report

**Generated:** {generated_at}  
**Source Dataset:** `{dataset_path}` (read-only)  
**SHA-256 Integrity Check:** `{integrity_status}`  
**SHA-256 Hash:** `{sha256_before}`

> **Important Note on Anonymized Features:**  
> Columns `V1`–`V28` are anonymized numerical variables (no real-world names or definitions are provided in the dataset). All findings below treat them strictly as anonymous statistical features without assuming any domain meaning.

---

## 1. Executive Summary

- **Dataset size:** `{ov['row_count']:,}` transactions × `{ov['column_count']}` columns (`{ov['memory_mb']:.2f} MB` in memory).
- **Missing & infinite values:** `{mv['total_missing_cells']:,}` missing cells and `{mv['total_infinite_cells']:,}` infinite values across all columns.
- **Exact duplicate rows:** `{dp['redundant_duplicate_rows']:,}` redundant duplicates (`{dp['redundant_duplicate_pct']:.3f}%` of rows), including `{dp['redundant_by_class']['legitimate_0']['count']:,}` legitimate and `{dp['redundant_by_class']['fraud_1']['count']:,}` fraudulent copies.
- **Severe class imbalance:** `{im['legitimate_count']:,}` legitimate (`{im['legitimate_pct']:.4f}%`) vs. `{im['fraud_count']:,}` fraudulent (`{im['fraud_pct']:.4f}%`) — approximately **{im['imbalance_ratio_legit_to_fraud']:,.1f} : 1**.
- **Naive accuracy trap:** Always predicting *Legitimate* would achieve **{im['naive_majority_accuracy_pct']:.4f}%** accuracy while catching **0%** of fraud.
- **Strongest linear signals:** Highest magnitude correlations with `Class` occur among anonymized components (`{cr['top_6_anonymized_features_by_abs_corr'][0]}`, `{cr['top_6_anonymized_features_by_abs_corr'][1]}`, `{cr['top_6_anonymized_features_by_abs_corr'][2]}`, etc.), while `Amount` and `Time` exhibit very weak raw linear correlation with `Class`.

---

## 2. Dataset Overview & Schema

| Property | Value |
| --- | --- |
| Rows | {ov['row_count']:,} |
| Columns | {ov['column_count']} |
| Anonymized Features (`V1`–`V28`) | {ov['anonymized_feature_count']} |
| Non-anonymized Columns | `Time`, `Amount`, `Class` |
| Data Types | `{ov['dtype_counts']}` |
| Memory Footprint | {ov['memory_mb']:.2f} MB |

---

## 3. Data Quality: Missing Values & Duplicates

- **Missing (`NaN`) cells:** `{mv['total_missing_cells']:,}` (columns affected: `{len(mv['columns_with_missing'])}`).
- **Infinite cells:** `{mv['total_infinite_cells']:,}` (columns affected: `{len(mv['columns_with_infinite'])}`).
- **Redundant exact duplicate rows (`keep='first'`):** `{dp['redundant_duplicate_rows']:,}` (`{dp['redundant_duplicate_pct']:.3f}%`).
- **Total rows participating in duplicate groups (`keep=False`):** `{dp['rows_in_duplicate_groups']:,}`.
- **Unique rows if exact duplicates are removed:** `{dp['unique_row_count']:,}`.
- **Feature-only duplicates (`V1`–`V28`, `Time`, `Amount`):** `{dp['feature_only_duplicate_rows']:,}` (conflicting-label groups: `{dp['conflicting_label_feature_groups']:,}`).

| Class | Redundant Duplicate Rows | % of Class |
| --- | ---: | ---: |
| Legitimate (`Class=0`) | {dp['redundant_by_class']['legitimate_0']['count']:,} | {dp['redundant_by_class']['legitimate_0']['pct_of_class']:.4f}% |
| Fraudulent (`Class=1`) | {dp['redundant_by_class']['fraud_1']['count']:,} | {dp['redundant_by_class']['fraud_1']['pct_of_class']:.4f}% |

> **Modeling note:** The raw CSV is never modified. During downstream ML preprocessing, exact duplicate rows should be explicitly evaluated and deduplicated **before** train/validation/test splitting so identical transactions do not leak across splits and inflate evaluation metrics.

![Data Quality & Duplicate Summary](figures/02_data_quality_summary.png)

---

## 4. Class Imbalance Analysis

| Class | Count | Share (%) |
| --- | ---: | ---: |
| Legitimate (`Class=0`) | {im['legitimate_count']:,} | {im['legitimate_pct']:.4f}% |
| Fraudulent (`Class=1`) | {im['fraud_count']:,} | {im['fraud_pct']:.4f}% |
| **Total** | **{im['total_transactions']:,}** | **100.0000%** |

- **Imbalance ratio (Legitimate : Fraudulent):** `{im['imbalance_ratio_legit_to_fraud']:,.2f} : 1`
- **Metric guidance:** Standard accuracy is misleading here. Downstream modeling should prioritize **PR-AUC (Average Precision)**, **Recall**, **Precision**, **F1-score**, and threshold-tuned business cost metrics alongside ROC-AUC.

![Class Imbalance](figures/01_class_imbalance.png)

---

## 5. Transaction `Amount` Analysis

{_format_stats_table(am['overall'], am['legitimate'], am['fraud'])}

- **Total monetary volume:** `{am['total_volume']:,.2f}` (Legitimate: `{am['legitimate_volume']:,.2f}` | Fraudulent: `{am['fraud_volume']:,.2f}` — `{am['fraud_volume_share_pct']:.4f}%` of total value).
- **Zero-amount transactions:** `{am['zero_amount_counts']['overall']:,}` overall — `{am['zero_amount_counts']['legitimate']:,}` legitimate (`{am['zero_amount_counts']['legit_zero_pct']:.4f}%` of legit) vs. `{am['zero_amount_counts']['fraud']:,}` fraudulent (`{am['zero_amount_counts']['fraud_zero_pct']:.4f}%` of fraud).
- **Distribution shape:** `Amount` is strongly right-skewed for both classes; median fraud amount (`{am['fraud']['median_p50']:,.2f}`) is **lower** than median legitimate amount (`{am['legitimate']['median_p50']:,.2f}`), while mean fraud amount (`{am['fraud']['mean']:,.2f}`) is **higher** than mean legitimate amount (`{am['legitimate']['mean']:,.2f}`), reflecting a heavier upper tail inside the fraud subset (`Q3 = {am['fraud']['q3_p75']:,.2f}` vs. `{am['legitimate']['q3_p75']:,.2f}`).
- **Note on units:** The dataset does not specify currency; values are reported in raw dataset units.

### Fraud Rate by `Amount` Bucket

| Amount Bucket | Total Txns | Fraud Txns | Fraud Rate (%) |
| --- | ---: | ---: | ---: |
{bucket_rows}

![Amount Distributions](figures/03_amount_distribution.png)

---

## 6. Temporal (`Time`) Analysis

- **Time range:** `{tm['min_seconds']:,.0f}` s to `{tm['max_seconds']:,.0f}` s (`{tm['span_hours']:.2f}` hours elapsed).
- **Lowest transaction volume hour (relative 24h cycle):** Hour `{tm['lowest_volume_hour']['hour']:02d}` (`{tm['lowest_volume_hour']['total']:,}` txns, `{tm['lowest_volume_hour']['fraud_count']:,}` fraud, fraud rate `{tm['lowest_volume_hour']['fraud_rate_pct']:.4f}%`).
- **Highest transaction volume hour:** Hour `{tm['highest_volume_hour']['hour']:02d}` (`{tm['highest_volume_hour']['total']:,}` txns, `{tm['highest_volume_hour']['fraud_count']:,}` fraud, fraud rate `{tm['highest_volume_hour']['fraud_rate_pct']:.4f}%`).
- **Peak fraud-rate hour:** Hour `{tm['peak_fraud_rate_hour']['hour']:02d}` (`{tm['peak_fraud_rate_hour']['fraud_rate_pct']:.4f}%`, `{tm['peak_fraud_rate_hour']['fraud_count']:,}` of `{tm['peak_fraud_rate_hour']['total']:,}` txns).
- **Peak fraud-count hour:** Hour `{tm['peak_fraud_count_hour']['hour']:02d}` (`{tm['peak_fraud_count_hour']['fraud_count']:,}` fraud txns out of `{tm['peak_fraud_count_hour']['total']:,}`).
- **Caveat:** `Time` records seconds elapsed since the first transaction in the dataset, not an absolute wall-clock timestamp or timezone.

### Day 1 vs. Day 2 Comparison

| Window | Total Txns | Fraud Txns | Fraud Rate (%) |
| --- | ---: | ---: | ---: |
{day_rows}

![Temporal Patterns](figures/04_time_distribution.png)

![Amount vs Time and Buckets](figures/08_amount_vs_time_and_buckets.png)

---

## 7. Correlations & Statistical Patterns

### 7.1 Strongest Correlations with `Class` (Top 10 by |Pearson r|)

| Feature | Pearson `r` | Spearman `ρ` |
| --- | ---: | ---: |
{top_abs_rows}

### 7.2 Strongest Negative vs. Positive Linear Correlations with `Class`

| Top Negative Feature | Pearson `r` |
| --- | ---: |
{top_neg_rows}

| Top Positive Feature | Pearson `r` |
| --- | ---: |
{top_pos_rows}

![Pearson Correlation with Class](figures/05_correlation_with_class.png)

### 7.3 Inter-Feature Relationships & Orthogonality

- **Max absolute Pearson correlation among `V1`–`V28`:** `{cr['max_abs_correlation_among_anonymized_features']:.6f}` (confirming `V1`–`V28` are practically orthogonal/uncorrelated overall).
- **Non-target feature pairs with `|r| >= 0.25`:**

| Feature A | Feature B | Pearson `r` |
| --- | --- | ---: |
{strong_pair_rows}

![Correlation Heatmaps](figures/06_correlation_heatmap.png)

### 7.4 Top 10 Features Ranked by Standardized Mean Shift (`|Cohen's d|`)

| Feature | Legit Mean | Fraud Mean | Legit Median | Fraud Median | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: | ---: |
{sep_rows}

![Top 6 Anonymized Features Distributions](figures/07_top_anonymized_features.png)

---

## 8. Key Observations & Recommendations for Downstream Modeling

1. **Preserve Read-Only Raw Data:** Keep `data/raw/creditcard.csv` immutable and perform all cleaning/transforms inside the preprocessing pipeline (`src/data_processing/`).
2. **Handle Duplicates Before Splitting:** Decide explicitly whether to drop the `{dp['redundant_duplicate_rows']:,}` redundant exact duplicates before splitting into train/validation/test sets to avoid leakage.
3. **Use Imbalance-Aware Validation & Metrics:** Apply stratified or chronological splitting (test both!) and optimize for **PR-AUC (Average Precision)**, **Recall**, **Precision**, and **F1** rather than accuracy.
4. **Scale `Amount` & Transform `Time`:** Unlike `V1`–`V28`, raw `Amount` is heavily skewed and `Time` spans 0–~48h; evaluate `log1p(Amount)`, `RobustScaler`, and cyclical hour encoding (`sin`/`cos` of relative 24h cycle) fitted strictly on training data.
5. **Handle Anonymized Features Responsibly:** Treat `V1`–`V28` purely as numerical statistical inputs during modeling and SHAP explainability (e.g., report *"Anonymized component V14 pushed risk upward"* rather than fabricating real-world feature meanings).
6. **Leverage Tree-Based Non-Linearity:** Because fraud patterns also appear in zero-amount/low-amount transactions and low-volume hours with subtle interactions, benchmark Logistic Regression & Random Forest against XGBoost with `scale_pos_weight` and threshold tuning.
"""


def save_markdown_report(
    analysis: dict[str, Any],
    output_path: Path,
    dataset_path: str,
    sha256_before: str,
    sha256_after: str,
) -> Path:
    """Write the rendered EDA Markdown report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = build_markdown_report(
        analysis=analysis,
        dataset_path=dataset_path,
        sha256_before=sha256_before,
        sha256_after=sha256_after,
    )
    output_path.write_text(content, encoding="utf-8")
    return output_path
