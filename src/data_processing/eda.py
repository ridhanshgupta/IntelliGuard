"""Statistical Exploratory Data Analysis (EDA) for payment fraud data.

This module performs pure read-only statistical analysis on a copy of the loaded
DataFrame and never modifies the underlying dataset on disk or in place.

Note on anonymized features
---------------------------
Features ``V1`` through ``V28`` are anonymized numerical components. This
module analyzes their statistical properties strictly as anonymous variables
without assuming any real-world semantic meanings.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

ANONYMIZED_FEATURES: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))


def _safe_float(value: Any) -> float | None:
    """Convert numeric scalar to a JSON-safe Python float."""
    if value is None or pd.isna(value):
        return None
    val = float(value)
    if not np.isfinite(val):
        return None
    return val


def analyze_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize basic dataset shape, memory usage, and column dtypes."""
    memory_bytes = int(df.memory_usage(deep=True).sum())
    dtype_counts = df.dtypes.astype(str).value_counts().to_dict()
    column_dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return {
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "memory_mb": round(memory_bytes / (1024 ** 2), 2),
        "dtype_counts": {str(k): int(v) for k, v in dtype_counts.items()},
        "column_dtypes": column_dtypes,
        "columns": list(df.columns),
        "anonymized_feature_count": sum(
            1 for col in df.columns if col in ANONYMIZED_FEATURES
        ),
    }


def analyze_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """Check missing (NaN/null) and infinite values per column."""
    missing_counts = df.isna().sum()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_counts = {
        col: int(np.isinf(df[col].to_numpy(dtype=float, na_value=0.0)).sum())
        for col in numeric_cols
    }
    total_missing = int(missing_counts.sum())
    total_inf = int(sum(inf_counts.values()))
    n_rows = len(df)
    per_column = {
        col: {
            "missing_count": int(missing_counts[col]),
            "missing_pct": round(float(missing_counts[col]) / n_rows * 100.0, 6)
            if n_rows
            else 0.0,
            "infinite_count": int(inf_counts.get(col, 0)),
        }
        for col in df.columns
    }
    return {
        "total_missing_cells": total_missing,
        "columns_with_missing": [
            col for col, info in per_column.items() if info["missing_count"] > 0
        ],
        "total_infinite_cells": total_inf,
        "columns_with_infinite": [
            col for col, info in per_column.items() if info["infinite_count"] > 0
        ],
        "per_column": per_column,
    }


def analyze_duplicates(
    df: pd.DataFrame, target_col: str = "Class"
) -> dict[str, Any]:
    """Analyze exact duplicate rows overall and broken down by class."""
    dup_mask_subsequent = df.duplicated(keep="first")
    dup_mask_all = df.duplicated(keep=False)

    total_rows = len(df)
    redundant_count = int(dup_mask_subsequent.sum())
    involved_count = int(dup_mask_all.sum())
    unique_rows_count = int(total_rows - redundant_count)

    by_class_redundant = (
        df.loc[dup_mask_subsequent, target_col]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )
    by_class_total = (
        df[target_col].value_counts().reindex([0, 1], fill_value=0)
    )

    feature_cols = [c for c in df.columns if c != target_col]
    feature_dup_count = int(df.duplicated(subset=feature_cols, keep="first").sum())
    conflicting_label_groups = int(
        (
            df.loc[df.duplicated(subset=feature_cols, keep=False)]
            .groupby(feature_cols, sort=False)[target_col]
            .nunique()
            > 1
        ).sum()
        if feature_dup_count > 0
        else 0
    )

    return {
        "redundant_duplicate_rows": redundant_count,
        "redundant_duplicate_pct": round(redundant_count / total_rows * 100.0, 4)
        if total_rows
        else 0.0,
        "rows_in_duplicate_groups": involved_count,
        "unique_row_count": unique_rows_count,
        "redundant_by_class": {
            "legitimate_0": {
                "count": int(by_class_redundant[0]),
                "pct_of_class": round(
                    float(by_class_redundant[0]) / float(by_class_total[0]) * 100.0, 4
                )
                if by_class_total[0]
                else 0.0,
            },
            "fraud_1": {
                "count": int(by_class_redundant[1]),
                "pct_of_class": round(
                    float(by_class_redundant[1]) / float(by_class_total[1]) * 100.0, 4
                )
                if by_class_total[1]
                else 0.0,
            },
        },
        "feature_only_duplicate_rows": feature_dup_count,
        "conflicting_label_feature_groups": conflicting_label_groups,
    }


def analyze_class_imbalance(
    df: pd.DataFrame, target_col: str = "Class"
) -> dict[str, Any]:
    """Compute target class counts, percentages, and imbalance ratio."""
    counts = df[target_col].value_counts().sort_index()
    unique_values = [int(v) for v in counts.index.tolist()]
    legit_count = int(counts.get(0, 0))
    fraud_count = int(counts.get(1, 0))
    total = legit_count + fraud_count
    imbalance_ratio = float(legit_count / fraud_count) if fraud_count > 0 else None

    return {
        "unique_target_values": unique_values,
        "total_transactions": int(total),
        "legitimate_count": legit_count,
        "legitimate_pct": round(legit_count / total * 100.0, 4) if total else 0.0,
        "fraud_count": fraud_count,
        "fraud_pct": round(fraud_count / total * 100.0, 4) if total else 0.0,
        "imbalance_ratio_legit_to_fraud": round(imbalance_ratio, 2)
        if imbalance_ratio is not None
        else None,
        "naive_majority_accuracy_pct": round(
            max(legit_count, fraud_count) / total * 100.0, 4
        )
        if total
        else 0.0,
    }


def _summarize_series(series: pd.Series) -> dict[str, Any]:
    """Compute comprehensive descriptive statistics for a numeric Series."""
    q01, q05, q25, q50, q75, q95, q99 = series.quantile(
        [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ).tolist()
    iqr = q75 - q25
    upper_fence = q75 + 1.5 * iqr
    lower_fence = q25 - 1.5 * iqr
    outlier_count = int(((series < lower_fence) | (series > upper_fence)).sum())
    return {
        "count": int(series.count()),
        "mean": round(float(series.mean()), 4),
        "std": round(float(series.std()), 4),
        "min": round(float(series.min()), 4),
        "p01": round(float(q01), 4),
        "p05": round(float(q05), 4),
        "q1_p25": round(float(q25), 4),
        "median_p50": round(float(q50), 4),
        "q3_p75": round(float(q75), 4),
        "p95": round(float(q95), 4),
        "p99": round(float(q99), 4),
        "max": round(float(series.max()), 4),
        "iqr": round(float(iqr), 4),
        "skewness": _safe_float(round(float(series.skew()), 4)),
        "kurtosis": _safe_float(round(float(series.kurt()), 4)),
        "iqr_upper_fence": round(float(upper_fence), 4),
        "iqr_outlier_count": outlier_count,
        "iqr_outlier_pct": round(outlier_count / len(series) * 100.0, 4)
        if len(series)
        else 0.0,
    }


def analyze_amount(
    df: pd.DataFrame, target_col: str = "Class"
) -> dict[str, Any]:
    """Analyze transaction Amount distributions overall and by class."""
    overall = df["Amount"]
    legit = df.loc[df[target_col] == 0, "Amount"]
    fraud = df.loc[df[target_col] == 1, "Amount"]

    bins = [-0.01, 0.0, 1.0, 10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, np.inf]
    labels = [
        "0.00",
        "(0, 1]",
        "(1, 10]",
        "(10, 50]",
        "(50, 100]",
        "(100, 250]",
        "(250, 500]",
        "(500, 1000]",
        ">1000",
    ]
    binned = pd.cut(df["Amount"], bins=bins, labels=labels)
    bucket_df = (
        df.assign(_amount_bucket=binned)
        .groupby("_amount_bucket", observed=False)[target_col]
        .agg(total="count", fraud="sum")
    )
    bucket_df["fraud_rate_pct"] = np.where(
        bucket_df["total"] > 0,
        bucket_df["fraud"] / bucket_df["total"] * 100.0,
        0.0,
    )

    bucket_records = [
        {
            "bucket": str(label),
            "total": int(row["total"]),
            "fraud": int(row["fraud"]),
            "fraud_rate_pct": round(float(row["fraud_rate_pct"]), 4),
        }
        for label, row in bucket_df.iterrows()
    ]

    total_amount = float(overall.sum())
    fraud_amount = float(fraud.sum())
    legit_amount = float(legit.sum())

    return {
        "overall": _summarize_series(overall),
        "legitimate": _summarize_series(legit),
        "fraud": _summarize_series(fraud),
        "total_volume": round(total_amount, 2),
        "legitimate_volume": round(legit_amount, 2),
        "fraud_volume": round(fraud_amount, 2),
        "fraud_volume_share_pct": round(fraud_amount / total_amount * 100.0, 4)
        if total_amount > 0
        else 0.0,
        "zero_amount_counts": {
            "overall": int((overall == 0).sum()),
            "legitimate": int((legit == 0).sum()),
            "fraud": int((fraud == 0).sum()),
            "fraud_zero_pct": round(float((fraud == 0).mean() * 100.0), 4)
            if len(fraud)
            else 0.0,
            "legit_zero_pct": round(float((legit == 0).mean() * 100.0), 4)
            if len(legit)
            else 0.0,
        },
        "amount_buckets": bucket_records,
    }


def analyze_time(
    df: pd.DataFrame, target_col: str = "Class"
) -> dict[str, Any]:
    """Analyze elapsed Time (seconds) and 24-hour cycle patterns."""
    time_series = df["Time"]
    elapsed_hours = time_series / 3600.0
    hour_of_day = np.floor(elapsed_hours % 24).astype(int)
    day_index = np.where(elapsed_hours < 24.0, "Day 1 (0–24h)", "Day 2 (24–48h+)")

    temp = pd.DataFrame(
        {
            "hour_of_day": hour_of_day,
            "day": day_index,
            target_col: df[target_col].to_numpy(),
            "Amount": df["Amount"].to_numpy(),
        }
    )

    hourly = (
        temp.groupby("hour_of_day", sort=True)[target_col]
        .agg(total="count", fraud="sum")
        .reindex(range(24), fill_value=0)
    )
    hourly["fraud_rate_pct"] = np.where(
        hourly["total"] > 0, hourly["fraud"] / hourly["total"] * 100.0, 0.0
    )

    daily = temp.groupby("day", sort=True)[target_col].agg(
        total="count", fraud="sum"
    )
    daily["fraud_rate_pct"] = np.where(
        daily["total"] > 0, daily["fraud"] / daily["total"] * 100.0, 0.0
    )

    peak_fraud_rate_hour = int(hourly["fraud_rate_pct"].idxmax())
    peak_fraud_count_hour = int(hourly["fraud"].idxmax())
    lowest_volume_hour = int(hourly["total"].idxmin())
    highest_volume_hour = int(hourly["total"].idxmax())

    return {
        "min_seconds": round(float(time_series.min()), 2),
        "max_seconds": round(float(time_series.max()), 2),
        "span_hours": round(
            float((time_series.max() - time_series.min()) / 3600.0), 2
        ),
        "legitimate_stats": _summarize_series(df.loc[df[target_col] == 0, "Time"]),
        "fraud_stats": _summarize_series(df.loc[df[target_col] == 1, "Time"]),
        "peak_fraud_rate_hour": {
            "hour": peak_fraud_rate_hour,
            "fraud_rate_pct": round(
                float(hourly.loc[peak_fraud_rate_hour, "fraud_rate_pct"]), 4
            ),
            "fraud_count": int(hourly.loc[peak_fraud_rate_hour, "fraud"]),
            "total": int(hourly.loc[peak_fraud_rate_hour, "total"]),
        },
        "peak_fraud_count_hour": {
            "hour": peak_fraud_count_hour,
            "fraud_count": int(hourly.loc[peak_fraud_count_hour, "fraud"]),
            "total": int(hourly.loc[peak_fraud_count_hour, "total"]),
        },
        "lowest_volume_hour": {
            "hour": lowest_volume_hour,
            "total": int(hourly.loc[lowest_volume_hour, "total"]),
            "fraud_count": int(hourly.loc[lowest_volume_hour, "fraud"]),
            "fraud_rate_pct": round(
                float(hourly.loc[lowest_volume_hour, "fraud_rate_pct"]), 4
            ),
        },
        "highest_volume_hour": {
            "hour": highest_volume_hour,
            "total": int(hourly.loc[highest_volume_hour, "total"]),
            "fraud_count": int(hourly.loc[highest_volume_hour, "fraud"]),
            "fraud_rate_pct": round(
                float(hourly.loc[highest_volume_hour, "fraud_rate_pct"]), 4
            ),
        },
        "hourly_breakdown": [
            {
                "hour_of_day": int(hour),
                "total": int(row["total"]),
                "fraud": int(row["fraud"]),
                "fraud_rate_pct": round(float(row["fraud_rate_pct"]), 4),
            }
            for hour, row in hourly.iterrows()
        ],
        "day_comparison": [
            {
                "day": str(day),
                "total": int(row["total"]),
                "fraud": int(row["fraud"]),
                "fraud_rate_pct": round(float(row["fraud_rate_pct"]), 4),
            }
            for day, row in daily.iterrows()
        ],
    }


def analyze_correlations_and_patterns(
    df: pd.DataFrame, target_col: str = "Class", top_n: int = 10
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute Pearson/Spearman correlations and class separation metrics.

    Returns both the structured dictionary summary and the full Pearson
    correlation matrix DataFrame for visualization reuse.
    """
    pearson_corr = df.corr(method="pearson")
    spearman_with_class = df.drop(columns=[target_col]).corrwith(
        df[target_col], method="spearman"
    )

    pearson_with_class = (
        pearson_corr[target_col].drop(labels=[target_col]).sort_values()
    )

    top_negative = [
        {"feature": str(feat), "pearson_r": round(float(val), 4)}
        for feat, val in pearson_with_class.head(top_n).items()
    ]
    top_positive = [
        {"feature": str(feat), "pearson_r": round(float(val), 4)}
        for feat, val in pearson_with_class.tail(top_n).iloc[::-1].items()
    ]
    top_abs_features = (
        pearson_with_class.abs().sort_values(ascending=False).head(top_n)
    )
    top_abs = [
        {
            "feature": str(feat),
            "pearson_r": round(float(pearson_with_class[feat]), 4),
            "abs_pearson_r": round(float(abs_val), 4),
            "spearman_rho": round(float(spearman_with_class[feat]), 4),
        }
        for feat, abs_val in top_abs_features.items()
    ]

    # Check orthogonality among anonymized V1-V28 features
    present_v = [col for col in ANONYMIZED_FEATURES if col in df.columns]
    v_corr = pearson_corr.loc[present_v, present_v].to_numpy(copy=True)
    np.fill_diagonal(v_corr, 0.0)
    max_abs_vv = float(np.max(np.abs(v_corr))) if v_corr.size else 0.0

    # Strongest non-target feature pairs (|r| >= 0.25)
    feature_cols = [c for c in df.columns if c != target_col]
    strong_pairs: list[dict[str, Any]] = []
    for i, col_a in enumerate(feature_cols):
        for col_b in feature_cols[i + 1 :]:
            val = float(pearson_corr.loc[col_a, col_b])
            if abs(val) >= 0.25:
                strong_pairs.append(
                    {
                        "feature_a": col_a,
                        "feature_b": col_b,
                        "pearson_r": round(val, 4),
                    }
                )
    strong_pairs.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)

    # Class separation (Cohen's d & median difference) for anonymized features
    legit_df = df.loc[df[target_col] == 0]
    fraud_df = df.loc[df[target_col] == 1]
    separation_rows: list[dict[str, Any]] = []
    for col in feature_cols:
        l_vals = legit_df[col]
        f_vals = fraud_df[col]
        l_mean, f_mean = float(l_vals.mean()), float(f_vals.mean())
        l_std, f_std = float(l_vals.std()), float(f_vals.std())
        pooled_std = float(np.sqrt(0.5 * (l_std ** 2 + f_std ** 2)))
        cohens_d = (f_mean - l_mean) / pooled_std if pooled_std > 0 else 0.0
        separation_rows.append(
            {
                "feature": col,
                "is_anonymized": col in ANONYMIZED_FEATURES,
                "legit_mean": round(l_mean, 4),
                "fraud_mean": round(f_mean, 4),
                "legit_median": round(float(l_vals.median()), 4),
                "fraud_median": round(float(f_vals.median()), 4),
                "legit_std": round(l_std, 4),
                "fraud_std": round(f_std, 4),
                "cohens_d": round(float(cohens_d), 4),
                "abs_cohens_d": round(abs(float(cohens_d)), 4),
                "pearson_r": round(float(pearson_with_class[col]), 4),
            }
        )
    separation_rows.sort(key=lambda row: row["abs_cohens_d"], reverse=True)

    summary = {
        "pearson_with_class": {
            str(k): round(float(v), 4) for k, v in pearson_with_class.items()
        },
        "spearman_with_class": {
            str(k): round(float(v), 4) for k, v in spearman_with_class.items()
        },
        "top_negative_class_correlations": top_negative,
        "top_positive_class_correlations": top_positive,
        "top_absolute_class_correlations": top_abs,
        "max_abs_correlation_among_anonymized_features": round(max_abs_vv, 6),
        "strong_inter_feature_pairs": strong_pairs[:15],
        "class_separation_ranked": separation_rows,
        "top_6_anonymized_features_by_abs_corr": [
            str(feat)
            for feat in pearson_with_class.abs()
            .loc[[c for c in pearson_with_class.index if c in ANONYMIZED_FEATURES]]
            .sort_values(ascending=False)
            .head(6)
            .index.tolist()
        ],
    }
    return summary, pearson_corr


def run_eda_analysis(
    df: pd.DataFrame, target_col: str = "Class"
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run the complete statistical EDA suite without mutating ``df``."""
    work_df = df.copy(deep=False)
    corr_summary, corr_matrix = analyze_correlations_and_patterns(
        work_df, target_col=target_col
    )
    results = {
        "overview": analyze_overview(work_df),
        "missing_values": analyze_missing_values(work_df),
        "duplicates": analyze_duplicates(work_df, target_col=target_col),
        "class_imbalance": analyze_class_imbalance(work_df, target_col=target_col),
        "amount_analysis": analyze_amount(work_df, target_col=target_col),
        "time_analysis": analyze_time(work_df, target_col=target_col),
        "correlations_and_patterns": corr_summary,
    }
    return results, corr_matrix
