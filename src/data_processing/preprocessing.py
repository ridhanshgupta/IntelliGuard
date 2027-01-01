"""Leak-free preprocessing pipeline for the IntelliGuard fraud dataset.

Design guarantees
-----------------
- ``data/raw/creditcard.csv`` is never modified.
- Exact duplicate rows are optionally removed *before* splitting so identical
  transactions cannot leak across train/validation/test sets.
- Stratified splitting preserves the original fraud ratio in train, validation,
  and test splits.
- All scalers/transformers are fitted strictly on ``X_train`` only.
- ``Amount`` is transformed via ``log1p`` followed by ``RobustScaler`` (handles
  heavy right skew and extreme outliers).
- ``Time`` is transformed via ``RobustScaler`` (preserves elapsed ordering while
  resisting dispersion across the 48-hour window).
- Anonymized features ``V1``–``V28`` are passed through unchanged without
  assuming any real-world semantic meanings.
- Validation and test sets always retain the original class distribution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

from src.data_processing.loader import REQUIRED_CREDITCARD_COLUMNS

TARGET_COLUMN = "Class"
AMOUNT_COLUMN = "Amount"
TIME_COLUMN = "Time"
ANONYMIZED_COLUMNS: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
ORDERED_FEATURE_COLUMNS: tuple[str, ...] = (
    TIME_COLUMN,
    *ANONYMIZED_COLUMNS,
    AMOUNT_COLUMN,
)


def log1p_amount(values: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Apply ``log(1 + x)`` to non-negative transaction amounts.

    Defined as a top-level named function (rather than a lambda) so the fitted
    ``sklearn`` pipeline serializes and deserializes reliably with ``joblib``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if np.any(arr < 0):
        raise ValueError("Transaction Amount contains negative values; log1p is undefined.")
    return np.log1p(arr)


@dataclass(frozen=True)
class PreparedSplits:
    """Container holding raw and preprocessed train/validation/test splits."""

    X_train_raw: pd.DataFrame
    X_val_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    preprocessor: ColumnTransformer
    split_metadata: dict[str, Any]
    leakage_checks: dict[str, Any]


def separate_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate DataFrame into feature matrix ``X`` and target vector ``y``."""
    missing = [col for col in REQUIRED_CREDITCARD_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    X = df.loc[:, list(ORDERED_FEATURE_COLUMNS)].copy()
    y = df[target_col].astype(int).copy()
    return X, y


def deduplicate_before_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop exact duplicate rows *before* splitting to prevent split leakage."""
    rows_before = int(len(df))
    fraud_before = int(df[TARGET_COLUMN].sum())
    deduped = df.drop_duplicates(keep="first").reset_index(drop=True)
    rows_after = int(len(deduped))
    fraud_after = int(deduped[TARGET_COLUMN].sum())

    summary = {
        "deduplicated": True,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_before - rows_after,
        "fraud_before": fraud_before,
        "fraud_after": fraud_after,
        "fraud_removed": fraud_before - fraud_after,
        "legitimate_removed": (rows_before - fraud_before) - (rows_after - fraud_after),
    }
    return deduped, summary


def stratified_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Split ``X, y`` into stratified train, validation, and test sets.

    Proportions apply to the full input dataset (default: 70% / 15% / 15%).
    """
    if not (0.0 < val_size < 1.0 and 0.0 < test_size < 1.0):
        raise ValueError("val_size and test_size must each be strictly between 0 and 1.")
    if val_size + test_size >= 1.0:
        raise ValueError("val_size + test_size must be strictly less than 1.")

    holdout_size = val_size + test_size
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=holdout_size,
        stratify=y,
        random_state=random_state,
    )

    relative_test_size = test_size / holdout_size
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor() -> ColumnTransformer:
    """Build the unfitted Scikit-learn preprocessing ``ColumnTransformer``.

    Transformations:
    - ``Time`` -> ``RobustScaler`` (median/IQR scaling, robust to spread)
    - ``Amount`` -> ``log1p`` -> ``RobustScaler`` (reduces heavy right skew
      and dampens extreme high-value outliers while handling zeros cleanly)
    - ``V1``–``V28`` -> ``passthrough`` (already anonymized PCA components)
    """
    amount_pipeline = Pipeline(
        steps=[
            (
                "log1p",
                FunctionTransformer(
                    func=log1p_amount,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            ("robust_scaler", RobustScaler()),
        ]
    )

    time_pipeline = Pipeline(
        steps=[
            ("robust_scaler", RobustScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("time_scaled", time_pipeline, [TIME_COLUMN]),
            ("amount_log_scaled", amount_pipeline, [AMOUNT_COLUMN]),
            ("anonymized_v", "passthrough", list(ANONYMIZED_COLUMNS)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_output_feature_names() -> list[str]:
    """Return ordered output column names matching ``build_preprocessor()``."""
    return [
        "Time_scaled",
        "Amount_log_scaled",
        *ANONYMIZED_COLUMNS,
    ]


def extract_scaler_parameters(preprocessor: ColumnTransformer) -> dict[str, Any]:
    """Extract learned training-only scaler parameters for documentation/audit."""
    time_scaler: RobustScaler = preprocessor.named_transformers_["time_scaled"].named_steps[
        "robust_scaler"
    ]
    amount_scaler: RobustScaler = preprocessor.named_transformers_[
        "amount_log_scaled"
    ].named_steps["robust_scaler"]

    return {
        "Time_robust_scaler": {
            "center_median": round(float(time_scaler.center_[0]), 6),
            "scale_iqr": round(float(time_scaler.scale_[0]), 6),
        },
        "Amount_log1p_robust_scaler": {
            "center_median_log1p": round(float(amount_scaler.center_[0]), 6),
            "scale_iqr_log1p": round(float(amount_scaler.scale_[0]), 6),
        },
    }


def _class_distribution(y: np.ndarray | pd.Series) -> dict[str, Any]:
    arr = np.asarray(y, dtype=int)
    total = int(len(arr))
    fraud = int(arr.sum())
    legit = total - fraud
    return {
        "total": total,
        "legitimate": legit,
        "fraud": fraud,
        "fraud_pct": round(fraud / total * 100.0, 4) if total else 0.0,
    }


def verify_no_leakage(
    X_train_raw: pd.DataFrame,
    X_val_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    X_full_raw: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    y_full: pd.Series,
    preprocessor: ColumnTransformer,
    deduplicated: bool,
) -> dict[str, Any]:
    """Run automated assertions proving zero split and scaling leakage."""
    train_idx = set(X_train_raw.index.tolist())
    val_idx = set(X_val_raw.index.tolist())
    test_idx = set(X_test_raw.index.tolist())

    idx_overlap_train_val = len(train_idx & val_idx)
    idx_overlap_train_test = len(train_idx & test_idx)
    idx_overlap_val_test = len(val_idx & test_idx)

    # Check exact feature-row overlap via pandas hashing (fast on 283k rows)
    h_train = set(pd.util.hash_pandas_object(X_train_raw, index=False).tolist())
    h_val = set(pd.util.hash_pandas_object(X_val_raw, index=False).tolist())
    h_test = set(pd.util.hash_pandas_object(X_test_raw, index=False).tolist())
    row_overlap_train_val = len(h_train & h_val)
    row_overlap_train_test = len(h_train & h_test)
    row_overlap_val_test = len(h_val & h_test)

    # Confirm Time scaler center matches X_train median exactly (not X_full)
    time_scaler: RobustScaler = preprocessor.named_transformers_["time_scaled"].named_steps[
        "robust_scaler"
    ]
    train_time_median = float(X_train_raw[TIME_COLUMN].median())
    full_time_median = float(X_full_raw[TIME_COLUMN].median())
    scaler_matches_train_time = bool(
        np.isclose(float(time_scaler.center_[0]), train_time_median, atol=1e-9)
    )

    amount_scaler: RobustScaler = preprocessor.named_transformers_[
        "amount_log_scaled"
    ].named_steps["robust_scaler"]
    train_amt_log_median = float(np.log1p(X_train_raw[AMOUNT_COLUMN]).median())
    scaler_matches_train_amount = bool(
        np.isclose(float(amount_scaler.center_[0]), train_amt_log_median, atol=1e-9)
    )

    # Confirm stratified fraud rates stay within tight tolerance of input dataset
    full_rate = float(np.mean(y_full)) * 100.0
    train_rate = float(np.mean(y_train)) * 100.0
    val_rate = float(np.mean(y_val)) * 100.0
    test_rate = float(np.mean(y_test)) * 100.0
    max_rate_diff = max(
        abs(train_rate - full_rate),
        abs(val_rate - full_rate),
        abs(test_rate - full_rate),
    )

    checks = {
        "index_overlap_train_val": idx_overlap_train_val,
        "index_overlap_train_test": idx_overlap_train_test,
        "index_overlap_val_test": idx_overlap_val_test,
        "exact_row_overlap_train_val": row_overlap_train_val,
        "exact_row_overlap_train_test": row_overlap_train_test,
        "exact_row_overlap_val_test": row_overlap_val_test,
        "time_scaler_fitted_on_train_only": scaler_matches_train_time,
        "time_scaler_train_median": round(train_time_median, 4),
        "time_scaler_full_median_ref": round(full_time_median, 4),
        "amount_scaler_fitted_on_train_only": scaler_matches_train_amount,
        "max_fraud_rate_deviation_pct_pts": round(max_rate_diff, 6),
        "all_passed": (
            idx_overlap_train_val == 0
            and idx_overlap_train_test == 0
            and idx_overlap_val_test == 0
            and (
                (row_overlap_train_val == 0 and row_overlap_train_test == 0 and row_overlap_val_test == 0)
                if deduplicated
                else True
            )
            and scaler_matches_train_time
            and scaler_matches_train_amount
            and max_rate_diff < 0.01
        ),
    }

    if not checks["all_passed"]:
        raise RuntimeError(f"Data leakage verification failed: {checks}")
    return checks


def prepare_splits(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> PreparedSplits:
    """Execute the full leak-free split and preprocessing workflow."""
    work_df = df.copy()
    if drop_duplicates:
        work_df, dedup_summary = deduplicate_before_split(work_df)
    else:
        dedup_summary = {
            "deduplicated": False,
            "rows_before": int(len(work_df)),
            "rows_after": int(len(work_df)),
            "rows_removed": 0,
            "fraud_before": int(work_df[TARGET_COLUMN].sum()),
            "fraud_after": int(work_df[TARGET_COLUMN].sum()),
            "fraud_removed": 0,
            "legitimate_removed": 0,
        }

    X, y = separate_features_and_target(work_df)
    X_train_raw, X_val_raw, X_test_raw, y_train_s, y_val_s, y_test_s = (
        stratified_train_val_test_split(
            X,
            y,
            val_size=val_size,
            test_size=test_size,
            random_state=random_state,
        )
    )

    preprocessor = build_preprocessor()
    # Fit STRICTLY on training data, then transform validation and test sets
    X_train = np.asarray(preprocessor.fit_transform(X_train_raw), dtype=np.float64)
    X_val = np.asarray(preprocessor.transform(X_val_raw), dtype=np.float64)
    X_test = np.asarray(preprocessor.transform(X_test_raw), dtype=np.float64)

    y_train = y_train_s.to_numpy(dtype=np.int64)
    y_val = y_val_s.to_numpy(dtype=np.int64)
    y_test = y_test_s.to_numpy(dtype=np.int64)

    if (
        not np.isfinite(X_train).all()
        or not np.isfinite(X_val).all()
        or not np.isfinite(X_test).all()
    ):
        raise ValueError("Non-finite values detected after preprocessing.")

    feature_names = get_output_feature_names()
    leakage_checks = verify_no_leakage(
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_test_raw=X_test_raw,
        X_full_raw=X,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        y_full=y,
        preprocessor=preprocessor,
        deduplicated=drop_duplicates,
    )

    split_metadata: dict[str, Any] = {
        "random_state": random_state,
        "val_size": val_size,
        "test_size": test_size,
        "train_size": round(1.0 - val_size - test_size, 4),
        "deduplication": dedup_summary,
        "input_feature_order": list(ORDERED_FEATURE_COLUMNS),
        "output_feature_order": feature_names,
        "distributions": {
            "source_post_dedup": _class_distribution(y),
            "train": _class_distribution(y_train),
            "validation": _class_distribution(y_val),
            "test": _class_distribution(y_test),
        },
        "scaler_parameters": extract_scaler_parameters(preprocessor),
        "transformations": {
            "Time": "RobustScaler (fitted on X_train only)",
            "Amount": "log1p followed by RobustScaler (fitted on X_train only)",
            "V1-V28": "Passthrough unchanged (anonymized numerical components)",
        },
    }

    return PreparedSplits(
        X_train_raw=X_train_raw,
        X_val_raw=X_val_raw,
        X_test_raw=X_test_raw,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=feature_names,
        preprocessor=preprocessor,
        split_metadata=split_metadata,
        leakage_checks=leakage_checks,
    )


def save_preprocessing_artifacts(
    splits: PreparedSplits,
    preprocessor_path: Path = Path("models/preprocessor.joblib"),
    metadata_path: Path = Path("models/preprocessor_metadata.json"),
    processed_splits_path: Path = Path("data/processed/splits_processed.npz"),
) -> dict[str, Path]:
    """Persist fitted preprocessor, metadata JSON, and canonical processed splits."""
    preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    processed_splits_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(splits.preprocessor, preprocessor_path)

    payload = {
        "split_metadata": splits.split_metadata,
        "leakage_checks": splits.leakage_checks,
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    np.savez_compressed(
        processed_splits_path,
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        X_test=splits.X_test,
        y_test=splits.y_test,
        feature_names=np.array(splits.feature_names, dtype=object),
    )

    return {
        "preprocessor": preprocessor_path,
        "metadata": metadata_path,
        "processed_splits": processed_splits_path,
    }


def load_preprocessor(
    preprocessor_path: str | Path = Path("models/preprocessor.joblib"),
) -> ColumnTransformer:
    """Load the serialized preprocessing pipeline."""
    return joblib.load(preprocessor_path)
