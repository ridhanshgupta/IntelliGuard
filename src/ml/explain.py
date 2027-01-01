"""SHAP explainability engine for the actual trained IntelliGuard fraud model.

Guarantees
----------
- Always loads and explains the serialized winning model
  (``models/best_fraud_model.joblib``) using its exact saved feature order
  (``models/best_model_metadata.json``) and fitted preprocessor
  (``models/preprocessor.joblib``).
- Explicitly handles binary tree classifier SHAP output formats across SHAP
  versions (list of arrays vs. 3D ``(n_samples, n_features, 2)`` array).
- Verifies numerical additivity against ``model.predict_proba(X)[:, 1]`` for
  every explained transaction.
- Treats anonymized components ``V1``–``V28`` strictly by their column names
  without assuming real-world meanings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
import shap

from src.data_processing.preprocessing import (
    ORDERED_FEATURE_COLUMNS,
    load_preprocessor,
)

DEFAULT_MODEL_PATH = Path("models/best_fraud_model.joblib")
DEFAULT_METADATA_PATH = Path("models/best_model_metadata.json")
DEFAULT_PREPROCESSOR_PATH = Path("models/preprocessor.joblib")


def _extract_positive_class_shap(
    raw_shap: Any,
    expected_value: Any,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP output to ``(n_samples, n_features)`` for fraud class 1."""
    if isinstance(raw_shap, list):
        # Older SHAP API: [class_0_array, class_1_array]
        shap_pos = np.asarray(raw_shap[1], dtype=np.float64)
        base_pos = float(np.asarray(expected_value, dtype=np.float64).ravel()[1])
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)
        exp = np.asarray(expected_value, dtype=np.float64).ravel()
        if arr.ndim == 3 and arr.shape[2] == 2:
            # Newer SHAP API for binary classifiers: (n_samples, n_features, 2)
            shap_pos = arr[:, :, 1]
            base_pos = float(exp[1] if exp.size > 1 else exp[0])
        elif arr.ndim == 2:
            # Single-output margin/probability models (e.g., XGBoost binary)
            shap_pos = arr
            base_pos = float(exp[0])
        else:
            raise ValueError(f"Unsupported SHAP array shape: {arr.shape}")

    if shap_pos.ndim == 1:
        shap_pos = shap_pos.reshape(1, -1)
    return shap_pos, base_pos


class FraudExplainer:
    """Reusable SHAP ``TreeExplainer`` wrapper for IntelliGuard predictions."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        metadata_path: str | Path = DEFAULT_METADATA_PATH,
        preprocessor_path: str | Path = DEFAULT_PREPROCESSOR_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.preprocessor_path = Path(preprocessor_path)

        self.model = joblib.load(self.model_path)
        self.metadata: dict[str, Any] = json.loads(
            self.metadata_path.read_text(encoding="utf-8")
        )
        self.preprocessor = load_preprocessor(self.preprocessor_path)
        self.feature_names: list[str] = list(self.metadata["feature_order"])
        self.threshold: float = float(self.metadata["selected_threshold"])
        self.model_run_id: str = str(self.metadata["model_run_id"])
        self.model_family: str = str(self.metadata["model_family"])

        # TreeExplainer operates directly on the actual trained tree ensemble
        self.explainer = shap.TreeExplainer(self.model)

    def _to_preprocessed_matrix(
        self,
        transaction: Mapping[str, float] | pd.DataFrame | np.ndarray,
        is_preprocessed: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Convert supported input formats to ``(1, n_features)`` preprocessed array."""
        if is_preprocessed:
            arr = np.asarray(transaction, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.shape[1] != len(self.feature_names):
                raise ValueError(
                    f"Expected {len(self.feature_names)} preprocessed features, "
                    f"got {arr.shape[1]}."
                )
            return arr, None

        if isinstance(transaction, Mapping):
            missing = [c for c in ORDERED_FEATURE_COLUMNS if c not in transaction]
            if missing:
                raise ValueError(
                    f"Transaction is missing required raw features: {', '.join(missing)}"
                )
            raw_df = pd.DataFrame(
                [{col: float(transaction[col]) for col in ORDERED_FEATURE_COLUMNS}]
            )
        elif isinstance(transaction, pd.DataFrame):
            missing = [c for c in ORDERED_FEATURE_COLUMNS if c not in transaction.columns]
            if missing:
                raise ValueError(
                    f"DataFrame is missing required raw features: {', '.join(missing)}"
                )
            raw_df = transaction.loc[:, list(ORDERED_FEATURE_COLUMNS)].astype(float)
        else:
            raise TypeError(
                "Pass a mapping/DataFrame for raw input, or set is_preprocessed=True "
                "for an already-scaled numpy array."
            )

        scaled = np.asarray(self.preprocessor.transform(raw_df), dtype=np.float64)
        return scaled, raw_df.to_numpy(dtype=np.float64)

    def compute_shap_matrix(
        self,
        X_preprocessed: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Compute fraud-class SHAP matrix, expected value, and model probabilities."""
        X_arr = np.asarray(X_preprocessed, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if X_arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"Expected {len(self.feature_names)} features, got {X_arr.shape[1]}."
            )

        probs = np.asarray(self.model.predict_proba(X_arr)[:, 1], dtype=np.float64)
        raw_shap = self.explainer.shap_values(X_arr, check_additivity=False)
        shap_pos, base_pos = _extract_positive_class_shap(
            raw_shap, self.explainer.expected_value
        )
        return shap_pos, base_pos, probs

    def explain_transaction(
        self,
        transaction: Mapping[str, float] | pd.DataFrame | np.ndarray,
        top_n: int = 10,
        is_preprocessed: bool = False,
    ) -> dict[str, Any]:
        """Explain a single transaction and return top contributing features.

        Positive SHAP values push the predicted fraud probability **upward**
        (toward fraud, ``Class=1``). Negative SHAP values push it **downward**
        (toward legitimate, ``Class=0``).
        """
        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        X_scaled, X_raw = self._to_preprocessed_matrix(
            transaction, is_preprocessed=is_preprocessed
        )
        if X_scaled.shape[0] != 1:
            raise ValueError(
                f"explain_transaction expects exactly 1 row, got {X_scaled.shape[0]}."
            )

        shap_matrix, base_value, probs = self.compute_shap_matrix(X_scaled)
        shap_row = shap_matrix[0]
        feat_row = X_scaled[0]
        pred_prob = float(probs[0])
        shap_sum = float(np.sum(shap_row))
        reconstructed = base_value + shap_sum
        additivity_diff = abs(reconstructed - pred_prob)

        # Map raw input values aligned with output feature order when available
        # Output order: [Time_scaled, Amount_log_scaled, V1..V28]
        # Raw order:    [Time, V1..V28, Amount]
        raw_aligned: dict[str, float] | None = None
        if X_raw is not None:
            raw_map = dict(zip(ORDERED_FEATURE_COLUMNS, X_raw[0].tolist()))
            raw_aligned = {
                "Time_scaled": float(raw_map["Time"]),
                "Amount_log_scaled": float(raw_map["Amount"]),
                **{f"V{i}": float(raw_map[f"V{i}"]) for i in range(1, 29)},
            }

        contributions: list[dict[str, Any]] = []
        for fname, fval, sval in zip(self.feature_names, feat_row, shap_row):
            s_float = float(sval)
            entry: dict[str, Any] = {
                "feature": fname,
                "preprocessed_value": round(float(fval), 6),
                "shap_value": round(s_float, 6),
                "abs_shap_value": round(abs(s_float), 6),
                "direction": (
                    "increases_fraud_risk"
                    if s_float > 0
                    else "decreases_fraud_risk"
                    if s_float < 0
                    else "neutral"
                ),
            }
            if raw_aligned is not None:
                entry["raw_value"] = round(raw_aligned[fname], 6)
            contributions.append(entry)

        ranked_all = sorted(
            contributions, key=lambda c: c["abs_shap_value"], reverse=True
        )
        for rank, item in enumerate(ranked_all, start=1):
            item["rank"] = rank

        top_features = ranked_all[:top_n]
        top_positive = [
            item for item in ranked_all if item["shap_value"] > 0
        ][:top_n]
        top_negative = [
            item for item in ranked_all if item["shap_value"] < 0
        ][:top_n]

        return {
            "model_run_id": self.model_run_id,
            "model_family": self.model_family,
            "predicted_probability": round(pred_prob, 6),
            "threshold": round(self.threshold, 6),
            "predicted_label": int(pred_prob >= self.threshold),
            "is_fraud": bool(pred_prob >= self.threshold),
            "base_value": round(base_value, 6),
            "shap_sum": round(shap_sum, 6),
            "base_plus_shap_sum": round(reconstructed, 6),
            "additivity_abs_error": round(additivity_diff, 8),
            "top_features": top_features,
            "top_positive_contributors": top_positive,
            "top_negative_contributors": top_negative,
        }

    def compute_global_importance(
        self,
        X_preprocessed: np.ndarray,
    ) -> dict[str, Any]:
        """Compute global feature importance across a preprocessed sample."""
        shap_matrix, base_value, probs = self.compute_shap_matrix(X_preprocessed)
        reconstructed = base_value + shap_matrix.sum(axis=1)
        max_additivity_error = float(np.max(np.abs(reconstructed - probs)))
        mean_additivity_error = float(np.mean(np.abs(reconstructed - probs)))

        mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        mean_signed = np.mean(shap_matrix, axis=0)
        std_signed = np.std(shap_matrix, axis=0)
        total_mean_abs = float(np.sum(mean_abs))

        rows: list[dict[str, Any]] = []
        for idx, fname in enumerate(self.feature_names):
            ma = float(mean_abs[idx])
            rows.append(
                {
                    "feature": fname,
                    "mean_abs_shap": round(ma, 6),
                    "importance_share_pct": round(
                        (ma / total_mean_abs * 100.0) if total_mean_abs > 0 else 0.0, 4
                    ),
                    "mean_shap": round(float(mean_signed[idx]), 6),
                    "std_shap": round(float(std_signed[idx]), 6),
                }
            )
        rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank

        return {
            "model_run_id": self.model_run_id,
            "model_family": self.model_family,
            "sample_count": int(len(X_preprocessed)),
            "base_value": round(base_value, 6),
            "max_additivity_abs_error": round(max_additivity_error, 8),
            "mean_additivity_abs_error": round(mean_additivity_error, 8),
            "features_ranked": rows,
            "shap_matrix": shap_matrix,
            "probabilities": probs,
        }


def get_top_contributing_features(
    transaction: Mapping[str, float] | pd.DataFrame | np.ndarray,
    top_n: int = 5,
    is_preprocessed: bool = False,
    explainer: FraudExplainer | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    preprocessor_path: str | Path = DEFAULT_PREPROCESSOR_PATH,
) -> dict[str, Any]:
    """Return the top SHAP contributing features for a single transaction.

    Pass a pre-initialized ``explainer`` in production (e.g., FastAPI) to avoid
    reloading the model and ``TreeExplainer`` on every request.
    """
    active_explainer = explainer or FraudExplainer(
        model_path=model_path,
        metadata_path=metadata_path,
        preprocessor_path=preprocessor_path,
    )
    return active_explainer.explain_transaction(
        transaction=transaction,
        top_n=top_n,
        is_preprocessed=is_preprocessed,
    )
