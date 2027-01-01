"""Inference orchestration service loading trained model, preprocessor, and SHAP."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from src.backend.schemas.prediction import (
    FeatureContribution,
    HealthResponse,
    PredictionResponse,
    ShapExplanation,
    TransactionInput,
)
from src.config.settings import Settings
from src.data_processing.preprocessing import (
    ORDERED_FEATURE_COLUMNS,
    load_preprocessor,
)
from src.ml.explain import FraudExplainer
from src.utils.exceptions import ModelNotLoadedError, PredictionError

logger = logging.getLogger(__name__)


def compute_risk_score_and_category(
    probability: float,
    low_upper: float = 30.0,
    high_lower: float = 70.0,
) -> tuple[float, Literal["Low", "Medium", "High"]]:
    """Map fraud probability in ``[0, 1]`` to a 0–100 risk score and tier."""
    clipped = float(np.clip(probability, 0.0, 1.0))
    score = round(clipped * 100.0, 2)
    if score < low_upper:
        category: Literal["Low", "Medium", "High"] = "Low"
    elif score < high_lower:
        category = "Medium"
    else:
        category = "High"
    return score, category


class FraudScoringService:
    """Manages model lifecycle, preprocessing, scoring, and SHAP explanations."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model: Any = None
        self.preprocessor: Any = None
        self.metadata: dict[str, Any] | None = None
        self.explainer: FraudExplainer | None = None
        self.load_error: str | None = None

    @property
    def model_loaded(self) -> bool:
        return self.model is not None and self.metadata is not None

    @property
    def preprocessor_loaded(self) -> bool:
        return self.preprocessor is not None

    @property
    def shap_available(self) -> bool:
        return self.explainer is not None

    def load_artifacts(self) -> None:
        """Load trained model, metadata, fitted preprocessor, and SHAP explainer."""
        self.load_error = None
        try:
            if not self.settings.model_path.exists():
                raise FileNotFoundError(f"Model artifact missing: {self.settings.model_path}")
            if not self.settings.model_metadata_path.exists():
                raise FileNotFoundError(
                    f"Model metadata missing: {self.settings.model_metadata_path}"
                )
            if not self.settings.preprocessor_path.exists():
                raise FileNotFoundError(
                    f"Preprocessor artifact missing: {self.settings.preprocessor_path}"
                )

            self.metadata = json.loads(
                self.settings.model_metadata_path.read_text(encoding="utf-8")
            )
            self.model = joblib.load(self.settings.model_path)
            self.preprocessor = load_preprocessor(self.settings.preprocessor_path)

            expected_count = len(self.metadata["feature_order"])
            if expected_count != len(ORDERED_FEATURE_COLUMNS):
                raise ValueError(
                    f"Feature count mismatch: metadata expects {expected_count}, "
                    f"schema defines {len(ORDERED_FEATURE_COLUMNS)}."
                )

            # Attempt to initialize SHAP TreeExplainer; gracefully degrade if unsupported
            try:
                self.explainer = FraudExplainer(
                    model_path=self.settings.model_path,
                    metadata_path=self.settings.model_metadata_path,
                    preprocessor_path=self.settings.preprocessor_path,
                )
                logger.info(
                    "Loaded model '%s' (%s) with SHAP TreeExplainer.",
                    self.metadata["model_run_id"],
                    self.metadata["model_family"],
                )
            except Exception as shap_exc:
                self.explainer = None
                logger.warning(
                    "Model loaded without SHAP support (%s): %s",
                    type(shap_exc).__name__,
                    shap_exc,
                )
        except Exception as exc:
            self.model = None
            self.preprocessor = None
            self.metadata = None
            self.explainer = None
            self.load_error = str(exc)
            logger.exception("Failed to load IntelliGuard artifacts: %s", exc)

    def get_health(self) -> HealthResponse:
        """Build readiness report reflecting actual loaded artifact state."""
        ready = self.model_loaded and self.preprocessor_loaded
        return HealthResponse(
            status="healthy" if ready else "degraded",
            service=self.settings.app_name,
            version=self.settings.app_version,
            model_loaded=self.model_loaded,
            preprocessor_loaded=self.preprocessor_loaded,
            shap_available=self.shap_available,
            model_run_id=self.metadata["model_run_id"] if self.metadata else None,
            model_family=self.metadata["model_family"] if self.metadata else None,
            decision_threshold=float(self.metadata["selected_threshold"])
            if self.metadata
            else None,
            expected_feature_count=len(ORDERED_FEATURE_COLUMNS),
            detail=self.load_error,
        )

    def predict(
        self,
        transaction: TransactionInput,
        include_shap: bool = True,
        top_n: int | None = None,
    ) -> PredictionResponse:
        """Preprocess, score, categorize risk, and optionally explain a transaction."""
        if not (self.model_loaded and self.preprocessor_loaded and self.metadata):
            raise ModelNotLoadedError(
                "Trained model or preprocessing pipeline is not loaded."
            )

        k = top_n if top_n is not None else self.settings.default_shap_top_n
        raw_dict = transaction.model_dump()
        # Use exact training column ordering
        raw_df = pd.DataFrame(
            [{col: float(raw_dict[col]) for col in ORDERED_FEATURE_COLUMNS}]
        )

        try:
            X_scaled = np.asarray(self.preprocessor.transform(raw_df), dtype=np.float64)
            prob = float(self.model.predict_proba(X_scaled)[0, 1])
        except Exception as exc:
            logger.exception("Scoring failed: %s", exc)
            raise PredictionError(f"Failed to preprocess or score transaction: {exc}") from exc

        threshold = float(self.metadata["selected_threshold"])
        pred_class: Literal[0, 1] = 1 if prob >= threshold else 0
        pred_label: Literal["LEGITIMATE", "FRAUD"] = "FRAUD" if pred_class == 1 else "LEGITIMATE"
        risk_score, risk_category = compute_risk_score_and_category(
            prob,
            low_upper=self.settings.risk_low_upper,
            high_lower=self.settings.risk_high_lower,
        )

        if not include_shap:
            shap_payload = ShapExplanation(
                supported=False,
                note="SHAP explanation skipped (include_shap=false).",
            )
        elif self.explainer is None:
            shap_payload = ShapExplanation(
                supported=False,
                note="SHAP TreeExplainer is unavailable for the active model.",
            )
        else:
            try:
                exp = self.explainer.explain_transaction(
                    raw_df, top_n=k, is_preprocessed=False
                )
                shap_payload = ShapExplanation(
                    supported=True,
                    base_value=exp["base_value"],
                    shap_sum=exp["shap_sum"],
                    additivity_abs_error=exp["additivity_abs_error"],
                    top_features=[FeatureContribution(**f) for f in exp["top_features"]],
                    top_positive_contributors=[
                        FeatureContribution(**f) for f in exp["top_positive_contributors"]
                    ],
                    top_negative_contributors=[
                        FeatureContribution(**f) for f in exp["top_negative_contributors"]
                    ],
                )
            except Exception as shap_exc:
                logger.warning("SHAP explanation failed for transaction: %s", shap_exc)
                shap_payload = ShapExplanation(
                    supported=False,
                    note=f"SHAP explanation failed: {type(shap_exc).__name__}",
                )

        return PredictionResponse(
            fraud_probability=round(prob, 6),
            predicted_class=pred_class,
            predicted_label=pred_label,
            decision_threshold=round(threshold, 6),
            risk_score=risk_score,
            risk_category=risk_category,
            model_run_id=str(self.metadata["model_run_id"]),
            model_family=str(self.metadata["model_family"]),
            shap_explanation=shap_payload,
        )
