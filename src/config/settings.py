"""Centralized environment-based configuration for IntelliGuard."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Application settings loaded dynamically from environment variables."""

    app_name: str = "IntelliGuard Fraud Detection API"
    app_version: str = "1.0.0"
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))

    model_path: Path = field(
        default_factory=lambda: Path(os.getenv("MODEL_PATH", "models/best_fraud_model.joblib"))
    )
    model_metadata_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("MODEL_METADATA_PATH", "models/best_model_metadata.json")
        )
    )
    preprocessor_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("PREPROCESSOR_PATH", "models/preprocessor.joblib")
        )
    )

    risk_low_upper: float = field(
        default_factory=lambda: float(os.getenv("RISK_LOW_UPPER", "30.0"))
    )
    risk_high_lower: float = field(
        default_factory=lambda: float(os.getenv("RISK_HIGH_LOWER", "70.0"))
    )
    default_shap_top_n: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_SHAP_TOP_N", "5"))
    )


def get_settings() -> Settings:
    """Return a fresh ``Settings`` instance reflecting current environment."""
    return Settings()
