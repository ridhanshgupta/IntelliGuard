"""Shared custom exceptions for IntelliGuard services."""

from __future__ import annotations


class IntelliGuardError(Exception):
    """Base exception for IntelliGuard application errors."""


class ModelNotLoadedError(IntelliGuardError):
    """Raised when inference is requested before model artifacts are loaded."""


class PredictionError(IntelliGuardError):
    """Raised when preprocessing or model scoring fails unexpectedly."""


class ExplanationError(IntelliGuardError):
    """Raised when SHAP explanation generation fails."""
