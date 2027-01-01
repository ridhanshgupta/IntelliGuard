"""Machine learning training, evaluation, selection, and SHAP explainability modules."""

from src.ml.evaluate import (
    compute_binary_prediction_metrics,
    compute_classification_metrics,
    find_best_f1_threshold,
)
from src.ml.explain import FraudExplainer, get_top_contributing_features
from src.ml.train import (
    load_training_artifacts,
    save_model_artifacts,
    select_best_model,
    train_and_evaluate_isolation_forest,
    train_and_evaluate_supervised,
)

__all__ = [
    "FraudExplainer",
    "compute_binary_prediction_metrics",
    "compute_classification_metrics",
    "find_best_f1_threshold",
    "get_top_contributing_features",
    "load_training_artifacts",
    "save_model_artifacts",
    "select_best_model",
    "train_and_evaluate_isolation_forest",
    "train_and_evaluate_supervised",
]
