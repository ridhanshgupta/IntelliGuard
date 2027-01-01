"""Data processing, EDA, and preprocessing modules for IntelliGuard."""

from src.data_processing.eda import run_eda_analysis
from src.data_processing.imbalance_experiments import (
    apply_smote_train_only,
    compute_class_weight_config,
    run_imbalance_experiments,
)
from src.data_processing.loader import (
    DEFAULT_RAW_DATA_PATH,
    REQUIRED_CREDITCARD_COLUMNS,
    compute_file_sha256,
    load_creditcard_dataset,
)
from src.data_processing.preprocessing import (
    build_preprocessor,
    load_preprocessor,
    prepare_splits,
    save_preprocessing_artifacts,
)

__all__ = [
    "DEFAULT_RAW_DATA_PATH",
    "REQUIRED_CREDITCARD_COLUMNS",
    "apply_smote_train_only",
    "build_preprocessor",
    "compute_class_weight_config",
    "compute_file_sha256",
    "load_creditcard_dataset",
    "load_preprocessor",
    "prepare_splits",
    "run_eda_analysis",
    "run_imbalance_experiments",
    "save_preprocessing_artifacts",
]
