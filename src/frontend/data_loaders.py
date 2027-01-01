"""Read-only loaders for actual saved model, evaluation, and SHAP artifacts.

No hardcoded dummy statistics are defined anywhere in this module; missing
artifacts return ``None`` so views can display clear empty states.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_processing.preprocessing import ORDERED_FEATURE_COLUMNS

MODEL_RESULTS_PATH = Path("docs/modeling/model_comparison_results.json")
MODEL_METADATA_PATH = Path("models/best_model_metadata.json")
GLOBAL_SHAP_PATH = Path("docs/explainability/global_feature_importance.json")
SAMPLE_SHAP_PATH = Path("docs/explainability/sample_explanations.json")
BEESWARM_IMAGE_PATH = Path("docs/explainability/figures/02_shap_beeswarm_summary.png")
PR_CURVES_IMAGE_PATH = Path("docs/modeling/figures/01_pr_curves_comparison.png")
RAW_DATASET_PATH = Path("data/raw/creditcard.csv")


def _load_json_if_exists(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_model_comparison_results(path: Path = MODEL_RESULTS_PATH) -> dict[str, Any] | None:
    return _load_json_if_exists(path)


def load_best_model_metadata(path: Path = MODEL_METADATA_PATH) -> dict[str, Any] | None:
    return _load_json_if_exists(path)


def load_global_shap(path: Path = GLOBAL_SHAP_PATH) -> dict[str, Any] | None:
    return _load_json_if_exists(path)


def load_sample_explanations(path: Path = SAMPLE_SHAP_PATH) -> list[dict[str, Any]] | None:
    return _load_json_if_exists(path)


def load_real_example_transaction(
    target_class: int,
    row_offset: int = 0,
    csv_path: Path = RAW_DATASET_PATH,
) -> dict[str, float] | None:
    """Read a real transaction row from ``creditcard.csv`` for interactive testing.

    Strictly read-only; returns ``None`` if the raw file is unavailable.
    """
    if not csv_path.exists():
        return None
    # Use context manager so the CSV reader closes cleanly on early return
    matched = 0
    with pd.read_csv(csv_path, chunksize=25_000) as reader:
        for chunk in reader:
            subset = chunk[chunk["Class"] == target_class]
            if len(subset) > row_offset - matched:
                row = subset.iloc[row_offset - matched]
                return {col: float(row[col]) for col in ORDERED_FEATURE_COLUMNS}
            matched += len(subset)
    return None
