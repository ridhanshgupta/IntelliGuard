"""Model training, imbalance-strategy comparison, and selection for IntelliGuard.

Supervised models evaluated across consistent stratified splits (70/15/15):
- Logistic Regression (unweighted, balanced class weights, train-only SMOTE 0.1)
- Random Forest (unweighted, balanced_subsample weights, train-only SMOTE 0.1)
- XGBoost (unweighted, scale_pos_weight, train-only SMOTE 0.1)

Unsupervised anomaly detection (evaluated separately):
- Isolation Forest (fitted on unlabeled ``X_train`` only; continuous anomaly
  score defined as ``-decision_function(X)`` so higher scores indicate higher
  anomaly likelihood).

Selection policy:
- Candidates are compared and selected strictly on **validation set** metrics
  (never peeking at test labels): primary ranking by validation PR-AUC
  (Average Precision), then validation F1 and false-positive count at the
  validation-tuned threshold. Untouched test metrics are reported honestly
  after selection.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.ml.evaluate import (
    compute_binary_prediction_metrics,
    compute_classification_metrics,
    find_best_f1_threshold,
)


def load_training_artifacts(
    canonical_splits_path: Path = Path("data/processed/splits_processed.npz"),
    smote_train_path: Path = Path("data/processed/train_smote_01.npz"),
    class_weights_path: Path = Path("models/class_weights.json"),
) -> dict[str, Any]:
    """Load canonical stratified splits, train-only SMOTE, and class weights."""
    splits = np.load(canonical_splits_path, allow_pickle=True)
    smote = np.load(smote_train_path, allow_pickle=True)
    class_weights_meta = json.loads(class_weights_path.read_text(encoding="utf-8"))

    cw_int = {
        int(k): float(v)
        for k, v in class_weights_meta["sklearn_class_weight"].items()
    }
    scale_pos_weight = float(class_weights_meta["xgboost_scale_pos_weight"])

    return {
        "X_train": splits["X_train"],
        "y_train": splits["y_train"],
        "X_val": splits["X_val"],
        "y_val": splits["y_val"],
        "X_test": splits["X_test"],
        "y_test": splits["y_test"],
        "feature_names": [str(f) for f in splits["feature_names"].tolist()],
        "X_train_smote": smote["X_train"],
        "y_train_smote": smote["y_train"],
        "sklearn_class_weight": cw_int,
        "xgboost_scale_pos_weight": scale_pos_weight,
    }


def _build_supervised_specs(
    sklearn_class_weight: dict[int, float],
    scale_pos_weight: float,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Define the symmetric 3-model x 3-strategy supervised experiment grid."""
    return [
        # --- Logistic Regression ---
        {
            "run_id": "logreg_unweighted",
            "model_family": "Logistic Regression",
            "strategy": "unweighted",
            "use_smote": False,
            "hyperparameters": {"max_iter": 1000, "random_state": random_state},
            "estimator": LogisticRegression(max_iter=1000, random_state=random_state),
        },
        {
            "run_id": "logreg_class_weight",
            "model_family": "Logistic Regression",
            "strategy": "class_weight",
            "use_smote": False,
            "hyperparameters": {
                "max_iter": 1000,
                "class_weight": {str(k): round(v, 4) for k, v in sklearn_class_weight.items()},
                "random_state": random_state,
            },
            "estimator": LogisticRegression(
                max_iter=1000,
                class_weight=sklearn_class_weight,
                random_state=random_state,
            ),
        },
        {
            "run_id": "logreg_smote_01",
            "model_family": "Logistic Regression",
            "strategy": "smote_0.1",
            "use_smote": True,
            "hyperparameters": {
                "max_iter": 1000,
                "resampling": "SMOTE(sampling_strategy=0.1, train only)",
                "random_state": random_state,
            },
            "estimator": LogisticRegression(max_iter=1000, random_state=random_state),
        },
        # --- Random Forest ---
        {
            "run_id": "rf_unweighted",
            "model_family": "Random Forest",
            "strategy": "unweighted",
            "use_smote": False,
            "hyperparameters": {
                "n_estimators": 200,
                "max_depth": 16,
                "min_samples_leaf": 2,
                "random_state": random_state,
            },
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state,
            ),
        },
        {
            "run_id": "rf_class_weight",
            "model_family": "Random Forest",
            "strategy": "class_weight",
            "use_smote": False,
            "hyperparameters": {
                "n_estimators": 200,
                "max_depth": 16,
                "min_samples_leaf": 2,
                "class_weight": "balanced_subsample",
                "random_state": random_state,
            },
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=random_state,
            ),
        },
        {
            "run_id": "rf_smote_01",
            "model_family": "Random Forest",
            "strategy": "smote_0.1",
            "use_smote": True,
            "hyperparameters": {
                "n_estimators": 200,
                "max_depth": 16,
                "min_samples_leaf": 2,
                "resampling": "SMOTE(sampling_strategy=0.1, train only)",
                "random_state": random_state,
            },
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=random_state,
            ),
        },
        # --- XGBoost ---
        {
            "run_id": "xgb_unweighted",
            "model_family": "XGBoost",
            "strategy": "unweighted",
            "use_smote": False,
            "hyperparameters": {
                "n_estimators": 300,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "eval_metric": "aucpr",
                "tree_method": "hist",
                "random_state": random_state,
            },
            "estimator": XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=random_state,
            ),
        },
        {
            "run_id": "xgb_class_weight",
            "model_family": "XGBoost",
            "strategy": "class_weight",
            "use_smote": False,
            "hyperparameters": {
                "n_estimators": 300,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "scale_pos_weight": round(scale_pos_weight, 4),
                "eval_metric": "aucpr",
                "tree_method": "hist",
                "random_state": random_state,
            },
            "estimator": XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=random_state,
            ),
        },
        {
            "run_id": "xgb_smote_01",
            "model_family": "XGBoost",
            "strategy": "smote_0.1",
            "use_smote": True,
            "hyperparameters": {
                "n_estimators": 300,
                "max_depth": 5,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "resampling": "SMOTE(sampling_strategy=0.1, train only)",
                "eval_metric": "aucpr",
                "tree_method": "hist",
                "random_state": random_state,
            },
            "estimator": XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="aucpr",
                tree_method="hist",
                n_jobs=-1,
                random_state=random_state,
            ),
        },
    ]


def train_and_evaluate_supervised(
    data: dict[str, Any],
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, np.ndarray]]:
    """Train all supervised variants and record validation & untouched test metrics."""
    specs = _build_supervised_specs(
        sklearn_class_weight=data["sklearn_class_weight"],
        scale_pos_weight=data["xgboost_scale_pos_weight"],
        random_state=random_state,
    )

    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    test_probs_map: dict[str, np.ndarray] = {}
    val_probs_map: dict[str, np.ndarray] = {}

    for spec in specs:
        run_id = spec["run_id"]
        estimator = spec["estimator"]
        X_tr = data["X_train_smote"] if spec["use_smote"] else data["X_train"]
        y_tr = data["y_train_smote"] if spec["use_smote"] else data["y_train"]

        print(f"      Training {run_id} ({len(y_tr):,} rows)...")
        t0 = time.perf_counter()
        estimator.fit(X_tr, y_tr)
        train_seconds = time.perf_counter() - t0

        val_probs = estimator.predict_proba(X_val)[:, 1]
        test_probs = estimator.predict_proba(X_test)[:, 1]

        # Threshold tuned strictly on validation set (zero test leakage)
        tuned = find_best_f1_threshold(y_val, val_probs)
        tuned_threshold = tuned["threshold"]

        val_default = compute_classification_metrics(y_val, val_probs, threshold=0.5)
        val_tuned = compute_classification_metrics(y_val, val_probs, threshold=tuned_threshold)
        test_default = compute_classification_metrics(y_test, test_probs, threshold=0.5)
        test_tuned = compute_classification_metrics(y_test, test_probs, threshold=tuned_threshold)

        fitted_models[run_id] = estimator
        test_probs_map[run_id] = test_probs
        val_probs_map[run_id] = val_probs

        results.append(
            {
                "run_id": run_id,
                "model_family": spec["model_family"],
                "strategy": spec["strategy"],
                "train_samples": int(len(y_tr)),
                "train_fraud_samples": int((y_tr == 1).sum()),
                "train_seconds": round(float(train_seconds), 2),
                "hyperparameters": spec["hyperparameters"],
                "tuned_threshold": round(float(tuned_threshold), 6),
                "validation_default_0_5": val_default,
                "validation_tuned": val_tuned,
                "test_default_0_5": test_default,
                "test_tuned": test_tuned,
            }
        )

    return results, fitted_models, {
        "test_probs": test_probs_map,
        "val_probs": val_probs_map,
    }


def train_and_evaluate_isolation_forest(
    data: dict[str, Any],
    random_state: int = 42,
) -> tuple[dict[str, Any], IsolationForest, np.ndarray, np.ndarray]:
    """Train and evaluate Isolation Forest separately as an unsupervised detector.

    Labels ``y_train`` are NOT passed to ``fit()``. Anomaly scores are negated
    ``decision_function`` values so higher scores mean more anomalous.
    """
    X_train = data["X_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    estimated_contamination = float(np.mean(data["y_train"]))

    print(
        f"      Training Isolation Forest (unsupervised, "
        f"contamination={estimated_contamination:.5f})..."
    )
    iso = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination=estimated_contamination,
        n_jobs=-1,
        random_state=random_state,
    )
    t0 = time.perf_counter()
    iso.fit(X_train)
    train_seconds = time.perf_counter() - t0

    # Higher score = more anomalous
    val_scores = -iso.decision_function(X_val)
    test_scores = -iso.decision_function(X_test)

    # Native Isolation Forest threshold predictions (-1 -> fraud=1, 1 -> legit=0)
    val_native_pred = (iso.predict(X_val) == -1).astype(int)
    test_native_pred = (iso.predict(X_test) == -1).astype(int)

    val_native_metrics = compute_binary_prediction_metrics(y_val, val_native_pred, val_scores)
    test_native_metrics = compute_binary_prediction_metrics(y_test, test_native_pred, test_scores)

    # Optional score-threshold tuning on validation set strictly for diagnostic comparison
    tuned = find_best_f1_threshold(y_val, val_scores)
    val_tuned_metrics = compute_classification_metrics(y_val, val_scores, threshold=tuned["threshold"])
    test_tuned_metrics = compute_classification_metrics(y_test, test_scores, threshold=tuned["threshold"])

    result = {
        "model_family": "Isolation Forest (Unsupervised Anomaly Detection)",
        "evaluated_separately": True,
        "uses_labels_during_training": False,
        "train_samples": int(len(X_train)),
        "train_seconds": round(float(train_seconds), 2),
        "hyperparameters": {
            "n_estimators": 200,
            "max_samples": 256,
            "contamination": round(estimated_contamination, 6),
            "random_state": random_state,
        },
        "validation_native": val_native_metrics,
        "test_native": test_native_metrics,
        "tuned_score_threshold": round(float(tuned["threshold"]), 6),
        "validation_tuned_threshold": val_tuned_metrics,
        "test_tuned_threshold": test_tuned_metrics,
    }
    return result, iso, val_scores, test_scores


def select_best_model(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the best supervised model strictly using validation metrics.

    Selection criteria prioritize fraud detection quality and false-positive
    trade-off:
    1. Validation PR-AUC (Average Precision) — primary threshold-independent metric.
    2. Validation F1-score at validation-tuned threshold.
    3. Fewer validation false positives (higher precision).
    """
    ranked = sorted(
        results,
        key=lambda r: (
            r["validation_tuned"]["pr_auc"],
            r["validation_tuned"]["f1"],
            -r["validation_tuned"]["confusion_matrix"]["fp"],
        ),
        reverse=True,
    )
    winner = ranked[0]
    best_per_family: dict[str, dict[str, Any]] = {}
    for item in ranked:
        fam = item["model_family"]
        if fam not in best_per_family:
            best_per_family[fam] = item

    return {
        "winner_run_id": winner["run_id"],
        "winner": winner,
        "validation_ranking": [r["run_id"] for r in ranked],
        "best_per_family": best_per_family,
        "selection_criteria": (
            "Ranked strictly on validation split: (1) PR-AUC (Average Precision), "
            "(2) F1-score at validation-tuned threshold, (3) fewer validation false positives. "
            "Accuracy is excluded from selection."
        ),
    }


def save_model_artifacts(
    selection: dict[str, Any],
    fitted_models: dict[str, Any],
    iso_model: IsolationForest,
    feature_names: list[str],
    best_model_path: Path = Path("models/best_fraud_model.joblib"),
    best_metadata_path: Path = Path("models/best_model_metadata.json"),
    iso_model_path: Path = Path("models/isolation_forest.joblib"),
) -> dict[str, Path]:
    """Persist the winning supervised model, metadata JSON, and Isolation Forest."""
    best_model_path.parent.mkdir(parents=True, exist_ok=True)

    winner = selection["winner"]
    winner_id = winner["run_id"]
    joblib.dump(fitted_models[winner_id], best_model_path)
    joblib.dump(iso_model, iso_model_path)

    metadata = {
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_run_id": winner_id,
        "model_family": winner["model_family"],
        "imbalance_strategy": winner["strategy"],
        "hyperparameters": winner["hyperparameters"],
        "selected_threshold": winner["tuned_threshold"],
        "selection_criteria": selection["selection_criteria"],
        "feature_order": feature_names,
        "preprocessor_path": "models/preprocessor.joblib",
        "model_artifact_path": best_model_path.as_posix(),
        "validation_metrics_tuned": winner["validation_tuned"],
        "test_metrics_tuned": winner["test_tuned"],
        "test_metrics_default_0_5": winner["test_default_0_5"],
    }
    best_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "best_model": best_model_path,
        "best_metadata": best_metadata_path,
        "isolation_forest": iso_model_path,
    }
