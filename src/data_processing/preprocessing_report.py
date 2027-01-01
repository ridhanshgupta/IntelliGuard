"""Documentation generator for IntelliGuard preprocessing & imbalance experiments."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def save_experiment_json(
    payload: dict[str, Any],
    output_path: Path = Path("docs/preprocessing/imbalance_experiment_results.json"),
) -> Path:
    """Save structured preprocessing & experiment results as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _metrics_rows(experiments: list[dict[str, Any]], split_key: str) -> str:
    lines = []
    for item in experiments:
        m = item[split_key]
        cm = m["confusion_matrix"]
        tr = item["train_distribution"]
        lines.append(
            f"| `{item['experiment']}` | {tr['total']:,} ({tr['fraud']:,} fraud, {tr['fraud_pct']:.2f}%) "
            f"| {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
            f"| {m['f1']:.4f} | TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']} |"
        )
    return "\n".join(lines)


def build_preprocessing_report(
    split_metadata: dict[str, Any],
    leakage_checks: dict[str, Any],
    experiment_results: dict[str, Any],
    saved_artifacts: dict[str, Path],
    dataset_path: str,
    sha256_before: str,
    sha256_after: str,
) -> str:
    """Render comprehensive Markdown documentation of preprocessing transformations."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    dedup = split_metadata["deduplication"]
    dist = split_metadata["distributions"]
    scalers = split_metadata["scaler_parameters"]
    cw = experiment_results["class_weight_config"]
    holdout = experiment_results["holdout_integrity"]
    integrity_status = "UNCHANGED (verified)" if sha256_before == sha256_after else "MISMATCH"

    val_rows = _metrics_rows(experiment_results["experiments"], "validation_metrics")
    test_rows = _metrics_rows(experiment_results["experiments"], "test_metrics")

    smote_artifact_bullets = "\n".join(
        f"- `{p}`" for p in experiment_results["saved_smote_artifacts"]
    )

    return f"""# IntelliGuard — Preprocessing Pipeline & Imbalance Experiments Report

**Generated:** {generated_at}  
**Source Dataset:** `{dataset_path}` (read-only)  
**SHA-256 Integrity Check:** `{integrity_status}`  
**SHA-256 Hash:** `{sha256_before}`

---

## 1. Pipeline Overview & Transformation Documentation

The preprocessing pipeline (`src/data_processing/preprocessing.py`) enforces strict separation between data preparation, training-only fitting, and untouched evaluation splits.

| Step | Action | Leakage-Prevention Rule |
| --- | --- | --- |
| 1. Load | Read-only CSV load & schema verification | Raw file checksum verified before & after |
| 2. Deduplicate | Drop exact duplicate rows (`keep='first'`) | Executed **before** splitting so identical rows cannot span train/val/test |
| 3. Separate | Extract `X` (`Time`, `V1`–`V28`, `Amount`) and `y` (`Class`) | Target never included in any feature transformer |
| 4. Stratified Split | 70% Train / 15% Validation / 15% Test (`random_state={split_metadata['random_state']}`) | Preserves original fraud rate across every split |
| 5. Scale `Time` | `RobustScaler` (`median/IQR`) | Fitted **only** on `X_train` |
| 6. Scale `Amount` | `log1p` → `RobustScaler` (`median/IQR`) | Handles zero values, heavy right skew & extreme outliers; fitted **only** on `X_train` |
| 7. `V1`–`V28` | `passthrough` (unchanged) | Treated strictly as anonymized numerical components with no assumed real-world meanings |
| 8. Resampling | Class weights vs. SMOTE experimented separately | SMOTE applied **only** to `X_train, y_train`; validation & test never resampled |

### Learned Training-Only Scaler Parameters

| Transformer | Center (Median) | Scale (IQR) |
| --- | ---: | ---: |
| `Time_robust_scaler` | `{scalers['Time_robust_scaler']['center_median']:,.6f}` | `{scalers['Time_robust_scaler']['scale_iqr']:,.6f}` |
| `Amount_log1p_robust_scaler` | `{scalers['Amount_log1p_robust_scaler']['center_median_log1p']:,.6f}` | `{scalers['Amount_log1p_robust_scaler']['scale_iqr_log1p']:,.6f}` |

---

## 2. Deduplication & Stratified Split Distributions

- **Rows before deduplication:** `{dedup['rows_before']:,}` (`{dedup['fraud_before']:,}` fraud)
- **Exact duplicate rows removed before splitting:** `{dedup['rows_removed']:,}` (`{dedup['legitimate_removed']:,}` legitimate, `{dedup['fraud_removed']:,}` fraud)
- **Rows after deduplication:** `{dedup['rows_after']:,}` (`{dedup['fraud_after']:,}` fraud)

| Split | Total Rows | Legitimate (`0`) | Fraudulent (`1`) | Fraud Rate (%) |
| --- | ---: | ---: | ---: | ---: |
| Source (post-dedup) | {dist['source_post_dedup']['total']:,} | {dist['source_post_dedup']['legitimate']:,} | {dist['source_post_dedup']['fraud']:,} | {dist['source_post_dedup']['fraud_pct']:.4f}% |
| **Train (70%)** | {dist['train']['total']:,} | {dist['train']['legitimate']:,} | {dist['train']['fraud']:,} | {dist['train']['fraud_pct']:.4f}% |
| **Validation (15%)** | {dist['validation']['total']:,} | {dist['validation']['legitimate']:,} | {dist['validation']['fraud']:,} | {dist['validation']['fraud_pct']:.4f}% |
| **Test (15%, untouched)** | {dist['test']['total']:,} | {dist['test']['legitimate']:,} | {dist['test']['fraud']:,} | {dist['test']['fraud_pct']:.4f}% |

---

## 3. Data Leakage Verification Checks

| Check | Result |
| --- | --- |
| All automated leakage checks passed | **`{leakage_checks['all_passed']}`** |
| Index overlap (train∩val / train∩test / val∩test) | `{leakage_checks['index_overlap_train_val']}` / `{leakage_checks['index_overlap_train_test']}` / `{leakage_checks['index_overlap_val_test']}` |
| Exact feature-row overlap (train∩val / train∩test / val∩test) | `{leakage_checks['exact_row_overlap_train_val']}` / `{leakage_checks['exact_row_overlap_train_test']}` / `{leakage_checks['exact_row_overlap_val_test']}` |
| `Time` scaler median matches `X_train` (vs. full ref) | `{leakage_checks['time_scaler_fitted_on_train_only']}` (`{leakage_checks['time_scaler_train_median']}` vs. full `{leakage_checks['time_scaler_full_median_ref']}`) |
| `Amount` `log1p` scaler median matches `X_train` | `{leakage_checks['amount_scaler_fitted_on_train_only']}` |
| Max fraud-rate deviation across splits (pct pts) | `{leakage_checks['max_fraud_rate_deviation_pct_pts']:.6f}` |
| Validation set untouched during SMOTE | `{holdout['validation_untouched']}` (`{holdout['validation_total']:,}` rows, `{holdout['validation_fraud']:,}` fraud) |
| Test set untouched during SMOTE | `{holdout['test_untouched']}` (`{holdout['test_total']:,}` rows, `{holdout['test_fraud']:,}` fraud) |

---

## 4. Separate Imbalance Experiments: Class Weights vs. SMOTE

Probe model: `{experiment_results['probe_model']}` (default threshold `{experiment_results['decision_threshold']}`)  
Computed from `X_train, y_train` only:
- **Scikit-learn balanced class weights:** `0 -> {cw['sklearn_class_weight']['0']:.6f}`, `1 -> {cw['sklearn_class_weight']['1']:.4f}`
- **XGBoost `scale_pos_weight`:** `{cw['xgboost_scale_pos_weight']:.4f}`

### 4.1 Validation Set Performance (Original Distribution)

| Experiment | Training Split Size | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
{val_rows}

### 4.2 Test Set Performance (Original Distribution, Untouched)

| Experiment | Training Split Size | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
{test_rows}

### Interpretation Notes
- **Class weights vs. SMOTE (ratio `0.1` vs. `1.0`):** Notice how unweighted baseline has high precision but misses substantial fraud (lower recall). Balanced class weights and full SMOTE (`1.0`) boost **recall** strongly at the cost of significantly more **false positives** at the default `0.50` probability threshold — illustrating why **threshold tuning** and **PR-AUC** are essential during full model development.
- **No best strategy locked in prematurely:** Both `class_weights.json` and the train-only SMOTE datasets are saved separately so the upcoming model training stage (Logistic Regression, Random Forest, XGBoost) can benchmark them rigorously under identical splits.

---

## 5. Saved Artifacts

- Fitted preprocessing pipeline: `{saved_artifacts['preprocessor'].as_posix()}`
- Preprocessing metadata & leakage audit: `{saved_artifacts['metadata'].as_posix()}`
- Canonical processed splits (no SMOTE): `{saved_artifacts['processed_splits'].as_posix()}`
- Class weights config (`train` only): `models/class_weights.json`
- Train-only SMOTE datasets (separate from canonical splits):
{smote_artifact_bullets}

---

## 6. Usage Example

```python
import numpy as np
from src.data_processing.preprocessing import load_preprocessor

# For inference on raw incoming DataFrame (columns: Time, V1..V28, Amount)
preprocessor = load_preprocessor("models/preprocessor.joblib")
X_new_scaled = preprocessor.transform(new_transactions_df)

# For downstream model training on canonical untouched splits
data = np.load("data/processed/splits_processed.npz", allow_pickle=True)
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]
```
"""


def save_preprocessing_report(
    output_path: Path,
    **kwargs: Any,
) -> Path:
    """Write the rendered preprocessing Markdown report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = build_preprocessing_report(**kwargs)
    output_path.write_text(content, encoding="utf-8")
    return output_path
