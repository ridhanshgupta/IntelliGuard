"""Generate factual Markdown report and JSON summary of model comparisons."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def save_results_json(
    payload: dict[str, Any],
    output_path: Path = Path("docs/modeling/model_comparison_results.json"),
) -> Path:
    """Persist structured training and evaluation results as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _supervised_rows(results: list[dict[str, Any]], split_key: str) -> str:
    rows = []
    for r in results:
        m = r[split_key]
        cm = m["confusion_matrix"]
        rows.append(
            f"| `{r['run_id']}` | {r['model_family']} | `{r['strategy']}` "
            f"| `{m['threshold']:.4f}` | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} "
            f"| {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} "
            f"| TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']} | {r['train_seconds']:.1f}s |"
        )
    return "\n".join(rows)


def build_model_comparison_report(
    results: list[dict[str, Any]],
    selection: dict[str, Any],
    iso_result: dict[str, Any],
    saved_artifacts: dict[str, Path],
) -> str:
    """Render a strictly factual Markdown model comparison report."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    winner = selection["winner"]
    w_val = winner["validation_tuned"]
    w_test = winner["test_tuned"]
    w_test_05 = winner["test_default_0_5"]
    w_cm = w_test["confusion_matrix"]

    val_tuned_rows = _supervised_rows(results, "validation_tuned")
    test_tuned_rows = _supervised_rows(results, "test_tuned")
    test_default_rows = _supervised_rows(results, "test_default_0_5")

    iso_vn = iso_result["validation_native"]
    iso_tn = iso_result["test_native"]
    iso_tt = iso_result["test_tuned_threshold"]
    iso_cm = iso_tn["confusion_matrix"]
    iso_tcm = iso_tt["confusion_matrix"]

    return f"""# IntelliGuard — Model Training & Comparison Report

**Generated:** {generated_at}  
**Canonical Splits:** `data/processed/splits_processed.npz` (stratified 70% Train / 15% Validation / 15% Test)  
**Train-Only Resampling Split:** `data/processed/train_smote_01.npz` (`SMOTE`, `sampling_strategy=0.1`, training split only)  
**Selection Rule:** {selection['selection_criteria']}

---

## 1. Selected Production Model

- **Winner Run ID:** `{winner['run_id']}`
- **Model Family:** **{winner['model_family']}**
- **Imbalance Strategy:** `{winner['strategy']}`
- **Validation-Tuned Threshold:** `{winner['tuned_threshold']:.6f}`
- **Saved Artifact:** `{saved_artifacts['best_model'].as_posix()}`
- **Saved Metadata:** `{saved_artifacts['best_metadata'].as_posix()}`

| Split / Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1-Score | TP | FP | FN | TN | Accuracy *(ref only)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (tuned `{w_val['threshold']:.4f}`) | {w_val['pr_auc']:.4f} | {w_val['roc_auc']:.4f} | {w_val['precision']:.4f} | {w_val['recall']:.4f} | {w_val['f1']:.4f} | {w_val['confusion_matrix']['tp']} | {w_val['confusion_matrix']['fp']} | {w_val['confusion_matrix']['fn']} | {w_val['confusion_matrix']['tn']:,} | {w_val['accuracy_ref_only']:.4f} |
| Test (tuned `{w_test['threshold']:.4f}`) | {w_test['pr_auc']:.4f} | {w_test['roc_auc']:.4f} | {w_test['precision']:.4f} | {w_test['recall']:.4f} | {w_test['f1']:.4f} | {w_cm['tp']} | {w_cm['fp']} | {w_cm['fn']} | {w_cm['tn']:,} | {w_test['accuracy_ref_only']:.4f} |
| Test (default `0.5000`) | {w_test_05['pr_auc']:.4f} | {w_test_05['roc_auc']:.4f} | {w_test_05['precision']:.4f} | {w_test_05['recall']:.4f} | {w_test_05['f1']:.4f} | {w_test_05['confusion_matrix']['tp']} | {w_test_05['confusion_matrix']['fp']} | {w_test_05['confusion_matrix']['fn']} | {w_test_05['confusion_matrix']['tn']:,} | {w_test_05['accuracy_ref_only']:.4f} |

---

## 2. Supervised Model Comparison — Validation Split (Tuned Threshold)

| Run ID | Model Family | Strategy | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) | Fit Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
{val_tuned_rows}

---

## 3. Supervised Model Comparison — Untouched Test Split

### 3.1 Using Validation-Tuned Thresholds *(No Test Peeking)*

| Run ID | Model Family | Strategy | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) | Fit Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
{test_tuned_rows}

### 3.2 Using Default Threshold (`0.5000`)

| Run ID | Model Family | Strategy | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) | Fit Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
{test_default_rows}

![Precision-Recall Curves Comparison](figures/01_pr_curves_comparison.png)

![Supervised Metrics Comparison](figures/02_model_metrics_comparison.png)

![Confusion Matrices Best per Family](figures/03_confusion_matrices_supervised.png)

![Threshold Tradeoff Winner](figures/05_threshold_tradeoff_best_model.png)

---

## 4. Separate Evaluation: Isolation Forest (Unsupervised Anomaly Detection)

Isolation Forest was fitted on `X_train` **without target labels** (`uses_labels_during_training = False`, `contamination = {iso_result['hyperparameters']['contamination']}`) and evaluated separately from supervised classifiers.

| Evaluation Mode | Split | PR-AUC | ROC-AUC | Precision | Recall | F1-Score | TP | FP | FN | TN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native `predict()` | Validation | {iso_vn['pr_auc']:.4f} | {iso_vn['roc_auc']:.4f} | {iso_vn['precision']:.4f} | {iso_vn['recall']:.4f} | {iso_vn['f1']:.4f} | {iso_vn['confusion_matrix']['tp']} | {iso_vn['confusion_matrix']['fp']} | {iso_vn['confusion_matrix']['fn']} | {iso_vn['confusion_matrix']['tn']:,} |
| Native `predict()` | Test (untouched) | {iso_tn['pr_auc']:.4f} | {iso_tn['roc_auc']:.4f} | {iso_tn['precision']:.4f} | {iso_tn['recall']:.4f} | {iso_tn['f1']:.4f} | {iso_cm['tp']} | {iso_cm['fp']} | {iso_cm['fn']} | {iso_cm['tn']:,} |
| Val-tuned score thr (`{iso_result['tuned_score_threshold']:.4f}`) | Test (untouched) | {iso_tt['pr_auc']:.4f} | {iso_tt['roc_auc']:.4f} | {iso_tt['precision']:.4f} | {iso_tt['recall']:.4f} | {iso_tt['f1']:.4f} | {iso_tcm['tp']} | {iso_tcm['fp']} | {iso_tcm['fn']} | {iso_tcm['tn']:,} |

- **Saved Artifact:** `{saved_artifacts['isolation_forest'].as_posix()}` (stored separately from the primary supervised model).

![Isolation Forest Evaluation](figures/04_isolation_forest_evaluation.png)

---

## 5. Saved Artifacts

- Winning supervised model: `{saved_artifacts['best_model'].as_posix()}`
- Winning model metadata: `{saved_artifacts['best_metadata'].as_posix()}`
- Separate anomaly detector: `{saved_artifacts['isolation_forest'].as_posix()}`
- Full measured JSON results: `docs/modeling/model_comparison_results.json`
- Evaluation charts: `docs/modeling/figures/`
"""


def save_model_comparison_report(
    output_path: Path = Path("docs/modeling/model_comparison_report.md"),
    **kwargs: Any,
) -> Path:
    """Write the rendered Markdown report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_model_comparison_report(**kwargs), encoding="utf-8")
    return output_path
