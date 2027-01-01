# IntelliGuard — Preprocessing Pipeline & Imbalance Experiments Report

**Generated:** 2026-12-29 10:40 UTC  
**Source Dataset:** `data/raw/creditcard.csv` (read-only)  
**SHA-256 Integrity Check:** `UNCHANGED (verified)`  
**SHA-256 Hash:** `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`

---

## 1. Pipeline Overview & Transformation Documentation

The preprocessing pipeline (`src/data_processing/preprocessing.py`) enforces strict separation between data preparation, training-only fitting, and untouched evaluation splits.

| Step | Action | Leakage-Prevention Rule |
| --- | --- | --- |
| 1. Load | Read-only CSV load & schema verification | Raw file checksum verified before & after |
| 2. Deduplicate | Drop exact duplicate rows (`keep='first'`) | Executed **before** splitting so identical rows cannot span train/val/test |
| 3. Separate | Extract `X` (`Time`, `V1`–`V28`, `Amount`) and `y` (`Class`) | Target never included in any feature transformer |
| 4. Stratified Split | 70% Train / 15% Validation / 15% Test (`random_state=42`) | Preserves original fraud rate across every split |
| 5. Scale `Time` | `RobustScaler` (`median/IQR`) | Fitted **only** on `X_train` |
| 6. Scale `Amount` | `log1p` → `RobustScaler` (`median/IQR`) | Handles zero values, heavy right skew & extreme outliers; fitted **only** on `X_train` |
| 7. `V1`–`V28` | `passthrough` (unchanged) | Treated strictly as anonymized numerical components with no assumed real-world meanings |
| 8. Resampling | Class weights vs. SMOTE experimented separately | SMOTE applied **only** to `X_train, y_train`; validation & test never resampled |

### Learned Training-Only Scaler Parameters

| Transformer | Center (Median) | Scale (IQR) |
| --- | ---: | ---: |
| `Time_robust_scaler` | `84,857.000000` | `85,098.500000` |
| `Amount_log1p_robust_scaler` | `3.138966` | `2.463663` |

---

## 2. Deduplication & Stratified Split Distributions

- **Rows before deduplication:** `284,807` (`492` fraud)
- **Exact duplicate rows removed before splitting:** `1,081` (`1,062` legitimate, `19` fraud)
- **Rows after deduplication:** `283,726` (`473` fraud)

| Split | Total Rows | Legitimate (`0`) | Fraudulent (`1`) | Fraud Rate (%) |
| --- | ---: | ---: | ---: | ---: |
| Source (post-dedup) | 283,726 | 283,253 | 473 | 0.1667% |
| **Train (70%)** | 198,608 | 198,277 | 331 | 0.1667% |
| **Validation (15%)** | 42,559 | 42,488 | 71 | 0.1668% |
| **Test (15%, untouched)** | 42,559 | 42,488 | 71 | 0.1668% |

---

## 3. Data Leakage Verification Checks

| Check | Result |
| --- | --- |
| All automated leakage checks passed | **`True`** |
| Index overlap (train∩val / train∩test / val∩test) | `0` / `0` / `0` |
| Exact feature-row overlap (train∩val / train∩test / val∩test) | `0` / `0` / `0` |
| `Time` scaler median matches `X_train` (vs. full ref) | `True` (`84857.0` vs. full `84692.5`) |
| `Amount` `log1p` scaler median matches `X_train` | `True` |
| Max fraud-rate deviation across splits (pct pts) | `0.000117` |
| Validation set untouched during SMOTE | `True` (`42,559` rows, `71` fraud) |
| Test set untouched during SMOTE | `True` (`42,559` rows, `71` fraud) |

---

## 4. Separate Imbalance Experiments: Class Weights vs. SMOTE

Probe model: `LogisticRegression(max_iter=1000, random_state=42)` (default threshold `0.5`)  
Computed from `X_train, y_train` only:
- **Scikit-learn balanced class weights:** `0 -> 0.500835`, `1 -> 300.0121`
- **XGBoost `scale_pos_weight`:** `599.0242`

### 4.1 Validation Set Performance (Original Distribution)

| Experiment | Training Split Size | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_unweighted` | 198,608 (331 fraud, 0.17%) | 0.6992 | 0.9656 | 0.8409 | 0.5211 | 0.6435 | TP=37, FP=7, FN=34 |
| `class_weights_balanced` | 198,608 (331 fraud, 0.17%) | 0.6951 | 0.9676 | 0.0496 | 0.8873 | 0.0940 | TP=63, FP=1206, FN=8 |
| `smote_ratio_0_1` | 218,104 (19,827 fraud, 9.09%) | 0.6914 | 0.9699 | 0.4126 | 0.8310 | 0.5514 | TP=59, FP=84, FN=12 |
| `smote_ratio_1_0` | 396,554 (198,277 fraud, 50.00%) | 0.6921 | 0.9690 | 0.0492 | 0.8873 | 0.0932 | TP=63, FP=1218, FN=8 |

### 4.2 Test Set Performance (Original Distribution, Untouched)

| Experiment | Training Split Size | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_unweighted` | 198,608 (331 fraud, 0.17%) | 0.7263 | 0.9635 | 0.8679 | 0.6479 | 0.7419 | TP=46, FP=7, FN=25 |
| `class_weights_balanced` | 198,608 (331 fraud, 0.17%) | 0.6805 | 0.9583 | 0.0545 | 0.8873 | 0.1028 | TP=63, FP=1092, FN=8 |
| `smote_ratio_0_1` | 218,104 (19,827 fraud, 9.09%) | 0.7059 | 0.9592 | 0.4014 | 0.8310 | 0.5413 | TP=59, FP=88, FN=12 |
| `smote_ratio_1_0` | 396,554 (198,277 fraud, 50.00%) | 0.6818 | 0.9556 | 0.0504 | 0.8873 | 0.0953 | TP=63, FP=1188, FN=8 |

### Interpretation Notes
- **Class weights vs. SMOTE (ratio `0.1` vs. `1.0`):** Notice how unweighted baseline has high precision but misses substantial fraud (lower recall). Balanced class weights and full SMOTE (`1.0`) boost **recall** strongly at the cost of significantly more **false positives** at the default `0.50` probability threshold — illustrating why **threshold tuning** and **PR-AUC** are essential during full model development.
- **No best strategy locked in prematurely:** Both `class_weights.json` and the train-only SMOTE datasets are saved separately so the upcoming model training stage (Logistic Regression, Random Forest, XGBoost) can benchmark them rigorously under identical splits.

---

## 5. Saved Artifacts

- Fitted preprocessing pipeline: `models/preprocessor.joblib`
- Preprocessing metadata & leakage audit: `models/preprocessor_metadata.json`
- Canonical processed splits (no SMOTE): `data/processed/splits_processed.npz`
- Class weights config (`train` only): `models/class_weights.json`
- Train-only SMOTE datasets (separate from canonical splits):
- `data/processed/train_smote_01.npz`
- `data/processed/train_smote_balanced.npz`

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
