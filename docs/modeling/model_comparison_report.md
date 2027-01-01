# IntelliGuard — Model Training & Comparison Report

**Generated:** 2026-12-29 10:47 UTC  
**Canonical Splits:** `data/processed/splits_processed.npz` (stratified 70% Train / 15% Validation / 15% Test)  
**Train-Only Resampling Split:** `data/processed/train_smote_01.npz` (`SMOTE`, `sampling_strategy=0.1`, training split only)  
**Selection Rule:** Ranked strictly on validation split: (1) PR-AUC (Average Precision), (2) F1-score at validation-tuned threshold, (3) fewer validation false positives. Accuracy is excluded from selection.

---

## 1. Selected Production Model

- **Winner Run ID:** `rf_class_weight`
- **Model Family:** **Random Forest**
- **Imbalance Strategy:** `class_weight`
- **Validation-Tuned Threshold:** `0.369763`
- **Saved Artifact:** `models/best_fraud_model.joblib`
- **Saved Metadata:** `models/best_model_metadata.json`

| Split / Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1-Score | TP | FP | FN | TN | Accuracy *(ref only)* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (tuned `0.3698`) | 0.8525 | 0.9579 | 0.9643 | 0.7606 | 0.8504 | 54 | 2 | 17 | 42,486 | 0.9996 |
| Test (tuned `0.3698`) | 0.8011 | 0.9454 | 0.8594 | 0.7746 | 0.8148 | 55 | 9 | 16 | 42,479 | 0.9994 |
| Test (default `0.5000`) | 0.8011 | 0.9454 | 0.9153 | 0.7606 | 0.8308 | 54 | 5 | 17 | 42,483 | 0.9995 |

---

## 2. Supervised Model Comparison — Validation Split (Tuned Threshold)

| Run ID | Model Family | Strategy | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) | Fit Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `logreg_unweighted` | Logistic Regression | `unweighted` | `0.0590` | 0.6992 | 0.9656 | 0.7971 | 0.7746 | 0.7857 | TP=55, FP=14, FN=16 | 0.6s |
| `logreg_class_weight` | Logistic Regression | `class_weight` | `1.0000` | 0.6951 | 0.9676 | 0.8889 | 0.7887 | 0.8358 | TP=56, FP=7, FN=15 | 0.7s |
| `logreg_smote_01` | Logistic Regression | `smote_0.1` | `0.9532` | 0.6914 | 0.9699 | 0.8235 | 0.7887 | 0.8058 | TP=56, FP=12, FN=15 | 0.8s |
| `rf_unweighted` | Random Forest | `unweighted` | `0.5052` | 0.8277 | 0.9738 | 0.9825 | 0.7887 | 0.8750 | TP=56, FP=1, FN=15 | 81.5s |
| `rf_class_weight` | Random Forest | `class_weight` | `0.3698` | 0.8525 | 0.9579 | 0.9643 | 0.7606 | 0.8504 | TP=54, FP=2, FN=17 | 21.0s |
| `rf_smote_01` | Random Forest | `smote_0.1` | `0.3830` | 0.8455 | 0.9742 | 0.9194 | 0.8028 | 0.8571 | TP=57, FP=5, FN=14 | 37.6s |
| `xgb_unweighted` | XGBoost | `unweighted` | `0.3831` | 0.8363 | 0.9758 | 0.9821 | 0.7746 | 0.8661 | TP=55, FP=1, FN=16 | 14.4s |
| `xgb_class_weight` | XGBoost | `class_weight` | `0.3745` | 0.8467 | 0.9757 | 0.8806 | 0.8310 | 0.8551 | TP=59, FP=8, FN=12 | 23.9s |
| `xgb_smote_01` | XGBoost | `smote_0.1` | `0.7817` | 0.8066 | 0.9776 | 0.9818 | 0.7606 | 0.8571 | TP=54, FP=1, FN=17 | 28.9s |

---

## 3. Supervised Model Comparison — Untouched Test Split

### 3.1 Using Validation-Tuned Thresholds *(No Test Peeking)*

| Run ID | Model Family | Strategy | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) | Fit Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `logreg_unweighted` | Logistic Regression | `unweighted` | `0.0590` | 0.7263 | 0.9635 | 0.7432 | 0.7746 | 0.7586 | TP=55, FP=19, FN=16 | 0.6s |
| `logreg_class_weight` | Logistic Regression | `class_weight` | `1.0000` | 0.6805 | 0.9583 | 0.7971 | 0.7746 | 0.7857 | TP=55, FP=14, FN=16 | 0.7s |
| `logreg_smote_01` | Logistic Regression | `smote_0.1` | `0.9532` | 0.7059 | 0.9592 | 0.7746 | 0.7746 | 0.7746 | TP=55, FP=16, FN=16 | 0.8s |
| `rf_unweighted` | Random Forest | `unweighted` | `0.5052` | 0.7918 | 0.9678 | 0.9322 | 0.7746 | 0.8462 | TP=55, FP=4, FN=16 | 81.5s |
| `rf_class_weight` | Random Forest | `class_weight` | `0.3698` | 0.8011 | 0.9454 | 0.8594 | 0.7746 | 0.8148 | TP=55, FP=9, FN=16 | 21.0s |
| `rf_smote_01` | Random Forest | `smote_0.1` | `0.3830` | 0.8132 | 0.9824 | 0.8116 | 0.7887 | 0.8000 | TP=56, FP=13, FN=15 | 37.6s |
| `xgb_unweighted` | XGBoost | `unweighted` | `0.3831` | 0.8112 | 0.9711 | 0.9474 | 0.7606 | 0.8438 | TP=54, FP=3, FN=17 | 14.4s |
| `xgb_class_weight` | XGBoost | `class_weight` | `0.3745` | 0.7978 | 0.9624 | 0.7632 | 0.8169 | 0.7891 | TP=58, FP=18, FN=13 | 23.9s |
| `xgb_smote_01` | XGBoost | `smote_0.1` | `0.7817` | 0.7819 | 0.9721 | 0.8710 | 0.7606 | 0.8120 | TP=54, FP=8, FN=17 | 28.9s |

### 3.2 Using Default Threshold (`0.5000`)

| Run ID | Model Family | Strategy | Threshold | PR-AUC | ROC-AUC | Precision | Recall | F1 | Confusion Matrix (Fraud) | Fit Time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `logreg_unweighted` | Logistic Regression | `unweighted` | `0.5000` | 0.7263 | 0.9635 | 0.8679 | 0.6479 | 0.7419 | TP=46, FP=7, FN=25 | 0.6s |
| `logreg_class_weight` | Logistic Regression | `class_weight` | `0.5000` | 0.6805 | 0.9583 | 0.0545 | 0.8873 | 0.1028 | TP=63, FP=1092, FN=8 | 0.7s |
| `logreg_smote_01` | Logistic Regression | `smote_0.1` | `0.5000` | 0.7059 | 0.9592 | 0.4014 | 0.8310 | 0.5413 | TP=59, FP=88, FN=12 | 0.8s |
| `rf_unweighted` | Random Forest | `unweighted` | `0.5000` | 0.7918 | 0.9678 | 0.9322 | 0.7746 | 0.8462 | TP=55, FP=4, FN=16 | 81.5s |
| `rf_class_weight` | Random Forest | `class_weight` | `0.5000` | 0.8011 | 0.9454 | 0.9153 | 0.7606 | 0.8308 | TP=54, FP=5, FN=17 | 21.0s |
| `rf_smote_01` | Random Forest | `smote_0.1` | `0.5000` | 0.8132 | 0.9824 | 0.8730 | 0.7746 | 0.8209 | TP=55, FP=8, FN=16 | 37.6s |
| `xgb_unweighted` | XGBoost | `unweighted` | `0.5000` | 0.8112 | 0.9711 | 0.9464 | 0.7465 | 0.8346 | TP=53, FP=3, FN=18 | 14.4s |
| `xgb_class_weight` | XGBoost | `class_weight` | `0.5000` | 0.7978 | 0.9624 | 0.8382 | 0.8028 | 0.8201 | TP=57, FP=11, FN=14 | 23.9s |
| `xgb_smote_01` | XGBoost | `smote_0.1` | `0.5000` | 0.7819 | 0.9721 | 0.7887 | 0.7887 | 0.7887 | TP=56, FP=15, FN=15 | 28.9s |

![Precision-Recall Curves Comparison](figures/01_pr_curves_comparison.png)

![Supervised Metrics Comparison](figures/02_model_metrics_comparison.png)

![Confusion Matrices Best per Family](figures/03_confusion_matrices_supervised.png)

![Threshold Tradeoff Winner](figures/05_threshold_tradeoff_best_model.png)

---

## 4. Separate Evaluation: Isolation Forest (Unsupervised Anomaly Detection)

Isolation Forest was fitted on `X_train` **without target labels** (`uses_labels_during_training = False`, `contamination = 0.001667`) and evaluated separately from supervised classifiers.

| Evaluation Mode | Split | PR-AUC | ROC-AUC | Precision | Recall | F1-Score | TP | FP | FN | TN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native `predict()` | Validation | 0.1051 | 0.9313 | 0.2000 | 0.1972 | 0.1986 | 14 | 56 | 57 | 42,432 |
| Native `predict()` | Test (untouched) | 0.1634 | 0.9582 | 0.2561 | 0.2958 | 0.2745 | 21 | 61 | 50 | 42,427 |
| Val-tuned score thr (`-0.0165`) | Test (untouched) | 0.1634 | 0.9582 | 0.2288 | 0.3803 | 0.2857 | 27 | 91 | 44 | 42,397 |

- **Saved Artifact:** `models/isolation_forest.joblib` (stored separately from the primary supervised model).

![Isolation Forest Evaluation](figures/04_isolation_forest_evaluation.png)

---

## 5. Saved Artifacts

- Winning supervised model: `models/best_fraud_model.joblib`
- Winning model metadata: `models/best_model_metadata.json`
- Separate anomaly detector: `models/isolation_forest.joblib`
- Full measured JSON results: `docs/modeling/model_comparison_results.json`
- Evaluation charts: `docs/modeling/figures/`
