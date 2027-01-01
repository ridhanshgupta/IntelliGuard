# IntelliGuard — Exploratory Data Analysis (EDA) Report

**Generated:** 2026-12-29 10:34 UTC  
**Source Dataset:** `data/raw/creditcard.csv` (read-only)  
**SHA-256 Integrity Check:** `UNCHANGED (verified)`  
**SHA-256 Hash:** `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`

> **Important Note on Anonymized Features:**  
> Columns `V1`–`V28` are anonymized numerical variables (no real-world names or definitions are provided in the dataset). All findings below treat them strictly as anonymous statistical features without assuming any domain meaning.

---

## 1. Executive Summary

- **Dataset size:** `284,807` transactions × `31` columns (`67.36 MB` in memory).
- **Missing & infinite values:** `0` missing cells and `0` infinite values across all columns.
- **Exact duplicate rows:** `1,081` redundant duplicates (`0.380%` of rows), including `1,062` legitimate and `19` fraudulent copies.
- **Severe class imbalance:** `284,315` legitimate (`99.8273%`) vs. `492` fraudulent (`0.1727%`) — approximately **577.9 : 1**.
- **Naive accuracy trap:** Always predicting *Legitimate* would achieve **99.8273%** accuracy while catching **0%** of fraud.
- **Strongest linear signals:** Highest magnitude correlations with `Class` occur among anonymized components (`V17`, `V14`, `V12`, etc.), while `Amount` and `Time` exhibit very weak raw linear correlation with `Class`.

---

## 2. Dataset Overview & Schema

| Property | Value |
| --- | --- |
| Rows | 284,807 |
| Columns | 31 |
| Anonymized Features (`V1`–`V28`) | 28 |
| Non-anonymized Columns | `Time`, `Amount`, `Class` |
| Data Types | `{'float64': 30, 'int64': 1}` |
| Memory Footprint | 67.36 MB |

---

## 3. Data Quality: Missing Values & Duplicates

- **Missing (`NaN`) cells:** `0` (columns affected: `0`).
- **Infinite cells:** `0` (columns affected: `0`).
- **Redundant exact duplicate rows (`keep='first'`):** `1,081` (`0.380%`).
- **Total rows participating in duplicate groups (`keep=False`):** `1,854`.
- **Unique rows if exact duplicates are removed:** `283,726`.
- **Feature-only duplicates (`V1`–`V28`, `Time`, `Amount`):** `1,081` (conflicting-label groups: `0`).

| Class | Redundant Duplicate Rows | % of Class |
| --- | ---: | ---: |
| Legitimate (`Class=0`) | 1,062 | 0.3735% |
| Fraudulent (`Class=1`) | 19 | 3.8618% |

> **Modeling note:** The raw CSV is never modified. During downstream ML preprocessing, exact duplicate rows should be explicitly evaluated and deduplicated **before** train/validation/test splitting so identical transactions do not leak across splits and inflate evaluation metrics.

![Data Quality & Duplicate Summary](figures/02_data_quality_summary.png)

---

## 4. Class Imbalance Analysis

| Class | Count | Share (%) |
| --- | ---: | ---: |
| Legitimate (`Class=0`) | 284,315 | 99.8273% |
| Fraudulent (`Class=1`) | 492 | 0.1727% |
| **Total** | **284,807** | **100.0000%** |

- **Imbalance ratio (Legitimate : Fraudulent):** `577.88 : 1`
- **Metric guidance:** Standard accuracy is misleading here. Downstream modeling should prioritize **PR-AUC (Average Precision)**, **Recall**, **Precision**, **F1-score**, and threshold-tuned business cost metrics alongside ROC-AUC.

![Class Imbalance](figures/01_class_imbalance.png)

---

## 5. Transaction `Amount` Analysis

| Statistic | Overall | Legitimate (`Class=0`) | Fraudulent (`Class=1`) |
| --- | ---: | ---: | ---: |
| Count | 284,807 | 284,315 | 492 |
| Mean | 88.3496 | 88.2910 | 122.2113 |
| Std Dev | 250.1201 | 250.1051 | 256.6833 |
| Min | 0.0000 | 0.0000 | 0.0000 |
| Q1 (25%) | 5.6000 | 5.6500 | 1.0000 |
| Median (50%) | 22.0000 | 22.0000 | 9.2500 |
| Q3 (75%) | 77.1650 | 77.0500 | 105.8900 |
| 95th Pct | 365.0000 | 364.4090 | 640.9050 |
| 99th Pct | 1,017.9700 | 1,016.9664 | 1,357.4279 |
| Max | 25,691.1600 | 25,691.1600 | 2,125.8700 |
| IQR | 71.5650 | 71.4000 | 104.8900 |
| Skewness | 16.9777 | 17.0031 | 3.7545 |
| IQR Outliers | 31,904 (11.20%) | 31,862 (11.21%) | 69 (14.02%) |

- **Total monetary volume:** `25,162,590.01` (Legitimate: `25,102,462.04` | Fraudulent: `60,127.97` — `0.2390%` of total value).
- **Zero-amount transactions:** `1,825` overall — `1,798` legitimate (`0.6324%` of legit) vs. `27` fraudulent (`5.4878%` of fraud).
- **Distribution shape:** `Amount` is strongly right-skewed for both classes; median fraud amount (`9.25`) is **lower** than median legitimate amount (`22.00`), while mean fraud amount (`122.21`) is **higher** than mean legitimate amount (`88.29`), reflecting a heavier upper tail inside the fraud subset (`Q3 = 105.89` vs. `77.05`).
- **Note on units:** The dataset does not specify currency; values are reported in raw dataset units.

### Fraud Rate by `Amount` Bucket

| Amount Bucket | Total Txns | Fraud Txns | Fraud Rate (%) |
| --- | ---: | ---: | ---: |
| `0.00` | 1,825 | 27 | 1.4795% |
| `(0, 1]` | 28,667 | 154 | 0.5372% |
| `(1, 10]` | 69,772 | 68 | 0.0975% |
| `(10, 50]` | 90,781 | 57 | 0.0628% |
| `(50, 100]` | 37,254 | 56 | 0.1503% |
| `(100, 250]` | 33,873 | 56 | 0.1653% |
| `(250, 500]` | 13,493 | 39 | 0.2890% |
| `(500, 1000]` | 6,202 | 26 | 0.4192% |
| `>1000` | 2,940 | 9 | 0.3061% |

![Amount Distributions](figures/03_amount_distribution.png)

---

## 6. Temporal (`Time`) Analysis

- **Time range:** `0` s to `172,792` s (`48.00` hours elapsed).
- **Lowest transaction volume hour (relative 24h cycle):** Hour `04` (`2,209` txns, `23` fraud, fraud rate `1.0412%`).
- **Highest transaction volume hour:** Hour `21` (`17,703` txns, `16` fraud, fraud rate `0.0904%`).
- **Peak fraud-rate hour:** Hour `02` (`1.7127%`, `57` of `3,328` txns).
- **Peak fraud-count hour:** Hour `02` (`57` fraud txns out of `3,328`).
- **Caveat:** `Time` records seconds elapsed since the first transaction in the dataset, not an absolute wall-clock timestamp or timezone.

### Day 1 vs. Day 2 Comparison

| Window | Total Txns | Fraud Txns | Fraud Rate (%) |
| --- | ---: | ---: | ---: |
| Day 1 (0–24h) | 144,786 | 281 | 0.1941% |
| Day 2 (24–48h+) | 140,021 | 211 | 0.1507% |

![Temporal Patterns](figures/04_time_distribution.png)

![Amount vs Time and Buckets](figures/08_amount_vs_time_and_buckets.png)

---

## 7. Correlations & Statistical Patterns

### 7.1 Strongest Correlations with `Class` (Top 10 by |Pearson r|)

| Feature | Pearson `r` | Spearman `ρ` |
| --- | ---: | ---: |
| `V17` | `-0.3265` | `-0.0443` |
| `V14` | `-0.3025` | `-0.0646` |
| `V12` | `-0.2606` | `-0.0629` |
| `V10` | `-0.2169` | `-0.0596` |
| `V16` | `-0.1965` | `-0.0499` |
| `V3` | `-0.1930` | `-0.0593` |
| `V7` | `-0.1873` | `-0.0483` |
| `V11` | `+0.1549` | `+0.0601` |
| `V4` | `+0.1334` | `+0.0630` |
| `V18` | `-0.1115` | `-0.0349` |

### 7.2 Strongest Negative vs. Positive Linear Correlations with `Class`

| Top Negative Feature | Pearson `r` |
| --- | ---: |
| `V17` | `-0.3265` |
| `V14` | `-0.3025` |
| `V12` | `-0.2606` |
| `V10` | `-0.2169` |
| `V16` | `-0.1965` |
| `V3` | `-0.1930` |
| `V7` | `-0.1873` |
| `V18` | `-0.1115` |

| Top Positive Feature | Pearson `r` |
| --- | ---: |
| `V11` | `+0.1549` |
| `V4` | `+0.1334` |
| `V2` | `+0.0913` |
| `V21` | `+0.0404` |
| `V19` | `+0.0348` |
| `V20` | `+0.0201` |
| `V8` | `+0.0199` |
| `V27` | `+0.0176` |

![Pearson Correlation with Class](figures/05_correlation_with_class.png)

### 7.3 Inter-Feature Relationships & Orthogonality

- **Max absolute Pearson correlation among `V1`–`V28`:** `0.000000` (confirming `V1`–`V28` are practically orthogonal/uncorrelated overall).
- **Non-target feature pairs with `|r| >= 0.25`:**

| Feature A | Feature B | Pearson `r` |
| --- | --- | ---: |
| `V2` | `Amount` | `-0.5314` |
| `Time` | `V3` | `-0.4196` |
| `V7` | `Amount` | `+0.3973` |
| `V5` | `Amount` | `-0.3864` |
| `V20` | `Amount` | `+0.3394` |

![Correlation Heatmaps](figures/06_correlation_heatmap.png)

### 7.4 Top 10 Features Ranked by Standardized Mean Shift (`|Cohen's d|`)

| Feature | Legit Mean | Fraud Mean | Legit Median | Fraud Median | Cohen's `d` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `V14` | +0.0121 | -6.9717 | +0.0519 | -6.7297 | `-2.2591` |
| `V4` | -0.0079 | +4.5420 | -0.0224 | +4.1771 | `+2.0133` |
| `V11` | -0.0066 | +3.8002 | -0.0349 | +3.5862 | `+1.8822` |
| `V12` | +0.0108 | -6.2594 | +0.1417 | -5.5025 | `-1.8670` |
| `V10` | +0.0098 | -5.6769 | -0.0919 | -4.5788 | `-1.6061` |
| `V16` | +0.0072 | -4.1399 | +0.0674 | -3.5498 | `-1.4824` |
| `V3` | +0.0122 | -7.0333 | +0.1822 | -5.0753 | `-1.3726` |
| `V17` | +0.0115 | -6.6658 | -0.0648 | -5.3029 | `-1.3470` |
| `V9` | +0.0045 | -2.5811 | -0.0500 | -2.2088 | `-1.3405` |
| `V2` | -0.0063 | +3.6238 | +0.0641 | +2.7179 | `+1.1178` |

![Top 6 Anonymized Features Distributions](figures/07_top_anonymized_features.png)

---

## 8. Key Observations & Recommendations for Downstream Modeling

1. **Preserve Read-Only Raw Data:** Keep `data/raw/creditcard.csv` immutable and perform all cleaning/transforms inside the preprocessing pipeline (`src/data_processing/`).
2. **Handle Duplicates Before Splitting:** Decide explicitly whether to drop the `1,081` redundant exact duplicates before splitting into train/validation/test sets to avoid leakage.
3. **Use Imbalance-Aware Validation & Metrics:** Apply stratified or chronological splitting (test both!) and optimize for **PR-AUC (Average Precision)**, **Recall**, **Precision**, and **F1** rather than accuracy.
4. **Scale `Amount` & Transform `Time`:** Unlike `V1`–`V28`, raw `Amount` is heavily skewed and `Time` spans 0–~48h; evaluate `log1p(Amount)`, `RobustScaler`, and cyclical hour encoding (`sin`/`cos` of relative 24h cycle) fitted strictly on training data.
5. **Handle Anonymized Features Responsibly:** Treat `V1`–`V28` purely as numerical statistical inputs during modeling and SHAP explainability (e.g., report *"Anonymized component V14 pushed risk upward"* rather than fabricating real-world feature meanings).
6. **Leverage Tree-Based Non-Linearity:** Because fraud patterns also appear in zero-amount/low-amount transactions and low-volume hours with subtle interactions, benchmark Logistic Regression & Random Forest against XGBoost with `scale_pos_weight` and threshold tuning.
