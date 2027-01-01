# IntelliGuard — SHAP Explainability Report

**Explained Model:** `rf_class_weight` (**Random Forest**)  
**Artifact Path:** `models/best_fraud_model.joblib`  
**Explainer:** `shap.TreeExplainer` (direct tree-ensemble attributions on actual trained model)  
**Evaluation Sample:** `500` untouched test transactions (`71` fraud + `429` legitimate, seed `42`)  
**Base Value (Expected Fraud Probability):** `0.500000`  
**Additivity Verification:** Max `|base + sum(SHAP) - predict_proba|` = `0.00000000` | Mean = `0.00000000`

> **Note on Anonymized Features:**  
> Columns `V1`–`V28` remain anonymized numerical components. SHAP attributions describe strictly how each numerical variable moves the trained model's fraud probability upward (`+`) or downward (`-`) without assuming real-world meanings.

---

## 1. Global Feature Importance (Top 15 by Mean |SHAP|)

| Rank | Feature | Mean `|SHAP|` | Share (%) | Mean Signed SHAP |
| ---: | --- | ---: | ---: | ---: |
| 1 | `V12` | `0.075196` | 14.09% | `-0.052815` |
| 2 | `V14` | `0.072928` | 13.66% | `-0.046262` |
| 3 | `V4` | `0.055376` | 10.37% | `-0.037763` |
| 4 | `V10` | `0.052742` | 9.88% | `-0.034060` |
| 5 | `V3` | `0.051809` | 9.70% | `-0.042654` |
| 6 | `V11` | `0.045806` | 8.58% | `-0.035683` |
| 7 | `V17` | `0.035562` | 6.66% | `-0.019680` |
| 8 | `V16` | `0.019191` | 3.59% | `-0.013392` |
| 9 | `V9` | `0.012238` | 2.29% | `-0.011515` |
| 10 | `V7` | `0.011383` | 2.13% | `-0.009179` |
| 11 | `V2` | `0.008441` | 1.58% | `-0.005856` |
| 12 | `V1` | `0.008312` | 1.56% | `-0.008295` |
| 13 | `V18` | `0.007360` | 1.38% | `-0.006843` |
| 14 | `V5` | `0.006065` | 1.14% | `-0.006040` |
| 15 | `V8` | `0.005881` | 1.10% | `-0.005422` |

![Global Feature Importance](figures/01_shap_global_importance.png)

![SHAP Beeswarm Summary](figures/02_shap_beeswarm_summary.png)

---

## 2. Individual Transaction Explanations

### True Positive — Detected Fraud Transaction
- **Test Row Index:** `15659` | **Actual Class:** `1`
- **Model Output Probability:** `0.999972` (Threshold: `0.369763` → Predicted: **`FRAUD`**)
- **SHAP Base Value:** `0.500000` | **Base + Sum(SHAP):** `0.999972` | **Additivity Error:** `0.00000000`
- **Top Positive Risk Drivers (pushing toward Fraud):**
  - `V14` (val `-13.695`): `+0.1046`
  - `V12` (val `-13.064`): `+0.0963`
  - `V17` (val `-20.584`): `+0.0817`
  - `V10` (val `-12.806`): `+0.0790`
  - `V4` (val `8.925`): `+0.0558`
- **Top Negative Risk Drivers (pushing toward Legitimate):**
  - `V8` (val `6.707`): `-0.0132`
  - `V24` (val `0.478`): `-0.0098`
  - `V15` (val `0.951`): `-0.0074`
  - `V28` (val `-0.486`): `-0.0070`
  - `V13` (val `1.180`): `-0.0068`

![True Positive — Detected Fraud Transaction](figures/03_shap_individual_fraud_tp.png)
### True Negative — Legitimate Transaction
- **Test Row Index:** `1` | **Actual Class:** `0`
- **Model Output Probability:** `0.000000` (Threshold: `0.369763` → Predicted: **`LEGITIMATE`**)
- **SHAP Base Value:** `0.500000` | **Base + Sum(SHAP):** `-0.000000` | **Additivity Error:** `0.00000000`
- **Top Positive Risk Drivers (pushing toward Fraud):**
  - None in top contributors
- **Top Negative Risk Drivers (pushing toward Legitimate):**
  - `V12` (val `0.418`): `-0.0962`
  - `V14` (val `0.791`): `-0.0890`
  - `V3` (val `-0.039`): `-0.0680`
  - `V10` (val `0.204`): `-0.0477`
  - `V17` (val `-0.690`): `-0.0337`

![True Negative — Legitimate Transaction](figures/04_shap_individual_legit_tn.png)
### False Negative — Borderline Missed Fraud Transaction
- **Test Row Index:** `18543` | **Actual Class:** `1`
- **Model Output Probability:** `0.229454` (Threshold: `0.369763` → Predicted: **`LEGITIMATE`**)
- **SHAP Base Value:** `0.500000` | **Base + Sum(SHAP):** `0.229454` | **Additivity Error:** `0.00000000`
- **Top Positive Risk Drivers (pushing toward Fraud):**
  - `V17` (val `-4.782`): `+0.0772`
  - `V12` (val `-6.560`): `+0.0753`
  - `V4` (val `2.330`): `+0.0517`
  - `V16` (val `-2.282`): `+0.0214`
  - `V11` (val `2.033`): `+0.0158`
- **Top Negative Risk Drivers (pushing toward Legitimate):**
  - `V3` (val `-0.360`): `-0.1128`
  - `V14` (val `-1.470`): `-0.0843`
  - `Time_scaled` (val `-0.945`): `-0.0803`
  - `V10` (val `-1.525`): `-0.0464`
  - `V7` (val `0.562`): `-0.0353`

![False Negative — Borderline Missed Fraud Transaction](figures/05_shap_individual_missed_fraud_fn.png)
