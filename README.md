# IntelliGuard – Intelligent Payment Fraud Detection System

**IntelliGuard** is an end-to-end, modular AI/ML system designed to detect fraudulent payment transactions in real time, explain individual predictions using SHAP, persist transactions and audit logs in PostgreSQL, and provide an interactive monitoring dashboard built with Streamlit and Plotly.

> **Status:** Project scaffolding and architecture planning complete. Application implementation pending approval.

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Language** | Python |
| **Data Processing** | NumPy, Pandas |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Explainability** | SHAP |
| **Backend API** | FastAPI, Pydantic, Uvicorn |
| **Database** | PostgreSQL, SQLAlchemy |
| **Frontend & Visualization** | Streamlit, Plotly |
| **Testing** | Pytest, HTTPX |

---

## Project Structure

```text
IntelliGuard/
├── data/                         # Local datasets (raw, processed, sample)
│   ├── raw/                      # Original immutable datasets
│   ├── processed/                # Cleaned & feature-engineered splits
│   └── sample/                   # Small sample payloads for testing
├── notebooks/                    # Exploratory data analysis & experiments
├── models/                       # Serialized models & metadata artifacts
├── src/                          # Core application source code
│   ├── config/                   # Centralized settings & environment config
│   ├── data_processing/          # Ingestion, cleaning, feature engineering
│   ├── ml/                       # Training, evaluation, inference, SHAP
│   ├── database/                 # PostgreSQL connection, ORM models, CRUD
│   ├── backend/                  # FastAPI app, routes, schemas, services
│   │   ├── api/routes/           # REST API endpoints
│   │   ├── schemas/              # Pydantic request/response models
│   │   └── services/             # Business logic & prediction orchestration
│   ├── frontend/                 # Streamlit dashboard & Plotly charts
│   │   ├── pages/                # Multi-page Streamlit views
│   │   └── components/           # Reusable UI & chart components
│   └── utils/                    # Shared logging & helper utilities
├── scripts/                      # CLI utilities (DB init, training runner)
├── tests/                        # Automated test suite
│   ├── unit/                     # Unit tests for isolated modules
│   └── integration/              # API & database integration tests
├── docs/                         # Architecture diagrams & technical docs
├── .env.example                  # Template for environment variables
├── .gitignore                    # Git ignore rules
├── requirements.txt              # Project dependencies
└── README.md                     # Project documentation
```

---

## Planned Features

1. **Data Processing Pipeline** — Validation, cleaning, missing-value handling, leak-free train/validation/test splitting, and domain-specific feature engineering (amount transformations, time/velocity features, scaling).
2. **ML & Explainability Engine** — Baseline Scikit-learn models (e.g., Logistic Regression, Random Forest) benchmarked against tuned XGBoost with class-imbalance handling, PR-AUC/ROC-AUC/F1 evaluation, threshold tuning, and SHAP local/global explanations.
3. **REST API Backend (FastAPI)** — Real-time single & batch transaction scoring, prediction explanation endpoint, transaction history & feedback endpoints, health checks, and auto-generated OpenAPI docs.
4. **Database Layer (PostgreSQL)** — Normalized relational schema storing transactions, fraud predictions, risk levels, SHAP explanation summaries, model versions, and analyst review feedback.
5. **Interactive Dashboard (Streamlit + Plotly)** — Executive fraud KPIs, real-time transaction scoring tester, SHAP feature-contribution waterfall/bar charts, transaction audit log, and model performance monitoring.

---

## Setup (When Ready to Implement)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# Edit .env with your PostgreSQL connection details
```

---

## Exploratory Data Analysis (EDA)

Run the read-only EDA pipeline on `data/raw/creditcard.csv`:

```bash
python scripts/run_eda.py
```

This verifies the raw dataset's SHA-256 checksum before and after execution (ensuring the file is never modified) and outputs:
- [docs/eda/eda_report.md](docs/eda/eda_report.md) — Full statistical report & modeling recommendations
- `docs/eda/eda_summary.json` — Structured metrics summary
- `docs/eda/figures/` — 8 Matplotlib & Seaborn visualizations

---

## Preprocessing Pipeline

Run the leak-free preprocessing pipeline and separate class-weight vs. train-only SMOTE experiments:

```bash
python scripts/run_preprocessing.py
```

Outputs:
- `models/preprocessor.joblib` — Fitted `ColumnTransformer` (`Time`: `RobustScaler`, `Amount`: `log1p` + `RobustScaler`, `V1`–`V28`: passthrough)
- `models/preprocessor_metadata.json` — Learned training-only scaler parameters & leakage verification audit
- `models/class_weights.json` — Balanced Scikit-learn class weights & XGBoost `scale_pos_weight` (computed on `train` only)
- `data/processed/splits_processed.npz` — Canonical stratified 70/15/15 splits with original distributions untouched
- `data/processed/train_smote_01.npz` & `train_smote_balanced.npz` — Separate train-only SMOTE datasets
- [docs/preprocessing/preprocessing_report.md](docs/preprocessing/preprocessing_report.md) — Full transformation documentation & experiment results

---

## Model Training & Comparison

Run the full model training, imbalance comparison, validation-tuned selection, and evaluation pipeline:

```bash
python scripts/run_training.py
```

Outputs:
- `models/best_fraud_model.joblib` & `models/best_model_metadata.json` — Winning supervised model (`Random Forest`, `class_weight`) selected strictly on validation metrics
- `models/isolation_forest.joblib` — Separate unsupervised anomaly detection model
- [docs/modeling/model_comparison_report.md](docs/modeling/model_comparison_report.md) — Actual measured comparison results (PR-AUC, Precision, Recall, F1, Confusion Matrices)
- `docs/modeling/figures/` — Precision-Recall curves, confusion matrices, metric comparison, threshold trade-off & Isolation Forest charts

---

## SHAP Explainability

Generate global feature importance, SHAP beeswarm summary, and individual transaction explanations for the winning model (`models/best_fraud_model.joblib`):

```bash
python scripts/run_shap.py
```

Outputs:
- `src/ml/explain.py` — Reusable `FraudExplainer` & `get_top_contributing_features()` API helper
- [docs/explainability/shap_report.md](docs/explainability/shap_report.md) — Verified additivity check, global importance & individual case breakdowns
- `docs/explainability/global_feature_importance.json` & `sample_explanations.json`
- `docs/explainability/figures/` — Global importance, beeswarm summary & TP/TN/FN individual explanation charts

---

## FastAPI Backend

Start the API server:

```bash
uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Returns readiness status for the trained model, preprocessor, SHAP explainer, and PostgreSQL connectivity (`503` if scoring artifacts are unavailable). |
| `POST` | `/predict` | Validates exact training schema (`Time`, `V1`–`V28`, `Amount`; rejects extra/invalid fields), returns fraud probability, predicted class, 0–100 risk score, `Low`/`Medium`/`High` risk category, and local SHAP explanation (`?include_shap=true&top_n=5&persist=true`). |
| `GET` | `/transactions` | Paginated transaction history with optional filters (`risk_category`, `predicted_class`, `alert_status`). |
| `GET` | `/transactions/high-risk` | High-risk transactions ordered by descending risk score (`?min_risk_score=70`). |
| `GET` | `/transactions/summary` | Aggregated KPI counts and average risk score across persisted predictions. |
| `GET` | `/transactions/{id}` | Full transaction detail including raw features, SHAP explanation, and alert status. |
| `PATCH` | `/transactions/{id}/review` | Updates manual analyst review status (`PENDING`, `UNDER_REVIEW`, `CONFIRMED_FRAUD`, `FALSE_POSITIVE`, `CLEARED`) and notes. |

---

## PostgreSQL Database Setup

Credentials are read strictly from environment variables (or a local `.env` file). Never commit real passwords.

```bash
# 1. Copy the template and set DATABASE_URL or POSTGRES_* credentials
cp .env.example .env

# 2. Verify connectivity and create ORM tables (transactions, prediction_results, fraud_alerts)
python scripts/init_db.py
```

---

## Streamlit + Plotly Dashboard

Launch the fintech-style monitoring dashboard (run FastAPI in a separate terminal for live scoring & database views):

```bash
streamlit run src/frontend/app.py
```

Pages included:
- **Overview** — Live API/model/DB status pills, real PostgreSQL KPI cards, risk-score distribution & tier donut, and recent transactions (with clean empty states when DB is unconfigured or empty).
- **Fraud Monitoring** — Filterable transaction table with risk indicators, high-risk alert queue, Amount vs. Risk scatter, SHAP drill-down, and live manual review verdict updates (`PATCH /transactions/{id}/review`).
- **Live Transaction Scorer** — Exact 30-feature form (`Time`, `V1`–`V28`, `Amount`), optional real Legit/Fraud example loaders from `creditcard.csv`, 0–100 risk gauge, and local SHAP explanation charts.
- **Model Performance** — Actual measured PR-AUC, Precision, Recall, F1, confusion matrix, and separate Isolation Forest evaluation across validation/test splits.
- **SHAP Explainability** — Verified TreeExplainer additivity badge, interactive global feature importance, beeswarm summary, and representative TP/TN/FN individual explanations.

Features a sidebar **Dark / Light Mode** toggle and configurable FastAPI Base URL.

---

## Testing

Run the full automated `pytest` suite (unit, integration, security/config, and Streamlit `AppTest` checks):

```bash
python -m pytest -v
```

See [docs/testing/test_report.md](docs/testing/test_report.md) for the latest executed test results and bug-fix log.

---

## Development Roadmap

- [ ] **Phase 1:** Requirements analysis, architecture & repository scaffolding *(Current)*
- [ ] **Phase 2:** Configuration, utilities & PostgreSQL database layer
- [ ] **Phase 3:** Data processing & feature engineering pipeline
- [ ] **Phase 4:** Model training, evaluation, threshold tuning & SHAP explainability
- [ ] **Phase 5:** FastAPI backend services & REST endpoints
- [ ] **Phase 6:** Streamlit + Plotly interactive monitoring dashboard
- [ ] **Phase 7:** Unit/integration testing, validation & documentation polish
