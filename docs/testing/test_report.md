# IntelliGuard — Automated Test Report

**Executed:** 2027-01-01  
**Test Runner:** `pytest 8.4.2` (`python -m pytest -v --junitxml=docs/testing/pytest_results.xml`)  
**Python:** `3.13.9` (Windows)  
**Final Result:** **`38 passed, 0 failed, 0 skipped`** in `117.33s` (`0:01:57`)  
**JUnit XML Artifact:** `docs/testing/pytest_results.xml`

---

## 1. Summary by Test Area

| Area | Tests Executed | Result | Key Verifications |
| --- | ---: | --- | --- |
| **Preprocessing & ML Pipeline** | 7 | PASS (7/7) | Negative `Amount` rejection, pre-split deduplication, stratified splitting, zero leakage, `joblib` round-trip, train-only SMOTE, PR-AUC/F1/threshold tuning, validation-only selection excluding accuracy, Isolation Forest binary metrics |
| **SHAP Explainability** | 2 | PASS (2/2) | `TreeExplainer` additivity error `< 1e-4` against actual `model.predict_proba`, sorting/direction accuracy, raw dict-to-model feature alignment |
| **FastAPI Backend & Validation** | 6 | PASS (6/6) | `GET /health` readiness, exact probability parity vs. direct model inference, risk score (`0–100`) & tier boundaries (`Low`/`Medium`/`High`), `?include_shap=false`, rejection of missing/extra/negative fields, `503` when artifacts missing |
| **Database Layer (SQLAlchemy)** | 5 | PASS (5/5) | Env-var-only credentials (no hardcoded passwords), PostgreSQL `JSONB` & FK DDL compilation, full CRUD lifecycle (save, auto-alerting, history filters, high-risk ordering, manual review updates, KPIs), FastAPI + DB round-trip, `503` when unconfigured |
| **End-to-End & Resilience** | 6 | PASS (6/6) | Corrupted model/metadata/preprocessor `503` handling, feature-count mismatch guard, prediction determinism & consistency across direct model/SHAP/API, `NaN`/`Infinity`/`-Infinity`/wrong-type/query-bound validation, CORS `PATCH` preflight, SQL injection parameterization & invalid review status |
| **Security & Environment Config** | 6 | PASS (6/6) | Dynamic runtime `get_settings()` env loading, missing/bad `POSTGRES_PORT` rejection, `DATABASE_URL` precedence, regex secret scan across `src/` & `scripts/`, `.gitignore` protection rules, `.env.example` empty secret placeholders |
| **Streamlit Dashboard** | 6 | PASS (6/6) | Offline API error handling, missing-artifact `None` (no dummy stats), real example row loading (exact 30 features), Plotly figure generation in Dark & Light themes, `AppTest` rendering all 5 pages offline (empty states) and with mocked live API including form submit & Light Mode toggle |
| **Total** | **38** | **PASS (38/38)** | **0 failures, 0 errors, 0 skipped** |

---

## 2. Bugs Found & Fixed During Testing

Initial `pytest` run (`33 passed, 5 failed`) caught two genuine application bugs and two test issues:

| # | Severity | Location | Issue Found | Fix Applied | Re-Test |
| --- | --- | --- | --- | --- | --- |
| 1 | **Bug (Medium)** | `src/config/settings.py` | `Settings` dataclass evaluated `os.getenv(...)` once at module import time instead of when `get_settings()` was called, causing runtime environment changes to be ignored. | Switched dynamic fields to `field(default_factory=lambda: ...)` so `get_settings()` always reads live env vars. | PASS |
| 2 | **Bug (Medium)** | `src/backend/main.py` | `CORSMiddleware` allowed only `["GET", "POST"]`, rejecting browser CORS preflight `OPTIONS` requests for `PATCH /transactions/{id}/review` with `400 Bad Request`. | Updated `allow_methods` to `["GET", "POST", "PATCH", "OPTIONS"]`. | PASS |
| 3 | Test Expectation | `tests/integration/test_end_to_end_pytest.py` | Test expected `422` for raw JSON `"Amount": NaN`, while FastAPI/Starlette safely rejected it even earlier with `400 Bad Request`. | Expanded test to cover `NaN`, `Infinity`, and `-Infinity` accepting `{400, 422}`. | PASS |
| 4 | Test Path Bug | `tests/integration/test_streamlit_e2e.py` | `AppTest.from_file("src/frontend/app.py")` resolves relative to the test file directory rather than repo root. | Resolved path relative to `Path(__file__).resolve().parents[2]`. | PASS |

*(Additionally, an earlier pass fixed a `ResourceWarning` unclosed CSV reader in `src/frontend/data_loaders.py` using a `with pd.read_csv(...)` context manager and replaced deprecated `use_container_width=True` with `width="stretch"` across Streamlit views.)*

---

## 3. Executed Test Coverage Details & Limitations

- **Live PostgreSQL Server:** Not executed against a live PostgreSQL instance because no `.env` file / database credentials are configured in this workspace.
  - PostgreSQL-specific DDL (`JSONB`, foreign keys, constraints) **was** verified via SQLAlchemy's `postgresql.dialect()` compiler.
  - Full ORM CRUD, auto-alert creation, pagination, filtering, high-risk queries, manual review updates, and FastAPI round-trips **were** executed against an isolated temporary SQLite database.
  - **Next step for live Postgres verification:** copy `.env.example` to `.env`, supply real PostgreSQL credentials, and run `python scripts/init_db.py`.
- **Streamlit Browser Rendering:** Verified headlessly via Streamlit `AppTest` across all 5 pages (offline & mocked-API connected states, form submission, theme toggle). Full visual browser testing against live `uvicorn` + live PostgreSQL remains a manual smoke check once `.env` is configured.
- **No Unverified Claims:** All `38` results above come directly from the recorded `pytest` execution (`docs/testing/pytest_results.xml`).
