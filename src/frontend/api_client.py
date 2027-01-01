"""Typed HTTP client connecting the Streamlit dashboard to FastAPI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


@dataclass(frozen=True)
class ApiResult:
    """Normalized API call wrapper avoiding uncaught exceptions in UI views."""

    ok: bool
    status_code: int | None
    data: dict[str, Any] | None = None
    error: str | None = None
    error_code: str | None = None


class IntelliGuardApiClient:
    """Thin REST client targeting the IntelliGuard FastAPI service."""

    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> ApiResult:
        url = f"{self.base_url}{path}"
        try:
            resp = requests.request(
                method=method,
                url=url,
                params={k: v for k, v in (params or {}).items() if v is not None},
                json=json_body,
                timeout=self.timeout,
            )
            try:
                body = resp.json()
            except ValueError:
                body = {"detail": resp.text or "Non-JSON response from API."}

            if 200 <= resp.status_code < 300:
                return ApiResult(ok=True, status_code=resp.status_code, data=body)

            error_msg = body.get("detail") if isinstance(body, dict) else str(body)
            error_code = body.get("error") if isinstance(body, dict) else None
            return ApiResult(
                ok=False,
                status_code=resp.status_code,
                data=body if isinstance(body, dict) else None,
                error=str(error_msg),
                error_code=str(error_code) if error_code else None,
            )
        except requests.exceptions.ConnectionError:
            return ApiResult(
                ok=False,
                status_code=None,
                error=f"Cannot connect to FastAPI backend at {self.base_url}.",
                error_code="connection_error",
            )
        except requests.exceptions.Timeout:
            return ApiResult(
                ok=False,
                status_code=None,
                error=f"Request to {url} timed out after {self.timeout:.0f}s.",
                error_code="timeout",
            )
        except requests.RequestException as exc:
            return ApiResult(
                ok=False,
                status_code=None,
                error=str(exc),
                error_code="request_error",
            )

    def get_health(self) -> ApiResult:
        return self._request("GET", "/health")

    def predict_transaction(
        self,
        payload: dict[str, float],
        include_shap: bool = True,
        top_n: int = 8,
        persist: bool = True,
    ) -> ApiResult:
        return self._request(
            "POST",
            "/predict",
            params={
                "include_shap": str(include_shap).lower(),
                "top_n": top_n,
                "persist": str(persist).lower(),
            },
            json_body=payload,
        )

    def get_transactions(
        self,
        limit: int = 100,
        offset: int = 0,
        risk_category: str | None = None,
        predicted_class: int | None = None,
        alert_status: str | None = None,
    ) -> ApiResult:
        return self._request(
            "GET",
            "/transactions",
            params={
                "limit": limit,
                "offset": offset,
                "risk_category": risk_category,
                "predicted_class": predicted_class,
                "alert_status": alert_status,
            },
        )

    def get_high_risk_transactions(
        self,
        min_risk_score: float = 70.0,
        limit: int = 100,
        offset: int = 0,
    ) -> ApiResult:
        return self._request(
            "GET",
            "/transactions/high-risk",
            params={
                "min_risk_score": min_risk_score,
                "limit": limit,
                "offset": offset,
            },
        )

    def get_summary(self) -> ApiResult:
        return self._request("GET", "/transactions/summary")

    def get_transaction_detail(self, transaction_id: int) -> ApiResult:
        return self._request("GET", f"/transactions/{transaction_id}")

    def update_review(
        self,
        transaction_id: int,
        alert_status: str,
        reviewer_notes: str | None = None,
    ) -> ApiResult:
        return self._request(
            "PATCH",
            f"/transactions/{transaction_id}/review",
            json_body={
                "alert_status": alert_status,
                "reviewer_notes": reviewer_notes or None,
            },
        )
