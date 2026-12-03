from __future__ import annotations

import secrets
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Header, Request, Response, status
from pydantic import BaseModel, Field

from app.config import Settings
from app.logger import get_logger
from app.pricing_engine import ActuarialPricingModel
from app.security import SESSION_COOKIE_NAME, issue_session_cookie, require_actuarial_auth
from app.storage import InsuranceStorage

logger = get_logger("insurance_api.routes")


class SessionLoginRequest(BaseModel):
    api_key: str = Field(min_length=8, max_length=256)


class PolicyQuoteRequest(BaseModel):
    age: int = Field(default=38, ge=18, le=95)
    annual_income: float = Field(default=72000.0, ge=5000.0, le=2000000.0)
    marital_status: Literal["Single", "Married", "Divorced"] = "Married"
    dependents: int = Field(default=1, ge=0, le=10)
    health_score: float = Field(default=62.0, ge=1.0, le=100.0)
    previous_claims: int = Field(default=1, ge=0, le=20)
    vehicle_age: int = Field(default=4, ge=0, le=30)
    credit_score: int = Field(default=710, ge=300, le=850)
    insurance_duration: int = Field(default=5, ge=1, le=20)
    policy_type: Literal["Basic", "Comprehensive", "Premium"] = "Comprehensive"
    smoking_status: Literal["Yes", "No"] = "No"
    property_type: Literal["Urban", "Suburban", "Rural"] = "Urban"


class QuoteStatusPatch(BaseModel):
    status: Literal["QUOTED", "UNDERWRITING", "BOUND", "DECLINED"]


def build_router(settings: Settings, storage: InsuranceStorage, model: ActuarialPricingModel) -> APIRouter:
    router = APIRouter()

    def auth_guard(
        request: Request,
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> None:
        require_actuarial_auth(request, settings, x_api_key)

    @router.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "service": settings.app_name, "version": "v1.0.0"}

    @router.get("/readyz")
    def readyz() -> dict[str, object]:
        counts = storage.get_counts()
        return {
            "status": "ready" if model.trained else "initializing",
            "model_trained": model.trained,
            "dataset_policies": model.metrics.get("total_policies", 0),
            "saved_quotes": counts["total_quotes"],
        }

    @router.post("/api/session")
    def create_session(payload: SessionLoginRequest, response: Response) -> dict[str, str]:
        if not settings.api_key:
            raise HTTPException(status_code=503, detail="INSURANCE_API_KEY not configured.")
        if not secrets.compare_digest(payload.api_key.strip(), settings.api_key):
            raise HTTPException(status_code=401, detail="Invalid API key.")
        token = issue_session_cookie(settings)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="strict",
            secure=(settings.app_env == "production"),
            max_age=86400,
        )
        return {"authenticated": "true"}

    @router.get("/api/model-metrics", dependencies=[Depends(auth_guard)])
    def model_metrics() -> dict[str, object]:
        return {
            "metrics": model.metrics,
            "tier_benchmarks": model.tier_benchmarks,
            "counts": storage.get_counts(),
        }

    @router.post("/api/quote", dependencies=[Depends(auth_guard)])
    def generate_quote(payload: PolicyQuoteRequest) -> dict[str, object]:
        prof = payload.model_dump()
        res = model.quote(prof)
        saved = storage.save_quote(prof, res)
        logger.info(
            "Underwrote insurance quote",
            extra={"extra_fields": {"quote_id": saved["quote_id"], "premium": saved["predicted_premium"], "tier": saved["risk_tier"]}},
        )
        return saved

    @router.get("/api/quotes", dependencies=[Depends(auth_guard)])
    def list_quotes(limit: int = 30) -> dict[str, object]:
        return {"quotes": storage.list_quotes(limit=limit), "counts": storage.get_counts()}

    @router.patch("/api/quotes/{quote_id}", dependencies=[Depends(auth_guard)])
    def patch_quote_status(quote_id: str, payload: QuoteStatusPatch) -> dict[str, object]:
        updated = storage.update_quote_status(quote_id, payload.status)
        if updated is None:
            raise HTTPException(status_code=404, detail="Quote not found.")
        return updated

    return router
