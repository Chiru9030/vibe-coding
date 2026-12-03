from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import build_router
from app.config import Settings, load_settings
from app.logger import get_logger
from app.pricing_engine import ActuarialPricingModel
from app.security import SlidingWindowRateLimiter
from app.storage import InsuranceStorage

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    settings = custom_settings or load_settings()
    logger = get_logger("insurance_api", settings.log_level)
    storage = InsuranceStorage(settings.db_path)
    model = ActuarialPricingModel(settings.dataset_csv_path)
    rate_limiter = SlidingWindowRateLimiter(max_requests=240, window_seconds=60.0)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        model.load_and_train()
        logger.info(
            "Trained 5-fold CV Log-Ridge Actuarial Model",
            extra={"extra_fields": {"policies": model.metrics.get("total_policies"), "cv_rmsle": model.metrics.get("cv_rmsle")}},
        )
        yield

    app = FastAPI(title="Insurance Actuarial Pricing Engine v1.0", version="1.0.0", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    @app.middleware("http")
    async def security_middleware(request: Request, call_next) -> Response:
        client_ip = request.client.host if request.client else "unknown"
        if request.url.path.startswith("/api/") and not rate_limiter.allow(client_ip):
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded."})
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    app.include_router(build_router(settings, storage, model))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def root() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
