"""PavanGPT API entry point.

Run locally (from the backend/ folder):
    uvicorn app.main:app --reload --port 8000
"""
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import Settings
from app.routes import chat, meta
from app.services.gemini_service import GeminiService
from app.services.model_service import ModelService
from app.services.ratelimit import RateLimiter
from app.services.sessions import SessionStore

logger = logging.getLogger("pavangpt")


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model_service.load()  # load trained weights once at startup
        yield

    app = FastAPI(title="PavanGPT API", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings
    if settings.provider not in ("local", "gemini"):
        raise ValueError("PROVIDER must be 'local' or 'gemini'")
    # Both services expose load(), loaded, error and info(), so the routes treat them alike.
    app.state.model_service = GeminiService(settings) if settings.provider == "gemini" else ModelService(settings)
    app.state.sessions = SessionStore(settings.session_ttl_seconds, settings.max_sessions,
                                      settings.max_history_turns)
    app.state.rate_limiter = RateLimiter(settings.rate_limit_per_minute)

    # Added first => runs inside CORS, so even 500 responses carry CORS headers.
    @app.middleware("http")
    async def safety_net(request: Request, call_next):
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled error on %s", request.url.path)  # details stay in the logs
            response = JSONResponse({"detail": "Internal server error."}, status_code=500)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    app.include_router(meta.router)
    app.include_router(chat.router)

    @app.get("/")
    def root():
        return {"name": "PavanGPT API", "docs": "/docs", "health": "/api/health"}

    return app


app = create_app()
