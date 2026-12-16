"""
Technology : FastAPI (application) + Hypercorn (server)
File       : backend/main.py
Purpose    : Create the standalone Backend API app, configure CORS for the separate frontend,
             initialize the database schema on startup, and expose /api/* routes.

Run (from the project root):  hypercorn backend.main:app --reload --bind 127.0.0.1:8000
API Docs:                     http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes import router
from backend.validation import load_env_file
from database import init_db

DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://127.0.0.1:5500",
    "http://localhost:5500",
]


def get_allowed_origins():
    """Return CORS allowed origins from ALLOWED_ORIGINS env var or local frontend defaults."""
    raw = os.environ.get("ALLOWED_ORIGINS", "")
    parsed = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return parsed or list(DEFAULT_ALLOWED_ORIGINS)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database tables when the backend service starts."""
    init_db()
    yield


def create_app():
    """Build and configure the standalone FastAPI backend application."""
    load_env_file()
    app = FastAPI(
        title="Face and Eye Expression Recognition API",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_origins(),
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(router)

    @app.get("/")
    async def root():
        """Identify this process as the backend API service (frontend runs separately)."""
        return {
            "service": "Face and Eye Expression Recognition Backend API",
            "status": "ok",
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
