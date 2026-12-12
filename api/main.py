"""
Technology : FastAPI (application) + Hypercorn (server)
File       : api/main.py
Purpose    : Create the FastAPI app, add CORS, include routes and serve the web frontend.

Run (from the project root):  hypercorn api.main:app --reload
Then open:                    http://127.0.0.1:8000/
"""

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes import router
from api.validation import load_env_file

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


def create_app():
    """Build and configure the FastAPI application."""
    load_env_file()
    app = FastAPI(title="Face and Eye Expression Recognition API", version="1.0.0")

    extra_origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    if extra_origins:
        app.add_middleware(CORSMiddleware, allow_origins=extra_origins,
                           allow_methods=["GET", "POST"], allow_headers=["*"])

    app.include_router(router)
    if FRONTEND_DIR.is_dir():
        # Mounted last so /api/* routes win. The page is served from the same origin as the API.
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
    return app


app = create_app()
