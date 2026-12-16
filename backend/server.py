"""
Technology : Hypercorn launcher
File       : backend/server.py
Purpose    : Start the standalone backend API server on BACKEND_HOST:BACKEND_PORT (default 127.0.0.1:8000).

Run (from project root): python -m backend.server
"""

import argparse
import asyncio
import os

from hypercorn.asyncio import serve
from hypercorn.config import Config

from backend.validation import load_env_file


def main():
    """Load environment configuration and serve the FastAPI backend via Hypercorn."""
    load_env_file()
    parser = argparse.ArgumentParser(description="Run the standalone backend API server")
    parser.add_argument("--host", default=os.environ.get("BACKEND_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("BACKEND_PORT", "8000")))
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    config = Config()
    config.bind = [f"{args.host}:{args.port}"]
    config.use_reloader = args.reload

    from backend.main import app

    print(f"Starting Backend API on http://{args.host}:{args.port} (docs at /docs)")
    asyncio.run(serve(app, config))


if __name__ == "__main__":
    main()
