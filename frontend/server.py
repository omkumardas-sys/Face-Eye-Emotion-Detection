"""
Technology : Python standard library HTTP server
File       : frontend/server.py
Purpose    : Serve the standalone frontend web app independently of the backend API.

Run (from project root): python -m frontend.server
Default URL:             http://127.0.0.1:3000/
"""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parent


class FrontendHandler(SimpleHTTPRequestHandler):
    """Serve static frontend assets without directory listings."""

    def log_message(self, format, *args):
        print(f"[frontend] {self.address_string()} - {format % args}")


def main():
    """Start the standalone static file server for frontend/."""
    parser = argparse.ArgumentParser(description="Serve the standalone frontend app")
    parser.add_argument("--host", default=os.environ.get("FRONTEND_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FRONTEND_PORT", "3000")))
    args = parser.parse_args()

    handler = partial(FrontendHandler, directory=str(FRONTEND_DIR))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving Frontend on http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nFrontend server stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
