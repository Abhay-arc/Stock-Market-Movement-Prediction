"""
HTTP Backend Server for Stock Market Movement Prediction (^NSEI).

Serves the static frontend under ./web and exposes JSON REST endpoints
powered by the trained scikit-learn / XGBoost models in ml_pipeline.py.
"""

from __future__ import annotations

import json
import mimetypes
import pathlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from ml_pipeline import (
    TEAM_MEMBERS,
    get_bundle,
    get_scenarios,
    predict_from_payload,
    train_and_save_bundle,
)

BASE_DIR = pathlib.Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"

BUNDLE = None


def ensure_bundle() -> dict:
    global BUNDLE
    if BUNDLE is None:
        BUNDLE = get_bundle()
    return BUNDLE


class StockAIHandler(BaseHTTPRequestHandler):
    """Handles static web assets and live ML prediction API requests."""

    server_version = "StockMovementAI/1.0"

    def log_message(self, format: str, *args) -> None:
        # Keep server output concise
        print(f"[API] {self.address_string()} - {format % args}")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def _send_json(self, payload: dict | list, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, req_path: str) -> None:
        rel_path = "index.html" if req_path in ("/", "") else req_path.lstrip("/")
        target = (WEB_DIR / rel_path).resolve()

        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        mime_type, _ = mimetypes.guess_type(str(target))
        content = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime_type or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            bundle = ensure_bundle()
            self._send_json({
                "status": "ok",
                "models_loaded": len(bundle["models"]),
                "best_model": bundle["leaderboard"][0]["name"],
                "dataset_end": bundle["eda"]["date_end"],
            })
            return

        if path == "/api/overview":
            bundle = ensure_bundle()
            self._send_json({
                "project": {
                    "title": "Stock Market Movement Prediction",
                    "subtitle": "NIFTY 50 (^NSEI) Next-Day Directional Classification",
                    "course": "Supervised and Unsupervised Learning [24CAI0203]",
                    "institution": "Chitkara University, Punjab",
                    "department": "Computer Science & Engineering (AI & ML)",
                    "period": "January – June, 2026",
                },
                "team": TEAM_MEMBERS,
                "split": {
                    "train_size": bundle["train_size"],
                    "test_size": bundle["test_size"],
                    "test_start": bundle["split_date_start"],
                    "test_end": bundle["split_date_end"],
                },
                "eda": bundle["eda"],
                "leaderboard": bundle["leaderboard"],
                "feature_importances": bundle["feature_importances"],
                "feature_stats": bundle["feature_stats"],
                "recent_dates": sorted(bundle["recent_vectors"].keys(), reverse=True),
            })
            return

        if path == "/api/history":
            bundle = ensure_bundle()
            qs = parse_qs(parsed.query)
            limit = int(qs.get("limit", ["120"])[0])
            limit = max(20, min(limit, len(bundle["history"])))
            self._send_json({
                "rows": bundle["history"][-limit:],
                "total_available": len(bundle["history"]),
            })
            return

        if path == "/api/scenarios":
            bundle = ensure_bundle()
            self._send_json({
                "scenarios": get_scenarios(bundle),
                "recent_dates": sorted(bundle["recent_vectors"].keys(), reverse=True),
            })
            return

        self._serve_static(path)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/predict":
            bundle = ensure_bundle()
            try:
                result = predict_from_payload(bundle, body)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/retrain":
            global BUNDLE
            BUNDLE = train_and_save_bundle(force=True)
            self._send_json({
                "status": "retrained",
                "leaderboard": BUNDLE["leaderboard"],
            })
            return

        self._send_json({"error": "Endpoint not found"}, status=HTTPStatus.NOT_FOUND)


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Initialize ML bundle and start threaded HTTP server."""
    print("Loading trained ML models...")
    bundle = ensure_bundle()
    print(f"Loaded {len(bundle['models'])} tuned models. Best precision model: {bundle['leaderboard'][0]['name']}")
    server = ThreadingHTTPServer((host, port), StockAIHandler)
    print(f"Website & API live at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    run_server()
