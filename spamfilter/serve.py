"""Loopback-only demo server for the web app and prediction API."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .model import ROOT, WEB, Model

PUBLIC = {
    "/": (ROOT / "index.html", "text/html"),
    "/index.html": (ROOT / "index.html", "text/html"),
    "/web/lab.css": (WEB / "lab.css", "text/css"),
    "/web/lab.js": (WEB / "lab.js", "text/javascript"),
    "/web/scorer.js": (WEB / "scorer.js", "text/javascript"),
    "/web/metrics.json": (WEB / "metrics.json", "application/json"),
    "/web/model.json": (WEB / "model.json", "application/json"),
    "/api/metrics": (WEB / "metrics.json", "application/json"),
}
MAX_BYTES = 65536


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, mime="application/json"):
        if mime == "application/json" and not isinstance(body, bytes):
            body = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        asset = PUBLIC.get(urlsplit(self.path).path)
        if not asset:
            return self.respond(404, {"error": "Unknown endpoint"})
        path, mime = asset
        self.respond(200, path.read_bytes(), mime)

    def do_POST(self):
        if self.path != "/api/predict":
            return self.respond(404, {"error": "Unknown endpoint"})
        if self.headers.get_content_type() != "application/json":
            return self.respond(415, {"error": "Send application/json"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > MAX_BYTES:
                return self.respond(413, {"error": "Body exceeds 64 KiB"})
            if size <= 0:
                raise ValueError("A JSON body is required")
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise ValueError("Expected a JSON object with a text string")
            result = self.server.model.predict(payload["text"], payload.get("threshold"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            return self.respond(400, {"error": "Invalid JSON"})
        except ValueError as exc:
            return self.respond(400, {"error": str(exc)})
        self.respond(200, result)

    def log_message(self, fmt, *args):
        # Avoid recording any user-supplied content in the demo server.
        pass


def make_server(port):
    model = Model.load()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.model = model
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    with make_server(parser.parse_args().port) as server:
        print(f"Spam Filter Lab running at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
