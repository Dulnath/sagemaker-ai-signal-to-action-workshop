"""Serve the fitted volatility classifier using SageMaker's HTTP contract."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path

import joblib
import numpy as np


MAX_REQUEST_BYTES = 16_384
FEATURES = ["ret_1d", "ret_5d", "vol_5d_rel", "vol_20d_rel", "range_1d_rel", "abs_ret_rel", "vol_chg"]
CLASSES = ["normal", "high_volatility"]
# ponytail: FEATURES and CLASSES duplicated from dataset.py to keep the serving image independent of the training code.


def classify(model, model_version, payload):
    features = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features, dict) or set(features) != set(FEATURES):
        raise ValueError(f"features must be an object with exactly: {', '.join(FEATURES)}")
    row = [features[name] for name in FEATURES]
    if not all(type(v) in (int, float) and math.isfinite(v) and abs(v) < 1e6 for v in row):
        raise ValueError("every feature must be a finite number")

    probabilities = model.predict_proba(np.array([row], dtype=float))[0]
    best = int(probabilities.argmax())
    return {
        "category": CLASSES[int(model.classes_[best])],
        "score": float(probabilities[best]),
        "modelVersion": model_version,
    }


class InferenceHandler(BaseHTTPRequestHandler):
    def respond(self, status, result):
        body = json.dumps(result).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            self.respond(200, {"status": "ok"})
        else:
            self.respond(404, {"error": "unknown route"})

    def do_POST(self):
        if self.path != "/invocations":
            self.respond(404, {"error": "unknown route"})
            return
        if self.headers.get_content_type() != "application/json":
            self.respond(415, {"error": "Content-Type must be application/json"})
            return

        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST_BYTES:
                raise ValueError
        except ValueError:
            self.respond(400, {"error": "invalid JSON body length"})
            return

        self.connection.settimeout(5)
        try:
            payload = json.loads(self.rfile.read(size))
        except TimeoutError:
            self.respond(408, {"error": "request body timed out"})
            return
        except (ValueError, RecursionError):
            self.respond(400, {"error": "body must be valid JSON"})
            return
        try:
            result = classify(self.server.model, self.server.model_version, payload)
        except ValueError as error:
            self.respond(400, {"error": str(error)})
            return
        self.respond(200, result)

    def log_request(self, code="-", size="-"):
        print(json.dumps({"status": code, "method": self.command}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", default=8080, type=int)
    parser.add_argument(
        "--model-dir", type=Path, default=Path(os.getenv("MODEL_DIR", "/opt/ml/model"))
    )
    args = parser.parse_args()

    # SageMaker unpacks the trusted, access-controlled artifact before startup.
    model = joblib.load(args.model_dir / "volatility_classifier.joblib")
    model_version = (args.model_dir / "model-version.txt").read_text().strip()
    if not model_version:
        raise ValueError("model-version.txt must contain a version")
    model.predict_proba(np.zeros((1, len(FEATURES))))
    with ThreadingHTTPServer((args.bind, args.port), InferenceHandler) as server:
        server.model = model
        server.model_version = model_version
        server.serve_forever()


if __name__ == "__main__":
    main()
