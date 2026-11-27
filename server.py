"""Lightweight HTTP server for the Crop Recommendation System frontend and API.

Uses Python standard library (http.server) to serve static frontend assets
and provide JSON endpoints for predictions and model metadata.
"""
from __future__ import annotations

import json
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

sys.path.insert(0, str(SRC_DIR))

from data_validation import FEATURE_LABELS, FEATURES, INPUT_RANGES, validate_inputs  # noqa: E402
from prediction import (  # noqa: E402
    load_metadata,
    load_model,
    out_of_training_range,
    predict_row,
)

# Preload pipeline and metadata
try:
    PIPELINE = load_model(MODELS_DIR)
    METADATA = load_metadata(MODELS_DIR)
    print(f"Loaded ML model successfully from {MODELS_DIR}")
except Exception as e:
    PIPELINE = None
    METADATA = {}
    print(f"Warning: could not load model ({e}). Prediction endpoint will return errors.")

# Curated reference presets for one-click testing
SAMPLE_PRESETS = [
    {
        "name": "Rice (Wetland)",
        "description": "High humidity & rainfall, moderate NPK",
        "values": {"N": 90, "P": 42, "K": 43, "temperature": 20.8, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}
    },
    {
        "name": "Coffee (Tropical Highland)",
        "description": "Balanced soil nutrients, warm & humid",
        "values": {"N": 100, "P": 28, "K": 30, "temperature": 25.5, "humidity": 60.0, "ph": 6.8, "rainfall": 158.0}
    },
    {
        "name": "Apple (Temperate Orchard)",
        "description": "High phosphorus & potassium, mild climate",
        "values": {"N": 20, "P": 134, "K": 199, "temperature": 22.6, "humidity": 92.3, "ph": 5.9, "rainfall": 110.5}
    },
    {
        "name": "Cotton (Semi-Arid Field)",
        "description": "High nitrogen, warm temperature, low rainfall",
        "values": {"N": 117, "P": 46, "K": 19, "temperature": 23.9, "humidity": 79.8, "ph": 6.9, "rainfall": 80.4}
    },
    {
        "name": "Chickpea (Dry Legume)",
        "description": "Low humidity, neutral pH, moderate rainfall",
        "values": {"N": 40, "P": 68, "K": 79, "temperature": 18.9, "humidity": 16.8, "ph": 7.3, "rainfall": 80.1}
    }
]


class CropRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            return super().do_GET()
        elif self.path == "/api/metadata":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            response_data = {
                "features": FEATURES,
                "feature_labels": FEATURE_LABELS,
                "input_ranges": {k: list(v) for k, v in INPUT_RANGES.items()},
                "presets": SAMPLE_PRESETS,
                "model_name": METADATA.get("selected_model", "Random Forest"),
                "accuracy": METADATA.get("test_accuracy"),
                "macro_f1": METADATA.get("test_macro_f1"),
                "classes_count": len(METADATA.get("classes", []))
            }
            self.wfile.write(json.dumps(response_data).encode("utf-8"))
            return
        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON body"}, status=400)
                return

            if PIPELINE is None:
                self._send_json({"error": "Model not loaded. Train the model first."}, status=500)
                return

            # Validate inputs
            values, errors = validate_inputs(data)
            if errors:
                self._send_json({"errors": errors}, status=400)
                return

            # Predict
            label, probabilities = predict_row(PIPELINE, values, FEATURES)
            warnings = out_of_training_range(values, METADATA)

            top_probs = []
            if probabilities is not None:
                for crop_name, prob in probabilities.head(5).items():
                    top_probs.append({
                        "crop": crop_name,
                        "percentage": round(float(prob) * 100, 1),
                        "score": round(float(prob), 4)
                    })

            self._send_json({
                "crop": label,
                "probabilities": top_probs,
                "warnings": warnings,
                "inputs": values
            })
            return

        self.send_response(404)
        self.end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_server(port: int = 5000):
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, CropRequestHandler)
    print(f"Crop Recommendation Server running at http://127.0.0.1:{port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        httpd.server_close()


if __name__ == "__main__":
    port = 5000
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    run_server(port)
