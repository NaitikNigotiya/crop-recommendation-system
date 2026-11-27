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

HISTOGRAM_DATA = {
    "N": {"counts": [231, 223, 275, 285, 241, 59, 91, 68, 84, 137, 143, 118, 115, 94, 21, 15], "edges": [0.0, 8.75, 17.5, 26.25, 35.0, 43.75, 52.5, 61.25, 70.0, 78.75, 87.5, 96.25, 105.0, 113.75, 122.5, 131.25, 140.0], "min": 0.0, "max": 140.0, "mean": 50.55, "median": 37.0},
    "P": {"counts": [175, 225, 228, 180, 236, 269, 290, 203, 149, 35, 10, 0, 0, 56, 59, 85], "edges": [5.0, 13.75, 22.5, 31.25, 40.0, 48.75, 57.5, 66.25, 75.0, 83.75, 92.5, 101.25, 110.0, 118.75, 127.5, 136.25, 145.0], "min": 5.0, "max": 145.0, "mean": 53.36, "median": 51.0},
    "K": {"counts": [329, 694, 395, 438, 44, 52, 48, 0, 0, 0, 0, 0, 0, 0, 0, 200], "edges": [5.0, 17.5, 30.0, 42.5, 55.0, 67.5, 80.0, 92.5, 105.0, 117.5, 130.0, 142.5, 155.0, 167.5, 180.0, 192.5, 205.0], "min": 5.0, "max": 205.0, "mean": 48.15, "median": 32.0},
    "temperature": {"counts": [14, 18, 12, 53, 173, 178, 335, 450, 394, 313, 103, 74, 35, 16, 16, 16], "edges": [8.83, 11.0, 13.18, 15.36, 17.54, 19.72, 21.89, 24.07, 26.25, 28.43, 30.61, 32.78, 34.96, 37.14, 39.32, 41.5, 43.68], "min": 8.83, "max": 43.68, "mean": 25.62, "median": 25.6},
    "humidity": {"counts": [116, 84, 0, 18, 19, 45, 99, 111, 136, 179, 99, 112, 389, 211, 497, 85], "edges": [14.26, 19.62, 24.97, 30.33, 35.69, 41.05, 46.4, 51.76, 57.12, 62.48, 67.84, 73.19, 78.55, 83.91, 89.27, 94.62, 99.98], "min": 14.26, "max": 99.98, "mean": 71.48, "median": 80.47},
    "ph": {"counts": [10, 1, 25, 43, 46, 375, 453, 489, 368, 213, 107, 30, 17, 14, 6, 3], "edges": [3.5, 3.91, 4.31, 4.71, 5.11, 5.51, 5.92, 6.32, 6.72, 7.12, 7.52, 7.93, 8.33, 8.73, 9.13, 9.53, 9.94], "min": 3.5, "max": 9.94, "mean": 6.47, "median": 6.43},
    "rainfall": {"counts": [148, 263, 356, 218, 365, 303, 77, 89, 94, 115, 69, 33, 29, 15, 15, 11], "edges": [20.21, 37.61, 55.0, 72.4, 89.8, 107.2, 124.59, 141.99, 159.39, 176.78, 194.18, 211.58, 228.97, 246.37, 263.77, 281.16, 298.56], "min": 20.21, "max": 298.56, "mean": 103.46, "median": 94.87}
}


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
        elif self.path == "/api/histogram-data":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(json.dumps(HISTOGRAM_DATA).encode("utf-8"))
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
