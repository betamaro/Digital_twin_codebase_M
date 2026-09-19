"""
===================================================================
PUNJAB YIELD PREDICTION — LIGHTWEIGHT REST API SERVER
===================================================================

Runs an HTTP server that connects your web application directly to the ML model.
- Zero extra dependencies required (uses standard Python library)
- Full Cross-Origin Resource Sharing (CORS) enabled for React/Next.js/HTML frontends
- JSON Endpoint: POST http://localhost:8000/predict or /api/predict

Usage:
  python api_server.py --port 8000
===================================================================
"""

import json
import argparse
from http.server import HTTPServer, BaseHTTPRequestHandler
from predict import predict_yield, get_dataset

# Pre-load dataset and warm up cache
get_dataset()


class YieldPredictionHandler(BaseHTTPRequestHandler):

    def _set_cors_headers(self):
        """Enable CORS so web apps from localhost:3000, localhost:5173, etc. can query."""
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def do_OPTIONS(self):
        """Handle CORS pre-flight requests."""
        self.send_response(200)
        self._set_cors_headers()
        self.end_headers()

    def do_GET(self):
        """Health check endpoint."""
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self._set_cors_headers()
        self.end_headers()
        response = {
            "status": "online",
            "message": "Punjab Crop Yield Prediction API is ready.",
            "endpoint": "POST /predict"
        }
        self.wfile.write(json.dumps(response).encode("utf-8"))

    def do_POST(self):
        """Predict yield from app JSON payload."""
        if self.path in ["/predict", "/api/predict", "/"]:
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length).decode("utf-8")

            try:
                payload = json.loads(post_data) if post_data else {}
                
                # Extract fields from app request
                crop = payload.get("crop", "Rice")
                district = payload.get("district", "Gujranwala")
                year = payload.get("year", None)
                sowing_date = payload.get("sowing_date") or payload.get("planting_calendar", "06/15/2026")
                cultivar = payload.get("cultivar") or payload.get("variety", "Super Basmati")
                fertilizer = payload.get("fertilizer") or payload.get("fertilizer_protocol", "Balanced NPK (15-15-15)")
                npk = payload.get("npk_ratio", None)

                # Run prediction
                result = predict_yield(
                    crop=crop,
                    district=district,
                    year=year,
                    sowing_date=sowing_date,
                    cultivar=cultivar,
                    fertilizer_protocol=fertilizer,
                    npk_ratio=npk
                )

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                self.wfile.write(json.dumps(result, indent=2).encode("utf-8"))

            except Exception as e:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self._set_cors_headers()
                self.end_headers()
                error_response = {
                    "status": "error",
                    "message": str(e)
                }
                self.wfile.write(json.dumps(error_response).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()


def run_server(port=8000):
    server_address = ("", port)
    httpd = HTTPServer(server_address, YieldPredictionHandler)
    print("=" * 75)
    print(f"  PUNJAB YIELD PREDICTION REST API SERVER RUNNING")
    print(f"  URL: http://localhost:{port}/predict")
    print(f"  CORS Enabled: YES (Accepts requests from any frontend port)")
    print("=" * 75)
    print("Waiting for prediction requests from your app...\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[!] Shutting down server.")
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Punjab Yield Prediction REST API")
    parser.add_argument("--port", type=int, default=8000, help="Port to run server on (default: 8000)")
    args = parser.parse_args()
    run_server(port=args.port)
