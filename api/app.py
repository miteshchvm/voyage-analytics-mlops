"""Voyage Analytics REST API: flight price, gender, hotel recommendations.

Endpoints
---------
GET  /                                  Service card and endpoint index
GET  /health                            Probe: loads all three models, 503 if one fails (no auth)
GET  /api/v1/metadata                   Model versions, features, coverage, metrics, caveats
POST /api/v1/predict/flight-price       Price one flight (price table or cold-route fallback)
POST /api/v1/predict/flight-price/batch Price up to 1,000 flights
POST /api/v1/predict/gender             Recorded-gender label with probabilities
POST /api/v1/recommend/hotels           Top-K hotel recommendations for a user
GET  /api/v1/monitoring/summary         Prediction-log summary + data-drift report

Run locally
-----------
    python -m flask --app api.app run --port 8000
or with the production WSGI server used in the container image:
    waitress-serve --host=127.0.0.1 --port=8000 --threads=4 api.app:app

Environment
-----------
VOYAGE_MODEL_DIR            Override the models directory (default: <repo>/models)
VOYAGE_PREDICTION_LOG       Override the JSONL prediction log path
VOYAGE_LOG_PREDICTIONS      Set to "0" to disable prediction logging
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
from flask import Flask, jsonify, request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from voyage import classification, config, monitoring, recommender, regression  # noqa: E402

SERVICE_NAME = "voyage-analytics-api"
SERVICE_VERSION = config.MODEL_VERSION
STARTED_AT = time.time()
FLIGHT_FIELDS = {"from", "to", "flightType", "agency", "distance", "time", "date", "from_city", "to_city", "flight_type"}
GENDER_FIELDS = {"name", "company", "age"}
RECOMMEND_FIELDS = {"userCode", "topK", "top_k", "place"}
MAX_BATCH = 1000


class ModelStore:
    """Lazily load and cache the fitted artifacts from ``models/``."""

    def __init__(self, model_dir: Path | str | None = None):
        self.model_dir = Path(model_dir or os.environ.get("VOYAGE_MODEL_DIR", config.MODELS_DIR))
        self._cache: dict = {}

    def _load(self, key: str, filename: str):
        if key not in self._cache:
            path = self.model_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"Model artifact not found: {path}. Run scripts/train_all.py first.")
            self._cache[key] = joblib.load(path)
        return self._cache[key]

    @property
    def flight_price(self) -> regression.FlightPriceModel:
        return self._load("flight_price", "flight_price_model.joblib")

    @property
    def gender(self) -> classification.GenderClassifier:
        return self._load("gender", "gender_model.joblib")

    @property
    def recommender(self) -> recommender.HybridHotelRecommender:
        return self._load("recommender", "hotel_recommender.joblib")

    def metadata(self) -> dict:
        meta_path = self.model_dir / "model_metadata.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as fh:
                return json.load(fh)
        return {}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _meta(request_id: str, latency_ms: float) -> dict:
    return {
        "request_id": request_id,
        "service": SERVICE_NAME,
        "service_version": SERVICE_VERSION,
        "api_version": config.API_VERSION,
        "timestamp": _now(),
        "latency_ms": round(latency_ms, 2),
    }


def _error(message: str, code: str, status: int, request_id: str, latency_ms: float, details: dict | None = None):
    payload = {"error": {"code": code, "message": message}, "meta": _meta(request_id, latency_ms)}
    if details:
        payload["error"]["details"] = details
    return jsonify(payload), status


def _json_body(request_id: str, latency_ms: float):
    """Return ``(payload, error_response)``; payload is always a dict."""
    body = request.get_json(silent=True)
    if body is None:
        return None, _error("Request body must be valid JSON with Content-Type: application/json.", "invalid_json", 400, request_id, latency_ms)
    if not isinstance(body, dict):
        return None, _error("Request body must be a JSON object.", "invalid_json", 400, request_id, latency_ms)
    return body, None


def _check_fields(body: dict, allowed: set[str], request_id: str, latency_ms: float):
    unknown = sorted(set(body) - allowed)
    if unknown:
        return _error(
            f"Unknown field(s): {', '.join(unknown)}. Allowed fields: {', '.join(sorted(allowed))}.",
            "unknown_field",
            400,
            request_id,
            latency_ms,
            {"unknown_fields": unknown, "allowed_fields": sorted(allowed)},
        )
    return None


def _log(log_path: Path, enabled: bool, record: dict) -> None:
    if enabled:
        monitoring.append_prediction_log(log_path, record)


def create_app(model_dir: Path | str | None = None, log_path: Path | str | None = None, enable_logging: bool | None = None) -> Flask:
    """Application factory (used by tests and by ``api.app:app``)."""
    app = Flask(__name__)
    app.json.sort_keys = False
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB request cap
    store = ModelStore(model_dir)
    app.config["MODEL_STORE"] = store
    resolved_log = Path(log_path or os.environ.get("VOYAGE_PREDICTION_LOG", config.LOGS_DIR / config.PREDICTION_LOG_FILE))
    if enable_logging is None:
        enable_logging = os.environ.get("VOYAGE_LOG_PREDICTIONS", "1") != "0"
    app.config["PREDICTION_LOG"] = resolved_log
    app.config["PREDICTION_LOGGING"] = bool(enable_logging)

    # ------------------------------------------------------------ service info
    @app.get("/")
    def index():
        return jsonify(
            {
                "service": SERVICE_NAME,
                "version": SERVICE_VERSION,
                "project": config.PROJECT_TITLE,
                "author": config.AUTHOR,
                "module": config.MODULE,
                "documentation": "README.md · docs/MLOPS_WORKFLOW.md · docs/API_REFERENCE.md",
                "status": "ok",
                "endpoints": {
                    "health": "GET /health",
                    "metadata": "GET /api/v1/metadata",
                    "flight_price": "POST /api/v1/predict/flight-price",
                    "flight_price_batch": "POST /api/v1/predict/flight-price/batch",
                    "gender": "POST /api/v1/predict/gender",
                    "hotels": "POST /api/v1/recommend/hotels",
                    "monitoring": "GET /api/v1/monitoring/summary",
                },
                "disclaimer": "Educational capstone. Predictions are model outputs on a simulated dataset; see /api/v1/metadata for caveats.",
            }
        )

    @app.get("/health")
    def health():
        t0 = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        checks = {}
        missing = []
        load_errors = {}
        for key, filename in [
            ("flight_price", "flight_price_model.joblib"),
            ("gender", "gender_model.joblib"),
            ("recommender", "hotel_recommender.joblib"),
        ]:
            # A file on disk is not enough: an image without a needed library has the file but
            # cannot unpickle it. Load it once (then cached) so a broken pod gets no traffic.
            try:
                getattr(store, key)
                checks[key] = True
            except FileNotFoundError:
                checks[key] = False
                missing.append(filename)
            except Exception as exc:
                checks[key] = False
                load_errors[key] = type(exc).__name__
        healthy = all(checks.values())
        status = "ok" if healthy else "degraded"
        code = 200 if healthy else 503
        return (
            jsonify(
                {
                    "status": status,
                    "service": SERVICE_NAME,
                    "version": SERVICE_VERSION,
                    "artifacts": checks,
                    "missing_artifacts": missing,
                    "load_errors": load_errors,
                    "uptime_seconds": round(time.time() - STARTED_AT, 1),
                    "meta": _meta(request_id, (time.perf_counter() - t0) * 1000),
                }
            ),
            code,
        )

    @app.get("/api/v1/metadata")
    def metadata():
        t0 = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        try:
            p_model = store.flight_price
            g_model = store.gender
            r_model = store.recommender
        except FileNotFoundError as exc:
            return _error(str(exc), "model_unavailable", 503, request_id, (time.perf_counter() - t0) * 1000)
        meta = store.metadata()
        flight_meta = meta.get("flight_price", {})
        gender_meta = meta.get("gender_classification", {})
        rec_meta = meta.get("hotel_recommendation", {})
        return jsonify(
            {
                "service": SERVICE_NAME,
                "version": SERVICE_VERSION,
                "project": config.PROJECT_TITLE,
                "author": config.AUTHOR,
                "trained_at": meta.get("trained_at"),
                "models": {
                    "flight_price": {
                        "model_key": p_model.model_key,
                        "model_version": p_model.model_version,
                        "type": flight_meta.get("model_type", "price table + Ridge fallback"),
                        "features": flight_meta.get("features", regression.PRICE_FEATURES),
                        "target": flight_meta.get("target", "log_price"),
                        "coverage": p_model.coverage(),
                        "warm_cell_reconstruction": flight_meta.get("warm_table_check"),
                        "cold_cell_metrics": flight_meta.get("metrics", {}).get("cold_cell"),
                        "cold_route_metrics": flight_meta.get("metrics", {}).get("cold_route"),
                        "cold_route_cv": flight_meta.get("metrics", {}).get("cold_route_folds"),
                        "cold_cell_cv": flight_meta.get("metrics", {}).get("cold_cell_folds"),
                        "residual_interval_90pct_log": [p_model.residual_q05, p_model.residual_q95],
                        "currency": config.CURRENCY_ASSUMED,
                        "currency_assumed": True,
                        "currency_note": config.CURRENCY_NOTE,
                        "date_note": "Price is date-invariant in this dataset: the 490 (route, cabin, agency) cells cover 2019-09-26 to 2023-07-24 with zero within-cell price variation. A 'date' field is accepted but not used by the model.",
                    },
                    "gender": {
                        "model_key": g_model.model_key,
                        "model_version": g_model.model_version,
                        "type": gender_meta.get("model_type"),
                        "classes": g_model.classes,
                        "metrics": gender_meta.get("metrics", {}),
                        "caveat": classification.CAVEAT,
                    },
                    "hotel_recommender": {
                        "model_key": "hybrid",
                        "model_version": r_model.model_version,
                        "type": rec_meta.get("model_type"),
                        "hotels": r_model.hotels,
                        "weights": r_model.weights,
                        "metrics": rec_meta.get("metrics", {}),
                        "caveat": recommender.CAVEAT,
                    },
                },
                "data": meta.get("data", {}),
                "monitoring": {"prediction_log_file": app.config["PREDICTION_LOG"].name, "prediction_logging": app.config["PREDICTION_LOGGING"]},
                "links": {"github": config.GITHUB_URL, "readme": "README.md", "workflow": "docs/MLOPS_WORKFLOW.md"},
                "meta": _meta(request_id, (time.perf_counter() - t0) * 1000),
            }
        )

    # -------------------------------------------------------- flight price API
    def _price_one(body: dict, request_id: str, latency_ms: float, log: bool = True):
        t0 = time.perf_counter()
        err = _check_fields(body, FLIGHT_FIELDS, request_id, latency_ms)
        if err:
            return None, err
        from_city = body.get("from", body.get("from_city"))
        to_city = body.get("to", body.get("to_city"))
        flight_type = body.get("flightType", body.get("flight_type"))
        agency = body.get("agency")
        try:
            pred = store.flight_price.predict_one(
                from_city=from_city,
                to_city=to_city,
                flight_type=flight_type,
                agency=agency,
                distance=body.get("distance"),
                time=body.get("time"),
            )
        except regression.PriceInputError as exc:
            return None, _error(exc.message, exc.code, 422, request_id, latency_ms)
        latency = (time.perf_counter() - t0) * 1000
        resp = {"prediction": pred, "meta": _meta(request_id, latency)}
        if log:
            _log(
                app.config["PREDICTION_LOG"],
                app.config["PREDICTION_LOGGING"],
                {
                    "endpoint": "predict/flight-price",
                    "request_id": request_id,
                    "from": pred["from"],
                    "to": pred["to"],
                    "flightType": pred["flightType"],
                    "agency": pred["agency"],
                    "distance": pred["distance"],
                    "time": pred["time"],
                    "price": pred["price"],
                    "price_source": pred["price_source"],
                    "known_route": pred["known_route"],
                    "model_version": pred["model_version"],
                    "latency_ms": round(latency, 2),
                    "status": 200,
                },
            )
        return resp, None

    @app.post("/api/v1/predict/flight-price")
    def predict_flight_price():
        t0 = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        body, err = _json_body(request_id, 0.0)
        if err:
            return err
        resp, err = _price_one(body, request_id, (time.perf_counter() - t0) * 1000)
        if err:
            return err
        http_resp = jsonify(resp)
        http_resp.headers["X-Request-ID"] = request_id
        return http_resp

    @app.post("/api/v1/predict/flight-price/batch")
    def predict_flight_price_batch():
        t0 = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        body, err = _json_body(request_id, 0.0)
        if err:
            return err
        unknown = sorted(set(body) - {"items"})
        if unknown:
            return _error(f"Unknown field(s): {', '.join(unknown)}. Allowed: items.", "unknown_field", 400, request_id, 0.0)
        items = body.get("items")
        if not isinstance(items, list) or len(items) == 0:
            return _error("'items' must be a non-empty list of flight requests.", "invalid_value", 422, request_id, 0.0)
        if len(items) > MAX_BATCH:
            return _error(f"'items' may contain at most {MAX_BATCH} requests.", "batch_too_large", 422, request_id, 0.0)
        predictions = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                return _error(f"items[{idx}] must be a JSON object.", "invalid_value", 422, request_id, 0.0)
            sub_id = f"{request_id}-{idx}"
            resp, sub_err = _price_one(item, sub_id, 0.0)
            if sub_err:
                return _error(
                    f"items[{idx}]: {sub_err[0].get_json()['error']['message']}",
                    sub_err[0].get_json()["error"]["code"],
                    422,
                    request_id,
                    0.0,
                    {"item_index": idx},
                )
            predictions.append(resp["prediction"])
        latency = (time.perf_counter() - t0) * 1000
        http_resp = jsonify(
            {
                "count": len(predictions),
                "predictions": predictions,
                "summary": {
                    "price_table_hits": sum(1 for p in predictions if p["price_source"] == "price_table"),
                    "model_fallbacks": sum(1 for p in predictions if p["price_source"] == "model_fallback"),
                    "min_price": min(p["price"] for p in predictions),
                    "max_price": max(p["price"] for p in predictions),
                },
                "meta": _meta(request_id, latency),
            }
        )
        http_resp.headers["X-Request-ID"] = request_id
        return http_resp

    # ------------------------------------------------------------- gender API
    @app.post("/api/v1/predict/gender")
    def predict_gender():
        t0 = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        body, err = _json_body(request_id, 0.0)
        if err:
            return err
        err = _check_fields(body, GENDER_FIELDS, request_id, 0.0)
        if err:
            return err
        try:
            pred = store.gender.predict(name=body.get("name"), company=body.get("company"), age=body.get("age"))
        except classification.GenderInputError as exc:
            return _error(exc.message, exc.code, 422, request_id, (time.perf_counter() - t0) * 1000)
        latency = (time.perf_counter() - t0) * 1000
        _log(
            app.config["PREDICTION_LOG"],
            app.config["PREDICTION_LOGGING"],
            {
                "endpoint": "predict/gender",
                "request_id": request_id,
                "company": body.get("company"),
                "age": body.get("age"),
                "label": pred["label"],
                "confidence": pred["confidence"],
                "model_version": pred["model_version"],
                "latency_ms": round(latency, 2),
                "status": 200,
            },
        )
        http_resp = jsonify({"prediction": pred, "meta": _meta(request_id, latency)})
        http_resp.headers["X-Request-ID"] = request_id
        return http_resp

    # -------------------------------------------------------- recommender API
    @app.post("/api/v1/recommend/hotels")
    def recommend_hotels():
        t0 = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        body, err = _json_body(request_id, 0.0)
        if err:
            return err
        err = _check_fields(body, RECOMMEND_FIELDS, request_id, 0.0)
        if err:
            return err
        top_k = body.get("topK", body.get("top_k", 5))
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            return _error("'topK' must be an integer between 1 and 9.", "invalid_value", 422, request_id, 0.0)
        try:
            result = store.recommender.recommend(body.get("userCode"), top_k=top_k, place=body.get("place"))
        except recommender.RecommendationInputError as exc:
            status = 404 if exc.code == "unknown_user" else 422
            return _error(exc.message, exc.code, status, request_id, (time.perf_counter() - t0) * 1000)
        latency = (time.perf_counter() - t0) * 1000
        _log(
            app.config["PREDICTION_LOG"],
            app.config["PREDICTION_LOGGING"],
            {
                "endpoint": "recommend/hotels",
                "request_id": request_id,
                "userCode": result["userCode"],
                "topK": result["topK"],
                "place": result["place_filter"],
                "top_hotel": result["recommendations"][0]["hotel"] if result["recommendations"] else None,
                "model_version": result["model_version"],
                "latency_ms": round(latency, 2),
                "status": 200,
            },
        )
        http_resp = jsonify({"prediction": result, "meta": _meta(request_id, latency)})
        http_resp.headers["X-Request-ID"] = request_id
        return http_resp

    # ---------------------------------------------------------- monitoring API
    @app.get("/api/v1/monitoring/summary")
    def monitoring_summary():
        t0 = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        log_summary = monitoring.summarize_prediction_log(app.config["PREDICTION_LOG"])
        meta = store.metadata()
        return jsonify(
            {
                "prediction_log": log_summary,
                "drift_report": meta.get("monitoring", {}).get("drift_report", []),
                "drift_split_date": meta.get("monitoring", {}).get("drift_split_date"),
                "note": "Drift is computed on a simulated time split of the project dataset. Point VOYAGE_PREDICTION_LOG at real traffic to monitor live predictions.",
                "meta": _meta(request_id, (time.perf_counter() - t0) * 1000),
            }
        )

    # ------------------------------------------------------------ error handlers
    @app.errorhandler(400)
    def bad_request(e):
        return jsonify({"error": {"code": "bad_request", "message": "Malformed request."}, "meta": {"service": SERVICE_NAME}}), 400

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": {"code": "not_found", "message": "Endpoint not found. See GET / for available routes."}, "meta": {"service": SERVICE_NAME}}), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        return jsonify({"error": {"code": "method_not_allowed", "message": "Method not allowed for this endpoint."}, "meta": {"service": SERVICE_NAME}}), 405

    @app.errorhandler(413)
    def too_large(e):
        return jsonify({"error": {"code": "payload_too_large", "message": "Request body exceeds the 2 MB limit."}, "meta": {"service": SERVICE_NAME}}), 413

    @app.errorhandler(500)
    def internal_error(e):  # pragma: no cover
        return jsonify({"error": {"code": "internal_error", "message": "Unexpected server error."}, "meta": {"service": SERVICE_NAME}}), 500

    return app


# WSGI entry point for `flask --app api.app run` and Waitress (`api.app:app`).
app = create_app()


if __name__ == "__main__":  # pragma: no cover
    app.run(host=os.environ.get("VOYAGE_API_HOST", config.DEFAULT_API_HOST), port=int(os.environ.get("VOYAGE_API_PORT", config.DEFAULT_API_PORT)), debug=False)
