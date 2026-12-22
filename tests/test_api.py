"""HTTP contract tests for the Flask API (via the Flask test client)."""
from __future__ import annotations

import json
import shutil

import pytest


def _post(client, path, payload):
    return client.post(path, data=json.dumps(payload), content_type="application/json")


# ---------------------------------------------------------------------------
# Service card, health, metadata
# ---------------------------------------------------------------------------
def test_root_service_card(api_client):
    resp = api_client.get("/")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["service"] == "voyage-analytics-api"
    assert "flight_price" in body["endpoints"]
    assert body["status"] == "ok"


def test_health(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok"
    assert body["artifacts"] == {"flight_price": True, "gender": True, "recommender": True}
    assert body["missing_artifacts"] == []
    assert "latency_ms" in body["meta"]


def test_health_is_503_when_a_model_file_cannot_be_loaded(tmp_path, models_dir):
    """The file exists but does not unpickle: the pod must not be marked ready."""
    from api.app import create_app

    for name in ["gender_model.joblib", "hotel_recommender.joblib"]:
        shutil.copy(models_dir / name, tmp_path / name)
    (tmp_path / "flight_price_model.joblib").write_bytes(b"not a pickle")
    resp = create_app(model_dir=tmp_path, enable_logging=False).test_client().get("/health")
    assert resp.status_code == 503
    body = resp.get_json()
    assert body["status"] == "degraded"
    assert body["artifacts"] == {"flight_price": False, "gender": True, "recommender": True}
    assert "flight_price" in body["load_errors"]


def test_metadata_does_not_expose_server_paths(api_client):
    body = api_client.get("/api/v1/metadata").get_json()
    assert body["monitoring"]["prediction_log_file"] == "predictions.jsonl"


def test_metadata(api_client):
    resp = api_client.get("/api/v1/metadata")
    assert resp.status_code == 200
    body = resp.get_json()
    models = body["models"]
    assert models["flight_price"]["coverage"]["cells"] == 490
    assert models["flight_price"]["coverage"]["routes"] == 70
    assert models["flight_price"]["warm_cell_reconstruction"]["exact_match_pct"] == 100.0
    assert models["gender"]["classes"] == ["female", "male", "none"]
    assert len(models["hotel_recommender"]["hotels"]) == 9
    assert models["flight_price"]["currency_assumed"] is True
    assert "currency_note" in models["flight_price"]
    assert body["links"]["github"] == "https://github.com/miteshchvm/voyage-analytics-mlops"


# ---------------------------------------------------------------------------
# Flight price
# ---------------------------------------------------------------------------
def test_known_cell_prediction(api_client, examples):
    req = examples["flight_price"]["known_cell_request"]
    expected = examples["flight_price"]["known_cell"]["price"]
    resp = _post(api_client, "/api/v1/predict/flight-price", req)
    assert resp.status_code == 200
    body = resp.get_json()
    pred = body["prediction"]
    assert pred["price"] == expected
    assert pred["price_source"] == "price_table"
    assert pred["known_cell"] is True
    assert pred["currency"] == "BRL"
    assert resp.headers.get("X-Request-ID")
    assert body["meta"]["request_id"] == resp.headers["X-Request-ID"]
    assert body["meta"]["latency_ms"] >= 0


def test_known_cell_accepts_date_and_aliases(api_client, examples):
    req = dict(examples["flight_price"]["known_cell_request"])
    resp = _post(api_client, "/api/v1/predict/flight-price", {**req, "date": "2023-01-15"})
    assert resp.status_code == 200
    assert resp.get_json()["prediction"]["price_source"] == "price_table"
    alias_req = {"from_city": req["from"], "to_city": req["to"], "flight_type": req["flightType"], "agency": req["agency"]}
    resp2 = _post(api_client, "/api/v1/predict/flight-price", alias_req)
    assert resp2.status_code == 200
    assert resp2.get_json()["prediction"]["price"] == resp.get_json()["prediction"]["price"]


def test_unseen_cell_uses_fallback(api_client, examples):
    req = examples["flight_price"]["unseen_cell_request"]
    resp = _post(api_client, "/api/v1/predict/flight-price", req)
    assert resp.status_code == 200
    pred = resp.get_json()["prediction"]
    assert pred["price_source"] == "model_fallback"
    assert pred["known_route"] is True
    assert pred["interval"]["low"] <= pred["price"] <= pred["interval"]["high"]


def test_unseen_route_with_distance_and_time(api_client, examples):
    req = examples["flight_price"]["unseen_route_request"]
    resp = _post(api_client, "/api/v1/predict/flight-price", req)
    assert resp.status_code == 200
    pred = resp.get_json()["prediction"]
    assert pred["known_route"] is False and pred["price_source"] == "model_fallback"
    assert pred["interval"] is not None


def test_unseen_route_without_distance_is_422(api_client):
    resp = _post(api_client, "/api/v1/predict/flight-price", {"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic", "agency": "CloudFy"})
    assert resp.status_code == 422
    body = resp.get_json()
    assert body["error"]["code"] == "unknown_route"
    assert "distance" in body["error"]["message"].lower()


@pytest.mark.parametrize(
    "payload,status,code",
    [
        ({}, 422, "missing_field"),
        ({"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "economic"}, 422, "missing_field"),
        ({"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "economic", "agency": "CloudFy", "origin": "x"}, 400, "unknown_field"),
        ({"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "business", "agency": "CloudFy"}, 422, "unsupported_value"),
        ({"from": "Aracaju (SE)", "to": "Aracaju (SE)", "flightType": "economic", "agency": "CloudFy"}, 422, "invalid_route"),
    ],
)
def test_flight_validation_errors(api_client, payload, status, code):
    resp = _post(api_client, "/api/v1/predict/flight-price", payload)
    assert resp.status_code == status, resp.get_data(as_text=True)
    assert resp.get_json()["error"]["code"] == code


def test_invalid_json_body(api_client):
    resp = api_client.post("/api/v1/predict/flight-price", data="{not json", content_type="application/json")
    assert resp.status_code == 400
    assert resp.get_json()["error"]["code"] == "invalid_json"


def test_batch_prediction(api_client, examples):
    items = [examples["flight_price"]["known_cell_request"], examples["flight_price"]["unseen_cell_request"], examples["flight_price"]["unseen_route_request"]]
    resp = _post(api_client, "/api/v1/predict/flight-price/batch", {"items": items})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["count"] == 3
    assert body["summary"]["price_table_hits"] == 1
    assert body["summary"]["model_fallbacks"] == 2
    assert body["summary"]["min_price"] <= body["summary"]["max_price"]


def test_batch_rejects_bad_item(api_client, examples):
    items = [examples["flight_price"]["known_cell_request"], {"from": "Aracaju (SE)"}]
    resp = _post(api_client, "/api/v1/predict/flight-price/batch", {"items": items})
    assert resp.status_code == 422
    body = resp.get_json()
    assert body["error"]["details"]["item_index"] == 1


def test_batch_rejects_empty(api_client):
    resp = _post(api_client, "/api/v1/predict/flight-price/batch", {"items": []})
    assert resp.status_code == 422
    assert resp.get_json()["error"]["code"] == "invalid_value"


# ---------------------------------------------------------------------------
# Gender
# ---------------------------------------------------------------------------
def test_gender_prediction(api_client, examples):
    for req in examples["gender"]["requests"]:
        resp = _post(api_client, "/api/v1/predict/gender", req)
        assert resp.status_code == 200
        pred = resp.get_json()["prediction"]
        assert pred["label"] in {"female", "male", "none"}
        assert abs(sum(pred["probabilities"].values()) - 1.0) < 0.01
        assert pred["caveat"]


def test_gender_validation(api_client):
    assert _post(api_client, "/api/v1/predict/gender", {"name": "Alex Morgan"}).status_code == 422
    resp = _post(api_client, "/api/v1/predict/gender", {"name": "Alex Morgan", "company": "Nope Inc", "age": 30})
    assert resp.status_code == 422 and resp.get_json()["error"]["code"] == "unsupported_value"
    resp = _post(api_client, "/api/v1/predict/gender", {"name": "Alex Morgan", "company": "4You", "age": 5})
    assert resp.status_code == 422 and resp.get_json()["error"]["code"] == "invalid_number"


# ---------------------------------------------------------------------------
# Recommender
# ---------------------------------------------------------------------------
def test_hotel_recommendation(api_client):
    resp = _post(api_client, "/api/v1/recommend/hotels", {"userCode": 0, "topK": 4})
    assert resp.status_code == 200
    pred = resp.get_json()["prediction"]
    assert pred["userCode"] == 0
    assert len(pred["recommendations"]) == 4
    assert pred["recommendations"][0]["rank"] == 1
    assert "caveat" in pred


def test_hotel_recommendation_place_filter(api_client):
    resp = _post(api_client, "/api/v1/recommend/hotels", {"userCode": 0, "topK": 5, "place": "Salvador (BH)"})
    assert resp.status_code == 200
    recs = resp.get_json()["prediction"]["recommendations"]
    assert len(recs) == 1 and recs[0]["place"] == "Salvador (BH)"


def test_hotel_recommendation_errors(api_client):
    resp = _post(api_client, "/api/v1/recommend/hotels", {"userCode": 999999})
    assert resp.status_code == 404 and resp.get_json()["error"]["code"] == "unknown_user"
    resp = _post(api_client, "/api/v1/recommend/hotels", {"userCode": 0, "topK": 99})
    assert resp.status_code == 422
    resp = _post(api_client, "/api/v1/recommend/hotels", {})
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Monitoring, logging, generic errors
# ---------------------------------------------------------------------------
def test_monitoring_summary(api_client):
    _post(api_client, "/api/v1/predict/flight-price", {"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "economic", "agency": "CloudFy"})
    resp = api_client.get("/api/v1/monitoring/summary")
    assert resp.status_code == 200
    body = resp.get_json()
    assert len(body["drift_report"]) >= 8
    assert body["prediction_log"]["records"] >= 1
    assert body["prediction_log"]["endpoints"].get("predict/flight-price", 0) >= 1


def test_prediction_logging_writes_jsonl(api_client, examples, tmp_path):
    req = examples["flight_price"]["known_cell_request"]
    _post(api_client, "/api/v1/predict/flight-price", req)
    _post(api_client, "/api/v1/predict/gender", examples["gender"]["requests"][0])
    _post(api_client, "/api/v1/recommend/hotels", {"userCode": 0, "topK": 3})
    log_file = tmp_path / "predictions.jsonl"
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    assert {r["endpoint"] for r in lines} == {"predict/flight-price", "predict/gender", "recommend/hotels"}
    assert all("latency_ms" in r and r["status"] == 200 for r in lines)
    fp = next(r for r in lines if r["endpoint"] == "predict/flight-price")
    assert fp["price_source"] == "price_table" and fp["price"] > 0


def test_unknown_endpoint_and_method(api_client):
    assert api_client.get("/api/v1/does-not-exist").status_code == 404
    assert api_client.get("/api/v1/predict/flight-price").status_code == 405
    assert api_client.get("/api/v1/predict/gender").status_code == 405
