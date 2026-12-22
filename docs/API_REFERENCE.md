# Voyage Analytics REST API: Reference

**Base URL (local):** `http://127.0.0.1:8000` · **API version:** `v1` · **Service version:** `1.0.0`

Start the server from the repository root:

```powershell
python -m waitress --host=127.0.0.1 --port=8000 api.app:app
# or, for development
python -m flask --app api.app run --port 8000
# the container uses the same server
waitress-serve --host=0.0.0.0 --port=8000 --threads=4 api.app:app
```

- **Content type:** all `POST` requests require `Content-Type: application/json` and a JSON object body (max 2 MB).
- **Common metadata:** every response (including errors) has `meta`: `request_id`, `service`, `service_version`, `api_version`, `timestamp`, `latency_ms`. The `X-Request-ID` response header echoes the request ID.
- **Model version:** `1.0.0` (reported in payloads and `meta.service_version`).
- **Currency/units:** the dataset does not document them. Prices are labelled `BRL` with `currency_assumed: true`, and distance and time are assumed to be km and hours.

---

## 1. `GET /`: service card

Returns the service name, version, project metadata, endpoint index and a disclaimer.

```json
{
  "service": "voyage-analytics-api",
  "version": "1.0.0",
  "project": "Voyage Analytics: Integrating MLOps in Travel",
  "author": "Mitesh Chavan",
  "endpoints": {
    "health": "GET /health",
    "metadata": "GET /api/v1/metadata",
    "flight_price": "POST /api/v1/predict/flight-price",
    "flight_price_batch": "POST /api/v1/predict/flight-price/batch",
    "gender": "POST /api/v1/predict/gender",
    "hotels": "POST /api/v1/recommend/hotels",
    "monitoring": "GET /api/v1/monitoring/summary"
  }
}
```

## 2. `GET /health`

Liveness and readiness probe. It loads all three models. It returns 200 when they load and 503 (`status: "degraded"`) if a file is missing or a model cannot be loaded. The reason is in `load_errors`.

```json
{
  "status": "ok",
  "service": "voyage-analytics-api",
  "version": "1.0.0",
  "artifacts": {"flight_price": true, "gender": true, "recommender": true},
  "missing_artifacts": [],
  "load_errors": {},
  "uptime_seconds": 42.1,
  "meta": {"request_id": "…", "latency_ms": 0.4, …}
}
```

## 3. `GET /api/v1/metadata`

Model versions, feature lists, table coverage, warm-cell reconstruction check, evaluation metrics, residual interval, currency/date notes, caveats, data hashes, monitoring settings and links.

Key fields:

| Field | Meaning |
|---|---|
| `models.flight_price.coverage` | 490 cells, 70 routes, 9 cities, cabins, agencies, price range |
| `models.flight_price.warm_cell_reconstruction` | 490/490 exact, max abs error 0.0 |
| `models.flight_price.cold_cell_metrics` / `cold_route_metrics` | Pooled OOF R², RMSE, MAE, MAPE, median AE |
| `models.flight_price.cold_cell_cv` / `cold_route_cv` | 5-fold mean ± sd |
| `models.flight_price.residual_interval_90pct_log` | log-residual 5th/95th percentiles |
| `models.gender.metrics` | holdout, CV, male/female check, majority baseline, `caveat` |
| `models.hotel_recommender.metrics` | weights, test and popularity metrics, permutation, McNemar, `caveat` |
| `data` | file hashes/sizes, rows, date ranges, price cells, currency note |

Returns 503 if a model file is missing.

## 4. `POST /api/v1/predict/flight-price`

Predict one flight price. Known `(from, to, flightType, agency)` cells return the exact table price. Everything else uses the Ridge fallback and adds a range. The range is a nominal 90% interval, and on held-out routes it covered 88% of the prices.

**Request fields**

| Field | Type | Required | Notes |
|---|---|---|---|
| `from` | string | yes | City, e.g. `"Aracaju (SE)"`, any letter case, alias `from_city` |
| `to` | string | yes | City, must differ from `from`, alias `to_city` |
| `flightType` | string | yes | `economic`, `premium`, `firstClass`, any letter case, alias `flight_type` |
| `agency` | string | yes | `CloudFy`, `Rainbow`, `FlyingDrops`, any letter case |
| `distance` | number | only for an unseen route | Assumed km, positive |
| `time` | number | only for an unseen route | Assumed hours, positive |
| `date` | string | no | Accepted (ISO or any string) but not used, because price does not change with the date in this dataset |

**Known cell: request / response**

```json
{"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "economic", "agency": "CloudFy"}
```

```json
{
  "prediction": {
    "price": 472.72,
    "currency": "BRL",
    "currency_assumed": true,
    "price_source": "price_table",
    "known_cell": true,
    "known_route": true,
    "route": "Aracaju (SE) -> Brasilia (DF)",
    "from": "Aracaju (SE)",
    "to": "Brasilia (DF)",
    "flightType": "economic",
    "agency": "CloudFy",
    "distance": 425.98,
    "time": 1.11,
    "distance_unit": "km",
    "time_unit": "hours",
    "interval": null,
    "model_key": "ridge_full",
    "model_version": "1.0.0"
  },
  "meta": {"request_id": "…", "latency_ms": 0.8, "service_version": "1.0.0", "timestamp": "…"}
}
```

**Unseen cell on a known route** (e.g. `FlyingDrops` only sells `firstClass`, so `economic` + `FlyingDrops` is not in the table):

```json
{"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "economic", "agency": "FlyingDrops"}
```

The reply has `price_source: "model_fallback"`, `known_route: true`, `known_cell: false`, `interval: {low, high, level: 0.9, method}`.

**Unseen route** (the two missing pairs are Rio de Janeiro ↔ Salvador, so distance and time are needed):

```json
{"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic", "agency": "CloudFy", "distance": 620, "time": 1.61}
```

The reply has `price: 763.30`, `price_source: "model_fallback"`, `known_route: false`, `interval: {low: 590.69, high: 969.89, level: 0.9, …}`. Without `distance` and `time`, the API returns 422 `unknown_route`.

**Errors**

| HTTP | Code | When |
|---|---|---|
| 400 | `invalid_json` | Body is not valid JSON / not an object |
| 400 | `unknown_field` | Field that is not accepted (e.g. `origin`) |
| 422 | `missing_field` | Required field absent/empty |
| 422 | `unsupported_value` | Unknown cabin or agency |
| 422 | `invalid_route` | `from` equals `to` |
| 422 | `unknown_route` | Route not in the table and no distance/time supplied |
| 422 | `invalid_number` | Non-numeric or non-positive distance/time |

## 5. `POST /api/v1/predict/flight-price/batch`

Up to 1,000 flight requests in one call.

```json
{"items": [
  {"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "economic", "agency": "CloudFy"},
  {"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic", "agency": "CloudFy", "distance": 620, "time": 1.61}
]}
```

Response: `count`, `predictions` (same shape as the single endpoint), `summary` (`price_table_hits`, `model_fallbacks`, `min_price`, `max_price`), `meta`. If any item is invalid, the whole batch fails with 422 and `error.details.item_index` names the item. An empty list gives 422 `invalid_value`, and more than 1,000 items give 422 `batch_too_large`.

## 6. `POST /api/v1/predict/gender`

Predicts the *recorded* gender label (`female`, `male`, `none`) with probabilities and a caveat.

**Request**

| Field | Type | Required | Notes |
|---|---|---|---|
| `name` | string | yes | First token used, max 120 characters |
| `company` | string | yes | `4You`, `Acme Factory`, `Monsters CYA`, `Umbrella LTDA`, `Wonka Company`, any letter case |
| `age` | number | yes | 18–100 |

```json
{"name": "Wilma Mcinnis", "company": "4You", "age": 48}
```

```json
{
  "prediction": {
    "label": "female",
    "interpretation": "female",
    "confidence": 0.7321,
    "confidence_band": "high",
    "probabilities": {"female": 0.7321, "male": 0.1352, "none": 0.1327},
    "runner_up": "male",
    "first_name_used": "wilma",
    "model_version": "1.0.0",
    "caveat": "Name-based gender inference is a statistical proxy for the recorded label, not a statement about gender identity. 'none' means undisclosed/not stated. Do not use this output for consequential decisions about people."
  },
  "meta": {…}
}
```

- `label: "none"` comes with `interpretation: "undisclosed / not stated"`.
- `confidence_band`: `high` (≥ 0.70), `medium` (≥ 0.50), `low` (< 0.50).
- Errors: `422 missing_field`, `422 unsupported_value` (company), `422 invalid_number` (age).
- **Privacy:** the raw name is not written to the prediction log (only company and age).

## 7. `POST /api/v1/recommend/hotels`

Ranks hotels for a user with a hybrid prior (history 0.50 + popularity 0.30 + company 0.20, company-eligibility mask).

**Request**

| Field | Type | Required | Notes |
|---|---|---|---|
| `userCode` | int | yes | 0–1,339 (users table), 404 if unknown |
| `topK` | int | no | 1–9, default 5 (alias `top_k`) |
| `place` | string | no | One of the 9 places, e.g. `"Salvador (BH)"`. Restricts the result to that destination |

```json
{"userCode": 0, "topK": 3}
```

```json
{
  "prediction": {
    "userCode": 0,
    "company": "4You",
    "topK": 3,
    "place_filter": null,
    "recommendations": [
      {"rank": 1, "hotel": "Hotel K", "place": "Salvador (BH)", "price_per_night": 263.41,
       "currency": "BRL", "currency_assumed": true, "score": 0.186,
       "reason": "You have stayed at Hotel K 7 times; popular with 4You travellers (13% of their stays)",
       "components": {"user_stays": 7, "popularity_share": 0.1256, "company_share": 0.1271}}
    ],
    "user_history": [{"hotel": "Hotel K", "stays": 7}],
    "weights": {"history": 0.5, "popularity": 0.3, "company": 0.2, "month": 0.0, "use_company_mask": true},
    "model_version": "1.0.0",
    "caveat": "Hotel choices in this dataset are close to uniform and user histories are short; recommendations are a popularity + history + company-eligibility prior, not a strong personalisation claim."
  },
  "meta": {…}
}
```

- Cold-start users (no hotel history; 22 at test time) receive a ranking from popularity and the company prior.
- Errors: `404 unknown_user`, `422 invalid_value` (topK/type), `422 unsupported_value` (place).

## 8. `GET /api/v1/monitoring/summary`

Returns the prediction-log summary (records, endpoints, latency mean/p50/p95, source mix, predicted-price distribution, first/last seen), the drift PSI table and a note that drift is computed on a simulated time split.

---

## Error envelope

```json
{
  "error": {"code": "unknown_route", "message": "No route data for 'Rio de Janeiro (RJ) -> Salvador (BH)'. Supply positive 'distance' and 'time' to price an unseen route (cold-route fallback).", "details": {"item_index": 0}},
  "meta": {"request_id": "…", "latency_ms": 0.5, "service": "voyage-analytics-api", "service_version": "1.0.0", "api_version": "v1", "timestamp": "…"}
}
```

`details` appears only where relevant (e.g. `unknown_fields`, `item_index`).

## Behaviour under load and limits

- Models are loaded once and cached in the process. The price table is a Python dict (O(1) lookup), and the fallback is one scikit-learn pipeline call.
- Waitress serves with 4 threads, and the container uses the same command. Kubernetes is configured to scale from 2 to 6 replicas at a target of 70% CPU. This has not been run on a cluster.
- Limits: 2 MB request body, 1,000 batch items, 120-char name, age 18–100, topK 1–9.
- **Not implemented:** authentication/API keys, per-client rate limiting, TLS, request-schema versioning. In production these belong at an API gateway. The report lists them under limitations and future work.

## Quick test commands

These work in Windows PowerShell. `curl.exe -d '{"a":1}'` does not, because PowerShell 5.1 removes the inner quotes and the API answers `invalid_json`.

```powershell
$api = "http://127.0.0.1:8000"
Invoke-RestMethod "$api/health"
Invoke-RestMethod "$api/api/v1/metadata" | ConvertTo-Json -Depth 8

$body = '{"from":"Aracaju (SE)","to":"Brasilia (DF)","flightType":"economic","agency":"CloudFy"}'
Invoke-RestMethod -Method Post -Uri "$api/api/v1/predict/flight-price" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5

$body = '{"name":"Wilma Mcinnis","company":"4You","age":48}'
Invoke-RestMethod -Method Post -Uri "$api/api/v1/predict/gender" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5

$body = '{"userCode":0,"topK":3}'
Invoke-RestMethod -Method Post -Uri "$api/api/v1/recommend/hotels" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6

Invoke-RestMethod "$api/api/v1/monitoring/summary" | ConvertTo-Json -Depth 6
```

Automated contract tests: `pytest -q tests/test_api.py` (24 tests). Live benchmark and captured request/response samples: `docs/verification/api_benchmark.json` and `docs/verification/api_live_evidence.html`.
