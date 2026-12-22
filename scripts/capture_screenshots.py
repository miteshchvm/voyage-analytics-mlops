"""Capture live evidence: API benchmark, API evidence page, Streamlit and MLflow screenshots.

Prerequisites (run in separate terminals from the project root):
    python -m waitress --host=127.0.0.1 --port=8000 api.app:app
    python -m streamlit run streamlit_app/app.py --server.headless true --server.port 8501
    mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db \
                  --artifacts-destination mlflow/artifacts --host 127.0.0.1 --port 5000

Usage:
    python scripts/capture_screenshots.py
    python scripts/capture_screenshots.py --skip-mlflow
    python scripts/capture_screenshots.py --api-url http://127.0.0.1:8000 --streamlit-url http://127.0.0.1:8501

Outputs:
    docs/verification/api_benchmark.json
    docs/verification/api_live_evidence.html
    docs/verification/screenshots/api_live.png
    docs/verification/screenshots/streamlit_*.png
    docs/verification/screenshots/mlflow_ui.png, mlflow_run_ridge.png, mlflow_registry.png
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VER_DIR = PROJECT_ROOT / "docs" / "verification"
SHOT_DIR = VER_DIR / "screenshots"
TMP_DIR = PROJECT_ROOT / "tmp" / "playwright"
TMP_DIR.mkdir(parents=True, exist_ok=True)
# The user temp directory can be locked down by policy; point Playwright/Python at
# a project-local temp dir so the browser can start.
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ["TMPDIR"] = str(TMP_DIR)
import tempfile  # noqa: E402

tempfile.tempdir = str(TMP_DIR)


def _find_chromium() -> str | None:
    """Locate an installed Playwright Chromium (this venv's Playwright may expect another revision)."""
    explicit = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
    if explicit and Path(explicit).exists():
        return explicit
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright"
    candidates = sorted(base.glob("chromium-*/chrome-win64/chrome.exe"))
    if not candidates:
        candidates = sorted(base.glob("chromium-*/chrome-linux/chrome"))
    return str(candidates[-1]) if candidates else None


def _launch(pw, headless: bool = True):
    exe = _find_chromium()
    if exe:
        return pw.chromium.launch(headless=headless, executable_path=exe, args=["--no-sandbox", "--disable-dev-shm-usage"])
    return pw.chromium.launch(headless=headless)


# ---------------------------------------------------------------------------
# API benchmark + evidence page
# ---------------------------------------------------------------------------
def benchmark_api(api_url: str, n: int = 60) -> dict:
    import requests

    api_url = api_url.rstrip("/")
    examples = json.loads((PROJECT_ROOT / "models" / "prediction_examples.json").read_text(encoding="utf-8"))
    fp = examples["flight_price"]
    calls = [
        ("GET", "/health", None),
        ("GET", "/api/v1/metadata", None),
        ("POST", "/api/v1/predict/flight-price", fp["known_cell_request"]),
        ("POST", "/api/v1/predict/flight-price", fp["unseen_cell_request"]),
        ("POST", "/api/v1/predict/flight-price", fp["unseen_route_request"]),
        ("POST", "/api/v1/predict/flight-price/batch", {"items": [fp["known_cell_request"], fp["unseen_cell_request"], fp["unseen_route_request"]]}),
        ("POST", "/api/v1/predict/gender", examples["gender"]["requests"][0]),
        ("POST", "/api/v1/recommend/hotels", {"userCode": 0, "topK": 5}),
    ]
    # warm-up + capture one sample response per call
    samples = []
    for method, path, payload in calls:
        if method == "GET":
            r = requests.get(api_url + path, timeout=10)
        else:
            r = requests.post(api_url + path, json=payload, timeout=10)
        r.raise_for_status()
        samples.append({"method": method, "path": path, "request": payload, "status": r.status_code, "response": r.json()})

    timings: dict[str, list[float]] = {}
    for _ in range(n):
        for method, path, payload in calls:
            key = f"{method} {path}" if path != "/api/v1/predict/flight-price" else f"POST {path} ({'known' if payload == fp['known_cell_request'] else 'unseen cell' if payload == fp['unseen_cell_request'] else 'unseen route'})"
            t0 = time.perf_counter()
            if method == "GET":
                r = requests.get(api_url + path, timeout=10)
            else:
                r = requests.post(api_url + path, json=payload, timeout=10)
            dt = (time.perf_counter() - t0) * 1000
            r.raise_for_status()
            timings.setdefault(key, []).append(dt)

    summary = {}
    for key, vals in timings.items():
        vals_sorted = sorted(vals)
        summary[key] = {
            "calls": len(vals),
            "mean_ms": round(statistics.mean(vals), 2),
            "p50_ms": round(statistics.median(vals), 2),
            "p95_ms": round(vals_sorted[int(0.95 * (len(vals_sorted) - 1))], 2),
            "max_ms": round(max(vals), 2),
        }
    # error-path samples
    error_cases = [
        ("POST", "/api/v1/predict/flight-price", {"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic", "agency": "CloudFy"}),
        ("POST", "/api/v1/predict/flight-price", {"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "business", "agency": "CloudFy"}),
        ("POST", "/api/v1/recommend/hotels", {"userCode": 999999}),
        ("GET", "/api/v1/does-not-exist", None),
    ]
    errors = []
    for method, path, payload in error_cases:
        r = requests.request(method, api_url + path, json=payload, timeout=10) if payload is not None else requests.request(method, api_url + path, timeout=10)
        errors.append({"method": method, "path": path, "request": payload, "status": r.status_code, "response": r.json()})

    result = {
        "captured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "api_url": api_url,
        "calls_per_endpoint": n,
        "served_by": "Waitress (live HTTP server, localhost)",
        "latency": summary,
        "samples": samples,
        "error_cases": errors,
        "note": "Latency includes HTTP + JSON + WSGI overhead on localhost; it is a smoke benchmark, not a load test.",
    }
    (VER_DIR / "api_benchmark.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def build_api_evidence_html(result: dict) -> Path:
    def esc(obj) -> str:
        return html.escape(json.dumps(obj, indent=2, ensure_ascii=False))

    cards = []
    for s in result["samples"]:
        req = s["request"]
        req_txt = json.dumps(req, ensure_ascii=False) if req is not None else "-"
        cards.append(
            f"""
            <div class="card">
              <div class="row"><span class="method">{html.escape(s['method'])}</span><span class="path">{html.escape(s['path'])}</span><span class="status">{s['status']}</span></div>
              <div class="req"><b>Request</b><pre>{html.escape(req_txt)}</pre></div>
              <div class="resp"><b>Response</b><pre>{esc(s['response'])}</pre></div>
            </div>"""
        )
    err_rows = "".join(
        f"<tr><td>{html.escape(e['method'])}</td><td>{html.escape(e['path'])}</td><td>{e['status']}</td><td><code>{html.escape(e['response']['error']['code'])}</code></td><td>{html.escape(e['response']['error']['message'])}</td></tr>"
        for e in result["error_cases"]
    )
    lat_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v['calls']}</td><td>{v['mean_ms']:.2f}</td><td>{v['p50_ms']:.2f}</td><td>{v['p95_ms']:.2f}</td><td>{v['max_ms']:.2f}</td></tr>"
        for k, v in result["latency"].items()
    )
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Voyage Analytics: API live evidence</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #F7F4EC; color: #12324A; margin: 0; padding: 28px 34px; }}
  .hero {{ background: linear-gradient(120deg,#12324A,#1B8A9B); color: #fff; border-radius: 14px; padding: 20px 26px; margin-bottom: 18px; }}
  .hero h1 {{ margin: 0 0 4px 0; font-size: 24px; }} .hero p {{ margin: 0; color: #D8EEF2; font-size: 13px; }}
  h2 {{ font-size: 16px; margin: 20px 0 8px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .card {{ background: #fff; border: 1px solid #E3E8ED; border-radius: 10px; padding: 10px 12px; }}
  .row {{ display: flex; gap: 8px; align-items: center; margin-bottom: 6px; }}
  .method {{ background: #12324A; color: #fff; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 5px; }}
  .path {{ font-family: Consolas, monospace; font-size: 12px; font-weight: 600; }}
  .status {{ margin-left: auto; background: #E4F1F2; color: #12616C; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 999px; }}
  pre {{ background: #F4F7F9; border-radius: 6px; padding: 7px 9px; font-size: 10px; line-height: 1.35; white-space: pre-wrap; word-break: break-word; margin: 3px 0 7px 0; max-height: 400px; overflow: hidden; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; border-radius: 10px; overflow: hidden; font-size: 12px; }}
  th {{ background: #12324A; color: #fff; text-align: left; padding: 7px 9px; }} td {{ padding: 6px 9px; border-bottom: 1px solid #E9EDF1; }}
  .note {{ color: #6B7785; font-size: 12px; margin-top: 10px; }}
</style></head><body>
  <div class="hero">
    <h1>✈️ Voyage Analytics: live API evidence</h1>
    <p>Captured {result['captured_at']} from <b>{html.escape(result['api_url'])}</b> · Waitress live HTTP server · Flask app <code>api.app:app</code> · model v1.0.0</p>
  </div>
  <h2>Live request / response samples</h2>
  <div class="grid">{''.join(cards)}</div>
  <h2>Latency benchmark ({result['calls_per_endpoint']} calls per endpoint, localhost)</h2>
  <table><tr><th>Endpoint</th><th>Calls</th><th>Mean (ms)</th><th>p50 (ms)</th><th>p95 (ms)</th><th>Max (ms)</th></tr>{lat_rows}</table>
  <h2>Error handling</h2>
  <table><tr><th>Method</th><th>Path</th><th>Status</th><th>Code</th><th>Message</th></tr>{err_rows}</table>
  <p class="note">{html.escape(result['note'])}</p>
</body></html>"""
    out = VER_DIR / "api_live_evidence.html"
    out.write_text(page, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Screenshots
# ---------------------------------------------------------------------------
def capture_api(api_url: str, result: dict, page) -> None:
    evidence = build_api_evidence_html(result)
    page.set_viewport_size({"width": 1500, "height": 1100})
    page.goto(evidence.as_uri(), wait_until="load")
    page.wait_for_timeout(800)
    page.screenshot(path=str(SHOT_DIR / "api_live.png"), full_page=True)
    print(f"  captured api_live.png ({evidence.name})")


def capture_streamlit(url: str, page) -> None:
    page.set_viewport_size({"width": 1480, "height": 1080})
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    page.wait_for_selector("text=Voyage Analytics", timeout=60000)
    page.wait_for_timeout(3500)
    page.screenshot(path=str(SHOT_DIR / "streamlit_flight_price.png"), full_page=True)
    print("  captured streamlit_flight_price.png")

    # Unseen route: the fallback model answers and shows its 90 percent interval.
    try:
        for label, city in [("From", "Rio de Janeiro (RJ)"), ("To", "Salvador (BH)"), ("Cabin", "economic"), ("Agency", "CloudFy")]:
            box = page.get_by_role("combobox", name=label).first
            box.click()
            box.fill(city)
            page.wait_for_timeout(400)
            page.keyboard.press("Enter")
            page.wait_for_timeout(1500)
        page.wait_for_selector("text=90% empirical interval:", timeout=15000)
        page.screenshot(path=str(SHOT_DIR / "streamlit_unseen_route.png"), full_page=True)
        print("  captured streamlit_unseen_route.png")
    except Exception as exc:
        print(f"  WARNING: could not capture the unseen-route view: {exc}")

    tabs = [
        ("Gender", "streamlit_gender.png"),
        ("Hotel recommender", "streamlit_recommender.png"),
        ("Monitoring", "streamlit_monitoring.png"),
    ]
    for label, fname in tabs:
        try:
            tab = page.get_by_role("tab", name=label)
            tab.click()
            page.wait_for_timeout(2600)
            page.screenshot(path=str(SHOT_DIR / fname), full_page=True)
            print(f"  captured {fname}")
        except Exception as exc:
            print(f"  WARNING: could not capture tab '{label}': {exc}")


def _close_mlflow_panels(page) -> None:
    """Close the assistant panel and any announcement dialog so they do not cover the data."""
    for name in ("Close", "Close"):
        button = page.get_by_role("button", name=name)
        if button.count():
            button.last.click()
            page.wait_for_timeout(600)


def capture_mlflow(url: str, page) -> None:
    page.set_viewport_size({"width": 2000, "height": 760})
    page.goto(url.rstrip("/") + "/#/experiments/1", wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(6000)
    # MLflow 3 opens on the GenAI overview; the experiment's runs live under "Training runs".
    try:
        page.get_by_text("Training runs", exact=True).first.click()
        page.wait_for_timeout(3500)
    except Exception as exc:
        print(f"  WARNING: could not switch to Training runs: {exc}")
    try:
        page.wait_for_selector("text=flight-price-ridge", timeout=30000)
    except Exception as exc:
        print(f"  WARNING: MLflow UI did not show the expected run: {exc}")
    _close_mlflow_panels(page)
    # Show the metrics as table columns; without this the list has only run names.
    try:
        page.get_by_role("button", name="Columns", exact=True).click()
        for metric in ("cold_route_rmse_mean", "cold_route_r2_mean", "cold_cell_rmse_mean", "cold_cell_r2_mean"):
            page.get_by_placeholder("Search columns").fill(metric)
            page.wait_for_timeout(500)
            page.get_by_text(metric, exact=True).last.click()
            page.wait_for_timeout(300)
        page.keyboard.press("Escape")
    except Exception as exc:
        print(f"  WARNING: could not add metric columns: {exc}")
    page.wait_for_timeout(2500)
    page.screenshot(path=str(SHOT_DIR / "mlflow_ui.png"), full_page=False)
    print("  captured mlflow_ui.png")

    # One run with its parameters and metrics, then the model registry.
    ledger = json.loads((PROJECT_ROOT / "models" / "mlflow_runs.json").read_text(encoding="utf-8"))
    run_id = next(r["run_id"] for r in ledger["runs"] if "flight-price-ridge" in json.dumps(r))
    for path, marker, name in [
        (f"/#/experiments/1/runs/{run_id}", "text=cold_route_rmse_mean", "mlflow_run_ridge.png"),
        ("/#/models", "text=voyage-flight-price-fallback", "mlflow_registry.png"),
    ]:
        page.goto(url.rstrip("/") + path, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_selector(marker, timeout=45000)
        page.wait_for_timeout(2000)
        _close_mlflow_panels(page)
        page.set_viewport_size({"width": 1560, "height": 1500 if name == "mlflow_run_ridge.png" else 700})
        page.wait_for_timeout(1500)
        page.screenshot(path=str(SHOT_DIR / name), full_page=False)
        print(f"  captured {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture live API/Streamlit/MLflow evidence.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--streamlit-url", default="http://127.0.0.1:8501")
    parser.add_argument("--mlflow-url", default="http://127.0.0.1:5000")
    parser.add_argument("--calls", type=int, default=60, help="Benchmark calls per API endpoint.")
    parser.add_argument("--skip-api", action="store_true")
    parser.add_argument("--skip-streamlit", action="store_true")
    parser.add_argument("--skip-mlflow", action="store_true")
    args = parser.parse_args()

    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    VER_DIR.mkdir(parents=True, exist_ok=True)
    result = None
    if not args.skip_api:
        print("Benchmarking API ...")
        result = benchmark_api(args.api_url, n=args.calls)
        print("  p95 latency (ms):", {k: v["p95_ms"] for k, v in result["latency"].items()})

    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = _launch(pw)
        page = browser.new_page(viewport={"width": 1480, "height": 1080})
        if result is not None:
            try:
                capture_api(args.api_url, result, page)
            except Exception as exc:
                print(f"  WARNING: API evidence screenshot failed: {exc}")
        if not args.skip_streamlit:
            try:
                capture_streamlit(args.streamlit_url, page)
            except Exception as exc:
                print(f"  WARNING: Streamlit capture failed: {exc}")
        if not args.skip_mlflow:
            try:
                import requests

                if requests.get(args.mlflow_url.rstrip("/") + "/health", timeout=4).status_code == 200:
                    capture_mlflow(args.mlflow_url, page)
                else:
                    print("  MLflow server not healthy; skipping UI screenshot.")
            except Exception as exc:
                print(f"  WARNING: MLflow capture failed: {exc}")
        browser.close()
    print("Screenshot capture complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
