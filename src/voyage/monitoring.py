"""Monitoring helpers: population stability index (PSI) and prediction-log summaries.

There is no live production traffic in this capstone, so monitoring is demonstrated
on a *simulated* time-based split: the earlier part of the dataset acts as the
reference window and the later part as the "current" window. The same functions
can be pointed at real API prediction logs (``logs/predictions.jsonl``).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# PSI
# ---------------------------------------------------------------------------
def _psi_from_props(expected_props: np.ndarray, actual_props: np.ndarray, eps: float = 1e-6) -> float:
    e = np.clip(np.asarray(expected_props, dtype=float), eps, None)
    a = np.clip(np.asarray(actual_props, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index for a numeric feature using expected quantile bins."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    quantiles = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 2:
        return 0.0
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    e_counts, _ = np.histogram(expected, bins=quantiles)
    a_counts, _ = np.histogram(actual, bins=quantiles)
    return _psi_from_props(e_counts / max(e_counts.sum(), 1), a_counts / max(a_counts.sum(), 1))


def psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    """PSI for a categorical feature (unseen categories are included on the actual side)."""
    exp = expected.astype(str).value_counts(normalize=True)
    act = actual.astype(str).value_counts(normalize=True)
    cats = sorted(set(exp.index) | set(act.index))
    e = np.array([exp.get(c, 0.0) for c in cats], dtype=float)
    a = np.array([act.get(c, 0.0) for c in cats], dtype=float)
    return _psi_from_props(e, a)


def psi_verdict(value: float) -> str:
    """Conventional PSI interpretation thresholds."""
    if not np.isfinite(value):
        return "n/a"
    if value < 0.10:
        return "stable"
    if value < 0.25:
        return "moderate shift"
    return "significant shift"


def drift_report(flights: pd.DataFrame, hotels: pd.DataFrame, split_date: str = "2022-01-01") -> pd.DataFrame:
    """Compare an earlier reference window with a later 'current' window."""
    split = pd.Timestamp(split_date)
    rows = []
    f_ref, f_cur = flights[flights["date"] < split], flights[flights["date"] >= split]
    h_ref, h_cur = hotels[hotels["date"] < split], hotels[hotels["date"] >= split]

    for col in ["distance", "time", "price"]:
        v = psi_numeric(f_ref[col].to_numpy(), f_cur[col].to_numpy())
        rows.append({"table": "flights", "feature": col, "psi": round(v, 4), "verdict": psi_verdict(v)})
    for col in ["flightType", "agency"]:
        v = psi_categorical(f_ref[col], f_cur[col])
        rows.append({"table": "flights", "feature": col, "psi": round(v, 4), "verdict": psi_verdict(v)})
    for col in ["days", "price"]:
        v = psi_numeric(h_ref[col].to_numpy(), h_cur[col].to_numpy())
        rows.append({"table": "hotels", "feature": col, "psi": round(v, 4), "verdict": psi_verdict(v)})
    v = psi_categorical(h_ref["name"], h_cur["name"])
    rows.append({"table": "hotels", "feature": "hotel", "psi": round(v, 4), "verdict": psi_verdict(v)})
    v = psi_categorical(f_ref["date"].dt.month, f_cur["date"].dt.month)
    rows.append({"table": "flights", "feature": "month", "psi": round(v, 4), "verdict": psi_verdict(v)})

    out = pd.DataFrame(rows)
    out.attrs["split_date"] = split_date
    return out


# ---------------------------------------------------------------------------
# Prediction log
# ---------------------------------------------------------------------------
def append_prediction_log(path: Path | str, record: dict) -> None:
    """Append one JSON line to the prediction log (best effort, never raises)."""
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **record}
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    except OSError:
        # logging must never break inference
        pass


def load_prediction_log(path: Path | str = config.LOGS_DIR / config.PREDICTION_LOG_FILE) -> pd.DataFrame:
    """Read the JSONL prediction log into a DataFrame (empty DataFrame if absent)."""
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    records = []
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return pd.DataFrame(records)


def summarize_prediction_log(path: Path | str = config.LOGS_DIR / config.PREDICTION_LOG_FILE) -> dict:
    """Summarise traffic, latency, price distribution and source mix from the API log."""
    df = load_prediction_log(path)
    if df.empty:
        return {"records": 0, "endpoints": {}, "note": "No prediction log found."}
    out: dict = {"records": int(len(df))}
    if "endpoint" in df.columns:
        out["endpoints"] = {str(k): int(v) for k, v in df["endpoint"].value_counts().items()}
    if "latency_ms" in df.columns:
        lat = pd.to_numeric(df["latency_ms"], errors="coerce").dropna()
        out["latency_ms"] = {
            "mean": round(float(lat.mean()), 2),
            "p50": round(float(lat.quantile(0.50)), 2),
            "p95": round(float(lat.quantile(0.95)), 2),
            "max": round(float(lat.max()), 2),
        }
    if "price_source" in df.columns:
        out["price_source"] = {str(k): int(v) for k, v in df["price_source"].dropna().value_counts().items()}
    if "price" in df.columns:
        price = pd.to_numeric(df["price"], errors="coerce").dropna()
        if len(price):
            out["predicted_price"] = {
                "count": int(len(price)),
                "min": round(float(price.min()), 2),
                "p50": round(float(price.quantile(0.50)), 2),
                "p95": round(float(price.quantile(0.95)), 2),
                "max": round(float(price.max()), 2),
            }
    if "timestamp" in df.columns and len(df):
        out["first_seen"] = str(df["timestamp"].iloc[0])
        out["last_seen"] = str(df["timestamp"].iloc[-1])
    return out
