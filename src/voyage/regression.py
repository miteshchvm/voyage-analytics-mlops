"""Flight-price regression: price table + cold-start fallback model.

Why this design?
----------------
The flights table contains 271,888 legs, but price is constant within every
(origin, destination, cabin, agency) cell: there are only **490 unique prices**.
A model that receives route, cabin and agency can therefore reproduce the table
exactly. That is useful for serving known routes, but it is memorisation rather
than predictive skill, so the project evaluates three protocols:

1. **Warm cell**: lookup in the 490-cell price table (exact by construction).
2. **Cold cell**: 20% of the 490 cells are held out; predict a cabin/agency
   combination on a route that was seen in training (route effects are known).
3. **Cold route**: entire routes are held out (5-fold GroupKFold by route); the
   model must price journeys to/from city pairs it has never seen. This is the
   main metric for the fallback model.

The deployed artifact is a hybrid: an exact price-table lookup for known cells
and a log-price Ridge pipeline for unseen cells/routes, with a 90% empirical
interval from the cold-route out-of-fold residuals.
"""
from __future__ import annotations

import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config
from .data import build_price_table, build_route_table

# ---- feature configuration --------------------------------------------------
CAT_FEATURES = ["route", "from_city", "to_city", "flight_type", "agency"]
NUM_FEATURES = ["log_distance", "log_time"]
PRICE_FEATURES = CAT_FEATURES + NUM_FEATURES
TARGET = "log_price"

# Model registry for the comparison table. Keys are stable identifiers used in
# metrics CSVs, figures, MLflow runs and the report.
PRICE_MODELS: dict[str, dict] = {
    "ridge_distance": {
        "label": "Ridge: distance/time + cabin/agency",
        "kind": "ridge",
        "features": ["flight_type", "agency", "log_distance", "log_time"],
        "alpha": 1.0,
    },
    "ridge_city": {
        "label": "Ridge: + origin/destination cities",
        "kind": "ridge",
        "features": ["from_city", "to_city", "flight_type", "agency", "log_distance", "log_time"],
        "alpha": 1.0,
    },
    "ridge_full": {
        "label": "Ridge: + route (selected fallback)",
        "kind": "ridge",
        "features": PRICE_FEATURES,
        "alpha": 1.0,
    },
    "hgb_full": {
        "label": "HistGradientBoosting: all features",
        "kind": "hgb",
        "features": PRICE_FEATURES,
    },
    "rf_full": {
        "label": "Random Forest: all features",
        "kind": "rf",
        "features": PRICE_FEATURES,
    },
    "gbr_full": {
        "label": "Gradient Boosting: all features",
        "kind": "gbr",
        "features": PRICE_FEATURES,
    },
}
SELECTED_MODEL = "ridge_full"
BASELINES = ["global_mean", "route_mean"]


class PriceInputError(ValueError):
    """Raised when a flight-price request cannot be served as specified."""

    def __init__(self, message: str, code: str = "invalid_input"):
        super().__init__(message)
        self.message = message
        self.code = code


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def add_price_features(cells: pd.DataFrame) -> pd.DataFrame:
    """Ensure the model feature columns exist on a price-cell frame."""
    out = cells.copy()
    if "route" not in out.columns:
        out["route"] = out["from_city"] + " -> " + out["to_city"]
    if "log_distance" not in out.columns:
        out["log_distance"] = np.log(out["distance"])
    if "log_time" not in out.columns:
        out["log_time"] = np.log(out["time"])
    return out


def build_price_cells(flights: pd.DataFrame) -> pd.DataFrame:
    """Public helper: aggregate flights into the 490 modelling cells."""
    return add_price_features(build_price_table(flights))


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
def _ridge_pipeline(features: list[str], alpha: float = 1.0) -> Pipeline:
    cat = [f for f in features if f in CAT_FEATURES]
    num = [f for f in features if f in NUM_FEATURES]
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
            ("num", StandardScaler(), num),
        ]
    )
    return Pipeline([("pre", pre), ("clf", Ridge(alpha=alpha))])


def _hgb_pipeline(features: list[str]) -> Pipeline:
    cat = [f for f in features if f in CAT_FEATURES]
    num = [f for f in features if f in NUM_FEATURES]
    pre = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1),
                cat,
            ),
            ("num", StandardScaler(), num),
        ]
    )
    clf = HistGradientBoostingRegressor(
        random_state=config.RANDOM_STATE,
        max_iter=500,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=5,
        l2_regularization=0.0,
        categorical_features=list(range(len(cat))),
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def _rf_pipeline(features: list[str]) -> Pipeline:
    cat = [f for f in features if f in CAT_FEATURES]
    num = [f for f in features if f in NUM_FEATURES]
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
            ("num", StandardScaler(), num),
        ]
    )
    clf = RandomForestRegressor(
        random_state=config.RANDOM_STATE,
        n_estimators=400,
        min_samples_leaf=1,
        n_jobs=-1,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def _gbr_pipeline(features: list[str]) -> Pipeline:
    cat = [f for f in features if f in CAT_FEATURES]
    num = [f for f in features if f in NUM_FEATURES]
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
            ("num", StandardScaler(), num),
        ]
    )
    clf = GradientBoostingRegressor(
        random_state=config.RANDOM_STATE,
        n_estimators=400,
        learning_rate=0.04,
        max_depth=3,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def make_price_estimator(model_key: str) -> Pipeline:
    """Build an unfitted estimator for a registry key."""
    spec = PRICE_MODELS[model_key]
    kind = spec["kind"]
    if kind == "ridge":
        return _ridge_pipeline(spec["features"], alpha=spec.get("alpha", 1.0))
    if kind == "hgb":
        return _hgb_pipeline(spec["features"])
    if kind == "rf":
        return _rf_pipeline(spec["features"])
    if kind == "gbr":
        return _gbr_pipeline(spec["features"])
    raise KeyError(f"Unknown model kind: {kind}")


# ---------------------------------------------------------------------------
# Metrics and protocols
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Price-scale regression metrics (R², RMSE, MAE, MAPE, median AE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE_pct": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0),
        "MedianAE": float(np.median(np.abs(y_true - y_pred))),
    }


def cold_cell_folds(cells: pd.DataFrame, n_splits: int = 5, seed: int = config.RANDOM_STATE):
    """5-fold KFold over the 490 price cells: unseen cabin/agency cells on seen routes."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(kf.split(cells))


def cold_route_folds(cells: pd.DataFrame, n_splits: int = 5):
    """5-fold GroupKFold by route: unseen routes entirely (hardest protocol)."""
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(cells, groups=cells["route"]))


def _baseline_predictions(train: pd.DataFrame, test: pd.DataFrame, name: str) -> np.ndarray:
    if name == "global_mean":
        return np.full(len(test), train["price"].mean())
    if name == "route_mean":
        route_mean = train.groupby("route")["price"].mean()
        return test["route"].map(route_mean).fillna(train["price"].mean()).to_numpy()
    raise KeyError(name)


def run_protocol(
    cells: pd.DataFrame,
    protocol: str,
    model_key: str,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate one model under one protocol.

    Returns ``(fold_metrics, oof_predictions)``. Predictions are always on the
    original price scale: models fit ``log(price)`` and are exponentiated back.
    """
    y_true_all, y_pred_all, fold_ids = [], [], []
    fold_rows = []
    for fold_idx, (tr, te) in enumerate(folds):
        train = cells.iloc[tr]
        test = cells.iloc[te]
        if model_key in BASELINES:
            pred = _baseline_predictions(train, test, model_key)
        else:
            spec = PRICE_MODELS[model_key]
            est = make_price_estimator(model_key)
            est.fit(train[spec["features"]], train[TARGET])
            pred = np.exp(est.predict(test[spec["features"]]))
        y_true_all.extend(test["price"].to_numpy())
        y_pred_all.extend(np.asarray(pred, dtype=float))
        fold_ids.extend(test["route"].to_numpy())
        m = regression_metrics(test["price"].to_numpy(), pred)
        fold_rows.append({"protocol": protocol, "model": model_key, "fold": fold_idx, **m})

    oof = cells[["from_city", "to_city", "route", "flight_type", "agency", "distance", "time", "price"]].copy()
    oof["model"] = model_key
    oof["protocol"] = protocol
    # align predictions with row order of ``cells`` (folds partition all rows)
    pred_map = {}
    pos = 0
    for (tr, te) in folds:
        for i in te:
            pred_map[i] = (y_true_all[pos], y_pred_all[pos])
            pos += 1
    oof["y_true"] = [pred_map[i][0] for i in range(len(cells))]
    oof["y_pred"] = [pred_map[i][1] for i in range(len(cells))]
    oof["residual"] = oof["y_pred"] - oof["y_true"]
    oof["abs_error"] = oof["residual"].abs()
    oof["log_residual"] = np.log(oof["y_pred"]) - np.log(oof["y_true"])
    return pd.DataFrame(fold_rows), oof


def evaluate_regression(cells: pd.DataFrame, n_splits: int = 5) -> dict:
    """Run all models under cold-cell and cold-route protocols.

    Returns a dict with ``results`` (mean ± sd over folds), ``oof`` (out-of-fold
    predictions for every protocol/model) and ``folds`` metadata.
    """
    cells = add_price_features(cells).reset_index(drop=True)
    protocols = {
        "cold_cell": cold_cell_folds(cells, n_splits=n_splits),
        "cold_route": cold_route_folds(cells, n_splits=n_splits),
    }
    fold_frames, oof_frames = [], []
    model_keys = BASELINES + list(PRICE_MODELS.keys())
    for protocol, folds in protocols.items():
        for key in model_keys:
            fm, oof = run_protocol(cells, protocol, key, folds)
            fold_frames.append(fm)
            oof_frames.append(oof)
    fold_df = pd.concat(fold_frames, ignore_index=True)
    oof_df = pd.concat(oof_frames, ignore_index=True)

    agg = (
        fold_df.groupby(["protocol", "model"], sort=False)
        .agg(
            R2_mean=("R2", "mean"),
            R2_sd=("R2", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_sd=("RMSE", "std"),
            MAE_mean=("MAE", "mean"),
            MAE_sd=("MAE", "std"),
            MAPE_mean=("MAPE_pct", "mean"),
        )
        .reset_index()
    )
    labels = {k: v["label"] for k, v in PRICE_MODELS.items()}
    labels.update({"global_mean": "Baseline: global mean", "route_mean": "Baseline: route mean"})
    agg["label"] = agg["model"].map(labels)

    # overall OOF metrics (all 490 cells) for the selected model per protocol
    overall_rows = []
    for protocol, group in oof_df.groupby("protocol"):
        for key, g in group.groupby("model"):
            m = regression_metrics(g["y_true"], g["y_pred"])
            overall_rows.append({"protocol": protocol, "model": key, **m})
    overall = pd.DataFrame(overall_rows)
    overall["label"] = overall["model"].map(labels)

    return {
        "results": agg,
        "overall": overall,
        "fold_metrics": fold_df,
        "oof": oof_df,
        "protocols": {k: [(list(map(int, tr)), list(map(int, te))) for tr, te in v] for k, v in protocols.items()},
    }


def reverse_pair_folds(cells: pd.DataFrame, n_splits: int = 5):
    """Stricter cold-route split: A -> B and B -> A always go to the same fold."""
    pair = [" | ".join(sorted(p)) for p in zip(cells["from_city"], cells["to_city"])]
    return list(GroupKFold(n_splits=n_splits).split(cells, groups=pair))


def held_out_interval_coverage(oof: pd.DataFrame, folds: list, level: float = 0.90) -> pd.DataFrame:
    """Coverage of the interval when its quantiles never see the fold they are tested on.

    ``oof`` is the out-of-fold frame from :func:`run_protocol` and ``folds`` the same fold
    list. For each fold the residual quantiles come from the other folds, and the interval is ``y_pred / exp(q_hi)`` to
    ``y_pred / exp(q_lo)`` because residual = log(predicted) - log(actual).
    """
    alpha = 1.0 - level
    residual = oof["log_residual"].reset_index(drop=True)
    rows = []
    for fold, (_, test_idx) in enumerate(folds):
        test = pd.Series(np.isin(np.arange(len(residual)), test_idx))
        q_lo, q_hi = np.quantile(residual[~test], [alpha / 2, 1 - alpha / 2])
        inside = residual[test].between(q_lo, q_hi)
        rows.append({"fold": fold + 1, "cells": int(test.sum()), "covered": int(inside.sum()), "coverage_pct": round(100 * float(inside.mean()), 1)})
    return pd.DataFrame(rows)


def residual_interval(oof_selected: pd.DataFrame, alpha: float = 0.10) -> tuple[float, float]:
    """Empirical two-sided ``1 - alpha`` interval on log residuals (cold-route)."""
    q_low = float(np.quantile(oof_selected["log_residual"], alpha / 2))
    q_high = float(np.quantile(oof_selected["log_residual"], 1 - alpha / 2))
    return q_low, q_high


# ---------------------------------------------------------------------------
# Deployed model: exact price table + fallback pipeline
# ---------------------------------------------------------------------------
class FlightPriceModel:
    """Hybrid flight-price predictor: exact cell lookup, Ridge fallback.

    - Known ``(from, to, flightType, agency)`` cell → exact price from the table.
    - Unseen cell on a known route, or an unseen route with distance/time → the
      fitted log-price Ridge pipeline predicts, with a 90% empirical interval
      learned from cold-route out-of-fold residuals.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        price_table: pd.DataFrame,
        route_table: pd.DataFrame,
        residual_q05: float,
        residual_q95: float,
        model_key: str = SELECTED_MODEL,
        model_version: str = config.MODEL_VERSION,
        trained_at: str | None = None,
        metrics: dict | None = None,
    ):
        self.pipeline = pipeline
        self.price_table = price_table.reset_index(drop=True)
        self.route_table = route_table.reset_index(drop=True)
        self.residual_q05 = float(residual_q05)
        self.residual_q95 = float(residual_q95)
        self.model_key = model_key
        self.model_version = model_version
        self.trained_at = trained_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.metrics = metrics or {}
        self.known_flight_types = sorted(self.price_table["flight_type"].unique().tolist())
        self.known_agencies = sorted(self.price_table["agency"].unique().tolist())
        self.known_cities = sorted(
            set(self.route_table["from_city"].tolist()) | set(self.route_table["to_city"].tolist())
        )
        self._cells = {
            (r.from_city, r.to_city, r.flight_type, r.agency): float(r.price)
            for r in self.price_table.itertuples(index=False)
        }
        self._routes = {
            (r.from_city, r.to_city): (float(r.distance), float(r.time))
            for r in self.route_table.itertuples(index=False)
        }
        self._city_lookup = {c.lower(): c for c in self.known_cities}
        self._type_lookup = {c.lower(): c for c in self.known_flight_types}
        self._agency_lookup = {c.lower(): c for c in self.known_agencies}
        self._price_min = float(self.price_table["price"].min())
        self._price_max = float(self.price_table["price"].max())

    # -- input handling ------------------------------------------------------
    def _norm_city(self, value: str, field: str) -> str:
        if value is None or str(value).strip() == "":
            raise PriceInputError(f"'{field}' is required.", code="missing_field")
        text = str(value).strip()
        return self._city_lookup.get(text.lower(), text)

    def _norm_choice(self, value: str, lookup: dict[str, str], field: str, allowed: list[str]) -> str:
        if value is None or str(value).strip() == "":
            raise PriceInputError(f"'{field}' is required.", code="missing_field")
        key = str(value).strip().lower()
        if key not in lookup:
            raise PriceInputError(
                f"Unsupported {field} '{value}'. Supported values: {', '.join(allowed)}.",
                code="unsupported_value",
            )
        return lookup[key]

    def _resolve(
        self,
        from_city: str,
        to_city: str,
        flight_type: str,
        agency: str,
        distance: float | None = None,
        time: float | None = None,
    ) -> dict:
        fc = self._norm_city(from_city, "from")
        tc = self._norm_city(to_city, "to")
        if fc == tc:
            raise PriceInputError("'from' and 'to' must be different cities.", code="invalid_route")
        ft = self._norm_choice(flight_type, self._type_lookup, "flightType", self.known_flight_types)
        ag = self._norm_choice(agency, self._agency_lookup, "agency", self.known_agencies)

        known_route = (fc, tc) in self._routes
        if known_route:
            route_distance, route_time = self._routes[(fc, tc)]
        else:
            route_distance = route_time = None
            if distance is None or time is None:
                raise PriceInputError(
                    f"No route data for '{fc} -> {tc}'. Supply positive 'distance' and 'time' "
                    "to price an unseen route (cold-route fallback).",
                    code="unknown_route",
                )
            try:
                route_distance = float(distance)
                route_time = float(time)
            except (TypeError, ValueError) as exc:
                raise PriceInputError("'distance' and 'time' must be numeric.", code="invalid_number") from exc
            if not np.isfinite(route_distance) or not np.isfinite(route_time) or route_distance <= 0 or route_time <= 0:
                raise PriceInputError("'distance' and 'time' must be positive numbers.", code="invalid_number")
            route_distance = round(route_distance, 2)
            route_time = round(route_time, 2)

        known_cell = (fc, tc, ft, ag) in self._cells
        return {
            "from_city": fc,
            "to_city": tc,
            "route": f"{fc} -> {tc}",
            "flight_type": ft,
            "agency": ag,
            "distance": route_distance,
            "time": route_time,
            "known_route": known_route,
            "known_cell": known_cell,
        }

    # -- prediction ----------------------------------------------------------
    def predict_one(
        self,
        from_city: str,
        to_city: str,
        flight_type: str,
        agency: str,
        distance: float | None = None,
        time: float | None = None,
    ) -> dict:
        """Predict a single flight price and return a JSON-serialisable payload."""
        r = self._resolve(from_city, to_city, flight_type, agency, distance, time)
        if r["known_cell"]:
            price = self._cells[(r["from_city"], r["to_city"], r["flight_type"], r["agency"])]
            source = "price_table"
            interval = None
        else:
            frame = pd.DataFrame(
                [
                    {
                        "route": r["route"],
                        "from_city": r["from_city"],
                        "to_city": r["to_city"],
                        "flight_type": r["flight_type"],
                        "agency": r["agency"],
                        "log_distance": np.log(r["distance"]),
                        "log_time": np.log(r["time"]),
                    }
                ]
            )
            log_price = float(self.pipeline.predict(frame[PRICE_FEATURES])[0])
            price = float(np.exp(log_price))
            # Residuals are stored as log(predicted) - log(actual), so the actual price is
            # predicted / exp(residual): the upper residual quantile gives the lower bound.
            low = float(np.exp(log_price - self.residual_q95))
            high = float(np.exp(log_price - self.residual_q05))
            # guard rails: keep fallback predictions inside a plausible band
            floor, ceiling = 0.5 * self._price_min, 2.0 * self._price_max
            price = float(np.clip(price, floor, ceiling))
            interval = {
                "low": round(float(np.clip(low, floor, ceiling)), 2),
                "high": round(float(np.clip(high, floor, ceiling)), 2),
                "level": 0.90,
                "method": "empirical cold-route out-of-fold log-residual quantiles",
            }
            source = "model_fallback"

        return {
            "price": round(price, 2),
            "currency": config.CURRENCY_ASSUMED,
            "currency_assumed": True,
            "price_source": source,
            "known_cell": bool(r["known_cell"]),
            "known_route": bool(r["known_route"]),
            "route": r["route"],
            "from": r["from_city"],
            "to": r["to_city"],
            "flightType": r["flight_type"],
            "agency": r["agency"],
            "distance": round(float(r["distance"]), 2),
            "time": round(float(r["time"]), 2),
            "distance_unit": config.DISTANCE_UNIT_ASSUMED,
            "time_unit": config.TIME_UNIT_ASSUMED,
            "interval": interval,
            "model_key": self.model_key,
            "model_version": self.model_version,
        }

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Vectorised convenience wrapper around :meth:`predict_one`."""
        rows = []
        for rec in frame.to_dict(orient="records"):
            rows.append(
                self.predict_one(
                    from_city=rec.get("from", rec.get("from_city")),
                    to_city=rec.get("to", rec.get("to_city")),
                    flight_type=rec.get("flightType", rec.get("flight_type")),
                    agency=rec.get("agency"),
                    distance=rec.get("distance"),
                    time=rec.get("time"),
                )
            )
        return pd.DataFrame(rows)

    def coverage(self) -> dict:
        """Describe what the exact table covers (for /metadata and reports)."""
        return {
            "cells": int(len(self.price_table)),
            "routes": int(len(self.route_table)),
            "cities": int(len(self.known_cities)),
            "flight_types": self.known_flight_types,
            "agencies": self.known_agencies,
            "price_min": round(self._price_min, 2),
            "price_max": round(self._price_max, 2),
            "price_mean": round(float(self.price_table["price"].mean()), 2),
        }


def fit_final_price_model(
    cells: pd.DataFrame,
    residual_q: tuple[float, float],
    metrics: dict | None = None,
) -> FlightPriceModel:
    """Fit the selected fallback pipeline on all 490 cells and package it."""
    cells = add_price_features(cells).reset_index(drop=True)
    spec = PRICE_MODELS[SELECTED_MODEL]
    pipeline = make_price_estimator(SELECTED_MODEL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline.fit(cells[spec["features"]], cells[TARGET])
    route_table = (
        cells.groupby(["from_city", "to_city"], as_index=False)
        .agg(distance=("distance", "first"), time=("time", "first"), n_cells=("price", "size"), n_legs=("n_legs", "sum"))
        .assign(route=lambda d: d["from_city"] + " -> " + d["to_city"])
        .sort_values("route")
        .reset_index(drop=True)
    )
    return FlightPriceModel(
        pipeline=pipeline,
        price_table=cells,
        route_table=route_table,
        residual_q05=residual_q[0],
        residual_q95=residual_q[1],
        model_key=SELECTED_MODEL,
        model_version=config.MODEL_VERSION,
        metrics=metrics or {},
    )


def table_reconstruction_check(model: FlightPriceModel) -> dict:
    """Confirm the price table reproduces every observed cell exactly."""
    errors = []
    for r in model.price_table.itertuples(index=False):
        pred = model.predict_one(r.from_city, r.to_city, r.flight_type, r.agency)
        errors.append(abs(pred["price"] - float(r.price)))
    return {
        "cells_checked": int(len(errors)),
        "max_abs_error": round(float(np.max(errors)), 6),
        "mean_abs_error": round(float(np.mean(errors)), 6),
        "exact_match_pct": round(100.0 * float(np.mean(np.array(errors) < 1e-6)), 2),
    }
