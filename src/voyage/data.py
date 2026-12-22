"""Data loading, auditing and preparation for the three Voyage Analytics tables.

The dataset is a simulated corporate-travel dataset (users, flights, hotels).
Everything in this module is deterministic: no sampling, no random state, and
every derived table can be rebuilt from the three source CSVs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def sha256_file(path: Path | str) -> str:
    """Return the uppercase SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load_users(data_dir: Path | str = config.DATA_DIR) -> pd.DataFrame:
    """Load the 1,340-row users table."""
    df = pd.read_csv(Path(data_dir) / config.USERS_FILE)
    df["code"] = df["code"].astype(int)
    df["age"] = df["age"].astype(int)
    return df


def load_flights(data_dir: Path | str = config.DATA_DIR) -> pd.DataFrame:
    """Load the 271,888-row flights table with parsed dates."""
    df = pd.read_csv(Path(data_dir) / config.FLIGHTS_FILE)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    return df


def load_hotels(data_dir: Path | str = config.DATA_DIR) -> pd.DataFrame:
    """Load the 40,552-row hotels table with parsed dates and booking month."""
    df = pd.read_csv(Path(data_dir) / config.HOTELS_FILE)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    df["month"] = df["date"].dt.month
    return df


def load_all(data_dir: Path | str = config.DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load ``(users, flights, hotels)`` in one call."""
    return load_users(data_dir), load_flights(data_dir), load_hotels(data_dir)


# ---------------------------------------------------------------------------
# Auditing
# ---------------------------------------------------------------------------
def data_audit(
    users: pd.DataFrame,
    flights: pd.DataFrame,
    hotels: pd.DataFrame,
    data_dir: Path | str = config.DATA_DIR,
) -> dict:
    """Run the full data-quality audit and return a JSON-serialisable dict."""
    data_dir = Path(data_dir)
    flight_cells = build_price_table(flights)
    flight_travel = flights.groupby("travelCode").size()
    route_table = build_route_table(flights)
    home = compute_home_city(flights)
    hotel_places = hotels.merge(
        flights.groupby("travelCode")["to"].agg(lambda s: tuple(sorted(set(s)))).rename("trip_cities"),
        left_on="travelCode",
        right_index=True,
        how="left",
    )
    hotel_places = hotel_places.merge(home[["userCode", "home_city"]], on="userCode", how="left")
    in_trip = [
        (p in cities) if isinstance(cities, tuple) else False
        for p, cities in zip(hotel_places["place"], hotel_places["trip_cities"])
    ]
    is_dest = [
        (p != h) and (p in cities) if isinstance(cities, tuple) else False
        for p, h, cities in zip(hotel_places["place"], hotel_places["home_city"], hotel_places["trip_cities"])
    ]

    audit = {
        "files": {
            name: {
                "rows_bytes": int((data_dir / name).stat().st_size),
                "sha256": sha256_file(data_dir / name),
            }
            for name in (config.USERS_FILE, config.FLIGHTS_FILE, config.HOTELS_FILE)
            if (data_dir / name).exists()
        },
        "users": {
            "rows": int(len(users)),
            "columns": list(users.columns),
            "missing": int(users.isna().sum().sum()),
            "duplicate_rows": int(users.duplicated().sum()),
            "unique_codes": int(users["code"].nunique()),
            "companies": int(users["company"].nunique()),
            "gender_counts": {str(k): int(v) for k, v in users["gender"].value_counts().items()},
            "age_min": int(users["age"].min()),
            "age_max": int(users["age"].max()),
            "age_mean": round(float(users["age"].mean()), 2),
            "age_median": float(users["age"].median()),
            "first_names_unique": int(users["name"].str.split().str[0].str.lower().nunique()),
        },
        "flights": {
            "rows": int(len(flights)),
            "columns": list(flights.columns),
            "missing": int(flights.isna().sum().sum()),
            "duplicate_rows": int(flights.duplicated().sum()),
            "date_min": flights["date"].min().strftime("%Y-%m-%d"),
            "date_max": flights["date"].max().strftime("%Y-%m-%d"),
            "unique_dates": int(flights["date"].nunique()),
            "travel_codes": int(flights["travelCode"].nunique()),
            "legs_per_travel_code": {str(k): int(v) for k, v in flight_travel.value_counts().items()},
            "unique_users": int(flights["userCode"].nunique()),
            "origins": int(flights["from"].nunique()),
            "destinations": int(flights["to"].nunique()),
            "routes": int(len(route_table)),
            "flight_types": {str(k): int(v) for k, v in flights["flightType"].value_counts().items()},
            "agencies": {str(k): int(v) for k, v in flights["agency"].value_counts().items()},
            "price_min": round(float(flights["price"].min()), 2),
            "price_max": round(float(flights["price"].max()), 2),
            "price_mean": round(float(flights["price"].mean()), 2),
            "price_median": round(float(flights["price"].median()), 2),
            "price_std": round(float(flights["price"].std()), 2),
            "time_min": round(float(flights["time"].min()), 2),
            "time_max": round(float(flights["time"].max()), 2),
            "distance_min": round(float(flights["distance"].min()), 2),
            "distance_max": round(float(flights["distance"].max()), 2),
            "distance_time_corr": round(float(flights["distance"].corr(flights["time"])), 6),
            "price_table_cells": int(len(flight_cells)),
            "unique_prices": int(flights["price"].nunique()),
            "cells_with_price_variation": int((flight_cells["price_nunique"] > 1).sum()),
            "legs_per_cell_min": int(flight_cells["n_legs"].min()),
            "legs_per_cell_median": float(flight_cells["n_legs"].median()),
            "legs_per_cell_max": int(flight_cells["n_legs"].max()),
        },
        "hotels": {
            "rows": int(len(hotels)),
            "columns": [c for c in hotels.columns if c != "month"],
            "missing": int(hotels.drop(columns=["month"]).isna().sum().sum()),
            "duplicate_rows": int(hotels.drop(columns=["month"]).duplicated().sum()),
            "date_min": hotels["date"].min().strftime("%Y-%m-%d"),
            "date_max": hotels["date"].max().strftime("%Y-%m-%d"),
            "unique_users": int(hotels["userCode"].nunique()),
            "unique_travel_codes": int(hotels["travelCode"].nunique()),
            "hotels": int(hotels["name"].nunique()),
            "places": int(hotels["place"].nunique()),
            "days_min": int(hotels["days"].min()),
            "days_max": int(hotels["days"].max()),
            "days_mean": round(float(hotels["days"].mean()), 2),
            "price_min": round(float(hotels["price"].min()), 2),
            "price_max": round(float(hotels["price"].max()), 2),
            "total_min": round(float(hotels["total"].min()), 2),
            "total_max": round(float(hotels["total"].max()), 2),
            "max_total_minus_days_x_price": float((hotels["total"] - hotels["days"] * hotels["price"]).abs().max()),
            "bookings_per_user_mean": round(float(hotels.groupby("userCode").size().mean()), 2),
            "bookings_per_user_min": int(hotels.groupby("userCode").size().min()),
            "bookings_per_user_max": int(hotels.groupby("userCode").size().max()),
            "hotels_per_place_max": int(hotels.groupby("place")["name"].nunique().max()),
            "price_unique_per_hotel_max": int(hotels.groupby("name")["price"].nunique().max()),
        },
        "linkage": {
            "hotel_travelcodes_in_flights_pct": round(100.0 * hotels["travelCode"].isin(set(flights["travelCode"])).mean(), 2),
            "hotel_users_in_users_pct": round(100.0 * hotels["userCode"].isin(set(users["code"])).mean(), 2),
            "flight_users_in_users_pct": round(100.0 * flights["userCode"].isin(set(users["code"])).mean(), 2),
            "users_with_flights": int(flights["userCode"].nunique()),
            "users_with_hotels": int(hotels["userCode"].nunique()),
            "users_with_both": int(len(set(flights["userCode"]) & set(hotels["userCode"]))),
            "hotel_place_is_trip_city_pct": round(100.0 * float(np.mean(in_trip)), 2),
            "hotel_place_is_non_home_destination_pct": round(100.0 * float(np.mean(is_dest)), 2),
        },
    }
    return audit


def audit_to_markdown(audit: dict) -> str:
    """Render the audit dict as a compact Markdown summary (used in docs/tests)."""
    f = audit["flights"]
    u = audit["users"]
    h = audit["hotels"]
    lk = audit["linkage"]
    lines = [
        "| Table | Rows | Columns | Missing | Duplicate rows | Date range |",
        "|---|---:|---:|---:|---:|---|",
        f"| users.csv | {u['rows']:,} | 5 | {u['missing']} | {u['duplicate_rows']} | n/a |",
        f"| flights.csv | {f['rows']:,} | 10 | {f['missing']} | {f['duplicate_rows']} | {f['date_min']} → {f['date_max']} |",
        f"| hotels.csv | {h['rows']:,} | 8 | {h['missing']} | {h['duplicate_rows']} | {h['date_min']} → {h['date_max']} |",
        "",
        f"- Flights: **{f['travel_codes']:,}** travel codes, exactly **{list(f['legs_per_travel_code'].keys())[0]} legs per code**; "
        f"**{f['price_table_cells']}** unique (route × cabin × agency) price cells with **{f['cells_with_price_variation']}** cells showing price variation.",
        f"- Hotels: **{h['hotels']}** hotels across **{h['places']}** places (one hotel per place); hotel price is constant per hotel "
        f"(max distinct prices per hotel = {h['price_unique_per_hotel_max']}); `total = days × price` holds exactly "
        f"(max abs difference = {h['max_total_minus_days_x_price']:.2e}).",
        f"- Linkage: **{lk['hotel_travelcodes_in_flights_pct']}%** of hotel travel codes exist in flights, "
        f"**{lk['hotel_users_in_users_pct']}%** of hotel users exist in users, and **{lk['hotel_place_is_non_home_destination_pct']}%** "
        f"of hotel stays are at a non-home destination.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Flight price cells and routes
# ---------------------------------------------------------------------------
def build_price_table(flights: pd.DataFrame) -> pd.DataFrame:
    """Aggregate flight legs into unique (origin, destination, cabin, agency) cells.

    The flights table has 271,888 legs but only 490 unique price points: price is
    constant within every (from, to, flightType, agency) cell. Modelling at leg
    level would replicate each cell hundreds of times and inflate the apparent
    sample size, so the regression models operate on these 490 cells.
    """
    grouped = (
        flights.groupby(["from", "to", "flightType", "agency"], as_index=False)
        .agg(
            price=("price", "first"),
            price_nunique=("price", "nunique"),
            distance=("distance", "first"),
            time=("time", "first"),
            n_legs=("price", "size"),
            first_date=("date", "min"),
            last_date=("date", "max"),
        )
        .rename(columns={"from": "from_city", "to": "to_city", "flightType": "flight_type"})
    )
    grouped["route"] = grouped["from_city"] + " -> " + grouped["to_city"]
    grouped["log_price"] = np.log(grouped["price"])
    grouped["log_distance"] = np.log(grouped["distance"])
    grouped["log_time"] = np.log(grouped["time"])
    grouped["first_date"] = grouped["first_date"].dt.strftime("%Y-%m-%d")
    grouped["last_date"] = grouped["last_date"].dt.strftime("%Y-%m-%d")
    return grouped.sort_values(["route", "flight_type", "agency"]).reset_index(drop=True)


def build_route_table(flights: pd.DataFrame) -> pd.DataFrame:
    """Return the 70 directed routes with their distance, time and leg counts."""
    routes = (
        flights.groupby(["from", "to"], as_index=False)
        .agg(
            distance=("distance", "first"),
            time=("time", "first"),
            distance_nunique=("distance", "nunique"),
            time_nunique=("time", "nunique"),
            n_legs=("price", "size"),
            n_travel_codes=("travelCode", "nunique"),
        )
        .rename(columns={"from": "from_city", "to": "to_city"})
    )
    routes["route"] = routes["from_city"] + " -> " + routes["to_city"]
    return routes.sort_values("route").reset_index(drop=True)


def compute_home_city(flights: pd.DataFrame) -> pd.DataFrame:
    """Infer each user's home city from their flight exposure.

    A trip is a round-trip pair, so both the home city and the destination appear
    in every travel code. The city a user flies from/to most often is treated as
    their home base; destinations are the other cities on each trip.
    """
    city = pd.concat(
        [
            flights[["userCode", "from"]].rename(columns={"from": "city"}),
            flights[["userCode", "to"]].rename(columns={"to": "city"}),
        ],
        ignore_index=True,
    )
    counts = city.groupby(["userCode", "city"]).size().reset_index(name="exposures")
    counts = counts.sort_values(["userCode", "exposures", "city"], ascending=[True, False, True])
    top = counts.groupby("userCode").head(1).rename(columns={"city": "home_city", "exposures": "home_exposures"})
    totals = counts.groupby("userCode")["exposures"].sum().rename("total_exposures")
    n_cities = counts.groupby("userCode")["city"].nunique().rename("n_cities")
    out = top.merge(totals, on="userCode").merge(n_cities, on="userCode")
    out["home_share"] = (out["home_exposures"] / out["total_exposures"]).round(4)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# User feature preparation
# ---------------------------------------------------------------------------
def add_user_features(users: pd.DataFrame) -> pd.DataFrame:
    """Add lower-cased name helpers used by the gender classifier."""
    out = users.copy()
    out["first_name"] = out["name"].str.split().str[0].str.lower().str.replace(r"[^a-z]", "", regex=True)
    out["full_name"] = out["name"].str.lower().str.replace(r"[^a-z ]", "", regex=True)
    return out


# ---------------------------------------------------------------------------
# Convenience: monthly volumes and price/cell summaries
# ---------------------------------------------------------------------------
def monthly_volume(flights: pd.DataFrame, hotels: pd.DataFrame) -> pd.DataFrame:
    """Monthly leg and hotel-booking counts (for the coverage chart)."""
    f = flights.set_index("date").resample("MS").size().rename("flight_legs")
    h = hotels.set_index("date").resample("MS").size().rename("hotel_bookings")
    out = pd.concat([f, h], axis=1).fillna(0).astype(int)
    return out.reset_index().rename(columns={"date": "month"})
