"""Command-line inference with the saved Voyage Analytics artifacts.

Examples
--------
    python scripts/predict_example.py flight --from "Aracaju (SE)" --to "Brasilia (DF)" --type economic --agency CloudFy
    python scripts/predict_example.py flight --from "Rio de Janeiro (RJ)" --to "Salvador (BH)" --type economic --agency CloudFy --distance 620 --time 1.61
    python scripts/predict_example.py gender --name "Wilma Mcinnis" --company 4You --age 48
    python scripts/predict_example.py hotels --user 0 --top-k 5
    python scripts/predict_example.py examples
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from voyage import config  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"


def _print(payload) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def cmd_flight(args) -> int:
    model = joblib.load(MODELS_DIR / "flight_price_model.joblib")
    try:
        pred = model.predict_one(args.origin, args.destination, args.flight_type, args.agency, distance=args.distance, time=args.time)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _print(pred)
    return 0


def cmd_gender(args) -> int:
    model = joblib.load(MODELS_DIR / "gender_model.joblib")
    try:
        pred = model.predict(args.name, args.company, args.age)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _print(pred)
    return 0


def cmd_hotels(args) -> int:
    model = joblib.load(MODELS_DIR / "hotel_recommender.joblib")
    try:
        result = model.recommend(args.user, top_k=args.top_k, place=args.place)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    _print(result)
    return 0


def cmd_examples(_args) -> int:
    examples_path = MODELS_DIR / "prediction_examples.json"
    if not examples_path.exists():
        print("models/prediction_examples.json not found; run scripts/train_all.py first.", file=sys.stderr)
        return 2
    with open(examples_path, encoding="utf-8") as fh:
        examples = json.load(fh)
    _print(examples)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Voyage Analytics CLI inference examples.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_flight = sub.add_parser("flight", help="Predict a flight price.")
    p_flight.add_argument("--from", dest="origin", required=True, help='Origin city, e.g. "Aracaju (SE)".')
    p_flight.add_argument("--to", dest="destination", required=True, help='Destination city, e.g. "Brasilia (DF)".')
    p_flight.add_argument("--type", dest="flight_type", default="economic", help="economic | premium | firstClass")
    p_flight.add_argument("--agency", default="CloudFy", help="CloudFy | Rainbow | FlyingDrops")
    p_flight.add_argument("--distance", type=float, default=None, help="Required for an unseen route (assumed km).")
    p_flight.add_argument("--time", type=float, default=None, help="Required for an unseen route (assumed hours).")
    p_flight.set_defaults(func=cmd_flight)

    p_gender = sub.add_parser("gender", help="Predict the recorded gender label.")
    p_gender.add_argument("--name", required=True)
    p_gender.add_argument("--company", required=True)
    p_gender.add_argument("--age", type=float, required=True)
    p_gender.set_defaults(func=cmd_gender)

    p_hotels = sub.add_parser("hotels", help="Recommend hotels for a user.")
    p_hotels.add_argument("--user", type=int, required=True)
    p_hotels.add_argument("--top-k", type=int, default=5)
    p_hotels.add_argument("--place", default=None)
    p_hotels.set_defaults(func=cmd_hotels)

    p_examples = sub.add_parser("examples", help="Print the reference prediction examples.")
    p_examples.set_defaults(func=cmd_examples)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
