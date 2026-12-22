"""Unit tests for the three fitted model artifacts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from voyage import classification, recommender, regression


# ===========================================================================
# Flight price model
# ===========================================================================
def test_flight_model_coverage(flight_model):
    cov = flight_model.coverage()
    assert cov["cells"] == 490
    assert cov["routes"] == 70
    assert cov["cities"] == 9
    assert cov["flight_types"] == ["economic", "firstClass", "premium"]
    assert cov["agencies"] == ["CloudFy", "FlyingDrops", "Rainbow"]


def test_every_price_cell_is_reproduced_exactly(flight_model):
    """The price table must reproduce all 490 observed cells with zero error."""
    table = flight_model.price_table
    assert len(table) == 490
    errors = []
    for r in table.itertuples(index=False):
        pred = flight_model.predict_one(r.from_city, r.to_city, r.flight_type, r.agency)
        assert pred["price_source"] == "price_table"
        assert pred["known_cell"] is True
        assert pred["interval"] is None
        errors.append(abs(pred["price"] - float(r.price)))
    assert max(errors) == 0.0


def test_known_cell_matches_stored_price(flight_model):
    row = flight_model.price_table.iloc[0]
    pred = flight_model.predict_one(row["from_city"], row["to_city"], row["flight_type"], row["agency"])
    assert pred["price"] == round(float(row["price"]), 2)
    assert pred["route"] == f"{row['from_city']} -> {row['to_city']}"
    assert pred["currency"] == "BRL"
    assert pred["currency_assumed"] is True


def test_inputs_are_case_insensitive(flight_model):
    row = flight_model.price_table.iloc[0]
    a = flight_model.predict_one(str(row["from_city"]).lower(), str(row["to_city"]).lower(), str(row["flight_type"]).lower(), str(row["agency"]).lower())
    b = flight_model.predict_one(row["from_city"], row["to_city"], row["flight_type"], row["agency"])
    assert a["price"] == b["price"]
    assert a["from"] == row["from_city"] and a["flightType"] == row["flight_type"]


def test_unseen_cell_on_known_route_uses_fallback(flight_model):
    # FlyingDrops only sells firstClass, so economic + FlyingDrops is not in the table.
    route = flight_model.route_table.iloc[0]
    pred = flight_model.predict_one(route["from_city"], route["to_city"], "economic", "FlyingDrops")
    assert pred["known_route"] is True
    assert pred["known_cell"] is False
    assert pred["price_source"] == "model_fallback"
    assert pred["interval"] is not None
    assert pred["interval"]["low"] <= pred["price"] <= pred["interval"]["high"]
    assert 150 <= pred["price"] <= 3600


def test_unseen_route_requires_distance_and_time(flight_model):
    # Rio de Janeiro <-> Salvador are the two ordered city pairs absent from the 70 routes.
    with pytest.raises(regression.PriceInputError) as exc:
        flight_model.predict_one("Rio de Janeiro (RJ)", "Salvador (BH)", "economic", "CloudFy")
    assert exc.value.code == "unknown_route"


def test_interval_direction_matches_residual_definition(flight_model):
    """Residual = log(predicted) - log(actual), so low = price / exp(q95) and high = price / exp(q05)."""
    pred = flight_model.predict_one("Rio de Janeiro (RJ)", "Salvador (BH)", "economic", "CloudFy", 620, 1.61)
    assert pred["interval"]["low"] == pytest.approx(pred["price"] / np.exp(flight_model.residual_q95), abs=0.02)
    assert pred["interval"]["high"] == pytest.approx(pred["price"] / np.exp(flight_model.residual_q05), abs=0.02)


def test_unseen_route_with_distance_time_returns_interval(flight_model):
    pred = flight_model.predict_one("Rio de Janeiro (RJ)", "Salvador (BH)", "economic", "CloudFy", distance=620.0, time=1.61)
    assert pred["price_source"] == "model_fallback"
    assert pred["known_route"] is False
    assert pred["known_cell"] is False
    assert pred["distance"] == 620.0 and pred["time"] == 1.61
    assert pred["interval"]["level"] == 0.90
    assert pred["interval"]["low"] <= pred["price"] <= pred["interval"]["high"]


@pytest.mark.parametrize(
    "kwargs,code",
    [
        ({"from_city": "", "to_city": "Brasilia (DF)", "flight_type": "economic", "agency": "CloudFy"}, "missing_field"),
        ({"from_city": "Aracaju (SE)", "to_city": "Aracaju (SE)", "flight_type": "economic", "agency": "CloudFy"}, "invalid_route"),
        ({"from_city": "Aracaju (SE)", "to_city": "Brasilia (DF)", "flight_type": "business", "agency": "CloudFy"}, "unsupported_value"),
        ({"from_city": "Aracaju (SE)", "to_city": "Brasilia (DF)", "flight_type": "economic", "agency": "UnknownAir"}, "unsupported_value"),
        ({"from_city": "Rio de Janeiro (RJ)", "to_city": "Salvador (BH)", "flight_type": "economic", "agency": "CloudFy", "distance": -5, "time": 1.0}, "invalid_number"),
    ],
)
def test_invalid_flight_inputs_raise(flight_model, kwargs, code):
    with pytest.raises(regression.PriceInputError) as exc:
        flight_model.predict_one(**kwargs)
    assert exc.value.code == code


def test_predict_frame_batch(flight_model):
    frame = pd.DataFrame(
        [
            {"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "economic", "agency": "CloudFy"},
            {"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic", "agency": "CloudFy", "distance": 620.0, "time": 1.61},
        ]
    )
    out = flight_model.predict_frame(frame)
    assert len(out) == 2
    assert out["price_source"].tolist() == ["price_table", "model_fallback"]


def test_table_reconstruction_check(flight_model):
    check = regression.table_reconstruction_check(flight_model)
    assert check["cells_checked"] == 490
    assert check["exact_match_pct"] == 100.0
    assert check["max_abs_error"] == 0.0


# ===========================================================================
# Gender classifier
# ===========================================================================
def test_gender_model_metadata(gender_model, metadata):
    assert gender_model.classes == ["female", "male", "none"]
    assert gender_model.known_companies == ["4You", "Acme Factory", "Monsters CYA", "Umbrella LTDA", "Wonka Company"]
    assert metadata["gender_classification"]["metrics"]["holdout"]["accuracy"] > metadata["gender_classification"]["metrics"]["majority_baseline"]


def test_gender_prediction_shape(gender_model):
    pred = gender_model.predict("Wilma Mcinnis", "4You", 48)
    assert pred["label"] in {"female", "male", "none"}
    assert set(pred["probabilities"]) == {"female", "male", "none"}
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 0.01
    assert 0.0 <= pred["confidence"] <= 1.0
    assert pred["confidence_band"] in {"low", "medium", "high"}
    assert "proxy" in pred["caveat"]
    assert pred["first_name_used"] == "wilma"


def test_gender_none_is_interpreted_as_undisclosed(gender_model):
    # Find an input that the model labels 'none', then verify the interpretation wording.
    candidates = [("Alex Morgan", "Acme Factory", 35), ("Christopher Lee", "4You", 40), ("Brian Adams", "Wonka Company", 30), ("Nancy Drew", "Monsters CYA", 45)]
    results = [gender_model.predict(n, c, a) for n, c, a in candidates]
    none_results = [r for r in results if r["label"] == "none"]
    assert none_results, "expected at least one 'none' prediction among the probe names"
    for r in none_results:
        assert r["interpretation"] == "undisclosed / not stated"


def test_gender_name_signal(gender_model):
    # Sanity check: the classifier should separate strongly gendered first names most of the time.
    cases = [("Wilma Mcinnis", "female"), ("Paula Daniel", "female"), ("Roy Braun", "male"), ("Joseph Holsten", "male")]
    hits = sum(gender_model.predict(name, "4You", 35)["label"] == expected for name, expected in cases)
    assert hits >= 3


@pytest.mark.parametrize(
    "name,company,age,code",
    [
        ("", "4You", 30, "missing_field"),
        ("Alex Morgan", "Unknown Corp", 30, "unsupported_value"),
        ("Alex Morgan", "4You", 10, "invalid_number"),
        ("Alex Morgan", "4You", "abc", "invalid_number"),
    ],
)
def test_gender_invalid_inputs(gender_model, name, company, age, code):
    with pytest.raises(classification.GenderInputError) as exc:
        gender_model.predict(name, company, age)
    assert exc.value.code == code


# ===========================================================================
# Hotel recommender
# ===========================================================================
def test_recommender_structure(rec_model):
    assert rec_model.hotels == recommender.HOTELS
    assert set(rec_model.weights) == {"history", "popularity", "company", "month", "use_company_mask"}
    assert rec_model.weights["use_company_mask"] is True
    assert len(rec_model.hotel_info) == 9


def test_recommend_returns_ranked_top_k(rec_model):
    out = rec_model.recommend(0, top_k=5)
    recs = out["recommendations"]
    assert len(recs) == 5
    assert [r["rank"] for r in recs] == [1, 2, 3, 4, 5]
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert all(r["hotel"] in recommender.HOTELS for r in recs)
    assert all(r["price_per_night"] > 0 for r in recs)
    assert all(r["reason"] for r in recs)
    assert "proxy" not in out["caveat"].lower() and "uniform" in out["caveat"]


def test_recommend_uses_history_for_known_user(rec_model):
    out = rec_model.recommend(0, top_k=9)
    history = rec_model.user_history(0)
    assert len(history) > 0
    # every hotel the user has stayed at must be present and carry a positive history component
    hist_names = set(history["hotel"])
    by_name = {r["hotel"]: r for r in out["recommendations"]}
    for name in hist_names:
        assert name in by_name
        assert by_name[name]["components"]["user_stays"] > 0
        assert name.lower() in by_name[name]["reason"].lower()


def test_recommend_place_filter(rec_model):
    out = rec_model.recommend(5, top_k=5, place="Salvador (BH)")
    assert len(out["recommendations"]) == 1
    assert out["recommendations"][0]["hotel"] == "Hotel K"
    assert out["recommendations"][0]["place"] == "Salvador (BH)"


def test_recommend_company_eligibility_mask(rec_model):
    # Hotel A is never booked by Acme Factory or Umbrella LTDA in the data; the company mask
    # must assign zero scores to it for those users even when top_k=9.
    for user_code in rec_model._user_company:
        if rec_model._user_company[user_code] == "Acme Factory":
            out = rec_model.recommend(user_code, top_k=9)
            hotel_a = next(r for r in out["recommendations"] if r["hotel"] == "Hotel A")
            assert hotel_a["score"] == 0.0
            break
    else:
        pytest.fail("no Acme Factory user found")


@pytest.mark.parametrize("user_code,top_k,place,code", [(999999, 5, None, "unknown_user"), (0, 0, None, "invalid_value"), (0, 10, None, "invalid_value"), (0, 5, "Atlantis", "unsupported_value"), ("abc", 5, None, "invalid_number")])
def test_recommend_invalid_inputs(rec_model, user_code, top_k, place, code):
    with pytest.raises(recommender.RecommendationInputError) as exc:
        rec_model.recommend(user_code, top_k=top_k, place=place)
    assert exc.value.code == code


def test_cold_start_user_falls_back_to_priors(rec_model):
    # Find a user with no hotel history (every user has a company profile in users.csv).
    users_without_history = [u for u in rec_model._user_company if u not in rec_model.user_counts.index]
    assert users_without_history, "expected at least one cold-start user in the 1,340-user table"
    out = rec_model.recommend(users_without_history[0], top_k=3)
    assert len(out["recommendations"]) == 3
    assert out["user_history"] == []
    assert all(r["score"] >= 0 for r in out["recommendations"])
