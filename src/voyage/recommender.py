"""Hybrid hotel recommender and its evaluation.

Data reality
------------
- 40,552 hotel bookings, 1,310 users, **9 hotels across 9 places** (one hotel per
  place), 2019-09-26 → 2023-07-13.
- The hotel price is constant per hotel and ``total = days × price`` exactly.
- Booking choices are close to uniform (top hotel ≈ 12.6% of all bookings), and
  only ~11.9% of bookings repeat the previous hotel, so personalisation signal is
  weak. Two real signals do exist:
  1. **User history**: users return to a subset of hotels slightly more often
     than chance (borderline: permutation p ≈ 0.06 for Hit@3).
  2. **Company eligibility**: some company × hotel pairs never occur (e.g. Hotel A
     is never booked by Acme Factory or Umbrella LTDA; Hotel BW never by Monsters
     CYA), so a company mask is a valid structural constraint.

Model
-----
``score(u, h) = w_hist · P(h | user) + w_pop · P(h) + w_company · P(h | company)``
(plus an optional month prior), with the company-eligibility mask applied. Weights
are selected on a validation holdout (each user's second-to-last booking) and
evaluated once on the test holdout (each user's last booking).

Conclusion: the hybrid beats popularity on Hit@3 (≈39.9% vs 35.2%,
McNemar p ≈ 0.008), MRR and NDCG@3, but not on Hit@1. A within-user permutation
test (shuffling booking order) puts the Hit@3 lift at p ≈ 0.03 and NDCG@3 at
p ≈ 0.05, MRR at p ≈ 0.09 and Hit@1 at p ≈ 0.37: modest, borderline evidence of
a user-specific temporal signal, not strong personalisation. A production system
should treat this as a cold-start prior and collect explicit preferences (price
band, brand, location, trip purpose) to do better.
"""
from __future__ import annotations

import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import config

HOTELS = ["Hotel A", "Hotel AF", "Hotel AU", "Hotel BD", "Hotel BP", "Hotel BW", "Hotel CB", "Hotel K", "Hotel Z"]
DEFAULT_WEIGHTS = {"history": 0.5, "popularity": 0.3, "company": 0.2, "month": 0.0, "use_company_mask": True}
ALPHA_USER = 3.0
CAVEAT = (
    "Hotel choices in this dataset are close to uniform and user histories are short; "
    "recommendations are a popularity + history + company-eligibility prior, not a "
    "strong personalisation claim."
)


class RecommendationInputError(ValueError):
    """Raised when a recommendation request is invalid."""

    def __init__(self, message: str, code: str = "invalid_input"):
        super().__init__(message)
        self.message = message
        self.code = code


# ---------------------------------------------------------------------------
# Interaction data and temporal split
# ---------------------------------------------------------------------------
def prepare_interactions(hotels: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """Attach company/age to hotel bookings and keep one row per booking."""
    out = hotels.merge(users[["code", "company", "gender", "age"]], left_on="userCode", right_on="code", how="left")
    out = out.drop(columns=["code"]).copy()
    out["month"] = out["date"].dt.month
    return out.sort_values(["userCode", "date", "travelCode"]).reset_index(drop=True)


def temporal_split(interactions: pd.DataFrame, already_ordered: bool = False) -> dict[str, pd.DataFrame]:
    """Last booking per user = test; second-to-last = validation; earlier = train.

    When ``already_ordered`` is True the row order is trusted as the temporal
    order (used by the within-user permutation test).
    """
    if already_ordered:
        df = interactions.reset_index(drop=True)
    else:
        df = interactions.sort_values(["userCode", "date", "travelCode"]).reset_index(drop=True)
    last_idx = df.groupby("userCode").tail(1).index
    test = df.loc[last_idx].copy()
    train_all = df.drop(last_idx).copy()
    prev_idx = train_all.groupby("userCode").tail(1).index
    valid = train_all.loc[prev_idx].copy()
    train_val = train_all.drop(prev_idx).copy()
    return {"train_all": train_all, "valid": valid, "test": test, "train_val": train_val}


# ---------------------------------------------------------------------------
# Priors and scoring
# ---------------------------------------------------------------------------
def _pop_prior(train: pd.DataFrame, hotels: list[str]) -> pd.Series:
    counts = train["name"].value_counts().reindex(hotels, fill_value=0).astype(float)
    return (counts + 1.0) / (counts.sum() + len(hotels))


def _counts_matrix(train: pd.DataFrame, index_col: str, hotels: list[str]) -> pd.DataFrame:
    mat = train.groupby([index_col, "name"]).size().unstack(fill_value=0).reindex(columns=hotels, fill_value=0)
    return mat.astype(float)


def fit_priors(train: pd.DataFrame, hotels: list[str] = HOTELS, alpha_user: float = ALPHA_USER) -> dict:
    """Compute popularity, user-history, company and month priors from a training split."""
    pop = _pop_prior(train, hotels)
    user_counts = _counts_matrix(train, "userCode", hotels)
    user_prior = user_counts.add(alpha_user * pop.values, axis=1).div(user_counts.sum(axis=1).values[:, None] + alpha_user, axis=0)
    company_counts = _counts_matrix(train, "company", hotels)
    company_prior = company_counts.div(company_counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    company_mask = (company_counts > 0).astype(float)
    month_counts = _counts_matrix(train, "month", hotels)
    month_prior = month_counts.div(month_counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    return {
        "pop": pop,
        "user_counts": user_counts,
        "user_prior": user_prior,
        "company_counts": company_counts,
        "company_prior": company_prior,
        "company_mask": company_mask,
        "month_counts": month_counts,
        "month_prior": month_prior,
    }


def score_matrix(target: pd.DataFrame, priors: dict, weights: dict, hotels: list[str] = HOTELS) -> pd.DataFrame:
    """Score every hotel for each row of ``target`` (one row per user)."""
    wh = float(weights.get("history", 0.0))
    wp = float(weights.get("popularity", 0.0))
    wc = float(weights.get("company", 0.0))
    wm = float(weights.get("month", 0.0))
    use_mask = bool(weights.get("use_company_mask", True))
    pop = priors["pop"].reindex(hotels).fillna(0.0).values
    user_prior = priors["user_prior"]
    company_prior = priors["company_prior"]
    company_mask = priors["company_mask"]
    month_prior = priors["month_prior"]

    rows = []
    for r in target.itertuples(index=False):
        s = wp * pop
        if r.userCode in user_prior.index:
            s = s + wh * user_prior.loc[r.userCode].values
        if r.company in company_prior.index:
            s = s + wc * company_prior.loc[r.company].values
        if r.month in month_prior.index:
            s = s + wm * month_prior.loc[r.month].values
        if use_mask and r.company in company_mask.index:
            s = s * company_mask.loc[r.company].values
        rows.append(s)
    return pd.DataFrame(rows, index=target["userCode"].to_numpy(), columns=hotels)


def cf_score_matrix(train: pd.DataFrame, target: pd.DataFrame, hotels: list[str] = HOTELS, pop: pd.Series | None = None) -> pd.DataFrame:
    """Item-item cosine collaborative filtering on binary user × hotel interactions."""
    ui = _counts_matrix(train, "userCode", hotels)
    X = (ui.values > 0).astype(float)
    norms = np.linalg.norm(X, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = (X.T @ X) / np.outer(norms, norms)
    sim = np.nan_to_num(sim)
    np.fill_diagonal(sim, 0.0)
    fallback = pop.reindex(hotels).fillna(0.0).values if pop is not None else np.zeros(len(hotels))
    rows = []
    for uc in target["userCode"]:
        if uc in ui.index:
            rows.append(sim @ X[ui.index.get_loc(uc)])
        else:
            rows.append(fallback.copy())
    return pd.DataFrame(rows, index=target["userCode"].to_numpy(), columns=hotels)


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------
def ranking_metrics(scores: pd.DataFrame, labels: pd.Series, k: int = 3) -> dict[str, float]:
    """Hit@1, Hit@k, MRR@k, NDCG@k and catalogue coverage@k."""
    hit1, hitk, mrr, ndcg = [], [], [], []
    top_items = set()
    for uc, lab in labels.items():
        if uc not in scores.index:
            continue
        ranked = list(scores.loc[uc].sort_values(ascending=False).index)
        top_items.update(ranked[:k])
        rank = ranked.index(lab) + 1 if lab in ranked else 999
        hit1.append(rank == 1)
        hitk.append(rank <= k)
        mrr.append(1.0 / rank if rank <= k else 0.0)
        dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(ranked[:k]) if item == lab)
        ndcg.append(dcg)  # one relevant item, ideal DCG = 1/log2(2) = 1
    return {
        f"Hit@1": round(float(np.mean(hit1)), 4),
        f"Hit@{k}": round(float(np.mean(hitk)), 4),
        f"MRR@{k}": round(float(np.mean(mrr)), 4),
        f"NDCG@{k}": round(float(np.mean(ndcg)), 4),
        f"Coverage@{k}": round(len(top_items) / scores.shape[1], 4),
    }


def _eval_method(name: str, scores: pd.DataFrame, labels: pd.Series, split: str) -> dict:
    return {"method": name, "split": split, **ranking_metrics(scores, labels)}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_recommender(
    interactions: pd.DataFrame,
    permutation_iters: int = 100,
    seed: int = config.RANDOM_STATE,
) -> dict:
    """Compare baselines and the tuned hybrid on validation and test holds."""
    splits = temporal_split(interactions)
    train_all, train_val, valid, test = splits["train_all"], splits["train_val"], splits["valid"], splits["test"]
    priors_all = fit_priors(train_all)
    priors_val = fit_priors(train_val)
    y_valid = valid.set_index("userCode")["name"]
    y_test = test.set_index("userCode")["name"]

    # ---- validation: baselines and hybrid grid ----------------------------
    methods_val = {
        "Popularity": score_matrix(valid, {**priors_val, "user_prior": priors_val["user_prior"].iloc[0:0]}, {"popularity": 1.0, "use_company_mask": False}),
        "Company prior": score_matrix(valid, {**priors_val, "user_prior": priors_val["user_prior"].iloc[0:0]}, {"company": 1.0, "use_company_mask": False}),
        "User history": score_matrix(valid, {**priors_val, "company_prior": priors_val["company_prior"].iloc[0:0]}, {"history": 1.0, "use_company_mask": False}),
        "Item-item CF": cf_score_matrix(train_val, valid, pop=priors_val["pop"]),
    }
    grid_rows = []
    for wh in [0.0, 0.25, 0.5, 0.75, 1.0]:
        for wc in [0.0, 0.2]:
            for wm in [0.0, 0.1]:
                wp = max(0.0, 1.0 - wh - wc - wm)
                for mask in [False, True]:
                    w = {"history": wh, "popularity": wp, "company": wc, "month": wm, "use_company_mask": mask}
                    m = ranking_metrics(score_matrix(valid, priors_val, w), y_valid)
                    row = {"wh": wh, "wp": wp, "wc": wc, "wm": wm, "use_company_mask": mask, **m}
                    grid_rows.append(row)
    # Tie-break in favour of the company-eligibility mask (structurally justified:
    # some company × hotel pairs never occur, so those hotels are ineligible).
    grid = pd.DataFrame(grid_rows).sort_values(
        ["NDCG@3", "Hit@3", "use_company_mask"], ascending=[False, False, False]
    ).reset_index(drop=True)
    best = grid.iloc[0].to_dict()
    selected_weights = {
        "history": float(best["wh"]),
        "popularity": float(best["wp"]),
        "company": float(best["wc"]),
        "month": float(best["wm"]),
        "use_company_mask": bool(best["use_company_mask"]),
    }

    # ---- test: baselines + selected hybrid --------------------------------
    methods_test = {
        "Popularity": score_matrix(test, {**priors_all, "user_prior": priors_all["user_prior"].iloc[0:0]}, {"popularity": 1.0, "use_company_mask": False}),
        "Company prior": score_matrix(test, {**priors_all, "user_prior": priors_all["user_prior"].iloc[0:0]}, {"company": 1.0, "use_company_mask": False}),
        "User history": score_matrix(test, {**priors_all, "company_prior": priors_all["company_prior"].iloc[0:0]}, {"history": 1.0, "use_company_mask": False}),
        "Item-item CF": cf_score_matrix(train_all, test, pop=priors_all["pop"]),
        "Hybrid (selected)": score_matrix(test, priors_all, selected_weights),
    }
    val_methods = {**methods_val, "Hybrid (selected)": score_matrix(valid, priors_val, selected_weights)}

    comparison_rows = []
    for name, sc in val_methods.items():
        comparison_rows.append(_eval_method(name, sc, y_valid, "validation"))
    for name, sc in methods_test.items():
        comparison_rows.append(_eval_method(name, sc, y_test, "test"))
    comparison = pd.DataFrame(comparison_rows)

    # ---- permutation null: shuffle booking order within each user ---------
    rng = np.random.RandomState(seed)
    base_obs = ranking_metrics(methods_test["Hybrid (selected)"], y_test)
    nulls = []
    for _ in range(permutation_iters):
        perm = interactions.copy()
        perm["rnd"] = rng.rand(len(perm))
        perm = perm.sort_values(["userCode", "rnd"]).reset_index(drop=True)
        sp = temporal_split(perm, already_ordered=True)
        p_all = fit_priors(sp["train_all"])
        sc = score_matrix(sp["test"], p_all, selected_weights)
        nulls.append(ranking_metrics(sc, sp["test"].set_index("userCode")["name"]))
    null_df = pd.DataFrame(nulls)
    perm_summary = {}
    for metric in ["Hit@1", "Hit@3", "MRR@3", "NDCG@3"]:
        vals = null_df[metric].to_numpy()
        perm_summary[metric] = {
            "observed": round(float(base_obs[metric]), 4),
            "null_mean": round(float(vals.mean()), 4),
            "null_sd": round(float(vals.std(ddof=1)), 4),
            "p_value": round(float(np.mean(vals >= base_obs[metric])), 4),
        }

    # ---- McNemar exact test: hybrid vs popularity on Hit@3 ----------------
    def _hits(scores: pd.DataFrame) -> dict:
        out = {}
        for uc, lab in y_test.items():
            ranked = list(scores.loc[uc].sort_values(ascending=False).index)
            out[uc] = ranked.index(lab) < 3
        return out

    h_hyb, h_pop = _hits(methods_test["Hybrid (selected)"]), _hits(methods_test["Popularity"])
    b = sum(1 for u in y_test.index if h_hyb[u] and not h_pop[u])
    c = sum(1 for u in y_test.index if h_pop[u] and not h_hyb[u])
    mcnemar_p = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
    mcnemar = {"hybrid_only_hits": int(b), "popularity_only_hits": int(c), "p_value": round(mcnemar_p, 4)}
    mcnemar["p_value"] = round(mcnemar_p, 4)

    # ---- per-user test predictions for the selected hybrid ----------------
    ranked = {}
    for uc in y_test.index:
        ranked[uc] = list(methods_test["Hybrid (selected)"].loc[uc].sort_values(ascending=False).index)
    test_pred = pd.DataFrame(
        {
            "userCode": y_test.index.to_numpy(),
            "actual_hotel": y_test.to_numpy(),
            "top1": [ranked[u][0] for u in y_test.index],
            "top2": [ranked[u][1] for u in y_test.index],
            "top3": [ranked[u][2] for u in y_test.index],
            "rank_of_actual": [ranked[u].index(lab) + 1 for u, lab in y_test.items()],
        }
    )
    test_pred["hit_at_3"] = test_pred["rank_of_actual"] <= 3

    return {
        "comparison": comparison,
        "grid": grid,
        "selected_weights": selected_weights,
        "permutation": perm_summary,
        "permutation_null": null_df,
        "mcnemar": mcnemar,
        "test_predictions": test_pred,
        "split_sizes": {
            "train_all": int(len(train_all)),
            "train_val": int(len(train_val)),
            "valid_users": int(len(valid)),
            "test_users": int(len(test)),
            "users_with_history": int(train_all["userCode"].nunique()),
        },
        "hotel_popularity": methods_test["Popularity"].mean(axis=0).sort_values(ascending=False).round(4).to_dict(),
        "user_hotel_counts": priors_all["user_counts"],
    }


# ---------------------------------------------------------------------------
# Deployed recommender
# ---------------------------------------------------------------------------
class HybridHotelRecommender:
    """Hybrid popularity + user-history + company-eligibility hotel ranker."""

    def __init__(
        self,
        hotels: list[str],
        hotel_info: pd.DataFrame,
        priors: dict,
        users_meta: pd.DataFrame,
        weights: dict | None = None,
        model_version: str = config.MODEL_VERSION,
        trained_at: str | None = None,
        metrics: dict | None = None,
    ):
        self.hotels = list(hotels)
        self.hotel_info = hotel_info.reset_index(drop=True)
        self.pop = priors["pop"]
        self.user_counts = priors["user_counts"]
        self.user_prior = priors["user_prior"]
        self.company_prior = priors["company_prior"]
        self.company_mask = priors["company_mask"]
        self.month_prior = priors["month_prior"]
        self.users_meta = users_meta[["code", "company"]].copy()
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.model_version = model_version
        self.trained_at = trained_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.metrics = metrics or {}
        self._user_company = dict(zip(self.users_meta["code"].astype(int), self.users_meta["company"]))
        self._info = self.hotel_info.set_index("name")
        self._places = self.hotel_info.set_index("name")["place"].to_dict()
        self._pop_rank = self.pop.sort_values(ascending=False)

    def _scores_for_user(self, user_code: int) -> np.ndarray:
        w = self.weights
        s = float(w.get("popularity", 0.0)) * self.pop.reindex(self.hotels).fillna(0.0).values
        if user_code in self.user_prior.index:
            s = s + float(w.get("history", 0.0)) * self.user_prior.loc[user_code].values
        company = self._user_company.get(int(user_code))
        if company is not None and company in self.company_prior.index:
            s = s + float(w.get("company", 0.0)) * self.company_prior.loc[company].values
            if bool(w.get("use_company_mask", True)) and company in self.company_mask.index:
                s = s * self.company_mask.loc[company].values
        return np.asarray(s, dtype=float)

    def _reason(self, user_code: int, hotel: str, company: str | None) -> tuple[str, dict]:
        n_user = int(self.user_counts.loc[user_code, hotel]) if user_code in self.user_counts.index else 0
        pop_share = float(self.pop.get(hotel, 0.0))
        comp_share = float(self.company_prior.loc[company, hotel]) if company in self.company_prior.index else None
        parts = []
        if n_user > 0:
            parts.append(f"You have stayed at {hotel} {n_user} time{'s' if n_user > 1 else ''}")
        if comp_share is not None and comp_share >= 0.10:
            parts.append(f"popular with {company} travellers ({comp_share:.0%} of their stays)")
        if not parts:
            parts.append(f"popular overall ({pop_share:.0%} of bookings)")
        text = "; ".join(parts)
        text = text[0].upper() + text[1:]
        return text, {
            "user_stays": n_user,
            "popularity_share": round(pop_share, 4),
            "company_share": round(comp_share, 4) if comp_share is not None else None,
        }

    def user_history(self, user_code: int) -> pd.DataFrame:
        """Return the user's previous hotel stays (most recent first)."""
        if user_code not in self.user_counts.index:
            return pd.DataFrame(columns=["hotel", "stays"])
        counts = self.user_counts.loc[user_code]
        out = counts[counts > 0].sort_values(ascending=False).rename("stays").reset_index().rename(columns={"name": "hotel"})
        return out

    def recommend(self, user_code: int, top_k: int = 5, place: str | None = None) -> dict:
        """Rank hotels for a user, optionally restricted to one destination place."""
        try:
            uc = int(user_code)
        except (TypeError, ValueError) as exc:
            raise RecommendationInputError("'userCode' must be an integer.", code="invalid_number") from exc
        if uc not in self._user_company:
            raise RecommendationInputError(
                f"Unknown userCode {uc}. Known users are 0..{max(self._user_company)}.", code="unknown_user"
            )
        if not isinstance(top_k, int) or top_k < 1 or top_k > len(self.hotels):
            raise RecommendationInputError(f"'topK' must be an integer between 1 and {len(self.hotels)}.", code="invalid_value")
        company = self._user_company.get(uc)
        scores = self._scores_for_user(uc)
        cand = pd.DataFrame({"name": self.hotels, "score": scores})
        if place is not None and str(place).strip() != "":
            place_key = str(place).strip()
            known = set(self.hotel_info["place"].str.lower())
            if place_key.lower() not in known:
                raise RecommendationInputError(
                    f"Unknown place '{place}'. Supported places: {', '.join(sorted(self.hotel_info['place'].unique()))}.",
                    code="unsupported_value",
                )
            cand = cand[cand["name"].map(self._places).str.lower() == place_key.lower()]
        cand = cand.sort_values(["score", "name"], ascending=[False, True]).head(top_k)

        recs = []
        for r in cand.itertuples(index=False):
            reason, comps = self._reason(uc, r.name, company)
            info = self._info.loc[r.name]
            recs.append(
                {
                    "rank": len(recs) + 1,
                    "hotel": r.name,
                    "place": str(info["place"]),
                    "price_per_night": round(float(info["price_per_night"]), 2),
                    "currency": config.CURRENCY_ASSUMED,
                    "currency_assumed": True,
                    "score": round(float(r.score), 4),
                    "reason": reason,
                    "components": comps,
                }
            )
        return {
            "userCode": uc,
            "company": company,
            "topK": top_k,
            "place_filter": place,
            "recommendations": recs,
            "user_history": self.user_history(uc).to_dict(orient="records"),
            "weights": self.weights,
            "model_version": self.model_version,
            "caveat": CAVEAT,
        }


def fit_final_recommender(
    interactions: pd.DataFrame,
    users: pd.DataFrame,
    weights: dict | None = None,
    metrics: dict | None = None,
) -> HybridHotelRecommender:
    """Fit priors on all hotel bookings and package the recommender."""
    priors = fit_priors(interactions)
    hotel_info = (
        interactions.groupby("name", as_index=False)
        .agg(place=("place", "first"), price=("price", "first"), bookings=("price", "size"))
        .rename(columns={"name": "hotel", "price": "price_per_night"})
    )
    hotel_info["hotel"] = hotel_info["hotel"].astype(str)
    hotel_info = hotel_info.rename(columns={"hotel": "name"})
    return HybridHotelRecommender(
        hotels=HOTELS,
        hotel_info=hotel_info,
        priors=priors,
        users_meta=users[["code", "company"]],
        weights=weights or DEFAULT_WEIGHTS,
        metrics=metrics or {},
    )
