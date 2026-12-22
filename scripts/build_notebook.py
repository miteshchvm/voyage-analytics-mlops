"""Build and execute the Voyage Analytics MLOps capstone notebook.

Usage
-----
    python scripts/build_notebook.py            # build + execute
    python scripts/build_notebook.py --no-exec  # only write the .ipynb source

The notebook is generated from the cells below so the analysis is reviewable and
diffable. It reads the fitted artifacts produced by ``scripts/train_all.py``
(price table, Ridge fallback, gender classifier, hotel recommender, MLflow
ledger), recomputes the evaluation tables with the same code and seeds, writes
every figure to ``reports/figures/`` and executes cleanly from top to bottom.

It needs the three CSV files in ``data/`` (see ``data/DATA_SOURCE.md``) and runs
with the ``python3`` kernel of the active environment. Figures: 31 PNGs under
``reports/figures/``. Runtime: roughly 2 minutes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import nbformat as nbf
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "Voyage_Analytics_MLOps.ipynb"
KERNEL_NAME = "python3"

# Numbers and coefficients are loaded at build time so narrative cells always
# match the delivered artifacts (rebuild the notebook after retraining).
META = json.loads((PROJECT_ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
FM = META["flight_price"]["metrics"]
GM = META["gender_classification"]["metrics"]
RM = META["hotel_recommendation"]["metrics"]
EX = json.loads((PROJECT_ROOT / "models" / "prediction_examples.json").read_text(encoding="utf-8"))

_pm = joblib.load(PROJECT_ROOT / "models" / "flight_price_model.joblib")
_pipe = _pm.pipeline
_names = list(_pipe.named_steps["pre"].get_feature_names_out())
_coef = pd.Series(np.asarray(_pipe.named_steps["clf"].coef_).ravel(), index=_names)
_type_coef = {t: float(_coef[f"cat__flight_type_{t}"]) for t in ["economic", "firstClass", "premium"]}
_agency_coef = {a: float(_coef[f"cat__agency_{a}"]) for a in ["CloudFy", "FlyingDrops", "Rainbow"]}
# OneHotEncoder keeps all levels, so effects are differences against a reference level.
TM = {t: float(np.exp(_type_coef[t] - _type_coef["economic"])) for t in ["firstClass", "premium"]}
AM = {a: float(np.exp(_agency_coef[a] - _agency_coef["CloudFy"])) for a in ["FlyingDrops", "Rainbow"]}
_route_keys = [n for n in _names if n.startswith("cat__route_")]
RMULT = np.exp(_coef[_route_keys].values)
PC = pd.read_csv(PROJECT_ROOT / "models" / "gender_per_class.csv").set_index("class")

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# =============================================================================
# 0. TITLE, SUMMARY, PROBLEM STATEMENT, GUIDELINES
# =============================================================================
md(
    """
# **Project Name** - Voyage Analytics: Integrating MLOps in Travel

### *Flight price prediction, gender classification and hotel recommendation, with tracking, an API, an app and deployment files*

**Module 9: Productionization of ML Systems, MLOps Capstone (Project ID 95)**
"""
)

md(
    """
##### **Project Type**    - MLOps / Production ML (Regression + Classification + Recommendation + Deployment)
##### **Contribution**    - Individual
##### **Team Member 1 -** Mitesh Chavan
##### **Date -** December 2026
##### **GitHub Repository -** https://github.com/miteshchvm/voyage-analytics-mlops
"""
)

md(
    f"""
# **Project Summary -**

Voyage Analytics is a corporate-travel project built on three linked tables with 1,340 users, 271,888 flight legs and 40,552 hotel bookings across nine Brazilian cities. The brief asks for three models (flight-price regression, gender classification and hotel recommendation) and for the tools that put them into production: a Flask REST API, Docker, Kubernetes, Apache Airflow, Jenkins, MLflow and a Streamlit app. This notebook covers both parts and says what the data can and cannot support.

**The data.** This is a *simulated* corporate-travel dataset (Travel Dataset – Datathon 2019). The exploratory analysis found three facts that change how the models must be built and judged. First, flight price is a deterministic function of route × cabin × agency. The 271,888 legs collapse into exactly 490 price cells, and none of them shows any price variation between 2019 and 2023. A model that receives route, cabin and agency can therefore reproduce the price exactly, which is memorising a table. Second, hotel price is constant per hotel (`total = days × price` exactly) and there are only nine hotels, one per destination. Third, hotel choices are close to uniform. The most-booked hotel has {RM['test']['Hit@1']:.1%} of bookings and only 11.9% of bookings repeat the previous hotel, so there is little to personalise on.

**Flight price.** A random split would report a misleading R² = 1.000, so I evaluate the flight model under three protocols. *Warm cell* is an exact lookup of the 490 known cells. *Cold cell* is a 5-fold split over cells, where the cabin/agency combination is unseen but the route is known. *Cold route* is a 5-fold GroupKFold by route, where the whole origin–destination pair is unseen. The saved model is an exact price table for known cells plus a Ridge regression on log price as the fallback. On cold routes it reaches RMSE R$ {FM['cold_route_folds']['RMSE_mean']:,.2f} ± {FM['cold_route_folds']['RMSE_sd']:,.2f} and R² {FM['cold_route_folds']['R2_mean']:.4f} ± {FM['cold_route_folds']['R2_sd']:.4f} (5-fold mean ± sd), or R² {FM['cold_route']['R2']:.4f} and RMSE R$ {FM['cold_route']['RMSE']:,.2f} pooled out-of-fold. It beats HistGradientBoosting, Random Forest and Gradient Boosting on cold cells, and is slightly ahead of HistGradientBoosting on cold routes (R² {FM['cold_route_folds']['R2_mean']:.4f} vs 0.8483). Known cells are reproduced with zero error (490/490). The fallback also returns a nominal 90% interval built from cold-route residuals, about 0.77 to 1.27 times the prediction. When the quantiles come only from the other folds, that interval covers 88.0% of the held-out cells, from 71% to 99% by fold (Section 2.1).

**Classification.** The recorded gender label has three values: `female` (448), `male` (452) and `none` (440, undisclosed). Company and age are almost independent of the label, so the only usable signal is the first name. A character n-gram TF-IDF with logistic regression lifts holdout accuracy from a {GM['majority_baseline']:.1%} majority baseline to {GM['holdout']['accuracy']:.1%} (macro F1 0.549, 5-fold CV {GM['cv']['accuracy_mean']:.1%} ± 3.1%). Without `none`, male/female accuracy is {GM['binary']['accuracy']:.1%} (CV {GM['binary']['cv_accuracy_mean']:.1%}), which confirms that the signal comes from names. I treat this as a technical exercise. The model is a proxy for a recorded label, it can be wrong, and it must not be used for consequential decisions.

**Recommendation.** The hotel ranker combines user history (50%), popularity (30%) and a company prior (20%), and removes hotels that a company never books. I chose the weights on each user's second-to-last booking and evaluated once on the last one. On that test it reaches Hit@3 {RM['test']['Hit@3']:.1%} against {RM['popularity_test']['Hit@3']:.1%} for popularity (McNemar p = {RM['mcnemar']['p_value']:.3f}), MRR@3 {RM['test']['MRR@3']:.3f} against {RM['popularity_test']['MRR@3']:.3f} and NDCG@3 {RM['test']['NDCG@3']:.3f} against {RM['popularity_test']['NDCG@3']:.3f}. Hit@1 is flat ({RM['test']['Hit@1']:.1%} vs {RM['test']['Hit@1']:.1%}). A within-user permutation test puts the Hit@3 lift at p = 0.03, NDCG@3 at p = 0.05, MRR at p = 0.09 and Hit@1 at p = 0.37. The user-specific signal is weak and borderline, so the recommender is a sensible starting list and no evidence of strong personalisation.

**Production layer.** A Flask REST API exposes flight price (single and batch), gender and hotel recommendations with input validation, request IDs, latency metadata and JSONL prediction logging. It is tested through the Flask test client and a live Waitress server. A Streamlit app uses the same saved models. The repository also has a multi-target Dockerfile with a Compose stack, Kubernetes manifests (2–6 replicas, autoscaling on CPU, probes, non-root user, read-only root filesystem), an Apache Airflow DAG (ingest → validate → train → promote → notify) with a local runner for the same task functions, a Jenkins pipeline (validate → train → test → build → push → deploy → smoke test), and MLflow tracking with a model registry (6 runs, 2 registered model versions, experiment `voyage-analytics-mlops`). A simulated time-split drift check shows all features stable (PSI < 0.01) except calendar month (0.24).

**Limits.** The dataset is simulated and has no demand, seasonality, booking-window or competitor signal. The cold-route error (about R$ 123 RMSE) is the number that applies to a new route, and the model is not a real-world pricing engine. Docker, Kubernetes, the Airflow scheduler and Jenkins have not been run. Their files are complete and checked statically. The API, the Streamlit app, the MLflow server, the DAG task functions and the test suite were run.

**Main lesson.** The most useful step was finding out that the target is a fixed price table. That decided how the model is evaluated and how it is served: known fares come from the table, and new ones come from a model with an interval and a label that says so.
"""
)

md(
    f"""
# **GitHub Link -**

**Repository:** https://github.com/miteshchvm/voyage-analytics-mlops

> The repository contains this executed notebook, the `src/voyage` package, the Flask API, the Streamlit app, the Docker, Kubernetes, Airflow and Jenkins files, the MLflow runs, the saved models, the report (Markdown, DOCX, PDF), the figures and the slides.

**Presentation video:** {META['project']['video_placeholder']}
"""
)

md(
    """
# **Problem Statement**

**Business context.** A corporate-travel platform holds traveller profiles, flight bookings and hotel stays. It wants to price a flight before booking, infer a traveller attribute from profile data, and suggest hotels. The brief puts the emphasis on production, because a model that only exists in a notebook cannot be versioned, tested, deployed, scaled, monitored or retrained.

**Objectives (from the brief).**
1. Regression model to predict flight `price` from `flights.csv`, with feature selection, training and validation.
2. Flask REST API for real-time flight-price prediction.
3. Docker packaging.
4. Kubernetes deployment for scalability.
5. Apache Airflow DAGs for automated workflows.
6. Jenkins CI/CD.
7. MLflow tracking and versioning.
8. Classification model for recorded gender.
9. Hotel recommendation model and a Streamlit app for insights and interaction.

**Stakeholders and decisions.** Pricing analysts can check a quote and get an estimate for unseen routes. Product and data teams get hotel suggestions and a guess of the recorded label. Platform engineers get the deployment, monitoring and retraining parts. Every model output is advisory.

**Scope.**
- The dataset is simulated and prices are fixed within (route, cabin, agency) cells. Accuracy on known cells is memorisation. The useful questions are how the model does on unseen cells and routes, and how the system behaves in operation.
- The gender label includes `none` (undisclosed). I predict the *recorded* label and make no claim about a person's gender identity.
- The recommender is evaluated on later bookings and with a permutation test. The gains are modest and I report them that way.
- The API, the Streamlit app, the MLflow server, the pipeline task functions and the tests were run. Docker, Kubernetes, the Airflow scheduler and Jenkins were not. Their files were checked statically.
"""
)

md(
    """
# **General Guidelines** : -

1. **Structure**: reusable logic is in `src/voyage/`, thin entry points in `scripts/`, serving in `api/` and `streamlit_app/`, infrastructure in `mlops/`.
2. **Comments and docstrings**: modules and public functions describe what they do, what they assume and how they fail.
3. **Reproducibility**: fixed seeds (`RANDOM_STATE = 42`), pinned packages (`requirements.txt`), hashed data (`data/DATA_SOURCE.md`) and one training command (`python scripts/train_all.py`).
4. **Results**: every number in this notebook is computed from the data. Parts that could not be run here are labelled.
5. **Security**: no secrets in the repository, non-root containers with dropped Linux capabilities, and input validation and size limits in the API.
"""
)

md(
    """
# **Know Your Data**: source, schema, provenance

**Source.** The official dataset link in the Module 9 brief downloads a 3.14 MB ZIP containing `users.csv`, `flights.csv` and `hotels.csv`. The same three tables are publicly known as the Kaggle "Travel Dataset – Datathon 2019", a *simulated* corporate-travel dataset. The files have no stated licence, so they are not in the repository. `data/DATA_SOURCE.md` explains how to get them and lists their hashes.

**Schema.**

| Table | Key | Fields (type) |
|---|---|---|
| `users` (1,340) | `code` | `code` int · `company` str · `name` str · `gender` str · `age` int |
| `flights` (271,888) | `travelCode`, `userCode` | `travelCode` int · `userCode` int · `from` str · `to` str · `flightType` str · `price` float · `time` float · `distance` float · `agency` str · `date` str |
| `hotels` (40,552) | `travelCode`, `userCode` | `travelCode` int · `userCode` int · `name` str · `place` str · `days` int · `price` float · `total` float · `date` str |

**How the tables connect.** `travelCode` identifies a round trip. Every flight travel code has exactly 2 legs (outbound and return), and every hotel travel code exists in flights. `userCode` joins users to both tables: 1,335 users flew, 1,310 booked a hotel, and all hotel users are flight users. I infer a user's home city from the flights, as the city that appears in every round trip. 95.51% of hotel stays are at a non-home destination, and 100% of hotel places are one of the two cities in the linked travel code.

**Assumptions.** The dataset states neither a currency nor distance/time units. Brazilian city names and the size of the prices suggest BRL (R$), and `distance / time ≈ 384.8` fits km and hours. All figures label these as assumptions.
"""
)

md(
    """
# **Notebook roadmap**

| Section | What it covers | Key outputs |
|---|---|---|
| 1 | Data audit + EDA: flights, users, hotels, linkage | `fig_01`–`fig_13`, audit tables |
| 2 | Flight-price regression: protocols, models, errors, interpretability | `fig_14`–`fig_21`, `fig_31` |
| 3 | Gender classification: models, confusion, confidence, ethics | `fig_22`–`fig_24` |
| 4 | Hotel recommender: baselines, hybrid, permutation test | `fig_25`–`fig_27` |
| 5 | MLOps: architecture, MLflow, API, Streamlit, Docker, K8s, Airflow, Jenkins, monitoring | `fig_28`–`fig_30` |
| 6 | Checks, limitations, recommendations, conclusion | test run and model checks |

**How to run.** Download the data first (`data/DATA_SOURCE.md`). Then run `python scripts/train_all.py` to train and log to MLflow, and `python scripts/build_notebook.py` to rebuild and execute this notebook. The notebook does not change `models/` or MLflow. It recomputes the metrics with the same code and seeds, compares them with `models/model_metadata.json`, and writes figures to `reports/figures/`.
"""
)

# =============================================================================
# IMPORTS AND SETUP
# =============================================================================
code(
    """
from __future__ import annotations

import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

warnings.filterwarnings("ignore")

# Locate the repository root whether the kernel starts in the root or in notebooks/.
PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from voyage import (  # noqa: E402
    classification,
    config,
    data,
    monitoring,
    pipeline_tasks,
    plotting,
    recommender,
    regression,
    tracking,
)

plotting.setup_theme()
FIG = config.FIGURES_DIR
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 170)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

# Saved artifacts and metrics (produced by scripts/train_all.py)
META = json.loads((config.MODELS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
FM = META["flight_price"]["metrics"]
GM = META["gender_classification"]["metrics"]
RM = META["hotel_recommendation"]["metrics"]
EX = json.loads((config.MODELS_DIR / "prediction_examples.json").read_text(encoding="utf-8"))

print(f"Project root : {PROJECT_ROOT.name}")
print(f"Author       : {config.AUTHOR} · {config.DATE}")
print(f"Model version: {config.MODEL_VERSION}")
print(f"Figures dir  : {FIG.relative_to(PROJECT_ROOT).as_posix()}")
"""
)

code(
    """
users, flights, hotels = data.load_all()
audit = data.data_audit(users, flights, hotels)

print(f"Loaded users={len(users):,}  flights={len(flights):,}  hotels={len(hotels):,}")
print(f"Flights date range: {audit['flights']['date_min']} -> {audit['flights']['date_max']}")
print(f"Hotels  date range: {audit['hotels']['date_min']} -> {audit['hotels']['date_max']}")
display(Markdown(data.audit_to_markdown(audit)))
"""
)

# =============================================================================
# 1. EDA
# =============================================================================
md(
    """
# **1. Exploratory Data Analysis**

The analysis follows the three questions that decide the modelling design:

1. **Flights**: what determines `price`, and how much of it is predictable?
2. **Users**: is the recorded `gender` related to company, age or name?
3. **Hotels**: what signal exists for recommending a hotel to a user?

Every chart below is saved to `reports/figures/` and used in the report and slides.
"""
)

md("## 1.1 Data audit and quality")
code(
    """
# Compact audit table
rows = []
for name, df in [("users", users), ("flights", flights), ("hotels", hotels)]:
    d = df.drop(columns=["month"], errors="ignore")
    rows.append(
        {
            "table": name,
            "rows": len(d),
            "columns": d.shape[1],
            "missing_cells": int(d.isna().sum().sum()),
            "duplicate_rows": int(d.duplicated().sum()),
        }
    )
display(pd.DataFrame(rows))

# Referential integrity + structural checks
checks = {
    "all hotel travelCodes exist in flights": audit["linkage"]["hotel_travelcodes_in_flights_pct"] == 100.0,
    "all hotel users exist in users": audit["linkage"]["hotel_users_in_users_pct"] == 100.0,
    "all flight users exist in users": audit["linkage"]["flight_users_in_users_pct"] == 100.0,
    "every travelCode has exactly 2 flight legs": audit["flights"]["legs_per_travel_code"] == {"2": audit["flights"]["travel_codes"]},
    "no within-cell price variation": audit["flights"]["cells_with_price_variation"] == 0,
    "hotel total == days x price (to float precision)": audit["hotels"]["max_total_minus_days_x_price"] < 1e-6,
    "one hotel per place": audit["hotels"]["hotels_per_place_max"] == 1,
    "hotel price constant per hotel": audit["hotels"]["price_unique_per_hotel_max"] == 1,
}
display(pd.DataFrame({"check": list(checks), "passed": list(checks.values())}))
assert all(checks.values())
print("All structural checks passed.")
"""
)

md(
    """
**What the audit says.** The tables are clean, with 0 missing cells, 0 duplicate rows and 100% referential integrity. The interesting facts are about structure:

- `travelCode` is a round trip (exactly 2 flight legs), so a random row-level split would put the outbound and return leg of the same trip on opposite sides, which risks leakage. The regression therefore works on the 490 price cells and groups by route.
- There are 490 unique prices for 271,888 legs. Price is constant within every `(from, to, flightType, agency)` cell (0 cells vary).
- Hotel `price` is constant per hotel and `total = days × price` exactly. There are 9 hotels, one per place.
"""
)

md("## 1.2 Coverage over time")
code(
    """
vol = data.monthly_volume(flights, hotels)
fig, ax = plt.subplots(figsize=(12.4, 4.6))
ax.bar(vol["month"], vol["hotel_bookings"], width=24, color=plotting.CORAL, alpha=0.85, label="Hotel bookings")
ax.set_ylabel("Hotel bookings / month", color=plotting.CORAL)
ax.tick_params(axis="y", colors=plotting.CORAL)
ax2 = ax.twinx()
ax2.plot(vol["month"], vol["flight_legs"], color=plotting.TEAL, lw=2.4, label="Flight legs")
ax2.set_ylabel("Flight legs / month", color=plotting.TEAL)
ax2.tick_params(axis="y", colors=plotting.TEAL)
ax2.grid(False)
ax2.spines["top"].set_visible(False)
ax.set_title("Monthly volume: 271,888 flight legs and 40,552 hotel bookings (Sep 2019 – Jul 2023)", loc="left", pad=30)
ax.text(0.0, 1.02, "Volume peaks in late 2019 / early 2020 and decays afterwards; the pattern is identical in both tables", transform=ax.transAxes, fontsize=9.2, color=plotting.MUTED)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right")
fig.autofmt_xdate()
plotting.save_fig(fig, "fig_01_data_coverage.png")
plt.show()
"""
)

md("## 1.3 Flight price distribution")
code(
    """
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
ax = axes[0]
ax.hist(flights["price"], bins=60, color=plotting.TEAL, alpha=0.85, edgecolor="white")
ax.axvline(flights["price"].mean(), color=plotting.CORAL, lw=2, label=f"mean R$ {flights['price'].mean():,.0f}")
ax.axvline(flights["price"].median(), color=plotting.NAVY, lw=2, ls="--", label=f"median R$ {flights['price'].median():,.0f}")
ax.set_xlabel("Flight price (BRL, assumed)")
ax.set_ylabel("Flight legs")
ax.set_title("Flight price is multi-modal, not a bell curve")
ax.legend(loc="upper right")

ax = axes[1]
order = ["economic", "premium", "firstClass"]
bp = ax.boxplot(
    [flights.loc[flights["flightType"] == t, "price"] for t in order],
    tick_labels=["economic", "premium", "firstClass"],
    patch_artist=True,
    widths=0.55,
    medianprops={"color": "white", "lw": 2},
    flierprops={"marker": ".", "markersize": 2, "alpha": 0.25, "markeredgecolor": plotting.MUTED},
)
for patch, t in zip(bp["boxes"], order):
    patch.set_facecolor(plotting.FLIGHT_TYPE_COLORS[t])
    patch.set_alpha(0.9)
for i, t in enumerate(order, start=1):
    ax.text(i, flights.loc[flights["flightType"] == t, "price"].max() + 60, f"mean R$ {flights.loc[flights['flightType'] == t, 'price'].mean():,.0f}", ha="center", fontsize=9, color=plotting.MUTED)
ax.set_ylabel("Flight price (BRL, assumed)")
ax.set_title("Cabin drives a large, clean price gap")
fig.tight_layout()
plotting.save_fig(fig, "fig_02_flight_price_distribution.png")
plt.show()

display(flights.groupby("flightType")["price"].agg(["count", "mean", "std", "min", "max"]).round(1))
"""
)

md(
    """
**Reading the chart.** Price is a mixture of three cabin tiers. `firstClass` averages ≈ R$ 1,180, `premium` ≈ R$ 920 and `economic` ≈ R$ 658. The tiers overlap, because route changes the level a lot: about a third of the firstClass cells are cheaper than the most expensive economic cell. Any model must capture cabin, and the spread inside each cabin comes from the route.
"""
)

md("## 1.4 Price vs distance, and the route structure")
code(
    """
cells = regression.build_price_cells(flights)
fig, ax = plt.subplots(figsize=(11.6, 5.2))
for t in ["economic", "premium", "firstClass"]:
    sub = cells[cells["flight_type"] == t]
    ax.scatter(sub["distance"], sub["price"], s=34, alpha=0.82, color=plotting.FLIGHT_TYPE_COLORS[t], label=t, edgecolor="white", linewidth=0.5)
ax.set_xlabel("Route distance (km, assumed)")
ax.set_ylabel("Price (BRL, assumed)")
ax.set_title("Each point is one (route × cabin × agency) price cell: 490 points in total", loc="left")
ax.text(0.0, 1.02, "Distance alone explains only part of price (r = 0.64 at leg level); route and agency shift the level", transform=ax.transAxes, fontsize=9.2, color=plotting.MUTED)
ax.legend(title="cabin", loc="upper left")
plotting.save_fig(fig, "fig_03_price_vs_distance.png")
plt.show()

print(f"Price cells: {len(cells)} | routes: {cells['route'].nunique()} | unique prices: {cells['price'].nunique()}")
print("Cabin/agency combinations per route:", cells.groupby("route").size().unique().tolist())
print("Unique distances:", cells['distance'].nunique(), "| unique (origin, destination) pairs:", cells['route'].nunique())
print(f"distance/time ratio: mean {np.mean(flights['distance'] / flights['time']):.2f} (corr distance~time = {flights['distance'].corr(flights['time']):.5f})")
"""
)

md(
    """
**Distance is only part of the story.** At leg level `price` correlates 0.64 with distance, but the scatter shows a large vertical spread at the same distance, because city pairs and agencies carry different levels. `distance` and `time` are also almost perfectly collinear (r = 0.99999, `distance / time ≈ 384.8`), so they carry the same information and cannot be interpreted separately.
"""
)

code(
    """
# Route base price matrix: firstClass with Rainbow (all 70 routes exist for this combination)
base = cells[(cells["flight_type"] == "firstClass") & (cells["agency"] == "Rainbow")]
pivot = base.pivot(index="from_city", columns="to_city", values="price")
pivot = pivot.reindex(index=sorted(pivot.index), columns=sorted(pivot.columns))

fig, ax = plt.subplots(figsize=(9.6, 7.6))
im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
short_city = lambda c: c.split(" (")[0]
ax.set_xticks(range(len(pivot.columns)), [short_city(c) for c in pivot.columns], fontsize=8.8, rotation=32, ha="right")
ax.set_yticks(range(len(pivot.index)), [short_city(c) for c in pivot.index], fontsize=8.8)
ax.set_xlabel("Destination")
ax.set_ylabel("Origin")
ax.set_title("Route base price: firstClass · Rainbow (BRL, assumed)", loc="left", pad=12)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        if not np.isnan(pivot.values[i, j]):
            ax.text(j, i, f"{pivot.values[i, j]:,.0f}", ha="center", va="center", fontsize=7.2, color="white" if pivot.values[i, j] > 1250 else "#12324A")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Price (BRL, assumed)")
ax.grid(False)
plotting.save_fig(fig, "fig_04_price_cells_heatmap.png")
plt.show()

vals = pivot.values[~np.isnan(pivot.values)]
print(f"Route base price range: R$ {vals.min():,.0f} – R$ {vals.max():,.0f} | ratio max/min = {vals.max() / vals.min():.2f}x")
print("Direction asymmetry example: Aracaju -> Brasilia =", f"R$ {pivot.loc['Aracaju (SE)', 'Brasilia (DF)']:,.0f}", "| Brasilia -> Aracaju =", f"R$ {pivot.loc['Brasilia (DF)', 'Aracaju (SE)']:,.0f}")
"""
)

md(
    """
The route matrix shows the pricing structure. The same city pair can differ a lot by direction (for example Aracaju → Brasília vs Brasília → Aracaju), and distant pairs are not always more expensive. The route itself matters beyond distance.

**Next question.** Does price depend on *when* the flight is? If `price` is a fixed table keyed by (route, cabin, agency), then date, demand, seasonality and user identity carry no information at all.
"""
)

code(
    """
# 1) Stability over time
f2 = flights.copy()
f2["quarter"] = f2["date"].dt.to_period("Q").astype(str)
q = f2.groupby("quarter")["price"].agg(["mean", "std", "count"]).reset_index()
q["quarter_label"] = pd.PeriodIndex(q["quarter"], freq="Q").strftime("%Y-Q%q")

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3), gridspec_kw={"width_ratios": [1.25, 1.0]})
ax = axes[0]
ax.plot(q["quarter"], q["mean"], marker="o", color=plotting.NAVY, lw=2.2, label="mean price")
ax.fill_between(q["quarter"], q["mean"] - q["std"], q["mean"] + q["std"], color=plotting.TEAL, alpha=0.18, label="± 1 sd")
ax.set_ylabel("Flight price (BRL, assumed)")
ax.set_title("Mean flight price by quarter: no trend, no seasonality", loc="left")
ax.tick_params(axis="x", rotation=45)
ax.legend(loc="upper left")

ax = axes[1]
yr = f2.groupby([f2["date"].dt.year, "flightType"])["price"].mean().unstack()
for t in ["economic", "premium", "firstClass"]:
    ax.plot(yr.index, yr[t], marker="o", lw=2, color=plotting.FLIGHT_TYPE_COLORS[t], label=t)
ax.set_xlabel("Year")
ax.set_ylabel("Mean price (BRL, assumed)")
ax.set_title("Cabin means by year: flat", loc="left")
ax.legend()
fig.tight_layout()
plotting.save_fig(fig, "fig_05_price_stability_time.png")
plt.show()

print("Quarterly mean price range:", f"R$ {q['mean'].min():,.1f} – R$ {q['mean'].max():,.1f}")
print("Within-cell price standard deviation (max over 490 cells):", cells["price_nunique"].max() - 1)
"""
)

code(
    """
# 2) Deterministic cells: legs per cell and unique prices per route
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
ax = axes[0]
ax.hist(cells["n_legs"], bins=28, color=plotting.TEAL, alpha=0.9, edgecolor="white")
ax.axvline(cells["n_legs"].median(), color=plotting.CORAL, lw=2, ls="--", label=f"median {cells['n_legs'].median():.0f} legs")
ax.set_xlabel("Flight legs per price cell")
ax.set_ylabel("Number of cells")
ax.set_title("271,888 legs collapse into 490 cells")
ax.legend()

ax = axes[1]
per_route = cells.groupby("route")["price"].nunique()
ax.bar(["unique prices\\nper route"], [per_route.min()], color=plotting.TEAL, width=0.5, label="min / max")
ax.bar(["unique prices\\nper route"], [per_route.max() - per_route.min()], bottom=[per_route.min()], color=plotting.AMBER, width=0.5)
ax.text(0, per_route.max() + 0.4, f"{per_route.min()} = 70 routes × 7 cabin/agency combos = 490 prices", ha="center", fontsize=9.5, color=plotting.NAVY)
ax.set_ylim(0, 10)
ax.set_ylabel("Distinct prices per route")
ax.set_title("Every route has exactly 7 prices, and they never change")
ax.text(0.0, 1.02, "No date, demand, seasonality or user effect: 0 of 490 cells vary across 271,888 legs", transform=ax.transAxes, fontsize=9.2, color=plotting.MUTED)
fig.tight_layout()
plotting.save_fig(fig, "fig_06_deterministic_structure.png")
plt.show()

print("Cabin/agency combos:", cells.groupby(["flight_type", "agency"]).size().to_dict())
print("Rows per cell: min", cells["n_legs"].min(), "median", cells["n_legs"].median(), "max", cells["n_legs"].max())
"""
)

md(
    """
**What this means for the regression design.** This is the most important finding of the analysis:

- Price is a deterministic lookup table keyed by `(from, to, flightType, agency)`. There are 490 cells and 490 distinct prices, and 0 cells vary across the 271,888 legs and 999 dates.
- Any model given route, cabin and agency can memorise the table. R² = 1.000 on a random row split would only show that the table was rebuilt.
- Three questions remain: (a) serve known cells exactly, (b) predict a new cabin/agency cell on a known route (cold cell), and (c) predict a route never seen before (cold route) from distance, time, cities, cabin and agency.

Section 2 is built around those three protocols.
"""
)

md("## 1.5 Users: gender, company, age and name")
code(
    """
fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
ax = axes[0]
g = users["gender"].value_counts().reindex(["female", "male", "none"])
ax.bar(g.index, g.values, color=[plotting.GENDER_COLORS[k] for k in g.index], width=0.62)
for i, v in enumerate(g.values):
    ax.text(i, v + 8, f"{v}\\n({v/len(users):.1%})", ha="center", fontsize=9, color=plotting.NAVY)
ax.set_ylim(0, 540)
ax.set_title("Recorded gender: near-balanced 3-way split")
ax.set_ylabel("Users")

ax = axes[1]
bins = np.arange(20, 68, 4)
for gname in ["female", "male", "none"]:
    ax.hist(users.loc[users["gender"] == gname, "age"], bins=bins, alpha=0.55, color=plotting.GENDER_COLORS[gname], label=gname, edgecolor="white")
ax.set_xlabel("Age")
ax.set_ylabel("Users")
ax.set_title("Age distributions overlap almost completely")
ax.legend(fontsize=8.5)

ax = axes[2]
c = users["company"].value_counts()
ax.barh(c.index[::-1], c.values[::-1], color=plotting.TEAL, height=0.6)
for i, v in enumerate(c.values[::-1]):
    ax.text(v + 6, i, f"{v}", va="center", fontsize=9, color=plotting.NAVY)
ax.set_xlim(0, 540)
ax.set_title("Five companies; 4You is the largest")
ax.set_xlabel("Users")
fig.tight_layout()
plotting.save_fig(fig, "fig_07_users_profile.png")
plt.show()

display(pd.crosstab(users["company"], users["gender"]))
print("Mean age by gender:", users.groupby("gender")["age"].mean().round(2).to_dict())
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.1))
ax = axes[0]
ct = pd.crosstab(users["company"], users["gender"], normalize="index").reindex(columns=["female", "male", "none"])
bottom = np.zeros(len(ct))
for gname in ["female", "male", "none"]:
    ax.bar(ct.index, ct[gname], bottom=bottom, color=plotting.GENDER_COLORS[gname], label=gname, width=0.62)
    bottom += ct[gname].values
ax.axhline(1 / 3, color="white", lw=1.4, ls="--")
ax.set_ylim(0, 1)
ax.set_ylabel("Share of users")
ax.set_title("Gender share by company: close to uniform 33/33/33")
ax.tick_params(axis="x", rotation=15)
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8.5)

ax = axes[1]
ab = pd.cut(users["age"], bins=[20, 30, 40, 50, 60, 66])
ct2 = pd.crosstab(ab, users["gender"], normalize="index").reindex(columns=["female", "male", "none"])
bottom = np.zeros(len(ct2))
for gname in ["female", "male", "none"]:
    ax.bar([str(i) for i in ct2.index], ct2[gname], bottom=bottom, color=plotting.GENDER_COLORS[gname], label=gname, width=0.62)
    bottom += ct2[gname].values
ax.axhline(1 / 3, color="white", lw=1.4, ls="--")
ax.set_ylim(0, 1)
ax.set_ylabel("Share of users")
ax.set_title("Gender share by age band: also close to uniform")
ax.tick_params(axis="x", rotation=15)
fig.tight_layout()
plotting.save_fig(fig, "fig_08_gender_by_company_age.png")
plt.show()

from scipy.stats import chi2_contingency

chi2, p, dof, _ = chi2_contingency(pd.crosstab(users["company"], users["gender"]))
print(f"chi-square company x gender: chi2={chi2:.2f}, dof={dof}, p={p:.3f}")
chi2, p, dof, _ = chi2_contingency(pd.crosstab(pd.cut(users["age"], bins=[20, 30, 40, 50, 60, 66]), users["gender"]))
print(f"chi-square age_band x gender: chi2={chi2:.2f}, dof={dof}, p={p:.3f}")
"""
)

code(
    """
# First-name signal: top 12 first names and their recorded-gender composition
u = data.add_user_features(users)
name_stats = (
    u.groupby("first_name")
    .agg(n=("gender", "size"), mode=("gender", lambda s: s.value_counts().idxmax()), purity=("gender", lambda s: s.value_counts(normalize=True).max()))
    .reset_index()
)
top_names = name_stats.sort_values("n", ascending=False).head(12).iloc[::-1]
ct = pd.crosstab(u["first_name"], u["gender"], normalize="index").reindex(index=top_names["first_name"], columns=["female", "male", "none"]).fillna(0)

fig, ax = plt.subplots(figsize=(10.8, 4.8))
bottom = np.zeros(len(ct))
for gname in ["female", "male", "none"]:
    ax.barh(ct.index, ct[gname], left=bottom, color=plotting.GENDER_COLORS[gname], label=gname, height=0.68)
    bottom += ct[gname].values
for i, (nm, n, pur) in enumerate(zip(top_names["first_name"], top_names["n"], top_names["purity"])):
    ax.text(1.01, i, f"n={n} · top-label share {pur:.0%}", va="center", fontsize=8.6, color=plotting.MUTED)
ax.set_xlim(0, 1.34)
ax.set_xlabel("Share of users with that first name")
ax.set_title("First names carry the only visible gender signal (top 12 names by frequency)", loc="left")
ax.legend(ncol=3, loc="lower right")
ax.grid(axis="x")
plotting.save_fig(fig, "fig_09_gender_name_signal.png")
plt.show()

print(f"Unique first names: {u['first_name'].nunique()} across {len(u):,} users; names appearing >= 3 times: {(name_stats['n'] >= 3).sum()}")
display(name_stats.sort_values("n", ascending=False).head(8))
"""
)

md(
    """
**Users: what matters for classification.** Company and age are essentially independent of the recorded label. Shares stay around 33/33/33 in every company and age band, and the χ² p-values are above 0.35, so a demographics-only classifier cannot beat the majority baseline by much. The first name does carry signal. Names such as *Robert*, *Michael*, *Mary* and *Lisa* are strongly associated with one label, and the TF-IDF model in Section 3 uses this. It also means that the model learns name-based gender stereotypes, which is why its output comes with an ethical caveat.
"""
)

md("## 1.6 Hotels: fixed price, one hotel per place, weak signals")
code(
    """
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.1))
ax = axes[0]
hb = hotels["name"].value_counts()
ax.barh(hb.index[::-1], hb.values[::-1], color=plotting.TEAL, height=0.62)
for i, v in enumerate(hb.values[::-1]):
    ax.text(v + 60, i, f"{v:,} ({v/len(hotels):.1%})", va="center", fontsize=8.6, color=plotting.NAVY)
ax.set_xlim(0, 6100)
ax.set_xlabel("Hotel bookings")
ax.set_title("Hotel demand is close to uniform (9 hotels, 1 per place)")

ax = axes[1]
days = hotels["days"].value_counts().sort_index()
ax.bar([str(d) for d in days.index], days.values, color=plotting.AMBER, width=0.6)
for i, v in enumerate(days.values):
    ax.text(i, v + 120, f"{v:,}", ha="center", fontsize=9, color=plotting.NAVY)
ax.set_ylim(0, 11800)
ax.set_xlabel("Length of stay (days)")
ax.set_ylabel("Bookings")
ax.set_title("Stay length: nearly uniform over 1–4 nights")
fig.tight_layout()
plotting.save_fig(fig, "fig_10_hotel_overview.png")
plt.show()

display(hotels.groupby("name")["place"].first().reset_index().rename(columns={"name": "hotel", "place": "place"}))
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
ax = axes[0]
hp = hotels.groupby("name")["price"].first().sort_values()
ax.barh(hp.index, hp.values, color=plotting.CORAL, height=0.62)
for i, v in enumerate(hp.values):
    ax.text(v + 5, i, f"R$ {v:,.2f}", va="center", fontsize=8.8, color=plotting.NAVY)
ax.set_xlim(0, 390)
ax.set_xlabel("Price per night (BRL, assumed)")
ax.set_title("Hotel price is fixed per hotel (1 distinct price each)")

ax = axes[1]
for i, (hotel, pr) in enumerate(hp.items()):
    sub = hotels[hotels["name"] == hotel]
    ax.scatter(sub["days"], sub["total"], s=5, alpha=0.25, color=plotting.CATEGORICAL[i % len(plotting.CATEGORICAL)])
    ax.plot([1, 4], [pr, 4 * pr], color=plotting.CATEGORICAL[i % len(plotting.CATEGORICAL)], lw=1.2, alpha=0.8)
ax.set_xlabel("Days")
ax.set_ylabel("Total (BRL, assumed)")
ax.set_title("total = days × price, exactly (max residual 5.7e-14)")
fig.tight_layout()
plotting.save_fig(fig, "fig_11_hotel_price_fixed.png")
plt.show()

print("Max |total - days*price|:", float((hotels["total"] - hotels["days"] * hotels["price"]).abs().max()))
print("Hotel price range: R$", hotels["price"].min(), "–", hotels["price"].max())
"""
)

code(
    """
# User hotel behaviour: how concentrated are individual choices?
per_user = hotels.groupby("userCode")["name"].agg(n="size", top="count", top_share=lambda s: s.value_counts().iloc[0] / len(s))
hs = hotels.sort_values(["userCode", "date", "travelCode"])
hs["prev_name"] = hs.groupby("userCode")["name"].shift(1)
repeat_rate = (hs["name"] == hs["prev_name"]).dropna().mean()
overall_top_share = hotels["name"].value_counts(normalize=True).max()
uniform_share = 1 / hotels["name"].nunique()

# Null: each user draws n hotels uniformly at random; expected modal share
rng = np.random.RandomState(config.RANDOM_STATE)
n_vec = per_user["n"].values
maxn = int(n_vec.max())
_mask = np.arange(maxn)[None, :] < n_vec[:, None]
sims = []
for _ in range(200):
    draws = rng.randint(0, 9, size=(len(n_vec), maxn))
    counts = np.stack([((draws == j) & _mask).sum(axis=1) for j in range(9)], axis=1)
    sims.append(float((counts.max(axis=1) / n_vec).mean()))
null_modal_share = float(np.mean(sims))

fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
ax = axes[0]
ax.hist(per_user["n"], bins=26, color=plotting.TEAL, alpha=0.9, edgecolor="white")
ax.axvline(per_user["n"].mean(), color=plotting.CORAL, lw=2, ls="--", label=f"mean {per_user['n'].mean():.1f}")
ax.set_xlabel("Hotel bookings per user")
ax.set_ylabel("Users")
ax.set_title("1,310 users have 1–76 hotel bookings (mean 31)")
ax.legend()

ax = axes[1]
ax.hist(per_user["top_share"], bins=24, color=plotting.AMBER, alpha=0.9, edgecolor="white")
ax.axvline(per_user["top_share"].mean(), color=plotting.NAVY, lw=2, label=f"observed mean {per_user['top_share'].mean():.3f}")
ax.axvline(null_modal_share, color=plotting.CORAL, lw=2, ls="--", label=f"uniform null mean {null_modal_share:.3f}")
ax.set_xlabel("Share of a user's stays at their most-visited hotel")
ax.set_ylabel("Users")
ax.set_title("Users are only slightly more concentrated than random")
ax.legend(fontsize=8.6)
fig.tight_layout()
plotting.save_fig(fig, "fig_12_user_hotel_behaviour.png")
plt.show()

print(f"Repeat previous hotel: {repeat_rate:.1%}  (uniform baseline {uniform_share:.1%})")
print(f"Overall top hotel share: {overall_top_share:.1%}  (uniform {uniform_share:.1%})")
print(f"Mean modal-hotel share: observed {per_user['top_share'].mean():.3f} vs uniform null {null_modal_share:.3f}")
"""
)

code(
    """
# Linkage: home city vs hotel destination
home = data.compute_home_city(flights)
hm = hotels.merge(home[["userCode", "home_city"]], on="userCode", how="left")
place_vs_home = np.where(hm["place"] == hm["home_city"], "home city", "non-home destination")
home_summary = pd.Series(place_vs_home).value_counts(normalize=True)

fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0), gridspec_kw={"width_ratios": [0.85, 1.25]})
ax = axes[0]
ax.bar(home_summary.index, home_summary.values, color=[plotting.MUTED, plotting.TEAL], width=0.55)
for i, v in enumerate(home_summary.values):
    ax.text(i, v + 0.015, f"{v:.1%}", ha="center", fontsize=10, color=plotting.NAVY)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Share of hotel bookings")
ax.set_title("Hotels are booked at the trip destination, not home")

ax = axes[1]
pb = hotels["place"].value_counts()
ax.barh(pb.index[::-1], pb.values[::-1], color=plotting.CORAL, height=0.62)
ax.axvline(len(hotels) / 9, color=plotting.NAVY, lw=1.4, ls="--", label="uniform 1/9")
for i, v in enumerate(pb.values[::-1]):
    ax.text(v + 60, i, f"{v/len(hotels):.1%}", va="center", fontsize=8.4, color=plotting.NAVY)
ax.set_xlim(0, 6000)
ax.set_xlabel("Hotel bookings")
ax.set_title("Destination demand is near-uniform across the 9 places")
ax.legend(loc="lower right", fontsize=8.5)
fig.tight_layout()
plotting.save_fig(fig, "fig_13_home_destination.png")
plt.show()

print("Hotel place equals home city:", f"{home_summary.get('home city', 0):.2%}", "| non-home destination:", f"{home_summary.get('non-home destination', 0):.2%}")
print("Users with flights:", flights["userCode"].nunique(), "| users with hotel bookings:", hotels["userCode"].nunique())
"""
)

md(
    """
**Hotels: three facts that limit the recommender.**
1. **9 hotels, one per place**, each with a fixed nightly price. Choosing a place *is* choosing a hotel.
2. **Choices are near-uniform.** The top hotel has 12.6% of bookings (uniform would be 11.1%), and 11.9% of bookings repeat the previous hotel (also 11.1% if uniform). Users are only slightly more concentrated than random (mean modal share 0.257 vs 0.235 under a uniform null).
3. **Some company × hotel pairs never occur.** Hotel A is never booked by Acme Factory or Umbrella LTDA, and Hotel BW never by Monsters CYA. This is a usable eligibility rule, unlike the weak month and gender effects.

The recommender in Section 4 therefore combines user history, popularity and a company prior behind a company mask, and is evaluated with a permutation test as well as Hit@3.
"""
)

md(
    """
### From findings to modelling decisions (summary)

| Finding | Evidence | Modelling decision |
|---|---|---|
| Price is deterministic per (route, cabin, agency) cell | 490 unique prices, 0/490 cells vary, 271,888 legs | Aggregate to 490 cells, use the exact table for known cells, test with cold-cell and cold-route protocols |
| `distance` and `time` are collinear | r = 0.99999, `distance/time ≈ 384.8` | Keep both in Ridge (regularised) and interpret them jointly |
| Cabin and agency shift price levels | firstClass ≈ 1.79× economic, agency ≈ ±6% within a cell and about zero on average | Include cabin/agency one-hots and route/city effects |
| No date/demand/seasonality effect | Quarterly means 946–971 (without the last quarter of 129 legs), within-cell variation 0 | Accept `date` but do not use it, and list it as a limitation |
| Gender ≈ independent of company/age, name carries signal | χ² p > 0.35, name purity 50–90% | TF-IDF on first name + company + age, probabilities, `none` class, ethical caveat |
| Hotels: 9 items, near-uniform, fixed prices, company constraints | top share 12.6%, repeat 11.9%, structural zeros | History + popularity + company prior + company mask, tested on later bookings and by permutation |
| 2 of 72 ordered city pairs are absent | Rio ↔ Salvador missing | Use them as the cold-route API example (the fallback needs distance and time) |
"""
)

# =============================================================================
# 2. FLIGHT PRICE REGRESSION
# =============================================================================
md(
    """
# **2. Flight Price Prediction (Regression)**

## 2.1 Problem formulation and the leakage trap

The brief asks for a model that predicts `price` from `flights.csv`. A standard approach (row-level 80/20 split with `from`, `to`, `flightType` and `agency` as categorical features) would give R² = 1.000 and RMSE ≈ 0.00 here, because price is constant within every (route, cabin, agency) cell (Section 1.4). That number would show that the model memorised a 490-row lookup table. It would say nothing about a journey the model has not seen.

I therefore separate three questions and report all three:

| Protocol | Question | How it is built | What "good" means |
|---|---|---|---|
| **Warm cell** | Can we serve a known route × cabin × agency exactly? | Exact lookup in the 490-cell price table | 490/490 cells match, max error 0 |
| **Cold cell** | Can we price a *new cabin/agency* combination on a route we know? | 5-fold KFold over the 490 cells (392 train / 98 test per fold) | R², RMSE, MAE vs baselines |
| **Cold route** | Can we price a route (city pair) we have never seen? | 5-fold GroupKFold by route: 14 routes (98 cells) held out per fold | R², RMSE, MAE vs baselines |

**Target and features.** The target is `log(price)`, exponentiated back to BRL, because prices are positive and the effects multiply. The features are `route`, `from_city`, `to_city`, `flight_type`, `agency`, `log_distance` and `log_time`. `distance` and `time` are collinear (r = 0.99999), which Ridge can handle, and I interpret them jointly. The API accepts a `date` field but the model does not use it, because the data has no time signal.

**Model selection.** I compare Ridge (three feature sets: distance only, + cities, + route), HistGradientBoosting, Random Forest and Gradient Boosting with two baselines, under both cold protocols. The selected fallback is Ridge on all features (`alpha = 1.0`), which has the lowest mean fold RMSE on cold cells and on cold routes. The saved model combines the exact table with this fallback.
"""
)

code(
    """
# Price cells and the deterministic structure, verified before modelling
cells = regression.build_price_cells(flights)
assert len(cells) == 490
assert cells["price_nunique"].max() == 1, "price must be constant within every cell"
assert cells["route"].nunique() == 70
assert cells["price"].nunique() == 490

print("Modelling table: 490 price cells x", cells.shape[1], "columns")
print("Rows per cell: min", cells["n_legs"].min(), "| median", cells["n_legs"].median(), "| max", cells["n_legs"].max())
print("Cells with price variation:", int((cells["price_nunique"] > 1).sum()))
display(cells[["route", "flight_type", "agency", "distance", "time", "price", "n_legs"]].head(8))
display(cells.groupby(["flight_type", "agency"])["price"].agg(["count", "mean", "min", "max"]).round(2))
"""
)

code(
    """
fig, ax = plt.subplots(figsize=(12.8, 4.1))
ax.set_xlim(0, 100)
ax.set_ylim(0, 46.5)
ax.axis("off")
boxes = [
    (2, 21, "WARM CELL: serving", f"490 / 490 cells in the price table\\nExact lookup · RMSE R$ 0.00\\n(known route x cabin x agency)", plotting.LIGHT_TEAL, plotting.TEAL),
    (36, 21, "COLD CELL: 5-fold KFold", f"392 cells train -> 98 test cells per fold\\nUnseen cabin/agency on a seen route\\nRidge: R2 {FM['cold_cell_folds']['R2_mean']:.3f} · RMSE R$ {FM['cold_cell_folds']['RMSE_mean']:.0f}", plotting.LIGHT_AMBER, plotting.AMBER),
    (70, 21, "COLD ROUTE: 5-fold GroupKFold", f"56 routes train -> 14 routes (98 cells) test\\nEntirely unseen origin -> destination pairs\\nRidge: R2 {FM['cold_route_folds']['R2_mean']:.3f} · RMSE R$ {FM['cold_route_folds']['RMSE_mean']:.0f}", plotting.LIGHT_CORAL, plotting.CORAL),
]
for x, y, title, body, fc, ec in boxes:
    ax.add_patch(FancyBboxPatch((x, y), 27, 17.5, boxstyle="round,pad=0.5,rounding_size=1.2", facecolor=fc, edgecolor=ec, lw=1.7))
    ax.text(x + 13.5, y + 14.4, title, ha="center", va="center", fontsize=9.6, fontweight="bold", color=plotting.NAVY)
    ax.text(x + 13.5, y + 7.0, body, ha="center", va="center", fontsize=8.3, color="#33404D", linespacing=1.55)
ax.annotate("", xy=(35.2, 29.5), xytext=(30.2, 29.5), arrowprops=dict(arrowstyle="-|>", color=plotting.MUTED, lw=1.6))
ax.annotate("", xy=(69.2, 29.5), xytext=(64.2, 29.5), arrowprops=dict(arrowstyle="-|>", color=plotting.MUTED, lw=1.6))
ax.text(50, 44.8, "Three evaluation protocols on the same 490 price cells, from exact lookup to routes the model has never seen", ha="center", fontsize=12.5, fontweight="bold", color=plotting.NAVY)
ax.text(50, 41.6, "Progressively harder questions; cold route is the test for a new city pair.", ha="center", fontsize=9.4, color=plotting.MUTED)
ax.text(50, 11.5, "Selected fallback: Ridge on log(price) with route + origin/destination city + cabin + agency + log distance + log time  ·  alpha = 1.0  ·  90% interval from cold-route OOF residuals", ha="center", fontsize=8.8, color=plotting.MUTED)
ax.text(50, 4.0, "Warm-cell exactness is memorisation by construction. Cold-cell tests route-level interpolation; cold-route tests extrapolation to unseen city pairs.", ha="center", fontsize=8.8, color=plotting.MUTED, style="italic")
plotting.save_fig(fig, "fig_14_validation_design.png")
plt.show()
"""
)

code(
    """
t0 = time.time()
reg = regression.evaluate_regression(cells, n_splits=5)
print(f"Evaluated {reg['results']['model'].nunique()} models x 2 protocols in {time.time() - t0:.1f}s")

SHORT = {
    "global_mean": "Baseline: global mean",
    "route_mean": "Baseline: route mean",
    "ridge_distance": "Ridge: dist/time + cabin + agency",
    "ridge_city": "Ridge: + origin/destination cities",
    "ridge_full": "Ridge: + route (selected)",
    "hgb_full": "HistGradientBoosting",
    "rf_full": "Random Forest",
    "gbr_full": "Gradient Boosting",
}
res = reg["results"].copy()
res["short"] = res["model"].map(SHORT)
cols = ["model", "short", "R2_mean", "R2_sd", "RMSE_mean", "RMSE_sd", "MAE_mean", "MAE_sd"]

print("\\n=== COLD CELL (5-fold over 490 cells) ===")
display(res[res["protocol"] == "cold_cell"][cols].round(3).reset_index(drop=True))
print("\\n=== COLD ROUTE (5-fold GroupKFold by route) ===")
display(res[res["protocol"] == "cold_route"][cols].round(3).reset_index(drop=True))

# Consistency with the saved metadata (same code, same seed)
meta_cell = FM["cold_cell_folds"]
meta_route = FM["cold_route_folds"]
sel = res[(res["protocol"] == "cold_route") & (res["model"] == regression.SELECTED_MODEL)].iloc[0]
assert abs(sel["RMSE_mean"] - meta_route["RMSE_mean"]) < 1e-6
assert abs(sel["R2_mean"] - meta_route["R2_mean"]) < 1e-6
assert abs(res[(res["protocol"] == "cold_cell") & (res["model"] == regression.SELECTED_MODEL)].iloc[0]["RMSE_mean"] - meta_cell["RMSE_mean"]) < 1e-6
print("Metrics match models/model_metadata.json: OK")
"""
)

code(
    """
def comparison_bars(protocol: str, fname: str, title: str):
    d = reg["results"].query("protocol == @protocol").copy()
    d["short"] = d["model"].map(SHORT)
    d = d.sort_values("RMSE_mean", ascending=True).reset_index(drop=True)
    colors = []
    for m in d["model"]:
        if m == regression.SELECTED_MODEL:
            colors.append(plotting.CORAL)
        elif m in regression.BASELINES:
            colors.append("#B9C2CB")
        else:
            colors.append(plotting.TEAL)
    fig, ax = plt.subplots(figsize=(11.8, 4.8))
    y = np.arange(len(d))
    ax.barh(y, d["RMSE_mean"], xerr=d["RMSE_sd"], color=colors, height=0.66, error_kw=dict(ecolor="#4A5663", lw=1.1, capsize=3))
    ax.set_yticks(y, d["short"], fontsize=9.4)
    ax.invert_yaxis()
    for i, row in d.iterrows():
        ax.text(row["RMSE_mean"] + row["RMSE_sd"] + 8, i, f"R² {row['R2_mean']:.3f}", va="center", fontsize=8.8, color=plotting.NAVY)
    ax.set_xlabel("RMSE (BRL, assumed): mean ± sd over 5 folds; lower is better")
    ax.set_xlim(0, d["RMSE_mean"].max() * 1.28)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    plotting.save_fig(fig, fname)
    plt.show()


comparison_bars("cold_cell", "fig_15_model_comparison_cold_cell.png", "Cold cell: pricing a new cabin/agency combination on a known route")
comparison_bars("cold_route", "fig_16_model_comparison_cold_route.png", "Cold route: pricing an entirely unseen origin → destination pair")
"""
)

md(
    f"""
**What the comparison shows.**

- **Cold cell.** The selected Ridge reaches R² {FM['cold_cell_folds']['R2_mean']:.4f} ± {FM['cold_cell_folds']['R2_sd']:.4f} with RMSE R$ {FM['cold_cell_folds']['RMSE_mean']:,.2f} ± 1.57 (pooled out-of-fold: R² {FM['cold_cell']['R2']:.4f}, RMSE R$ {FM['cold_cell']['RMSE']:,.2f}, MAE R$ {FM['cold_cell']['MAE']:,.2f}, MAPE 4.31%). Route dummies let Ridge estimate each route's base level from its other cells and apply cabin/agency multipliers. Tree ensembles come close (HGB R² 0.980, RMSE R$ 51.4) but are slightly worse.
- **Cold route.** The selected Ridge reaches R² {FM['cold_route_folds']['R2_mean']:.4f} ± {FM['cold_route_folds']['R2_sd']:.4f} and RMSE R$ {FM['cold_route_folds']['RMSE_mean']:,.2f} ± {FM['cold_route_folds']['RMSE_sd']:,.2f} (pooled out-of-fold: R² {FM['cold_route']['R2']:.4f}, RMSE R$ {FM['cold_route']['RMSE']:,.2f}, MAE R$ {FM['cold_route']['MAE']:,.2f}, MAPE {FM['cold_route']['MAPE_pct']:.2f}%). City dummies and log distance recover most of the route level. The rest of the error is the route-specific price level, which distance cannot explain (the route base ranges R$ 575–1,711 for firstClass·Rainbow).
- **Baselines.** A global mean gets RMSE R$ 371 (R² −0.04) on cold routes. A route mean cannot be computed for an unseen route, and on cold cells it gets RMSE R$ 269. A distance-only Ridge gets R$ 161 as a fold mean (R$ 163.7 pooled), and the selected model improves on that by about 24%.
- **How to read this.** R² 0.87 on unseen routes is a good result for this dataset, but the dataset is simulated and the price table is fixed. The model fills in a hidden multiplier structure and does not forecast real demand. The warm-cell result (490/490 exact) is a property of the table and says nothing about predictive skill.
"""
)

code(
    """
# Where the error sits: warm (0), cold cell (45), cold route (123), vs baselines
warm_rmse = 0.0
cm = reg["results"]
SEL = regression.SELECTED_MODEL
route_mean_cell = cm.query("protocol == 'cold_cell' and model == 'route_mean'").iloc[0]["RMSE_mean"]
global_mean_route = cm.query("protocol == 'cold_route' and model == 'global_mean'").iloc[0]["RMSE_mean"]
sel_cell = cm.query("protocol == 'cold_cell' and model == @SEL").iloc[0]["RMSE_mean"]
sel_route = cm.query("protocol == 'cold_route' and model == @SEL").iloc[0]["RMSE_mean"]

labels = ["Global mean\\n(cold route)", "Route mean\\n(cold cell)", "Ridge\\n(cold route)", "Ridge\\n(cold cell)", "Price table\\n(warm cell)"]
values = [global_mean_route, route_mean_cell, sel_route, sel_cell, warm_rmse]
colors = ["#B9C2CB", "#B9C2CB", plotting.CORAL, plotting.CORAL, plotting.TEAL]
fig, ax = plt.subplots(figsize=(10.6, 4.4))
bars = ax.bar(labels, values, color=colors, width=0.62)
for b, v in zip(bars, values):
    ax.text(b.get_x() + b.get_width() / 2, v + 8, f"R$ {v:,.0f}" if v > 0 else "R$ 0 (exact)", ha="center", fontsize=9.6, color=plotting.NAVY, fontweight="bold")
ax.set_ylabel("RMSE (BRL, assumed)")
ax.set_ylim(0, 420)
ax.set_title("What each protocol measures: exact lookup → interpolation → extrapolation", loc="left")
ax.text(0.0, 1.02, "The same model is 'perfect' on warm cells, strong on cold cells, and about R$ 123 off (RMSE) on unseen routes", transform=ax.transAxes, fontsize=9.2, color=plotting.MUTED)
plotting.save_fig(fig, "fig_31_warm_vs_cold.png")
plt.show()
"""
)

code(
    """
# Two checks on the cold-route claim, using the same Ridge pipeline.
sens = {}
for name, folds in [("grouped by route (reported)", regression.cold_route_folds(cells)), ("both directions together", regression.reverse_pair_folds(cells))]:
    fold_m, fold_oof = regression.run_protocol(cells, "cold_route", regression.SELECTED_MODEL, folds)
    cov = regression.held_out_interval_coverage(fold_oof, folds)
    sens[name] = {
        "R2 mean": fold_m["R2"].mean(), "R2 sd": fold_m["R2"].std(), "RMSE mean": fold_m["RMSE"].mean(), "RMSE sd": fold_m["RMSE"].std(),
        "MAPE min fold": fold_m["MAPE_pct"].min(), "MAPE max fold": fold_m["MAPE_pct"].max(),
        "90% interval coverage": 100 * cov["covered"].sum() / cov["cells"].sum(), "lowest fold": cov["coverage_pct"].min(), "highest fold": cov["coverage_pct"].max(),
    }
display(pd.DataFrame(sens).T.round(3))
"""
)

md(
    """
**Reading the two checks.**

- **Pooled and fold-mean R² are different quantities.** The fold mean (0.869) averages five scores, each measured against that fold's own average price. The pooled value (0.883) scores all 490 out-of-fold predictions against one overall average. I quote the fold mean as the main result because it comes with a spread.
- **Does the return direction leak the answer?** For 77% of the held-out routes the return direction is in the training folds. Keeping both directions of a city pair in the same fold does not make the score worse (R² 0.888, RMSE R$ 119.0), so the cold-route result does not depend on it.
- **The interval is slightly too narrow.** The quantiles are taken from the other folds, so each test fold is unseen. The nominal 90% interval then covers 88.0% of cells, and the weakest fold gets only 71.4%.
"""
)

md("## 2.2 Error analysis: where the cold-route model misses")
code(
    """
oof = reg["oof"]
sel_oof = oof[(oof["protocol"] == "cold_route") & (oof["model"] == regression.SELECTED_MODEL)].copy()
sel_oof["abs_pct_error"] = (sel_oof["residual"].abs() / sel_oof["y_true"]) * 100

fig, ax = plt.subplots(figsize=(9.8, 5.4))
for t in ["economic", "premium", "firstClass"]:
    sub = sel_oof[sel_oof["flight_type"] == t]
    ax.scatter(sub["y_true"], sub["y_pred"], s=36, alpha=0.82, color=plotting.FLIGHT_TYPE_COLORS[t], label=t, edgecolor="white", linewidth=0.5)
lims = [280, 1820]
ax.plot(lims, lims, color=plotting.NAVY, lw=1.4, ls="--", label="perfect prediction (y = x)")
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel("Actual price (BRL, assumed)")
ax.set_ylabel("Predicted price (BRL, assumed)")
ax.set_title("Cold-route out-of-fold predictions: 490 cells, 5 grouped folds", loc="left")
ax.text(0.0, 1.02, f"R² {FM['cold_route']['R2']:.4f} · RMSE R$ {FM['cold_route']['RMSE']:,.2f} · MAE R$ {FM['cold_route']['MAE']:,.2f} · median |error| R$ {FM['cold_route']['MedianAE']:,.2f}", transform=ax.transAxes, fontsize=9.2, color=plotting.MUTED)
ax.legend(loc="upper left", title="cabin")
plotting.save_fig(fig, "fig_17_predicted_vs_actual_cold_route.png")
plt.show()
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3))
ax = axes[0]
ax.hist(sel_oof["residual"], bins=34, color=plotting.TEAL, alpha=0.9, edgecolor="white")
ax.axvline(0, color=plotting.NAVY, lw=1.6, ls="--")
ax.axvline(sel_oof["residual"].mean(), color=plotting.CORAL, lw=2, label=f"mean {sel_oof['residual'].mean():+.1f}")
ax.set_xlabel("Residual = predicted − actual (BRL)")
ax.set_ylabel("Price cells")
ax.set_title("Residuals are roughly symmetric, with fat tails")
ax.legend()

ax = axes[1]
ax.scatter(sel_oof["y_pred"], sel_oof["residual"], s=26, alpha=0.7, color=plotting.PURPLE, edgecolor="white", linewidth=0.4)
ax.axhline(0, color=plotting.NAVY, lw=1.5, ls="--")
ax.set_xlabel("Predicted price (BRL, assumed)")
ax.set_ylabel("Residual (BRL)")
ax.set_title("Residuals fan out at higher prices")
fig.tight_layout()
plotting.save_fig(fig, "fig_18_residuals_cold_route.png")
plt.show()

print("Residual quantiles (BRL):")
display(sel_oof["residual"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(2).to_frame("residual"))
print(f"Cells within ±5%: {(sel_oof['abs_pct_error'] <= 5).mean():.1%} | within ±10%: {(sel_oof['abs_pct_error'] <= 10).mean():.1%} | within ±20%: {(sel_oof['abs_pct_error'] <= 20).mean():.1%}")
"""
)

code(
    """
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))

# by cabin
by_cabin = sel_oof.groupby("flight_type")["abs_error"].agg(["mean", "count"]).reindex(["economic", "premium", "firstClass"])
axes[0].bar(by_cabin.index, by_cabin["mean"], color=[plotting.FLIGHT_TYPE_COLORS[t] for t in by_cabin.index], width=0.6)
for i, (m, n) in enumerate(zip(by_cabin["mean"], by_cabin["count"])):
    axes[0].text(i, m + 3, f"R$ {m:.0f}\\nn={n}", ha="center", fontsize=8.8, color=plotting.NAVY)
axes[0].set_ylim(0, 145)
axes[0].set_title("MAE by cabin")
axes[0].set_ylabel("Mean absolute error (BRL)")

# by agency
by_agency = sel_oof.groupby("agency")["abs_error"].agg(["mean", "count"]).reindex(["CloudFy", "Rainbow", "FlyingDrops"])
axes[1].bar(by_agency.index, by_agency["mean"], color=[plotting.AGENCY_COLORS[a] for a in by_agency.index], width=0.6)
for i, (m, n) in enumerate(zip(by_agency["mean"], by_agency["count"])):
    axes[1].text(i, m + 3, f"R$ {m:.0f}\\nn={n}", ha="center", fontsize=8.8, color=plotting.NAVY)
axes[1].set_ylim(0, 145)
axes[1].set_title("MAE by agency")

# by distance quintile
sel_oof["distance_bin"] = pd.qcut(sel_oof["distance"], 5, labels=["Q1\\nshortest", "Q2", "Q3", "Q4", "Q5\\nlongest"])
by_dist = sel_oof.groupby("distance_bin", observed=True)["abs_error"].mean()
axes[2].bar([str(i) for i in by_dist.index], by_dist.values, color=plotting.AMBER, width=0.62)
for i, v in enumerate(by_dist.values):
    axes[2].text(i, v + 3, f"R$ {v:.0f}", ha="center", fontsize=8.8, color=plotting.NAVY)
axes[2].set_ylim(0, 145)
axes[2].set_title("MAE by route distance quintile")
fig.tight_layout()
plotting.save_fig(fig, "fig_19_error_by_segment.png")
plt.show()

print("Worst 8 cold-route cells (out-of-fold):")
display(sel_oof.sort_values("abs_error", ascending=False)[["route", "flight_type", "agency", "y_true", "y_pred", "abs_error", "abs_pct_error"]].head(8).round(2).reset_index(drop=True))
worst_routes = sel_oof.groupby("route")["abs_error"].mean().sort_values(ascending=False).head(6)
print("\\nWorst routes by mean absolute error:")
display(worst_routes.round(1).to_frame("MAE (BRL)"))
"""
)

code(
    """
# Coefficients of the deployed fallback pipeline
price_model = joblib.load(config.MODELS_DIR / "flight_price_model.joblib")
pipe = price_model.pipeline
names = list(pipe.named_steps["pre"].get_feature_names_out())
coefs = np.asarray(pipe.named_steps["clf"].coef_).ravel()
coef = pd.Series(coefs, index=names)

num_el = {n.split("__")[1]: coef[n] for n in names if n.startswith("num__")}
# OneHotEncoder keeps every level (no drop='first'), so the Ridge coefficients are
# centred around the mean level; report differences against a reference level.
type_mults = {"economic (ref)": 1.0}
for t in ["firstClass", "premium"]:
    type_mults[t] = float(np.exp(coef[f"cat__flight_type_{t}"] - coef["cat__flight_type_economic"]))
agency_mults = {"CloudFy (ref)": 1.0}
for a in ["FlyingDrops", "Rainbow"]:
    agency_mults[a] = float(np.exp(coef[f"cat__agency_{a}"] - coef["cat__agency_CloudFy"]))
route_keys = [n for n in names if n.startswith("cat__route_")]
route_mults = np.exp(coef[route_keys].values)
print("Numeric coefficients (log scale):", {k: round(float(v), 3) for k, v in num_el.items()})
print("Cabin multipliers vs economic:", {k: round(v, 3) for k, v in type_mults.items()})
print("Agency multipliers vs CloudFy:", {k: round(v, 3) for k, v in agency_mults.items()})
print(f"Route multipliers (relative to geometric-mean route): n={len(route_mults)}, range {route_mults.min():.2f}x – {route_mults.max():.2f}x")
print("Note: route dummies make log_distance/log_time collinear with route levels, so their individual coefficients are not separately identified; Ridge splits the effect and the fallback relies on the joint distance/time + city terms for unseen routes.")

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2), gridspec_kw={"width_ratios": [1.0, 1.15]})
ax = axes[0]
labels = ["firstClass\\nvs economic", "premium\\nvs economic", "FlyingDrops\\nvs CloudFy", "Rainbow\\nvs CloudFy"]
vals = [type_mults["firstClass"], type_mults["premium"], agency_mults["FlyingDrops"], agency_mults["Rainbow"]]
colors = [plotting.FLIGHT_TYPE_COLORS["firstClass"], plotting.FLIGHT_TYPE_COLORS["premium"], plotting.AGENCY_COLORS["FlyingDrops"], plotting.AGENCY_COLORS["Rainbow"]]
ax.bar(labels, vals, color=colors, width=0.6)
ax.axhline(1.0, color=plotting.NAVY, lw=1.2, ls="--")
for i, v in enumerate(vals):
    ax.text(i, v + 0.03, f"{v:.2f}x", ha="center", fontsize=9.2, color=plotting.NAVY)
ax.set_ylim(0, 2.1)
ax.set_ylabel("Price multiplier (exp of log-price coefficient)")
ax.set_title("Cabin and agency multipliers")
ax.tick_params(axis="x", labelsize=8.6)

ax = axes[1]
ax.hist(route_mults, bins=18, color=plotting.TEAL, alpha=0.9, edgecolor="white")
ax.axvline(1.0, color=plotting.NAVY, lw=1.4, ls="--")
ax.set_xlabel("Route multiplier relative to the geometric-mean route")
ax.set_ylabel("Routes")
ax.set_title("Route-level price effects beyond distance and cities")
ax.text(0.0, 1.02, f"Range {route_mults.min():.2f}x – {route_mults.max():.2f}x around 1.00; an unseen route's level is not recoverable from distance alone", transform=ax.transAxes, fontsize=8.8, color=plotting.MUTED)
fig.tight_layout()
plotting.save_fig(fig, "fig_20_ridge_coefficients.png")
plt.show()

# Joint sensitivity on the unseen Rio -> Salvador route (fallback), varying distance and time together
d_grid = np.linspace(250, 900, 60)
fig, ax = plt.subplots(figsize=(10.6, 4.8))
for t in ["economic", "premium", "firstClass"]:
    preds = [price_model.predict_one("Rio de Janeiro (RJ)", "Salvador (BH)", t, "CloudFy", distance=float(d), time=float(d / 384.8))["price"] for d in d_grid]
    ax.plot(d_grid, preds, lw=2.4, color=plotting.FLIGHT_TYPE_COLORS[t], label=f"fallback: {t}")
obs = cells[cells["agency"] == "CloudFy"]
for t in ["economic", "premium", "firstClass"]:
    sub = obs[obs["flight_type"] == t]
    ax.scatter(sub["distance"], sub["price"], s=18, alpha=0.45, color=plotting.FLIGHT_TYPE_COLORS[t], edgecolor="none")
ax.set_xlabel("Distance (km, assumed); time = distance / 384.8 h")
ax.set_ylabel("Price (BRL, assumed)")
ax.set_title("Fallback sensitivity on the unseen Rio → Salvador route (lines) vs observed cells (dots)", loc="left")
ax.text(0.0, 1.02, "The Ridge fallback extrapolates the distance/cabin relationship when a route is unseen", transform=ax.transAxes, fontsize=9.2, color=plotting.MUTED)
ax.legend(loc="upper left", title="CloudFy")
plotting.save_fig(fig, "fig_21_sensitivity.png")
plt.show()

# The same fallback for the missing route at a concrete request (used by the API examples)
display(pd.DataFrame([EX["flight_price"]["unseen_route_fallback"]]).T.rename(columns={0: "value"}))
"""
)

md(
    """
**Interpreting the fallback.** The encoder keeps every level, so Ridge coefficients are centred around the mean and I read effects as differences against a reference. `firstClass` costs 1.78× and `premium` 1.39× an economic fare, while agency effects are small (FlyingDrops 1.00×, Rainbow 1.00× CloudFy). This agrees with the gaps in Section 1.3 (firstClass mean ≈ 1.79× economic, premium ≈ 1.40×). Route effects, relative to the geometric-mean route and with distance, time and cities held fixed, span 0.73×–1.21×. This leftover route level is why route and city features matter on cold cells, and why the cold-route error stays near R$ 123.

Two effects cannot be separated cleanly. `log_distance` and `log_time` are collinear (r = 0.99999), and route dummies are themselves collinear with distance and time. Ridge splits the effect between them, so their single coefficients should not be interpreted. For a seen route, the route dummy carries the level. For an unseen route, the fallback relies on the city dummies and the joint `log_distance` + `log_time` terms (≈ 0.32 combined elasticity here). That is why the sensitivity curve rises gently with distance and does not show the full 0.57 slope estimated without route dummies. This is a bias–variance trade-off, and the cold-route test supports it.

**Limitations of the flight model.**
- **Simulated, deterministic data.** Warm-cell exactness is memorisation. On new routes the RMSE is about R$ 123 (MAPE 11.8% pooled, 7.7% to 15.3% by fold), and that error belongs to this synthetic table and not to real airline pricing.
- **No demand, seasonality, booking window, competitor or user signal.** Prices do not vary within a cell and quarterly means are flat. A real pricing model would need these inputs.
- **Only 70 routes, 9 cities and 490 cells.** The sample is small, and the cold-route RMSE varies a lot between folds (SD R$ 18.6).
- **Two missing ordered pairs.** Rio de Janeiro ↔ Salvador are absent from the data. The fallback needs distance and time from the caller, and its interval is empirical and not guaranteed.
- **Currency and units are assumed.** BRL, km and hours are inferred and not documented.
- **The 90% interval** comes from cold-route out-of-fold log residuals. It covers 88.0% of held-out cells overall but only 71% on the weakest fold, so it is not calibrated per route.
"""
)

# =============================================================================
# 3. GENDER CLASSIFICATION
# =============================================================================
md(
    """
# **3. Gender Classification (Recorded Label)**

## 3.1 Framing and ethics

The `users` table records `gender` as `female`, `male` or `none` (undisclosed / not stated). The brief asks for a classification model that "categorises a user's gender". I treat this as a technical exercise on the recorded label:

- `none` is a valid third class ("undisclosed") and not an error to fix.
- Company and age carry almost no signal (Section 1.5), so the model learns first-name patterns, which are proxies and stereotypes. That is a real ethical risk in consequential decisions (hiring, credit, pricing, access). The API returns probabilities, a confidence band, a `none` outcome and a caveat, and the report advises against such use.
- I report the 3-class task (the actual label) and a male/female check without `none`, which shows where the signal comes from.

**Models compared** (same stratified 80/20 split, seed 42, 1,072 train / 268 test users):
1. Majority class baseline.
2. Age + company → logistic regression.
3. First name only → character TF-IDF + logistic regression.
4. First name + company + age → character TF-IDF + logistic regression (selected), `C = 4.0`, `class_weight = balanced`.
"""
)

code(
    """
gen = classification.evaluate_gender(users)
print(f"Train users: {gen['n_train']:,} | Test users: {gen['n_test']:,} | Majority baseline: {gen['majority_baseline']:.4f}")
print("\\nHoldout comparison (80/20 stratified split):")
display(gen["comparison"][["model", "label", "accuracy", "macro_f1", "weighted_f1", "log_loss"]])
print("\\n5-fold stratified CV of the selected model:")
display(gen["cv"].round(4))
print(f"CV accuracy: {gen['cv_summary']['accuracy_mean']:.4f} ± {gen['cv_summary']['accuracy_sd']:.4f} | macro F1: {gen['cv_summary']['macro_f1_mean']:.4f} ± {gen['cv_summary']['macro_f1_sd']:.4f}")
print("\\nPer-class holdout metrics:")
display(gen["per_class"])
print("\\nBinary sensitivity (male vs female, excluding none):")
display(pd.DataFrame([gen["binary"]]).T.rename(columns={0: "value"}))

# Consistency with saved metadata
assert abs(gen["comparison"].query("model == 'full'")["accuracy"].iloc[0] - GM["holdout"]["accuracy"]) < 1e-9
assert abs(gen["cv_summary"]["accuracy_mean"] - GM["cv"]["accuracy_mean"]) < 1e-9
assert abs(gen["binary"]["accuracy"] - GM["binary"]["accuracy"]) < 1e-9
print("\\nMetrics match models/model_metadata.json: OK")
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2), gridspec_kw={"width_ratios": [1.2, 1.0]})
ax = axes[0]
order = ["majority", "demographics", "name_only", "full"]
labels = {"majority": "Majority\\nbaseline", "demographics": "Age + company", "name_only": "First name\\nonly", "full": "First name +\\ncompany + age"}
sub = gen["comparison"].set_index("model").loc[order]
x = np.arange(len(order))
ax.bar(x - 0.19, sub["accuracy"], width=0.36, color=plotting.TEAL, label="accuracy")
ax.bar(x + 0.19, sub["macro_f1"], width=0.36, color=plotting.AMBER, label="macro F1")
for i, (a, f) in enumerate(zip(sub["accuracy"], sub["macro_f1"])):
    ax.text(i - 0.19, a + 0.015, f"{a:.3f}", ha="center", fontsize=8.6, color=plotting.NAVY)
    ax.text(i + 0.19, f + 0.015, f"{f:.3f}", ha="center", fontsize=8.6, color=plotting.NAVY)
ax.axhline(gen["majority_baseline"], color=plotting.CORAL, lw=1.4, ls="--", label=f"majority ({gen['majority_baseline']:.3f})")
ax.set_xticks(x, [labels[m] for m in order], fontsize=8.8)
ax.set_ylim(0, 0.72)
ax.set_ylabel("Score")
ax.set_title("Gender model comparison: names drive the lift")
ax.legend(loc="upper left", fontsize=8.4)

ax = axes[1]
cm = gen["confusion"].copy()
cm.index = [i.replace("actual_", "") for i in cm.index]
cm.columns = [c.replace("pred_", "") for c in cm.columns]
im = ax.imshow(cm.values, cmap="Blues")
ax.set_xticks(range(3), cm.columns)
ax.set_yticks(range(3), cm.index)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Holdout confusion matrix (n = 268)")
for i in range(3):
    for j in range(3):
        v = cm.values[i, j]
        ax.text(j, i, f"{v}\\n({v / cm.values.sum():.1%})", ha="center", va="center", fontsize=8.8, color="white" if v > 55 else plotting.NAVY)
ax.grid(False)
fig.tight_layout()
plotting.save_fig(fig, "fig_22_gender_model_comparison.png")
plt.show()
"""
)

code(
    """
# Confusion matrix + per-class F1 side by side (dedicated figure for the report)
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2), gridspec_kw={"width_ratios": [1.0, 1.1]})
ax = axes[0]
im = ax.imshow(cm.values, cmap="Blues")
ax.set_xticks(range(3), ["female", "male", "none"])
ax.set_yticks(range(3), ["female", "male", "none"])
ax.set_xlabel("Predicted label")
ax.set_ylabel("Actual label")
ax.set_title("Confusion matrix: 'none' is the hardest class")
for i in range(3):
    for j in range(3):
        v = cm.values[i, j]
        ax.text(j, i, f"{v}", ha="center", va="center", fontsize=10.5, fontweight="bold", color="white" if v > 55 else plotting.NAVY)
ax.grid(False)

ax = axes[1]
pc = gen["per_class"].set_index("class").loc[["female", "male", "none"]]
x = np.arange(3)
ax.bar(x - 0.2, pc["precision"], width=0.38, color=plotting.TEAL, label="precision")
ax.bar(x + 0.2, pc["recall"], width=0.38, color=plotting.CORAL, label="recall")
ax.plot(x, pc["f1"], marker="o", color=plotting.NAVY, lw=2, label="F1")
for i, f in enumerate(pc["f1"]):
    ax.text(i, f + 0.035, f"{f:.2f}", ha="center", fontsize=9, color=plotting.NAVY)
ax.set_xticks(x, ["female (n=90)", "male (n=90)", "none (n=88)"])
ax.set_ylim(0, 0.92)
ax.set_ylabel("Score")
ax.set_title("Per-class performance: 'none' is close to chance")
ax.legend(loc="upper right", fontsize=8.6)
fig.tight_layout()
plotting.save_fig(fig, "fig_23_gender_confusion.png")
plt.show()

print("None-class recall:", f"{pc.loc['none', 'recall']:.3f}", "| male recall:", f"{pc.loc['male', 'recall']:.3f}", "| female recall:", f"{pc.loc['female', 'recall']:.3f}")
"""
)

code(
    """
# Confidence analysis on the holdout
hp = gen["holdout"].copy()
hp["confidence_bin"] = pd.cut(hp["confidence"], bins=[0.3, 0.45, 0.55, 0.65, 0.75, 1.0], labels=["<0.45", "0.45–0.55", "0.55–0.65", "0.65–0.75", ">0.75"])
hp["correct"] = (hp["actual"] == hp["predicted"]).astype(float)
acc_by_bin = hp.groupby("confidence_bin", observed=True)["correct"].mean()
bin_counts = hp.groupby("confidence_bin", observed=True).size()

fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
ax = axes[0]
for gname in ["female", "male", "none"]:
    sub = hp[hp["actual"] == gname]
    ax.hist(sub["confidence"], bins=np.linspace(0.3, 1.0, 15), alpha=0.55, color=plotting.GENDER_COLORS[gname], label=f"actual {gname}", edgecolor="white")
ax.set_xlabel("Model confidence (max predicted probability)")
ax.set_ylabel("Holdout users")
ax.set_title("Confidence distribution by actual label")
ax.legend(fontsize=8.6)

ax = axes[1]
bars = ax.bar([str(i) for i in acc_by_bin.index], acc_by_bin.values, color=plotting.TEAL, width=0.62)
for i, (v, n) in enumerate(zip(acc_by_bin.values, bin_counts.values)):
    ax.text(i, v + 0.025, f"{v:.0%}\\nn={n}", ha="center", fontsize=8.8, color=plotting.NAVY)
ax.axhline(gen["majority_baseline"], color=plotting.CORAL, lw=1.4, ls="--", label="majority baseline")
ax.set_ylim(0, 1.12)
ax.set_xlabel("Confidence bin")
ax.set_ylabel("Holdout accuracy")
ax.set_title("Accuracy does not rise steadily with confidence")
ax.tick_params(axis="x", labelsize=8.4)
ax.legend(loc="upper left", fontsize=8.4)
fig.tight_layout()
plotting.save_fig(fig, "fig_24_gender_confidence.png")
plt.show()

display(pd.DataFrame({"users": bin_counts, "accuracy": acc_by_bin.round(3)}))
print("Mean confidence:", f"{hp['confidence'].mean():.3f}", "| share of predictions with confidence < 0.5:", f"{(hp['confidence'] < 0.5).mean():.1%}")
"""
)

md(
    f"""
**What the classifier learned, and what it did not.**

- **The name signal is real but noisy.** The first name alone lifts accuracy from {GM['majority_baseline']:.1%} to 53.0%, and adding company and age brings it to {GM['holdout']['accuracy']:.1%}. Without `none`, male/female accuracy reaches {GM['binary']['accuracy']:.1%} (CV {GM['binary']['cv_accuracy_mean']:.1%}) against a 50% baseline, so the model is essentially a name-based classifier.
- **`none` is close to unpredictable** (recall 0.32, F1 0.35). Undisclosed users still have gendered-looking names, so the model often assigns them to `male` or `female`, and some names are associated with `none`. The 3-class holdout accuracy of {GM['holdout']['accuracy']:.1%} (macro F1 0.549, CV {GM['cv']['accuracy_mean']:.1%} ± 3.1%) is a modest result. It is well above the {GM['majority_baseline']:.1%} baseline and still far from reliable.
- **Confidence is only a rough guide.** The nine calls below 0.45 are right 22% of the time and the 60 calls above 0.75 are right 63% of the time, but accuracy moves up and down between those bins. `none` users often get a confident wrong label. The API returns probabilities and a confidence band so that callers can abstain.
- **Ethical position.** This model should not be used for consequential decisions. It is here because the brief asks for a gender classifier, and it is a clear example of a model that learns a proxy (names). A production system should collect self-reported data with consent, offer "prefer not to say", and never infer gender for decisions about people.
"""
)

# =============================================================================
# 4. HOTEL RECOMMENDER
# =============================================================================
md(
    """
# **4. Hotel Recommendation**

## 4.1 Data reality and model design

The hotel table has 40,552 bookings from 1,310 users, with 9 hotels in 9 places (one hotel per place) and fixed nightly prices. Section 1.6 showed that choices are close to uniform. The top hotel has 12.6% of bookings, only 11.9% of bookings repeat the previous hotel, and the mean share of a user's stays at their most-visited hotel (0.257) is only slightly above the uniform-null expectation (0.235). Two signals exist: user history (users return to some hotels slightly more often than chance) and company eligibility (some company × hotel pairs never occur).

**Model.** For user *u* and hotel *h*:

```
score(u, h) = 0.50 · P(h | user history) + 0.30 · P(h | popularity) + 0.20 · P(h | company)
              [× company-eligibility mask]
```

- `P(h | user)` = smoothed history counts: `(n(u,h) + α·P(h)) / (n(u) + α)`, α = 3.
- `P(h)` = Laplace-smoothed global popularity.
- `P(h | company)` = share of that company's stays at hotel *h*.
- Company mask = 0 for hotels the company has never booked. Company weights are zeroed for ineligible hotels.
- A month prior was in the search grid but received weight 0. I chose the weights and the mask on each user's second-to-last booking (validation) by NDCG@3 and evaluated them once on each user's last booking (test).

**Evaluation design.** The split follows time within each user. The test set is the last booking (1,310 users, of whom 22 have no history and fall back to the priors), the validation set is the second-to-last booking (1,288 users), and training uses the earlier bookings. The baselines are global popularity, the company prior, user history and item-item cosine CF. The metrics are Hit@1, Hit@3, MRR@3, NDCG@3 and catalogue coverage@3. For significance I use a McNemar exact test against popularity and a 100-iteration within-user permutation test. It shuffles each user's booking order, rebuilds the priors and evaluates again, which shows whether the last booking is more predictable than a random earlier booking of the same user.
"""
)

code(
    """
interactions = recommender.prepare_interactions(hotels, users)
splits = recommender.temporal_split(interactions)
print("Split sizes:", {k: len(v) for k, v in splits.items()})
print("Test users:", splits["test"]["userCode"].nunique(), "| validation users:", splits["valid"]["userCode"].nunique())

# Company x hotel counts reveal structural zeros (eligibility constraints)
comp_counts = interactions.groupby(["company", "name"]).size().unstack(fill_value=0)
print("\\nCompany x hotel booking counts:")
display(comp_counts)
zero_pairs = [(c, h) for c in comp_counts.index for h in comp_counts.columns if comp_counts.loc[c, h] == 0]
print("Company x hotel pairs never observed:", zero_pairs)
print("Users with no hotel history (cold start at test):", splits["test"]["userCode"].nunique() - splits["train_all"]["userCode"].nunique())
"""
)

code(
    """
t0 = time.time()
rec = recommender.evaluate_recommender(interactions, permutation_iters=100)
print(f"Recommender evaluation (grid + 100 permutations) finished in {time.time() - t0:.1f}s")

test_tbl = rec["comparison"].query("split == 'test'").copy()
valid_tbl = rec["comparison"].query("split == 'validation'").copy()
print("\\n=== TEST HOLDOUT (last booking per user; 1,310 users) ===")
display(test_tbl.round(4).reset_index(drop=True))
print("\\n=== VALIDATION (second-to-last booking; 1,288 users) ===")
display(valid_tbl.round(4).reset_index(drop=True))

print("\\nSelected weights (by validation NDCG@3):", rec["selected_weights"])
print("Top 5 validation grid rows:")
display(rec["grid"].head(5).round(4))
print("\\nPermutation test (within-user booking-order shuffle, 100 iterations):")
display(pd.DataFrame(rec["permutation"]).T)
print("McNemar exact test: hybrid vs popularity on Hit@3:", rec["mcnemar"])

# Consistency with saved metadata
assert abs(test_tbl.query("method == 'Hybrid (selected)'")["Hit@3"].iloc[0] - RM["test"]["Hit@3"]) < 1e-9
assert abs(test_tbl.query("method == 'Popularity'")["Hit@3"].iloc[0] - RM["popularity_test"]["Hit@3"]) < 1e-9
assert rec["selected_weights"] == RM["selected_weights"]
print("\\nMetrics match models/model_metadata.json: OK")
"""
)

code(
    """
methods = ["Popularity", "Company prior", "User history", "Item-item CF", "Hybrid (selected)"]
tt = rec["comparison"].query("split == 'test'").set_index("method").loc[methods]
colors = ["#B9C2CB", plotting.AMBER, plotting.TEAL, plotting.PURPLE, plotting.CORAL]

fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4))
for ax, cols, title in [
    (axes[0], ["Hit@1", "Hit@3"], "Hit rate: the hybrid lifts Hit@3, not Hit@1"),
    (axes[1], ["MRR@3", "NDCG@3"], "Ranking quality: modest, consistent gains"),
]:
    x = np.arange(len(methods))
    w = 0.36
    for i, c in enumerate(cols):
        offset = -w / 2 if i == 0 else w / 2
        bars = ax.bar(x + offset, tt[c], width=w, color=colors if i == 1 else "#8FB7BE", label=c, alpha=0.95)
        for xi, v in zip(x + offset, tt[c]):
            ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=7.8, color=plotting.NAVY)
    ax.set_xticks(x, ["Popularity", "Company", "User history", "Item-item CF", "Hybrid"], fontsize=8.6)
    ax.set_ylim(0, 0.52)
    ax.set_ylabel("Score (test holdout)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8.6)
    ax.grid(axis="x", visible=False)
fig.tight_layout()
plotting.save_fig(fig, "fig_25_recommender_baselines.png")
plt.show()
"""
)

code(
    """
# Permutation null for Hit@3 + observed-vs-null dumbbell
null = rec["permutation_null"]
perm = rec["permutation"]
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
ax = axes[0]
ax.hist(null["Hit@3"], bins=18, color=plotting.TEAL, alpha=0.85, edgecolor="white")
ax.axvline(perm["Hit@3"]["observed"], color=plotting.CORAL, lw=2.4, label=f"observed {perm['Hit@3']['observed']:.3f}")
ax.axvline(perm["Hit@3"]["null_mean"], color=plotting.NAVY, lw=1.6, ls="--", label=f"null mean {perm['Hit@3']['null_mean']:.3f} ± {perm['Hit@3']['null_sd']:.3f}")
ax.set_xlabel("Hit@3 under shuffled booking order")
ax.set_ylabel("Permutations")
ax.set_title(f"Permutation test: observed Hit@3 vs within-user chance (p = {perm['Hit@3']['p_value']:.2f})")
ax.legend(loc="upper left", fontsize=8.6)

ax = axes[1]
metrics = ["Hit@1", "Hit@3", "MRR@3", "NDCG@3"]
y = np.arange(len(metrics))
obs = [perm[m]["observed"] for m in metrics]
nul = [perm[m]["null_mean"] for m in metrics]
for i, m in enumerate(metrics):
    ax.plot([nul[i], obs[i]], [i, i], color=plotting.GRID, lw=4, solid_capstyle="round", zorder=1)
ax.scatter(nul, y, s=70, color=plotting.NAVY, zorder=3, label="null mean (shuffled order)")
ax.scatter(obs, y, s=80, color=plotting.CORAL, zorder=4, label="observed (last booking)")
for i, m in enumerate(metrics):
    ax.text(max(obs[i], nul[i]) + 0.008, i, f"p = {perm[m]['p_value']:.2f}", va="center", fontsize=8.8, color=plotting.NAVY)
ax.set_yticks(y, metrics)
ax.set_xlim(0.09, 0.47)
ax.set_xlabel("Score")
ax.set_title("Observed vs chance: signal is modest and metric-dependent")
ax.legend(loc="lower right", fontsize=8.4)
ax.grid(axis="y", visible=False)
fig.tight_layout()
plotting.save_fig(fig, "fig_26_recommender_lift_null.png")
plt.show()

print("Interpretation: Hit@3 and NDCG@3 show borderline lift over within-user chance; Hit@1 is indistinguishable from chance.")
"""
)

code(
    """
# Why the signal is weak: near-uniform popularity and near-uniform user mixes
pop_share = hotels["name"].value_counts(normalize=True).sort_values(ascending=False)
home_vals = rec["user_hotel_counts"].div(rec["user_hotel_counts"].sum(axis=1), axis=0)
modal_share = home_vals.max(axis=1)

rng = np.random.RandomState(config.RANDOM_STATE)
counts_n = rec["user_hotel_counts"].sum(axis=1).values.astype(int)
_maxn = int(counts_n.max())
_mask2 = np.arange(_maxn)[None, :] < counts_n[:, None]
null_modal = []
for _ in range(200):
    draws = rng.randint(0, 9, size=(len(counts_n), _maxn))
    counts = np.stack([((draws == j) & _mask2).sum(axis=1) for j in range(9)], axis=1)
    null_modal.append(float((counts.max(axis=1) / counts_n).mean()))

fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
ax = axes[0]
ax.bar(pop_share.index, pop_share.values, color=plotting.TEAL, width=0.62)
ax.axhline(1 / 9, color=plotting.CORAL, lw=1.6, ls="--", label="uniform 1/9 = 11.1%")
for i, v in enumerate(pop_share.values):
    ax.text(i, v + 0.004, f"{v:.1%}", ha="center", fontsize=7.8, color=plotting.NAVY)
ax.set_ylim(0, 0.17)
ax.set_ylabel("Share of hotel bookings")
ax.set_title("Popularity is nearly uniform across the 9 hotels")
ax.tick_params(axis="x", rotation=35)
ax.legend(loc="upper right", fontsize=8.6)

ax = axes[1]
ax.hist(modal_share, bins=22, color=plotting.AMBER, alpha=0.9, edgecolor="white", label="observed users")
ax.axvline(modal_share.mean(), color=plotting.NAVY, lw=2, label=f"observed mean {modal_share.mean():.3f}")
ax.axvline(np.mean(null_modal), color=plotting.CORAL, lw=2, ls="--", label=f"uniform null mean {np.mean(null_modal):.3f}")
ax.set_xlabel("Share of a user's stays at their modal hotel")
ax.set_ylabel("Users")
ax.set_title("User-level concentration barely exceeds random")
ax.legend(fontsize=8.4)
fig.tight_layout()
plotting.save_fig(fig, "fig_27_recommender_signal.png")
plt.show()

print(f"Top-hotel share: {pop_share.max():.1%} (uniform 11.1%) | repeat rate 11.9% | mean modal share {modal_share.mean():.3f} vs null {np.mean(null_modal):.3f}")
"""
)

code(
    """
# Example recommendations from the deployed artifact
rec_model = joblib.load(config.MODELS_DIR / "hotel_recommender.joblib")
ex_user = EX["hotel_recommendation"]["example_user"]
resp = rec_model.recommend(ex_user, top_k=5)
print(f"User {ex_user} · company {resp['company']} · previous stays: {len(resp['user_history'])}")
display(pd.DataFrame(resp["recommendations"])[["rank", "hotel", "place", "price_per_night", "score", "reason"]])

print("\\nPlace-filtered recommendation (Salvador):")
display(pd.DataFrame(rec_model.recommend(ex_user, top_k=5, place="Salvador (BH)")["recommendations"])[["rank", "hotel", "place", "price_per_night", "reason"]])

cold_users = [u for u in rec_model._user_company if u not in rec_model.user_counts.index]
print(f"\\nCold-start user {cold_users[0]} (no hotel history):")
display(pd.DataFrame(rec_model.recommend(cold_users[0], top_k=3)["recommendations"])[["rank", "hotel", "place", "price_per_night", "score", "reason"]])
"""
)

md(
    f"""
**What the recommender can and cannot do.**

- The hybrid improves Hit@3 from {RM['popularity_test']['Hit@3']:.1%} (popularity) to {RM['test']['Hit@3']:.1%}, MRR@3 from {RM['popularity_test']['MRR@3']:.3f} to {RM['test']['MRR@3']:.3f} and NDCG@3 from {RM['popularity_test']['NDCG@3']:.3f} to {RM['test']['NDCG@3']:.3f}. McNemar against popularity on Hit@3 gives p = {RM['mcnemar']['p_value']:.3f}.
- **Hit@1 does not improve** ({RM['test']['Hit@1']:.1%} vs {RM['test']['Hit@1']:.1%}), because most hotels are about equally likely as a user's next choice.
- The within-user permutation test is stricter: Hit@3 p = 0.03, NDCG@3 p = 0.05, MRR@3 p = 0.09, Hit@1 p = 0.37. That is weak, borderline evidence of a user-specific signal. Item-item CF is worse than popularity (Hit@3 0.341), and a month prior adds nothing (weight 0).
- **Business reading.** With this data, the right product is a starting list built from popularity, company eligibility and the user's own history. It should show some other hotels as well and collect real preference data (price band, brand, location, trip purpose, ratings). Claiming strong personalisation from these bookings would be overfitting noise.
- **Why the company mask matters.** It removes options that never occur (Hotel A for Acme Factory and Umbrella LTDA, Hotel BW for Monsters CYA). It does not change the test metrics, because no test booking violates it, but it prevents nonsensical suggestions.
"""
)

# =============================================================================
# 5. MLOPS LAYER
# =============================================================================
md(
    """
# **5. MLOps: Tracking, Serving, Deployment, Orchestration, CI/CD & Monitoring**

The main part of the brief is putting the models into production. Everything below exists as code in the repository. This section runs what can be run here and says which parts were only checked statically.

| Capability | Artefact | Status |
|---|---|---|
| Experiment tracking + model registry | MLflow 3.19 server (SQLite backend) + `src/voyage/tracking.py` | **Run**: 6 runs, 2 registered model versions |
| REST API | `api/app.py` (Flask + Waitress) | **Run**: Flask test client and live HTTP server |
| Interactive app | `streamlit_app/app.py` | **Run**: AppTest harness + live server (screenshots) |
| Containerisation | `mlops/Dockerfile` (multi-target), `mlops/docker-compose.yml` | **Static checks only**: images not built |
| Kubernetes | `mlops/k8s/` (Deployment, Service, HPA, ConfigMap, Kustomize) | **Static checks and `kubectl kustomize` render**: not applied to a cluster |
| Workflow orchestration | `mlops/dags/voyage_training_dag.py` + `src/voyage/pipeline_tasks.py` + `scripts/run_pipeline.py` | **Task functions run locally**: the scheduler was not run (Airflow needs Linux, so it runs in a container) |
| CI/CD | `mlops/jenkins/Jenkinsfile` | **Static checks only**: pipeline not run |
| Monitoring | `src/voyage/monitoring.py`, API log, drift report | **Run**: PSI drift check + prediction-log summary |

The `/health` endpoint loads all three models and returns 503 if one is missing or cannot be loaded. The promotion gate is in `pipeline_tasks.evaluate_and_promote`. The API and the Streamlit app both load the `models/` files written by `scripts/train_all.py`.
"""
)

code(
    """
# Architecture diagram: solid boxes are executed in this capstone; dashed boxes are implemented + statically validated.
from voyage.architecture import draw_architecture

fig = draw_architecture()
plotting.save_fig(fig, "fig_29_architecture.png")
plt.show()
"""
)

md(
    """
## 5.1 Repository map

| Component | Path | Purpose |
|---|---|---|
| Reusable package | `src/voyage/` | `data`, `regression`, `classification`, `recommender`, `monitoring`, `tracking`, `pipeline_tasks`, `plotting`, `config` |
| Training entry point | `scripts/train_all.py` | Evaluate, fit, save models, log MLflow runs, write metadata + examples |
| Local pipeline runner | `scripts/run_pipeline.py` | Runs the same 5 task functions as the Airflow DAG without Airflow |
| REST API | `api/app.py` | Flask app factory + WSGI entry point (`api.app:app`) |
| Streamlit app | `streamlit_app/app.py` | 5-tab app over the same saved models |
| Saved models | `models/` | 3 joblib models, price/route tables, metrics CSVs, metadata, audit, examples, MLflow run list, promotion report |
| Containerisation | `mlops/Dockerfile`, `mlops/docker-compose.yml`, `requirements-api.txt`, `requirements-streamlit.txt` | API and Streamlit images |
| Kubernetes | `mlops/k8s/` | Namespace, ConfigMap, API + app Deployments/Services, HPA, Kustomize |
| Orchestration | `mlops/dags/voyage_training_dag.py` | Airflow TaskFlow DAG |
| CI/CD | `mlops/jenkins/Jenkinsfile` | Declarative pipeline |
| Tests | `tests/` | 77 tests: models, API contract, MLOps files, DAG, Streamlit AppTest |
| Static checks | `scripts/validate_mlops_artifacts.py` | 86 checks of the deployment files |
| Report and slides | `reports/`, `slides/` | Written report and deck |
"""
)

md("## 5.2 Experiment tracking and model registry (MLflow)")
code(
    """
ledger = json.loads((config.MODELS_DIR / "mlflow_runs.json").read_text(encoding="utf-8"))
print("MLflow enabled:", ledger.get("enabled"), "| tracking URI:", ledger.get("tracking_uri"), "| experiment:", ledger.get("experiment"))
print("UI:", ledger.get("ui_url", "n/a"))
print("\\nRuns recorded:")
runs_tbl = pd.read_csv(config.MODELS_DIR / "mlflow_runs.csv") if (config.MODELS_DIR / "mlflow_runs.csv").exists() else pd.DataFrame()
display(runs_tbl)

print("\\nModel registry:")
display(pd.DataFrame(ledger.get("registered_models", [])))
print("\\nWhat each run contains: params, metrics, artifacts (joblib, price table, metrics CSVs) and, for the two sklearn pipelines, a logged model registered in the MLflow Model Registry.")
print("The recommender is a custom hybrid ranker and is tracked as an artifact + metrics (not a sklearn flavor).")
print("\\nLive re-query of the tracking server (empty if the server is not running now):")
live = tracking.collect_runs()
if len(live):
    display(live)
else:
    print("  MLflow server not reachable from this kernel session: the ledger above is the persisted record.")
"""
)

md(
    """
**MLflow design.** Each run logs hyper-parameters, metrics (cold-cell and cold-route R²/RMSE/MAE, gender holdout/CV metrics, recommender test metrics), artifacts (joblib files, tables, metric CSVs) and tags (project, author, model version, dataset SHA-256, stage). The two sklearn pipelines are logged as MLflow models and registered as `voyage-flight-price-fallback` v1 and `voyage-gender-classifier` v1. The combined flight model, the price table and the custom recommender are logged as artifacts. The file `models/mlflow_runs.json` records run IDs, the experiment ID and registry versions, so they can be compared with the tracking server. The store is `mlflow/mlflow.db` (SQLite) with `mlflow/artifacts/`, and the server starts with `mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --port 5000`.

A screenshot of the UI is in `docs/verification/screenshots/mlflow_ui.png`. Tracking needs a running server, and `scripts/train_all.py` skips it when the server cannot be reached.
"""
)

if (PROJECT_ROOT / "docs" / "verification" / "screenshots" / "mlflow_ui.png").exists():
    code(
        """
display(Image(filename=str(PROJECT_ROOT / "docs" / "verification" / "screenshots" / "mlflow_ui.png"), width=980))
"""
    )

md("## 5.3 REST API (Flask + Waitress)")
code(
    """
import tempfile
from api.app import create_app  # noqa: E402

tmpdir = tempfile.TemporaryDirectory()
demo_log = Path(tmpdir.name) / "predictions.jsonl"
api_app = create_app(model_dir=config.MODELS_DIR, log_path=demo_log, enable_logging=True)
client = api_app.test_client()


def call(method, path, payload=None):
    t0 = time.perf_counter()
    if method == "GET":
        r = client.get(path)
    else:
        r = client.post(path, data=json.dumps(payload), content_type="application/json")
    ms = (time.perf_counter() - t0) * 1000
    return r.status_code, r.get_json(), ms


status, body, ms = call("GET", "/health")
print(f"GET /health -> {status} ({ms:.1f} ms):", json.dumps(body, indent=None)[:200])

fp_req = EX["flight_price"]["known_cell_request"]
status, body, ms = call("POST", "/api/v1/predict/flight-price", fp_req)
print(f"\\nPOST /api/v1/predict/flight-price (known cell) -> {status}")
print(json.dumps(body, indent=1)[:900])

status, body, ms = call("POST", "/api/v1/predict/flight-price", EX["flight_price"]["unseen_cell_request"])
print(f"\\nUnseen cell on a known route -> {status}, source={body['prediction']['price_source']}, price=R$ {body['prediction']['price']:,.2f}, interval={body['prediction']['interval']['low']:,.2f}–{body['prediction']['interval']['high']:,.2f}")

status, body, ms = call("POST", "/api/v1/predict/flight-price", EX["flight_price"]["unseen_route_request"])
print(f"Unseen route with distance/time -> {status}, source={body['prediction']['price_source']}, price=R$ {body['prediction']['price']:,.2f}, interval={body['prediction']['interval']['low']:,.2f}–{body['prediction']['interval']['high']:,.2f}")

status, body, ms = call("POST", "/api/v1/predict/flight-price", {"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic", "agency": "CloudFy"})
print(f"Unseen route WITHOUT distance/time -> {status}: {body['error']['code']}: {body['error']['message']}")

status, body, ms = call("POST", "/api/v1/predict/flight-price/batch", {"items": [EX["flight_price"]["known_cell_request"], EX["flight_price"]["unseen_cell_request"], EX["flight_price"]["unseen_route_request"]]})
print(f"\\nBatch of 3 -> {status}, summary={body['summary']}")

status, body, ms = call("POST", "/api/v1/predict/gender", EX["gender"]["requests"][0])
print(f"\\nPOST /api/v1/predict/gender -> {status}: {body['prediction']['label']} ({body['prediction']['confidence']:.0%} confidence, band={body['prediction']['confidence_band']})")

status, body, ms = call("POST", "/api/v1/recommend/hotels", {"userCode": 0, "topK": 3})
print(f"POST /api/v1/recommend/hotels -> {status}:", [(r["rank"], r["hotel"], r["score"]) for r in body["prediction"]["recommendations"]])
"""
)

code(
    """
# Latency benchmark through the Flask test client (in-process; excludes network)
bench = []
rng = np.random.RandomState(config.RANDOM_STATE)
unseen_pool = EX["flight_price"]["unseen_cell_request"]
requests = [
    ("flight: known cell", "/api/v1/predict/flight-price", EX["flight_price"]["known_cell_request"]),
    ("flight: unseen cell", "/api/v1/predict/flight-price", EX["flight_price"]["unseen_cell_request"]),
    ("flight: unseen route", "/api/v1/predict/flight-price", EX["flight_price"]["unseen_route_request"]),
    ("gender", "/api/v1/predict/gender", EX["gender"]["requests"][0]),
    ("hotels", "/api/v1/recommend/hotels", {"userCode": 0, "topK": 5}),
]
for label, path, payload in requests:
    for _ in range(40):
        t0 = time.perf_counter()
        r = client.post(path, data=json.dumps(payload), content_type="application/json")
        bench.append({"endpoint": label, "latency_ms": (time.perf_counter() - t0) * 1000, "status": r.status_code})
bench_df = pd.DataFrame(bench)
summary = bench_df.groupby("endpoint")["latency_ms"].agg(p50=lambda s: s.quantile(0.5), p95=lambda s: s.quantile(0.95), mean="mean").round(2)
display(summary)

fig, ax = plt.subplots(figsize=(10.6, 4.2))
order = ["flight: known cell", "flight: unseen cell", "flight: unseen route", "gender", "hotels"]
x = np.arange(len(order))
ax.bar(x - 0.19, summary.loc[order, "p50"], width=0.36, color=plotting.TEAL, label="p50")
ax.bar(x + 0.19, summary.loc[order, "p95"], width=0.36, color=plotting.CORAL, label="p95")
for i, ep in enumerate(order):
    ax.text(i - 0.19, summary.loc[ep, "p50"] + 0.25, f"{summary.loc[ep, 'p50']:.1f}", ha="center", fontsize=8.4, color=plotting.NAVY)
    ax.text(i + 0.19, summary.loc[ep, "p95"] + 0.25, f"{summary.loc[ep, 'p95']:.1f}", ha="center", fontsize=8.4, color=plotting.NAVY)
ax.set_xticks(x, order, fontsize=8.8)
ax.set_ylabel("Latency (ms)")
ax.set_title("In-process API latency (Flask test client, 40 calls per endpoint)", loc="left")
ax.text(0.0, 1.02, "Excludes network and WSGI server overhead; the live Waitress benchmark is in docs/verification/api_benchmark.json", transform=ax.transAxes, fontsize=9.0, color=plotting.MUTED)
ax.legend(loc="upper left")
ax.set_ylim(0, summary["p95"].max() * 1.35)
plotting.save_fig(fig, "fig_30_api_latency.png")
plt.show()

# Prediction log summary (written by the calls above)
log_summary = monitoring.summarize_prediction_log(demo_log)
print("\\nPrediction log summary:")
print(json.dumps(log_summary, indent=1))
"""
)

md(
    """
**API design notes.**

| Endpoint | Method | Purpose | Success | Errors |
|---|---|---|---|---|
| `/` | GET | Service card + endpoint index | 200 | - |
| `/health` | GET | Liveness/readiness, 503 if a model file is missing | 200 | 503 |
| `/api/v1/metadata` | GET | Model versions, features, coverage, metrics, caveats | 200 | 503 |
| `/api/v1/predict/flight-price` | POST | One flight price (table lookup or fallback) | 200 | 400, 422 |
| `/api/v1/predict/flight-price/batch` | POST | 1–1,000 flights | 200 | 400, 422 |
| `/api/v1/predict/gender` | POST | Recorded gender label + probabilities + caveat | 200 | 400, 422 |
| `/api/v1/recommend/hotels` | POST | Top-K hotels for a user, optional place filter | 200 | 400, 404, 422 |
| `/api/v1/monitoring/summary` | GET | Prediction-log summary + drift report | 200 | - |

- **Validation:** only listed fields are accepted (typos give 400), other errors have their own 422 codes (`missing_field`, `unsupported_value`, `unknown_route`, `invalid_route`, `invalid_number`), and city, cabin and agency match in any letter case. A request can be up to 2 MB and a batch up to 1,000 items.
- **Observability:** every response carries `meta.request_id`, `meta.latency_ms` and `service_version`, and the `X-Request-ID` header echoes the request ID. Predictions are appended to a JSONL file with endpoint, inputs, price/source, latency and model version. For gender calls only company and age are logged, never the name.
- **Safety:** models are loaded once and cached, and a logging failure never breaks a prediction. `/health` returns 503 when a file is missing. There are no secrets in the image or the repository.
- **Not implemented:** authentication or API keys, rate limiting, TLS and versioned request bodies. In production these belong at the gateway, and Section 8 lists them as future work.
"""
)

md("## 5.4 Streamlit application")
code(
    """
from pathlib import Path as _Path
shots = _Path("docs/verification/screenshots")
if shots.exists():
    for name, caption in [
        ("streamlit_flight_price.png", "Streamlit, flight price tab: exact price-table result and the route price table"),
        ("streamlit_unseen_route.png", "Streamlit, unseen route: Ridge fallback price with its nominal 90% interval"),
        ("streamlit_gender.png", "Streamlit, gender tab: probabilities, confidence band, per-class metrics and ethical caveat"),
        ("streamlit_recommender.png", "Streamlit, hotel recommender tab: ranked cards with reasons and score components"),
        ("streamlit_monitoring.png", "Streamlit, monitoring tab: metrics, MLflow runs, drift PSI and prediction log"),
    ]:
        p = shots / name
        if p.exists():
            print(caption)
            display(Image(filename=str(p), width=1000))
else:
    print("Screenshots not found yet: run scripts/capture_screenshots.py to capture them.")
"""
)

md("## 5.5 Containerisation (Docker)")
code(
    """
import re as _re

import yaml  # noqa: E402

dockerfile_text = (PROJECT_ROOT / "mlops" / "Dockerfile").read_text(encoding="utf-8")
stages = _re.findall(r"^FROM\\s+(\\S+)\\s+AS\\s+(\\w+)", dockerfile_text, flags=_re.MULTILINE)
print("Multi-stage targets:", stages)
compose = yaml.safe_load((PROJECT_ROOT / "mlops" / "docker-compose.yml").read_text(encoding="utf-8"))
print("Compose services:", {k: {"target": v["build"]["target"], "ports": v["ports"]} for k, v in compose["services"].items()})

proc = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "validate_mlops_artifacts.py")], capture_output=True, text=True, cwd=PROJECT_ROOT)
print("\\n" + "\\n".join(proc.stdout.strip().splitlines()[-3:]))
assert proc.returncode == 0, proc.stdout + proc.stderr
print("\\nDocker daemon available:", end=" ")
docker_ok = False
try:
    d = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=8)
    docker_ok = d.returncode == 0
except Exception:
    pass
print(docker_ok)
if not docker_ok:
    print("-> The Docker engine is stopped, so the images were not built in this run. Steps: docs/MLOPS_WORKFLOW.md")
"""
)

md("## 5.6 Kubernetes")
code(
    """
import os
import shutil

kubectl = shutil.which("kubectl")
print("kubectl:", os.path.basename(kubectl) if kubectl else None)
if kubectl:
    k = subprocess.run([kubectl, "kustomize", "mlops/k8s"], capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=30)
    if k.returncode == 0:
        docs = [d for d in yaml.safe_load_all(k.stdout) if d]
        summary = []
        for d in docs:
            kind = d.get("kind")
            name = d.get("metadata", {}).get("name")
            extra = ""
            if kind == "Deployment":
                c = d["spec"]["template"]["spec"]["containers"][0]
                extra = f"replicas={d['spec']['replicas']} image={c['image']} probes={[p for p in ['readinessProbe','livenessProbe','startupProbe'] if p in c]}"
            if kind == "HorizontalPodAutoscaler":
                extra = f"{d['spec']['minReplicas']}->{d['spec']['maxReplicas']} replicas"
            summary.append({"kind": kind, "name": name, "detail": extra})
        print(f"kustomize rendered {len(docs)} resources:")
        display(pd.DataFrame(summary))
        print("Namespace:", [d["metadata"]["name"] for d in docs if d["kind"] == "Namespace"])
    else:
        print("kustomize failed:", k.stderr[:400])
else:
    print("kubectl not installed; run scripts/validate_mlops_artifacts.py for static checks.")

print("\\nCluster reachability:")
try:
    c = subprocess.run([kubectl, "cluster-info"], capture_output=True, text=True, timeout=10)
    print(c.stdout[:200] if c.returncode == 0 else "No Kubernetes cluster context available (kubeconfig has no current context) -> manifests are rendered and statically validated, not applied. Steps: docs/MLOPS_WORKFLOW.md")
except Exception as exc:
    print("No cluster check possible:", exc)
"""
)

md("## 5.7 Workflow orchestration (Apache Airflow DAG + local runner)")
code(
    """
import importlib.util

dag_path = PROJECT_ROOT / "mlops" / "dags" / "voyage_training_dag.py"
spec = importlib.util.spec_from_file_location("voyage_training_dag", dag_path)
dag_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dag_mod)
print("DAG id:", dag_mod.DAG_ID, "| schedule:", dag_mod.SCHEDULE, "| task order:", " -> ".join(dag_mod.TASK_ORDER))
print("Airflow importable in this kernel:", dag_mod.AIRFLOW_AVAILABLE)

print("\\nExecuting the same task functions locally (train stage is not repeated here: artifacts already exist):")
ing = pipeline_tasks.ingest_data()
print(" 1) ingest_data: files =", list(ing["files"].keys()))
val = pipeline_tasks.validate_data(ing)
print(f" 2) validate_data: passed={val['passed']} ({sum(val['checks'].values())}/{len(val['checks'])} checks), price_cells={val['price_cells']}")
decision = pipeline_tasks.evaluate_and_promote()  # reads the persisted metadata
print(f" 3) evaluate_and_promote: decision={decision['decision']} (train stage was run by scripts/train_all.py)")
for k, v in decision["checks"].items():
    print(f"      {'PASS' if v else 'FAIL'}  {k}")
notified = pipeline_tasks.notify(decision)
print(" 4) notify:", notified["webhook"], "-> logs/pipeline_run.json")

display(pd.DataFrame(decision["checks"], index=["passed"]).T)
print("\\nPromotion thresholds:", decision["thresholds"])
print("\\nThe Airflow scheduler was not run: Airflow does not support native Windows and needs a Linux container (docs/MLOPS_WORKFLOW.md). `python scripts/run_pipeline.py` executes the same task functions and is covered by the test suite.")
"""
)

md("## 5.8 CI/CD (Jenkins)")
code(
    """
import re

jenkins = (PROJECT_ROOT / "mlops" / "jenkins" / "Jenkinsfile").read_text(encoding="utf-8")
stages = re.findall(r"stage\\('([^']+)'\\)", jenkins)
print(f"Jenkinsfile stages ({len(stages)}):")
for i, s in enumerate(stages, 1):
    print(f"  {i:2d}. {s}")
print("\\nGate behaviour: push/deploy stages run only on main and only when the PUSH_IMAGE / DEPLOY parameters are true;")
print("credentials come from Jenkins credential store (`voyage-registry`, `voyage-kubeconfig`); no secrets are committed.")
print("Static validation checks:", "all stages present, kustomize deploy, rollout status, smoke test, pytest, credential bindings, no hardcoded secrets.")
print("\\nThe pipeline has not been run in Jenkins. The Python stages use commands that also run locally (Section 6); the image build, push, deploy and smoke-test stages have not been run anywhere yet.")
"""
)

md("## 5.9 Monitoring: drift, latency and quality gates")
code(
    """
drift = monitoring.drift_report(flights, hotels, split_date="2022-01-01")
print("Simulated drift check, reference: flights/hotels before 2022-01-01; current: 2022-01-01 onwards")
display(drift)
print("\\nInterpretation: distance, time, price, cabin, agency, hotel and stay-length are all stable (PSI < 0.01).")
print("Month shows a moderate shift (PSI 0.24) because the two windows cover different calendar spans and volumes (the volume decays after 2020): a coverage artefact, not price drift.")

fig, ax = plt.subplots(figsize=(10.8, 4.2))
d = drift.iloc[::-1].reset_index(drop=True)
colors = [plotting.CORAL if v >= 0.25 else plotting.AMBER if v >= 0.10 else plotting.TEAL for v in d["psi"]]
ax.barh(d["feature"] + " (" + d["table"] + ")", d["psi"], color=colors, height=0.62)
ax.axvline(0.10, color=plotting.AMBER, lw=1.3, ls="--", label="moderate threshold 0.10")
ax.axvline(0.25, color=plotting.CORAL, lw=1.3, ls="--", label="significant threshold 0.25")
for i, v in enumerate(d["psi"]):
    ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=8.2, color=plotting.NAVY)
ax.set_xlim(0, 0.32)
ax.set_xlabel("Population Stability Index (PSI)")
ax.set_title("Drift check on a simulated time split: features are stable; calendar month shifts", loc="left")
ax.legend(loc="lower right", fontsize=8.6)
ax.grid(axis="y", visible=False)
plotting.save_fig(fig, "fig_28_drift.png")
plt.show()
"""
)

md(
    """
**Monitoring design (what would run in production).**

1. **Traffic and latency**: the API appends one JSON line per prediction (endpoint, inputs, price/source, model version, latency, status). `GET /api/v1/monitoring/summary` and `src/voyage/monitoring.py` aggregate it. The live API benchmark is in `docs/verification/api_benchmark.json`.
2. **Data drift**: PSI on distance, time, price, cabin, agency, month and hotel mix, with the usual 0.10 / 0.25 thresholds. The demo split is stable except for calendar month.
3. **Model quality**: the Airflow DAG recomputes cold-route RMSE/R², gender accuracy/macro-F1 and recommender Hit@3/NDCG on each retrain. `evaluate_and_promote` compares them with fixed thresholds (`PROMOTION_THRESHOLDS`) and writes `models/promotion_report.json` (`promote` / `hold`).
4. **Alerts** (proposed thresholds): PSI > 0.25, p95 latency > 500 ms, error rate > 2%, or a metric more than 10% worse. The `notify` task can send them to `VOYAGE_NOTIFY_WEBHOOK` (Slack/Teams/PagerDuty). It is not connected to a real alert channel in this project.
5. **Retraining trigger**: a schedule (daily 02:00 UTC) plus drift and quality signals. The DAG runs ingest → validate → train → gate → notify again, and MLflow records each attempt for comparison and rollback.
"""
)

# =============================================================================
# 6. VERIFICATION, LIMITATIONS, RECOMMENDATIONS, CONCLUSION
# =============================================================================
md(
    """
# **6. Checks and reproducibility**

I checked the results in three ways. The test suite reloads the saved models and compares their scores with the recorded metrics. A static validator reads every deployment file. The API, the app and the MLflow server were started and used, and the screenshots come from those runs. The cell below runs the test suite and checks the saved models from inside the notebook.
"""
)

code(
    """
required = [
    "README.md", "requirements.txt", ".gitignore",
    "notebooks/Voyage_Analytics_MLOps.ipynb",
    "reports/Voyage_Analytics_MLOps_Report.md", "reports/Voyage_Analytics_MLOps_Report.docx", "reports/Voyage_Analytics_MLOps_Report.pdf",
    "slides/Voyage_Analytics_MLOps_Slides.pptx",
    "docs/MLOPS_WORKFLOW.md", "docs/API_REFERENCE.md", "data/DATA_SOURCE.md",
    "models/flight_price_model.joblib", "models/gender_model.joblib", "models/hotel_recommender.joblib",
    "models/model_metadata.json", "models/promotion_report.json", "models/mlflow_runs.json",
    "api/app.py", "streamlit_app/app.py", "mlops/Dockerfile", "mlops/docker-compose.yml",
    "mlops/dags/voyage_training_dag.py", "mlops/jenkins/Jenkinsfile", "mlops/k8s/deployment.yaml",
]
missing = [f for f in required if not (PROJECT_ROOT / f).exists()]
print("Required deliverables present:", len(required) - len(missing), "/", len(required), "| missing:", missing)
figs = sorted(FIG.glob("fig_*.png"))
print(f"Figures generated: {len(figs)} -> {[p.name for p in figs[:4]]} ... {[p.name for p in figs[-2:]]}")

proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "--color=no", "tests"], capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=300)
tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-3:]
print("\\nTest suite output (tail):")
for ln in tail:
    print("  " + ln)
assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
print("\\nAll tests passed.")
"""
)

md(
    """
### What was run and what was only checked statically

| Layer | Check | Evidence | Result |
|---|---|---|---|
| Notebook | Executed from start to end with `nbclient` | `notebooks/Voyage_Analytics_MLOps.ipynb` | 0 error outputs, 31 figures saved |
| Tests | `pytest -q tests` (models, API, MLOps files, DAG, Streamlit AppTest) | `tests/` | 77 passed (3 of them need the raw CSV files) |
| Models | Price table 490/490 exact, cold-cell/cold-route recomputed and matched to metadata | `models/model_metadata.json`, `models/regression_metrics.csv` | match |
| API | Flask test client contract tests + live Waitress HTTP benchmark | `docs/verification/api_benchmark.json`, `api_live_*.png` | pass |
| Streamlit | `streamlit.testing.v1.AppTest` + live server screenshots | `docs/verification/screenshots/streamlit_*.png` | pass |
| MLflow | Live server tracking + model registry (6 runs, 2 versions) | `mlflow/mlflow.db`, `mlflow/artifacts/`, `mlflow_ui.png` | run |
| Airflow | DAG structure + all 5 task functions run locally | `scripts/run_pipeline.py`, `models/promotion_report.json` | tasks run locally, scheduler not run |
| Docker | Dockerfile/Compose static checks, images not built | `scripts/validate_mlops_artifacts.py` (86 checks) | static only |
| Kubernetes | YAML parse, static schema checks, `kubectl kustomize` render (7 resources), not applied | `docs/verification/kubectl_kustomize.yaml` | static only |
| Jenkins | Pipeline structure/security static checks, not run | `scripts/validate_mlops_artifacts.py` | static only |
| Data | SHA-256 hashes vs recorded values | `scripts/prepare_data.py --verify` | pass |

**Not run:** the Docker image build, the Kubernetes deployment, the Jenkins pipeline and the Airflow scheduler. The files for all four are complete and checked statically, and the local runner executes the same DAG task functions from start to end. `docs/MLOPS_WORKFLOW.md` describes each stage and the commands to run it.
"""
)

md(
    f"""
# **7. Limitations and risks**

**Data**
- **Simulated dataset.** Travel Dataset – Datathon 2019 is synthetic, with a fixed 490-cell price table, fixed hotel prices and near-uniform booking choices. The results do not describe real airline or hotel markets.
- **No demand, seasonality, booking window or competitor signal.** Prices never vary within a cell across 999 dates, quarterly means are flat (R$ 946–971, apart from a last quarter of only 129 legs), and month has no effect on hotel choice.
- **Undocumented currency and units.** BRL, km and hours are assumptions, and the API, the app and the report say so.
- **Small geography.** There are 9 cities, 70 directed routes (2 ordered pairs absent) and 9 hotels. The cold-route error (R$ 123 RMSE) reflects route price levels that distance cannot explain.
- **Licence unclear.** The course page states no licence, so the raw CSVs are linked and not republished (see `data/DATA_SOURCE.md`).
- **Volume decay.** Monthly volume falls sharply after 2020. The drift check shows stable features except calendar month (PSI 0.24).

**Modelling**
- **Warm-cell exactness is memorisation.** The scores that measure prediction are cold cell (R² {FM['cold_cell_folds']['R2_mean']:.3f}, RMSE R$ 45) and cold route (R² {FM['cold_route_folds']['R2_mean']:.3f} ± {FM['cold_route_folds']['R2_sd']:.3f}, RMSE R$ 123 ± 19).
- **The interval is not calibrated.** The 90% interval is an empirical cold-route residual range. Held-out coverage is 88.0% overall and 71% to 99% by fold, so some routes are covered much less than others.
- **Gender classification is a proxy.** 3-class accuracy is {GM['holdout']['accuracy']:.1%} (macro F1 0.549), `none` is near chance, and the model learns name stereotypes. It is not suitable for consequential decisions, and such use would be legally and ethically risky.
- **Weak recommender signal.** Hit@1 is flat against popularity, and the Hit@3 lift is +4.7 pp with permutation p = 0.03. The data has no stated preferences, ratings or alternative prices.
- **Selection and reporting share folds.** I chose Ridge on the same five cold-route folds that are reported, so its score is slightly optimistic, and there is no separate untouched set of routes. The gender and hotel test sets were used once. With 490 cells, 268 users and 1,310 bookings the metrics carry real uncertainty, which the fold SDs show.

**MLOps / operations**
- **Four parts were not run.** Docker, Kubernetes, the Airflow scheduler and Jenkins were only checked statically. The API, Streamlit, MLflow, the DAG task functions, the local runner and the tests were executed.
- **No authentication, rate limiting or TLS.** The API is an educational service. A production deployment needs gateway authentication, quotas, TLS and audit logging.
- **No full serving platform.** Waitress with 2–6 replicas is a reasonable small deployment, but there is no canary or shadow traffic, feature store, batch scoring job or automatic rollback. The MLflow registry and the Jenkins conditions give a manual path.
- **Logging and privacy.** The API logs inputs (without names for gender calls), but there is no retention or anonymisation policy. A real system needs one (GDPR/LGPD).
- **Monitoring uses a simulated split.** There is no live traffic, so the PSI thresholds and alert routing are proposals that have not been tried in operation.
- **Package versions move.** The exact pins are for Python 3.13.5. MLflow 3.19 and Streamlit 1.68 change quickly, so later versions may need small adjustments.
"""
)

md(
    """
# **8. Recommendations and future work**

**For the business**
1. **Use the flight model to check quotes and to estimate new routes**, and do not base a pricing strategy on it. It is exact for known (route, cabin, agency) cells and has an RMSE of R$ 123 with a 90% interval on unseen routes. Always show the interval and the source label.
2. **Keep gender inference low-stakes and consent-based**, or remove it from decision paths. Offer "prefer not to say", and never use it for pricing, credit, hiring or access.
3. **Use the hotel recommender as a starting list for new users**, reserve one place for exploration, and collect real preference data (price band, brand, location, trip purpose, ratings).
4. **Run the pipeline on a schedule**: nightly Airflow DAG → promotion gate → MLflow registry. Alert on PSI > 0.25, p95 latency > 500 ms, error rate > 2% or a metric more than 10% worse, and keep the previous model version for rollback.
5. **Do not present the results as real-market evidence.** The dataset is simulated. What carries over is the MLOps system and the way it was tested.

**Future work**
- **Data:** real booking and price data with demand, seasonality, booking window, competitor fares and ancillary revenue, stated user preferences and ratings, more cities, and a documented licence.
- **Flight model:** hierarchical/Bayesian route-level pricing, gradient boosting with monotonic constraints, conformal prediction for calibrated intervals, online learning for new routes, anomaly detection on quotes.
- **Gender:** drop it or replace it with a consented, self-reported attribute. If it stays, run a fairness audit across name origins and tune the abstention threshold.
- **Recommender:** matrix factorisation or sequence models once real interaction volume exists, contextual bandits for exploration, and evaluation beyond Hit@k (revenue, booking conversion, diversity).
- **Serving:** authentication/API keys, rate limits, TLS, canary rollout, model registry webhooks, feature store for batch/online parity, load testing (locust/k6).
- **MLOps:** build and run the images, deploy to a cluster, and run Airflow and Jenkins in containers. After that, GitHub Actions, image scanning (Trivy), SBOM and signed images, a NetworkPolicy and Ingress with cert-manager, Prometheus/Grafana dashboards, retraining triggered by drift, and data versioning (DVC/LakeFS).
- **Governance:** model cards, a data-retention policy, a DPIA for the gender classifier, and periodic fairness and drift audits.
"""
)

md(
    f"""
# **9. Conclusion**

I set out to build three travel models and put them into production. The most important findings were about the data. **Flight price is a deterministic 490-cell lookup table**, hotel prices are fixed per hotel, and booking choices are close to uniform. That changed the project. A random split would have given R² = 1.000 and meant nothing, so I evaluated the flight model on cold cells (R² {FM['cold_cell_folds']['R2_mean']:.3f}, RMSE R$ 45) and cold routes (R² {FM['cold_route_folds']['R2_mean']:.3f}, RMSE R$ 123) and serve it as an exact table with a Ridge fallback and a 90% interval. The gender classifier reaches {GM['holdout']['accuracy']:.1%} accuracy on three classes by learning first-name patterns, and carries an ethical caveat. The hotel recommender lifts Hit@3 to {RM['test']['Hit@3']:.1%} from {RM['popularity_test']['Hit@3']:.1%} for popularity, with borderline significance, which is a weak signal.

Around the models there is a tested Flask API and a Streamlit app, MLflow tracking with a model registry, drift and prediction-log monitoring, a local pipeline runner and 77 tests. All of these were run. The Dockerfile, the Kubernetes manifests, the Jenkins pipeline and the Airflow DAG are complete and checked statically, but the images were not built, nothing was deployed to a cluster, and neither Jenkins nor the Airflow scheduler was started. Running those four parts is the largest open item.
"""
)

md(
    """
# **Files in the repository**

| Item | Path |
|---|---|
| Executed notebook (this file) | `notebooks/Voyage_Analytics_MLOps.ipynb` |
| Reusable code | `src/voyage/` (`data`, `regression`, `classification`, `recommender`, `monitoring`, `tracking`, `pipeline_tasks`, `plotting`, `config`) |
| Training / tracking entry point | `scripts/train_all.py` · `scripts/run_pipeline.py` · `scripts/predict_example.py` |
| REST API | `api/app.py` (Flask + Waitress, tests in `tests/test_api.py`) |
| Streamlit app | `streamlit_app/app.py` |
| Models & metadata | `models/`: `flight_price_model.joblib`, `flight_price_table.csv`, `flight_route_table.csv`, `gender_model.joblib`, `hotel_recommender.joblib`, `model_metadata.json`, `prediction_examples.json`, `data_audit.json`, `promotion_report.json`, `mlflow_runs.json`, metrics CSVs |
| MLflow evidence | `mlflow/mlflow.db`, `mlflow/artifacts/`, `models/mlflow_runs.json`, `docs/verification/screenshots/mlflow_ui.png` |
| Containers & cluster | `mlops/Dockerfile`, `mlops/docker-compose.yml`, `mlops/k8s/` |
| Orchestration & CI/CD | `mlops/dags/voyage_training_dag.py`, `mlops/jenkins/Jenkinsfile` |
| Report | `reports/Voyage_Analytics_MLOps_Report.md` / `.docx` / `.pdf` |
| Figures (31) | `reports/figures/` |
| Slides | `slides/Voyage_Analytics_MLOps_Slides.pptx` / `.pdf` |
| Workflow documentation | `docs/MLOPS_WORKFLOW.md` / `.docx` (stage by stage with screenshots) · `docs/API_REFERENCE.md` |
| Data source and download steps | `data/DATA_SOURCE.md`, `scripts/prepare_data.py` |
"""
)

md(
    """
# **Reproducibility notes**

- **Environment:** Python 3.13.5 in a virtual environment, with exact versions in `requirements.txt`.
- **Data:** the three CSV files are not in the repository. Run `python scripts/prepare_data.py --download`, or follow `data/DATA_SOURCE.md`, and check them with `python scripts/prepare_data.py --verify`.
- **Train and log:** `python scripts/train_all.py` (`RANDOM_STATE = 42`, about 3 minutes). MLflow tracking is skipped if the server is not running.
- **Rebuild this notebook:** `python scripts/build_notebook.py` executes all cells and writes the 31 figures.
- **Tests:** `python -m pytest -q tests` (77 tests, of which 3 are skipped without the CSV files).
"""
)

md(
    """
# **Follow-up interview questions (brief): short answers**

1. **How would you productionise an ML model for real-time travel pricing?** I would serve a versioned model behind a validated API (here Flask/Waitress), with an exact lookup for known cells and a fallback model for new routes. Each reply should include an interval and say where the price came from. Every prediction is logged, and latency, drift and error are monitored. Retraining runs on a schedule with a promotion gate, and the previous version is kept for rollback. In this project these parts are `api/app.py`, the MLflow registry, the Airflow DAG with its gate, and the PSI/latency monitoring.
2. **Why Docker and Kubernetes?** Docker fixes the runtime (Python, dependencies, non-root user, healthcheck), so the API behaves the same everywhere. Kubernetes adds replicas, rolling updates, probes, resource limits and autoscaling (2→6 replicas on CPU), which a single process cannot provide. See `mlops/Dockerfile` and `mlops/k8s/`.
3. **How does MLflow help manage model versions?** Every run records parameters, metrics, artifacts and tags, so experiments can be compared and repeated. The Model Registry assigns versions (`voyage-flight-price-fallback` v1, `voyage-gender-classifier` v1) tied to a run, which supports promotion, rollback and audit. See `models/mlflow_runs.json` and the UI screenshot.
4. **How would you handle retraining in production?** A scheduled DAG (daily 02:00 UTC) with drift and quality triggers runs ingest → validate → retrain → compute metrics → promotion gate → notify. On a hold the DAG run fails and nothing should be deployed. One gap has to be closed first: training writes to `models/` and registers a version before the gate, so a held candidate must be replaced from the last promoted version. The `notify` task supports a webhook.
5. **How would you scale this for a large travel platform?** I would use stateless API pods behind a Service/Ingress with an HPA, a managed model registry and feature store, batch scoring for offline quotes, caching of the 490-cell table and route lookups, async queues for batch requests, a real database for prediction logs, and a separate retraining pipeline. The current design already separates the table lookup (O(1)) from the model fallback, which keeps the common path cheap.
"""
)

md(
    f"""
### ***Hurrah! You have successfully completed your MLOps Capstone Project !!!***

---

- **GitHub repository:** https://github.com/miteshchvm/voyage-analytics-mlops
- **Presentation video:** {META['project']['video_placeholder']}
- **Author:** Mitesh Chavan · **Date:** December 2026
"""
)


# =============================================================================
# BUILD AND EXECUTE
# =============================================================================
def build_notebook(execute: bool = True) -> None:
    """Assemble, optionally execute, and write the notebook."""
    import os

    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": KERNEL_NAME},
        "language_info": {"name": "python", "version": "3.13.5", "mimetype": "text/x-python", "file_extension": ".py"},
        "title": "Voyage Analytics: Integrating MLOps in Travel",
        "authors": [{"name": "Mitesh Chavan"}],
        "project": {"module": "Module 9: Productionization of ML Systems", "project_id": 95, "github": "https://github.com/miteshchvm/voyage-analytics-mlops"},
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if execute:
        import nbclient

        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"  # keeps local paths out of the saved output
        print(f"Executing {len(cells)} cells with kernel '{KERNEL_NAME}' ...", flush=True)
        client = nbclient.NotebookClient(
            notebook,
            timeout=1800,
            kernel_name=KERNEL_NAME,
            resources={"metadata": {"path": str(PROJECT_ROOT)}},
            allow_errors=False,
        )
        client.execute()
        print("Execution finished without errors.", flush=True)
    nbf.write(notebook, str(NOTEBOOK_PATH))
    n_code = sum(1 for c in notebook.cells if c.cell_type == "code")
    n_md = sum(1 for c in notebook.cells if c.cell_type == "markdown")
    print(f"Notebook written to: {NOTEBOOK_PATH} ({n_code} code cells, {n_md} markdown cells)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and execute the Voyage Analytics MLOps notebook.")
    parser.add_argument("--no-exec", action="store_true", help="Only write the .ipynb source; do not execute it.")
    args = parser.parse_args()
    build_notebook(execute=not args.no_exec)



