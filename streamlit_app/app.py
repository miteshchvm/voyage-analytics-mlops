"""Voyage Analytics: Streamlit control room for the MLOps capstone.

Run locally:
    streamlit run streamlit_app/app.py --server.port 8501

The app loads the fitted artifacts from ``models/`` and the EDA/audit outputs; it
does not need the Flask API or MLflow server to be running.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from voyage import classification, config, recommender, regression  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"

st.set_page_config(
    page_title="Voyage Analytics: MLOps Control Room",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- light custom styling --------------------------------------------------
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1300px; }
      .va-hero { background: linear-gradient(120deg, #12324A 0%, #1B8A9B 100%); color: #fff;
                 padding: 1.35rem 1.6rem; border-radius: 14px; margin-bottom: 1.0rem; }
      .va-hero h1 { color: #fff; font-size: 1.85rem; margin: 0 0 .25rem 0; letter-spacing: -.01em; }
      .va-hero p { color: #D8EEF2; margin: 0; font-size: .98rem; }
      .va-card { background: #F7F3EA; border: 1px solid #E7DFCF; border-radius: 12px; padding: 1rem 1.15rem; }
      .va-price { font-size: 2.3rem; font-weight: 800; color: #12324A; line-height: 1.1; }
      .va-chip { display: inline-block; padding: .18rem .6rem; border-radius: 999px; font-size: .78rem;
                 font-weight: 700; letter-spacing: .02em; }
      .va-chip-exact { background: #E4F1F2; color: #12616C; }
      .va-chip-fallback { background: #FDF2DF; color: #8A5A0B; }
      .va-muted { color: #6B7785; font-size: .88rem; }
      .va-rec { border: 1px solid #E3E8ED; border-radius: 12px; padding: .85rem 1rem; margin-bottom: .55rem; background: #FFFFFF; }
      .va-rec b { color: #12324A; }
      .va-caveat { background: #FDF2DF; border-left: 4px solid #F0A63A; padding: .7rem .9rem; border-radius: 6px; font-size: .9rem; color: #5A4A20; }
      div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E3E8ED; border-radius: 12px; padding: .65rem .85rem; }
      div[data-testid="stMetricValue"] { color: #12324A; }
      .stTabs [data-baseweb="tab-list"] { gap: .35rem; }
      .stTabs [data-baseweb="tab"] { background: #F2F5F7; border-radius: 8px 8px 0 0; padding: .45rem .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---- cached loaders --------------------------------------------------------
@st.cache_resource
def load_models():
    flight = joblib.load(MODELS_DIR / "flight_price_model.joblib")
    gender = joblib.load(MODELS_DIR / "gender_model.joblib")
    rec = joblib.load(MODELS_DIR / "hotel_recommender.joblib")
    return flight, gender, rec


@st.cache_data
def load_metadata() -> dict:
    path = MODELS_DIR / "model_metadata.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    path = MODELS_DIR / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def chip(source: str) -> str:
    if source == "price_table":
        return '<span class="va-chip va-chip-exact">EXACT PRICE TABLE</span>'
    return '<span class="va-chip va-chip-fallback">MODEL FALLBACK</span>'


# ---- guard: artifacts present ---------------------------------------------
missing = [f for f in ["flight_price_model.joblib", "gender_model.joblib", "hotel_recommender.joblib", "model_metadata.json"] if not (MODELS_DIR / f).exists()]
if missing:
    st.error(
        "Model artifacts are missing: " + ", ".join(missing) + ". Run `python scripts/train_all.py` from the project root, then reload this page."
    )
    st.stop()

flight_model, gender_model, rec_model = load_models()
meta = load_metadata()
price_table = load_table("flight_price_table.csv")
route_table = load_table("flight_route_table.csv")
drift = load_table("drift_report.csv")
mlflow_runs = load_table("mlflow_runs.csv")

# ---- hero ------------------------------------------------------------------
st.markdown(
    f"""
    <div class="va-hero">
      <h1>✈️ Voyage Analytics: MLOps Control Room</h1>
      <p>{config.PROJECT_TITLE} · {config.MODULE} · {config.AUTHOR} · {config.DATE} · model v{config.MODEL_VERSION}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Voyage Analytics")
    st.caption("Module 9 capstone · Productionization of ML Systems")
    st.markdown(f"**Author:** {config.AUTHOR}  \n**Date:** {config.DATE}")
    st.markdown(f"**Model version:** `{config.MODEL_VERSION}`")
    st.divider()
    st.markdown("**Data snapshot**")
    st.markdown(
        f"- Users: **1,340**\n- Flight legs: **271,888** (490 price cells)\n- Hotel bookings: **40,552**\n- Hotels: **9** across 9 places"
    )
    st.divider()
    st.markdown("**This app**")
    st.caption(
        "Runs entirely on the saved models: price table + Ridge fallback for flights, a name-based gender classifier, "
        "and a hybrid hotel ranker. The Flask API exposes the same models over HTTP."
    )
    st.markdown(f"[GitHub repository]({config.GITHUB_URL})")
    st.caption("Educational capstone on a simulated travel dataset. See the About tab for limits and caveats.")

# ---- model metrics strip ---------------------------------------------------
fm = meta.get("flight_price", {}).get("metrics", {})
gm = meta.get("gender_classification", {}).get("metrics", {})
rm = meta.get("hotel_recommendation", {}).get("metrics", {})
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Flight cold-route RMSE", f"R$ {fm.get('cold_route_folds', {}).get('RMSE_mean', float('nan')):.0f}" if fm else "n/a", help="5-fold GroupKFold by route; unseen routes. R$ = BRL assumed.")
c2.metric("Flight cold-route R²", f"{fm.get('cold_route_folds', {}).get('R2_mean', float('nan')):.3f}" if fm else "n/a", help="Mean ± sd across 5 route folds.")
c3.metric("Gender holdout accuracy", f"{gm.get('holdout', {}).get('accuracy', float('nan')):.1%}" if gm else "n/a", help="3-class; majority baseline 33.6%.")
c4.metric("Recommender Hit@3", f"{rm.get('test', {}).get('Hit@3', float('nan')):.1%}" if rm else "n/a", help="Test holdout (last booking per user); popularity 35.2%.")
warm_exact = meta.get("flight_price", {}).get("warm_table_check", {}).get("exact_match_pct")
c5.metric("Warm-cell exactness", f"{warm_exact:.0f}%" if warm_exact is not None else "n/a", help="490/490 cells reproduced exactly by the price table.")

tabs = st.tabs(["✈️ Flight price", "🧑 Gender classifier", "🏨 Hotel recommender", "📈 Monitoring & tracking", "ℹ️ About & limits"])

# ============================================================================
# TAB 1: FLIGHT PRICE
# ============================================================================
with tabs[0]:
    st.markdown("#### Price a flight")
    st.caption(
        "The dataset's price is constant within each (route, cabin, agency) cell: 490 cells in total. Known cells are served "
        "from the exact price table; unseen cells on known routes, or unseen routes with distance and time supplied, use the "
        "log-price Ridge fallback with a 90% empirical interval."
    )
    left, right = st.columns([1.05, 1.0], gap="large")
    cities = flight_model.known_cities
    types = flight_model.known_flight_types
    agencies = flight_model.known_agencies
    existing_routes = set(zip(route_table["from_city"], route_table["to_city"]))
    missing_routes = [(a, b) for a in cities for b in cities if a != b and (a, b) not in existing_routes]

    with left:
        c1, c2 = st.columns(2)
        origin = c1.selectbox("From", cities, index=cities.index("Recife (PE)") if "Recife (PE)" in cities else 0, key="fp_from")
        dest_options = [c for c in cities if c != origin]
        dest = c2.selectbox("To", dest_options, index=dest_options.index("Florianopolis (SC)") if "Florianopolis (SC)" in dest_options else 0, key="fp_to")
        c3, c4 = st.columns(2)
        ftype = c3.selectbox("Cabin", types, index=types.index("firstClass") if "firstClass" in types else 0, key="fp_type")
        agency = c4.selectbox("Agency", agencies, index=agencies.index("FlyingDrops") if "FlyingDrops" in agencies else 0, key="fp_agency")

        route_known = (origin, dest) in existing_routes
        cell_known = (origin, dest, ftype, agency) in set(
            zip(price_table["from_city"], price_table["to_city"], price_table["flight_type"], price_table["agency"])
        )
        distance = time_h = None
        if not route_known:
            st.info(f"No historical route for **{origin} → {dest}**. Supply distance and time to exercise the cold-route fallback.")
            c5, c6 = st.columns(2)
            distance = c5.number_input("Distance (km)", min_value=50.0, max_value=5000.0, value=620.0, step=10.0, help="Unit assumed: km (dataset does not document units).")
            time_h = c6.number_input("Time (hours)", min_value=0.2, max_value=20.0, value=1.61, step=0.05)
        else:
            roww = route_table[(route_table["from_city"] == origin) & (route_table["to_city"] == dest)].iloc[0]
            st.caption(f"Route in price table: {roww['distance']:.2f} km · {roww['time']:.2f} h · {int(roww['n_cells'])} cells · {int(roww['n_legs']):,} legs")

        predict_clicked = st.button("Predict flight price", type="primary", key="fp_predict")
        if cell_known:
            st.caption("This (route, cabin, agency) combination exists in the price table → exact lookup.")
        else:
            st.caption("This combination is not in the price table → the Ridge fallback will be used.")

        # quick presets
        with st.expander("Presets: known cell · unseen cell on a known route · unseen route"):
            st.markdown(
                f"- **Known cell:** Recife (PE) → Florianopolis (SC), firstClass, FlyingDrops\n"
                f"- **Unseen cell, known route:** Recife (PE) → Florianopolis (SC), economic, FlyingDrops (FlyingDrops only flies firstClass)\n"
                f"- **Unseen route:** {missing_routes[0][0]} → {missing_routes[0][1]} with distance 620 km, time 1.61 h"
                if missing_routes
                else "- **Known cell:** Recife (PE) → Florianopolis (SC), firstClass, FlyingDrops"
            )

    with right:
        # always compute a prediction so the panel is never empty (button re-runs)
        try:
            pred = flight_model.predict_one(origin, dest, ftype, agency, distance=distance, time=time_h)
            interval_html = ""
            if pred["interval"]:
                interval_html = (
                    f'<div class="va-muted" style="margin-top:.35rem">90% empirical interval: '
                    f'<b>R$ {pred["interval"]["low"]:,.2f} – R$ {pred["interval"]["high"]:,.2f}</b> '
                    f'(cold-route out-of-fold residuals)</div>'
                )
            st.markdown(
                f"""
                <div class="va-card">
                  <div class="va-muted">{pred['route']} · {pred['flightType']} · {pred['agency']}</div>
                  <div style="display:flex;align-items:baseline;gap:.6rem;margin:.25rem 0 .1rem 0">
                    <span class="va-price">R$ {pred['price']:,.2f}</span>
                    {chip(pred['price_source'])}
                  </div>
                  <div class="va-muted">distance {pred['distance']:.2f} {pred['distance_unit']} · time {pred['time']:.2f} {pred['time_unit']} · currency BRL assumed</div>
                  {interval_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
            if predict_clicked:
                st.toast(f"Predicted R$ {pred['price']:,.2f} ({pred['price_source']})")
        except regression.PriceInputError as exc:
            st.error(exc.message)

        # context: price of every cell on this route
        route_cells = price_table[(price_table["from_city"] == origin) & (price_table["to_city"] == dest)]
        if not route_cells.empty:
            st.markdown("**Price table for this route**")
            st.dataframe(
                route_cells[["flight_type", "agency", "price", "distance", "time", "n_legs"]].rename(
                    columns={"flight_type": "cabin", "agency": "agency", "price": "price (BRL)", "distance": "distance", "time": "time", "n_legs": "legs"}
                ),
                hide_index=True,
                width="stretch",
                height=245,
            )
            if len(route_cells) > 1:
                st.bar_chart(route_cells.set_index(route_cells["flight_type"] + " · " + route_cells["agency"])["price"], height=210)
        else:
            st.caption("No price-table rows for an unseen route; the fallback uses distance, time, city and cabin/agency effects.")

    with st.expander("How the flight model works and where it fails"):
        st.markdown(
            """
            - **Target:** `log(price)`, exponentiated back to price units. Features: route, origin city, destination city, cabin, agency, log distance, log time.
            - **Selected model:** Ridge (`alpha = 1.0`); best cold-cell (R² 0.984, RMSE ≈ 45) and best cold-route (R² 0.869 ± 0.046, RMSE ≈ 123 ± 19) among Ridge, HistGradientBoosting, Random Forest and Gradient Boosting.
            - **Warm cells:** the 490-cell price table reproduces every observed cell exactly (max abs error 0.00).
            - **Dates do not matter in this dataset:** within-cell price variation is zero across 2019-09-26 → 2023-07-24, so a `date` field is accepted but unused.
            - **Limits:** the dataset is simulated; there is no demand, seasonality, booking-window or competitor signal. The cold-route RMSE (~R$ 123) is the error to expect for unseen routes, and the 90% interval is empirical, not guaranteed.
            """
        )

# ============================================================================
# TAB 2: GENDER CLASSIFIER
# ============================================================================
with tabs[1]:
    st.markdown("#### Recorded-gender classifier")
    st.markdown(
        '<div class="va-caveat"><b>Read this first.</b> The model predicts the <i>recorded</i> label (female / male / none) '
        "from a first name, company and age. It is a name-based statistical proxy, not a statement about gender identity, and "
        "it is not suitable for consequential decisions about people. `none` means undisclosed / not stated.</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    g1, g2 = st.columns([1.0, 1.05], gap="large")
    with g1:
        name = st.text_input("Name", value="Wilma Mcinnis", key="g_name", help="Only the first token is used by the model.")
        c1, c2 = st.columns(2)
        companies = gender_model.known_companies
        company = c1.selectbox("Company", companies, index=companies.index("4You") if "4You" in companies else 0, key="g_company")
        age = c2.number_input("Age", min_value=18, max_value=100, value=48, step=1, key="g_age")
        st.button("Predict recorded gender", type="primary", key="g_predict")
        st.caption(
            f"Holdout accuracy **{gm.get('holdout', {}).get('accuracy', 0):.1%}** (macro F1 {gm.get('holdout', {}).get('macro_f1', 0):.3f}) "
            f"vs majority baseline **{gm.get('majority_baseline', 0):.1%}**; 5-fold CV accuracy {gm.get('cv', {}).get('accuracy_mean', 0):.1%} ± {gm.get('cv', {}).get('accuracy_sd', 0):.1%}. "
            f"When `none` rows are excluded (binary male/female), holdout accuracy is {gm.get('binary', {}).get('accuracy', 0):.1%}."
        )
    with g2:
        try:
            gp = gender_model.predict(name, company, age)
            probs = pd.DataFrame({"class": list(gp["probabilities"].keys()), "probability": list(gp["probabilities"].values())}).set_index("class")
            st.markdown(
                f"""
                <div class="va-card">
                  <div class="va-muted">Predicted label</div>
                  <div class="va-price" style="font-size:1.9rem">{gp['label']} <span class="va-chip {'va-chip-exact' if gp['confidence'] >= 0.6 else 'va-chip-fallback'}">{gp['confidence_band'].upper()} CONFIDENCE {gp['confidence']:.0%}</span></div>
                  <div class="va-muted">Interpretation: <b>{gp['interpretation']}</b> · first name used: <code>{gp['first_name_used']}</code> · runner-up: {gp['runner_up']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Class probabilities**")
            st.bar_chart(probs, height=190)
        except classification.GenderInputError as exc:
            st.error(exc.message)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Holdout performance by class**")
        pc = load_table("gender_per_class.csv")
        if not pc.empty:
            st.dataframe(pc, hide_index=True, width="stretch")
    with c2:
        st.markdown("**Holdout confusion matrix**")
        conf = load_table("gender_confusion.csv")
        if not conf.empty:
            st.dataframe(conf.set_index(conf.columns[0]), width="stretch")

    with st.expander("Why accuracy is only ~56% (and what limits it)"):
        st.markdown(
            """
            - Company and age are almost independent of the label (χ² tests and crosstabs in the report); the only real signal is the first name.
            - Character n-grams on the first name + company + age lift holdout accuracy from **33.6%** (majority) to **56.0%**; `none` is the hardest class (F1 ≈ 0.35) because undisclosed users still have gendered-looking names.
            - Excluding `none`, binary male/female accuracy is **86.7%** (5-fold CV 88.9%), confirming the signal is the name.
            - The model learns name stereotypes from a simulated dataset. This is why it is only a low-stakes suggestion with a caveat, probabilities and a `none`/undisclosed outcome.
            """
        )

# ============================================================================
# TAB 3: HOTEL RECOMMENDER
# ============================================================================
with tabs[2]:
    st.markdown("#### Hotel recommendations")
    st.caption(
        "There are only 9 hotels (one per destination) and booking choices are close to uniform, so personalisation signal is weak. "
        "The ranker blends user history (50%), popularity (30%) and company prior (20%) with a company-eligibility mask; "
        "weights were selected on each user's second-to-last booking and evaluated once on their last booking."
    )
    r1, r2 = st.columns([0.85, 1.35], gap="large")
    all_users = sorted(rec_model._user_company.keys())
    places = sorted(rec_model.hotel_info["place"].unique().tolist())
    with r1:
        user_code = st.selectbox("User", all_users, index=0, key="rec_user", help=f"{len(all_users)} users with a company profile (of 1,340).")
        top_k = st.slider("Number of hotels", min_value=1, max_value=9, value=5, key="rec_topk")
        place_choice = st.selectbox("Restrict to destination", ["Any destination"] + places, index=0, key="rec_place")
        place_filter = None if place_choice == "Any destination" else place_choice
        st.button("Recommend hotels", type="primary", key="rec_predict")
        company = rec_model._user_company.get(user_code, "-")
        st.markdown(f"**User {user_code}** · company: `{company}` · {len(rec_model.user_history(user_code))} previous hotel(s)")
        hist = rec_model.user_history(user_code)
        if not hist.empty:
            st.markdown("**Previous stays**")
            st.dataframe(hist, hide_index=True, width="stretch", height=170)
        else:
            st.caption("No hotel history: the ranker falls back to popularity + company prior (cold start).")
    with r2:
        try:
            rr = rec_model.recommend(user_code, top_k=top_k, place=place_filter)
            for rec in rr["recommendations"]:
                st.markdown(
                    f"""
                    <div class="va-rec">
                      <div style="display:flex;justify-content:space-between;gap:1rem;align-items:baseline">
                        <div><b>#{rec['rank']} · {rec['hotel']}</b> <span class="va-muted">· {rec['place']}</span></div>
                        <div><b>R$ {rec['price_per_night']:,.2f}</b> <span class="va-muted">/ night</span></div>
                      </div>
                      <div style="margin-top:.3rem;font-size:.92rem">{rec['reason']}.</div>
                      <div class="va-muted" style="margin-top:.25rem">score {rec['score']:.3f} · history {rec['components']['user_stays']} stays · popularity {rec['components']['popularity_share']:.1%} · company share {rec['components']['company_share'] if rec['components']['company_share'] is None else f"{rec['components']['company_share']:.1%}"}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        except recommender.RecommendationInputError as exc:
            st.error(exc.message)

    rc = load_table("recommender_metrics.csv")
    if not rc.empty:
        st.markdown("**Evaluation (validation = second-to-last booking; test = last booking)**")
        st.dataframe(
            rc[rc["split"] == "test"][["method", "Hit@1", "Hit@3", "MRR@3", "NDCG@3", "Coverage@3"]].round(4),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"Hybrid vs popularity on test Hit@3: **{rm.get('test', {}).get('Hit@3', 0):.1%}** vs **{rm.get('popularity_test', {}).get('Hit@3', 0):.1%}** "
            f"(McNemar p = {rm.get('mcnemar', {}).get('p_value', float('nan')):.3f}). Within-user permutation test: Hit@3 p = {rm.get('permutation', {}).get('Hit@3', {}).get('p_value', float('nan')):.3f}, "
            f"NDCG@3 p = {rm.get('permutation', {}).get('NDCG@3', {}).get('p_value', float('nan')):.3f}, Hit@1 p = {rm.get('permutation', {}).get('Hit@1', {}).get('p_value', float('nan')):.3f}. "
            "Hit@1 is unchanged vs popularity: do not read this as strong personalisation."
        )

# ============================================================================
# TAB 4: MONITORING & TRACKING
# ============================================================================
with tabs[3]:
    st.markdown("#### Monitoring & experiment tracking")
    m1, m2, m3 = st.columns(3)
    m1.metric("Flight: cold-route RMSE (R$)", f"{fm.get('cold_route_folds', {}).get('RMSE_mean', float('nan')):.1f}", f"± {fm.get('cold_route_folds', {}).get('RMSE_sd', float('nan')):.1f}")
    m2.metric("Gender: CV accuracy", f"{gm.get('cv', {}).get('accuracy_mean', float('nan')):.1%}", f"± {gm.get('cv', {}).get('accuracy_sd', float('nan')):.1%}")
    m3.metric("Recommender: test NDCG@3", f"{rm.get('test', {}).get('NDCG@3', float('nan')):.3f}", f"popularity {rm.get('popularity_test', {}).get('NDCG@3', float('nan')):.3f}")

    st.markdown("**MLflow runs** (experiment `voyage-analytics-mlops`)")
    if not mlflow_runs.empty:
        st.dataframe(mlflow_runs, hide_index=True, width="stretch")
        reg = meta.get("mlflow", {}).get("registered_models", [])
        if reg:
            st.caption("Model registry: " + " · ".join(f"{r['name']} v{r['version']} ({r['status']})" for r in reg))
        st.caption(f"To inspect the MLflow UI, run `mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --port 5000` and open http://127.0.0.1:5000 (runs recorded: {len(mlflow_runs)}).")
    else:
        st.info("No MLflow runs table found. Start the MLflow server and run `python scripts/train_all.py`.")

    st.markdown("**Data drift, simulated time split (reference: before 2022-01-01; current: 2022+)**")
    if not drift.empty:
        st.dataframe(drift, hide_index=True, width="stretch")
        st.caption(
            "PSI < 0.10 is stable. Distance, time, price, cabin, agency and hotel features are stable; `month` shows a moderate shift "
            "because the two windows cover different calendar spans/volumes: a coverage artefact, not price drift. Re-run `scripts/train_all.py` "
            "or the Airflow DAG to refresh."
        )

    log_path = PROJECT_ROOT / "logs" / "predictions.jsonl"
    st.markdown("**Prediction log (API traffic)**")
    if log_path.exists():
        try:
            rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            log_df = pd.DataFrame(rows)
            st.caption(f"{len(log_df):,} logged predictions from `logs/predictions.jsonl` (endpoint, latency, source mix, price distribution).")
            e1, e2, e3 = st.columns(3)
            if "latency_ms" in log_df.columns:
                e1.metric("p50 latency (ms)", f"{pd.to_numeric(log_df['latency_ms'], errors='coerce').quantile(0.5):.2f}")
                e2.metric("p95 latency (ms)", f"{pd.to_numeric(log_df['latency_ms'], errors='coerce').quantile(0.95):.2f}")
            if "endpoint" in log_df.columns:
                e3.metric("Endpoints hit", f"{log_df['endpoint'].nunique()}")
            st.dataframe(log_df.tail(12), hide_index=True, width="stretch")
        except Exception as exc:  # pragma: no cover
            st.warning(f"Could not read prediction log: {exc}")
    else:
        st.info("No prediction log yet. Start the API, send requests (see README), then refresh.")

    with st.expander("Monitoring design (what would run in production)"):
        st.markdown(
            """
            - **Traffic & latency:** the API appends one JSON line per prediction (endpoint, inputs, price, source, model version, latency). `GET /api/v1/monitoring/summary` aggregates it.
            - **Data drift:** PSI on distance, time, price, cabin, agency, month and hotel mix, with thresholds 0.10 / 0.25. The demo split is stable except for calendar-month coverage.
            - **Model quality:** cold-route RMSE/R², gender accuracy/macro-F1 and recommender Hit@3/NDCG are re-computed by the Airflow DAG on each retrain. A promotion gate checks them against fixed thresholds.
            - **Alerts (proposed, not connected):** PSI > 0.25, p95 latency > 500 ms, error rate > 2%, or a metric more than 10% worse. In production these would notify Slack/PagerDuty via the `notify` DAG task.
            """
        )

# ============================================================================
# TAB 5: ABOUT
# ============================================================================
with tabs[4]:
    st.markdown("#### About this project")
    st.markdown(
        f"""
        **{config.PROJECT_TITLE}** ({config.MODULE}, project ID {config.PROJECT_ID}): three models and an MLOps system built on a
        travel dataset of 1,340 users, 271,888 flight legs and 40,552 hotel bookings. Author: **{config.AUTHOR}** · {config.DATE}.

        **What is served here**
        - **Flight price**: exact 490-cell price table + log-price Ridge fallback (R² 0.869 ± 0.046, RMSE ≈ 123 ± 19 on unseen routes, exact for known cells).
        - **Gender classifier**: character n-gram TF-IDF + logistic regression (holdout accuracy 56.0%, macro F1 0.549, majority 33.6%). Ethical caveat applies.
        - **Hotel recommender**: hybrid history + popularity + company prior (test Hit@3 39.9% vs 35.2% popularity, a weak signal).

        **MLOps stack**
        - **Flask** REST API (`api/app.py`) with validation, batch inference, monitoring endpoint and JSONL prediction logging.
        - **Docker** image + compose (`mlops/Dockerfile`, `mlops/docker-compose.yml`), **Kubernetes** manifests (`mlops/k8s/`), **Apache Airflow** DAG (`mlops/dags/`), **Jenkins** pipeline (`mlops/jenkins/Jenkinsfile`).
        - **MLflow** tracking + model registry (6 runs, 2 registered model versions) backed by SQLite.
        - **Streamlit** app (this page), executed notebook, report (MD/DOCX/PDF) and slides.

        **Limits**
        - The dataset is **simulated** (Travel Dataset – Datathon 2019), with no real demand, seasonality or competitor pricing. Price is a fixed function of route × cabin × agency, so accuracy on known cells is memorisation. The cold-route and cold-cell scores measure prediction.
        - The personalisation signal in the hotel bookings is weak. Hit@1 is unchanged against popularity, and the Hit@3 gain is borderline under permutation.
        - Docker, Kubernetes, Airflow and Jenkins files are complete and checked statically, but have not been run. `docs/MLOPS_WORKFLOW.md` has the steps.

        **Links:** [GitHub repository]({config.GITHUB_URL}) · `README.md` · `reports/Voyage_Analytics_MLOps_Report.pdf` · `docs/MLOPS_WORKFLOW.md`
        """
    )
    st.caption(
        "Student project. Data source: course-supplied Travel Dataset – Datathon 2019 (see data/DATA_SOURCE.md). "
        "Currency and distance/time units are assumptions (BRL, km, hours) because the dataset does not document them."
    )

