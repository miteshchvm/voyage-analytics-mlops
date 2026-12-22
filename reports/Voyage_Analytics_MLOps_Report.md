# Voyage Analytics: Integrating MLOps in Travel

### Flight-price regression, gender classification and hotel recommendation: three models with tracking, an API, an app and tests

**Module 9: Productionization of ML Systems, MLOps Capstone (Project ID 95)**

**Author:** Mitesh Chavan  
**Date:** December 2026  
**GitHub repository:** https://github.com/miteshchvm/voyage-analytics-mlops  
**Presentation video:** link to be added

---

## Contents

- Executive summary
- 1. Business context and problem statement
- 2. Data: source, provenance and quality
- 3. Exploratory data analysis
- 4. Flight-price regression
- 5. Gender classification (recorded label)
- 6. Hotel recommendation
- 7. MLOps architecture and implementation
- 8. Checks and reproducibility
- 9. Limitations and risks
- 10. Recommendations and future work
- 11. Conclusion
- Appendix A. Repository structure
- Appendix B. API reference
- Appendix C. Metrics definitions
- Appendix D. How to run the project and links


# Executive summary

Voyage Analytics is a corporate-travel project built on three linked tables with **1,340 users, 271,888 flight legs and 40,552 hotel bookings** across nine Brazilian cities. The Module 9 brief asks for three models (flight-price regression, gender classification and hotel recommendation). It also asks for them to be put into production with a Flask REST API, Docker, Kubernetes, Apache Airflow, Jenkins, MLflow and a Streamlit app. This report covers the models and the MLOps system, and says what the data can and cannot support.

Three findings from the exploratory analysis shaped every later decision. First, **flight price is a deterministic function of route × cabin × agency**. The 271,888 legs collapse into exactly 490 price cells, and none of them varies over 999 booking dates between 2019 and 2023. A model that knows route, cabin and agency can reproduce the price exactly, which is memorising a table and shows no predictive skill. Second, hotel price is constant per hotel (`total = days × price` exactly), and there are only nine hotels, one per destination. Third, hotel choices are close to uniform. The top hotel has 12.6% of bookings and only 11.9% of bookings repeat the previous hotel, so there is little to personalise on.

A random split would give a flattering score, so I evaluate the flight model under three protocols. **Warm cell** is an exact lookup of the 490 known cells (490/490 exact, zero error). **Cold cell** is a 5-fold split over cells, so the cabin/agency combination is unseen but the route is known. Ridge reaches R² 0.984 ± 0.004 and RMSE R$ 45 ± 2. **Cold route** is a 5-fold GroupKFold by route, so the whole origin–destination pair is unseen. Ridge reaches R² 0.869 ± 0.046 and RMSE R$ 123 ± 19 (pooled out-of-fold R² 0.8830, RMSE R$ 124.60). The saved model combines an exact price table for known cells with a log-price Ridge fallback and a nominal 90% interval from cold-route residuals (88.0% held-out coverage). Ridge beats HistGradientBoosting, Random Forest and Gradient Boosting on cold cells. On cold routes it is slightly ahead of HistGradientBoosting (R² 0.869 vs 0.848).

The gender classifier predicts the recorded label (`female` 448, `male` 452, `none` 440 = undisclosed). Company and age are almost independent of the label, so the only usable signal is the first name. A character n-gram TF-IDF with logistic regression lifts holdout accuracy from a 33.6% majority baseline to **56.0%** (macro F1 0.549, 5-fold CV 53.5% ± 3.1%). Without `none`, male/female accuracy is 86.7% (CV 88.9%), which confirms that the signal comes from names. I treat the model as a technical exercise. It is a proxy for a recorded label, it can be wrong, and it must not be used for consequential decisions.

The hotel recommender blends user history (50%), popularity (30%) and a company prior (20%), and removes hotels that a company never books. I chose the weights on each user's second-to-last booking and evaluated once on the last one. On that test it reaches **Hit@3 39.9%** against 35.2% for popularity (McNemar p = 0.008), MRR@3 0.238 against 0.221 and NDCG@3 0.279 against 0.255. **Hit@1 does not improve** (12.6% vs 12.6%). A within-user permutation test puts the Hit@3 lift at p = 0.03, NDCG@3 at p = 0.05, MRR at p = 0.09 and Hit@1 at p = 0.37. The user-specific signal is weak. The recommender is a sensible starting list for new users and no evidence of strong personalisation.

Around the models I built the production layer. A **Flask REST API**, served by Waitress, exposes flight price (single and batch), gender and hotel recommendations with strict validation, request IDs, latency metadata and JSONL prediction logging. A **Streamlit** app uses the same saved models. The repository also has a multi-target **Dockerfile** with a Compose stack, **Kubernetes** manifests (2 to 6 replicas, autoscaling on CPU, probes, non-root user, read-only root filesystem), an **Apache Airflow** DAG (ingest, validate, train, promote, notify) with a local runner that executes the same task functions, and a **Jenkins** pipeline (validate, train, test, build, push, deploy, smoke test). **MLflow** holds 6 runs and 2 registered model versions in the experiment `voyage-analytics-mlops`.

> **What was run and what was only checked**
>
> I ran these parts on a Windows computer: training and evaluation, the MLflow server and registry, the Flask API (test client and Waitress over HTTP), the Streamlit app (AppTest and live server), the Airflow task functions through the local runner, the 77 tests, and the drift and log monitoring. Four parts were checked statically and have not been run: the Docker image build, the Kubernetes deployment, the Jenkins pipeline and the Airflow scheduler. The files of all four are covered by `scripts/validate_mlops_artifacts.py` (86 checks).

**Table 1. The project at a glance.**

| Area | Main result | Evidence |
| :--- | :--- | :--- |
| Dataset | 1,340 users · 271,888 flight legs (490 price cells) · 40,552 hotel bookings · 0 missing · 0 duplicates | Section 2, `data/DATA_SOURCE.md` |
| Flight regression | Warm cell 490/490 exact · cold cell R² 0.984, RMSE R$ 45 · cold route R² 0.869, RMSE R$ 123 | Section 4, `models/regression_metrics.csv` |
| Gender classification | Holdout accuracy 56.0% (majority 33.6%) · macro F1 0.549 · male/female only 86.7% | Section 5, `models/gender_metrics.csv` |
| Hotel recommendation | Test Hit@3 39.9% vs 35.2% popularity · Hit@1 flat · permutation p = 0.03 | Section 6, `models/recommender_metrics.csv` |
| MLOps | 6 MLflow runs, 2 registered model versions, Flask API, Streamlit app, Dockerfile, Kubernetes manifests, Airflow DAG and Jenkinsfile, with 86 static file checks | Section 7, `docs/MLOPS_WORKFLOW.md` |
| Checks | 77 tests passed · notebook executed with 0 errors | Section 8, `tests/` |

> **Key takeaway**
>
> The most useful step in this project was finding out that the flight target is a fixed price table. That decided how the model is evaluated and how it is served: known fares come from the table, and new ones come from a model with an interval and a label that says so.


# 1. Business context and problem statement


## 1.1 The business setting

A corporate-travel platform holds traveller profiles, flight bookings and hotel stays for employees of several companies. It could use them to quote a flight price before booking, infer a traveller attribute from profile data, and suggest a hotel for the next trip. The Module 9 brief puts the emphasis on production. The models must be versioned, tracked, served over an API, containerised, deployable, orchestrated, tested and monitored, because nobody can operate a model that exists only in a notebook.


## 1.2 Objectives from the brief and where each is addressed

**Table 2. Brief objectives mapped to deliverables and evidence.**

| # | Objective | Deliverable | Where |
| :---: | :--- | :--- | :--- |
| 1 | Flight-price regression with feature selection, training and validation | Price table with Ridge fallback, cold-cell and cold-route protocols | Section 4, `src/voyage/regression.py`, notebook §2 |
| 2 | Flask REST API for real-time prediction | `api/app.py` with 8 endpoints, validation, batching, logging | Section 7.3, `docs/API_REFERENCE.md` |
| 3 | Docker packaging | Multi-target `mlops/Dockerfile` and `docker-compose.yml` | Section 7.5 |
| 4 | Kubernetes for scalability | Namespace, ConfigMap, Deployments, Services, HPA (2–6), Kustomize | Section 7.6, `mlops/k8s/` |
| 5 | Apache Airflow automated workflows | TaskFlow DAG: ingest → validate → train → promote → notify, and a local runner for the same tasks | Section 7.7, `mlops/dags/` |
| 6 | Jenkins CI/CD | Declarative pipeline: validate, train, test, build, push, deploy, smoke test | Section 7.8, `mlops/jenkins/Jenkinsfile` |
| 7 | MLflow tracking and versioning | SQLite-backed server, 6 runs, 2 registered model versions, run list | Section 7.2, `models/mlflow_runs.json` |
| 8 | Gender classification | TF-IDF + logistic regression, 3 classes, probabilities, ethical caveat | Section 5, `src/voyage/classification.py` |
| 9 | Hotel recommendation + Streamlit app | Hybrid ranker with a time-based test and a permutation test, 5-tab Streamlit app | Sections 6 and 7.4, `streamlit_app/app.py` |


## 1.3 Stakeholders and decisions supported

- **Pricing analysts** get a fast check of a quote for known (route, cabin, agency) cells, and an estimate with an interval for routes outside the table. It is not a pricing strategy.
- **Product and CRM teams** get hotel suggestions for new users, and a low-stakes guess of the recorded label with probabilities and an option to abstain.
- **MLOps and platform engineers** get a repeatable pipeline, a versioned registry, a tested API, deployment manifests and monitoring functions.
- **Risk, legal and data-protection teams** get a written caveat on the gender classifier, prediction logs without raw names, and a note on the data licence.


## 1.4 Scope, assumptions and what this project is not

- **Simulated data.** The dataset is the Travel Dataset – Datathon 2019, a simulated corporate-travel dataset. Prices form a fixed 490-cell table, hotel prices are fixed per hotel and choices are near-uniform. The results describe this dataset and say nothing about real airline or hotel markets.
- **No demand, seasonality, booking-window or competitor signal.** Section 3 confirms this: prices do not vary within a cell over 999 dates, and quarterly means are flat. A real pricing model would need these inputs.
- **Currency and units are assumptions.** The dataset documents neither a currency nor distance/time units. Brazilian city names and the size of the prices suggest BRL, and `distance / time ≈ 384.8` fits km/h. The API, the app, the notebook and this report all mark both as assumed.
- **Gender means the recorded label.** It is not a statement about identity, and `none` means undisclosed. The classifier learns name-based proxies and is not suitable for consequential decisions (Section 5.4).
- **The recommender gives a starting list.** Hit@1 is unchanged against popularity, and the Hit@3 lift is borderline under permutation (Section 6).
- **Four parts were not run.** Docker, Kubernetes, Jenkins and the Airflow scheduler were checked statically only. The API, Streamlit, MLflow, the pipeline task functions and the tests were executed. Sections 7 and 8 keep the two groups apart.


# 2. Data: source, provenance and quality


## 2.1 Source and licence

The data comes from the official dataset link in the AlmaBetter Module 9 brief (project ID 95). It downloads as a 3.14 MB ZIP containing `users.csv`, `flights.csv` and `hotels.csv`. The same three tables are publicly known as Kaggle's **Travel Dataset – Datathon 2019**, and public course material describes it as *“a simulated dataset designed to mimic real corporate travel systems – focusing on flights and hotels.”*

> **The raw data is not in the repository**
>
> Neither the course page nor the archive states a licence or terms of use, so I do not have confirmed rights to republish the files. The repository therefore leaves out the three CSVs. `data/DATA_SOURCE.md` has the download link, the file names, the row counts and the SHA-256 hashes. The saved models and the small tables derived from the data (price table, metrics) are included, so the API, the app and most tests work without the download.


## 2.2 Schema and linkage

**Table 3. Dataset schema, shapes and coverage.**

| Table | Rows × cols | Key | Fields | Date range |
| :--- | :--- | :--- | :--- | :--- |
| `users.csv` | 1,340 × 5 | `code` | `code`, `company`, `name`, `gender`, `age` | - |
| `flights.csv` | 271,888 × 10 | `travelCode`, `userCode` | `travelCode`, `userCode`, `from`, `to`, `flightType`, `price`, `time`, `distance`, `agency`, `date` | 2019-09-26 → 2023-07-24 |
| `hotels.csv` | 40,552 × 8 | `travelCode`, `userCode` | `travelCode`, `userCode`, `name`, `place`, `days`, `price`, `total`, `date` | 2019-09-26 → 2023-07-13 |

*`travelCode` identifies a round trip: every flight travel code has exactly 2 legs (outbound + return). Every hotel travel code exists in flights.*

**How the tables connect.** `travelCode` links a round trip across flights and hotels, and `userCode` links all three tables. All 1,340 users exist in `users`. Of these, 1,335 flew and 1,310 booked a hotel, and every hotel user also has flights. I infer a user's home city from the flights, as the city that appears in every round trip. 95.51% of hotel stays are at a non-home destination, and 100% of hotel places are one of the two cities in the linked flight travel code.


## 2.3 Data quality audit

**Table 4. Data-quality checks (all passed, reproduced in `models/data_audit.json` and by `scripts/run_pipeline.py`).**

| Check | Result |
| :--- | ---: |
| Rows: users / flights / hotels | 1,340 / 271,888 / 40,552 |
| Missing cells (all tables) | 0 |
| Duplicate rows (all tables) | 0 |
| Hotel travel codes found in flights | 100.0% |
| Hotel users found in users, flight users found in users | 100.0%, 100.0% |
| Flight legs per travel code | exactly 2 (135,944 codes) |
| Price variation within (route, cabin, agency) cells | 0 of 490 cells vary |
| Hotel `total` = `days × price` | max abs difference 5.7e-14 |
| One hotel per place, one price per hotel | 9 hotels / 9 places, 1 distinct price each |
| Hotel place is a trip city, non-home destination | 100.0%, 95.51% |

![Figure 1. Monthly volume: 271,888 flight legs and 40,552 hotel bookings. Both tables peak in late 2019 and early 2020 and decay afterwards. There is no seasonal pattern to model.](figures/fig_01_data_coverage.png)

*Figure 1. Monthly volume: 271,888 flight legs and 40,552 hotel bookings. Both tables peak in late 2019 and early 2020 and decay afterwards. There is no seasonal pattern to model.*


## 2.4 Schema notes and quirks that matter

- **`gender`** takes `female` (448), `male` (452) and `none` (440). I treat `none` as *undisclosed / not stated* and never as a third gender identity.
- **`flightType`** is `economic`, `premium` or `firstClass`, and **`agency`** is `CloudFy`, `Rainbow` or `FlyingDrops`. FlyingDrops only sells `firstClass`, while the other two sell all three cabins. That yields 70 routes × 7 cabin/agency combinations = 490 price cells.
- **`price`** is constant within each `(from, to, flightType, agency)` cell. No cell varies across the 271,888 legs, and there are exactly 490 distinct prices.
- **`distance` and `time`** are constant per route (70 directed routes with 35 unique distances, because a pair shares its distance in both directions), with `distance / time ≈ 384.8`. The units are undocumented and assumed to be km and hours.
- **`hotels.price`** is the nightly price and is constant per hotel, with `total = days × price` exactly. Stays last 1 to 4 nights.
- **Dates:** flights run from 2019-09-26 to 2023-07-24 and hotels from 2019-09-26 to 2023-07-13. Flight prices show no time trend.
- **Two ordered city pairs are absent** from the 70 routes: Rio de Janeiro ↔ Salvador. I use them to test how the API prices a route it has never seen.


# 3. Exploratory data analysis

The analysis follows the three questions that decide the modelling design. What determines flight price, and how predictable is it? Is the recorded gender related to company, age or name? What signal exists for recommending a hotel? Every chart is also in the executed notebook and saved under `reports/figures/`.


## 3.1 Flights: a deterministic 490-cell price table

![Figure 2. Flight price is a mixture of three cabin tiers: firstClass averages ≈ R$ 1,180, premium ≈ R$ 920 and economic ≈ R$ 658.](figures/fig_02_flight_price_distribution.png)

*Figure 2. Flight price is a mixture of three cabin tiers: firstClass averages ≈ R$ 1,180, premium ≈ R$ 920 and economic ≈ R$ 658.*

![Figure 3. Each point is one (route × cabin × agency) price cell. Distance explains only part of price (r = 0.64 at leg level), and route and agency shift the level.](figures/fig_03_price_vs_distance.png)

*Figure 3. Each point is one (route × cabin × agency) price cell. Distance explains only part of price (r = 0.64 at leg level), and route and agency shift the level.*

![Figure 4. Route base price for firstClass · Rainbow. Direction matters (e.g. Aracaju → Brasília vs Brasília → Aracaju) and distance alone does not order the matrix.](figures/fig_04_price_cells_heatmap.png)

*Figure 4. Route base price for firstClass · Rainbow. Direction matters (e.g. Aracaju → Brasília vs Brasília → Aracaju) and distance alone does not order the matrix.*

**Price has no time dimension.** Figure 5 shows quarterly mean prices between R$ 946 and R$ 1,053. The high value comes from the last quarter, which has only 129 legs, and every other quarter lies between R$ 946 and R$ 971. Cabin means are flat by year. The stronger evidence is that **0 of 490 cells show any price variation** across 999 dates (Figure 6). Price is a lookup table keyed by `(from, to, flightType, agency)` with 490 distinct values.

![Figure 5. Mean flight price by quarter and cabin means by year, with no trend and no seasonality. The data cannot support time-aware pricing.](figures/fig_05_price_stability_time.png)

*Figure 5. Mean flight price by quarter and cabin means by year, with no trend and no seasonality. The data cannot support time-aware pricing.*

![Figure 6. 271,888 legs collapse into 490 cells (median 497 legs per cell), and every route has exactly 7 distinct prices that never change.](figures/fig_06_deterministic_structure.png)

*Figure 6. 271,888 legs collapse into 490 cells (median 497 legs per cell), and every route has exactly 7 distinct prices that never change.*

> **Why this changes the modelling design**
>
> A model given route, cabin and agency can reproduce the 490-cell table exactly, so R² = 1.000 on a random row split would only show that the table was rebuilt. Three questions remain. Can the system serve known cells exactly? Can it price a new cabin/agency cell on a known route (cold cell)? Can it price a route it has never seen (cold route) from distance, time, cities, cabin and agency? Section 4 is built around these three protocols.


## 3.2 Users: gender, company, age and name

![Figure 7. Users: near-balanced three-way recorded gender, overlapping age distributions and five companies (4You largest at 453 users).](figures/fig_07_users_profile.png)

*Figure 7. Users: near-balanced three-way recorded gender, overlapping age distributions and five companies (4You largest at 453 users).*

Company and age are essentially independent of the recorded label. Gender shares sit close to 33/33/33 in every company and age band (Figure 8), and χ² tests are not significant (company × gender p ≈ 0.37, age band × gender p ≈ 0.75). The first name does carry signal (Figure 9). Names such as Robert, Michael, Mary and Lisa are strongly associated with one label, while some names are associated with `none`. The classifier in Section 5 learns this pattern, so it guesses from names and does not measure an attribute of the person.

![Figure 8. Gender share by company and age band is close to uniform, so demographics alone cannot beat the majority baseline by much.](figures/fig_08_gender_by_company_age.png)

*Figure 8. Gender share by company and age band is close to uniform, so demographics alone cannot beat the majority baseline by much.*

![Figure 9. First names carry the only visible gender signal. The top 12 names show strong label concentration, while `none` appears across many names.](figures/fig_09_gender_name_signal.png)

*Figure 9. First names carry the only visible gender signal. The top 12 names show strong label concentration, while `none` appears across many names.*


## 3.3 Hotels: fixed prices, one hotel per place, weak signals

![Figure 10. Hotel demand is close to uniform across 9 hotels and stay length is nearly uniform over 1–4 nights.](figures/fig_10_hotel_overview.png)

*Figure 10. Hotel demand is close to uniform across 9 hotels and stay length is nearly uniform over 1–4 nights.*

![Figure 11. Hotel nightly price is constant per hotel, and total spend is exactly days × price (max residual 5.7e-14).](figures/fig_11_hotel_price_fixed.png)

*Figure 11. Hotel nightly price is constant per hotel, and total spend is exactly days × price (max residual 5.7e-14).*

**Choices are close to uniform.** The most-booked hotel carries 12.6% of bookings (uniform would be 11.1%), and only 11.9% of bookings repeat the previous hotel. The share of a user's stays at their most-visited hotel averages 0.257, against 0.235 expected under a uniform null (Figure 12). Demand by place is near-uniform too (Figure 13). Two real signals exist. One is user history, which is slightly more concentrated than random. The other is company eligibility, because some company × hotel pairs never occur: Hotel A is never booked by Acme Factory or Umbrella LTDA, and Hotel BW never by Monsters CYA.

![Figure 12. Users average 31 hotel bookings (range 1–76). Their most-visited hotel takes only slightly more of them than a uniform null would give, so there is little to personalise on.](figures/fig_12_user_hotel_behaviour.png)

*Figure 12. Users average 31 hotel bookings (range 1–76). Their most-visited hotel takes only slightly more of them than a uniform null would give, so there is little to personalise on.*

![Figure 13. 95.5% of hotel stays are at a non-home destination, and demand across the 9 places is near-uniform.](figures/fig_13_home_destination.png)

*Figure 13. 95.5% of hotel stays are at a non-home destination, and demand across the 9 places is near-uniform.*


## 3.4 From findings to modelling decisions

**Table 5. Findings and the modelling decisions they drove.**

| Finding | Evidence | Decision |
| :--- | :--- | :--- |
| Price deterministic per (route, cabin, agency) cell | 490 unique prices, 0/490 cells vary, 271,888 legs | Model the 490 cells, use the exact table for known cells, and test with the cold-cell and cold-route protocols |
| `distance` and `time` collinear | r = 0.99999, distance/time ≈ 384.8 | Keep both in Ridge (regularised) and interpret them jointly |
| Cabin and agency shift price levels | firstClass ≈ 1.79× economic, agency ≈ ±6% within a cell and about zero on average | Cabin/agency effects, origin and destination city, route |
| No date, demand or seasonality effect | Quarterly means 946–971 (without the last quarter of 129 legs), 0 within-cell variation | Accept `date` in the API but do not use it, and list it as a limitation |
| Gender independent of company/age, name has signal | χ² p > 0.35, name purity 50–90% | TF-IDF first name + company + age, 3 classes, ethical caveat |
| Hotels: 9 items, near-uniform, fixed prices, company constraints | Top share 12.6%, repeat 11.9%, structural zeros | History + popularity + company prior + company mask, tested on later bookings and by permutation |
| 2 of 72 ordered city pairs absent | Rio ↔ Salvador missing | Use as the cold-route API example (the fallback needs distance and time) |


# 4. Flight-price regression


## 4.1 Problem formulation and the leakage trap

The brief asks for a model that predicts `price` from `flights.csv`, with feature selection, training and validation. A standard row-level 80/20 split with route, cabin and agency as categorical features would give R² = 1.000 and RMSE ≈ 0, because price is constant within every cell (Section 3.1). That number would show that the model memorised a 490-row table. It would say nothing about a journey the model has not seen. I therefore report three protocols on the same 490 cells and never present the warm-cell result as predictive skill.

**Table 6. The three evaluation protocols. Selected fallback: Ridge on log(price).**

| Protocol | Question | Construction | What ‘good’ means |
| :--- | :--- | :--- | :--- |
| Warm cell | Serve a known route × cabin × agency exactly | Exact lookup in the 490-cell price table | 490/490 exact, max error 0 |
| Cold cell | Price a new cabin/agency on a known route | 5-fold KFold over cells: 392 train / 98 test per fold | R², RMSE, MAE vs baselines |
| Cold route | Price an unseen origin → destination pair | 5-fold GroupKFold by route: 14 routes (98 cells) held out per fold | R², RMSE, MAE vs baselines |

![Figure 14. The three protocols: exact lookup, route-level interpolation, and extrapolation to unseen city pairs. Cold route is the test for a new city pair.](figures/fig_14_validation_design.png)

*Figure 14. The three protocols: exact lookup, route-level interpolation, and extrapolation to unseen city pairs. Cold route is the test for a new city pair.*


## 4.2 Features and models

**Target:** `log(price)`, exponentiated back to BRL, because prices are positive and the effects multiply. **Features:** route, origin city, destination city, cabin, agency, log distance and log time. The API accepts `date` but the model does not use it. **Baselines:** global mean and route mean. **Models:** Ridge regression with three feature sets (distance/time and cabin/agency, then origin and destination cities, then route), HistGradientBoosting, Random Forest (400 trees) and Gradient Boosting (400 estimators). All models share the same folds, seed (42) and target. I selected Ridge with `alpha = 1.0`. Across `alpha ∈ {0.3, 1, 3, 10}` the cold-route RMSE stays between 124.6 and 128.3, so the choice is not fragile.

**Table 7. Feature rationale.**

| Feature | Type | Rationale | Known at inference? |
| :--- | :--- | :--- | :--- |
| `flight_type`, `agency` | categorical | Cabin and agency shift price levels (Figure 2) | Yes: request fields |
| `from_city`, `to_city`, `route` | categorical | Route-specific base level not explained by distance alone (Figure 4) | Yes: origin/destination |
| `log_distance`, `log_time` | numeric | Distance/time proxy, collinear (r = 0.99999) | Yes: route lookup, or supplied by the caller for an unseen route |
| `date` | date | No signal in data (0 within-cell variation) | Accepted but not used |
| user attributes | - | Not used, because price is deterministic per cell and the user adds no signal | - |


## 4.3 Results

Table 8 reports the cold-cell results (mean ± sd over 5 folds, plus pooled out-of-fold metrics). Table 9 does the same for cold routes.

**Table 8. Cold-cell results: 5-fold KFold over the 490 price cells (unseen cabin/agency on a seen route).**

| Model | R² (mean ± sd) | RMSE (mean ± sd) | MAE (mean) | R² pooled | RMSE pooled |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline: global mean | -0.008 ± 0.010 | 363.9 ± 29.5 | 305.0 | -0.0031 | 364.9 |
| Baseline: route mean | 0.443 ± 0.070 | 269.1 ± 9.7 | 225.2 | 0.4541 | 269.2 |
| Ridge: distance/time + cabin + agency | 0.795 ± 0.031 | 163.2 ± 7.0 | 120.9 | 0.7991 | 163.3 |
| Ridge: + origin/destination cities | 0.925 ± 0.010 | 98.8 ± 5.3 | 79.2 | 0.9263 | 98.9 |
| **Ridge: + route (selected)** | 0.984 ± 0.004 | 45.2 ± 1.6 | 36.6 | 0.9846 | 45.2 |
| HistGradientBoosting | 0.980 ± 0.004 | 51.4 ± 2.9 | 40.5 | 0.9800 | 51.5 |
| Random Forest | 0.955 ± 0.011 | 76.2 ± 5.4 | 58.4 | 0.9561 | 76.3 |
| Gradient Boosting | 0.977 ± 0.003 | 54.1 ± 2.0 | 43.7 | 0.9779 | 54.1 |

*Bold = selected. Pooled = out-of-fold predictions over all 490 cells. Selected Ridge: pooled R² 0.9846, RMSE R$ 45.18, MAE R$ 36.60, MAPE 4.31%.*

**Table 9. Cold-route results: 5-fold GroupKFold by route (unseen origin → destination pairs).**

| Model | R² (mean ± sd) | RMSE (mean ± sd) | MAE (mean) | R² pooled | RMSE pooled |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline: global mean | -0.139 ± 0.183 | 370.9 ± 30.8 | 309.8 | -0.0424 | 372.0 |
| Baseline: route mean | -0.139 ± 0.183 | 370.9 ± 30.8 | 309.8 | -0.0424 | 372.0 |
| Ridge: distance/time + cabin + agency | 0.778 ± 0.082 | 161.1 ± 32.7 | 121.1 | 0.7981 | 163.7 |
| Ridge: + origin/destination cities | 0.857 ± 0.025 | 131.0 ± 8.5 | 104.9 | 0.8703 | 131.2 |
| **Ridge: + route (selected)** | 0.869 ± 0.046 | 123.5 ± 18.6 | 98.0 | 0.8830 | 124.6 |
| HistGradientBoosting | 0.848 ± 0.077 | 130.6 ± 29.3 | 102.9 | 0.8664 | 133.2 |
| Random Forest | 0.773 ± 0.090 | 162.5 ± 33.6 | 122.2 | 0.7942 | 165.3 |
| Gradient Boosting | 0.790 ± 0.077 | 156.2 ± 26.9 | 114.5 | 0.8118 | 158.1 |

*Bold = selected. Pooled = out-of-fold predictions over all 490 cells. Selected Ridge: pooled R² 0.8830, RMSE R$ 124.60, MAE R$ 97.95, MAPE 11.79%, median |error| R$ 75.86.*

![Figure 15. Cold cell: Ridge with route effects wins (R² 0.984, RMSE R$ 45.2), followed by HistGradientBoosting (R² 0.980, R$ 51.4).](figures/fig_15_model_comparison_cold_cell.png)

*Figure 15. Cold cell: Ridge with route effects wins (R² 0.984, RMSE R$ 45.2), followed by HistGradientBoosting (R² 0.980, R$ 51.4).*

![Figure 16. Cold route: Ridge with cities and route dummies is best (R² 0.869 ± 0.046, RMSE R$ 123.5 ± 18.6), slightly ahead of HistGradientBoosting (R² 0.848).](figures/fig_16_model_comparison_cold_route.png)

*Figure 16. Cold route: Ridge with cities and route dummies is best (R² 0.869 ± 0.046, RMSE R$ 123.5 ± 18.6), slightly ahead of HistGradientBoosting (R² 0.848).*

**Cold cell.** The selected Ridge reaches R² 0.9841 ± 0.0036 and RMSE R$ 45.16 ± 1.57 (pooled out-of-fold R² 0.9846, RMSE R$ 45.18, MAE R$ 36.60, MAPE 4.31%). Route dummies let Ridge estimate each route's base level from its other cells and then apply cabin and agency multipliers, which matches how the data is built. Tree ensembles come close but are slightly worse.

**Cold route.** The selected Ridge reaches R² 0.8690 ± 0.0457 and RMSE R$ 123.48 ± 18.62 (pooled R² 0.8830, RMSE R$ 124.60, MAE R$ 97.95, MAPE 11.79%). City dummies and log distance recover most of a route's base level. The rest of the error is the route-specific price level, which distance cannot explain (base prices for firstClass·Rainbow range from R$ 575 to R$ 1,711). For comparison, a global mean gets RMSE R$ 371 (R² −0.04) and a distance-only Ridge gets R$ 161 as a fold mean (R$ 163.7 pooled). The selected model improves on the distance-only Ridge by about 24% in RMSE.

**Why two R² values appear.** The fold mean (0.869) averages five scores, each measured against the average price of its own fold. The pooled value (0.883) compares all 490 out-of-fold predictions with one overall average. Both are correct and answer slightly different questions. I quote the fold mean as the main result because it comes with a spread. The error is also uneven: MAPE is 11.8% overall but runs from 7.7% to 15.3% by fold.

**Does the return direction leak the answer?** For 77% of the held-out routes the return direction is in the training folds. As a check, I kept both directions of each city pair in the same fold. The result was R² 0.888 ± 0.038 and RMSE R$ 119.0 ± 17.5, no worse than the reported split, so the cold-route result does not depend on seeing the return leg. I chose Ridge on the same five folds that are reported here, so its score is slightly optimistic.

![Figure 17. What each protocol measures: the same model is exact on warm cells, strong on cold cells, and about R$ 123 RMSE on unseen routes.](figures/fig_31_warm_vs_cold.png)

*Figure 17. What each protocol measures: the same model is exact on warm cells, strong on cold cells, and about R$ 123 RMSE on unseen routes.*


## 4.4 Error analysis

![Figure 18. Cold-route out-of-fold predictions (490 cells, 5 grouped folds). The model tracks the level but misses route-specific shifts, and errors grow with price.](figures/fig_17_predicted_vs_actual_cold_route.png)

*Figure 18. Cold-route out-of-fold predictions (490 cells, 5 grouped folds). The model tracks the level but misses route-specific shifts, and errors grow with price.*

![Figure 19. Residuals are roughly symmetric with fat tails and fan out at higher prices, which a single global RMSE hides.](figures/fig_18_residuals_cold_route.png)

*Figure 19. Residuals are roughly symmetric with fat tails and fan out at higher prices, which a single global RMSE hides.*

The median absolute error is R$ 75.86. Of the 490 cells, 29.6% are within ±5%, 53.7% within ±10% and 82.9% within ±20%. The largest misses are firstClass cells on routes whose actual level sits far from what city and distance suggest. Examples are Florianópolis → Rio de Janeiro (actual R$ 550, predicted R$ 938, error R$ 388) and Florianópolis → São Paulo (R$ 694 vs R$ 1,047). Errors are largest for firstClass (MAE R$ 117 vs R$ 67 for economic). Across distance quintiles they rise and fall (MAE R$ 75–128), so distance does not tell how large the error will be (Figure 20).

![Figure 20. Error by cabin, agency and distance quintile. firstClass carries the largest absolute errors (MAE R$ 117 vs R$ 67 for economic), and error does not rise steadily with distance.](figures/fig_19_error_by_segment.png)

*Figure 20. Error by cabin, agency and distance quintile. firstClass carries the largest absolute errors (MAE R$ 117 vs R$ 67 for economic), and error does not rise steadily with distance.*


## 4.5 Interpretability: what the fallback learned

The encoder keeps every level, so Ridge coefficients are centred around the mean and I read effects as differences against a reference level. `firstClass` costs **1.78×** an economic fare and `premium` **1.39×**. Agency effects are small (FlyingDrops ≈ 1.00×, Rainbow ≈ 1.00× CloudFy), which agrees with the group means of the three cabins. Route effects, relative to the geometric-mean route and with distance, time and cities held fixed, span **0.73×–1.21×** (Figure 21). This leftover route level is why route and city features matter on cold cells, and why the cold-route error stays near R$ 123.

![Figure 21. Cabin multipliers (firstClass 1.78×, premium 1.39× vs economic), small agency effects, and route-level multipliers spanning 0.73×–1.21× around the geometric-mean route.](figures/fig_20_ridge_coefficients.png)

*Figure 21. Cabin multipliers (firstClass 1.78×, premium 1.39× vs economic), small agency effects, and route-level multipliers spanning 0.73×–1.21× around the geometric-mean route.*

Two effects cannot be separated cleanly. `log_distance` and `log_time` are collinear (r = 0.99999), and route dummies are themselves collinear with both. Ridge splits the effect between them, so their single coefficients should not be interpreted. For a seen route, the route dummy carries the level. For an unseen route, the fallback relies on the city dummies and the joint distance/time terms. Figure 22 varies distance and time together on the unseen Rio → Salvador route and shows that the prediction rises gently with distance. This is a bias–variance trade-off, and the cold-route test supports it.

![Figure 22. Fallback sensitivity on the unseen Rio de Janeiro → Salvador route (lines) against observed cells (dots). The fallback extrapolates the distance/cabin relationship when a route is unseen.](figures/fig_21_sensitivity.png)

*Figure 22. Fallback sensitivity on the unseen Rio de Janeiro → Salvador route (lines) against observed cells (dots). The fallback extrapolates the distance/cabin relationship when a route is unseen.*

**Table 10. Deployed flight-price artifact: components and stored parameters.**

| Component | Detail |
| :--- | :--- |
| Exact table | 490 cells (70 routes × 7 cabin/agency combinations), 100% exact on observed cells |
| Fallback pipeline | OneHotEncoder(route, from_city, to_city, flight_type, agency) + StandardScaler(log_distance, log_time) → Ridge(alpha = 1.0) on log(price) |
| Cold-cell CV | R² 0.9841 ± 0.0036, RMSE R$ 45.16 ± 1.57 |
| Cold-route CV | R² 0.8690 ± 0.0457, RMSE R$ 123.48 ± 18.62 |
| 90% empirical interval | log-residual 5th–95th percentile: -0.2395 to 0.2564 as log(predicted) − log(actual), so the interval is about 0.77× to 1.27× of the point prediction. Held-out coverage 88.0% (431 of 490 cells), 71.4% to 99.0% by fold |
| Serving behaviour | A known cell returns the exact price without an interval. Anything else returns the fallback price, an interval and `price_source`. An unknown route needs distance and time from the caller |
| Guard rails | Fallback predictions are clipped to [0.5 × min price, 2 × max price]. Unknown cabin or agency is rejected with 422 |


## 4.6 Limitations of the flight model

- **Simulated, deterministic data.** Warm-cell exactness is memorisation. On a new route, expect an RMSE of about R$ 123 (MAPE 11.8%, 7.7% to 15.3% by fold). That error belongs to this synthetic table and does not describe real airline pricing.
- **No demand, seasonality, booking window, competitor or user signal** exists in the data. A real pricing model would need them.
- **Small cell-level sample:** 70 routes, 9 cities, 490 cells. Cold-route fold RMSE ranges widely (SD R$ 18.6 across folds).
- **Two missing ordered pairs** (Rio ↔ Salvador): the fallback needs distance and time from the caller. Its nominal 90% interval covered 88.0% of held-out cells and only 71.4% on the weakest fold.
- **Currency and units are assumed** (BRL, km, hours). Every user-facing output says so.
- **Distance and time cannot be separated from route effects**, and the fallback reacts to distance only mildly.

> **What the flight model is and is not**
>
> It is an exact quote tool for the 490 known (route, cabin, agency) cells, and a tested fallback for unseen cells and routes that returns an interval and says where the price came from. It does not forecast market prices or optimise revenue, and it is no evidence about real airline pricing.


# 5. Gender classification (recorded label)


## 5.1 Framing and ethics

The `users` table records `gender` as `female` (448), `male` (452) or `none` (440). The brief asks for a classifier that categorises a user's gender. I treat this as a **technical exercise on the recorded label**. `none` (*undisclosed / not stated*) is a valid third class and not an error to fix, and the model makes no claim about a person's gender identity.

> **Ethical caveat: read before using this model**
>
> Company and age carry almost no signal (Section 3.2), so the classifier learns **first-name patterns**. Names are proxies shaped by culture, language and stereotypes. The model will be wrong for many people, and using it for consequential decisions (hiring, credit, pricing, access, profiling) is ethically and legally unsafe. The API returns class probabilities, a confidence band, a `none`/undisclosed outcome and this caveat. A production system should collect self-reported data with consent and offer ‘prefer not to say’.


## 5.2 Models and results

I compare four classifiers on the same stratified 80/20 split (1,072 train / 268 test users, seed 42). The first always predicts the majority class. The second uses age and company with logistic regression. The third uses only the first name, as character TF-IDF with logistic regression. The fourth, which I selected, combines **first name, company and age** (`char_wb` 2–4-grams, `min_df=2`, sublinear TF, `C=4.0`, `class_weight=balanced`). It is also evaluated with 5-fold stratified cross-validation.

**Table 11. Gender classifier comparison on the 268-user holdout (3-class).**

| Key | Model | Accuracy | Macro F1 | Weighted F1 | Log loss |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `majority` | Baseline: majority class | 0.3358 | 0.1676 | 0.1688 | 23.9394 |
| `demographics` | Baseline: age + company | 0.3806 | 0.3459 | 0.3453 | 1.0986 |
| `name_only` | First name only (char TF-IDF + LR) | 0.5299 | 0.5176 | 0.5192 | 0.8976 |
| `full` | First name + company + age (selected) | 0.5597 | 0.5485 | 0.5500 | 0.8950 |

*Majority baseline: 0.3358. Selected model 5-fold CV: accuracy 0.5351 ± 0.0308, macro F1 0.5239 ± 0.0312.*

![Figure 23. Gender model comparison: first-name features drive the lift from 33.6% to 56.0%, while age and company alone reach only 38.1%.](figures/fig_22_gender_model_comparison.png)

*Figure 23. Gender model comparison: first-name features drive the lift from 33.6% to 56.0%, while age and company alone reach only 38.1%.*

The selected model reaches **56.0% accuracy** and 0.549 macro F1 on the holdout, against a 33.6% majority baseline. The first name alone is close behind (53.0%), while age and company alone reach 38.1%, so the signal is the name. The 5-fold CV estimate is 53.5% ± 3.1%, which makes the holdout result a little optimistic but within one standard deviation.

**Table 12. Per-class holdout performance of the selected classifier.**

| Class | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| `female` | 0.655 | 0.611 | 0.632 | 90 |
| `male` | 0.598 | 0.744 | 0.663 | 90 |
| `none` | 0.389 | 0.318 | 0.350 | 88 |

*`none` is the hardest class: undisclosed users still have gendered-looking names, so the model often assigns them to male or female.*

![Figure 24. Confusion matrix and per-class scores: male recall is high (0.74), `none` recall is low (0.32), and `none` predictions have low precision.](figures/fig_23_gender_confusion.png)

*Figure 24. Confusion matrix and per-class scores: male recall is high (0.74), `none` recall is low (0.32), and `none` predictions have low precision.*

**Male/female only.** Without `none` (900 users, 180 in the holdout), the same pipeline reaches **86.7% accuracy** and macro F1 0.867 against a 50% baseline (5-fold CV 88.9% ± 2.6%). The model is essentially a name-based male/female classifier, and the 3-class result is lower mainly because `none` is close to unpredictable. The API and this report always use the 3-class model, because `none` is the recorded label for 440 users.


## 5.3 Confidence and calibration

![Figure 25. Confidence and accuracy on the holdout. Accuracy is highest in the top confidence bin but does not rise steadily, and `none` users often receive confident wrong labels.](figures/fig_24_gender_confidence.png)

*Figure 25. Confidence and accuracy on the holdout. Accuracy is highest in the top confidence bin but does not rise steadily, and `none` users often receive confident wrong labels.*

Confidence (the maximum predicted probability) is only a rough guide to accuracy. The nine holdout calls below 0.45 are right 22% of the time and the 60 calls above 0.75 are right 63% of the time, but between those bins accuracy moves up and down (59%, 49%, 58%). About 17% of the calls have a confidence below 0.5. The API therefore returns `confidence` and a `confidence_band` (`low`/`medium`/`high`), and I recommend abstaining when the band is low or the label is `none`.


## 5.4 Limitations and responsible-use guidance

- **A proxy only.** The model learns name-to-label associations in a simulated dataset. It does not measure gender identity, and it will fail for names it has not seen or that carry several labels.
- **`none` is near chance.** Recall 0.32 means most undisclosed users are given a male or female label, which looks more certain than it is.
- **Small sample and synthetic names.** There are 1,340 users with 616 unique first names, and the CV standard deviation is about 3 percentage points.
- **Not for consequential decisions.** Do not use it for hiring, credit, insurance, pricing, access control, content targeting or any decision with legal effect. Prefer self-reported, consented data and offer ‘prefer not to say’.
- **Privacy.** The API does not log the raw name for gender calls, only company and age.


# 6. Hotel recommendation


## 6.1 Data reality and model design

The hotel table has 40,552 bookings from 1,310 users across 9 hotels in 9 places (one hotel per place), with fixed nightly prices. As Section 3.3 shows, choices are close to uniform, and two signals remain. **User history** helps a little, because users return to some hotels slightly more often than chance. **Company eligibility** helps to exclude options, because some company × hotel pairs never occur.

**Model.** For user *u* and hotel *h*, `score(u,h) = 0.50·P(h | user history) + 0.30·P(h | popularity) + 0.20·P(h | company)`, multiplied by a **company-eligibility mask** (zero for hotels the company has never booked). `P(h | user)` uses smoothed history counts `(n(u,h) + α·P(h)) / (n(u) + α)` with α = 3, `P(h)` is Laplace-smoothed global popularity, and `P(h | company)` is the company's share of stays. A month prior was in the search grid but received weight 0. I chose the weights and the mask on each user's second-to-last booking (validation) by NDCG@3 and evaluated them once on the last booking (test).


## 6.2 Evaluation protocol

The split follows time within each user. The test set is the last booking (1,310 users, of whom 22 have no history and fall back to the priors), the validation set is the second-to-last booking (1,288 users), and training uses all earlier bookings. The baselines are global popularity, the company prior, user history, and item-item cosine collaborative filtering. The metrics are Hit@1, Hit@3, MRR@3, NDCG@3 and catalogue coverage@3. For significance I use a McNemar exact test against popularity and a 100-iteration **within-user permutation test**. It shuffles each user's booking order, rebuilds the priors and evaluates again. This shows whether the last booking is more predictable than a random earlier booking of the same user.


## 6.3 Results and significance

**Table 13. Recommender comparison: validation (second-to-last booking) and test (last booking).**

| Method | Val Hit@1 | Val Hit@3 | Test Hit@1 | Test Hit@3 | Test MRR@3 | Test NDCG@3 | Coverage@3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Popularity | 0.118 | 0.341 | 0.126 | 0.352 | 0.221 | 0.255 | 0.333 |
| Company prior | 0.128 | 0.370 | 0.127 | 0.339 | 0.215 | 0.247 | 0.889 |
| User history | 0.112 | 0.366 | 0.128 | 0.388 | 0.234 | 0.273 | 1.000 |
| Item-item CF | 0.102 | 0.325 | 0.109 | 0.341 | 0.208 | 0.242 | 0.889 |
| Hybrid (selected) | 0.117 | 0.369 | 0.126 | 0.399 | 0.238 | 0.279 | 1.000 |

*Weights selected on validation NDCG@3: history 0.50, popularity 0.30, company 0.20, month 0.00, company mask on. Coverage@3 = share of the 9 hotels that appear in any user's top 3.*

![Figure 26. Recommender baselines on the test holdout. The hybrid lifts Hit@3 (39.9% vs 35.2%) but not Hit@1, and item-item CF is worse than popularity.](figures/fig_25_recommender_baselines.png)

*Figure 26. Recommender baselines on the test holdout. The hybrid lifts Hit@3 (39.9% vs 35.2%) but not Hit@1, and item-item CF is worse than popularity.*

**Table 14. Significance checks for the selected hybrid recommender.**

| Check | Metric | Observed | Null / comparison | p-value |
| :--- | :--- | ---: | ---: | ---: |
| McNemar exact (hybrid vs popularity) | Hit@3 | 0.3985 | popularity 0.3519 | 0.008 |
| Within-user permutation (100 shuffles) | Hit@1 | 0.1260 | 0.1226 ± 0.0077 | 0.37 |
| Within-user permutation | Hit@3 | 0.3985 | 0.3756 ± 0.0119 | 0.03 |
| Within-user permutation | MRR@3 | 0.2380 | 0.2281 ± 0.0085 | 0.09 |
| Within-user permutation | NDCG@3 | 0.2789 | 0.2657 ± 0.0092 | 0.05 |

*McNemar: hybrid wins 287 users where popularity wins 226 (tie: the rest).*

![Figure 27. Permutation test: observed Hit@3 sits at the edge of the within-user chance distribution (p = 0.03), while Hit@1 cannot be told apart from chance (p = 0.37).](figures/fig_26_recommender_lift_null.png)

*Figure 27. Permutation test: observed Hit@3 sits at the edge of the within-user chance distribution (p = 0.03), while Hit@1 cannot be told apart from chance (p = 0.37).*

**Reading the numbers.** The hybrid improves Hit@3 from 35.2% to 39.9%, MRR@3 from 0.221 to 0.238 and NDCG@3 from 0.255 to 0.279. McNemar against popularity gives p = 0.008. Hit@1 is unchanged (12.6% vs 12.6%). The stricter permutation test gives p = 0.03 for Hit@3, 0.05 for NDCG@3, 0.09 for MRR@3 and 0.37 for Hit@1, which is borderline evidence of a user-specific signal. Item-item CF is worse than popularity (Hit@3 0.341), and the month prior adds nothing. In a product I would use this as a **starting list** built from popularity, company eligibility and the user's own history, show some other hotels as well, and collect real preference data.


## 6.4 Why the signal is weak, and an example

![Figure 28. Why personalisation is hard here: hotel popularity is nearly uniform and user-level concentration barely exceeds random.](figures/fig_27_recommender_signal.png)

*Figure 28. Why personalisation is hard here: hotel popularity is nearly uniform and user-level concentration barely exceeds random.*

The dataset records only which hotel was booked. It has no ratings, no prices of the alternatives, no trip purpose, no lead time and no stated preferences. With nine almost equally likely options and about 30 bookings per user, a user's history is a noisy estimate of a weak preference. The company mask reflects a real constraint in the data. It removes options that never occur and keeps the suggestions sensible, although it does not change the test metrics, because no test booking violates it.

```text
Example (user 0, top 3; full response in models/prediction_examples.json):
  #1  Hotel K   · Salvador (BH)        · R$  263.41/night · score 0.186
      You have stayed at Hotel K 7 times; popular with 4You travellers (13% of their stays)
  #2  Hotel BD  · Natal (RN)           · R$  242.88/night · score 0.133
      You have stayed at Hotel BD 4 times; popular with 4You travellers (12% of their stays)
  #3  Hotel AF  · Sao Paulo (SP)       · R$  139.10/night · score 0.133
      You have stayed at Hotel AF 4 times; popular with 4You travellers (12% of their stays)
```

The response includes a readable reason, the score components (user stays, popularity share, company share), the user's history, the weights, the model version and the caveat. A `place` filter returns the single hotel in that destination, and users without history get popularity and the company prior.


# 7. MLOps architecture and implementation

The main part of the brief is putting the models into production. The system has four layers (data, models, serving, platform), and monitoring feeds back into retraining. Figure 29 shows the architecture. Solid boxes were run. Dashed boxes are complete files that I checked statically and have not run.

![Figure 29. MLOps architecture. Solid = run and tested on this computer. Dashed = implemented and checked statically (Docker, Kubernetes, Jenkins and the Airflow scheduler).](figures/fig_29_architecture.png)

*Figure 29. MLOps architecture. Solid = run and tested on this computer. Dashed = implemented and checked statically (Docker, Kubernetes, Jenkins and the Airflow scheduler).*


## 7.1 Repository map

**Table 15. Repository components.**

| Component | Path | Purpose |
| :--- | :--- | :--- |
| Reusable package | `src/voyage/` | `data`, `regression`, `classification`, `recommender`, `monitoring`, `tracking`, `pipeline_tasks`, `plotting`, `architecture`, `config` |
| Training entry point | `scripts/train_all.py` | Evaluate, fit, save models, log MLflow runs, write metadata and examples |
| Local pipeline runner | `scripts/run_pipeline.py` | Executes the same five task functions as the Airflow DAG without Airflow |
| REST API | `api/app.py` | Flask app factory + WSGI entry point (`api.app:app`) |
| Streamlit app | `streamlit_app/app.py` | Five-tab app over the same saved models |
| Artifacts | `models/` | 3 joblib models, price/route tables, metrics CSVs, metadata, audit, examples, MLflow ledger, promotion report |
| Containers | `mlops/Dockerfile`, `mlops/docker-compose.yml` | Multi-target API and Streamlit images, healthchecks, non-root |
| Kubernetes | `mlops/k8s/` | Namespace, ConfigMap, API + app Deployments/Services, HPA 2–6, Kustomize |
| Orchestration | `mlops/dags/voyage_training_dag.py` | Airflow TaskFlow DAG, daily 02:00 UTC |
| CI/CD | `mlops/jenkins/Jenkinsfile` | Declarative pipeline: validate → train → test → build → push → deploy → smoke test |
| Tests | `tests/` | 77 tests: models, API contract, MLOps artifacts, DAG, Streamlit AppTest |
| Static checks | `scripts/validate_mlops_artifacts.py` | 86 checks of the Docker, Compose, Kubernetes, Airflow and Jenkins files |
| Run evidence | `docs/verification/` | Screenshots, API benchmark, rendered Kubernetes objects |


## 7.2 Experiment tracking and model registry (MLflow)

MLflow 3.19 runs locally with a SQLite backend (`mlflow/mlflow.db`) and an artifact store (`mlflow/artifacts/`). The experiment `voyage-analytics-mlops` holds six runs. Three are comparison runs (HistGradientBoosting, Random Forest, Gradient Boosting) and three are candidates for production (flight-price Ridge, gender classifier, hotel recommender). Each run logs parameters, metrics, artifacts and tags such as author, model version, dataset SHA-256 and stage. The two scikit-learn pipelines are logged as MLflow models and registered as `voyage-flight-price-fallback` v1 and `voyage-gender-classifier` v1. The combined flight model, the price and route tables and the custom recommender are logged as artifacts. The file `models/mlflow_runs.json` lists run IDs, experiment ID and registry versions.

**Table 16. MLflow runs in experiment `voyage-analytics-mlops` (see `mlflow_ui.png`).**

| Run | Run ID | Status | Cold-route RMSE | Cold-route R² | Cold-cell RMSE | Gender acc. | Gender macro F1 | Rec Hit@3 | Rec NDCG@3 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hotel-recommender | `dc5fb55952…` | FINISHED | - | - | - | - | - | 0.399 | 0.279 |
| gender-classifier | `572d5e2bf4…` | FINISHED | - | - | - | 0.560 | 0.549 | - | - |
| flight-price-ridge | `c68504587b…` | FINISHED | 123.485 | 0.869 | 45.158 | - | - | - | - |
| flight-price-gbr_full | `76fc4b3ec2…` | FINISHED | 156.225 | 0.790 | 54.083 | - | - | - | - |
| flight-price-rf_full | `bf3715f612…` | FINISHED | 162.525 | 0.773 | 76.169 | - | - | - | - |
| flight-price-hgb_full | `935b838db3…` | FINISHED | 130.580 | 0.848 | 51.428 | - | - | - | - |

*Comparison runs log metrics and parameters only. Production-candidate runs also log models and artifacts. Registry: voyage-flight-price-fallback v1 (READY), voyage-gender-classifier v1 (READY).*

![Figure 30. MLflow UI: the six tracking runs of experiment voyage-analytics-mlops (local server backed by SQLite).](../docs/verification/screenshots/mlflow_ui.png)

*Figure 30. MLflow UI: the six tracking runs of experiment voyage-analytics-mlops (local server backed by SQLite).*


## 7.3 REST API (Flask + Waitress)

The API is a Flask app factory (`create_app`) with a module-level `app = create_app()` for `flask --app api.app run` and Waitress. It loads the files in `models/`, validates requests strictly, returns a request ID and the latency of each request, and appends one JSON line per prediction. The full contract is in `docs/API_REFERENCE.md`, and Table 17 summarises the routes.

**Table 17. REST API endpoints.**

| Endpoint | Method | Purpose | Success | Errors |
| :--- | :--- | :--- | :--- | :--- |
| `/` | GET | Service card and endpoint index | 200 | - |
| `/health` | GET | Liveness/readiness, 503 if a model file is missing | 200 | 503 |
| `/api/v1/metadata` | GET | Model versions, features, coverage, metrics, caveats | 200 | 503 |
| `/api/v1/predict/flight-price` | POST | One flight price (table lookup or fallback) | 200 | 400, 422 |
| `/api/v1/predict/flight-price/batch` | POST | 1–1,000 flights in one call | 200 | 400, 422 |
| `/api/v1/predict/gender` | POST | Recorded gender label + probabilities + caveat | 200 | 400, 422 |
| `/api/v1/recommend/hotels` | POST | Top-K hotels for a user, optional place filter | 200 | 400, 404, 422 |
| `/api/v1/monitoring/summary` | GET | Prediction-log summary + drift report | 200 | - |

![Figure 31. Requests and replies captured from the running Waitress server, with a sample for every endpoint, the latency benchmark and error handling. The full page is docs/verification/api_live_evidence.html.](../docs/verification/screenshots/api_live.png)

*Figure 31. Requests and replies captured from the running Waitress server, with a sample for every endpoint, the latency benchmark and error handling. The full page is docs/verification/api_live_evidence.html.*

**Table 18. Live API latency benchmark: 40 calls per endpoint through Waitress on localhost.**

| Endpoint | Calls | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GET /health | 40 | 15.89 | 18.46 | 27.51 | 28.31 |
| GET /api/v1/metadata | 40 | 14.55 | 16.44 | 23.98 | 25.96 |
| POST /api/v1/predict/flight-price (known) | 40 | 15.97 | 15.30 | 30.46 | 31.74 |
| POST /api/v1/predict/flight-price (unseen cell) | 40 | 20.94 | 19.85 | 34.66 | 42.71 |
| POST /api/v1/predict/flight-price (unseen route) | 40 | 21.58 | 25.64 | 36.37 | 39.28 |
| POST /api/v1/predict/flight-price/batch | 40 | 27.03 | 30.98 | 40.65 | 64.83 |
| POST /api/v1/predict/gender | 40 | 21.10 | 25.64 | 35.01 | 36.85 |
| POST /api/v1/recommend/hotels | 40 | 19.71 | 22.04 | 34.71 | 40.61 |

*Includes HTTP, JSON and WSGI overhead on localhost. One caller at a time, so this is not a load test. A known cell is a dictionary lookup, while the fallback needs one scikit-learn pipeline call.*

![Figure 32. In-process API latency (Flask test client, 40 calls per endpoint). Known-cell lookup is fastest, and fallback and batch calls still take tens of milliseconds.](figures/fig_30_api_latency.png)

*Figure 32. In-process API latency (Flask test client, 40 calls per endpoint). Known-cell lookup is fastest, and fallback and batch calls still take tens of milliseconds.*

- **Validation:** only listed fields are accepted (typos give 400), other errors have their own 422 codes (`missing_field`, `unsupported_value`, `unknown_route`, `invalid_route`, `invalid_number`), and city, cabin and agency match in any letter case. The body limit is 2 MB and the batch limit is 1,000 items.
- **Observability:** every reply has `meta.request_id`, `meta.latency_ms` and `meta.service_version`, plus an `X-Request-ID` header. The JSONL log stores endpoint, inputs, price and source, latency, model version and status. Gender calls log company and age but not the raw name.
- **Safety:** models are loaded once and cached, and a logging failure never breaks a prediction. `/health` loads all three models and returns 503 when one is missing or cannot be loaded. An unknown user gives 404. Fallback prices are clipped to a plausible band.
- **Not implemented:** authentication or API keys, rate limiting, TLS and versioned request schemas. In production these belong at a gateway, and Section 10 lists them as future work.


## 7.4 Streamlit application

The Streamlit app (`streamlit_app/app.py`) uses the same saved models and has five tabs. **Flight price** takes route, cabin and agency and shows whether the price is exact or predicted, the 90% interval, and the other prices of the route. **Gender classifier** shows probabilities, a confidence band, per-class metrics and the ethical caveat. **Hotel recommender** shows ranked hotels with reasons and score components, the user's history and a place filter. **Monitoring & tracking** shows metrics, MLflow runs, the drift table and a summary of the prediction log. **About & limits** explains the data and its limits. Streamlit's `AppTest` harness tests the app, and I took the screenshots below from a running server.

![Figure 33. Streamlit, flight-price tab: result card with an exact table price, source label, route table and chart. The strip at the top shows five main metrics, including 100% warm-cell exactness.](../docs/verification/screenshots/streamlit_flight_price.png)

*Figure 33. Streamlit, flight-price tab: result card with an exact table price, source label, route table and chart. The strip at the top shows five main metrics, including 100% warm-cell exactness.*

![Figure 34. Streamlit, gender tab: predicted label, confidence band, class probabilities, per-class metrics, confusion matrix and the ethical caveat.](../docs/verification/screenshots/streamlit_gender.png)

*Figure 34. Streamlit, gender tab: predicted label, confidence band, class probabilities, per-class metrics, confusion matrix and the ethical caveat.*

![Figure 35. Streamlit, hotel recommender tab: ranked cards with reasons and score components, user history and test-holdout comparison.](../docs/verification/screenshots/streamlit_recommender.png)

*Figure 35. Streamlit, hotel recommender tab: ranked cards with reasons and score components, user history and test-holdout comparison.*

![Figure 36. Streamlit, monitoring tab: main metrics, MLflow runs, drift PSI table and prediction-log summary.](../docs/verification/screenshots/streamlit_monitoring.png)

*Figure 36. Streamlit, monitoring tab: main metrics, MLflow runs, drift PSI table and prediction-log summary.*


## 7.5 Containerisation (Docker)

`mlops/Dockerfile` builds two images: `api` (Flask and Waitress, port 8000) and `streamlit` (port 8501). Both start from `python:3.13-slim`, install pinned packages from `requirements-api.txt` or `requirements-streamlit.txt`, run as non-root uid/gid 10001 and define a `HEALTHCHECK`. They copy only what they need: `src/`, `api/` or `streamlit_app/`, and the model files. `mlops/docker-compose.yml` builds both targets, connects the health checks and mounts a `logs/` volume. `.dockerignore` keeps the build context small and excludes data, notebooks, reports, MLflow and secrets.

```text
# Build and run (start Docker Desktop first)
docker build -f mlops/Dockerfile --target api -t voyage-analytics-api:1.0.0 .
docker build -f mlops/Dockerfile --target streamlit -t voyage-analytics-app:1.0.0 .
docker compose -f mlops/docker-compose.yml up --build -d
curl http://127.0.0.1:8000/health
# or: docker run --rm -p 8000:8000 -v "$PWD/logs:/app/logs" voyage-analytics-api:1.0.0
```

**Status.** The images have **not been built**. The Dockerfile, the Compose file, the pinned packages, the non-root user, the health checks and the target names are covered by `scripts/validate_mlops_artifacts.py` (86 checks) and `tests/test_mlops_artifacts.py`. The review found one fault that would have broken the container. The fitted models are stored with pandas string columns that need `pyarrow`, and the API image did not install it. It is now pinned in `requirements-api.txt`, and I tested the API against exactly that package list outside Docker.


## 7.6 Kubernetes (scalability)

**Table 19. Kubernetes resources in `mlops/k8s/` (Kustomize).**

| Resource | Name | Key settings |
| :--- | :--- | :--- |
| Namespace | `voyage-analytics` | Pod Security `restricted` label |
| ConfigMap | `voyage-analytics-config` | Model dir, prediction-log path, logging flag, model version |
| Deployment (API) | `voyage-analytics-api` | 2 replicas, RollingUpdate (maxUnavailable 0, maxSurge 1), startup/readiness/liveness probes on `/health`, requests 100m/256Mi, limits 500m/512Mi, non-root 10001, seccomp RuntimeDefault, read-only root FS, drop ALL capabilities, emptyDir logs + tmp, topology spread |
| Service (API) | `voyage-analytics-api` | ClusterIP, port 80 → targetPort 8000 |
| HorizontalPodAutoscaler | `voyage-analytics-api` | 2 → 6 replicas on 70% CPU utilisation, with scale-up/down stabilisation windows |
| Deployment (app) | `voyage-analytics-app` | 1 replica, probes on `/_stcore/health`, read-only root FS, HOME=/tmp, 150m/384Mi → 750m/1Gi |
| Service (app) | `voyage-analytics-app` | ClusterIP, port 8501 |

```text
# Dry-run / deploy (requires a Kubernetes context)
kubectl apply -k mlops/k8s
kubectl -n voyage-analytics rollout status deployment/voyage-analytics-api
kubectl -n voyage-analytics port-forward svc/voyage-analytics-api 8080:80
curl http://127.0.0.1:8080/health
```

**Status.** The manifests have **not been applied to a cluster**. `kubectl kustomize mlops/k8s` renders all 7 resources without errors (saved to `docs/verification/kubectl_kustomize.yaml`), and the static validator checks replicas, probes, resources, security context, HPA targets and Kustomize references. The HPA uses CPU only. The Python process holds a steady amount of memory with or without traffic, so a memory target would keep extra replicas while the API is idle.


## 7.7 Workflow orchestration (Apache Airflow)

`mlops/dags/voyage_training_dag.py` defines a TaskFlow DAG called `voyage_training_pipeline`. It runs daily at 02:00 UTC without catchup, with at most one active run, task retries and a 45-minute training timeout. `notify` always runs last and fails the run unless the decision is promote. The task bodies live in `src/voyage/pipeline_tasks.py`, so the same code also runs locally without Airflow.

**Table 20. Airflow DAG tasks and their behaviour.**

| Task | What it does | Output / gate |
| :--- | :--- | :--- |
| `ingest_data` | Confirms the three CSVs exist and records sizes and SHA-256 hashes | Ingest dict with hashes |
| `validate_data` | Full audit + 11 data contracts (row counts, missing/dupes, linkage, 490 deterministic cells, hotel total identity, one hotel per place) | `models/data_audit.json`, raises on failure |
| `train_models` | Calls `scripts/train_all.py`, which evaluates, fits and saves all three models and logs to MLflow when the server answers | Models, metrics, metadata, examples |
| `evaluate_and_promote` | Applies promotion gates to the recorded metrics and artifacts | `models/promotion_report.json` (promote/hold) |
| `notify` | Records the outcome in `logs/pipeline_run.json`, can POST to `VOYAGE_NOTIFY_WEBHOOK`, raises when the decision is not promote | Run summary, webhook status, red run on hold |

**Promotion gate** (thresholds in `PROMOTION_THRESHOLDS`). The gate requires cold-route RMSE ≤ R$ 150 and R² ≥ 0.80, cold-cell R² ≥ 0.95, all warm cells exact, gender holdout accuracy and macro F1 ≥ 0.50, recommender Hit@3 at least equal to popularity, and all model files present. On the delivered models it returns **promote** (`models/promotion_report.json`). It has three limits. The thresholds are fixed, so the gate does not compare with the previous model. Training writes to `models/` before the gate, so a held candidate has to be replaced from the last promoted version. The registry version is created during training, without an alias such as champion.

> **Airflow: what was and was not run**
>
> Airflow does not support Windows directly, so it needs a Linux container, and I have **not run the scheduler**. I did two other checks. The DAG file was imported with the Airflow 3.4.1 packages, which confirmed five tasks in one chain, the daily 02:00 UTC schedule and the trigger rule. The same five task functions run through `scripts/run_pipeline.py`, which the test suite covers. `mlops/airflow/Dockerfile` is a container definition for a local scheduler test and has not been built.

```text
# Local execution of the DAG task functions (needs the three CSV files, no Airflow)
python scripts/run_pipeline.py                  # ingest -> validate -> train -> promote -> notify
python scripts/run_pipeline.py --skip-train     # reuse saved models, re-run gate + notify
python scripts/run_pipeline.py --no-mlflow      # skip MLflow logging
```


## 7.8 CI/CD (Jenkins)

`mlops/jenkins/Jenkinsfile` is a declarative pipeline with 11 stages. Push and deploy run only on the `main` branch and with the parameters `PUSH_IMAGE` and `DEPLOY`. Credentials come from the Jenkins credential store (`voyage-registry`, `voyage-kubeconfig`), and no secrets are committed. The smoke test port-forwards the deployed Service, then calls `/health` and one flight-price prediction. The data stages need the three CSV files in `data/`, so a real Jenkins job must fetch them first.

**Table 21. Jenkins pipeline stages.**

| Stage | Actions | Runs when |
| :--- | :--- | :--- |
| Checkout | `checkout scm`, Python and commit check | Always |
| Install dependencies | Create venv, install pinned `requirements.txt` | Always |
| Static validation | `compileall`, `validate_mlops_artifacts.py` (86 checks) | Always |
| Validate data contracts | `pipeline_tasks.validate_data()` | Always |
| Train, track & evaluate | `scripts/train_all.py`, then `scripts/run_pipeline.py --skip-train` for the gate | Always |
| Tests | `pytest -q tests` (77 tests), JUnit report | Always |
| Build images | Docker build `api` and `streamlit` targets | Always |
| Push images | Login, tag, push to registry | main + `PUSH_IMAGE` |
| Deploy to Kubernetes | `kustomize edit set image`, `kubectl apply -k`, rollout status for API and app | main + `DEPLOY` |
| Smoke test | Port-forward Service, `/health` + flight-price POST | main + `DEPLOY` |
| Archive artefacts | Reports, figures, models, promotion report, MLflow DB, verification | Always |

**Status.** The pipeline has **not been run in Jenkins**. The static checks cover all 11 stages, the branch and parameter conditions, the credential bindings, the kustomize, rollout and smoke-test commands, the bash shebangs, balanced braces and hardcoded secrets. The Python stages use commands that also run locally. The image build, push, deploy and smoke-test stages have not been run anywhere.


## 7.9 Monitoring: drift, latency and quality gates

I demonstrate monitoring on a simulated time split (reference: before 2022-01-01, current: from 2022) and on the prediction log of the live API. Figure 37 shows the PSI results. Distance, time, price, cabin, agency, stay length and hotel mix are all stable (PSI < 0.01). Calendar **month** shows a moderate shift (PSI ≈ 0.24), because the two windows cover different calendar spans and volumes. It is a coverage effect and no sign of price drift. In production the same functions would compare a rolling reference window with live inputs.

![Figure 37. PSI drift check on a simulated time split. All features are stable (PSI < 0.01) except calendar month (0.24, moderate), which reflects coverage.](figures/fig_28_drift.png)

*Figure 37. PSI drift check on a simulated time split. All features are stable (PSI < 0.01) except calendar month (0.24, moderate), which reflects coverage.*

**Table 22. Monitoring signals, thresholds and actions.**

| Signal | How it is computed | Proposed threshold / action |
| :--- | :--- | :--- |
| Traffic & latency | JSONL prediction log → per-endpoint counts, p50/p95, max | p95 > 500 ms → investigate, p95 > 1 s → page |
| Data drift | PSI on distance, time, price, cabin, agency, month, hotel mix | PSI > 0.10 watch, > 0.25 trigger retrain/investigation |
| Model quality | DAG recomputes cold-route RMSE/R², gender accuracy/F1, recommender Hit@3/NDCG | Fixed thresholds in the gate today. Proposed: > 10% worse than the current model → hold |
| Error rate | HTTP 4xx/5xx counts in logs / access layer | > 2% 5xx or rising 4xx → alert |
| Ground truth (future) | Delayed actual price / cancelled booking / click feedback | Rolling MAE, calibration, business KPI (not available in this dataset) |

`model_metadata.json` stores the drift table, model metrics and caveats, `promotion_report.json` the gate decision, `logs/pipeline_run.json` the latest run outcome and `docs/verification/api_benchmark.json` the latency benchmark. The `notify` task can POST to `VOYAGE_NOTIFY_WEBHOOK` (Slack, Teams or PagerDuty). It is not connected to a real alert channel in this project.


# 8. Checks and reproducibility

I checked the results in three ways. The test suite reloads the saved models and compares their scores with the recorded metrics. A static validator reads every deployment file. The API, the app and the MLflow server were started and used, and the screenshots come from those runs. Table 23 separates what was run from what was only checked statically.

**Table 23. What was run and what was only checked statically.**

| Layer | Check | Evidence | Result |
| :--- | :--- | :--- | :--- |
| Notebook | Executed from start to end with `nbclient` | `notebooks/Voyage_Analytics_MLOps.ipynb` | 0 error outputs, 48 code + 54 markdown cells, 37 inline images (31 figures + 6 screenshots) |
| Tests | `pytest -q tests` (models, API, MLOps files, DAG, Streamlit AppTest) | `tests/` | 77 passed with the three CSV files in `data/`. Without them 74 pass and 3 data tests are skipped |
| Models | 490/490 price cells exact, cold-cell and cold-route scores recomputed and matched to metadata | `models/model_metadata.json`, `models/regression_metrics.csv` | Match |
| API | Contract tests with the Flask test client, live Waitress HTTP benchmark (40 calls/endpoint) | `docs/verification/api_benchmark.json`, `api_live.png` | Pass, median 15–31 ms, p95 24–41 ms on localhost |
| Streamlit | AppTest harness, live server with five screenshots | `docs/verification/screenshots/streamlit_*.png` | Pass |
| MLflow | Live server tracking + model registry: 6 runs, 2 versions | `mlflow/mlflow.db`, `mlflow/artifacts/`, `mlflow_ui.png` | Executed |
| Airflow | DAG structure, all 5 task functions executed locally | `scripts/run_pipeline.py`, `models/promotion_report.json` | Tasks executed locally, DAG imported with Airflow 3.4.1, scheduler not run |
| Docker | Dockerfile/Compose static checks, images not built | `scripts/validate_mlops_artifacts.py` (86 checks) | Static only |
| Kubernetes | YAML parse, static schema checks, `kubectl kustomize` render (7 resources), not applied | `docs/verification/kubectl_kustomize.yaml` | Static only |
| Jenkins | Pipeline structure/security static checks, not run | `scripts/validate_mlops_artifacts.py` | Static only |
| Data | SHA-256 hashes vs provenance | `scripts/prepare_data.py --verify` | Pass |


## 8.1 Reproducibility

- **Environment:** Python 3.13.5 in a virtual environment, with exact versions in `requirements.txt`, `requirements-api.txt` and `requirements-streamlit.txt`. MLflow 3.19 and Streamlit 1.68 change quickly, so later versions may need small adjustments.
- **Data:** `users.csv`, `flights.csv` and `hotels.csv` are not in the repository. `data/DATA_SOURCE.md` gives the source and the SHA-256 hashes, `python scripts/prepare_data.py --download` fetches them and `--verify` checks them.
- **Determinism:** `RANDOM_STATE = 42` for all splits, searches, permutation tests and models, so a new run reproduces the reported metrics.
- **Rebuild:** `python scripts/train_all.py` trains all models and logs to MLflow (about 3 minutes), and `python scripts/build_notebook.py` executes the notebook (about 2 minutes).


# 9. Limitations and risks


## 9.1 Data

- **Simulated dataset.** Travel Dataset – Datathon 2019 is synthetic, with fixed flight and hotel prices and near-uniform booking choices. The results do not describe real airline or hotel markets.
- **No demand, seasonality, booking window or competitor signal.** Prices never vary within a cell over 999 dates, quarterly means are flat, and month has no effect on hotel choice.
- **Small geography.** There are 9 cities, 70 directed routes (2 ordered pairs missing) and 9 hotels. The cold-route error of R$ 123 reflects route price levels that distance cannot explain.
- **Undocumented currency and units.** BRL, km and hours are assumptions.
- **Licence unclear.** Neither the course page nor the archive states a licence, so the raw CSVs are linked and not republished.
- **Volume decay.** Monthly volume falls sharply after 2020. The time-split drift check still shows stable features except calendar month (PSI 0.24).


## 9.2 Modelling

- **Warm-cell exactness is memorisation.** The scores that measure prediction are cold cell (R² 0.984, RMSE R$ 45) and cold route (R² 0.869 ± 0.046, RMSE R$ 123 ± 19).
- **The interval is not calibrated.** The 90% interval is an empirical cold-route residual range. Held-out coverage is 88.0% overall and 71.4% to 99.0% by fold, so some routes are covered much less than others.
- **Gender classification is a name-based proxy.** 3-class accuracy is 56.0% (macro F1 0.549) and `none` is near chance. It is not suitable for consequential decisions.
- **Weak recommender signal.** Hit@1 is flat against popularity. The Hit@3 lift is +4.7 pp with permutation p = 0.03, and NDCG has p = 0.05. The data has no stated preferences or ratings.
- **Uncertainty.** The tests use 490 cells, 268 holdout users and 1,310 bookings, and I report fold and CV standard deviations throughout. Ridge was selected on the same cold-route folds that are reported. The gender and hotel test sets were used once.


## 9.3 MLOps and operations

- **Four parts were not run.** The Docker build, the Kubernetes deployment, the Jenkins pipeline and the Airflow scheduler were only checked statically. The API, Streamlit, MLflow, the DAG task functions, the local runner and the tests were executed.
- **No authentication, rate limiting or TLS.** The API is an educational service. A production deployment needs gateway authentication, quotas, TLS and audit logging.
- **No canary or shadow traffic, feature store, batch scoring job or automatic rollback.** The MLflow registry and the Jenkins conditions give a manual path. Prediction logs live in each pod's own temporary volume, so the monitoring endpoint reports one pod at a time. Production needs a shared log store.
- **Privacy and retention.** Gender calls do not log raw names, but there is no retention or anonymisation policy and no consent flow. A real system needs them (GDPR/LGPD).
- **Monitoring uses a simulated split.** PSI thresholds and alert routing are proposals that have not been tried on live traffic, and the data has no feedback loop with true prices.


# 10. Recommendations and future work


## 10.1 Recommendations for the business

1. **Use the flight model to check quotes and to estimate new routes**, and do not base a pricing strategy on it. It is exact for known (route, cabin, agency) cells and has an RMSE of R$ 123 with a 90% interval on unseen routes. Always show the interval and the source label.
2. **Keep gender inference low-stakes and consent-based**, or remove it from decision paths. Offer ‘prefer not to say’, and never use it for pricing, credit, hiring or access.
3. **Use the hotel recommender as a starting list for new users**, reserve one place for exploration, and start collecting real preference data (price band, brand, location, trip purpose, ratings).
4. **Run the pipeline on a schedule:** nightly Airflow DAG, then the promotion gate, then the MLflow registry. Alert on PSI > 0.25, p95 latency > 500 ms, error rate > 2% or a metric more than 10% worse, and keep the previous model version for rollback.
5. **Do not present the results as real-market evidence.** The dataset is simulated and deterministic. What carries over is the MLOps system and the way it was tested.


## 10.2 Future work

- **Data:** real booking and price data with demand, seasonality, booking window, competitor fares and ancillary revenue, stated user preferences and ratings, more cities, and a documented licence.
- **Flight model:** hierarchical/Bayesian route-level pricing, gradient boosting with monotonic constraints, conformal prediction for calibrated intervals, online learning for new routes, anomaly detection on quotes.
- **Gender:** drop it or replace it with a consented, self-reported attribute. If it stays, run a fairness audit across name origins and tune the abstention threshold.
- **Recommender:** matrix factorisation or sequence models once real interaction volume exists, contextual bandits for exploration, and evaluation beyond Hit@k (conversion, revenue, diversity).
- **Serving:** authentication/API keys, rate limits, TLS, canary rollout, registry webhooks, feature store for batch/online parity, load testing (Locust/k6).
- **MLOps:** build and run the images, deploy to a cluster and run Airflow and Jenkins in containers. After that, add GitHub Actions, image scanning (Trivy) with an SBOM and signed images, a NetworkPolicy and Ingress with cert-manager, Prometheus/Grafana dashboards, retraining triggered by drift, and data versioning (DVC/LakeFS).
- **Governance:** model cards, data-retention policy, DPIA for the gender classifier, periodic fairness and drift audits.


# 11. Conclusion

I set out to build three travel models and put them into production. The most important findings were about the data. **Flight price is a deterministic 490-cell lookup table**, hotel prices are fixed per hotel, and booking choices are close to uniform. That changed the project. A random split would have given R² = 1.000 and meant nothing, so I evaluated the flight model on cold cells (R² 0.984, RMSE R$ 45) and cold routes (R² 0.869, RMSE R$ 123) and serve it as an exact table with a Ridge fallback and a 90% interval. The gender classifier reaches 56.0% accuracy on three classes by learning first-name patterns, and carries an ethical caveat. The hybrid recommender lifts Hit@3 to 39.9% from 35.2% for popularity, with borderline significance and no gain in Hit@1.

Around the models there is a tested Flask API and a Streamlit app, MLflow tracking with a model registry, drift and prediction-log monitoring, a local pipeline runner and 77 tests. All of these were run. The Dockerfile, the Kubernetes manifests, the Jenkins pipeline and the Airflow DAG are complete and checked statically, but the images were not built, nothing was deployed to a cluster, and neither Jenkins nor the Airflow scheduler was started.

> **What I would do next**
>
> Build the two images, run the containers and deploy them to a local cluster. That would replace the static checks with real runs, and it is the largest open item in this project.


# Appendix A. Repository structure

```text
voyage-analytics-mlops/
├── README.md                         Project overview, how to run, results, limitations
├── requirements.txt                  Full pinned environment (Python 3.13.5)
├── requirements-api.txt              Minimal Flask/Waitress image deps
├── requirements-streamlit.txt        Streamlit image deps
├── .gitignore · .dockerignore
├── data/DATA_SOURCE.md               Source, download steps, hashes (raw CSVs are not included)
├── notebooks/Voyage_Analytics_MLOps.ipynb        Executed notebook
├── src/voyage/                       config · data · plotting · regression · classification
│                                     recommender · monitoring · tracking · pipeline_tasks
│                                     architecture · __init__
├── api/app.py                        Flask API (8 endpoints, WSGI entry point api.app:app)
├── streamlit_app/app.py              5-tab Streamlit app
├── mlops/
│   ├── Dockerfile                    Multi-target: api + streamlit
│   ├── docker-compose.yml            Local serving stack
│   ├── k8s/                          namespace · configmap · deployment · service · hpa · streamlit · kustomization
│   ├── dags/voyage_training_dag.py   Airflow TaskFlow DAG
│   ├── airflow/Dockerfile            Airflow image for a local test (not built)
│   └── jenkins/                      11-stage Jenkinsfile and a Dockerfile for a local test (not built)
├── scripts/                          train_all · run_pipeline · predict_example · prepare_data
│                                     build_notebook
│                                     capture_screenshots · validate_mlops_artifacts
├── tests/                            test_models · test_api · test_mlops_artifacts · test_streamlit_app
├── models/                           joblib models · price/route tables · metrics CSVs
│                                     model_metadata.json · data_audit.json · prediction_examples.json
│                                     promotion_report.json · mlflow_runs.json / .csv
├── mlflow/                           mlflow.db (SQLite) · artifacts/
├── reports/                          Voyage_Analytics_MLOps_Report.md / .docx / .html / .pdf
│   └── figures/                      31 PNG figures
├── slides/                           Slides (pptx, pdf)
├── docs/
│   ├── MLOPS_WORKFLOW.md / .docx     Stage-by-stage workflow documentation with screenshots
│   ├── API_REFERENCE.md              Endpoint contract and examples
│   └── verification/                 screenshots/ · api_benchmark.json · api_live_evidence.html
│                                     kubectl_kustomize.yaml
└── logs/                             prediction log + pipeline run (created at run time)
```


# Appendix B. API reference (quick reference)

Base URL locally: `http://127.0.0.1:8000`. All POST endpoints require `Content-Type: application/json`. Every response contains `meta.request_id`, `meta.latency_ms`, `meta.service_version` and `meta.timestamp`, and the `X-Request-ID` header echoes the request ID. Full examples are in `docs/API_REFERENCE.md`.

```text
POST /api/v1/predict/flight-price
  {"from": "Aracaju (SE)", "to": "Brasilia (DF)", "flightType": "economic", "agency": "CloudFy"}
  -> {"prediction": {"price": 472.72, "price_source": "price_table", "known_cell": true, ...}}

  {"from": "Rio de Janeiro (RJ)", "to": "Salvador (BH)", "flightType": "economic",
   "agency": "CloudFy", "distance": 620, "time": 1.61}
  -> {"prediction": {"price": 763.30, "price_source": "model_fallback",
       "interval": {"low": 590.69, "high": 969.89, "level": 0.9}, ...}}

POST /api/v1/predict/flight-price/batch   {"items": [ ... up to 1,000 ... ]}
POST /api/v1/predict/gender               {"name": "Wilma Mcinnis", "company": "4You", "age": 48}
POST /api/v1/recommend/hotels             {"userCode": 0, "topK": 5, "place": "Salvador (BH)"}
GET  /api/v1/monitoring/summary           prediction-log summary + drift report
```

**Table 24. API error codes and HTTP statuses.**

| HTTP | Code | Meaning |
| :--- | :--- | :--- |
| 400 | `invalid_json` | Body is not valid JSON / not an object |
| 400 | `unknown_field` | Field not in the endpoint's allow-list (typo protection) |
| 422 | `missing_field` | Required field absent or empty |
| 422 | `unsupported_value` | Unknown cabin, agency, company or place |
| 422 | `unknown_route` | Route not in the table and distance/time not supplied |
| 422 | `invalid_route` | Origin equals destination |
| 422 | `invalid_number` | Non-numeric or non-positive distance/time/age |
| 422 | `invalid_value` | Invalid topK, empty batch, batch > 1,000 |
| 404 | `unknown_user` | userCode not in the 1,340-user table |
| 405 | `method_not_allowed` | Wrong HTTP method for an endpoint |
| 503 | `model_unavailable` | Artifact missing (also `/health` returns 503) |


# Appendix C. Metrics definitions

**Table 25. Metrics used in this report.**

| Metric | Definition | Used for |
| :--- | :--- | :--- |
| R² | 1 − SS_res / SS_tot, the proportion of price variance explained | Flight-price comparison |
| RMSE | √mean((y − ŷ)²), in BRL, penalises large misses | Primary error metric (cold cell / cold route) |
| MAE | mean(\|y − ŷ\|), in BRL, less sensitive to outliers | Secondary error metric, segment analysis |
| MAPE | mean(\|y − ŷ\| / y) × 100%, scale-free | Relative error, unstable near zero (prices are 300+) |
| Median \|error\| | median(\|y − ŷ\|) | Typical miss, reported for cold route |
| Coverage@k | share of the 9 hotels appearing in any user's top k | Recommender catalogue breadth |
| Hit@1 / Hit@3 | share of users whose held-out hotel is ranked 1st / in top 3 | Recommender accuracy |
| MRR@3 | mean(1/rank) when the held-out hotel is in top 3, else 0 | Recommender ranking quality |
| NDCG@3 | discounted gain of the held-out hotel at its rank (ideal DCG = 1) | Recommender ranking quality, tuning objective |
| Accuracy | share of correctly classified labels | Gender classification |
| Macro F1 | unweighted mean of per-class F1 | Gender classification (class-balanced view) |
| PSI | Σ (actual% − expected%) × ln(actual% / expected%) | Data drift (thresholds 0.10 / 0.25) |
| p50 / p95 latency | median / 95th percentile response time | API performance |


# Appendix D. How to run the project and links


## D.1 Commands

```text
# 1) Environment (Python 3.13)
python -m venv .venv
.venv\Scripts\activate          # Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements.txt

# 2) Works with the saved models, without the raw data
python -m pytest -q tests
python scripts/predict_example.py flight --from "Aracaju (SE)" --to "Brasilia (DF)" --type economic --agency CloudFy
python -m waitress --host=127.0.0.1 --port=8000 api.app:app
python -m streamlit run streamlit_app/app.py

# 3) Needs the three CSV files in data/ (see data/DATA_SOURCE.md)
python scripts/prepare_data.py --verify
python scripts/run_pipeline.py --skip-train --no-mlflow
python scripts/train_all.py
python scripts/build_notebook.py

# 4) Optional: start the MLflow server before training (one line)
mlflow server --backend-store-uri sqlite:///mlflow/mlflow.db --artifacts-destination mlflow/artifacts --host 127.0.0.1 --port 5000
```


## D.2 Links

**Table 26. Project links.**

| Item | Value |
| :--- | :--- |
| Author | Mitesh Chavan |
| Date | December 2026 |
| GitHub repository | https://github.com/miteshchvm/voyage-analytics-mlops |
| Presentation video | link to be added |
| MLflow experiment | `voyage-analytics-mlops` (6 runs, 2 registered model versions) |
| Notebook | `notebooks/Voyage_Analytics_MLOps.ipynb` |
| Report | `reports/Voyage_Analytics_MLOps_Report.md` / `.docx` / `.pdf` |
| Slides | `slides/Voyage_Analytics_MLOps_Slides.pptx` / `.pdf` |
| Workflow document | `docs/MLOPS_WORKFLOW.md` / `.docx` |

**Acknowledgements.** Project brief: AlmaBetter Module 9, *Voyage Analytics: Integrating MLOps in Travel* (Project ID 95). Dataset: Travel Dataset – Datathon 2019, supplied through the course link. Main libraries: pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Flask, Waitress, Streamlit and MLflow.

*Student project on a simulated dataset. The gender classifier must not be used for consequential decisions about people.*
