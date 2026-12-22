# Data source and download steps

**The raw data is not in this repository.** The three CSV files have no stated licence, so I link to the source and do not republish them. Put them in this folder (`data/`) with the exact names below.

| File | Rows | Columns | Bytes | Content |
|---|---:|---:|---:|---|
| `users.csv` | 1,340 | 5 | 51,723 | Traveller profile: `code`, `company`, `name`, `gender`, `age` |
| `flights.csv` | 271,888 | 10 | 24,570,411 | One row per flight leg: `travelCode`, `userCode`, `from`, `to`, `flightType`, `price`, `time`, `distance`, `agency`, `date` |
| `hotels.csv` | 40,552 | 8 | 2,505,538 | One row per hotel booking: `travelCode`, `userCode`, `name`, `place`, `days`, `price`, `total`, `date` |

## How to get the files

**Option 1: script.** Run this from the repository root. It downloads the course archive (3.14 MB) from Google Drive, extracts the three files into `data/` and checks them. It works while the course link stays shared.

```
python -m pip install gdown
python scripts/prepare_data.py --download
```

**Option 2: by hand.** Download the archive in a browser from <https://drive.google.com/file/d/1fd21ljY3KS3B6ZPITmSlDHVD2yff46OC/view>, or get the "Travel Dataset – Datathon 2019" from <https://www.kaggle.com/datasets/leomauro/argodatathon2019>. Extract the three CSV files into `data/`.

Then check the files:

```
python scripts/prepare_data.py --verify
```

| File | SHA-256 |
|---|---|
| `users.csv` | `D551FA03528B1C79E090AB6C3C4FA17EEED8D7E78DCFDF1A0CF65ECB51A68A56` |
| `flights.csv` | `D223EF92841D871B26A6A148AAF755075A9BAFC0856EFE4F2051604768ECF64B` |
| `hotels.csv` | `18B21C8E9CA406C6332B15446B2E6F1C10928DF142FC70B3F3FD72ABD35337D0` |

I accessed the files on 21 December 2026. A Kaggle copy with other line endings can have a different hash and still hold the same rows. In that case compare the row counts.

## What works without the files

The REST API, the Streamlit app, `scripts/predict_example.py`, `scripts/validate_mlops_artifacts.py` and 74 of the 77 tests use the saved models in `models/` and need no download. Training, `scripts/run_pipeline.py`, the notebook and the other 3 tests need the CSV files.

## Where the data comes from

- **Source used here:** the dataset link in the AlmaBetter Module 9 brief, "Voyage Analytics: Integrating MLOps in Travel" (project ID 95).
- **Public name:** the same three tables are known on Kaggle as "Travel Dataset – Datathon 2019".
- **Simulated data:** public course material describes it as *"a simulated dataset designed to mimic real corporate travel systems – focusing on flights and hotels"*. Prices are fixed within (route, cabin, agency) cells, hotel prices are constant per hotel, and booking choices are close to uniform. These are properties of the dataset and not of a real market.
- **Licence:** neither the course page nor the archive states one, and I have no confirmed right to redistribute the files. The files in `models/` are small extracts made for this project (price table, route table, model parameters, metrics).

## Notes on the fields

- `travelCode` links a round trip. Every flight travel code has exactly 2 legs, and every hotel travel code exists in the flights table. `userCode` links all three tables.
- `gender` is `female` (448), `male` (452) or `none` (440). I treat `none` as *undisclosed / not stated*.
- `flightType` is `economic`, `premium` or `firstClass`. `agency` is `CloudFy`, `Rainbow` or `FlyingDrops`. FlyingDrops only sells `firstClass`, so there are 70 routes × 7 combinations = 490 price cells.
- `price` never varies within a cell, and there are exactly 490 distinct prices.
- `distance` and `time` are constant per route, with `distance / time ≈ 384.8`. The units are not documented. This project assumes km and hours.
- The currency is not documented either. City names and the size of the prices suggest BRL (R$).
- `hotels.price` is the price per night and is constant per hotel. `total = days × price` holds exactly. 95.5% of hotel stays are at a non-home destination.
- `users.name` looks synthetic. The first name carries the only usable signal for the gender label.
- Flights run from 2019-09-26 to 2023-07-24 and hotels from 2019-09-26 to 2023-07-13. The mean flight price is between R$ 946 and R$ 971 in every quarter except the last, which has only 129 legs (R$ 1,053).
