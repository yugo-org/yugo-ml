# yugo-ml

ETA prediction and journey ranking for the Yugo transit platform.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-EB5E28)
![LightGBM](https://img.shields.io/badge/LightGBM-4.3-9ACD32)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

A small FastAPI service that predicts travel time for a route segment and ranks candidate journeys. In Yugo, [yugo-journey-planner](https://github.com/yugo-org/yugo-journey-planner) calls it through a Feign client.

```mermaid
flowchart LR
    R[yugo-routing] -->|POST /predict/eta| API[yugo-ml API]
    R -->|POST /predict/rank| API
    API --> E[XGBoost ETA model]
    API --> K[LightGBM ranker]
    D[(data/*.csv)] -->|training scripts| M[(models/)]
    M --> E
    M --> K
```

[Yugo overview](https://github.com/yugo-org) · [Architecture](https://github.com/yugo-org#architecture) · [Run the platform](https://github.com/yugo-org/yugo-infra)

## Features

- Segment ETA from route, stops, hour, day, peak flag and distance. Unseen segments return a distance-based estimate with `is_confident: false`.
- Journey ranking by pairwise comparison, with a cost-function fallback when the model is not loaded.
- Training, evaluation and plotting scripts.
- Trained model files are committed, so the service starts without a training run.

## Tech stack

Python 3.11, FastAPI, Pydantic, XGBoost, LightGBM, scikit-learn, pandas, matplotlib, pytest.

## Getting started

```bash
git clone https://github.com/yugo-org/yugo-ml.git
cd yugo-ml
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python api/main.py          # http://localhost:8088/docs
```

With Docker:

```bash
docker build -t yugo-ml .
docker run -p 8088:8088 yugo-ml
```

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8088` | Port used by `python api/main.py` |
| `MODELS_DIR` | `models` | Model files |
| `DATA_DIR` | `data` | Training CSVs |
| `LOG_LEVEL` | `INFO` | Log level |
| `RANKER_MIN_SAMPLES` | `100` | Warn below this many preference sessions |

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status and which models are loaded |
| POST | `/predict/eta` | Travel time for one segment (503 if no model) |
| POST | `/predict/rank` | Scores and ranked order for candidate journeys |

Request and response details are in [INTEGRATION.md](INTEGRATION.md).

## Training

```bash
python training/train_eta.py       # reads data/segment_observations.csv
python training/train_ranker.py    # reads data/preference_logs.csv
python training/evaluate.py
pytest tests/ -v
```

About the data and models:

- `segment_observations.csv` holds segment travel times map-matched from GPX bus traces.
- `preference_logs.csv` is synthetic. It is not a user study.
- `training/generate_sample_data.py` **overwrites both CSVs** with synthetic data. It also needs a route manifest that is not part of this repository.
- The committed ETA model predates the current feature list in `train_eta.py`. Retrain before quoting accuracy figures.

## Project layout

```
api/        FastAPI app, routers, schemas
core/       model inference wrappers
config/     settings
training/   data generation, training, evaluation
models/     trained model files
data/       training CSVs
tests/      pytest suite
```

## Part of Yugo

A smart public transit platform for Kathmandu. See [yugo-org](https://github.com/yugo-org).

## License

[MIT](LICENSE)
