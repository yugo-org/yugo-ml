# yugo-ml-service

ML inference service for Yugo smart mobility platform.

Two models:
- **ETA Predictor** (XGBoost): predicts segment travel time per hour/day/speed
- **Journey Ranker** (LightGBM): ranks candidate journeys from user preferences

---

## Project Structure

```
yugo-ml-service/
├── data/               ← CSV exports from DB (gitignored)
├── models/             ← Trained model files (gitignored)
├── plots/              ← Generated visualisation PNGs (gitignored)
├── training/
│   ├── generate_sample_data.py   ← Dev only: synthetic data
│   ├── train_eta.py              ← Train XGBoost ETA model
│   ├── train_ranker.py           ← Train LightGBM ranker
│   └── evaluate.py               ← Final report numbers
├── core/
│   ├── eta_predictor.py          ← Inference wrapper for ETA
│   └── journey_ranker.py         ← Inference wrapper for ranker
├── api/
│   ├── main.py                   ← FastAPI application
│   ├── schemas.py                ← Request/response models
│   └── routers/
│       ├── eta.py                ← /predict/eta
│       └── rank.py               ← /predict/rank
├── config/
│   └── settings.py               ← All config via .env
└── tests/
    └── test_models.py            ← Unit + integration tests
```

---

## Setup

```bash
# 1. Clone and enter directory
cd yugo-ml-service

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy env file
cp .env.example .env
# Edit .env with your DB credentials
```

---

## Development Workflow (Before Field Trial)

```bash
# Generate synthetic data to test the pipeline
python training/generate_sample_data.py

# Train ETA model on synthetic data
python training/train_eta.py

# Train ranker on synthetic data
python training/train_ranker.py

# Run evaluation report
python training/evaluate.py

# Start the API
python api/main.py
# Open: http://localhost:8088/docs
```

---

## Production Workflow (After Field Trial)

```bash
# 1. Export real data from PostgreSQL
psql -U yugo -d yugo \
  -c "\COPY route_segment_observations TO 'data/segment_observations.csv' WITH CSV HEADER"

psql -U yugo -d yugo \
  -c "\COPY journey_preference_logs TO 'data/preference_logs.csv' WITH CSV HEADER"

# 2. Train models
python training/train_eta.py
python training/train_ranker.py

# 3. Run evaluation — copy these numbers into your report
python training/evaluate.py

# 4. Start service
python api/main.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Service health + model load status |
| POST | `/predict/eta` | Predict segment travel time |
| POST | `/predict/rank` | Rank candidate journeys |

Full docs at: `http://localhost:8088/docs`

---

## Running Tests

```bash
pytest tests/ -v
```

Tests run without trained models using fallback behaviour.

---

## Docker

```bash
# Build
docker build -t yugo-ml-service .

# Run
docker run -p 8088:8088 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  yugo-ml-service
```

---

## Integration with yugo-routing (Spring Boot)

`yugo-routing` calls this service via Feign:

```java
@FeignClient(name = "yugo-ml-service")
public interface MlServiceClient {
    @GetMapping("/health")
    ResponseEntity<Void> healthCheck();

    @PostMapping("/predict/eta")
    MlEtaResponse predictEta(@RequestBody MlEtaRequest request);

    @PostMapping("/predict/rank")
    RankResponse rankJourneys(@RequestBody RankRequest request);
}
```

`yugo-routing` falls back to cost function automatically if this service is down.

---

## Plots Generated

After training, check the `plots/` directory:

| File | What it shows |
|------|---------------|
| `eta_feature_importance.png` | Which features drive ETA accuracy |
| `eta_prediction_quality.png` | Predicted vs actual, error distribution |
| `eta_hourly_mae.png` | MAE by hour of day (peak vs off-peak) |
| `eta_learning_curve.png` | XGBoost convergence |
| `eta_error_by_distance.png` | Does model struggle on longer segments? |
| `ranker_feature_importance.png` | What commuters actually care about |
| `ranker_vs_cost_function.png` | ML vs cost function accuracy comparison |
| `ranker_preference_patterns.png` | Empirical user preference analysis |
| `ranker_roc_confusion.png` | ROC curve and confusion matrix |
| `evaluation_summary.png` | Final summary for report |