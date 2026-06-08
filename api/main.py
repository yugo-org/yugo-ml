"""
yugo-ml-service — FastAPI application.

Serves trained ML models for ETA prediction and journey ranking.
Models are loaded once at startup and held in app.state.

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8088 --reload
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pathlib import Path
import logging
import sys

sys.path.append(str(Path(__file__).parent.parent))

from core.eta_predictor import EtaPredictor
from core.journey_ranker import JourneyRanker, journey_ranker
from core import eta_predictor
from api.schemas import HealthResponse
from config.settings import settings

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format='%(asctime)s  %(name)s  %(levelname)s  %(message)s',
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup, clean up at shutdown."""
    logger.info("yugo-ml-service starting...")

    models_path = settings.models_path
    models_path.mkdir(exist_ok=True)

    app.state.eta_predictor  = EtaPredictor(models_path)
    app.state.journey_ranker = JourneyRanker(models_path)

    if app.state.eta_predictor.loaded:
        logger.info("✓ ETA predictor ready")
    else:
        logger.warning("⚠ ETA predictor not loaded — run training/train_eta.py")

    if app.state.journey_ranker.loaded:
        logger.info("✓ Journey ranker ready")
    else:
        logger.warning("⚠ Journey ranker not loaded — run training/train_ranker.py")

    logger.info(f"yugo-ml-service running on port {settings.port}")

    yield  # Application runs here

    logger.info("yugo-ml-service shutting down")


app = FastAPI(
    title="yugo-ml-service",
    description=(
        "ML inference service for Yugo smart mobility platform.\n\n"
        "Provides:\n"
        "- **ETA prediction** (XGBoost): predicts segment travel time "
        "using time-of-day, day-of-week, GPS speed, and route features.\n"
        "- **Journey ranking** (LightGBM): ranks candidate journeys "
        "based on real Kathmandu commuter preferences from user study."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Internal service — gateway handles external CORS
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(eta_predictor.router)
app.include_router(journey_ranker.router)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health(request: Request):
    eta_loaded    = request.app.state.eta_predictor.loaded
    ranker_loaded = request.app.state.journey_ranker.loaded

    return HealthResponse(
        status="UP" if (eta_loaded or ranker_loaded) else "DEGRADED",
        eta_model_loaded=eta_loaded,
        ranker_model_loaded=ranker_loaded,
        eta_model_confident=eta_loaded,
        ranker_model_confident=ranker_loaded,
    )


@app.get("/", tags=["Info"])
async def root():
    return {
        "service": "yugo-ml-service",
        "version": "1.0.0",
        "docs":    "/docs",
        "health":  "/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=settings.port,
        reload=True,
        log_level=settings.log_level.lower(),
    )