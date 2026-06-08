from fastapi import APIRouter, HTTPException, Request
from api.schemas import EtaRequest, EtaResponse
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict", tags=["ETA Prediction"])


@router.post("/eta", response_model=EtaResponse)
async def predict_eta(request: EtaRequest, req: Request):
    predictor = req.app.state.eta_predictor

    if not predictor.loaded:
        raise HTTPException(
            status_code=503,
            detail="ETA model not loaded. Run training/train_eta.py first."
        )

    try:
        seconds, is_confident = predictor.predict(
            route_id=     request.route_id,
            from_stop_id= request.from_stop_id,
            to_stop_id=   request.to_stop_id,
            hour_of_day=  request.hour_of_day,
            day_of_week=  request.day_of_week,
            is_peak=      request.is_peak,
            distance_km=  request.distance_km,
            avg_speed_mps=request.avg_speed_mps,
        )

        return EtaResponse(
            predicted_seconds=seconds,
            is_confident=is_confident,
            fallback_used=not is_confident,
        )

    except Exception as e:
        logger.error(f"ETA prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))