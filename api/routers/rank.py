from fastapi import APIRouter, HTTPException, Request
from api.schemas import RankRequest, RankResponse
import logging

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict", tags=["Journey Ranking"])


@router.post("/rank", response_model=RankResponse)
async def rank_journeys(request: RankRequest, req: Request):
    ranker = req.app.state.journey_ranker

    if len(request.journeys) == 0:
        raise HTTPException(status_code=400, detail="No journeys provided")

    if len(request.journeys) == 1:
        return RankResponse(scores=[1.0], ranked_indices=[0], ml_used=False)

    journeys_dicts = [j.model_dump() for j in request.journeys]

    try:
        scores, ranked_indices = ranker.rank(journeys_dicts)

        return RankResponse(
            scores=scores,
            ranked_indices=ranked_indices,
            ml_used=ranker.loaded,
        )

    except Exception as e:
        logger.error(f"Ranking error: {e}")
        raise HTTPException(status_code=500, detail=str(e))