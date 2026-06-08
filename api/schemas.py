from pydantic import BaseModel, Field
from typing import Optional


class EtaRequest(BaseModel):
    route_id:      str
    from_stop_id:  str
    to_stop_id:    str
    hour_of_day:   int = Field(ge=0, le=23)
    day_of_week:   int = Field(ge=0, le=6)
    is_peak:       bool
    distance_km:   float = Field(gt=0)
    avg_speed_mps: Optional[float] = None

    class Config:
        json_schema_extra = {
            "example": {
                "route_id":      "550e8400-e29b-41d4-a716-446655440000",
                "from_stop_id":  "550e8400-e29b-41d4-a716-446655440001",
                "to_stop_id":    "550e8400-e29b-41d4-a716-446655440002",
                "hour_of_day":   8,
                "day_of_week":   2,
                "is_peak":       True,
                "distance_km":   3.2,
                "avg_speed_mps": 2.1
            }
        }


class EtaResponse(BaseModel):
    predicted_seconds: int
    is_confident:      bool
    fallback_used:     bool = False


class JourneyFeatures(BaseModel):
    total_time_sec:     int     = Field(ge=0)
    num_transfers:      int     = Field(ge=0)
    total_walk_meters:  float   = Field(ge=0)
    total_fare_npr:     int     = Field(ge=0)
    confidence_tier:    int     = Field(ge=0, le=4)
    departure_wait_sec: int     = Field(ge=0)
    num_legs:           int     = Field(ge=1)


class RankRequest(BaseModel):
    journeys: list[JourneyFeatures]

    class Config:
        json_schema_extra = {
            "example": {
                "journeys": [
                    {
                        "total_time_sec": 1980, "num_transfers": 1,
                        "total_walk_meters": 250, "total_fare_npr": 40,
                        "confidence_tier": 2, "departure_wait_sec": 120,
                        "num_legs": 3
                    },
                    {
                        "total_time_sec": 2700, "num_transfers": 0,
                        "total_walk_meters": 0, "total_fare_npr": 35,
                        "confidence_tier": 1, "departure_wait_sec": 300,
                        "num_legs": 2
                    }
                ]
            }
        }


class RankResponse(BaseModel):
    scores:         list[float]
    ranked_indices: list[int]
    ml_used:        bool


class HealthResponse(BaseModel):
    status:                str
    eta_model_loaded:      bool
    ranker_model_loaded:   bool
    eta_model_confident:   bool  # True only if enough training data
    ranker_model_confident: bool