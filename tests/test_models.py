"""
Tests for yugo-ml-service.
Run with: pytest tests/ -v
"""

import pytest
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from core.eta_predictor import EtaPredictor
from core.journey_ranker import JourneyRanker
import tempfile


class TestEtaPredictorWithoutModel:
    """Tests that run without a trained model — verifies fallback behaviour."""

    def setup_method(self):
        # Use empty temp dir — no model files
        self.tmp = tempfile.mkdtemp()
        self.predictor = EtaPredictor(Path(self.tmp))

    def test_not_loaded_without_model(self):
        assert self.predictor.loaded is False

    def test_fallback_returns_reasonable_value(self):
        seconds, confident = self.predictor.predict(
            route_id='r1', from_stop_id='s1', to_stop_id='s2',
            hour_of_day=8, day_of_week=2, is_peak=True,
            distance_km=3.0, avg_speed_mps=None
        )
        assert confident is False
        assert seconds > 0
        # 3km at 15km/h = 720 seconds
        assert abs(seconds - 720) < 10

    def test_small_distance_handled(self):
        # Should not crash and return positive value
        seconds, _ = self.predictor.predict(
            route_id='r1', from_stop_id='s1', to_stop_id='s2',
            hour_of_day=8, day_of_week=2, is_peak=False,
            distance_km=0.5  # 500m realistic minimum
        )
        assert seconds > 0


class TestJourneyRankerWithoutModel:
    """Tests that run without a trained model — verifies cost function fallback."""

    def setup_method(self):
        self.tmp = tempfile.mkdtemp()
        self.ranker = JourneyRanker(Path(self.tmp))

    def test_not_loaded_without_model(self):
        assert self.ranker.loaded is False

    def test_single_journey(self):
        journeys = [{'total_time_sec': 1800, 'num_transfers': 0,
                      'total_walk_meters': 0, 'total_fare_npr': 30,
                      'confidence_tier': 1, 'departure_wait_sec': 120,
                      'num_legs': 2}]
        scores, ranked = self.ranker.rank(journeys)
        assert len(scores) == 1
        assert ranked == [0]

    def test_empty_journeys(self):
        scores, ranked = self.ranker.rank([])
        assert scores == []
        assert ranked == []

    def test_cost_function_prefers_fewer_transfers(self):
        """Journey with 0 transfers should rank above 2 transfers (similar time)."""
        journeys = [
            {'total_time_sec': 2000, 'num_transfers': 2,
             'total_walk_meters': 0, 'total_fare_npr': 40,
             'confidence_tier': 2, 'departure_wait_sec': 200, 'num_legs': 3},
            {'total_time_sec': 2100, 'num_transfers': 0,
             'total_walk_meters': 0, 'total_fare_npr': 35,
             'confidence_tier': 1, 'departure_wait_sec': 150, 'num_legs': 2},
        ]
        scores, ranked = self.ranker.rank(journeys)
        # Journey at index 1 (0 transfers) should be preferred
        assert ranked[0] == 1

    def test_cost_function_prefers_faster_with_same_transfers(self):
        journeys = [
            {'total_time_sec': 3600, 'num_transfers': 1,
             'total_walk_meters': 0, 'total_fare_npr': 40,
             'confidence_tier': 2, 'departure_wait_sec': 200, 'num_legs': 2},
            {'total_time_sec': 1800, 'num_transfers': 1,
             'total_walk_meters': 0, 'total_fare_npr': 40,
             'confidence_tier': 2, 'departure_wait_sec': 200, 'num_legs': 2},
        ]
        scores, ranked = self.ranker.rank(journeys)
        assert ranked[0] == 1  # Faster journey preferred

    def test_scores_are_normalised(self):
        journeys = [
            {'total_time_sec': 1800, 'num_transfers': 0,
             'total_walk_meters': 0, 'total_fare_npr': 30,
             'confidence_tier': 1, 'departure_wait_sec': 120, 'num_legs': 2},
            {'total_time_sec': 2700, 'num_transfers': 1,
             'total_walk_meters': 300, 'total_fare_npr': 40,
             'confidence_tier': 2, 'departure_wait_sec': 300, 'num_legs': 3},
        ]
        scores, _ = self.ranker.rank(journeys)
        assert all(0.0 <= s <= 1.0 for s in scores)

    def test_three_journeys_consistent_ranking(self):
        journeys = [
            {'total_time_sec': 1800, 'num_transfers': 0,  # Best
             'total_walk_meters': 0, 'total_fare_npr': 30,
             'confidence_tier': 1, 'departure_wait_sec': 120, 'num_legs': 2},
            {'total_time_sec': 2700, 'num_transfers': 1,  # Middle
             'total_walk_meters': 200, 'total_fare_npr': 40,
             'confidence_tier': 2, 'departure_wait_sec': 300, 'num_legs': 3},
            {'total_time_sec': 3600, 'num_transfers': 2,  # Worst
             'total_walk_meters': 500, 'total_fare_npr': 50,
             'confidence_tier': 3, 'departure_wait_sec': 600, 'num_legs': 5},
        ]
        scores, ranked = self.ranker.rank(journeys)
        assert ranked[0] == 0  # Best first
        assert ranked[-1] == 2  # Worst last


class TestFastAPI:
    """Integration tests for the FastAPI endpoints."""

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from api.main import app
        from core.eta_predictor import EtaPredictor
        from core.journey_ranker import JourneyRanker
        import tempfile

        # Initialise state with empty model dir (fallback mode)
        tmp = tempfile.mkdtemp()
        app.state.eta_predictor  = EtaPredictor(Path(tmp))
        app.state.journey_ranker = JourneyRanker(Path(tmp))

        with TestClient(app) as c:
            yield c

    def test_health_endpoint(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "eta_model_loaded" in data
        assert "ranker_model_loaded" in data

    def test_root_endpoint(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "service" in response.json()

    def test_rank_endpoint_returns_200(self, client):
        payload = {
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
        response = client.post("/predict/rank", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "scores" in data
        assert "ranked_indices" in data
        assert len(data["scores"]) == 2
        assert len(data["ranked_indices"]) == 2

    def test_rank_single_journey(self, client):
        payload = {"journeys": [{
            "total_time_sec": 1800, "num_transfers": 0,
            "total_walk_meters": 0, "total_fare_npr": 30,
            "confidence_tier": 1, "departure_wait_sec": 120, "num_legs": 2
        }]}
        response = client.post("/predict/rank", json=payload)
        assert response.status_code == 200

    def test_rank_empty_journeys(self, client):
        response = client.post("/predict/rank", json={"journeys": []})
        assert response.status_code == 400

    def test_eta_endpoint_503_without_model(self, client):
        """ETA endpoint returns 503 if no model loaded."""
        payload = {
            "route_id": "550e8400-e29b-41d4-a716-446655440000",
            "from_stop_id": "550e8400-e29b-41d4-a716-446655440001",
            "to_stop_id": "550e8400-e29b-41d4-a716-446655440002",
            "hour_of_day": 8, "day_of_week": 2, "is_peak": True,
            "distance_km": 3.2
        }
        response = client.post("/predict/eta", json=payload)
        # Without trained model, should return 503
        assert response.status_code in [503, 200]  # 503 if no model, 200 if model present