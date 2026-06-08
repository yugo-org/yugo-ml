"""
ETA Predictor — inference wrapper.
Loaded once at startup, called per request.
"""

import xgboost as xgb
import pandas as pd
import numpy as np
import pickle
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class EtaPredictor:

    def __init__(self, models_dir: Path):
        self.model: Optional[xgb.XGBRegressor] = None
        self.mappings: Optional[dict] = None
        self.loaded = False
        self._load(models_dir)

    def _load(self, models_dir: Path):
        model_path   = models_dir / 'eta_model.json'
        mapping_path = models_dir / 'eta_mappings.pkl'

        if not model_path.exists():
            logger.warning(f"ETA model not found at {model_path}. "
                           "Run training/train_eta.py first.")
            return

        try:
            self.model = xgb.XGBRegressor()
            self.model.load_model(str(model_path))

            with open(mapping_path, 'rb') as f:
                self.mappings = pickle.load(f)

            self.loaded = True
            logger.info("ETA predictor loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load ETA model: {e}")

    def predict(
        self,
        route_id:     str,
        from_stop_id: str,
        to_stop_id:   str,
        hour_of_day:  int,
        day_of_week:  int,
        is_peak:      bool,
        distance_km:  float,
        avg_speed_mps: Optional[float] = None,
    ) -> tuple[int, bool]:
        """
        Returns (predicted_seconds, is_confident).
        is_confident=False means segment not seen during training —
        caller should fall through to next ETA tier.
        """
        if not self.loaded:
            return self._default_fallback(distance_km), False

        # Encode UUIDs
        inv_route = {v: k for k, v in self.mappings['route_mapping'].items()}
        inv_from  = {v: k for k, v in self.mappings['from_mapping'].items()}
        inv_to    = {v: k for k, v in self.mappings['to_mapping'].items()}

        route_code = inv_route.get(route_id)
        from_code  = inv_from.get(from_stop_id)
        to_code    = inv_to.get(to_stop_id)

        # Any unseen UUID → not confident
        if any(c is None for c in [route_code, from_code, to_code]):
            logger.debug(f"Unseen segment: {route_id[:8]}... "
                         f"{from_stop_id[:8]}... → {to_stop_id[:8]}...")
            return self._default_fallback(distance_km), False

        speed = avg_speed_mps if avg_speed_mps else 4.2

        # Replicate feature engineering from training
        expected_speed_mps = (distance_km * 1000) / max(
            distance_km / 15.0 * 3600, 1
        )
        speed_ratio      = speed / (expected_speed_mps + 1e-6)
        speed_ratio      = float(np.clip(speed_ratio, 0.1, 5.0))
        congestion_index = (1.0 / (speed + 1e-6)) * distance_km

        features = pd.DataFrame([{
            'route_code':       route_code,
            'from_code':        from_code,
            'to_code':          to_code,
            'hour_of_day':      hour_of_day,
            'day_of_week':      day_of_week,
            'is_peak_int':      int(is_peak),
            'is_morning_peak':  int(7 <= hour_of_day <= 10),
            'is_evening_peak':  int(17 <= hour_of_day <= 20),
            'is_weekend':       int(day_of_week >= 5),
            'is_weekday_peak':  int(is_peak and day_of_week < 5),
            'distance_km':      distance_km,
            'avg_speed_mps':    speed,
            'speed_ratio':      speed_ratio,
            'congestion_index': congestion_index,
            'hour_sin':         np.sin(2 * np.pi * hour_of_day / 24),
            'hour_cos':         np.cos(2 * np.pi * hour_of_day / 24),
            'day_sin':          np.sin(2 * np.pi * day_of_week / 7),
            'day_cos':          np.cos(2 * np.pi * day_of_week / 7),
        }])

        # Ensure feature order matches training
        features = features[self.mappings['features']]

        predicted = float(self.model.predict(features)[0])
        predicted = max(30.0, predicted)  # Never predict < 30s

        return int(predicted), True

    def _default_fallback(self, distance_km: float) -> int:
        return int(distance_km / 15.0 * 3600)