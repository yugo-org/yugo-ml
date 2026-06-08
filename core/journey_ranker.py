"""
Journey Ranker — inference wrapper.
Loaded once at startup, called per request.
"""

import lightgbm as lgb
import pandas as pd
import numpy as np
import pickle
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

JOURNEY_FEATURES = [
    'total_time_sec',
    'num_transfers',
    'total_walk_meters',
    'total_fare_npr',
    'confidence_tier',
    'departure_wait_sec',
    'num_legs',
]


class JourneyRanker:

    def __init__(self, models_dir: Path):
        self.model: Optional[lgb.Booster] = None
        self.pair_features: Optional[list] = None
        self.loaded = False
        self._load(models_dir)

    def _load(self, models_dir: Path):
        model_path   = models_dir / 'ranker_model.txt'
        feature_path = models_dir / 'ranker_features.pkl'

        if not model_path.exists():
            logger.warning(f"Ranker model not found at {model_path}. "
                           "Run training/train_ranker.py first.")
            return

        try:
            self.model = lgb.Booster(model_file=str(model_path))

            with open(feature_path, 'rb') as f:
                self.pair_features = pickle.load(f)

            self.loaded = True
            logger.info("Journey ranker loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load ranker model: {e}")

    def rank(self, journeys: list[dict]) -> tuple[list[float], list[int]]:
        """
        Score each journey against all others.
        Returns (scores, ranked_indices) where ranked_indices[0]
        is the index of the most preferred journey.

        Falls back to cost function if model not loaded.
        """
        if len(journeys) == 0:
            return [], []

        if len(journeys) == 1:
            return [1.0], [0]

        if not self.loaded:
            return self._cost_function_fallback(journeys)

        try:
            n = len(journeys)
            scores = np.zeros(n)

            # Each journey scored against every other journey
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    diff = {
                        f'diff_{k}': journeys[i].get(k, 0) - journeys[j].get(k, 0)
                        for k in JOURNEY_FEATURES
                    }
                    diff_df = pd.DataFrame([diff])[self.pair_features]
                    prob    = float(self.model.predict(diff_df)[0])
                    scores[i] += prob

            # Normalise to 0-1
            if scores.max() > 0:
                scores = scores / scores.max()

            ranked_indices = np.argsort(scores)[::-1].tolist()
            return scores.tolist(), ranked_indices

        except Exception as e:
            logger.error(f"Ranker inference failed: {e}. Falling back to cost function.")
            return self._cost_function_fallback(journeys)

    def _cost_function_fallback(
        self,
        journeys: list[dict],
        alpha: float = 1.0,
        beta:  float = 180.0,
        gamma: float = 1.5,
    ) -> tuple[list[float], list[int]]:
        """
        Hardcoded cost function as fallback.
        Lower score = better. We invert to make higher = better.
        """
        raw_scores = []
        for j in journeys:
            score = (
                alpha * j.get('total_time_sec', 0)
                + beta  * j.get('num_transfers', 0)
                + gamma * (j.get('total_walk_meters', 0) / 1.2)
            )
            raw_scores.append(score)

        # Invert — lower cost = higher preference score
        raw_arr = np.array(raw_scores)
        if raw_arr.max() > raw_arr.min():
            scores = 1.0 - (raw_arr - raw_arr.min()) / (raw_arr.max() - raw_arr.min())
        else:
            scores = np.ones(len(raw_scores))

        ranked_indices = np.argsort(scores)[::-1].tolist()
        return scores.tolist(), ranked_indices