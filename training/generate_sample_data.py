"""
Synthetic data generator for yugo-ml-service.

Use this ONLY for development and testing before field trial data exists.
Replace with real exported CSVs after field trial.

Usage:
    python training/generate_sample_data.py
"""

import pandas as pd
import numpy as np
import json
import uuid
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.settings import settings


def generate_segment_observations(n_samples: int = 500) -> pd.DataFrame:
    """
    Generate synthetic route_segment_observations data.
    Simulates realistic Kathmandu Valley traffic patterns.
    """
    np.random.seed(42)

    # Simulate 5 routes, 8 stops each = 35 segments
    route_ids = [str(uuid.uuid4()) for _ in range(5)]
    stop_ids  = [str(uuid.uuid4()) for _ in range(20)]

    # Build route-stop segments (each route has 7 consecutive segments)
    segments = []
    for route_id in route_ids:
        route_stops = np.random.choice(stop_ids, size=8, replace=False)
        for i in range(len(route_stops) - 1):
            segments.append({
                'route_id':    route_id,
                'from_stop_id': route_stops[i],
                'to_stop_id':   route_stops[i + 1],
                'base_distance_km': np.random.uniform(0.5, 4.0)
            })

    rows = []
    for _ in range(n_samples):
        segment = segments[np.random.randint(len(segments))]

        hour       = np.random.randint(6, 22)
        day_of_week = np.random.randint(0, 7)
        is_peak    = (7 <= hour <= 10) or (17 <= hour <= 20)
        is_weekend = day_of_week >= 5

        # Realistic travel time model with Kathmandu-like patterns
        base_time = segment['base_distance_km'] / 15.0 * 3600  # base at 15km/h

        # Peak hour multiplier
        if is_peak and not is_weekend:
            multiplier = np.random.uniform(1.5, 2.5)
        elif is_weekend:
            multiplier = np.random.uniform(0.8, 1.2)
        elif 22 <= hour or hour <= 6:
            multiplier = np.random.uniform(0.6, 0.9)
        else:
            multiplier = np.random.uniform(1.0, 1.4)

        actual_seconds = int(base_time * multiplier + np.random.normal(0, 60))
        actual_seconds = max(60, actual_seconds)

        avg_speed_mps = (segment['base_distance_km'] * 1000) / actual_seconds

        rows.append({
            'route_id':       segment['route_id'],
            'from_stop_id':   segment['from_stop_id'],
            'to_stop_id':     segment['to_stop_id'],
            'observed_at':    pd.Timestamp('2026-06-01') + pd.Timedelta(
                                  hours=np.random.randint(0, 24 * 30)
                              ),
            'hour_of_day':    hour,
            'day_of_week':    day_of_week,
            'is_peak':        is_peak,
            'distance_km':    segment['base_distance_km'],
            'actual_seconds': actual_seconds,
            'avg_speed_mps':  round(avg_speed_mps, 2),
            'source':         'GPS_TRACKER'
        })

    df = pd.DataFrame(rows)

    # Save segment IDs for use in preference log generation
    df.to_csv(settings.data_path / 'segment_observations.csv', index=False)

    # Also save route/stop mappings for synthetic preference data
    mapping = {
        'route_ids': route_ids,
        'stop_ids':  stop_ids,
        'segments':  segments
    }
    import pickle
    with open(settings.data_path / 'synthetic_mapping.pkl', 'wb') as f:
        pickle.dump(mapping, f)

    print(f"Generated {len(df)} segment observations")
    print(f"Saved to: {settings.data_path / 'segment_observations.csv'}")
    return df


def generate_preference_logs(n_sessions: int = 80) -> pd.DataFrame:
    """
    Generate synthetic journey_preference_logs data.
    Simulates user study where participants choose between journeys.
    """
    np.random.seed(123)

    rows = []

    for _ in range(n_sessions):
        # Generate 2-3 candidate journeys
        n_journeys = np.random.choice([2, 3], p=[0.6, 0.4])

        journeys = []
        for _ in range(n_journeys):
            j = {
                'totalTimeSeconds':    int(np.random.uniform(600, 4200)),
                'numTransfers':        int(np.random.choice([0, 1, 2], p=[0.4, 0.45, 0.15])),
                'totalWalkMeters':     float(np.random.choice(
                                           [0, 150, 300, 500],
                                           p=[0.3, 0.3, 0.25, 0.15]
                                       )),
                'totalFareNpr':        int(np.random.uniform(20, 80)),
                'confidenceTier':      int(np.random.choice([1, 2, 3], p=[0.3, 0.5, 0.2])),
                'departureWaitSeconds': int(np.random.uniform(60, 600)),
                'numLegs':             int(np.random.uniform(1, 5))
            }
            journeys.append(j)

        # Simulate user preference:
        # Users prefer fewer transfers > shorter time > less walking
        # (This is what the model should learn)
        def preference_score(j):
            return (
                -2.0 * j['numTransfers']
                - 0.001 * j['totalTimeSeconds']
                - 0.003 * j['totalWalkMeters']
                + np.random.normal(0, 0.3)  # noise — not purely rational
            )

        scores = [preference_score(j) for j in journeys]
        chosen_idx = int(np.argmax(scores))

        rows.append({
            'session_id':    str(uuid.uuid4()),
            'user_id':       str(uuid.uuid4()),
            'logged_at':     pd.Timestamp('2026-06-10') + pd.Timedelta(
                                 hours=np.random.randint(0, 24 * 4)
                             ),
            'chosen_index':  chosen_idx,
            'journeys_json': json.dumps(journeys)
        })

    df = pd.DataFrame(rows)
    df.to_csv(settings.data_path / 'preference_logs.csv', index=False)

    print(f"Generated {len(df)} preference log sessions")
    print(f"Saved to: {settings.data_path / 'preference_logs.csv'}")
    return df


if __name__ == '__main__':
    Path(settings.data_dir).mkdir(exist_ok=True)

    print("=" * 50)
    print("Generating synthetic data for development...")
    print("Replace these CSVs with real field trial data.")
    print("=" * 50)

    df_obs  = generate_segment_observations(n_samples=600)
    df_pref = generate_preference_logs(n_sessions=100)

    print("\nSegment observations summary:")
    print(df_obs[['hour_of_day', 'distance_km', 'actual_seconds',
                   'avg_speed_mps']].describe().round(2))

    print("\nPreference logs summary:")
    print(f"Sessions: {len(df_pref)}")
    print(f"Chosen index distribution:\n{df_pref['chosen_index'].value_counts()}")