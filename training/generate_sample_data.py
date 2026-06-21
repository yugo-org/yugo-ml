"""
Synthetic data generator for yugo-ml-service.
Uses REAL route/stop UUIDs from external-resources/yatayat/seed_manifest.json
so the trained model applies to actual Kathmandu routes.

Use this ONLY for development and testing before field trial data exists.
Replace with real exported CSVs after field trial.

Usage:
    python training/generate_sample_data.py
"""

import pandas as pd
import numpy as np
import json
import math
import uuid
import pickle
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.settings import settings

MANIFEST_PATH = Path(__file__).parent.parent.parent / \
    "external-resources/yatayat/seed_manifest.json"


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def load_segments_from_manifest():
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    segments = []
    for route in manifest["routes"]:
        stops = route["stops"]
        for i in range(len(stops) - 1):
            a = stops[i]
            b = stops[i + 1]
            dist = haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
            if dist < 0.05:
                dist = 0.3
            segments.append({
                "route_id":         route["uuid"],
                "route_code":       route["code"],
                "from_stop_id":     a["uuid"],
                "to_stop_id":       b["uuid"],
                "from_stop_name":   a["name"],
                "to_stop_name":     b["name"],
                "base_distance_km": dist,
            })
    return segments


def generate_segment_observations(n_samples: int = 2000) -> pd.DataFrame:
    np.random.seed(42)
    segments = load_segments_from_manifest()
    print(f"Loaded {len(segments)} real segments from "
          f"{len(set(s['route_id'] for s in segments))} routes")

    rows = []
    for _ in range(n_samples):
        seg = segments[np.random.randint(len(segments))]

        hour        = np.random.randint(6, 22)
        day_of_week = np.random.randint(0, 7)
        is_peak     = (7 <= hour <= 10) or (17 <= hour <= 20)
        is_weekend  = day_of_week >= 5

        base_time = seg["base_distance_km"] / 15.0 * 3600

        if is_peak and not is_weekend:
            multiplier = np.random.uniform(1.5, 2.5)
        elif is_weekend:
            multiplier = np.random.uniform(0.8, 1.2)
        elif hour >= 22 or hour <= 6:
            multiplier = np.random.uniform(0.6, 0.9)
        else:
            multiplier = np.random.uniform(1.0, 1.4)

        actual_seconds = int(base_time * multiplier + np.random.normal(0, 45))
        actual_seconds = max(60, actual_seconds)

        avg_speed_mps = (seg["base_distance_km"] * 1000) / actual_seconds

        rows.append({
            "route_id":       seg["route_id"],
            "from_stop_id":   seg["from_stop_id"],
            "to_stop_id":     seg["to_stop_id"],
            "observed_at":    pd.Timestamp("2026-01-01") + pd.Timedelta(
                                  hours=int(np.random.randint(0, 24 * 180))
                              ),
            "hour_of_day":    hour,
            "day_of_week":    day_of_week,
            "is_peak":        int(is_peak),
            "distance_km":    seg["base_distance_km"],
            "actual_seconds": actual_seconds,
            "avg_speed_mps":  round(avg_speed_mps, 4),
            "source":         "SYNTHETIC",
        })

    df = pd.DataFrame(rows)
    df.to_csv(settings.data_path / "segment_observations.csv", index=False)

    # Save mapping for ranker training
    mapping = {
        "route_ids": list({s["route_id"] for s in segments}),
        "stop_ids":  list({s["from_stop_id"] for s in segments} |
                         {s["to_stop_id"]   for s in segments}),
        "segments":  segments,
    }
    with open(settings.data_path / "synthetic_mapping.pkl", "wb") as f:
        pickle.dump(mapping, f)

    print(f"Generated {len(df)} segment observations → {settings.data_path / 'segment_observations.csv'}")
    return df


def generate_preference_logs(n_sessions: int = 100) -> pd.DataFrame:
    np.random.seed(123)
    rows = []

    for _ in range(n_sessions):
        n_journeys = np.random.choice([2, 3], p=[0.6, 0.4])

        journeys = []
        for _ in range(n_journeys):
            j = {
                "totalTimeSeconds":     int(np.random.uniform(600, 4200)),
                "numTransfers":         int(np.random.choice([0, 1, 2], p=[0.4, 0.45, 0.15])),
                "totalWalkMeters":      float(np.random.choice([0, 150, 300, 500], p=[0.3, 0.3, 0.25, 0.15])),
                "totalFareNpr":         int(np.random.uniform(20, 80)),
                "confidenceTier":       int(np.random.choice([1, 2, 3], p=[0.3, 0.5, 0.2])),
                "departureWaitSeconds": int(np.random.uniform(60, 600)),
                "numLegs":              int(np.random.uniform(1, 5)),
            }
            journeys.append(j)

        def score(j):
            return (
                -2.0 * j["numTransfers"]
                - 0.001 * j["totalTimeSeconds"]
                - 0.003 * j["totalWalkMeters"]
                + np.random.normal(0, 0.3)
            )

        chosen_idx = int(np.argmax([score(j) for j in journeys]))

        rows.append({
            "session_id":    str(uuid.uuid4()),
            "user_id":       str(uuid.uuid4()),
            "logged_at":     pd.Timestamp("2026-01-01") + pd.Timedelta(
                                 hours=int(np.random.randint(0, 24 * 180))
                             ),
            "chosen_index":  chosen_idx,
            "journeys_json": json.dumps(journeys),
        })

    df = pd.DataFrame(rows)
    df.to_csv(settings.data_path / "preference_logs.csv", index=False)
    print(f"Generated {len(df)} preference sessions → {settings.data_path / 'preference_logs.csv'}")
    return df


if __name__ == "__main__":
    Path(settings.data_dir).mkdir(exist_ok=True)

    print("=" * 55)
    print("Generating synthetic data using REAL Kathmandu routes...")
    print("Replace CSVs with real field trial data after pilot.")
    print("=" * 55)

    df_obs  = generate_segment_observations(n_samples=2000)
    df_pref = generate_preference_logs(n_sessions=100)

    print("\nSegment observations summary:")
    print(df_obs[["hour_of_day", "distance_km", "actual_seconds", "avg_speed_mps"]].describe().round(2))
    print("\nPreference logs summary:")
    print(f"Sessions: {len(df_pref)}, chosen distribution:\n{df_pref['chosen_index'].value_counts()}")
