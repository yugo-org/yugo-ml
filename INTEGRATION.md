# yugo-ml-service — API Integration Guide

> This document is for the `yugo-routing` Spring Boot developer integrating
> with `yugo-ml-service`. It covers every endpoint, all request/response
> fields, error handling, the Feign client setup, fallback behaviour,
> and end-to-end integration examples.

---

## Overview

| Property | Value |
|----------|-------|
| Base URL (local dev) | `http://localhost:8088` |
| Base URL (Docker) | `http://yugo-ml-service:8088` |
| Base URL (Eureka) | resolved as `yugo-ml-service` |
| Protocol | HTTP/1.1 |
| Content-Type | `application/json` |
| Authentication | None — internal service only, protected by network |
| Interactive docs | `http://localhost:8088/docs` |

---

## When to Call This Service

`yugo-routing` calls `yugo-ml-service` at two specific points in the
journey planning pipeline:

```
A* finds candidate paths
        │
        ▼
EtaEstimatorService.estimate()
        │
        ├── Tier 0: POST /predict/eta     ← call here if model loaded
        ├── Tier 1: yugo-tracking (live GPS)
        ├── Tier 2: historical average
        ├── Tier 3: static baseline
        └── Tier 4: distance ÷ 15km/h
        │
        ▼
JourneyRankerService.rank()
        │
        ├── ML path:  POST /predict/rank  ← call here if model loaded
        └── Fallback: cost function       ← use if ml_used=false or service down
```

Both calls are optional. If this service is down or returns an error,
`yugo-routing` must fall through to the next tier without failing the
request.

---

## Endpoints

---

### GET /health

Check whether the service is running and which models are loaded.

Call this before deciding whether to use ML predictions. If
`eta_model_loaded` is false, skip `/predict/eta` and go straight to
Tier 1. If `ranker_model_loaded` is false, skip `/predict/rank` and
use the cost function.

**Request:** No body.

**Response — 200 OK**

```json
{
  "status": "UP",
  "eta_model_loaded": true,
  "ranker_model_loaded": true,
  "eta_model_confident": true,
  "ranker_model_confident": true
}
```

| Field | Type | Description |
|-------|------|-------------|
| `status` | string | `"UP"` if at least one model loaded, `"DEGRADED"` if neither |
| `eta_model_loaded` | boolean | XGBoost ETA model is in memory |
| `ranker_model_loaded` | boolean | LightGBM ranker is in memory |
| `eta_model_confident` | boolean | Model has seen enough training data |
| `ranker_model_confident` | boolean | Ranker has sufficient training data |

**curl example**

```bash
curl http://localhost:8088/health
```

---

### POST /predict/eta

Predict travel time for a single route segment using the XGBoost model.

Returns predicted seconds and a confidence flag. If `is_confident` is
false, the segment was not seen during training and the prediction is
a rough distance-based estimate — treat it the same as Tier 4 DEFAULT
and do not use it as Tier 0.

**Request body**

```json
{
  "route_id":      "550e8400-e29b-41d4-a716-446655440000",
  "from_stop_id":  "550e8400-e29b-41d4-a716-446655440001",
  "to_stop_id":    "550e8400-e29b-41d4-a716-446655440002",
  "hour_of_day":   8,
  "day_of_week":   2,
  "is_peak":       true,
  "distance_km":   3.2,
  "avg_speed_mps": 2.1
}
```

| Field | Type | Required | Constraints | Description |
|-------|------|----------|-------------|-------------|
| `route_id` | string (UUID) | ✓ | — | Route UUID from `yugo-route` |
| `from_stop_id` | string (UUID) | ✓ | — | Origin stop UUID |
| `to_stop_id` | string (UUID) | ✓ | — | Destination stop UUID |
| `hour_of_day` | integer | ✓ | 0–23 | Current hour in 24h format |
| `day_of_week` | integer | ✓ | 0–6 | 0=Monday, 6=Sunday |
| `is_peak` | boolean | ✓ | — | True if 7–10 or 17–20 |
| `distance_km` | float | ✓ | > 0 | Segment distance in kilometres |
| `avg_speed_mps` | float | ✗ | — | Current GPS speed on segment. Omit if no tracker data. |

**Response — 200 OK**

```json
{
  "predicted_seconds": 1137,
  "is_confident":      true,
  "fallback_used":     false
}
```

| Field | Type | Description |
|-------|------|-------------|
| `predicted_seconds` | integer | Predicted travel time in seconds. Always ≥ 30. |
| `is_confident` | boolean | True if segment was seen in training data. False if fallback estimate used. |
| `fallback_used` | boolean | Same as `!is_confident`. Convenience field. |

**Response — 503 Service Unavailable**

```json
{
  "detail": "ETA model not loaded. Run training/train_eta.py first."
}
```

Returned when model files are missing. `yugo-routing` must catch this
and fall through to Tier 1.

**Response — 422 Unprocessable Entity**

```json
{
  "detail": [
    {
      "loc": ["body", "hour_of_day"],
      "msg": "Input should be less than or equal to 23",
      "type": "less_than_equal"
    }
  ]
}
```

Returned when request fields fail validation. Fix the request — do not
retry.

**curl example**

```bash
curl -X POST http://localhost:8088/predict/eta \
  -H "Content-Type: application/json" \
  -d '{
    "route_id":      "550e8400-e29b-41d4-a716-446655440000",
    "from_stop_id":  "550e8400-e29b-41d4-a716-446655440001",
    "to_stop_id":    "550e8400-e29b-41d4-a716-446655440002",
    "hour_of_day":   8,
    "day_of_week":   2,
    "is_peak":       true,
    "distance_km":   3.2,
    "avg_speed_mps": 2.1
  }'
```

---

### POST /predict/rank

Rank a list of candidate journeys by predicted user preference using
the LightGBM pairwise ranker.

Returns a score per journey (higher = more preferred) and
`ranked_indices` which is the journey list sorted best to worst.
`ml_used` tells you whether the ML model was used or the cost function
fallback ran instead — check this field to decide which ETA tier to
report in the response confidence.

**Request body**

```json
{
  "journeys": [
    {
      "total_time_sec":     1980,
      "num_transfers":      1,
      "total_walk_meters":  250.0,
      "total_fare_npr":     40,
      "confidence_tier":    2,
      "departure_wait_sec": 120,
      "num_legs":           3
    },
    {
      "total_time_sec":     2700,
      "num_transfers":      0,
      "total_walk_meters":  0.0,
      "total_fare_npr":     35,
      "confidence_tier":    1,
      "departure_wait_sec": 300,
      "num_legs":           2
    }
  ]
}
```

**JourneyFeatures fields**

| Field | Type | Required | Constraints | Description |
|-------|------|----------|-------------|-------------|
| `total_time_sec` | integer | ✓ | ≥ 0 | Sum of all leg ETAs + transfer waits in seconds |
| `num_transfers` | integer | ✓ | ≥ 0 | Number of bus changes in the journey |
| `total_walk_meters` | float | ✓ | ≥ 0 | Total walking distance across all WALK legs |
| `total_fare_npr` | integer | ✓ | ≥ 0 | Total fare in Nepali Rupees |
| `confidence_tier` | integer | ✓ | 0–4 | Worst ETA tier used: 0=ML, 1=LIVE, 2=HIST, 3=STATIC, 4=DEFAULT |
| `departure_wait_sec` | integer | ✓ | ≥ 0 | Estimated wait for first bus at origin stop |
| `num_legs` | integer | ✓ | ≥ 1 | Total number of legs including RIDE, WALK, TRANSFER |

**Response — 200 OK**

```json
{
  "scores": [0.612, 1.0],
  "ranked_indices": [1, 0],
  "ml_used": true
}
```

| Field | Type | Description |
|-------|------|-------------|
| `scores` | float[] | Preference score per journey, same order as input. Higher = more preferred. Range 0–1. |
| `ranked_indices` | integer[] | Input indices sorted best to worst. `ranked_indices[0]` is the recommended journey. |
| `ml_used` | boolean | True if LightGBM model ran. False if cost function fallback was used instead. |

**How to use the response**

```
ranked_indices[0] → index of best journey to show first
ranked_indices[1] → index of second best
ranked_indices[2] → index of third best (if exists)

scores[i]         → confidence of preference for journey i
                    use this to decide how far apart journeys are
```

**Response — 400 Bad Request**

```json
{
  "detail": "No journeys provided"
}
```

Returned when the journeys array is empty.

**curl example**

```bash
curl -X POST http://localhost:8088/predict/rank \
  -H "Content-Type: application/json" \
  -d '{
    "journeys": [
      {
        "total_time_sec": 1980, "num_transfers": 1,
        "total_walk_meters": 250, "total_fare_npr": 40,
        "confidence_tier": 2, "departure_wait_sec": 120, "num_legs": 3
      },
      {
        "total_time_sec": 2700, "num_transfers": 0,
        "total_walk_meters": 0, "total_fare_npr": 35,
        "confidence_tier": 1, "departure_wait_sec": 300, "num_legs": 2
      }
    ]
  }'
```

---

### GET /

Service info. Not used by `yugo-routing`.

**Response — 200 OK**

```json
{
  "service": "yugo-ml-service",
  "version": "1.0.0",
  "docs":    "/docs",
  "health":  "/health"
}
```

---

## Spring Boot Integration (yugo-routing)

### DTOs

Add these to `yugo-routing` under `dto/ml/`:

```java
// MlEtaRequest.java
@Data
@Builder
public class MlEtaRequest {
    private String routeId;
    private String fromStopId;
    private String toStopId;
    private int    hourOfDay;
    private int    dayOfWeek;
    private boolean isPeak;
    private double distanceKm;
    private Double avgSpeedMps;  // nullable — omit if no GPS data
}

// MlEtaResponse.java
@Data
public class MlEtaResponse {
    private int     predictedSeconds;
    private boolean isConfident;
    private boolean fallbackUsed;
}

// MlJourneyFeatures.java
@Data
@Builder
public class MlJourneyFeatures {
    private int   totalTimeSec;
    private int   numTransfers;
    private double totalWalkMeters;
    private int   totalFareNpr;
    private int   confidenceTier;
    private int   departureWaitSec;
    private int   numLegs;
}

// MlRankRequest.java
@Data
@AllArgsConstructor
public class MlRankRequest {
    private List<MlJourneyFeatures> journeys;
}

// MlRankResponse.java
@Data
public class MlRankResponse {
    private List<Double>  scores;
    private List<Integer> rankedIndices;
    private boolean       mlUsed;
}

// MlHealthResponse.java
@Data
public class MlHealthResponse {
    private String  status;
    private boolean etaModelLoaded;
    private boolean rankerModelLoaded;
    private boolean etaModelConfident;
    private boolean rankerModelConfident;
}
```

---

### Feign Client

```java
// client/MlServiceClient.java
@FeignClient(
    name = "yugo-ml-service",
    fallbackFactory = MlServiceFallbackFactory.class
)
public interface MlServiceClient {

    @GetMapping("/health")
    MlHealthResponse health();

    @PostMapping("/predict/eta")
    MlEtaResponse predictEta(@RequestBody MlEtaRequest request);

    @PostMapping("/predict/rank")
    MlRankResponse rankJourneys(@RequestBody MlRankRequest request);
}
```

---

### Fallback Factory

```java
// client/MlServiceFallbackFactory.java
@Component
@Slf4j
public class MlServiceFallbackFactory
        implements FallbackFactory<MlServiceClient> {

    @Override
    public MlServiceClient create(Throwable cause) {
        log.warn("yugo-ml-service unavailable: {}", cause.getMessage());

        return new MlServiceClient() {

            @Override
            public MlHealthResponse health() {
                MlHealthResponse r = new MlHealthResponse();
                r.setStatus("DOWN");
                r.setEtaModelLoaded(false);
                r.setRankerModelLoaded(false);
                return r;
            }

            @Override
            public MlEtaResponse predictEta(MlEtaRequest request) {
                // Return null — EtaEstimatorService checks for null
                // and falls through to Tier 1
                return null;
            }

            @Override
            public MlRankResponse rankJourneys(MlRankRequest request) {
                // Return null — JourneyRankerService checks for null
                // and falls through to cost function
                return null;
            }
        };
    }
}
```

---

### EtaEstimatorService — Tier 0 Integration

```java
// In EtaEstimatorService.java

public EtaResult estimate(UUID routeId, UUID fromStopId, UUID toStopId,
                           LocalDateTime at, double distanceKm,
                           Double liveSpeedMps) {

    // ── Tier 0: ML ───────────────────────────────────────────────
    try {
        MlHealthResponse health = mlClient.health();
        if (health != null && health.isEtaModelLoaded()) {

            MlEtaRequest req = MlEtaRequest.builder()
                .routeId(routeId.toString())
                .fromStopId(fromStopId.toString())
                .toStopId(toStopId.toString())
                .hourOfDay(at.getHour())
                .dayOfWeek(at.getDayOfWeek().getValue() - 1) // convert to 0-based
                .isPeak(isPeakHour(at.getHour()))
                .distanceKm(distanceKm)
                .avgSpeedMps(liveSpeedMps)  // null if no tracker data
                .build();

            MlEtaResponse resp = mlClient.predictEta(req);

            if (resp != null && resp.isIsConfident()) {
                return new EtaResult(resp.getPredictedSeconds(), EtaTier.ML);
            }
            // isConfident=false means unseen segment — fall through
        }
    } catch (Exception e) {
        log.debug("ML ETA unavailable, falling to Tier 1: {}", e.getMessage());
    }

    // ── Tier 1: Live GPS ─────────────────────────────────────────
    // ... rest of tier chain
}
```

---

### JourneyRankerService — ML Ranking Integration

```java
// In JourneyRankerService.java

public List<Journey> rank(List<Journey> journeys) {

    // Try ML ranking
    try {
        MlHealthResponse health = mlClient.health();
        if (health != null && health.isRankerModelLoaded()) {

            List<MlJourneyFeatures> features = journeys.stream()
                .map(this::toMlFeatures)
                .toList();

            MlRankResponse resp = mlClient.rankJourneys(
                new MlRankRequest(features)
            );

            if (resp != null && resp.isMlUsed()) {
                // Apply ML scores to journeys
                for (int i = 0; i < journeys.size(); i++) {
                    journeys.get(i).setScore(resp.getScores().get(i));
                }

                // Sort by ranked_indices order
                List<Journey> ranked = new ArrayList<>();
                for (int idx : resp.getRankedIndices()) {
                    ranked.add(journeys.get(idx));
                }

                // Set rank numbers
                for (int i = 0; i < ranked.size(); i++) {
                    ranked.get(i).setRank(i + 1);
                }
                return ranked;
            }
        }
    } catch (Exception e) {
        log.debug("ML ranker unavailable, using cost function: {}",
                  e.getMessage());
    }

    // Fallback: cost function
    return costFunctionRank(journeys);
}

private MlJourneyFeatures toMlFeatures(Journey j) {
    return MlJourneyFeatures.builder()
        .totalTimeSec(j.getTotalTimeSeconds())
        .numTransfers(j.getNumTransfers())
        .totalWalkMeters(j.getTotalWalkMeters())
        .totalFareNpr(j.getTotalFareNpr())
        .confidenceTier(j.getConfidence().ordinal())
        .departureWaitSec(j.getDepartureWaitSeconds())
        .numLegs(j.getLegs().size())
        .build();
}
```

---

## Feign + Resilience4j Config

Add to `yugo-routing`'s `application.yml`:

```yaml
feign:
  circuitbreaker:
    enabled: true
  client:
    config:
      yugo-ml-service:
        connect-timeout: 500    # 0.5s to connect
        read-timeout: 5000      # 5s for ML inference
        loggerLevel: BASIC

resilience4j:
  circuitbreaker:
    instances:
      yugo-ml-service:
        failure-rate-threshold: 50
        minimum-number-of-calls: 5
        wait-duration-in-open-state: 60s  # 60s cooldown before retry
        permitted-number-of-calls-in-half-open-state: 2

  retry:
    instances:
      yugo-ml-service:
        max-attempts: 1   # No retry — ML is optional, fail fast
```

---

## Confidence Tier Mapping

When building `MlJourneyFeatures.confidenceTier`, use the ordinal of
the worst `EtaTier` across all legs in the journey:

```java
// EtaTier.java in yugo-routing
public enum EtaTier {
    ML,          // ordinal 0
    LIVE,        // ordinal 1
    HISTORICAL,  // ordinal 2
    STATIC,      // ordinal 3
    DEFAULT      // ordinal 4
}

// Usage
int confidenceTier = journey.getConfidence().ordinal();
// ML=0, LIVE=1, HISTORICAL=2, STATIC=3, DEFAULT=4
```

This tells the ranker how reliable the ETA estimates are for each
journey — a journey with LIVE ETA should be trusted more than one
with STATIC ETA when scoring.

---

## day_of_week Encoding

`yugo-ml-service` uses 0=Monday through 6=Sunday (Python convention).

Java's `DayOfWeek.getValue()` returns 1=Monday through 7=Sunday.

Always subtract 1 when sending to the ML service:

```java
int dayOfWeek = at.getDayOfWeek().getValue() - 1;
// Monday=0, Sunday=6
```

---

## Error Handling Summary

| HTTP Status | Meaning | What yugo-routing should do |
|-------------|---------|----------------------------|
| 200 | Success | Use the response |
| 400 | Empty journeys list | Fix the request — do not retry |
| 422 | Validation error | Fix the request — do not retry |
| 503 | Model not loaded | Fall through to next tier / cost function |
| Connection refused | Service down | Fallback factory returns null — fall through |
| Timeout | Inference too slow | Circuit breaker opens — fall through |

The key rule: **any non-200 response or exception must result in
falling through to the next tier, never in failing the journey
planning request.**

---

## End-to-End Flow Example

```
User requests: Ratna Park → Airport at 08:30 Wednesday

yugo-routing runs A* → finds 3 candidate journeys

For each RIDE leg in each journey:
  EtaEstimatorService.estimate(routeId, fromStop, toStop, 08:30, 3.2km, 2.1mps)
    → POST /predict/eta {hour_of_day:8, day_of_week:2, is_peak:true, ...}
    ← {predicted_seconds:1137, is_confident:true}
    → uses 1137s as Tier 0 ETA

Journeys assembled with ETAs and fares.

JourneyRankerService.rank([journey1, journey2, journey3])
  → POST /predict/rank {journeys:[{total_time_sec:2820,...}, ...]}
  ← {scores:[0.61, 1.0, 0.31], ranked_indices:[1, 0, 2], ml_used:true}
  → returns journey2 first, journey1 second, journey3 third

API returns ranked journeys to passenger app.
```

---

## Local Development Checklist

Before testing integration from `yugo-routing`:

```
[ ] yugo-ml-service venv is active
[ ] python training/train_eta.py has been run (models/eta_model.json exists)
[ ] python training/train_ranker.py has been run (models/ranker_model.txt exists)
[ ] python api/main.py is running on port 8088
[ ] curl http://localhost:8088/health returns eta_model_loaded: true
[ ] yugo-routing application.yml has yugo.ml.service.url=http://localhost:8088
    (or Eureka is running and yugo-ml-service is registered)
```