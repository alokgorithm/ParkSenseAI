# ParkSense AI — Technical Approach Document

## 1. Problem Analysis

Bengaluru faces chronic parking-induced congestion. On-street illegal parking near commercial areas, metro stations, and intersections reduces effective lane capacity, causing ripple effects on traffic flow. Current enforcement is patrol-based, reactive, and lacks data-driven prioritization.

**Our Goal:** Build an AI-driven system that:
1. Detects illegal parking hotspots from 298K+ real violation records
2. Quantifies their congestion impact using multi-factor scoring
3. Predicts future hotspots for proactive enforcement
4. Recommends optimal resource allocation

---

## 2. Data Preprocessing

### 2.1 Raw Dataset
- **Source:** Bengaluru Traffic Police (ASTraM unit)
- **Records:** 298,450 parking violation records
- **Period:** November 2023 – April 2024 (~6 months)
- **Columns:** 24 fields including GPS coordinates, violation types, vehicle info, timestamps

### 2.2 Cleaning Pipeline
1. **Coordinate validation:** Removed records outside Bengaluru bounding box (lat: 12.5–13.5, lon: 77.0–78.0)
2. **Timestamp parsing:** Converted UTC timestamps to IST (+5:30), extracted hour, day_of_week, month
3. **Violation type parsing:** JSON array (`["WRONG PARKING","NO PARKING"]`) → Python lists for multi-label analysis
4. **Missing value handling:** Police station → 'Unknown', vehicle type → 'OTHERS', junction → 'No Junction'
5. **Deduplication:** Flagged potential device-duplicates (same vehicle + location + time window)

---

## 3. Feature Engineering

### 3.1 Temporal Features
- **Hour of day** (IST): 0-23
- **Day of week:** 0 (Monday) – 6 (Sunday)
- **Time period:** Late Night, Early Morning, Morning, Afternoon, Evening, Night
- **Rush hour flag:** Boolean (8-10 AM or 5-7 PM)
- **Month, Week:** For seasonal pattern analysis

### 3.2 Spatial Features
- **GPS coordinates:** Latitude/longitude (precision to 6 decimal places)
- **Police station:** 54 unique jurisdictions
- **Junction name:** 164 named BTP junctions
- **Geohash-equivalent:** Station + junction combination for zone identification

### 3.3 Severity Scoring (Custom Formula)

```
Severity Score = Σ(violation_weight) × rush_hour_multiplier
```

**Violation Weights:**
| Violation Type | Weight | Rationale |
|----------------|--------|-----------|
| DOUBLE PARKING | 10 | Blocks 2 lanes, maximum impact |
| PARKING IN A MAIN ROAD | 9 | High-traffic road obstruction |
| PARKING NEAR BUSTOP/SCHOOL/HOSPITAL | 8 | Safety-critical zones |
| PARKING NEAR ROAD CROSSING | 8 | Visibility obstruction at crossings |
| PARKING OPPOSITE ANOTHER VEHICLE | 7 | Narrowing road to single lane |
| NO PARKING | 6 | General illegal parking |
| WRONG PARKING | 5 | Minor positioning violation |
| DEFECTIVE NUMBER PLATE | 2 | Identification issue only |

**Rush Hour Multiplier:** 1.5x during 8-10 AM and 5-7 PM (congestion amplification)

---

## 4. AI/ML Models

### 4.1 DBSCAN Spatial Clustering (Hotspot Detection)

**Algorithm:** Density-Based Spatial Clustering of Applications with Noise
- **Distance metric:** Haversine (great-circle distance on Earth's surface)
- **Parameters:**
  - `eps` = 0.3 km (cluster radius, user-adjustable)
  - `min_samples` = 50 (minimum violations to form a hotspot, user-adjustable)
- **Implementation:** scikit-learn DBSCAN with `ball_tree` algorithm
- **Input:** Radians-converted GPS coordinates
- **Output:** Cluster labels → hotspot centroids with aggregate statistics

**Why DBSCAN over K-Means:**
- No need to pre-specify number of clusters
- Identifies noise points (isolated violations)
- Handles irregularly shaped urban hotspots
- Supports haversine metric for geographic data

### 4.2 Predictive Hotspot Forecasting

**Approach:** Historical pattern extrapolation with risk scoring

1. Aggregate violations by (police_station × day_of_week × hour)
2. Normalize by total weeks of data → weekly average per slot
3. Sum across time slots per station → predicted weekly volume
4. Compute risk score:

```
Risk Score = 0.5 × Normalized(Predicted Volume) + 0.5 × Normalized(Avg Severity)
```

5. Identify peak hour and peak day per station
6. Rank zones by risk score for proactive deployment

### 4.3 Repeat Offender Analysis

**Method:** Vehicle-level aggregation and pattern detection
- Group all violations by anonymized vehicle number
- Compute: total violations, unique locations, violation span, frequency
- Filter by configurable threshold (default: ≥3 violations)
- Calculate `violations_per_week` = total / (span_days / 7 + 1)
- Breakdown by vehicle type and police station

### 4.4 Enforcement Priority Scoring

**Multi-factor composite score:**
```
Priority = 0.40 × Norm(Violation Density) + 0.35 × Norm(Avg Severity) + 0.25 × Norm(Rush Hour %)
```
All components are Min-Max normalized to [0, 1] then scaled to 0-100.

---

## 5. Congestion Impact Quantification

### 5.1 Lane-Block Impact Model

```
Lane Impact = Vehicle Size Factor × Violation Multiplier
```

**Vehicle Size Factors:**
| Vehicle Type | Factor | Rationale |
|---|---|---|
| Private Bus / Tanker | 1.5 | Large vehicle, blocks full lane |
| LGV | 1.3 | Large goods vehicle |
| Maxi-Cab / Van | 1.1-1.2 | Medium vehicle |
| Car / Jeep | 1.0 | Standard vehicle |
| Auto | 0.6-0.7 | Smaller three-wheeler |
| Scooter / Motorcycle | 0.3-0.4 | Minimal lane blockage |

**Violation Multipliers:**
| Violation | Multiplier |
|---|---|
| Double Parking | 2.0x (blocks additional lane) |
| Opposite Another Vehicle | 1.8x (narrows to single lane) |
| Main Road Parking | 1.5x (high-traffic road) |
| Near Road Crossing | 1.4x (visibility + flow impact) |
| No Parking / Wrong Parking | 1.0x (standard impact) |

### 5.2 Zone-Level Congestion Score
Aggregated per hotspot zone: total lane-impact score × temporal density = congestion risk score

---

## 6. What-If Enforcement Simulator

**Model:** Resource allocation optimization

**Inputs:**
- Number of officers to deploy
- Hours per day per zone
- Deterrence rate (% violation reduction from officer presence)

**Computation:**
```
daily_violations = zone_violations / total_days
prevented_daily = daily_violations × deterrence_rate × (hours / 24)
prevented_monthly = prevented_daily × 30
efficiency = total_prevented / officer_hours
```

**Output:** Per-zone violation reduction, total monthly impact, efficiency curve (diminishing returns with more officers)

---

## 7. Key Insights Discovered

1. **Scooters and cars** account for 62% of all parking violations
2. **Rush hour violations** have 1.5x higher severity impact on congestion
3. A small percentage of vehicles are **chronic repeat offenders** causing disproportionate violations
4. **DBSCAN identifies 15-25 major hotspot clusters** across Bengaluru
5. **Top 3 police station jurisdictions** account for ~25% of all violations
6. Violation patterns show strong **day-of-week and hour-of-day periodicity**
7. **Double parking and main road violations** have the highest congestion impact

---

## 8. Evaluation

### Dashboard Functionality
- ✅ All 8 pages load correctly with real data
- ✅ Filters work across date range, police station, vehicle type, violation type
- ✅ Maps render with correct GPS coordinates
- ✅ DBSCAN parameters are user-adjustable
- ✅ What-If simulator produces reasonable estimates

### Model Validation
- DBSCAN clusters align with known Bengaluru congestion corridors (Koramangala, Whitefield, Electronic City)
- Severity scoring produces intuitive rankings (double parking > wrong parking)
- Predictive model captures weekly periodicity observed in raw data
- Enforcement simulator shows expected diminishing returns with officer count

---

## 9. Future Roadmap

1. **Real-time Integration:** Connect to live ASTraM feed for real-time hotspot updates
2. **Traffic Speed Correlation:** Overlay Google Maps / TomTom speed data to validate congestion impact
3. **Mobile App:** Officer-facing app with live hotspot alerts and navigation
4. **API Service:** RESTful API for integration with existing BTP systems
5. **Deep Learning:** LSTM-based time-series forecasting for improved prediction accuracy
6. **Computer Vision:** Camera-based automatic parking violation detection
