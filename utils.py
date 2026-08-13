"""
ParkSense AI — Data Processing & Analysis Utilities
=====================================================
Handles data loading, cleaning, clustering, severity scoring,
and all analytical computations for the dashboard.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import MinMaxScaler
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# DATA LOADING & CLEANING
# ============================================================

DATA_PATH = r'd:\ArkQube Projects\temop\theme1  jan to may police violation_anonymized791b166.csv'

# Violation severity weights (higher = more traffic impact)
VIOLATION_SEVERITY = {
    'DOUBLE PARKING': 10,
    'PARKING IN A MAIN ROAD': 9,
    'PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC': 8,
    'PARKING NEAR ROAD CROSSING': 8,
    'PARKING OPPOSITE TO ANOTHER PARKED VEHICLE': 7,
    'NO PARKING': 6,
    'WRONG PARKING': 5,
    'DEFECTIVE NUMBER PLATE': 2,
}

# Rush hour definitions (IST = UTC+5:30)
RUSH_HOURS_MORNING = list(range(8, 11))   # 8-10 AM
RUSH_HOURS_EVENING = list(range(17, 20))  # 5-7 PM


def load_and_clean_data():
    """Load raw CSV and perform cleaning + feature engineering."""
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    print(f"  Raw: {df.shape[0]:,} rows")

    # --- Drop rows with bad coordinates ---
    df = df.dropna(subset=['latitude', 'longitude'])
    df = df[(df['latitude'] > 12.5) & (df['latitude'] < 13.5)]
    df = df[(df['longitude'] > 77.0) & (df['longitude'] < 78.0)]

    # --- Parse timestamps ---
    df['created_datetime'] = pd.to_datetime(df['created_datetime'], errors='coerce')
    df = df.dropna(subset=['created_datetime'])

    # Convert to IST
    df['created_ist'] = df['created_datetime'] + pd.Timedelta(hours=5, minutes=30)
    df['hour'] = df['created_ist'].dt.hour
    df['day_of_week'] = df['created_ist'].dt.dayofweek  # 0=Mon
    df['day_name'] = df['created_ist'].dt.day_name()
    df['month'] = df['created_ist'].dt.month
    df['month_name'] = df['created_ist'].dt.month_name()
    df['date'] = df['created_ist'].dt.date
    df['week'] = df['created_ist'].dt.isocalendar().week.astype(int)

    # --- Parse violation types ---
    def parse_violations(v):
        if pd.isna(v):
            return []
        try:
            return json.loads(v.replace("'", '"'))
        except:
            return [v]

    df['violations_list'] = df['violation_type'].apply(parse_violations)
    df['n_violations'] = df['violations_list'].apply(len)

    # Primary violation (first in list)
    df['primary_violation'] = df['violations_list'].apply(
        lambda x: x[0] if len(x) > 0 else 'UNKNOWN'
    )

    # --- Compute severity score per record ---
    def compute_severity(violations, hour):
        base = sum(VIOLATION_SEVERITY.get(v, 3) for v in violations)
        # Rush hour multiplier
        if hour in RUSH_HOURS_MORNING or hour in RUSH_HOURS_EVENING:
            base *= 1.5
        return round(base, 1)

    df['severity_score'] = df.apply(
        lambda row: compute_severity(row['violations_list'], row['hour']), axis=1
    )

    # --- Time period labels ---
    def time_period(h):
        if 0 <= h < 6: return 'Late Night (12-6 AM)'
        elif 6 <= h < 9: return 'Early Morning (6-9 AM)'
        elif 9 <= h < 12: return 'Morning (9 AM-12 PM)'
        elif 12 <= h < 15: return 'Afternoon (12-3 PM)'
        elif 15 <= h < 18: return 'Evening (3-6 PM)'
        elif 18 <= h < 21: return 'Night (6-9 PM)'
        else: return 'Late Night (9 PM-12 AM)'

    df['time_period'] = df['hour'].apply(time_period)

    # --- Is rush hour ---
    df['is_rush_hour'] = df['hour'].apply(
        lambda h: h in RUSH_HOURS_MORNING or h in RUSH_HOURS_EVENING
    )

    # --- Clean police station ---
    df['police_station'] = df['police_station'].fillna('Unknown')

    # --- Clean junction name ---
    df['junction_name'] = df['junction_name'].fillna('No Junction')
    df['has_junction'] = df['junction_name'] != 'No Junction'

    # --- Clean vehicle type ---
    df['vehicle_type'] = df['vehicle_type'].fillna('OTHERS')

    # --- Clean validation status ---
    df['validation_status'] = df['validation_status'].fillna('pending')

    print(f"  Cleaned: {df.shape[0]:,} rows")
    return df


# ============================================================
# HOTSPOT DETECTION (DBSCAN Clustering)
# ============================================================

def detect_hotspots(df, eps_km=0.3, min_samples=50):
    """
    Use DBSCAN to find spatial clusters of parking violations.
    eps_km: radius in kilometers
    min_samples: minimum violations to form a hotspot
    """
    coords = df[['latitude', 'longitude']].values

    # Convert km to radians for haversine
    eps_rad = eps_km / 6371.0

    db = DBSCAN(eps=eps_rad, min_samples=min_samples, metric='haversine', algorithm='ball_tree')
    labels = db.fit_predict(np.radians(coords))

    df = df.copy()
    df['cluster'] = labels

    # Summarize clusters
    hotspots = []
    for cid in sorted(df[df['cluster'] >= 0]['cluster'].unique()):
        cluster_df = df[df['cluster'] == cid]
        hotspots.append({
            'cluster_id': cid,
            'center_lat': cluster_df['latitude'].mean(),
            'center_lon': cluster_df['longitude'].mean(),
            'n_violations': len(cluster_df),
            'avg_severity': cluster_df['severity_score'].mean(),
            'total_severity': cluster_df['severity_score'].sum(),
            'top_violation': cluster_df['primary_violation'].mode().iloc[0] if len(cluster_df) > 0 else 'N/A',
            'top_vehicle': cluster_df['vehicle_type'].mode().iloc[0] if len(cluster_df) > 0 else 'N/A',
            'top_police_station': cluster_df['police_station'].mode().iloc[0] if len(cluster_df) > 0 else 'N/A',
            'rush_hour_pct': cluster_df['is_rush_hour'].mean() * 100,
            'peak_hour': cluster_df['hour'].mode().iloc[0] if len(cluster_df) > 0 else 0,
            'location_sample': cluster_df['location'].iloc[0] if len(cluster_df) > 0 else 'N/A',
        })

    hotspots_df = pd.DataFrame(hotspots)
    if len(hotspots_df) > 0:
        # Compute enforcement priority score
        scaler = MinMaxScaler()
        if len(hotspots_df) > 1:
            hotspots_df['norm_count'] = scaler.fit_transform(hotspots_df[['n_violations']])
            hotspots_df['norm_severity'] = scaler.fit_transform(hotspots_df[['avg_severity']])
            hotspots_df['norm_rush'] = scaler.fit_transform(hotspots_df[['rush_hour_pct']])
        else:
            hotspots_df['norm_count'] = 1.0
            hotspots_df['norm_severity'] = 1.0
            hotspots_df['norm_rush'] = 1.0

        hotspots_df['enforcement_priority'] = (
            0.4 * hotspots_df['norm_count'] +
            0.35 * hotspots_df['norm_severity'] +
            0.25 * hotspots_df['norm_rush']
        ) * 100

        hotspots_df = hotspots_df.sort_values('enforcement_priority', ascending=False).reset_index(drop=True)
        hotspots_df['rank'] = range(1, len(hotspots_df) + 1)

    return df, hotspots_df


# ============================================================
# POLICE STATION ANALYTICS
# ============================================================

def get_station_analytics(df):
    """Compute per-police-station violation analytics."""
    stats = df.groupby('police_station').agg(
        total_violations=('id', 'count'),
        avg_severity=('severity_score', 'mean'),
        total_severity=('severity_score', 'sum'),
        rush_hour_pct=('is_rush_hour', 'mean'),
        unique_locations=('location', 'nunique'),
        unique_vehicles=('vehicle_number', 'nunique'),
        center_lat=('latitude', 'mean'),
        center_lon=('longitude', 'mean'),
    ).reset_index()

    stats['rush_hour_pct'] = (stats['rush_hour_pct'] * 100).round(1)
    stats['avg_severity'] = stats['avg_severity'].round(1)

    # Priority score
    if len(stats) > 1:
        scaler = MinMaxScaler()
        stats['priority_score'] = (
            0.4 * scaler.fit_transform(stats[['total_violations']]) +
            0.35 * scaler.fit_transform(stats[['avg_severity']]) +
            0.25 * scaler.fit_transform(stats[['rush_hour_pct']])
        ).flatten() * 100
    else:
        stats['priority_score'] = 100.0

    stats = stats.sort_values('priority_score', ascending=False).reset_index(drop=True)
    stats['rank'] = range(1, len(stats) + 1)
    return stats


# ============================================================
# TEMPORAL ANALYTICS
# ============================================================

def get_hourly_heatmap_data(df):
    """Get hour × day_of_week violation counts for heatmap."""
    pivot = df.groupby(['day_of_week', 'hour']).size().reset_index(name='count')
    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    pivot['day_label'] = pivot['day_of_week'].map(dict(enumerate(day_names)))
    return pivot


def get_daily_trend(df):
    """Get daily violation count trend."""
    daily = df.groupby('date').agg(
        count=('id', 'count'),
        avg_severity=('severity_score', 'mean'),
    ).reset_index()
    daily['date'] = pd.to_datetime(daily['date'])
    daily['rolling_7d'] = daily['count'].rolling(7, min_periods=1).mean()
    return daily


# ============================================================
# VIOLATION TYPE ANALYTICS
# ============================================================

def get_violation_breakdown(df):
    """Explode multi-label violations and count each type."""
    exploded = df.explode('violations_list')
    exploded = exploded[exploded['violations_list'].notna()]
    counts = exploded['violations_list'].value_counts().reset_index()
    counts.columns = ['violation_type', 'count']
    counts['severity_weight'] = counts['violation_type'].map(VIOLATION_SEVERITY).fillna(3)
    counts['impact_score'] = counts['count'] * counts['severity_weight']
    counts = counts.sort_values('impact_score', ascending=False)
    return counts


# ============================================================
# CONGESTION IMPACT ESTIMATION
# ============================================================

def estimate_congestion_impact(df):
    """
    Estimate lane-blocking impact of parking violations.
    Based on violation type and vehicle type.
    """
    # Lanes typically blocked by vehicle type
    vehicle_lane_impact = {
        'CAR': 1.0, 'MAXI-CAB': 1.2, 'PRIVATE BUS': 1.5,
        'LGV': 1.3, 'VAN': 1.1, 'TANKER': 1.5,
        'SCOOTER': 0.4, 'MOTOR CYCLE': 0.4, 'MOPED': 0.3,
        'PASSENGER AUTO': 0.6, 'GOODS AUTO': 0.7,
        'JEEP': 1.0, 'OTHERS': 0.8,
    }

    # Violation multiplier (double parking blocks more)
    violation_lane_mult = {
        'DOUBLE PARKING': 2.0,
        'PARKING IN A MAIN ROAD': 1.5,
        'PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC': 1.3,
        'PARKING NEAR ROAD CROSSING': 1.4,
        'PARKING OPPOSITE TO ANOTHER PARKED VEHICLE': 1.8,
        'NO PARKING': 1.0,
        'WRONG PARKING': 1.0,
        'DEFECTIVE NUMBER PLATE': 0.5,
    }

    df = df.copy()
    df['vehicle_impact'] = df['vehicle_type'].map(vehicle_lane_impact).fillna(0.8)
    df['violation_mult'] = df['primary_violation'].map(violation_lane_mult).fillna(1.0)
    df['lane_impact'] = df['vehicle_impact'] * df['violation_mult']

    return df


# ============================================================
# PREDICTIVE HOTSPOT FORECASTING
# ============================================================

def predict_future_hotspots(df, forecast_days=7):
    """
    Predict future violation hotspots based on historical patterns.
    Uses weekly/hourly patterns per police station to forecast next week.
    """
    from sklearn.linear_model import Ridge

    # Aggregate by station + day_of_week + hour
    patterns = df.groupby(['police_station', 'day_of_week', 'hour']).agg(
        avg_violations=('id', 'count'),
        avg_severity=('severity_score', 'mean'),
        center_lat=('latitude', 'mean'),
        center_lon=('longitude', 'mean'),
    ).reset_index()

    # Count weeks of data for normalization
    n_weeks = max(1, (df['date'].max() - df['date'].min()).days / 7)
    patterns['weekly_avg'] = patterns['avg_violations'] / n_weeks

    # Station-level weekly prediction
    station_pred = patterns.groupby('police_station').agg(
        predicted_weekly_violations=('weekly_avg', 'sum'),
        avg_severity=('avg_severity', 'mean'),
        center_lat=('center_lat', 'mean'),
        center_lon=('center_lon', 'mean'),
        peak_hour=('weekly_avg', lambda x: patterns.loc[x.index, 'hour'].iloc[x.argmax()]),
        peak_day=('weekly_avg', lambda x: patterns.loc[x.index, 'day_of_week'].iloc[x.argmax()]),
    ).reset_index()

    station_pred['predicted_weekly_violations'] = station_pred['predicted_weekly_violations'].round(0).astype(int)
    station_pred['avg_severity'] = station_pred['avg_severity'].round(1)

    # Risk score
    if len(station_pred) > 1:
        scaler = MinMaxScaler()
        station_pred['risk_score'] = (
            0.5 * scaler.fit_transform(station_pred[['predicted_weekly_violations']]) +
            0.5 * scaler.fit_transform(station_pred[['avg_severity']])
        ).flatten() * 100
    else:
        station_pred['risk_score'] = 100.0

    station_pred = station_pred.sort_values('risk_score', ascending=False).reset_index(drop=True)
    station_pred['rank'] = range(1, len(station_pred) + 1)

    day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    station_pred['peak_day_name'] = station_pred['peak_day'].map(dict(enumerate(day_names)))

    # Hourly prediction profile for top zones
    hourly_pred = patterns.groupby('hour')['weekly_avg'].sum().reset_index()
    hourly_pred.columns = ['hour', 'predicted_violations']

    return station_pred, hourly_pred, patterns


# ============================================================
# REPEAT OFFENDER ANALYSIS
# ============================================================

def analyze_repeat_offenders(df, min_violations=3):
    """
    Identify vehicles with repeat parking violations.
    Returns repeat offender stats and patterns.
    """
    # Count violations per vehicle
    vehicle_counts = df.groupby('vehicle_number').agg(
        total_violations=('id', 'count'),
        vehicle_type=('vehicle_type', 'first'),
        unique_locations=('location', 'nunique'),
        unique_stations=('police_station', 'nunique'),
        avg_severity=('severity_score', 'mean'),
        total_severity=('severity_score', 'sum'),
        first_violation=('created_ist', 'min'),
        last_violation=('created_ist', 'max'),
        most_common_violation=('primary_violation', lambda x: x.mode().iloc[0] if len(x) > 0 else 'N/A'),
        most_common_station=('police_station', lambda x: x.mode().iloc[0] if len(x) > 0 else 'N/A'),
    ).reset_index()

    # Filter repeat offenders
    repeat = vehicle_counts[vehicle_counts['total_violations'] >= min_violations].copy()
    repeat = repeat.sort_values('total_violations', ascending=False).reset_index(drop=True)
    repeat['rank'] = range(1, len(repeat) + 1)

    # Calculate days between first and last violation
    repeat['violation_span_days'] = (repeat['last_violation'] - repeat['first_violation']).dt.days
    repeat['violations_per_week'] = (repeat['total_violations'] / (repeat['violation_span_days'] / 7 + 1)).round(1)

    # Summary stats
    summary = {
        'total_vehicles': df['vehicle_number'].nunique(),
        'repeat_offenders': len(repeat),
        'repeat_pct': len(repeat) / max(df['vehicle_number'].nunique(), 1) * 100,
        'repeat_violations': repeat['total_violations'].sum() if len(repeat) > 0 else 0,
        'repeat_violations_pct': repeat['total_violations'].sum() / max(len(df), 1) * 100 if len(repeat) > 0 else 0,
        'worst_offender_count': repeat['total_violations'].max() if len(repeat) > 0 else 0,
        'avg_repeat_violations': repeat['total_violations'].mean() if len(repeat) > 0 else 0,
    }

    # Vehicle type breakdown of repeat offenders
    if len(repeat) > 0:
        vtype_breakdown = repeat.groupby('vehicle_type').agg(
            count=('vehicle_number', 'count'),
            avg_violations=('total_violations', 'mean'),
        ).reset_index().sort_values('count', ascending=False)
    else:
        vtype_breakdown = pd.DataFrame(columns=['vehicle_type', 'count', 'avg_violations'])

    # Station breakdown of repeat offenders
    if len(repeat) > 0:
        station_breakdown = repeat.groupby('most_common_station').agg(
            repeat_offenders=('vehicle_number', 'count'),
            avg_violations=('total_violations', 'mean'),
        ).reset_index().sort_values('repeat_offenders', ascending=False)
    else:
        station_breakdown = pd.DataFrame(columns=['most_common_station', 'repeat_offenders', 'avg_violations'])

    return repeat, summary, vtype_breakdown, station_breakdown


# ============================================================
# WHAT-IF ENFORCEMENT SIMULATOR
# ============================================================

def simulate_enforcement(df, hotspots_df, officers=5, hours_per_day=4, deterrence_rate=0.15):
    """
    Simulate the effect of deploying officers to top hotspot zones.
    Returns estimated violation reduction.
    """
    if len(hotspots_df) == 0:
        return pd.DataFrame(), {}

    results = []
    total_prevented = 0
    total_cost = officers * hours_per_day * 30  # monthly officer-hours

    for _, h in hotspots_df.head(officers).iterrows():
        daily_violations = h['n_violations'] / max(1, (df['date'].max() - df['date'].min()).days)
        prevented_daily = daily_violations * deterrence_rate * hours_per_day / 24
        prevented_monthly = prevented_daily * 30
        severity_saved = prevented_monthly * h['avg_severity']

        results.append({
            'zone': f"#{int(h['rank'])} {h['top_police_station']}",
            'current_daily': round(daily_violations, 1),
            'prevented_daily': round(prevented_daily, 1),
            'prevented_monthly': round(prevented_monthly, 0),
            'severity_saved': round(severity_saved, 0),
            'reduction_pct': round(deterrence_rate * hours_per_day / 24 * 100, 1),
        })
        total_prevented += prevented_monthly

    results_df = pd.DataFrame(results)
    impact = {
        'officers_deployed': officers,
        'hours_per_day': hours_per_day,
        'total_prevented_monthly': round(total_prevented, 0),
        'deterrence_rate': deterrence_rate,
        'officer_hours_monthly': total_cost,
        'violations_per_officer_hour': round(total_prevented / max(total_cost, 1), 2),
    }

    return results_df, impact


if __name__ == '__main__':
    # Quick test
    df = load_and_clean_data()
    print(f"\nTotal records: {len(df):,}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Police stations: {df['police_station'].nunique()}")
    print(f"Junctions: {df[df['has_junction']]['junction_name'].nunique()}")
    print(f"\nViolation types:")
    vb = get_violation_breakdown(df)
    print(vb.to_string(index=False))

