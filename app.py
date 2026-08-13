"""
ParkSense AI — Bengaluru Parking Intelligence Platform
=======================================================
Interactive Streamlit dashboard for detecting illegal parking
hotspots and quantifying their impact on traffic flow.

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium.plugins import HeatMap, MarkerCluster
from streamlit_folium import st_folium
import json
import sys
import os

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import (
    load_and_clean_data, detect_hotspots, get_station_analytics,
    get_hourly_heatmap_data, get_daily_trend, get_violation_breakdown,
    estimate_congestion_impact, predict_future_hotspots,
    analyze_repeat_offenders, simulate_enforcement, VIOLATION_SEVERITY
)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="ParkSense AI — Bengaluru Parking Intelligence",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS — LIGHT THEME
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Hero header */
    .hero-header {
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 50%, #818cf8 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        position: relative;
        overflow: hidden;
        box-shadow: 0 4px 20px rgba(79, 70, 229, 0.25);
    }
    .hero-header::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 400px;
        height: 400px;
        background: radial-gradient(circle, rgba(255,255,255,0.15) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-header h1 {
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
        position: relative;
        z-index: 1;
    }
    .hero-header p {
        font-size: 1rem;
        opacity: 0.9;
        margin: 0.5rem 0 0 0;
        font-weight: 300;
        position: relative;
        z-index: 1;
    }

    /* Metric cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.4rem;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(79, 70, 229, 0.12);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4f46e5, #7c3aed, #6366f1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-weight: 600;
        margin-top: 0.3rem;
    }
    .metric-delta {
        font-size: 0.75rem;
        color: #d97706;
        margin-top: 0.2rem;
    }

    /* Section headers */
    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #1e293b;
        margin: 1.5rem 0 0.8rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #c7d2fe;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Hotspot card */
    .hotspot-card {
        background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
        border: 1px solid #c7d2fe;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .hotspot-rank {
        font-size: 1.8rem;
        font-weight: 900;
        color: #4f46e5;
        line-height: 1;
    }
    .hotspot-name {
        font-size: 0.95rem;
        font-weight: 600;
        color: #1e293b;
        margin-top: 0.2rem;
    }
    .hotspot-stat {
        font-size: 0.75rem;
        color: #64748b;
    }
    .hotspot-badge {
        display: inline-block;
        background: rgba(239, 68, 68, 0.12);
        color: #dc2626;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.7rem;
        font-weight: 600;
    }
    .hotspot-badge-med {
        background: rgba(245, 158, 11, 0.12);
        color: #d97706;
    }
    .hotspot-badge-low {
        background: rgba(34, 197, 94, 0.12);
        color: #16a34a;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #eef2ff 0%, #f8fafc 100%);
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING (cached)
# ============================================================
@st.cache_data(show_spinner="🔄 Loading 298K+ violation records...")
def load_data():
    df = load_and_clean_data()
    df = estimate_congestion_impact(df)
    return df

@st.cache_data(show_spinner="🔍 Detecting hotspots with DBSCAN...")
def compute_hotspots(_df, eps_km, min_samples):
    # Sample for speed — 30K records is enough for accurate clustering
    if len(_df) > 30000:
        sample = _df.sample(n=30000, random_state=42)
    else:
        sample = _df
    clustered, hotspots = detect_hotspots(sample, eps_km=eps_km, min_samples=min(min_samples, max(5, len(sample)//100)))
    return clustered, hotspots

# Pre-compute default hotspots once at load time
@st.cache_data(show_spinner="🔍 Computing enforcement zones...")
def precompute_hotspots(_df):
    if len(_df) > 30000:
        sample = _df.sample(n=30000, random_state=42)
    else:
        sample = _df
    _, hotspots = detect_hotspots(sample, eps_km=0.3, min_samples=min(50, max(5, len(sample)//100)))
    return hotspots


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0;">
        <div style="font-size: 2.5rem;">🅿️</div>
        <div style="font-size: 1.2rem; font-weight: 800; 
             background: linear-gradient(135deg, #4f46e5, #7c3aed);
             -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            ParkSense AI
        </div>
        <div style="font-size: 0.7rem; color: #64748b; letter-spacing: 2px; text-transform: uppercase;">
            Bengaluru Parking Intelligence
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Navigation
    page = st.radio(
        "🧭 Navigation",
        ["📊 Overview Dashboard", "🗺️ Hotspot Map", "⏰ Temporal Analysis",
         "🏛️ Station Analytics", "🚨 Enforcement Priority",
         "🔮 Predictive Model", "🔁 Repeat Offenders", "🎮 What-If Simulator"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    # Global filters
    st.markdown("### 🎛️ Filters")

    # Load data once
    raw_df = load_data()

    # Date range
    min_date = pd.to_datetime(raw_df['date'].min())
    max_date = pd.to_datetime(raw_df['date'].max())
    date_range = st.date_input(
        "Date Range", value=(min_date, max_date),
        min_value=min_date, max_value=max_date,
    )

    # Police station
    all_stations = sorted(raw_df['police_station'].unique())
    sel_stations = st.multiselect("Police Station", all_stations, default=[])

    # Vehicle type
    all_vtypes = sorted(raw_df['vehicle_type'].dropna().unique())
    sel_vtypes = st.multiselect("Vehicle Type", all_vtypes, default=[])

    # Violation type
    all_viols = sorted(raw_df['primary_violation'].unique())
    sel_viols = st.multiselect("Violation Type", all_viols, default=[])

    # Apply filters
    df = raw_df.copy()
    if len(date_range) == 2:
        df = df[(pd.to_datetime(df['date']) >= pd.to_datetime(date_range[0])) &
                (pd.to_datetime(df['date']) <= pd.to_datetime(date_range[1]))]
    if sel_stations:
        df = df[df['police_station'].isin(sel_stations)]
    if sel_vtypes:
        df = df[df['vehicle_type'].isin(sel_vtypes)]
    if sel_viols:
        df = df[df['primary_violation'].isin(sel_viols)]

    st.markdown("---")
    st.markdown(f"**📌 Active:** {len(df):,} / {len(raw_df):,} records")


# ============================================================
# CHART THEME HELPER
# ============================================================
CHART_TEMPLATE = 'plotly_white'
CHART_BG = 'rgba(255,255,255,0)'
MAP_TILES = 'CartoDB positron'


# ============================================================
# PAGE: OVERVIEW DASHBOARD
# ============================================================
if page == "📊 Overview Dashboard":
    st.markdown("""
    <div class="hero-header">
        <h1>📊 Overview Dashboard</h1>
        <p>City-wide snapshot of illegal parking violations and congestion impact across Bengaluru</p>
    </div>
    """, unsafe_allow_html=True)

    # --- KPI Metrics ---
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    rush_pct = df['is_rush_hour'].mean() * 100
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(df):,}</div><div class="metric-label">Total Violations</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{df["police_station"].nunique()}</div><div class="metric-label">Police Stations</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{df["vehicle_number"].nunique():,}</div><div class="metric-label">Unique Vehicles</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{df["severity_score"].mean():.1f}</div><div class="metric-label">Avg Severity</div></div>', unsafe_allow_html=True)
    with c5:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{rush_pct:.1f}%</div><div class="metric-label">Rush Hour %</div></div>', unsafe_allow_html=True)
    with c6:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{df["lane_impact"].mean():.2f}</div><div class="metric-label">Avg Lane Impact</div></div>', unsafe_allow_html=True)

    st.markdown('')

    # --- Daily trend ---
    st.markdown('<div class="section-header">📈 Daily Violation Trend</div>', unsafe_allow_html=True)
    daily = get_daily_trend(df)
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=daily['date'], y=daily['count'], name='Daily Count',
        line=dict(color='rgba(99,102,241,0.4)', width=1), mode='lines',
        fill='tozeroy', fillcolor='rgba(99,102,241,0.1)'
    ))
    fig_trend.add_trace(go.Scatter(
        x=daily['date'], y=daily['rolling_7d'], name='7-Day Avg',
        line=dict(color='#4f46e5', width=3), mode='lines'
    ))
    fig_trend.update_layout(
        template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        height=280, margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation='h', y=1.1),
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    # --- Vehicle type & Violation treemap ---
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">🚗 Violations by Vehicle Type</div>', unsafe_allow_html=True)
        vt = df['vehicle_type'].value_counts().head(10).reset_index()
        vt.columns = ['vehicle_type', 'count']
        fig_vt = px.bar(vt, x='vehicle_type', y='count',
                        color='count',
                        color_continuous_scale=['#dbeafe', '#93c5fd', '#6366f1', '#4f46e5'])
        fig_vt.update_layout(
            template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
            height=320, margin=dict(l=0, r=0, t=10, b=0),
            coloraxis_showscale=False, xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_vt, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">🌳 Violation Impact Treemap</div>', unsafe_allow_html=True)
        vb = get_violation_breakdown(df)
        fig_tree = px.treemap(
            vb, path=['violation_type'], values='impact_score',
            color='severity_weight',
            color_continuous_scale=['#dbeafe', '#93c5fd', '#6366f1', '#4f46e5'],
        )
        fig_tree.update_layout(
            template=CHART_TEMPLATE, paper_bgcolor=CHART_BG,
            height=320, margin=dict(l=0, r=0, t=10, b=0),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_tree, use_container_width=True)

    # --- Severity Distribution ---
    st.markdown('<div class="section-header">📊 Severity Score Distribution</div>', unsafe_allow_html=True)
    fig_sev = px.histogram(df, x='severity_score', nbins=40, template=CHART_TEMPLATE,
                           color_discrete_sequence=['#6366f1'])
    fig_sev.update_layout(paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
                          height=250, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_sev, use_container_width=True)


# ============================================================
# PAGE: HOTSPOT MAP
# ============================================================
elif page == "🗺️ Hotspot Map":
    st.markdown("""
    <div class="hero-header">
        <h1>🗺️ Hotspot Risk Map</h1>
        <p>DBSCAN spatial clustering identifies violation-dense enforcement zones across Bengaluru</p>
    </div>
    """, unsafe_allow_html=True)

    # DBSCAN Controls
    mc1, mc2 = st.columns(2)
    with mc1:
        eps_km = st.slider("🎯 Cluster Radius (km)", 0.1, 1.0, 0.3, 0.05)
    with mc2:
        min_samples = st.slider("📊 Min Violations per Cluster", 10, 200, 50, 10)

    clustered_df, hotspots = compute_hotspots(df, eps_km, min_samples)

    # Map + Hotspot cards side by side
    map_col, card_col = st.columns([3, 1])

    with map_col:
        m = folium.Map(
            location=[df['latitude'].mean(), df['longitude'].mean()],
            zoom_start=12, tiles=MAP_TILES,
        )

        # Heatmap layer
        heat_data = df[['latitude', 'longitude', 'severity_score']].values.tolist()
        HeatMap(
            heat_data, radius=15, blur=20, max_zoom=15,
            gradient={0.2: '#3b82f6', 0.4: '#6366f1', 0.6: '#f59e0b', 0.8: '#f97316', 1.0: '#ef4444'}
        ).add_to(m)

        # Hotspot markers
        if len(hotspots) > 0:
            for _, h in hotspots.iterrows():
                severity_color = '#ef4444' if h['avg_severity'] > 8 else ('#f59e0b' if h['avg_severity'] > 5 else '#22c55e')
                folium.CircleMarker(
                    location=[h['center_lat'], h['center_lon']],
                    radius=max(8, min(25, h['n_violations'] / 50)),
                    color=severity_color, fill=True, fillColor=severity_color,
                    fillOpacity=0.5, weight=2,
                    popup=folium.Popup(
                        f"<b>Hotspot #{h['rank']}</b><br>"
                        f"<b>{h['top_police_station']}</b><br>"
                        f"Violations: {h['n_violations']:,}<br>"
                        f"Avg Severity: {h['avg_severity']:.1f}<br>"
                        f"Rush Hour: {h['rush_hour_pct']:.0f}%<br>"
                        f"Priority: {h['enforcement_priority']:.0f}/100<br>"
                        f"Top Violation: {h['top_violation']}<br>"
                        f"Peak Hour: {int(h['peak_hour'])}:00",
                        max_width=300
                    ),
                ).add_to(m)

        st_folium(m, width=None, height=500, returned_objects=[])

    with card_col:
        st.markdown(f"**Found {len(hotspots)} hotspots**")
        if len(hotspots) > 0:
            for _, h in hotspots.head(8).iterrows():
                badge_cls = 'hotspot-badge' if h['avg_severity'] > 8 else (
                    'hotspot-badge hotspot-badge-med' if h['avg_severity'] > 5 else 'hotspot-badge hotspot-badge-low')
                st.markdown(f"""
                <div class="hotspot-card">
                    <div class="hotspot-rank">#{int(h['rank'])}</div>
                    <div class="hotspot-name">{h['top_police_station']}</div>
                    <div class="hotspot-stat">{h['n_violations']:,} violations • Sev: {h['avg_severity']:.1f}</div>
                    <div class="hotspot-stat">Rush: {h['rush_hour_pct']:.0f}% • Peak: {int(h['peak_hour'])}:00</div>
                    <span class="{badge_cls}">Priority: {h['enforcement_priority']:.0f}</span>
                </div>
                """, unsafe_allow_html=True)


# ============================================================
# PAGE: TEMPORAL ANALYSIS
# ============================================================
elif page == "⏰ Temporal Analysis":
    st.markdown("""
    <div class="hero-header">
        <h1>⏰ Temporal Intelligence</h1>
        <p>When do parking violations peak? Discover hour-of-day and day-of-week patterns</p>
    </div>
    """, unsafe_allow_html=True)

    # Hour × Day heatmap
    st.markdown('<div class="section-header">🔥 Hour × Day Violation Heatmap</div>', unsafe_allow_html=True)
    hm = get_hourly_heatmap_data(df)
    hm_pivot = hm.pivot_table(index='day_label', columns='hour', values='count', fill_value=0)
    day_order = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    hm_pivot = hm_pivot.reindex(day_order)

    fig_hm = px.imshow(
        hm_pivot, aspect='auto',
        color_continuous_scale=['#f8fafc', '#c7d2fe', '#818cf8', '#4f46e5', '#312e81'],
        labels=dict(x='Hour (IST)', y='Day', color='Violations'),
    )
    fig_hm.update_layout(
        template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, height=350,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    # Hourly profile + Day of week
    tc1, tc2 = st.columns(2)

    with tc1:
        st.markdown('<div class="section-header">🕐 Hourly Violation Profile</div>', unsafe_allow_html=True)
        hourly = df.groupby('hour').size().reset_index(name='count')
        rush_hours = list(range(8, 11)) + list(range(17, 20))
        fig_h = go.Figure()
        fig_h.add_trace(go.Bar(
            x=hourly['hour'], y=hourly['count'],
            marker_color=['#ef4444' if h in rush_hours else '#6366f1' for h in hourly['hour']],
        ))
        fig_h.update_layout(
            template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
            height=300, margin=dict(l=0, r=0, t=10, b=0),
            xaxis=dict(title='Hour (IST)', dtick=1),
        )
        st.plotly_chart(fig_h, use_container_width=True)
        st.caption("🔴 Rush hours (8-10 AM, 5-7 PM) highlighted in red")

    with tc2:
        st.markdown('<div class="section-header">📅 Day-of-Week Distribution</div>', unsafe_allow_html=True)
        dow = df.groupby('day_name').agg(count=('id', 'count'), avg_sev=('severity_score', 'mean')).reset_index()
        dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow['day_name'] = pd.Categorical(dow['day_name'], categories=dow_order, ordered=True)
        dow = dow.sort_values('day_name')
        fig_dow = px.bar(dow, x='day_name', y='count', color='avg_sev',
                         color_continuous_scale=['#dbeafe', '#6366f1', '#4f46e5'])
        fig_dow.update_layout(
            template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
            height=300, margin=dict(l=0, r=0, t=10, b=0),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_dow, use_container_width=True)

    # Rush hour vs non-rush comparison
    st.markdown('<div class="section-header">⚡ Rush Hour Impact</div>', unsafe_allow_html=True)
    rc1, rc2, rc3 = st.columns(3)
    rush = df[df['is_rush_hour']]
    non_rush = df[~df['is_rush_hour']]
    with rc1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(rush):,}</div><div class="metric-label">Rush Hour Violations</div><div class="metric-delta">{len(rush)/len(df)*100:.1f}% of total</div></div>', unsafe_allow_html=True)
    with rc2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{rush["severity_score"].mean():.1f}</div><div class="metric-label">Rush Avg Severity</div><div class="metric-delta">vs {non_rush["severity_score"].mean():.1f} non-rush</div></div>', unsafe_allow_html=True)
    with rc3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{rush["lane_impact"].mean():.2f}</div><div class="metric-label">Rush Avg Lane Impact</div><div class="metric-delta">vs {non_rush["lane_impact"].mean():.2f} non-rush</div></div>', unsafe_allow_html=True)


# ============================================================
# PAGE: STATION ANALYTICS
# ============================================================
elif page == "🏛️ Station Analytics":
    st.markdown("""
    <div class="hero-header">
        <h1>🏛️ Police Station Analytics</h1>
        <p>Jurisdiction-level performance metrics and coverage analysis</p>
    </div>
    """, unsafe_allow_html=True)

    stats = get_station_analytics(df)

    # KPIs
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(stats)}</div><div class="metric-label">Active Stations</div></div>', unsafe_allow_html=True)
    with sc2:
        top_s = stats.iloc[0] if len(stats) > 0 else None
        st.markdown(f'<div class="metric-card"><div class="metric-value">{top_s["police_station"][:15] if top_s is not None else "N/A"}</div><div class="metric-label">Highest Priority</div></div>', unsafe_allow_html=True)
    with sc3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{stats["total_violations"].mean():.0f}</div><div class="metric-label">Avg Violations/Station</div></div>', unsafe_allow_html=True)

    # Station map
    st.markdown('<div class="section-header">🗺️ Station Coverage Map</div>', unsafe_allow_html=True)
    m2 = folium.Map(location=[df['latitude'].mean(), df['longitude'].mean()], zoom_start=12, tiles=MAP_TILES)
    for _, s in stats.iterrows():
        color = '#ef4444' if s['priority_score'] > 70 else ('#f59e0b' if s['priority_score'] > 40 else '#22c55e')
        folium.CircleMarker(
            location=[s['center_lat'], s['center_lon']],
            radius=max(6, min(20, s['total_violations'] / 200)),
            color=color, fill=True, fillColor=color, fillOpacity=0.5,
            popup=f"<b>{s['police_station']}</b><br>Violations: {s['total_violations']:,}<br>Priority: {s['priority_score']:.0f}/100",
        ).add_to(m2)
    st_folium(m2, width=None, height=400, returned_objects=[])

    # Station ranking table
    st.markdown('<div class="section-header">📊 Station Priority Ranking</div>', unsafe_allow_html=True)
    display_stats = stats[['rank', 'police_station', 'total_violations', 'avg_severity',
                           'rush_hour_pct', 'unique_vehicles', 'priority_score']].copy()
    display_stats.columns = ['#', 'Station', 'Violations', 'Avg Severity', 'Rush %', 'Vehicles', 'Priority']
    st.dataframe(display_stats, use_container_width=True, hide_index=True, height=400)


# ============================================================
# PAGE: ENFORCEMENT PRIORITY
# ============================================================
elif page == "🚨 Enforcement Priority":
    st.markdown("""
    <div class="hero-header">
        <h1>🚨 Enforcement Priority Engine</h1>
        <p>AI-computed priority scores: 40% Density + 35% Severity + 25% Rush Hour Impact</p>
    </div>
    """, unsafe_allow_html=True)

    hotspots = precompute_hotspots(df)
    stats = get_station_analytics(df)

    if len(hotspots) > 0:
        # Priority bar chart
        st.markdown('<div class="section-header">🏆 Top Enforcement Zones</div>', unsafe_allow_html=True)
        fig_ep = px.bar(
            hotspots.head(15), x='top_police_station', y='enforcement_priority',
            color='avg_severity',
            color_continuous_scale=['#dbeafe', '#6366f1', '#f59e0b', '#ef4444'],
            hover_data=['n_violations', 'rush_hour_pct', 'peak_hour'],
        )
        fig_ep.update_layout(
            template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
            height=400, margin=dict(l=0, r=0, t=10, b=0),
            xaxis_tickangle=-30, coloraxis_showscale=True,
            xaxis_title='', yaxis_title='Priority Score (0-100)',
        )
        st.plotly_chart(fig_ep, use_container_width=True)

        # Patrol schedule
        st.markdown('<div class="section-header">📋 Recommended Patrol Schedule</div>', unsafe_allow_html=True)
        schedule = hotspots.head(10)[['rank', 'top_police_station', 'peak_hour', 'n_violations',
                                      'avg_severity', 'rush_hour_pct', 'enforcement_priority']].copy()
        schedule['recommended_time'] = schedule['peak_hour'].apply(
            lambda h: f"{max(0, int(h)-1)}:00 – {min(23, int(h)+1)}:00 IST"
        )
        schedule = schedule.rename(columns={
            'rank': '#', 'top_police_station': 'Zone', 'peak_hour': 'Peak Hr',
            'n_violations': 'Violations', 'avg_severity': 'Avg Sev',
            'rush_hour_pct': 'Rush %', 'enforcement_priority': 'Priority',
            'recommended_time': 'Patrol Window',
        })
        st.dataframe(schedule, use_container_width=True, hide_index=True)

    # Congestion impact by violation type
    st.markdown('<div class="section-header">🚦 Congestion Impact by Violation Type</div>', unsafe_allow_html=True)
    impact_by_type = df.groupby('primary_violation').agg(
        avg_impact=('lane_impact', 'mean'),
        total_impact=('lane_impact', 'sum'),
        count=('id', 'count'),
    ).reset_index().sort_values('total_impact', ascending=False)

    fig_imp = px.bar(
        impact_by_type, x='primary_violation', y='total_impact',
        color='avg_impact',
        color_continuous_scale=['#dbeafe', '#6366f1', '#f59e0b', '#ef4444'],
    )
    fig_imp.update_layout(
        template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        height=350, margin=dict(l=0, r=0, t=10, b=0),
        coloraxis_showscale=True, xaxis_tickangle=-30,
    )
    st.plotly_chart(fig_imp, use_container_width=True)


# ============================================================
# PAGE: PREDICTIVE MODEL
# ============================================================
elif page == "🔮 Predictive Model":
    st.markdown("""
    <div class="hero-header">
        <h1>🔮 Predictive Hotspot Forecasting</h1>
        <p>AI-powered prediction of next week's parking violation hotspots based on historical patterns</p>
    </div>
    """, unsafe_allow_html=True)

    station_pred, hourly_pred, patterns = predict_future_hotspots(df)

    # KPIs
    kc1, kc2, kc3, kc4 = st.columns(4)
    with kc1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{station_pred["predicted_weekly_violations"].sum():,}</div><div class="metric-label">Predicted Weekly Violations</div><div class="metric-delta">Across all zones</div></div>', unsafe_allow_html=True)
    with kc2:
        top = station_pred.iloc[0] if len(station_pred) > 0 else None
        st.markdown(f'<div class="metric-card"><div class="metric-value">{top["police_station"][:12] if top is not None else "N/A"}.</div><div class="metric-label">Highest Risk Zone</div><div class="metric-delta">Score: {top["risk_score"]:.0f}/100</div></div>', unsafe_allow_html=True)
    with kc3:
        peak_h = hourly_pred.loc[hourly_pred['predicted_violations'].idxmax(), 'hour'] if len(hourly_pred) > 0 else 0
        st.markdown(f'<div class="metric-card"><div class="metric-value">{int(peak_h)}:00</div><div class="metric-label">Predicted Peak Hour</div><div class="metric-delta">IST</div></div>', unsafe_allow_html=True)
    with kc4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(station_pred[station_pred["risk_score"] >= 60])}</div><div class="metric-label">High-Risk Zones</div><div class="metric-delta">Score ≥ 60/100</div></div>', unsafe_allow_html=True)

    st.markdown('')

    # Predicted hotspot map
    st.markdown('<div class="section-header">🗺️ Predicted Hotspot Risk Map (Next Week)</div>', unsafe_allow_html=True)
    m3 = folium.Map(location=[df['latitude'].mean(), df['longitude'].mean()], zoom_start=12, tiles=MAP_TILES)
    for _, s in station_pred.head(20).iterrows():
        risk = s['risk_score']
        color = '#ef4444' if risk >= 70 else ('#f59e0b' if risk >= 40 else '#22c55e')
        folium.CircleMarker(
            location=[s['center_lat'], s['center_lon']],
            radius=max(6, min(22, s['predicted_weekly_violations'] / 30)),
            color=color, fill=True, fillColor=color, fillOpacity=0.6,
            popup=f"<b>{s['police_station']}</b><br>Predicted: {s['predicted_weekly_violations']}/week<br>Risk: {s['risk_score']:.0f}/100<br>Peak: {s['peak_day_name']} {int(s['peak_hour'])}:00",
        ).add_to(m3)
    st_folium(m3, width=None, height=450, returned_objects=[])

    pc1, pc2 = st.columns(2)
    with pc1:
        st.markdown('<div class="section-header">📊 Predicted Hourly Profile</div>', unsafe_allow_html=True)
        rush_hours = list(range(8, 11)) + list(range(17, 20))
        fig_hp = go.Figure()
        fig_hp.add_trace(go.Bar(
            x=hourly_pred['hour'], y=hourly_pred['predicted_violations'],
            marker_color=['#ef4444' if h in rush_hours else '#6366f1' for h in hourly_pred['hour']],
        ))
        fig_hp.update_layout(template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
                             height=300, margin=dict(l=0, r=0, t=10, b=0),
                             xaxis=dict(title='Hour (IST)', dtick=1), yaxis=dict(title='Predicted Violations'))
        st.plotly_chart(fig_hp, use_container_width=True)

    with pc2:
        st.markdown('<div class="section-header">🏆 Top 10 Predicted Risk Zones</div>', unsafe_allow_html=True)
        display_pred = station_pred[['rank', 'police_station', 'predicted_weekly_violations',
                                      'avg_severity', 'peak_day_name', 'peak_hour', 'risk_score']].head(10)
        display_pred = display_pred.rename(columns={
            'rank': '#', 'police_station': 'Station', 'predicted_weekly_violations': 'Pred. Violations',
            'avg_severity': 'Avg Sev', 'peak_day_name': 'Peak Day', 'peak_hour': 'Peak Hr', 'risk_score': 'Risk Score',
        })
        st.dataframe(display_pred, use_container_width=True, hide_index=True, height=350)

    st.markdown("""
    <div style="background: linear-gradient(135deg, #eef2ff, #e0e7ff); border-radius: 12px; padding: 1.2rem; margin-top: 1rem; border: 1px solid #c7d2fe;">
        <b style="color: #4f46e5;">🧮 Prediction Methodology:</b><br>
        <span style="color: #1e293b;">Predictions generated using historical pattern analysis: weekly violation counts normalized per zone, combined with severity trends, projected forward. Risk Score = 50% × Predicted Volume + 50% × Average Severity.</span>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PAGE: REPEAT OFFENDERS
# ============================================================
elif page == "🔁 Repeat Offenders":
    st.markdown("""
    <div class="hero-header">
        <h1>🔁 Repeat Offender Intelligence</h1>
        <p>Identifying chronic parking violators to enable targeted enforcement and behavioral deterrence</p>
    </div>
    """, unsafe_allow_html=True)

    min_v = st.slider("Minimum violations to classify as repeat offender", 2, 20, 3, 1)
    repeat, summary, vtype_bk, station_bk = analyze_repeat_offenders(df, min_violations=min_v)

    rc1, rc2, rc3, rc4, rc5 = st.columns(5)
    with rc1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{summary["total_vehicles"]:,}</div><div class="metric-label">Total Vehicles</div></div>', unsafe_allow_html=True)
    with rc2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{summary["repeat_offenders"]:,}</div><div class="metric-label">Repeat Offenders</div><div class="metric-delta">{summary["repeat_pct"]:.1f}% of vehicles</div></div>', unsafe_allow_html=True)
    with rc3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{summary["repeat_violations"]:,}</div><div class="metric-label">Their Violations</div><div class="metric-delta">{summary["repeat_violations_pct"]:.1f}% of total</div></div>', unsafe_allow_html=True)
    with rc4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{summary["worst_offender_count"]}</div><div class="metric-label">Worst Offender</div><div class="metric-delta">Max violations by 1 vehicle</div></div>', unsafe_allow_html=True)
    with rc5:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{summary["avg_repeat_violations"]:.1f}</div><div class="metric-label">Avg per Offender</div></div>', unsafe_allow_html=True)

    st.markdown('')
    oc1, oc2 = st.columns([3, 2])

    with oc1:
        st.markdown('<div class="section-header">🚗 Top 15 Repeat Offenders</div>', unsafe_allow_html=True)
        if len(repeat) > 0:
            disp = repeat[['rank', 'vehicle_number', 'vehicle_type', 'total_violations',
                           'unique_locations', 'unique_stations', 'avg_severity',
                           'violations_per_week', 'most_common_violation', 'most_common_station']].head(15)
            disp = disp.rename(columns={
                'rank': '#', 'vehicle_number': 'Vehicle', 'vehicle_type': 'Type',
                'total_violations': 'Violations', 'unique_locations': 'Locations',
                'unique_stations': 'Stations', 'avg_severity': 'Avg Sev',
                'violations_per_week': 'Per Week', 'most_common_violation': 'Top Violation',
                'most_common_station': 'Top Station',
            })
            st.dataframe(disp, use_container_width=True, hide_index=True, height=500)
        else:
            st.info("No repeat offenders found with the current filter.")

    with oc2:
        st.markdown('<div class="section-header">🚗 By Vehicle Type</div>', unsafe_allow_html=True)
        if len(vtype_bk) > 0:
            fig_vt = px.bar(vtype_bk, x='vehicle_type', y='count', color='avg_violations',
                            color_continuous_scale=['#dbeafe', '#93c5fd', '#6366f1', '#4f46e5'])
            fig_vt.update_layout(template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
                                 height=230, margin=dict(l=0, r=0, t=10, b=0),
                                 coloraxis_showscale=False, xaxis_tickangle=-30, xaxis_title='', yaxis_title='Repeat Offenders')
            st.plotly_chart(fig_vt, use_container_width=True)

        st.markdown('<div class="section-header">🏛️ By Police Station</div>', unsafe_allow_html=True)
        if len(station_bk) > 0:
            fig_sb = px.bar(station_bk.head(10), x='most_common_station', y='repeat_offenders',
                            color='avg_violations', color_continuous_scale=['#dbeafe', '#93c5fd', '#6366f1', '#4f46e5'])
            fig_sb.update_layout(template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
                                 height=230, margin=dict(l=0, r=0, t=10, b=0),
                                 coloraxis_showscale=False, xaxis_tickangle=-30, xaxis_title='', yaxis_title='Repeat Offenders')
            st.plotly_chart(fig_sb, use_container_width=True)

    if summary['repeat_pct'] > 0:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #fef2f2, #fee2e2); border-radius: 12px; padding: 1.2rem; margin-top: 1rem; border: 1px solid #fecaca;">
            <b style="color: #dc2626;">⚠️ Key Insight:</b><br>
            <span style="color: #991b1b;">Only <b>{summary['repeat_pct']:.1f}%</b> of vehicles are repeat offenders, but they account for <b>{summary['repeat_violations_pct']:.1f}%</b> of all violations. Targeting these {summary['repeat_offenders']:,} chronic violators could dramatically reduce overall illegal parking.</span>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# PAGE: WHAT-IF SIMULATOR
# ============================================================
elif page == "🎮 What-If Simulator":
    st.markdown("""
    <div class="hero-header">
        <h1>🎮 What-If Enforcement Simulator</h1>
        <p>Model the impact of deploying officers to hotspot zones • Optimize resource allocation</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">🎛️ Simulation Parameters</div>', unsafe_allow_html=True)
    wc1, wc2, wc3 = st.columns(3)
    with wc1:
        n_officers = st.slider("👮 Officers to Deploy", 1, 20, 5)
    with wc2:
        hours = st.slider("🕐 Hours per Day per Zone", 1, 12, 4)
    with wc3:
        deterrence = st.slider("📉 Deterrence Rate (%)", 5, 50, 15) / 100

    hotspots = precompute_hotspots(df)

    if len(hotspots) == 0:
        st.warning("No hotspots found. Adjust filters.")
    else:
        sim_results, sim_impact = simulate_enforcement(df, hotspots, n_officers, hours, deterrence)

        ic1, ic2, ic3, ic4 = st.columns(4)
        with ic1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{n_officers}</div><div class="metric-label">Officers Deployed</div><div class="metric-delta">{hours}hrs/day each</div></div>', unsafe_allow_html=True)
        with ic2:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{sim_impact["total_prevented_monthly"]:,.0f}</div><div class="metric-label">Violations Prevented/Month</div></div>', unsafe_allow_html=True)
        with ic3:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{sim_impact["officer_hours_monthly"]:,}</div><div class="metric-label">Officer-Hours/Month</div></div>', unsafe_allow_html=True)
        with ic4:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{sim_impact["violations_per_officer_hour"]}</div><div class="metric-label">Prevented per Officer-Hour</div></div>', unsafe_allow_html=True)

        st.markdown('')
        st.markdown('<div class="section-header">📊 Per-Zone Enforcement Impact</div>', unsafe_allow_html=True)
        if len(sim_results) > 0:
            st.dataframe(sim_results.rename(columns={
                'zone': 'Zone', 'current_daily': 'Current Daily',
                'prevented_daily': 'Prevented/Day', 'prevented_monthly': 'Prevented/Month',
                'severity_saved': 'Severity Saved', 'reduction_pct': 'Reduction %',
            }), use_container_width=True, hide_index=True)

        wc1, wc2 = st.columns(2)
        with wc1:
            st.markdown('<div class="section-header">📉 Violations Prevented by Zone</div>', unsafe_allow_html=True)
            if len(sim_results) > 0:
                fig_sim = px.bar(sim_results, x='zone', y='prevented_monthly', color='severity_saved',
                                 color_continuous_scale=['#eef2ff', '#a5b4fc', '#6366f1', '#f59e0b', '#ef4444'])
                fig_sim.update_layout(template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
                                      height=350, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False,
                                      xaxis_tickangle=-20, xaxis_title='', yaxis_title='Prevented/Month')
                st.plotly_chart(fig_sim, use_container_width=True)

        with wc2:
            st.markdown('<div class="section-header">📈 Efficiency Curve</div>', unsafe_allow_html=True)
            efficiencies = []
            for n in range(1, 21):
                _, imp = simulate_enforcement(df, hotspots, n, hours, deterrence)
                efficiencies.append({'officers': n, 'prevented': imp['total_prevented_monthly'],
                                     'per_officer_hour': imp['violations_per_officer_hour']})
            eff_df = pd.DataFrame(efficiencies)
            fig_eff = make_subplots(specs=[[{"secondary_y": True}]])
            fig_eff.add_trace(go.Scatter(x=eff_df['officers'], y=eff_df['prevented'], mode='lines+markers',
                                         name='Total Prevented', line=dict(color='#6366f1', width=3)), secondary_y=False)
            fig_eff.add_trace(go.Scatter(x=eff_df['officers'], y=eff_df['per_officer_hour'], mode='lines+markers',
                                         name='Per Officer-Hour', line=dict(color='#f59e0b', width=2, dash='dot')), secondary_y=True)
            fig_eff.add_vline(x=n_officers, line_dash='dash', line_color='#ef4444', annotation_text=f'Current ({n_officers})')
            fig_eff.update_layout(template=CHART_TEMPLATE, paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
                                  height=350, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation='h', y=1.12))
            fig_eff.update_yaxes(title_text='Prevented/Month', secondary_y=False)
            fig_eff.update_yaxes(title_text='Per Officer-Hour', secondary_y=True)
            st.plotly_chart(fig_eff, use_container_width=True)

        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #f0fdf4, #dcfce7); border-radius: 12px; padding: 1.2rem; margin-top: 1rem; border: 1px solid #bbf7d0;">
            <b style="color: #16a34a;">💰 ROI Summary:</b><br>
            <span style="color: #14532d;">Deploying <b>{n_officers} officers</b> for <b>{hours} hours/day</b> at top hotspot zones would prevent an estimated <b>{sim_impact['total_prevented_monthly']:,.0f} violations per month</b>. Each officer-hour prevents <b>{sim_impact['violations_per_officer_hour']:.2f} violations</b>.</span>
        </div>
        """, unsafe_allow_html=True)
