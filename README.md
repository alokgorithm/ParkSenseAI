# 🅿️ ParkSense AI — Bengaluru Parking Intelligence Platform

> **AI-driven detection of illegal parking hotspots, congestion impact quantification, and targeted enforcement optimization for Bengaluru Traffic Police**

*Built for Gridlock Hackathon 2.0 — Round 2 (Prototype Phase) | Theme 1: Parking-Induced Congestion*

---

## 🎯 Problem Statement

**On-street illegal parking and spillover parking near commercial areas, metro stations, and events choke carriageways and intersections in Bengaluru.**

Current enforcement is patrol-based and reactive. There is no heatmap of parking violations vs. congestion impact, making it difficult to prioritize enforcement zones.

**ParkSense AI** answers: *"How can AI-driven parking intelligence detect illegal parking hotspots and quantify their impact on traffic flow to enable targeted enforcement?"*

---

## 💡 Solution Overview

ParkSense AI is an **interactive intelligence dashboard** that transforms 298,450 real parking violation records from Bengaluru Traffic Police (ASTraM) into actionable insights:

1. **🗺️ Hotspot Detection** — DBSCAN spatial clustering identifies violation-dense zones across Bengaluru
2. **⚡ Severity Scoring** — Multi-factor scoring: violation type × vehicle size × road type × time of day
3. **🔮 Predictive Forecasting** — AI predicts next week's hotspots based on historical patterns
4. **🔁 Repeat Offender Intelligence** — Identifies chronic violators for targeted enforcement
5. **🎮 What-If Simulator** — Model the impact of deploying officers to optimize resource allocation
6. **🚦 Congestion Impact** — Quantifies lane-blocking impact of each violation type

---

## 📊 Dashboard Pages (8 Pages)

| Page | Description |
|------|-------------|
| 📊 Overview Dashboard | KPI metrics, daily trends, vehicle type breakdown, violation treemap |
| 🗺️ Hotspot Map | Interactive heatmap + DBSCAN clusters with adjustable parameters |
| ⏰ Temporal Analysis | Hour×Day heatmap, rush hour patterns, day-of-week trends |
| 🏛️ Station Analytics | Per-police-station ranking and coverage map |
| 🚨 Enforcement Priority | AI-computed priority scoring, patrol schedule recommendations |
| 🔮 Predictive Model | Next-week hotspot forecasting with risk scores |
| 🔁 Repeat Offenders | Chronic violator identification and pattern analysis |
| 🎮 What-If Simulator | Enforcement deployment impact modeling with ROI analysis |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Frontend** | Streamlit (interactive dashboard) |
| **Mapping** | Folium + Leaflet.js (heatmaps, circle markers) |
| **Charts** | Plotly (interactive plots, treemaps) |
| **ML/Clustering** | scikit-learn DBSCAN (haversine metric) |
| **Spatial** | H3 hexagonal indexing |
| **Data Processing** | pandas, NumPy |
| **Language** | Python 3.10+ |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Installation

```bash
# Clone/extract the project
cd parksense

# Install dependencies
pip install -r requirements.txt

# Run the dashboard
python -m streamlit run app.py
```

The dashboard will open at **http://localhost:8501**

### Dataset
Place the dataset file at:
```
d:\ArkQube Projects\temop\theme1  jan to may police violation_anonymized791b166.csv
```

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────┐
│                    ParkSense AI                       │
├──────────────────────────────────────────────────────┤
│  Streamlit Frontend (8 Interactive Pages)             │
│  ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌─────────┐ │
│  │Overview │ │ Hotspot  │ │Temporal  │ │Station  │ │
│  │Dashboard│ │   Map    │ │Analysis  │ │Analytics│ │
│  └─────────┘ └──────────┘ └──────────┘ └─────────┘ │
│  ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌─────────┐ │
│  │Enforce  │ │Predictive│ │ Repeat   │ │ What-If │ │
│  │Priority │ │  Model   │ │Offenders │ │Simulator│ │
│  └─────────┘ └──────────┘ └──────────┘ └─────────┘ │
├──────────────────────────────────────────────────────┤
│  Analytics Engine (utils.py)                         │
│  ┌──────────────┐ ┌───────────────┐ ┌─────────────┐│
│  │ DBSCAN       │ │ Severity      │ │ Prediction  ││
│  │ Clustering   │ │ Scoring       │ │ Forecasting ││
│  └──────────────┘ └───────────────┘ └─────────────┘│
│  ┌──────────────┐ ┌───────────────┐ ┌─────────────┐│
│  │ Repeat       │ │ Congestion    │ │ What-If     ││
│  │ Offender     │ │ Impact Model  │ │ Simulation  ││
│  └──────────────┘ └───────────────┘ └─────────────┘│
├──────────────────────────────────────────────────────┤
│  Data Layer                                          │
│  298,450 violation records | 54 police stations      │
│  164 junctions | 6 months | Bengaluru, Karnataka     │
└──────────────────────────────────────────────────────┘
```

---

## 📈 Key Insights from Data

- **298,450** parking violation records across **54 police stations**
- **Scooters (32%) and Cars (30%)** are the most common violators
- **Rush hour violations** (8-10 AM, 5-7 PM) have **1.5x higher severity**
- **Top 3 hotspot zones** account for **~25%** of all violations
- A small % of vehicles are **repeat offenders** causing disproportionate violations
- **DBSCAN clustering** identifies **15-25 major hotspot zones** across Bengaluru

---

## 📁 File Structure

```
parksense/
├── app.py              # Main Streamlit dashboard (1100+ lines)
├── utils.py            # Analytics engine (470+ lines)
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── APPROACH.md         # Detailed technical approach
└── .streamlit/
    └── config.toml     # Dark theme configuration
```

---

## 👥 Team

*[Your Team Name]*

---

## 📄 License

Built for Gridlock Hackathon 2.0 by Flipkart × HackerEarth × Bengaluru Traffic Police (ASTraM)
