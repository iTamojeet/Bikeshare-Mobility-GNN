"""Shared configuration for Bikeshare-Mobility-GNN."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW_TRIPS = DATA / "raw" / "trips"
INTERIM_TRIPS = DATA / "interim" / "trips"
INTERIM_STATIONS = DATA / "interim" / "stations"
EXTERNAL = DATA / "external"
QC_TRIPS_CSV = DATA / "interim" / "qc_trips.csv"
STATIONS_SUMMARY_CSV = INTERIM_STATIONS / "stations_summary.csv"
DOCS = ROOT / "docs"

# Study window: trips starting in [WINDOW_START, WINDOW_END_EXCL), local wall-clock time.
WINDOW_START = datetime(2024, 1, 1)
WINDOW_END_EXCL = datetime(2026, 1, 1)


def _month_list() -> list[str]:
    out, y, m = [], WINDOW_START.year, WINDOW_START.month
    while datetime(y, m, 1) < WINDOW_END_EXCL:
        out.append(f"{y}{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out


MONTHS = _month_list()  # 202401 ... 202512

SOURCE_CITY = "nyc"
TARGET_CITIES = ["chicago", "dc", "boston"]

# bbox = (lat_min, lat_max, lon_min, lon_max); generous, used only to drop garbage coordinates.
CITIES = {
    "nyc": dict(
        label="New York City (Citi Bike)",
        base_url="https://s3.amazonaws.com/tripdata",
        key_regex=r"^(?P<ym>\d{6})-citibike-tripdata",
        tz="America/New_York",
        bbox=(40.45, 40.95, -74.30, -73.65),
        center=(40.7128, -74.0060),
    ),
    "chicago": dict(
        label="Chicago (Divvy)",
        base_url="https://divvy-tripdata.s3.amazonaws.com",
        key_regex=r"^(?P<ym>\d{6})-divvy-tripdata",
        tz="America/Chicago",
        bbox=(41.60, 42.10, -87.95, -87.50),
        center=(41.8781, -87.6298),
    ),
    "dc": dict(
        label="Washington DC region (Capital Bikeshare)",
        base_url="https://s3.amazonaws.com/capitalbikeshare-data",
        key_regex=r"^(?P<ym>\d{6})-capitalbikeshare-tripdata",
        tz="America/New_York",
        bbox=(38.70, 39.25, -77.55, -76.80),
        center=(38.9072, -77.0369),
    ),
    "boston": dict(
        label="Boston region (Blue Bikes)",
        base_url="https://s3.amazonaws.com/hubway-data",
        key_regex=r"^(?P<ym>\d{6})-bluebikes-tripdata",
        tz="America/New_York",
        bbox=(42.20, 42.60, -71.35, -70.80),
        center=(42.3601, -71.0589),
    ),
}


def select_cities(arg: str | None) -> list[str]:
    if not arg:
        return list(CITIES)
    names = [c.strip() for c in arg.split(",") if c.strip()]
    bad = [c for c in names if c not in CITIES]
    if bad:
        raise SystemExit(f"Unknown city {bad}; choose from {list(CITIES)}")
    return names


def select_months(arg: str | None) -> list[str]:
    if not arg:
        return list(MONTHS)
    months = [m.strip() for m in arg.split(",") if m.strip()]
    bad = [m for m in months if m not in MONTHS]
    if bad:
        raise SystemExit(f"Month(s) {bad} outside study window {MONTHS[0]}..{MONTHS[-1]}")
    return months

# ---- Stage 2 ----
PROCESSED = DATA / "processed"
TRAIN_END = datetime(2025, 7, 1)  # train: [WINDOW_START, TRAIN_END)
VAL_END = datetime(2025, 9, 1)  # val: [TRAIN_END, VAL_END); test: [VAL_END, WINDOW_END_EXCL)
MIN_ACTIVE_DAYS_TRAIN = 180  # station needs trips on at least this many training days
MIN_ACTIVE_DAYS_TEST = 30  # ... and on at least this many test days
OUTAGE_DAYS = 14  # a run of this many empty days inside a station's life is an outage, not demand
BLOCK_M = 2000.0  # spatial block size for the held-out stations
HOLDOUT_FRAC = 0.2
SEED = 42
GRAPH_SIGMA_M = 1000.0
GRAPH_MIN_WEIGHT = 0.1
GRAPH_K = 8