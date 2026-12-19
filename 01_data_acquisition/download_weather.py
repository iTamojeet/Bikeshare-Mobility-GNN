"""Hourly weather per city from the Open-Meteo historical archive (free, no key, same source for every city).

Fetched in UTC, then converted to local wall-clock time (naive) so it joins directly onto trip timestamps.
Weather is one point per city centre (a documented simplification).
Output: data/external/weather/<city>.parquet  [time_utc, time_local, <variables>]

Usage: python 01_data_acquisition/download_weather.py [--cities nyc,dc]
"""
from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common.s3 import http_get  # noqa: E402

URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "rain", "snowfall",
        "wind_speed_10m", "cloud_cover", "weather_code"]


def fetch_city(city: str) -> pl.DataFrame:
    c = cfg.CITIES[city]
    start = cfg.WINDOW_START.date().isoformat()
    end = (cfg.WINDOW_END_EXCL - timedelta(days=1)).date().isoformat()
    params = dict(latitude=c["center"][0], longitude=c["center"][1], start_date=start, end_date=end,
                  hourly=",".join(VARS), timezone="GMT")
    hourly = http_get(URL, params=params, timeout=180).json()["hourly"]
    df = pl.DataFrame(hourly).with_columns(
        pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M").alias("time_utc"))
    df = df.drop("time").with_columns(
        pl.col("time_utc").dt.replace_time_zone("UTC").dt.convert_time_zone(c["tz"])
        .dt.replace_time_zone(None).alias("time_local")
    )
    return df.select(["time_utc", "time_local"] + VARS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities")
    args = ap.parse_args()
    out_dir = cfg.EXTERNAL / "weather"
    out_dir.mkdir(parents=True, exist_ok=True)
    for city in cfg.select_cities(args.cities):
        df = fetch_city(city)
        expected = int((cfg.WINDOW_END_EXCL - cfg.WINDOW_START).total_seconds() // 3600)
        nulls = {v: int(df[v].null_count()) for v in VARS if df[v].null_count()}
        print(f"[{city}] rows={df.height:,} expected_utc_hours={expected:,} nulls={nulls or 'none'}")
        if df.height != expected:
            print("    WARNING: row count differs from the expected number of hours")
        df.write_parquet(out_dir / f"{city}.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
