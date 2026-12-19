"""Offline smoke tests for Stage 1 using synthetic data (no network)."""
from __future__ import annotations

import importlib.util
import io
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg  # noqa: E402
from common import s3, trips  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "01_data_acquisition" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NEW_CSV = (
    "ride_id,rideable_type,started_at,ended_at,start_station_name,start_station_id,end_station_name,end_station_id,"
    "start_lat,start_lng,end_lat,end_lng,member_casual\n"
    "A1,classic_bike,2024-01-01 00:10:05.123,2024-01-01 00:20:00.500,W 1 St,6140.05,W 2 St,6141.1,40.70,-74.00,40.71,-74.01,member\n"
    "A2,electric_bike,2024-01-01 01:00:00,2024-01-01 01:05:00,W 2 St,6141.1,W 1 St,6140.05,40.71,-74.01,40.70,-74.00,casual\n"
    "A3,electric_bike,2024-01-01 02:00:00,2024-01-01 02:05:00,,,W 1 St,6140.05,40.70,-74.00,40.70,-74.00,casual\n"
    "A4,classic_bike,2023-12-31 23:59:59,2024-01-01 00:05:00,W 1 St,6140.05,W 2 St,6141.1,40.70,-74.00,0,0,member\n"
    "A5,classic_bike,2024-01-02 08:00:00,2024-01-02 08:09:00,Depot Test,9999,W 1 St,6140.05,40.72,-74.02,40.70,-74.00,member\n"
)
OLD_CSV = (
    "tripduration,starttime,stoptime,start station id,start station name,start station latitude,"
    "start station longitude,end station id,end station name,end station latitude,end station longitude\n"
    "600,1/5/2024 3:04,1/5/2024 3:14,31200.0,Dupont,38.91,-77.04,31201,Logan,38.92,-77.03\n"
)


def _zip(path: Path, files: dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for n, content in files.items():
            z.writestr(n, content)
    return path


def test_new_schema_and_junk_members(tmp_path):
    z = _zip(tmp_path / "202401-x.zip", {"a.csv": NEW_CSV, "__MACOSX/._a.csv": "garbage", "readme.txt": "x"})
    df, st = trips.read_zip(z)
    assert df.height == 5 and st["n_csv"] == 1
    assert df["start_time"].null_count() == 0
    assert df["start_time"][0] == datetime(2024, 1, 1, 0, 10, 5)  # milliseconds dropped
    assert df["start_station_id"][0] == "6140.05"  # not mangled
    assert st["n_start_station_null"] == 1
    kept, n_out = trips.apply_window(df, cfg.WINDOW_START, cfg.WINDOW_END_EXCL)
    assert n_out == 1 and kept.height == 4


def test_old_schema_aliases_and_float_suffix(tmp_path):
    df, st = trips.read_zip(_zip(tmp_path / "202401-y.zip", {"o.csv": OLD_CSV}))
    assert df["start_station_id"][0] == "31200" and st["n_ids_float_fixed"] == 1
    assert df["start_time"][0] == datetime(2024, 1, 5, 3, 4)


def test_missing_columns_raises(tmp_path):
    with pytest.raises(trips.SchemaError):
        trips.read_zip(_zip(tmp_path / "202401-z.zip", {"b.csv": "a,b\n1,2\n"}))


def test_s3_listing_and_month_selection():
    xml = """<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
    <IsTruncated>true</IsTruncated><NextContinuationToken>tok</NextContinuationToken>
    <Contents><Key>202401-citibike-tripdata.zip</Key><Size>10</Size></Contents>
    <Contents><Key>JC-202401-citibike-tripdata.csv.zip</Key><Size>5</Size></Contents>
    <Contents><Key>202402-citibike-tripdata.csv.zip</Key><Size>7</Size></Contents>
    <Contents><Key>202402-citibike-tripdata.zip</Key><Size>9</Size></Contents></ListBucketResult>"""
    page, tok = s3.parse_listing(xml)
    assert tok == "tok" and len(page) == 4
    sel = s3.select_month_keys(page, cfg.CITIES["nyc"]["key_regex"], ["202401", "202402", "202403"])
    assert set(sel) == {"202401", "202402"} and sel["202402"][0] == "202402-citibike-tripdata.zip"


def test_months():
    assert cfg.MONTHS[0] == "202401" and cfg.MONTHS[-1] == "202512" and len(cfg.MONTHS) == 24


def test_end_to_end_stations_and_qc(tmp_path, monkeypatch):
    bt, bs = _load("build_trips_parquet"), _load("build_stations")
    for mod in (cfg,):
        monkeypatch.setattr(mod, "RAW_TRIPS", tmp_path / "raw")
        monkeypatch.setattr(mod, "INTERIM_TRIPS", tmp_path / "interim" / "trips")
        monkeypatch.setattr(mod, "INTERIM_STATIONS", tmp_path / "interim" / "stations")
        monkeypatch.setattr(mod, "QC_TRIPS_CSV", tmp_path / "interim" / "qc.csv")
        monkeypatch.setattr(mod, "STATIONS_SUMMARY_CSV", tmp_path / "interim" / "stations" / "s.csv")
    _zip(cfg.RAW_TRIPS / "nyc" / "202401-citibike-tripdata.zip", {"a.csv": NEW_CSV})
    r = bt.process_month("nyc", "202401", bt.find_zip("nyc", "202401"), cfg.INTERIM_TRIPS / "nyc" / "202401.parquet")
    assert r["n_rows_raw"] == 5 and r["n_rows_kept"] == 4 and r["n_outside_window"] == 1
    bt.update_qc([r])
    bt.update_qc([r])  # idempotent
    assert pl.read_csv(cfg.QC_TRIPS_CSV, schema_overrides={"month": pl.String}).height == 1
    summ = bs.build_city("nyc")
    st = pl.read_parquet(cfg.INTERIM_STATIONS / "nyc.parquet").sort("station_id")
    assert st["station_id"].to_list() == ["6140.05", "6141.1", "9999"]
    s1 = st.filter(pl.col("station_id") == "6140.05").row(0, named=True)
    assert s1["n_start"] == 1 and s1["n_end"] == 3 and s1["name"] == "W 1 St"
    assert abs(s1["lat"] - 40.70) < 1e-9 and s1["coord_spread_m"] < 1
    assert st.filter(pl.col("station_id") == "9999")["test_like"][0] is True
    assert summ["n_stations"] == 3


def test_weather_utc_to_local(monkeypatch):
    wx = _load("download_weather")

    class R:
        def json(self):
            n = 4
            h = {"time": ["2024-03-10T05:00", "2024-03-10T06:00", "2024-03-10T07:00", "2024-03-10T08:00"]}
            for v in wx.VARS:
                h[v] = [1.0] * n
            return {"hourly": h}

    monkeypatch.setattr(wx, "http_get", lambda *a, **k: R())
    df = wx.fetch_city("nyc")
    # 2024-03-10: US spring-forward at 02:00 local (07:00 UTC). 06:00 UTC = 01:00 EST, 07:00 UTC = 03:00 EDT
    assert df["time_local"].to_list()[1:3] == [datetime(2024, 3, 10, 1), datetime(2024, 3, 10, 3)]


def test_calendar_and_inventory(tmp_path, monkeypatch):
    for k, v in dict(EXTERNAL=tmp_path / "ext", DOCS=tmp_path / "docs", QC_TRIPS_CSV=tmp_path / "qc.csv",
                     STATIONS_SUMMARY_CSV=tmp_path / "ss.csv").items():
        monkeypatch.setattr(cfg, k, v)
    _load("build_calendar").main()
    cal = pl.read_parquet(cfg.EXTERNAL / "calendar.parquet")
    assert cal.height == 731 and cal.filter(pl.col("date") == datetime(2024, 7, 4).date())["is_federal_holiday"][0]
    pl.DataFrame([dict(city="nyc", month="202401", n_rows_raw=10, n_rows_kept=9, n_start_station_null=1,
                       n_end_station_null=0, n_start_time_null=0)]).write_csv(cfg.QC_TRIPS_CSV)
    assert _load("inventory").main() == 0
    assert "missing months" in (cfg.DOCS / "DATA_INVENTORY.md").read_text()
