"""Build one station table per city from the standardised trip parquets.

Per station: mean coordinates (bbox-filtered), coordinate spread, modal name, trip counts, first/last seen,
and QC flags. Aggregation is month-by-month so memory stays small.

Usage: python 01_data_acquisition/build_stations.py [--cities nyc,chicago]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402

TEST_RX = r"(?i)(\btest\b|depot|warehouse|workshop|repair|\bshop\b|\bvirtual\b|\bmobile\b|\btemp)"
SPREAD_FLAG_M = 100.0


def month_aggregate(df: pl.DataFrame, bbox: tuple, center: tuple) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Per-station partial sums for one month, plus (station, name, count) rows."""
    lat0, lat1, lon0, lon1 = bbox
    parts = []
    for side in ("start", "end"):
        parts.append(
            df.select(
                pl.col(f"{side}_station_id").alias("station_id"),
                pl.col(f"{side}_station_name").alias("name"),
                pl.col(f"{side}_lat").alias("lat"),
                pl.col(f"{side}_lng").alias("lng"),
                pl.col(f"{side}_time").alias("t"),
            ).filter(pl.col("station_id").is_not_null()).with_columns(pl.lit(side == "start").alias("is_start"))
        )
    u = pl.concat(parts)
    ok = pl.col("lat").is_between(lat0, lat1) & pl.col("lng").is_between(lon0, lon1)
    u = u.with_columns(
        ok.alias("ok"),
        (pl.col("lat") - center[0]).alias("dlat"),
        (pl.col("lng") - center[1]).alias("dlng"),
    )
    agg = u.group_by("station_id").agg(
        pl.col("is_start").sum().alias("n_start"),
        (~pl.col("is_start")).sum().alias("n_end"),
        pl.col("t").min().alias("first_seen"),
        pl.col("t").max().alias("last_seen"),
        pl.col("ok").sum().alias("n_coord"),
        (pl.col("lat").is_not_null() & ~pl.col("ok")).sum().alias("n_bad_coord"),
        pl.col("dlat").filter(pl.col("ok")).sum().alias("dlat_sum"),
        (pl.col("dlat").filter(pl.col("ok")) ** 2).sum().alias("dlat_sq"),
        pl.col("dlng").filter(pl.col("ok")).sum().alias("dlng_sum"),
        (pl.col("dlng").filter(pl.col("ok")) ** 2).sum().alias("dlng_sq"),
    )
    names = (u.filter(pl.col("name").is_not_null())
             .group_by("station_id", "name").agg(pl.len().alias("cnt")))
    return agg, names


def combine(aggs: list[pl.DataFrame], names: list[pl.DataFrame], center: tuple) -> tuple[pl.DataFrame, int]:
    a = pl.concat(aggs).group_by("station_id").agg(
        pl.col("n_start").sum(), pl.col("n_end").sum(),
        pl.col("first_seen").min(), pl.col("last_seen").max(),
        pl.col("n_coord").sum(), pl.col("n_bad_coord").sum(),
        pl.col("dlat_sum").sum(), pl.col("dlat_sq").sum(),
        pl.col("dlng_sum").sum(), pl.col("dlng_sq").sum(),
    )
    n_no_coords = a.filter(pl.col("n_coord") == 0).height
    a = a.filter(pl.col("n_coord") > 0)
    n = pl.col("n_coord")
    mlat, mlng = pl.col("dlat_sum") / n, pl.col("dlng_sum") / n
    a = a.with_columns(
        (center[0] + mlat).alias("lat"),
        (center[1] + mlng).alias("lng"),
        (pl.col("dlat_sq") / n - mlat ** 2).clip(lower_bound=0).sqrt().alias("lat_std_deg"),
        (pl.col("dlng_sq") / n - mlng ** 2).clip(lower_bound=0).sqrt().alias("lng_std_deg"),
    ).with_columns(
        (((pl.col("lat_std_deg") * 111_000) ** 2
          + (pl.col("lng_std_deg") * 111_320 * (pl.col("lat") * math.pi / 180).cos()) ** 2).sqrt()
         ).alias("coord_spread_m")
    )
    nm = pl.concat(names).group_by("station_id", "name").agg(pl.col("cnt").sum())
    n_names = nm.group_by("station_id").agg(pl.len().alias("n_names"))
    top = nm.sort(["station_id", "cnt", "name"], descending=[False, True, False]).unique(
        subset="station_id", keep="first", maintain_order=True).select("station_id", "name")
    a = (a.join(top, on="station_id", how="left").join(n_names, on="station_id", how="left")
         .with_columns(
             pl.col("name").fill_null("").str.contains(TEST_RX).alias("test_like"),
             (pl.col("coord_spread_m") > SPREAD_FLAG_M).alias("multi_location"),
         ).drop("dlat_sum", "dlat_sq", "dlng_sum", "dlng_sq", "lat_std_deg", "lng_std_deg")
         .sort("station_id"))
    return a, n_no_coords


def build_city(city: str) -> dict | None:
    c = cfg.CITIES[city]
    files = sorted((cfg.INTERIM_TRIPS / city).glob("*.parquet"))
    if not files:
        print(f"[{city}] no trip parquets; skipping")
        return None
    aggs, names = [], []
    for f in files:
        ag, nm = month_aggregate(pl.read_parquet(f), c["bbox"], c["center"])
        aggs.append(ag)
        names.append(nm)
    st, n_no_coords = combine(aggs, names, c["center"])
    cfg.INTERIM_STATIONS.mkdir(parents=True, exist_ok=True)
    st.write_parquet(cfg.INTERIM_STATIONS / f"{city}.parquet")
    st.write_csv(cfg.INTERIM_STATIONS / f"{city}.csv")
    summ = dict(
        city=city, n_months=len(files), n_stations=st.height, n_dropped_no_coords=n_no_coords,
        n_test_like=int(st["test_like"].sum()), n_multi_location=int(st["multi_location"].sum()),
        n_bad_coord_obs=int(st["n_bad_coord"].sum()),
        n_trip_starts=int(st["n_start"].sum()), n_trip_ends=int(st["n_end"].sum()),
    )
    print(f"[{city}] {summ}")
    return summ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities")
    args = ap.parse_args()
    rows = [r for r in (build_city(c) for c in cfg.select_cities(args.cities)) if r]
    if rows:
        new = pl.DataFrame(rows)
        if cfg.STATIONS_SUMMARY_CSV.exists():
            old = pl.read_csv(cfg.STATIONS_SUMMARY_CSV)
            old = old.join(new.select("city"), on="city", how="anti")
            new = pl.concat([old, new.select(old.columns)], how="vertical")
        new.sort("city").write_csv(cfg.STATIONS_SUMMARY_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
