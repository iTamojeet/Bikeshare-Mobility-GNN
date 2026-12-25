"""Build the model-ready dense dataset per city: node selection, tensors, masks, features, splits, normalisation.

Output in data/processed/<city>/:
  counts.npy       uint16 (T, N, 2)  hourly [outflow, inflow] per station (local wall-clock hours)
  open_mask.npy    bool   (T, N)     True where the station is operating and the hour is not DST-ambiguous
  time_valid.npy   bool   (T,)       False for DST-repeated / skipped hours
  temporal.npy     float32 (T, F)    weather + calendar features (unnormalised; see norm.json)
  stations.parquet node table (static geo features, block id, spatial_holdout flag)
  meta.json, norm.json
Usage: python 02_preprocessing_and_graphs/02_build_city_dataset.py [--cities nyc,dc]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common import mobility as mob  # noqa: E402

STATIC_COLS = ["dist_center_km", "elevation_m", "dist_nearest_transit_m", "poi_transit_400m", "poi_education_400m",
               "poi_food_400m", "poi_shop_400m", "poi_office_400m", "poi_leisure_400m", "poi_total_400m"]
WEATHER_COLS = ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "wind_speed_10m", "cloud_cover"]
CAL_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday", "is_weekend"]


def temporal_features(city: str, hours: pl.Series) -> np.ndarray:
    wx = pl.read_parquet(cfg.EXTERNAL / "weather" / f"{city}.parquet")
    wx = wx.group_by("time_local").agg([pl.col(c).mean() for c in WEATHER_COLS])  # DST repeat hour -> mean
    cal = pl.read_parquet(cfg.EXTERNAL / "calendar.parquet").select("date", "is_federal_holiday")
    hf = (pl.DataFrame({"time_local": hours}).join(wx, on="time_local", how="left").sort("time_local")
          .with_columns([pl.col(c).fill_null(strategy="forward").fill_null(strategy="backward") for c in WEATHER_COLS])
          .with_columns(pl.col("time_local").dt.date().alias("date"))
          .join(cal, on="date", how="left"))
    h = hf["time_local"].dt.hour().to_numpy()
    dow = hf["time_local"].dt.weekday().to_numpy() - 1  # Monday = 0
    cols = [hf[c].to_numpy().astype(np.float32) for c in WEATHER_COLS]
    cols += [np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), np.sin(2 * np.pi * dow / 7),
             np.cos(2 * np.pi * dow / 7), hf["is_federal_holiday"].fill_null(False).to_numpy().astype(np.float32),
             (dow >= 5).astype(np.float32)]
    return np.column_stack(cols).astype(np.float32)


def build_city(city: str) -> None:
    out = cfg.PROCESSED / city
    ws, we = cfg.WINDOW_START, cfg.WINDOW_END_EXCL
    hours = pl.datetime_range(ws, we - timedelta(hours=1), "1h", eager=True)
    T = len(hours)
    tr_end = int((cfg.TRAIN_END - ws).total_seconds() // 3600)
    va_end = int((cfg.VAL_END - ws).total_seconds() // 3600)
    sel = {}

    st = pl.read_parquet(cfg.INTERIM_STATIONS / f"{city}.parquet").select("station_id", "name", "test_like", "multi_location")
    geo = pl.read_parquet(cfg.EXTERNAL / "geo" / f"{city}_station_features.parquet")
    cand = geo.join(st, on="station_id", how="inner")
    sel["n_stations_total"] = cand.height
    cand = cand.filter(~pl.col("test_like") & ~pl.col("multi_location"))
    sel["n_after_flag_filter"] = cand.height
    sparse = pl.read_parquet(out / "hourly_counts.parquet")
    cand = cand.filter(pl.col("station_id").is_in(sparse["station_id"].unique().implode())).sort("station_id")
    ids = cand["station_id"].to_list()

    counts = mob.build_dense(sparse, ids, ws, T)
    daily = counts.reshape(T // 24, 24, len(ids), 2).sum(axis=(1, 3))  # (D, N) trips per station-day
    d_tr, d_va = tr_end // 24, va_end // 24
    ok_train = (daily[:d_tr] > 0).sum(0) >= cfg.MIN_ACTIVE_DAYS_TRAIN
    ok_test = (daily[d_va:] > 0).sum(0) >= cfg.MIN_ACTIVE_DAYS_TEST
    keep = ok_train & ok_test
    sel["n_dropped_inactive"] = int((~keep).sum())
    print(f"[{city}] funnel: {sel['n_stations_total']:,} stations -> {sel['n_after_flag_filter']:,} unflagged -> {len(ids):,} with trips "
          f"-> active in train {int(ok_train.sum()):,}, active in test {int(ok_test.sum()):,}, both {int(keep.sum()):,}")
    if not keep.any():
        raise SystemExit(f"[{city}] no stations survive the activity filter; see the funnel above")
    counts, daily = counts[:, keep, :], daily[:, keep]
    nodes = cand.filter(pl.Series(keep))
    N = nodes.height

    day_open = np.column_stack([mob.open_day_mask(daily[:, j] > 0, cfg.OUTAGE_DAYS) for j in range(N)])
    bad_hours = mob.dst_masked_hours(cfg.CITIES[city]["tz"], ws, we)
    time_valid = np.ones(T, dtype=bool)
    time_valid[[int((b - ws).total_seconds() // 3600) for b in bad_hours]] = False
    open_mask = np.repeat(day_open, 24, axis=0) & time_valid[:, None]
    sel["open_cell_fraction"] = float(open_mask.mean())

    xy = mob.to_xy(nodes["lat"].to_numpy(), nodes["lng"].to_numpy(), cfg.CITIES[city]["center"])
    block, holdout = mob.spatial_blocks(xy, cfg.BLOCK_M, cfg.HOLDOUT_FRAC, cfg.SEED)
    static = nodes.select([pl.col(c).fill_nan(None).fill_null(pl.col(c).fill_nan(None).median()) for c in STATIC_COLS])
    table = nodes.select("station_id", "name", "lat", "lng").with_columns(
        pl.Series("node_idx", np.arange(N)), pl.Series("x_m", xy[:, 0]), pl.Series("y_m", xy[:, 1]),
        pl.Series("block_id", block), pl.Series("spatial_holdout", holdout),
        pl.Series("active_days", (daily > 0).sum(0)), *[static[c] for c in STATIC_COLS])

    temporal = temporal_features(city, hours)
    tf_names = WEATHER_COLS + CAL_COLS
    stats = mob.train_stats(counts, open_mask, tr_end, holdout)
    nw = len(WEATHER_COLS)
    t_mean, t_std = np.zeros(temporal.shape[1]), np.ones(temporal.shape[1])
    t_mean[:nw], t_std[:nw] = temporal[:tr_end, :nw].mean(0), temporal[:tr_end, :nw].std(0) + 1e-6
    S = static.filter(pl.Series(~holdout))
    norm = {**stats, "temporal_mean": t_mean.tolist(), "temporal_std": t_std.tolist(),
            "static_mean": {c: float(S[c].mean()) for c in STATIC_COLS}, "static_std": {c: float(S[c].std() or 1.0) for c in STATIC_COLS},
            "computed_on": "training hours, valid cells, non-holdout stations"}
    meta = {"city": city, "n_nodes": N, "n_hours": T, "start": str(ws), "tz": cfg.CITIES[city]["tz"],
            "train_end_idx": tr_end, "val_end_idx": va_end, "n_holdout": int(holdout.sum()),
            "temporal_features": tf_names, "static_features": STATIC_COLS, "dst_masked_hours": len(bad_hours),
            "selection": sel, "constants": {k: getattr(cfg, k) for k in
                                            ["MIN_ACTIVE_DAYS_TRAIN", "MIN_ACTIVE_DAYS_TEST", "OUTAGE_DAYS", "BLOCK_M", "HOLDOUT_FRAC", "SEED"]}}
    np.save(out / "counts.npy", counts)
    np.save(out / "open_mask.npy", open_mask)
    np.save(out / "time_valid.npy", time_valid)
    np.save(out / "temporal.npy", temporal)
    table.write_parquet(out / "stations.parquet")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "norm.json").write_text(json.dumps(norm, indent=2))
    print(f"[{city}] nodes={N:,} (of {sel['n_stations_total']:,}; flagged out {sel['n_stations_total'] - sel['n_after_flag_filter']:,}, "
          f"inactive {sel['n_dropped_inactive']:,}) hours={T:,} holdout={int(holdout.sum())} "
          f"open cells={sel['open_cell_fraction']:.1%} dst-masked hours={len(bad_hours)}")
    print(f"[{city}] train mean/std out={stats['count_mean'][0]:.2f}/{stats['count_std'][0]:.2f} "
          f"in={stats['count_mean'][1]:.2f}/{stats['count_std'][1]:.2f}; max hourly count={int(counts.max())}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities")
    args = ap.parse_args()
    for city in cfg.select_cities(args.cities):
        if not (cfg.PROCESSED / city / "hourly_counts.parquet").exists():
            print(f"[{city}] run 01_aggregate_hourly.py first")
            continue
        build_city(city)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())