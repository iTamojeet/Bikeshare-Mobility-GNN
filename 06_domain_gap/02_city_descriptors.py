"""Stage 6: what differs between cities? Demand scale, daily rhythm, density, weather. Output results/stage6/city_descriptors.csv

Usage: python 06_domain_gap/02_city_descriptors.py [--cities nyc,chicago,dc,boston] [--reference nyc]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common import evalkit as ek  # noqa: E402
from common import transfer as tr  # noqa: E402


def describe(city: str, ref_profiles) -> tuple[dict, tuple]:
    d = ek.load_city(city)
    he, m = d.train_end, ek.valid_cells(d, 0, d.train_end) & ~d.holdout[None, :]
    y = d.counts[:he, :, 0]
    wd, we = tr.hourly_profiles(d)
    idx = np.arange(he)
    wk = ek.day_of_week(d, idx) < 5
    day_tot = (y * m).sum(1)
    pc = d.temporal_names.index("precipitation"), d.temporal_names.index("temperature_2m"), d.temporal_names.index("snowfall")
    st = pl.read_parquet(cfg.PROCESSED / city / "stations.parquet").sort("node_idx")
    pts = np.column_stack([st["x_m"].to_numpy(), st["y_m"].to_numpy()])
    dist = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)) + np.eye(len(pts)) * 1e9
    g = np.load(cfg.PROCESSED / city / "graph_distance.npz")
    row = {
        "city": city, "stations": d.N,
        "mean_outflow_per_station_hour": float((y * m).sum() / m.sum()),
        "zero_share": float((y[m] == 0).mean()),
        "weekend_over_weekday_daily_demand": float(day_tot[~wk].mean() / day_tot[wk].mean()),
        "weekday_peak_share_7_9": float(wd[7:10].sum() / wd.sum()), "weekday_peak_share_16_19": float(wd[16:20].sum() / wd.sum()),
        "median_nn_distance_m": float(np.median(dist.min(1))),
        "mean_degree_distance_graph": float(len(g["src"]) / d.N),
        "mean_temp_c": float(d.temporal[:he, pc[1]].mean()), "rain_hour_share": float((d.temporal[:he, pc[0]] > 0.1).mean()),
        "snow_hour_share": float((d.temporal[:he, pc[2]] > 0.0).mean()),
    }
    if ref_profiles is not None:
        row["js_weekday_profile_vs_ref"] = tr.js_divergence(wd, ref_profiles[0])
        row["js_weekend_profile_vs_ref"] = tr.js_divergence(we, ref_profiles[1])
    return row, (wd, we)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", default="nyc,chicago,dc,boston")
    ap.add_argument("--reference", default="nyc")
    args = ap.parse_args()
    _, ref = describe(args.reference, None)
    rows = [describe(c, ref)[0] for c in args.cities.split(",")]
    df = pl.DataFrame(rows)
    out = cfg.ROOT / "results" / "stage6"
    out.mkdir(parents=True, exist_ok=True)
    df.write_csv(out / "city_descriptors.csv")
    with pl.Config(tbl_rows=30, tbl_cols=30, float_precision=3, tbl_hide_dataframe_shape=True):
        print(df.transpose(include_header=True, header_name="descriptor", column_names=df["city"].to_list()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())