"""Resolve station IDs, clean trips and aggregate to hourly station outflow/inflow counts (sparse).

Output per city: data/processed/<city>/hourly_counts.parquet [station_id, hour, n_out, n_in]
                 data/processed/<city>/station_id_map.parquet [station_id, canonical_id, rule]
                 data/processed/<city>/clean_report.csv     per-month cleaning counts
Usage: python 02_preprocessing_and_graphs/01_aggregate_hourly.py [--cities nyc,dc]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common import mobility as mob  # noqa: E402

COLS = ["ride_id", "start_time", "end_time", "start_station_id", "end_station_id"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities")
    args = ap.parse_args()
    for city in cfg.select_cities(args.cities):
        files = sorted((cfg.INTERIM_TRIPS / city).glob("*.parquet"))
        if len(files) != len(cfg.MONTHS):
            print(f"[{city}] WARNING: {len(files)} monthly files found, expected {len(cfg.MONTHS)}")
        out = cfg.PROCESSED / city
        out.mkdir(parents=True, exist_ok=True)

        st = pl.read_parquet(cfg.INTERIM_STATIONS / f"{city}.parquet")
        idmap = mob.resolve_station_ids(st)
        idmap.write_parquet(out / "station_id_map.parquet")
        merged = idmap.filter(pl.col("canonical_id") != pl.col("station_id"))
        print(f"[{city}] station IDs: {idmap.height:,} raw -> {idmap['canonical_id'].n_unique():,} physical stations "
              f"({merged.height:,} merged; by rule {dict(merged['rule'].value_counts().iter_rows())})")
        names = dict(zip(st["station_id"], st["name"]))
        for r in merged.head(3).iter_rows(named=True):
            print(f"    e.g. {r['station_id']} ({names.get(r['station_id'])}) -> {r['canonical_id']} ({names.get(r['canonical_id'])}) [{r['rule']}]")
        replace = dict(zip(merged["station_id"], merged["canonical_id"]))

        parts, rows = [], []
        for f in files:
            df = pl.read_parquet(f, columns=COLS)
            if replace:
                df = df.with_columns(pl.col("start_station_id").replace(replace), pl.col("end_station_id").replace(replace))
            d, rep = mob.clean_month(df, f.stem, cfg.WINDOW_START, cfg.WINDOW_END_EXCL)
            parts.append(mob.hourly_partial(d, cfg.WINDOW_START, cfg.WINDOW_END_EXCL))
            rows.append({"city": city, "month": f.stem, **rep})
            print(f"[{city} {f.stem}] in={rep['n_in']:,} dup={rep['n_duplicate']:,} wrong_month={rep['n_wrong_month']:,} "
                  f"bad_dur={rep['n_bad_duration']:,} short_same={rep['n_short_same_station']:,} kept={rep['n_kept']:,}")
        if not parts:
            continue
        merged_counts = mob.merge_partials(parts)
        merged_counts.write_parquet(out / "hourly_counts.parquet", compression="zstd")
        pl.DataFrame(rows).write_csv(out / "clean_report.csv")
        print(f"[{city}] hourly rows={merged_counts.height:,} stations={merged_counts['station_id'].n_unique():,} "
              f"events out={int(merged_counts['n_out'].sum()):,} in={int(merged_counts['n_in'].sum()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())