"""Clean trips and aggregate to hourly station outflow/inflow counts (sparse).

Output per city: data/processed/<city>/hourly_counts.parquet [station_id, hour, n_out, n_in]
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
        parts, rows = [], []
        for f in files:
            df = pl.read_parquet(f, columns=COLS)
            d, rep = mob.clean_month(df, f.stem, cfg.WINDOW_START, cfg.WINDOW_END_EXCL)
            parts.append(mob.hourly_partial(d, cfg.WINDOW_START, cfg.WINDOW_END_EXCL))
            rows.append({"city": city, "month": f.stem, **rep})
            print(f"[{city} {f.stem}] in={rep['n_in']:,} dup={rep['n_duplicate']:,} wrong_month={rep['n_wrong_month']:,} "
                  f"bad_dur={rep['n_bad_duration']:,} short_same={rep['n_short_same_station']:,} kept={rep['n_kept']:,}")
        if not parts:
            continue
        out = cfg.PROCESSED / city
        out.mkdir(parents=True, exist_ok=True)
        merged = mob.merge_partials(parts)
        merged.write_parquet(out / "hourly_counts.parquet", compression="zstd")
        pl.DataFrame(rows).write_csv(out / "clean_report.csv")
        print(f"[{city}] hourly rows={merged.height:,} stations={merged['station_id'].n_unique():,} "
              f"events out={int(merged['n_out'].sum()):,} in={int(merged['n_in'].sum()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())