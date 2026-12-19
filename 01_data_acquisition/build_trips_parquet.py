"""Convert raw monthly zips to standardised parquet (data/interim/trips/<city>/<YYYYMM>.parquet) + QC table.

Usage:
  python 01_data_acquisition/build_trips_parquet.py --months 202401     # probe; prints raw columns
  python 01_data_acquisition/build_trips_parquet.py                     # everything downloaded
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common import trips  # noqa: E402


def find_zip(city: str, ym: str) -> Path | None:
    cands = sorted((cfg.RAW_TRIPS / city).glob(f"{ym}-*.zip"), key=lambda p: p.stat().st_size, reverse=True)
    return cands[0] if cands else None


def process_month(city: str, ym: str, zip_path: Path, out_path: Path) -> dict:
    df, stats = trips.read_zip(zip_path)
    df, n_out = trips.apply_window(df, cfg.WINDOW_START, cfg.WINDOW_END_EXCL)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path, compression="zstd")
    return dict(
        city=city, month=ym, source_file=zip_path.name, **stats,
        n_outside_window=n_out, n_rows_kept=df.height,
        start_min=str(df["start_time"].min()), start_max=str(df["start_time"].max()),
    )


def update_qc(rows: list[dict]) -> None:
    new = pl.DataFrame(rows)
    if cfg.QC_TRIPS_CSV.exists():
        old = pl.read_csv(cfg.QC_TRIPS_CSV, schema_overrides={"month": pl.String})
        old = old.join(new.select("city", "month"), on=["city", "month"], how="anti")
        new = pl.concat([old, new.select(old.columns)], how="vertical")
    cfg.QC_TRIPS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new.sort(["city", "month"]).write_csv(cfg.QC_TRIPS_CSV)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities")
    ap.add_argument("--months")
    ap.add_argument("--force", action="store_true", help="rebuild even if parquet is newer than the zip")
    args = ap.parse_args()
    rows = []
    for city in cfg.select_cities(args.cities):
        for ym in cfg.select_months(args.months):
            z = find_zip(city, ym)
            if z is None:
                continue
            out = cfg.INTERIM_TRIPS / city / f"{ym}.parquet"
            if out.exists() and out.stat().st_mtime > z.stat().st_mtime and not args.force:
                print(f"[{city} {ym}] up to date")
                continue
            try:
                r = process_month(city, ym, z, out)
            except trips.SchemaError as e:
                print(f"[{city} {ym}] SCHEMA ERROR: {e}")
                return 1
            rows.append(r)
            print(f"[{city} {ym}] raw={r['n_rows_raw']:,} kept={r['n_rows_kept']:,} "
                  f"start_station_null={r['n_start_station_null']:,} time_null={r['n_start_time_null']:,} "
                  f"outside_window={r['n_outside_window']:,}\n    raw columns: {r['raw_columns']}")
            if r["n_rows_raw"] and r["n_start_time_null"] / r["n_rows_raw"] > 0.01:
                print(f"    WARNING: >1% unparsed start times in {z.name}; inspect the raw time format")
    if rows:
        update_qc(rows)
        print(f"QC table updated: {cfg.QC_TRIPS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
