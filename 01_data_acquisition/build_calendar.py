"""US federal holiday calendar for the study window. Output: data/external/calendar.parquet"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import holidays
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402


def main() -> int:
    d0, d1 = cfg.WINDOW_START.date(), cfg.WINDOW_END_EXCL.date()
    us = holidays.US(years=range(d0.year, d1.year + 1))
    days = [d0 + timedelta(days=i) for i in range((d1 - d0).days)]
    df = pl.DataFrame({
        "date": days,
        "is_federal_holiday": [d in us for d in days],
        "holiday_name": [us.get(d) for d in days],
        "day_of_week": [d.weekday() for d in days],  # Monday = 0
    }).with_columns((pl.col("day_of_week") >= 5).alias("is_weekend"))
    cfg.EXTERNAL.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cfg.EXTERNAL / "calendar.parquet")
    print(f"calendar: {df.height} days, {int(df['is_federal_holiday'].sum())} federal holidays")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
