"""Read raw bikeshare trip zips into one standard schema (all cities, 2024+ formats and older aliases)."""
from __future__ import annotations

import re
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import polars as pl


class SchemaError(RuntimeError):
    pass


STD_COLS = [
    "ride_id", "start_time", "end_time",
    "start_station_id", "end_station_id", "start_station_name", "end_station_name",
    "start_lat", "start_lng", "end_lat", "end_lng",
    "rideable_type", "member_type",
]
REQUIRED = ["start_time", "end_time", "start_station_id", "end_station_id",
            "start_lat", "start_lng", "end_lat", "end_lng"]

ALIASES = {
    "ride_id": ["ride_id", "trip_id"],
    "start_time": ["started_at", "start_time", "starttime"],
    "end_time": ["ended_at", "end_time", "stop_time", "stoptime"],
    "start_station_id": ["start_station_id", "start_station_number"],
    "end_station_id": ["end_station_id", "end_station_number"],
    "start_station_name": ["start_station_name", "start_station"],
    "end_station_name": ["end_station_name", "end_station"],
    "start_lat": ["start_lat", "start_station_latitude"],
    "start_lng": ["start_lng", "start_station_longitude"],
    "end_lat": ["end_lat", "end_station_latitude"],
    "end_lng": ["end_lng", "end_station_longitude"],
    "rideable_type": ["rideable_type"],
    "member_type": ["member_casual", "usertype", "user_type"],
}

STR_COLS = ["ride_id", "start_station_id", "end_station_id", "start_station_name",
            "end_station_name", "rideable_type", "member_type"]
TIME_COLS = ["start_time", "end_time"]
NUM_COLS = ["start_lat", "start_lng", "end_lat", "end_lng"]


def _norm(c: str) -> str:
    return re.sub(r"\s+", "_", c.strip().lower())


def _clean_str(name: str) -> pl.Expr:
    s = pl.col(name).str.strip_chars()
    return pl.when(s.str.len_chars() == 0).then(pl.lit(None, dtype=pl.String)).otherwise(s).alias(name)


def _parse_time(name: str) -> pl.Expr:
    s = pl.col(name).str.strip_chars().str.replace("T", " ")
    return pl.coalesce(
        s.str.slice(0, 19).str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
        s.str.to_datetime("%m/%d/%Y %H:%M:%S", strict=False),
        s.str.to_datetime("%m/%d/%Y %H:%M", strict=False),
    ).alias(name)


def standardise(raw: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """Map a raw all-string frame to STD_COLS with parsed types. Returns (frame, n_ids_float_suffix_fixed)."""
    raw = raw.rename({c: _norm(c) for c in raw.columns})
    cols = set(raw.columns)
    mapping: dict[str, str] = {}
    for std, aliases in ALIASES.items():
        for a in aliases:
            if a in cols:
                mapping[std] = a
                break
    missing = [c for c in REQUIRED if c not in mapping]
    if missing:
        raise SchemaError(f"Missing required columns {missing}. Columns found: {sorted(cols)}")
    df = raw.select([
        pl.col(mapping[s]).alias(s) if s in mapping else pl.lit(None, dtype=pl.String).alias(s)
        for s in STD_COLS
    ])
    df = df.with_columns([_clean_str(c) for c in STR_COLS])
    n_fixed = 0
    for c in ("start_station_id", "end_station_id"):
        n_fixed += int(df.select(pl.col(c).str.contains(r"\.0$").sum()).item() or 0)
    df = df.with_columns([pl.col(c).str.replace(r"\.0$", "") for c in ("start_station_id", "end_station_id")])
    df = df.with_columns([_parse_time(c) for c in TIME_COLS])
    df = df.with_columns([pl.col(c).str.strip_chars().cast(pl.Float64, strict=False) for c in NUM_COLS])
    return df, n_fixed


def read_zip(path: Path) -> tuple[pl.DataFrame, dict]:
    """Read every CSV in a monthly zip into the standard schema (no window filtering)."""
    frames, n_fixed, raw_cols, n_rows_raw, names = [], 0, None, 0, []
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        members = [n for n in z.namelist()
                   if n.lower().endswith(".csv") and "__macosx" not in n.lower()
                   and not Path(n).name.startswith(".")]
        if not members:
            raise SchemaError(f"No CSV inside {path.name}; members: {z.namelist()[:10]}")
        for n in members:
            extracted = z.extract(n, tmp)
            raw = pl.read_csv(extracted, infer_schema_length=0, encoding="utf8-lossy",
                              truncate_ragged_lines=True)
            raw_cols = raw_cols or raw.columns
            n_rows_raw += raw.height
            df, nf = standardise(raw)
            frames.append(df)
            n_fixed += nf
            names.append(n)
            Path(extracted).unlink(missing_ok=True)
    df = pl.concat(frames, how="vertical")
    stats = dict(
        n_csv=len(frames),
        raw_columns="|".join(raw_cols or []),
        n_rows_raw=n_rows_raw,
        n_start_time_null=int(df["start_time"].null_count()),
        n_end_time_null=int(df["end_time"].null_count()),
        n_start_station_null=int(df["start_station_id"].null_count()),
        n_end_station_null=int(df["end_station_id"].null_count()),
        n_ids_float_fixed=n_fixed,
    )
    return df, stats


def apply_window(df: pl.DataFrame, start: datetime, end_excl: datetime) -> tuple[pl.DataFrame, int]:
    """Keep rows with start_time in [start, end_excl). Returns (frame, n_dropped)."""
    keep = df.filter((pl.col("start_time") >= start) & (pl.col("start_time") < end_excl))
    return keep, df.height - keep.height
