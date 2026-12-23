"""Stage 1b: station-level geographic covariates.

For every station in data/interim/stations/<city>.parquet:
  elevation_m                 OpenTopoData public API: USGS NED 10 m (fallback SRTM 30 m), one dataset per run
  dist_center_km              straight-line distance to the city-centre point in config.py
  poi_<cat>_400m              Overture Maps places within 400 m, cat in
                              transit, education, food, shop, office, leisure; plus poi_total_400m
  dist_nearest_transit_m      distance to the nearest rail/subway/tram station place

Places come from Overture Maps (GeoParquet on S3) via the official `overturemaps` CLI: one bbox download
per city, no rate-limited API. Downloads are cached in data/raw/overture/, elevations per city and dataset.
Output: data/external/geo/<city>_station_features.parquet (written only when a city is complete)

Usage: python 01_data_acquisition/download_geo.py [--cities nyc,dc]
"""
from __future__ import annotations

import argparse
import math
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import requests
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common.s3 import HEADERS  # noqa: E402

ELEVATION_API = "https://api.opentopodata.org/v1"
ELEVATION_DATASETS = ["ned10m", "srtm30m"]  # first reachable one is used for the whole run
PAD_DEG, RADIUS_M, MIN_CONFIDENCE = 0.01, 400.0, 0.5
CATS = ["transit", "education", "food", "shop", "office", "leisure"]

# Overture category names are snake_case; match on whole tokens (so "bar" never matches "barber").
TOKENS = {
    "transit": {"subway", "metro", "tram", "railway", "train", "light_rail"},
    "education": {"school", "college", "university", "library", "kindergarten", "preschool"},
    "food": {"restaurant", "cafe", "coffee", "bar", "pub", "fast", "food", "bakery", "pizza", "diner", "bistro"},
    "shop": {"store", "shop", "shopping", "market", "supermarket", "mall", "boutique"},
    "office": {"office", "coworking"},
    "leisure": {"park", "garden", "playground", "gym", "fitness", "museum", "gallery", "zoo", "stadium", "recreation"},
}
TRANSIT_EXCLUDE = {"bus", "taxi", "airport", "station_wagon"}  # bus stops are not rail transit here


def classify(category: str | None) -> str | None:
    if not category:
        return None
    toks = set(category.lower().split("_"))
    if "light" in toks and "rail" in toks:
        toks.add("light_rail")
    if toks & TRANSIT_EXCLUDE and not toks & {"subway", "metro", "tram", "light_rail"}:
        return None
    if {"station"} & toks and toks & {"subway", "metro", "train", "railway", "light_rail", "tram"}:
        return "transit"
    if toks & {"subway", "metro", "tram", "light_rail"} and "station" in toks:
        return "transit"
    for cat in ("education", "food", "shop", "office", "leisure"):  # transit handled above
        if toks & TOKENS[cat]:
            return cat
    return None


def _overturemaps_exe() -> str:
    exe = shutil.which("overturemaps") or str(Path(sys.executable).with_name("overturemaps"))
    if not Path(exe).exists():
        raise SystemExit("overturemaps CLI not found. Run: pip install overturemaps")
    return exe


def download_places(city: str, st: pl.DataFrame, attempts: int = 3) -> Path:
    out = cfg.DATA / "raw" / "overture" / f"{city}_places.parquet"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    w, e = st["lng"].min() - PAD_DEG, st["lng"].max() + PAD_DEG
    s, n = st["lat"].min() - PAD_DEG, st["lat"].max() + PAD_DEG
    tmp = out.with_name(out.stem + ".part.parquet")
    cmd = [_overturemaps_exe(), "download", f"--bbox={w:.5f},{s:.5f},{e:.5f},{n:.5f}",
           "-f", "geoparquet", "--type=place", "-o", str(tmp)]
    for k in range(1, attempts + 1):
        print(f"  [{city}] downloading Overture places (attempt {k}/{attempts}); this can take a few minutes")
        try:
            subprocess.run(cmd, check=True)
            tmp.replace(out)
            return out
        except (subprocess.CalledProcessError, OSError) as e_:
            print(f"    failed: {e_}")
            tmp.unlink(missing_ok=True)
            time.sleep(15 * k)
    raise RuntimeError(f"Overture download failed for {city}")


def _wkb_xy(geoms: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.empty(len(geoms)), np.empty(len(geoms))
    for i, g in enumerate(geoms):
        x, y = struct.unpack_from("<dd" if g[0] == 1 else ">dd", g, 5)
        xs[i], ys[i] = x, y
    return xs, ys


def load_places(path: Path) -> pl.DataFrame:
    """Overture places -> DataFrame[lat, lon, cat_raw, cat], quality-filtered."""
    df = pl.read_parquet(path)
    cols = set(df.columns)
    if "categories" in cols:
        raw = pl.col("categories").struct.field("primary")
    elif "taxonomy" in cols:
        raw = pl.col("taxonomy").struct.field("primary")
    else:
        raise RuntimeError(f"No category column in {path.name}. Columns: {sorted(cols)}")
    if "bbox" in cols:
        lon, lat = df["bbox"].struct.field("xmin"), df["bbox"].struct.field("ymin")
    else:
        xs, ys = _wkb_xy(df["geometry"].to_list())
        lon, lat = pl.Series(xs), pl.Series(ys)
    out = pl.DataFrame({"lat": lat.cast(pl.Float64), "lon": lon.cast(pl.Float64), "cat_raw": df.select(raw).to_series()})
    mask = pl.Series(np.ones(df.height, dtype=bool))
    if "confidence" in cols:
        mask &= (df["confidence"].fill_null(0.0) >= MIN_CONFIDENCE)
    if "operating_status" in cols:
        mask &= ~df["operating_status"].fill_null("").str.contains("closed")
    out = out.filter(mask).filter(pl.col("cat_raw").is_not_null())
    uniq = out["cat_raw"].unique().to_list()
    mapping = pl.DataFrame({"cat_raw": uniq, "cat": [classify(u) for u in uniq]}, schema={"cat_raw": pl.String, "cat": pl.String})
    return out.join(mapping, on="cat_raw", how="left")


def _probe_dataset(dataset: str, lat: float, lon: float) -> bool:
    time.sleep(1.1)
    try:
        r = requests.get(f"{ELEVATION_API}/{dataset}", params={"locations": f"{lat:.5f},{lon:.5f}"},
                         headers=HEADERS, timeout=30)
        return r.status_code == 200 and r.json()["results"][0]["elevation"] is not None
    except (requests.RequestException, ValueError, KeyError, IndexError):
        return False


def pick_dataset(center: tuple[float, float]) -> str | None:
    for d in ELEVATION_DATASETS:
        if _probe_dataset(d, *center):
            return d
    return None


def _opentopo_batch(dataset: str, lat: list[float], lon: list[float]) -> list[float | None]:
    """<=100 points per call; public limit is 1 call/s and 1000 calls/day."""
    locs = "|".join(f"{a:.5f},{b:.5f}" for a, b in zip(lat, lon))
    for attempt in range(5):
        time.sleep(1.1)
        try:
            r = requests.get(f"{ELEVATION_API}/{dataset}", params={"locations": locs}, headers=HEADERS, timeout=60)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code != 200:
            raise RuntimeError(f"OpenTopoData HTTP {r.status_code}: {r.text[:100]}")
        res = r.json()["results"]
        if len(res) != len(lat):
            raise RuntimeError("OpenTopoData returned a different number of elevations than requested")
        return [x["elevation"] for x in res]
    raise RuntimeError("OpenTopoData failed after 5 attempts")


def get_elevation(city: str, st: pl.DataFrame, dataset: str, batch: int = 100) -> pl.DataFrame:
    """Elevation per station from one dataset, cached per (city, dataset) and saved after every batch."""
    f = cfg.EXTERNAL / "geo" / f"{city}_elevation_{dataset}.parquet"
    f.parent.mkdir(parents=True, exist_ok=True)
    schema = {"station_id": pl.String, "elevation_m": pl.Float64, "elevation_source": pl.String}
    have = pl.read_parquet(f).select(list(schema)) if f.exists() else pl.DataFrame(schema=schema)
    todo = st.join(have.select("station_id"), on="station_id", how="anti")
    if not todo.height:
        return have
    print(f"  [{city}] fetching elevation ({dataset}) for {todo.height} stations")
    for k in range(0, todo.height, batch):
        chunk = todo[k:k + batch]
        try:
            vals = _opentopo_batch(dataset, chunk["lat"].to_list(), chunk["lng"].to_list())
        except RuntimeError as e:
            print(f"    elevation stopped: {e}. Run again later; finished batches are saved.")
            break
        new = pl.DataFrame({"station_id": chunk["station_id"], "elevation_m": pl.Series(vals, dtype=pl.Float64),
                            "elevation_source": [dataset] * chunk.height})
        have = pl.concat([have, new])
        have.write_parquet(f)
    return have


def _xy(lat: np.ndarray, lon: np.ndarray, center: tuple[float, float]) -> np.ndarray:
    x = (lon - center[1]) * 111_320.0 * math.cos(math.radians(center[0]))
    y = (lat - center[0]) * 111_000.0
    return np.column_stack([x, y])


def station_features(st: pl.DataFrame, pois: pl.DataFrame, center: tuple[float, float],
                     elev: pl.DataFrame) -> pl.DataFrame:
    sxy = _xy(st["lat"].to_numpy(), st["lng"].to_numpy(), center)
    cols: dict[str, np.ndarray] = {"dist_center_km": np.hypot(sxy[:, 0], sxy[:, 1]) / 1000.0}
    total = np.zeros(st.height, dtype=np.int64)
    for cat in CATS:
        sub = pois.filter(pl.col("cat") == cat)
        if sub.height:
            tree = cKDTree(_xy(sub["lat"].to_numpy(), sub["lon"].to_numpy(), center))
            cnt = np.asarray(tree.query_ball_point(sxy, r=RADIUS_M, return_length=True), dtype=np.int64)
            if cat == "transit":
                cols["dist_nearest_transit_m"] = tree.query(sxy, k=1)[0]
        else:
            cnt = np.zeros(st.height, dtype=np.int64)
            if cat == "transit":
                cols["dist_nearest_transit_m"] = np.full(st.height, np.nan)
        cols[f"poi_{cat}_400m"] = cnt
        total += cnt
    cols["poi_total_400m"] = total
    out = pl.DataFrame({"station_id": st["station_id"], "lat": st["lat"], "lng": st["lng"], **cols})
    return out.join(elev, on="station_id", how="left")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities")
    args = ap.parse_args()
    out_dir = cfg.EXTERNAL / "geo"
    out_dir.mkdir(parents=True, exist_ok=True)
    cities = cfg.select_cities(args.cities)
    dataset = pick_dataset(cfg.CITIES[cities[0]]["center"])
    print(f"elevation dataset: {dataset or 'UNAVAILABLE (OpenTopoData unreachable); elevation skipped this run'}")
    empty_elev = pl.DataFrame(schema={"station_id": pl.String, "elevation_m": pl.Float64, "elevation_source": pl.String})
    incomplete = []
    for city in cities:
        f = cfg.INTERIM_STATIONS / f"{city}.parquet"
        if not f.exists():
            print(f"[{city}] no station table; run build_stations.py first")
            continue
        st = pl.read_parquet(f).select("station_id", "lat", "lng")
        elev = get_elevation(city, st, dataset) if dataset else empty_elev
        n_no_elev = st.height - st.join(elev.select("station_id"), on="station_id", how="semi").height
        problems = []
        try:
            places = load_places(download_places(city, st))
        except RuntimeError as e:
            problems.append(str(e))
            places = None
        if n_no_elev:
            problems.append(f"{n_no_elev} stations without fetched elevation")
        if problems:
            incomplete.append((city, "; ".join(problems)))
            print(f"[{city}] INCOMPLETE: {'; '.join(problems)}; features not written yet")
            continue
        pois = places.filter(pl.col("cat").is_not_null())
        top_unmatched = places.filter(pl.col("cat").is_null())["cat_raw"].value_counts(sort=True).head(8)
        print(f"[{city}] stations={st.height:,} places={places.height:,} classified={pois.height:,} "
              f"by_cat={dict(pois['cat'].value_counts().iter_rows())}")
        print(f"[{city}] most common unclassified categories: {dict(top_unmatched.iter_rows())}")
        feats = station_features(st, pois, cfg.CITIES[city]["center"], elev)
        feats.write_parquet(out_dir / f"{city}_station_features.parquet")
        print(f"[{city}] features written; zero POIs within 400 m: {int((feats['poi_total_400m'] == 0).sum())}; "
              f"no transit place within 400 m: {int((feats['poi_transit_400m'] == 0).sum())}; "
              f"elevation null: {int(feats['elevation_m'].null_count())}")
    if incomplete:
        print("\nNot finished: " + ", ".join(f"{c} ({n})" for c, n in incomplete)
              + "\nRun the same command again; finished downloads are cached.")
        return 1
    print("\nAll cities done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())