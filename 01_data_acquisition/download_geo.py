"""Stage 1b: station-level geographic covariates.

For every station in data/interim/stations/<city>.parquet:
  elevation_m                 OpenTopoData public API: USGS NED 10 m (fallback SRTM 30 m). One dataset per run,
                              so every station in every city uses the same elevation model.
  dist_center_km              straight-line distance to the city-centre point in config.py
  poi_<cat>_400m              OpenStreetMap POI counts within 400 m (Overpass API), cat in
                              transit, education, food, shop, office, leisure; plus poi_total_400m
  dist_nearest_transit_m      distance to the nearest rail/subway/tram station or entrance

Overpass responses are cached per tile (data/raw/osm/<city>/), elevations per city and dataset, so reruns
only fetch what is missing.
Output: data/external/geo/<city>_station_features.parquet (written only when a city is complete)

Usage: python 01_data_acquisition/download_geo.py [--cities nyc,dc] [--max-tiles N]
"""
from __future__ import annotations

import argparse
import json
import math
import re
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

OVERPASS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
ELEVATION_API = "https://api.opentopodata.org/v1"
ELEVATION_DATASETS = ["ned10m", "srtm30m"]  # tried in order; the first reachable one is used for the whole run
TILE_DEG, PAD_DEG, RADIUS_M = 0.03, 0.005, 400.0
CATS = ["transit", "education", "food", "shop", "office", "leisure"]

FOOD = {"restaurant", "cafe", "fast_food", "bar", "pub", "food_court", "ice_cream"}
EDU = {"school", "college", "university", "kindergarten", "library"}
LEISURE = {"park", "garden", "playground", "pitch", "sports_centre", "fitness_centre", "recreation_ground", "dog_park"}
TOURISM = {"attraction", "museum", "gallery", "viewpoint", "zoo", "theme_park"}
TRANSIT_RAIL = {"station", "subway_entrance", "tram_stop", "halt"}


def categorise(tags: dict) -> str | None:
    if tags.get("railway") in TRANSIT_RAIL or tags.get("public_transport") == "station":
        return "transit"
    if tags.get("amenity") in EDU:
        return "education"
    if tags.get("amenity") in FOOD:
        return "food"
    if "shop" in tags:
        return "shop"
    if "office" in tags:
        return "office"
    if tags.get("leisure") in LEISURE or tags.get("tourism") in TOURISM:
        return "leisure"
    return None


def build_query(s: float, w: float, n: float, e: float) -> str:
    bb = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    return (
        "[out:json][timeout:180][maxsize:1073741824];("
        f'nwr["amenity"~"^({"|".join(sorted(FOOD | EDU))})$"]{bb};'
        f'nwr["shop"]{bb};nwr["office"]{bb};'
        f'nwr["leisure"~"^({"|".join(sorted(LEISURE))})$"]{bb};'
        f'nwr["tourism"~"^({"|".join(sorted(TOURISM))})$"]{bb};'
        f'nwr["railway"~"^({"|".join(sorted(TRANSIT_RAIL))})$"]{bb};'
        f'nwr["public_transport"="station"]{bb};'
        ");out center tags;"
    )


def tile_ids(lat: np.ndarray, lon: np.ndarray) -> list[tuple[int, int]]:
    return sorted({(int(math.floor(a / TILE_DEG)), int(math.floor(b / TILE_DEG))) for a, b in zip(lat, lon)})


def tile_bounds(i: int, j: int) -> tuple[float, float, float, float]:
    return (i * TILE_DEG - PAD_DEG, j * TILE_DEG - PAD_DEG, (i + 1) * TILE_DEG + PAD_DEG, (j + 1) * TILE_DEG + PAD_DEG)


ATTEMPT_HOSTS = [0, 1, 0, 2, 0, 1]  # main server first, mirrors as alternates
SLOT_RX = re.compile(r"in (\d+) seconds")
MAX_CONSECUTIVE_FAILS = 3


def slot_wait_seconds(status_text: str) -> int:
    """Seconds until the Overpass server has a free query slot (0 = free now / unknown)."""
    if "slot available now" in status_text or "slots available now" in status_text:
        return 0
    m = SLOT_RX.search(status_text)
    return int(m.group(1)) + 1 if m else 0


def wait_for_slot(url: str) -> None:
    try:
        txt = requests.get(url.rsplit("/api/", 1)[0] + "/api/status", headers=HEADERS, timeout=15).text
    except requests.RequestException:
        return
    wait = slot_wait_seconds(txt)
    if wait:
        time.sleep(min(wait, 120))


def fetch_tile(query: str, retries: int = len(ATTEMPT_HOSTS)) -> dict:
    last = None
    for attempt in range(retries):
        url = OVERPASS[ATTEMPT_HOSTS[attempt] % len(OVERPASS)]
        host = url.split("/")[2]
        try:
            wait_for_slot(url)
            r = requests.post(url, data={"data": query}, headers=HEADERS, timeout=(30, 150))
            if r.status_code in (429, 502, 503, 504):
                raise RuntimeError(f"{host} busy (HTTP {r.status_code})")
            r.raise_for_status()
            try:
                data = r.json()
            except ValueError:
                raise RuntimeError(f"{host} returned an HTML error page")
            remark = str(data.get("remark", ""))
            if "runtime error" in remark or "timed out" in remark:
                raise RuntimeError(f"{host}: {remark[:60]}")
            return data
        except (requests.RequestException, RuntimeError) as e:
            last = e
            if attempt < retries - 1:
                time.sleep(min(15 * (attempt + 1), 90))
    raise RuntimeError(f"gave up after {retries} attempts (last: {last})")


def parse_elements(data: dict) -> list[tuple]:
    rows = []
    for el in data.get("elements", []):
        if "lat" in el:
            lat, lon = el["lat"], el["lon"]
        elif "center" in el:
            lat, lon = el["center"]["lat"], el["center"]["lon"]
        else:
            continue
        cat = categorise(el.get("tags", {}))
        if cat:
            rows.append((el["type"], int(el["id"]), float(lat), float(lon), cat))
    return rows


def load_pois(city: str, st: pl.DataFrame, max_tiles: int | None, passes: int = 3) -> tuple[pl.DataFrame, int]:
    """Download (or read cached) tiles. Returns (pois, n_tiles_still_missing).

    A pass stops early after MAX_CONSECUTIVE_FAILS failed tiles in a row (server overloaded) instead of
    grinding through every tile; finished tiles stay cached, so rerunning the script resumes.
    """
    cache = cfg.DATA / "raw" / "osm" / city
    cache.mkdir(parents=True, exist_ok=True)
    tiles = tile_ids(st["lat"].to_numpy(), st["lng"].to_numpy())
    if max_tiles:
        tiles = tiles[:max_tiles]

    def path(t: tuple[int, int]) -> Path:
        return cache / f"tile_{t[0]}_{t[1]}.json"

    for n in range(1, passes + 1):
        todo = [t for t in tiles if not path(t).exists()]
        print(f"  [{city}] pass {n}: {len(tiles) - len(todo)}/{len(tiles)} tiles cached, {len(todo)} to fetch")
        if not todo:
            break
        fails = 0
        for k, t in enumerate(todo, 1):
            try:
                data = fetch_tile(build_query(*tile_bounds(*t)))
            except RuntimeError as e:
                fails += 1
                print(f"    tile {k}/{len(todo)} failed: {e}")
                if fails >= MAX_CONSECUTIVE_FAILS:
                    print(f"    {fails} failures in a row: Overpass looks overloaded, pausing this pass")
                    break
                continue
            fails = 0
            path(t).write_text(json.dumps(data))
            print(f"    tile {k}/{len(todo)} ok")
            time.sleep(3)
        if n < passes and any(not path(t).exists() for t in tiles):
            wait = 120 * n
            print(f"  waiting {wait} s before retrying the failed tiles")
            time.sleep(wait)
    rows, missing = [], 0
    for t in tiles:
        if path(t).exists():
            rows += parse_elements(json.loads(path(t).read_text()))
        else:
            missing += 1
    df = pl.DataFrame(rows, schema=["osm_type", "osm_id", "lat", "lon", "cat"], orient="row")
    return df.unique(subset=["osm_type", "osm_id"]), missing  # tiles overlap by PAD_DEG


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
    ap.add_argument("--max-tiles", type=int, help="debug: only the first N tiles per city")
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
        pois, missing = load_pois(city, st, args.max_tiles)
        problems = []
        if missing:
            problems.append(f"{missing} OSM tile(s) missing")
        if n_no_elev:
            problems.append(f"{n_no_elev} stations without fetched elevation")
        if problems:
            incomplete.append((city, "; ".join(problems)))
            print(f"[{city}] INCOMPLETE: {'; '.join(problems)}; features not written yet")
            continue
        print(f"[{city}] stations={st.height:,} pois={pois.height:,} by_cat={dict(pois['cat'].value_counts().iter_rows())}")
        feats = station_features(st, pois, cfg.CITIES[city]["center"], elev)
        feats.write_parquet(out_dir / f"{city}_station_features.parquet")
        print(f"[{city}] features written; zero POIs within 400 m: {int((feats['poi_total_400m'] == 0).sum())}; "
              f"elevation null (no data at point): {int(feats['elevation_m'].null_count())}")
    if incomplete:
        print("\nNot finished: " + ", ".join(f"{c} ({n})" for c, n in incomplete)
              + "\nRun the same command again; finished tiles and elevations are cached and only the missing ones are fetched.")
        return 1
    print("\nAll cities done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())