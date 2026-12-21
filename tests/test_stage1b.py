"""Offline tests: resumable download and geo features (no network)."""
from __future__ import annotations

import importlib.util
import io
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import s3  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "01_data_acquisition" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _payload() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.csv", "x,y\n" + "1,2\n" * 200_000)
    return buf.getvalue()


def test_download_resumes_after_dropped_connection(tmp_path):
    data = _payload()
    state = {"calls": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            state["calls"] += 1
            rng = self.headers.get("Range")
            start = int(rng.split("=")[1].rstrip("-")) if rng else 0
            body = data[start:]
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(len(body)))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.end_headers()
            if state["calls"] == 1:  # drop the first response halfway
                self.wfile.write(body[: len(body) // 2])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    dest = tmp_path / "f.zip"
    status = s3.download_file(f"http://127.0.0.1:{srv.server_port}/f.zip", dest, expected_size=len(data))
    srv.shutdown()
    assert status == "downloaded" and dest.read_bytes() == data and state["calls"] >= 2
    assert not (tmp_path / "f.zip.part").exists()
    assert s3.download_file("http://127.0.0.1:1/never", dest, expected_size=len(data)) == "skipped"


def test_categorise_and_parse():
    g = _load("download_geo")
    assert g.categorise({"railway": "subway_entrance"}) == "transit"
    assert g.categorise({"amenity": "cafe"}) == "food"
    assert g.categorise({"amenity": "school"}) == "education"
    assert g.categorise({"shop": "bakery"}) == "shop"
    assert g.categorise({"tourism": "museum"}) == "leisure"
    assert g.categorise({"highway": "residential"}) is None
    rows = g.parse_elements({"elements": [
        {"type": "node", "id": 1, "lat": 1.0, "lon": 2.0, "tags": {"shop": "x"}},
        {"type": "way", "id": 2, "center": {"lat": 1.1, "lon": 2.1}, "tags": {"leisure": "park"}},
        {"type": "way", "id": 3, "tags": {"shop": "x"}},  # no geometry -> skipped
    ]})
    assert [r[4] for r in rows] == ["shop", "leisure"]


def test_station_features_counts_and_distances():
    g = _load("download_geo")
    center = (40.0, -74.0)
    st = pl.DataFrame({"station_id": ["a", "b"], "lat": [40.0, 40.01], "lng": [-74.0, -74.0]})
    # 100 m north of a (~0.0009 deg), one far transit point near b
    pois = pl.DataFrame({
        "osm_type": ["node"] * 4, "osm_id": [1, 2, 3, 4],
        "lat": [40.0009, 40.0009, 40.0005, 40.0100], "lon": [-74.0] * 4,
        "cat": ["food", "food", "shop", "transit"],
    })
    elev = pl.DataFrame({"station_id": ["a", "b"], "elevation_m": [5.0, 12.0]})
    f = g.station_features(st, pois, center, elev).sort("station_id")
    a, b = f.row(0, named=True), f.row(1, named=True)
    assert a["poi_food_400m"] == 2 and a["poi_shop_400m"] == 1 and a["poi_transit_400m"] == 0
    assert b["poi_transit_400m"] == 1 and b["dist_nearest_transit_m"] < 1.0
    assert 1000 < a["dist_nearest_transit_m"] < 1200  # ~1.1 km from a to b's transit point
    assert abs(b["dist_center_km"] - 1.11) < 0.02 and a["elevation_m"] == 5.0
    assert a["poi_total_400m"] == 3


def test_tiles_overlap_and_dedupe():
    g = _load("download_geo")
    t = g.tile_ids(__import__("numpy").array([40.7, 40.7]), __import__("numpy").array([-74.0, -74.0]))
    assert len(t) == 1
    s, w, n, e = g.tile_bounds(*t[0])
    assert s < 40.7 < n and w < -74.0 < e
    assert "out center tags" in g.build_query(s, w, n, e)


def test_slot_wait_parsing():
    g = _load("download_geo")
    assert g.slot_wait_seconds("Connection id: 1\nRate limit: 2\n2 slots available now.") == 0
    assert g.slot_wait_seconds("Rate limit: 2\nSlot available after: 2026-12-19T10:00:00Z, in 12 seconds.") == 13
    assert g.slot_wait_seconds("") == 0


def test_load_pois_stops_pass_after_three_failures(tmp_path, monkeypatch):
    import config as cfg
    g = _load("download_geo")
    monkeypatch.setattr(cfg, "DATA", tmp_path)
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def boom(q):
        calls["n"] += 1
        raise RuntimeError("busy")

    monkeypatch.setattr(g, "fetch_tile", boom)
    st = pl.DataFrame({"station_id": list("abcde"), "lat": [40.0, 40.1, 40.2, 40.3, 40.4], "lng": [-74.0] * 5})
    pois, missing = g.load_pois("nyc", st, None, passes=2)
    assert missing == 5 and pois.height == 0
    assert calls["n"] == 6  # 3 failures per pass x 2 passes, not 5 per pass


def test_load_pois_caches_and_resumes(tmp_path, monkeypatch):
    import config as cfg
    g = _load("download_geo")
    monkeypatch.setattr(cfg, "DATA", tmp_path)
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    fake = {"elements": [{"type": "node", "id": 7, "lat": 40.0, "lon": -74.0, "tags": {"shop": "x"}}]}
    n = {"calls": 0}

    def ok(q):
        n["calls"] += 1
        return fake

    monkeypatch.setattr(g, "fetch_tile", ok)
    st = pl.DataFrame({"station_id": ["a", "b"], "lat": [40.0, 40.1], "lng": [-74.0, -74.0]})
    pois, missing = g.load_pois("nyc", st, None)
    assert missing == 0 and n["calls"] == 2 and pois.height == 1  # same OSM id in both tiles is deduped
    g.load_pois("nyc", st, None)
    assert n["calls"] == 2  # second run reads the cache


def test_elevation_cache_per_dataset_and_resume(tmp_path, monkeypatch):
    import config as cfg
    g = _load("download_geo")
    monkeypatch.setattr(cfg, "EXTERNAL", tmp_path)
    seen = []

    def fake(dataset, lat, lon):
        seen.append((dataset, len(lat)))
        if len(seen) == 2:
            raise RuntimeError("limit")
        return [float(i) for i in range(len(lat))]

    monkeypatch.setattr(g, "_opentopo_batch", fake)
    st = pl.DataFrame({"station_id": [str(i) for i in range(5)], "lat": [40.0] * 5, "lng": [-74.0] * 5})
    e = g.get_elevation("nyc", st, "ned10m", batch=2)  # batch 1 ok, batch 2 fails -> stops
    assert e.height == 2 and (tmp_path / "geo" / "nyc_elevation_ned10m.parquet").exists()
    monkeypatch.setattr(g, "_opentopo_batch", lambda d, a, b: [1.0] * len(a))
    e = g.get_elevation("nyc", st, "ned10m", batch=2)  # resumes with the 3 missing
    assert e.height == 5 and set(e["elevation_source"]) == {"ned10m"}
    assert g.get_elevation("nyc", st, "srtm30m", batch=2).height == 5  # separate cache file per dataset
