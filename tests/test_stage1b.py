"""Offline tests: resumable download, Overture place loading, geo features, elevation cache."""
from __future__ import annotations

import importlib.util
import io
import struct
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg  # noqa: E402
from common import s3  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "01_data_acquisition" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_download_resumes_after_dropped_connection(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.csv", "x,y\n" + "1,2\n" * 200_000)
    data, state = buf.getvalue(), {"calls": 0}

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
            if state["calls"] == 1:
                self.wfile.write(body[: len(body) // 2])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    dest = tmp_path / "f.zip"
    assert s3.download_file(f"http://127.0.0.1:{srv.server_port}/f.zip", dest, expected_size=len(data)) == "downloaded"
    srv.shutdown()
    assert dest.read_bytes() == data and state["calls"] >= 2 and not (tmp_path / "f.zip.part").exists()


def test_classify():
    g = _load("download_geo")
    expect = {"subway_station": "transit", "train_station": "transit", "bus_station": None, "barber": None,
              "wine_bar": "food", "coffee_shop": "food", "elementary_school": "education",
              "clothing_store": "shop", "coworking_space": "office", "park": "leisure", "hotel": None}
    for k, v in expect.items():
        assert g.classify(k) == v, k


def _places_df(with_bbox: bool) -> pl.DataFrame:
    pts = [(-74.0, 40.0), (-74.0, 40.0009), (-74.0, 40.0005), (-74.0, 40.5)]
    d = {
        "id": ["1", "2", "3", "4"],
        "categories": [{"primary": c, "alternate": None} for c in ["coffee_shop", "subway_station", "hotel", "park"]],
        "confidence": [0.9, 0.8, 0.9, 0.2],  # last one filtered
        "operating_status": ["open", "open", "open", "open"],
        "geometry": [struct.pack("<BIdd", 1, 1, x, y) for x, y in pts],
    }
    if with_bbox:
        d["bbox"] = [{"xmin": x, "ymin": y, "xmax": x, "ymax": y} for x, y in pts]
    return pl.DataFrame(d)


def test_load_places_with_and_without_bbox_column(tmp_path):
    g = _load("download_geo")
    for with_bbox in (True, False):
        p = tmp_path / f"p{with_bbox}.parquet"
        _places_df(with_bbox).write_parquet(p)
        df = g.load_places(p)
        assert df.height == 3  # low-confidence row dropped
        assert abs(df["lat"][1] - 40.0009) < 1e-9 and abs(df["lon"][0] + 74.0) < 1e-9
        assert dict(zip(df["cat_raw"], df["cat"])) == {"coffee_shop": "food", "subway_station": "transit", "hotel": None}


def test_closed_places_dropped(tmp_path):
    g = _load("download_geo")
    d = _places_df(True).with_columns(pl.Series("operating_status", ["open", "permanently_closed", "open", "open"]))
    p = tmp_path / "c.parquet"
    d.write_parquet(p)
    assert "subway_station" not in g.load_places(p)["cat_raw"].to_list()


def test_station_features_counts_and_distances():
    g = _load("download_geo")
    st = pl.DataFrame({"station_id": ["a", "b"], "lat": [40.0, 40.01], "lng": [-74.0, -74.0]})
    pois = pl.DataFrame({"lat": [40.0009, 40.0009, 40.0005, 40.0100], "lon": [-74.0] * 4,
                         "cat": ["food", "food", "shop", "transit"]})
    elev = pl.DataFrame({"station_id": ["a", "b"], "elevation_m": [5.0, 12.0]})
    f = g.station_features(st, pois, (40.0, -74.0), elev).sort("station_id")
    a, b = f.row(0, named=True), f.row(1, named=True)
    assert a["poi_food_400m"] == 2 and a["poi_shop_400m"] == 1 and a["poi_transit_400m"] == 0 and a["poi_total_400m"] == 3
    assert b["poi_transit_400m"] == 1 and b["dist_nearest_transit_m"] < 1.0
    assert 1000 < a["dist_nearest_transit_m"] < 1200 and abs(b["dist_center_km"] - 1.11) < 0.02


def test_download_places_caches_and_uses_bbox(tmp_path, monkeypatch):
    g = _load("download_geo")
    monkeypatch.setattr(cfg, "DATA", tmp_path)
    monkeypatch.setattr(g, "_overturemaps_exe", lambda: "overturemaps")
    seen = []

    def fake_run(cmd, check):
        seen.append(cmd)
        _places_df(True).write_parquet(cmd[cmd.index("-o") + 1])

    monkeypatch.setattr(g.subprocess, "run", fake_run)
    st = pl.DataFrame({"station_id": ["a", "b"], "lat": [40.0, 40.1], "lng": [-74.1, -74.0]})
    p = g.download_places("nyc", st)
    assert p.exists() and "--bbox=-74.11000,39.99000,-73.99000,40.11000" in seen[0]
    g.download_places("nyc", st)
    assert len(seen) == 1  # cached


def test_elevation_cache_per_dataset_and_resume(tmp_path, monkeypatch):
    g = _load("download_geo")
    monkeypatch.setattr(cfg, "EXTERNAL", tmp_path)
    seen = []

    def fake(dataset, lat, lon):
        seen.append(len(lat))
        if len(seen) == 2:
            raise RuntimeError("limit")
        return [float(i) for i in range(len(lat))]

    monkeypatch.setattr(g, "_opentopo_batch", fake)
    st = pl.DataFrame({"station_id": [str(i) for i in range(5)], "lat": [40.0] * 5, "lng": [-74.0] * 5})
    assert g.get_elevation("nyc", st, "ned10m", batch=2).height == 2
    monkeypatch.setattr(g, "_opentopo_batch", lambda d, a, b: [1.0] * len(a))
    e = g.get_elevation("nyc", st, "ned10m", batch=2)
    assert e.height == 5 and set(e["elevation_source"]) == {"ned10m"}
    assert g.get_elevation("nyc", st, "srtm30m", batch=2).height == 5