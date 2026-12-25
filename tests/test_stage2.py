"""Stage 2 tests: unit tests for the building blocks and a synthetic end-to-end run of the three scripts."""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg  # noqa: E402
from common import mobility as mob  # noqa: E402

WS, WE = cfg.WINDOW_START, cfg.WINDOW_END_EXCL


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "02_preprocessing_and_graphs" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _trips(rows):
    return pl.DataFrame(rows, schema={"ride_id": pl.String, "start_time": pl.Datetime("us"), "end_time": pl.Datetime("us"),
                                      "start_station_id": pl.String, "end_station_id": pl.String}, orient="row")


# ---------------- unit tests ----------------
def test_clean_month_rules():
    t = datetime(2024, 3, 5, 10, 0)
    rows = [
        ("a", t, t + timedelta(minutes=10), "S1", "S2"),                       # fine
        ("a", t, t + timedelta(minutes=10), "S1", "S2"),                       # duplicate ride_id
        ("b", datetime(2024, 2, 29, 23, 0), t, "S1", "S2"),                    # wrong month for 202403
        ("c", t, t + timedelta(seconds=30), "S1", "S1"),                       # short, same station
        ("d", t, t + timedelta(seconds=30), "S1", "S2"),                       # short but different station: kept
        ("e", t, t - timedelta(minutes=5), "S1", "S2"),                        # negative duration
        ("f", t, t + timedelta(days=3), "S1", "S2"),                           # > 24 h
        (None, t, None, "S3", None),                                           # no ride_id, no end: kept
    ]
    out, rep = mob.clean_month(_trips(rows), "202403", WS, WE)
    assert rep["n_duplicate"] == 1 and rep["n_wrong_month"] == 1 and rep["n_short_same_station"] == 1
    assert rep["n_bad_duration"] == 2 and rep["n_kept"] == out.height == 3


def test_hourly_partial_conserves_counts():
    t = datetime(2024, 3, 5, 10, 59)
    rows = [("a", t, datetime(2024, 3, 5, 11, 5), "S1", "S2"), ("b", t, datetime(2024, 3, 5, 11, 20), "S1", "S2"),
            ("c", t, datetime(2026, 1, 1, 0, 30), "S1", "S2")]  # ends outside window: no inflow counted
    p = mob.hourly_partial(_trips(rows), WS, WE).sort("station_id", "hour")
    got = {(r["station_id"], r["hour"]): (r["n_out"], r["n_in"]) for r in p.iter_rows(named=True)}
    assert got == {("S1", datetime(2024, 3, 5, 10)): (3, 0), ("S2", datetime(2024, 3, 5, 11)): (0, 2)}


def test_dst_masked_hours():
    h = mob.dst_masked_hours("America/New_York", WS, WE)
    assert h == [datetime(2024, 3, 10, 2), datetime(2024, 11, 3, 1), datetime(2025, 3, 9, 2), datetime(2025, 11, 2, 1)]
    assert len(mob.dst_masked_hours("America/Chicago", WS, WE)) == 4


def test_open_day_mask():
    a = np.zeros(60, bool)
    a[[10, 11, 12, 40, 41, 50]] = True  # gap 13..39 (27 days) is an outage; gap 42..49 (8 days) is not
    m = mob.open_day_mask(a, 14)
    assert not m[:10].any() and m[10:13].all() and not m[13:40].any() and m[40:51].all() and not m[51:].any()
    assert not mob.open_day_mask(np.zeros(5, bool), 14).any()


def test_spatial_blocks_deterministic_and_blockwise():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 20_000, size=(500, 2))
    b1, h1 = mob.spatial_blocks(xy, 2000, 0.2, 42)
    b2, h2 = mob.spatial_blocks(xy, 2000, 0.2, 42)
    assert (b1 == b2).all() and (h1 == h2).all()
    for k in set(b1):  # a block is entirely in or entirely out
        assert len(set(h1[b1 == k])) == 1
    assert 0.15 <= h1.mean() <= 0.35
    assert not (mob.spatial_blocks(xy, 2000, 0.2, 7)[1] == h1).all()


def test_train_stats_uses_only_train_valid_nonholdout():
    T, N = 100, 3
    counts = np.zeros((T, N, 2), np.uint16)
    counts[:50, 0, 0] = 2
    counts[:50, 1, 0] = 4
    counts[:50, 2, 0] = 1000   # held-out station: must be ignored
    counts[50:, :, 0] = 999    # after train_end: must be ignored
    valid = np.ones((T, N), bool)
    valid[:10, 1] = False      # invalid cells ignored
    s = mob.train_stats(counts, valid, 50, np.array([False, False, True]), chunk=7)
    assert s["n_cells"] == 50 + 40 and abs(s["count_mean"][0] - (2 * 50 + 4 * 40) / 90) < 1e-9


def test_graphs_properties():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 5000, size=(40, 2))
    D = mob.pairwise_dist(xy)
    for W in (mob.graph_distance(D, 1000, 0.1), mob.graph_knn(D, 5),
              mob.graph_functional(rng.normal(size=(40, 6)), 5)):
        assert W.shape == (40, 40) and np.allclose(W, W.T) and np.all(np.diag(W) == 0) and W.min() >= 0
    assert (mob.graph_knn(D, 5) > 0).sum(1).min() >= 5
    # nearest neighbour must be connected in the kNN graph
    nn = np.argsort(D + np.eye(40) * 1e9, axis=1)[:, 0]
    assert all(mob.graph_knn(D, 5)[i, nn[i]] > 0 for i in range(40))


def _stn(rows):
    return pl.DataFrame(rows, schema={"station_id": pl.String, "name": pl.String, "lat": pl.Float64, "lng": pl.Float64,
                                      "first_seen": pl.Datetime("us"), "last_seen": pl.Datetime("us"),
                                      "n_start": pl.Int64, "n_end": pl.Int64}, orient="row")


def test_resolve_station_ids():
    d = datetime
    rows = [
        ("old1", "Clark St & Elm St", 41.9000, -87.6310, d(2024, 1, 1), d(2024, 12, 31), 900, 900),
        ("new1", "Clark St & Elm St ", 41.9001, -87.6310, d(2025, 1, 2), d(2025, 12, 31), 1500, 1500),   # re-issued ID
        ("old2", "Renamed Old", 41.9500, -87.6500, d(2024, 1, 1), d(2024, 11, 30), 500, 500),
        ("new2", "Renamed New", 41.95005, -87.6500, d(2024, 12, 5), d(2025, 12, 31), 400, 400),          # replacement, other name
        ("twin", "Adjacent Dock", 41.9000, -87.6309, d(2024, 1, 1), d(2025, 12, 31), 100, 100),          # same spot, active at once
        ("far", "Clark St & Elm St", 41.9500, -87.7500, d(2025, 1, 2), d(2025, 12, 31), 10, 10),         # same name, 8 km away
    ]
    m = mob.resolve_station_ids(_stn(rows))
    c = dict(zip(m["station_id"], m["canonical_id"]))
    assert c["old1"] == c["new1"] == "new1" and c["old2"] == c["new2"] == "old2"
    assert c["twin"] == "twin" and c["far"] == "far"
    assert dict(zip(m["station_id"], m["rule"]))["old1"] == "same_name"
    assert dict(zip(m["station_id"], m["rule"]))["new2"] == "replacement"


def test_flow_graph_excludes_ineligible_and_uses_given_flows():
    src, dst, cnt = np.array([0, 1, 2, 0]), np.array([1, 0, 3, 3]), np.array([10, 5, 100, 7])
    elig = np.array([True, True, False, True])  # node 2 held out
    W = mob.graph_flow(src, dst, cnt, 4, 2, elig)
    assert W[2].sum() == 0 and W[:, 2].sum() == 0 and W[0, 1] > 0 and W[0, 3] > 0 and np.allclose(W, W.T)


# ---------------- synthetic end-to-end ----------------
def _make_project(tmp_path, monkeypatch):
    for k in ("INTERIM_TRIPS", "INTERIM_STATIONS", "EXTERNAL", "PROCESSED"):
        monkeypatch.setattr(cfg, k, tmp_path / k.lower())
    city, rng = "nyc", np.random.default_rng(0)
    good = [f"S{i}" for i in range(12)]
    lat0, lon0 = cfg.CITIES[city]["center"]
    pos = {s: (lat0 + 0.004 * (i // 4), lon0 + 0.005 * (i % 4)) for i, s in enumerate(good)}
    pos.update({"T1": (lat0, lon0), "M1": (lat0 + 0.001, lon0), "I1": (lat0 + 0.002, lon0 + 0.001)})
    cfg.INTERIM_STATIONS.mkdir(parents=True)
    pos["S11b"] = (pos["S11"][0] + 0.00001, pos["S11"][1])  # same physical station, new ID from 2025-04
    ids = list(pos)
    reissue = datetime(2025, 4, 1)
    names = ["Depot Test" if s == "T1" else ("S11" if s == "S11b" else s) for s in ids]
    first = [reissue if s == "S11b" else WS for s in ids]
    last = [reissue - timedelta(hours=1) if s == "S11" else WE - timedelta(hours=1) for s in ids]
    pl.DataFrame({"station_id": ids, "name": names,
                  "test_like": [s == "T1" for s in ids], "multi_location": [s == "M1" for s in ids],
                  "lat": [pos[s][0] for s in ids], "lng": [pos[s][1] for s in ids],
                  "first_seen": first, "last_seen": last, "n_start": [1000] * len(ids), "n_end": [1000] * len(ids)}
                 ).write_parquet(cfg.INTERIM_STATIONS / f"{city}.parquet")
    geo = {"station_id": ids, "lat": [pos[s][0] for s in ids], "lng": [pos[s][1] for s in ids],
           "dist_center_km": rng.uniform(0, 3, len(ids)), "elevation_m": rng.uniform(0, 30, len(ids)),
           "dist_nearest_transit_m": rng.uniform(50, 900, len(ids))}
    for c in ["transit", "education", "food", "shop", "office", "leisure", "total"]:
        geo[f"poi_{c}_400m"] = rng.integers(0, 40, len(ids))
    (cfg.EXTERNAL / "geo").mkdir(parents=True)
    pl.DataFrame(geo).write_parquet(cfg.EXTERNAL / "geo" / f"{city}_station_features.parquet")
    (cfg.EXTERNAL / "weather").mkdir()
    utc = pl.datetime_range(WS, WE - timedelta(hours=1), "1h", eager=True)
    wx = pl.DataFrame({"time_utc": utc}).with_columns(
        pl.col("time_utc").dt.replace_time_zone("UTC").dt.convert_time_zone(cfg.CITIES[city]["tz"]).dt.replace_time_zone(None).alias("time_local"),
        *[pl.Series(c, rng.normal(10, 3, len(utc))) for c in ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "wind_speed_10m", "cloud_cover"]])
    wx.write_parquet(cfg.EXTERNAL / "weather" / f"{city}.parquet")
    days = [WS.date() + timedelta(days=i) for i in range((WE - WS).days)]
    pl.DataFrame({"date": days, "is_federal_holiday": [d.month == 7 and d.day == 4 for d in days]}).write_parquet(cfg.EXTERNAL / "calendar.parquet")
    (cfg.INTERIM_TRIPS / city).mkdir(parents=True)
    n_kept_starts = 0
    for ym in cfg.MONTHS:
        y, m = int(ym[:4]), int(ym[4:])
        t0 = datetime(y, m, 1)
        t1 = datetime(y + (m == 12), m % 12 + 1, 1)
        n = 1500
        st = [t0 + timedelta(seconds=int(x)) for x in rng.uniform(0, (t1 - t0).total_seconds() - 4000, n)]
        en = [s + timedelta(minutes=int(d)) for s, d in zip(st, rng.integers(5, 60, n))]
        a, b = rng.choice(good, n), rng.choice(good, n)
        if ym >= "202504":  # S11 was re-issued as S11b
            a, b = np.where(a == "S11", "S11b", a), np.where(b == "S11", "S11b", b)
        rows = [(f"{ym}-{i}", s, e, x, z) for i, (s, e, x, z) in enumerate(zip(st, en, a, b))]
        rows += [(f"{ym}-0", st[0], en[0], a[0], b[0])]                                   # duplicate
        rows += [(f"{ym}-w", t0 - timedelta(hours=3), t0 + timedelta(minutes=5), "S0", "S1")]  # wrong month
        rows += [(f"{ym}-s", st[1], st[1] + timedelta(seconds=20), "S2", "S2")]            # short same-station
        rows += [(f"{ym}-t{i}", st[i], en[i], "T1", "S0") for i in range(5)]               # flagged station
        if ym == "202512":
            rows += [(f"{ym}-x", datetime(2025, 12, 31, 23, 30), datetime(2026, 1, 1, 0, 40), "S3", "S4")]
        if ym in ("202401", "202402"):
            rows += [(f"{ym}-i{i}", st[i], en[i], "I1", "S0") for i in range(3)]          # inactive station
        pl.DataFrame(rows, schema={"ride_id": pl.String, "start_time": pl.Datetime("us"), "end_time": pl.Datetime("us"),
                                   "start_station_id": pl.String, "end_station_id": pl.String}, orient="row"
                     ).write_parquet(cfg.INTERIM_TRIPS / city / f"{ym}.parquet")
        n_kept_starts += n
    return city, good, n_kept_starts


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    city, good, _ = _make_project(tmp_path, monkeypatch)
    monkeypatch.setattr(cfg, "BLOCK_M", 300.0)  # the synthetic city is only ~1.5 km wide
    monkeypatch.setattr(sys, "argv", ["x", "--cities", city])
    assert _script("01_aggregate_hourly").main() == 0
    out = cfg.PROCESSED / city
    sp = pl.read_parquet(out / "hourly_counts.parquet")
    rep = pl.read_csv(out / "clean_report.csv")
    assert int(rep["n_duplicate"].sum()) == 24 and int(rep["n_wrong_month"].sum()) == 24 and int(rep["n_short_same_station"].sum()) >= 24
    assert int(sp["n_out"].sum()) == int(rep["n_kept"].sum())  # every kept trip is one outflow event

    assert _script("02_build_city_dataset").main() == 0
    meta = json.loads((out / "meta.json").read_text())
    counts, mask = np.load(out / "counts.npy"), np.load(out / "open_mask.npy")
    nodes = pl.read_parquet(out / "stations.parquet")
    got = set(nodes["station_id"].to_list())
    assert meta["n_nodes"] == 12 and len(got & {"S11", "S11b"}) == 1 and got - {"S11", "S11b"} == set(good) - {"S11"}
    # T1, M1 flagged; I1 inactive; S11/S11b merged into one physical station (otherwise neither passes the filter)
    assert counts.shape == (17544, 12, 2) and mask.shape == (17544, 12) and counts.dtype == np.uint16
    ref = sp.filter(pl.col("station_id").is_in(nodes["station_id"].to_list()))
    assert int(counts[:, :, 0].sum()) == int(ref["n_out"].sum()) and int(counts[:, :, 1].sum()) == int(ref["n_in"].sum())
    tv = np.load(out / "time_valid.npy")
    assert (~tv).sum() == 4 and not mask[~tv].any() and mask[tv].mean() > 0.95
    blocks = nodes.group_by("block_id").agg(pl.col("spatial_holdout").n_unique().alias("k"))
    assert blocks["k"].max() == 1
    norm = json.loads((out / "norm.json").read_text())
    h = nodes["spatial_holdout"].to_numpy()
    manual = counts[:meta["train_end_idx"]][:, ~h, 0][mask[:meta["train_end_idx"]][:, ~h]].astype(float)
    assert abs(norm["count_mean"][0] - manual.mean()) < 1e-9 and abs(norm["count_std"][0] - manual.std()) < 1e-6
    tmp = np.load(out / "temporal.npy")
    assert tmp.shape == (17544, 12) and np.isfinite(tmp).all()

    assert _script("03_build_graphs").main() == 0
    hold_idx = np.flatnonzero(h)
    for name in ["distance", "knn", "flow", "functional", "composite"]:
        g = np.load(out / f"graph_{name}.npz")
        W = np.zeros((12, 12), np.float32)
        W[g["src"], g["dst"]] = g["weight"]
        assert np.allclose(W, W.T) and np.all(np.diag(W) == 0)
        if name == "flow":
            assert W[hold_idx].sum() == 0 and W[:, hold_idx].sum() == 0
            assert W.sum() > 0


def test_flow_graph_ignores_test_period_trips(tmp_path, monkeypatch):
    city, good, _ = _make_project(tmp_path, monkeypatch)
    # add a pair that only ever trips in the test period; od_flows must not see it
    f = cfg.INTERIM_TRIPS / city / "202510.parquet"
    extra = _trips([(f"z{i}", datetime(2025, 10, 5, 10), datetime(2025, 10, 5, 10, 20), "S10", "S11") for i in range(500)])
    pl.concat([pl.read_parquet(f).select(extra.columns), extra]).write_parquet(f)
    g = _script("03_build_graphs")
    st = pl.DataFrame({"station_id": good, "node_idx": list(range(12)), "spatial_holdout": [False] * 12})
    fl = g.od_flows(city, st)
    pair = fl.filter((pl.col("src") == 10) & (pl.col("dst") == 11))
    train_only = pair["cnt"].sum() if pair.height else 0
    assert train_only < 500  # the 500 test-period trips are excluded