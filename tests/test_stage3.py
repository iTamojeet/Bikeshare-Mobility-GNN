"""Stage 3 tests on synthetic data: baselines, feature leakage, metrics."""
from __future__ import annotations

import dataclasses
import importlib.util
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import evalkit as ek  # noqa: E402


def _data(noise=False, T=24 * 60, N=8, seed=0) -> ek.CityData:
    rng = np.random.default_rng(seed)
    how = np.arange(T) % 168
    pattern = rng.uniform(0, 5, size=(168, N, 2)).astype(np.float32)
    counts = pattern[how] + (rng.normal(0, 0.5, (T, N, 2)).astype(np.float32) if noise else 0)
    counts = np.maximum(counts, 0).astype(np.float32)
    tn = ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "wind_speed_10m", "cloud_cover",
          "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday", "is_weekend"]
    hold = np.zeros(N, bool)
    hold[-2:] = True
    return ek.CityData(city="syn", counts=counts, open_mask=np.ones((T, N), bool), time_valid=np.ones(T, bool),
                       temporal=rng.normal(size=(T, len(tn))).astype(np.float32), static=rng.normal(size=(N, 3)).astype(np.float32),
                       holdout=hold, train_end=24 * 35, val_end=24 * 47, start=datetime(2024, 1, 1), node_ids=[str(i) for i in range(N)],
                       static_names=["s0", "s1", "s2"], temporal_names=tn)


def test_time_helpers_and_ranges():
    d = _data()
    assert ek.hour_of_week(d, np.array([0, 25, 168]))[0] == 0 and ek.hour_of_week(d, np.array([25]))[0] == 25 % 168 + 0
    assert ek.hour_of_week(d, np.array([168]))[0] == 0
    assert ek.target_range(d, "train", 6) == (ek.LOOKBACK + 6, d.train_end)
    assert ek.target_range(d, "test", 1) == (d.val_end, d.T)


def test_ha_and_seasonal_naive_exact_on_periodic_series():
    d = _data(noise=False)
    a, b = ek.target_range(d, "val", 1)
    y, mask = d.counts[a:b], ek.valid_cells(d, a, b)
    for p in (ek.predict_seasonal_naive(d, a, b), ek.predict_ha(d, ek.fit_historical_average(d), a, b)):
        rows = ek.metric_rows(d, "m", "val", 1, a, y, p, mask)
        seen_all = [r for r in rows if r["time_slice"] == "all" and r["node_subset"] == "seen"]
        assert all(r["mae"] < 1e-4 for r in seen_all)
    ha = ek.fit_historical_average(d)
    assert np.isnan(ha[:, d.holdout, :]).all() and np.isfinite(ha[:, ~d.holdout, :]).all()


def test_ha_uses_only_training_period():
    d = _data(noise=False)
    d2 = _data(noise=False)
    d2.counts[d2.train_end:] = 999.0  # corrupt everything after training
    assert np.allclose(ek.fit_historical_average(d), ek.fit_historical_average(d2), equal_nan=True)


def test_features_do_not_look_ahead():
    d = _data(noise=True)
    cum = ek.make_cum(d)
    rng = np.random.default_rng(1)
    t, i = rng.integers(ek.LOOKBACK, d.train_end, 200), rng.integers(0, d.N, 200)
    names = ek.feature_names(d)
    cnt_cols = [k for k, n in enumerate(names) if n.startswith(ek.COUNT_PREFIXES)]
    for h in (1, 6, 24):
        before = ek.build_features(d, cum, t, i, h)
        d2 = dataclasses.replace(d, counts=d.counts.copy())
        d2.counts[t.max() + 1:] = 777.0  # change the future of every origin
        after = ek.build_features(d2, ek.make_cum(d2), t, i, h)
        assert np.allclose(before[:, cnt_cols], after[:, cnt_cols]), f"count features leak the future at h={h}"
        assert before.shape[1] == len(names)


def test_rolling_mean_and_lags_values():
    d = _data(noise=True)
    cum = ek.make_cum(d)
    t, i = np.array([400]), np.array([3])
    x = ek.build_features(d, cum, t, i, 6)[0]
    n = ek.feature_names(d)
    g = lambda k: x[n.index(k)]  # noqa: E731
    assert abs(g("lag2_out") - d.counts[398, 3, 0]) < 1e-5
    assert abs(g("roll24_in") - d.counts[377:401, 3, 1].mean()) < 1e-4
    assert abs(g("roll168_out") - d.counts[233:401, 3, 0].mean()) < 1e-4
    assert abs(g("daily1_out") - d.counts[400 + 6 - 24, 3, 0]) < 1e-5 and abs(g("weekly_in") - d.counts[400 + 6 - 168, 3, 1]) < 1e-5


def test_metric_rows_match_manual_and_skip_nan():
    d = _data()
    a, b = d.val_end, d.val_end + 120
    y = d.counts[a:b].copy()
    p = y + 1.0
    p[:, 0, :] = np.nan  # station 0 has no prediction
    mask = ek.valid_cells(d, a, b)
    rows = ek.metric_rows(d, "m", "test", 1, a, y, p, mask)
    r = next(x for x in rows if x["channel"] == "out" and x["time_slice"] == "all" and x["node_subset"] == "all")
    assert abs(r["mae"] - 1.0) < 1e-5 and r["n_cells"] == 120 * (d.N - 1)
    assert abs(r["wape"] - r["n_cells"] / y[:, 1:, 0].sum()) < 1e-5
    h = next(x for x in rows if x["channel"] == "out" and x["time_slice"] == "all" and x["node_subset"] == "holdout")
    assert h["n_cells"] == 120 * d.holdout.sum()
    pk = next(x for x in rows if x["channel"] == "out" and x["time_slice"] == "peak" and x["node_subset"] == "all")
    assert pk["n_cells"] < r["n_cells"]


def test_run_city_end_to_end_small():
    pytest.importorskip("sklearn")
    spec = importlib.util.spec_from_file_location("rb", ROOT / "03_baselines" / "01_run_baselines.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    d = _data(noise=True, T=24 * 70)
    d.train_end, d.val_end = 24 * 45, 24 * 57
    df = rb.run_city(d, [1, 24], hgb_rows=20000, skip_hgb=False)
    assert set(df["model"].unique()) == {"seasonal_naive", "historical_average", "hgb_poisson"}
    t = df.filter((df["split"] == "test") & (df["time_slice"] == "all") & (df["node_subset"] == "seen") & (df["channel"] == "out") & (df["horizon"] == 1))
    mae = dict(zip(t["model"], t["mae"]))
    a, b = ek.target_range(d, "test", 1)
    seen = ~d.holdout
    const = np.abs(d.counts[a:b][:, seen, 0] - d.counts[:d.train_end][:, seen, 0].mean()).mean()
    assert mae["hgb_poisson"] < 0.6 * const and mae["historical_average"] < mae["seasonal_naive"]
    assert df.filter((df["model"] == "historical_average") & (df["node_subset"] == "holdout")).height == 0  # undefined for held-out