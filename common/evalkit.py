"""Stage 3/4 shared evaluation kit: dataset loader, forecast windows, features, metrics. Unit-tested."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import polars as pl

import config as cfg

LOOKBACK = 168                  # forecast origins start after one week of history
HORIZONS = (1, 3, 6, 24)
PEAK_HOURS = (7, 8, 9, 16, 17, 18, 19)
CHANNELS = ("out", "in")
LAGS = (0, 1, 2, 3, 6, 12)


@dataclass
class CityData:
    city: str
    counts: np.ndarray       # (T, N, 2) float32 [outflow, inflow]
    open_mask: np.ndarray    # (T, N) bool: station operating and hour not DST-ambiguous
    time_valid: np.ndarray   # (T,) bool
    temporal: np.ndarray     # (T, F) float32, raw (weather first, then calendar)
    static: np.ndarray       # (N, S) float32
    holdout: np.ndarray      # (N,) bool: spatially held-out stations (never used for training)
    train_end: int
    val_end: int
    start: datetime
    node_ids: list
    static_names: list
    temporal_names: list

    @property
    def T(self) -> int:
        return self.counts.shape[0]

    @property
    def N(self) -> int:
        return self.counts.shape[1]


def load_city(city: str) -> CityData:
    d = cfg.PROCESSED / city
    meta = json.loads((d / "meta.json").read_text())
    nodes = pl.read_parquet(d / "stations.parquet").sort("node_idx")
    return CityData(
        city=city, counts=np.load(d / "counts.npy").astype(np.float32), open_mask=np.load(d / "open_mask.npy"),
        time_valid=np.load(d / "time_valid.npy"), temporal=np.load(d / "temporal.npy"),
        static=nodes.select(meta["static_features"]).to_numpy().astype(np.float32),
        holdout=nodes["spatial_holdout"].to_numpy(), train_end=meta["train_end_idx"], val_end=meta["val_end_idx"],
        start=datetime.fromisoformat(meta["start"]), node_ids=nodes["station_id"].to_list(),
        static_names=meta["static_features"], temporal_names=meta["temporal_features"])


# ---------- time helpers (the index is dense naive local hours starting at d.start) ----------
def hour_of_day(d: CityData, idx: np.ndarray) -> np.ndarray:
    return (d.start.hour + idx) % 24


def day_of_week(d: CityData, idx: np.ndarray) -> np.ndarray:
    return (d.start.weekday() + (d.start.hour + idx) // 24) % 7


def hour_of_week(d: CityData, idx: np.ndarray) -> np.ndarray:
    return day_of_week(d, idx) * 24 + hour_of_day(d, idx)


def target_range(d: CityData, split: str, h: int) -> tuple[int, int]:
    lo = {"train": LOOKBACK + h, "val": d.train_end, "test": d.val_end}[split]
    hi = {"train": d.train_end, "val": d.val_end, "test": d.T}[split]
    return lo, hi


def valid_cells(d: CityData, a: int, b: int) -> np.ndarray:
    return d.open_mask[a:b] & d.time_valid[a:b, None]


# ---------- non-learned baselines ----------
def fit_historical_average(d: CityData) -> np.ndarray:
    """Hour-of-week mean per station/channel over valid training cells of non-held-out stations. (168, N, 2); NaN = undefined."""
    he = d.train_end
    m = valid_cells(d, 0, he) & ~d.holdout[None, :]
    how = hour_of_week(d, np.arange(he))
    table = np.full((168, d.N, 2), np.nan, dtype=np.float32)
    for k in range(168):
        sel = how == k
        w = m[sel].astype(np.float64)
        n = w.sum(0)
        s = (d.counts[:he][sel].astype(np.float64) * w[:, :, None]).sum(0)
        ok = n > 0
        table[k, ok, :] = (s[ok] / n[ok, None]).astype(np.float32)
    table[:, d.holdout, :] = np.nan  # no history-based fit for held-out stations
    return table


def predict_ha(d: CityData, table: np.ndarray, a: int, b: int) -> np.ndarray:
    return table[hour_of_week(d, np.arange(a, b))]


def predict_seasonal_naive(d: CityData, a: int, b: int) -> np.ndarray:
    return d.counts[a - LOOKBACK:b - LOOKBACK]  # same hour one week earlier (<= origin for every horizon <= 168)


# ---------- tree-model features ----------
def make_cum(d: CityData) -> np.ndarray:
    cum = np.zeros((d.T + 1, d.N, 2), dtype=np.float32)
    np.cumsum(d.counts, axis=0, out=cum[1:])
    return cum


def feature_names(d: CityData) -> list[str]:
    n = []
    for lag in LAGS:
        n += [f"lag{lag}_out", f"lag{lag}_in"]
    n += ["daily1_out", "daily1_in", "daily2_out", "daily2_in", "weekly_out", "weekly_in",
          "roll24_out", "roll24_in", "roll168_out", "roll168_in"]
    n += [f"tgt_{c}" for c in d.temporal_names] + ["org_precip"] + [f"static_{c}" for c in d.static_names]
    return n


COUNT_PREFIXES = ("lag", "daily", "weekly", "roll")


def build_features(d: CityData, cum: np.ndarray, t: np.ndarray, i: np.ndarray, h: int) -> np.ndarray:
    """Features for forecast origin t (inclusive), station i, horizon h. Count features only look at hours <= t."""
    c = d.counts
    cols = [c[t - lag, i, :] for lag in LAGS]
    k = -(-h // 24)  # ceil(h / 24): the latest same-hour-of-day reference that is not in the future
    cols += [c[t + h - 24 * k, i, :], c[t + h - 24 * (k + 1), i, :], c[t + h - LOOKBACK, i, :]]
    cols += [(cum[t + 1, i, :] - cum[t + 1 - 24, i, :]) / 24.0, (cum[t + 1, i, :] - cum[t + 1 - LOOKBACK, i, :]) / float(LOOKBACK)]
    x = np.concatenate(cols, axis=1)
    precip = d.temporal_names.index("precipitation")
    return np.concatenate([x, d.temporal[t + h], d.temporal[t, precip][:, None], d.static[i]], axis=1).astype(np.float32)


def fit_hgb(d: CityData, cum: np.ndarray, h: int, channel: int, rows: int, seed: int):
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(seed + 100 * h + channel)
    seen = np.flatnonzero(~d.holdout)
    lo, hi = target_range(d, "train", h)
    n = int(rows * 1.5)
    tt, ii = rng.integers(lo, hi, n), rng.choice(seen, n)
    ok = d.open_mask[tt, ii] & d.time_valid[tt]
    tt, ii = tt[ok][:rows], ii[ok][:rows]
    x, y = build_features(d, cum, tt - h, ii, h), d.counts[tt, ii, channel]
    model = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.1, max_iter=250, max_leaf_nodes=63,
                                          min_samples_leaf=100, l2_regularization=1.0, random_state=seed)
    return model.fit(x, y)


def predict_hgb(d: CityData, cum: np.ndarray, models: dict, h: int, a: int, b: int, chunk: int = 150) -> np.ndarray:
    out = np.zeros((b - a, d.N, 2), dtype=np.float32)
    for s in range(a, b, chunk):
        e = min(s + chunk, b)
        tt = np.arange(s, e) - h
        t, i = np.repeat(tt, d.N), np.tile(np.arange(d.N), len(tt))
        x = build_features(d, cum, t, i, h)
        for ch in (0, 1):
            out[s - a:e - a, :, ch] = models[ch].predict(x).reshape(len(tt), d.N)
    return out


# ---------- metrics ----------
def time_slices(d: CityData, a: int, b: int) -> dict[str, np.ndarray]:
    idx = np.arange(a, b)
    hod, dow = hour_of_day(d, idx), day_of_week(d, idx)
    wk = dow < 5
    peak = wk & np.isin(hod, PEAK_HOURS)
    rain = d.temporal[a:b, d.temporal_names.index("precipitation")] > 0.1
    return {"all": np.ones(len(idx), bool), "peak": peak, "offpeak": ~peak, "weekday": wk, "weekend": ~wk,
            "rain": rain, "dry": ~rain}


def node_subsets(d: CityData) -> dict[str, np.ndarray]:
    he = d.train_end
    m = d.open_mask[:he]
    scale = (d.counts[:he].sum(2) * m).sum(0) / np.maximum(m.sum(0), 1)
    q1, q2 = np.quantile(scale, [1 / 3, 2 / 3])
    return {"all": np.ones(d.N, bool), "seen": ~d.holdout, "holdout": d.holdout,
            "demand_low": scale <= q1, "demand_mid": (scale > q1) & (scale <= q2), "demand_high": scale > q2}


def metric_rows(d: CityData, model: str, split: str, h: int, a: int, y: np.ndarray, p: np.ndarray,
                mask: np.ndarray) -> list[dict]:
    """MAE / RMSE / WAPE per channel x time slice x station subset. Cells with NaN predictions are skipped."""
    ok = mask & np.isfinite(p).all(axis=2)
    ts, ns = time_slices(d, a, a + y.shape[0]), node_subsets(d)
    rows = []
    for c, cname in enumerate(CHANNELS):
        err = np.where(ok, p[:, :, c] - y[:, :, c], 0.0).astype(np.float64)
        A, Q = np.abs(err), err ** 2
        Y, C = np.where(ok, y[:, :, c], 0.0).astype(np.float64), ok.astype(np.float64)
        for tname, tsel in ts.items():
            per = {k: v[tsel].sum(0) for k, v in (("abs", A), ("sq", Q), ("y", Y), ("n", C))}
            for sname, nsel in ns.items():
                n = per["n"][nsel].sum()
                if n == 0:
                    continue
                sa, sq, sy = per["abs"][nsel].sum(), per["sq"][nsel].sum(), per["y"][nsel].sum()
                rows.append({"city": d.city, "model": model, "split": split, "horizon": h, "channel": cname,
                             "time_slice": tname, "node_subset": sname, "n_cells": int(n), "mae": sa / n,
                             "rmse": float(np.sqrt(sq / n)), "wape": sa / sy if sy > 0 else float("nan"),
                             "sum_abs_err": sa, "sum_y": sy})
    return rows