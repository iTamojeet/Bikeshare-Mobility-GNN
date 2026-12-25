"""Stage 2 building blocks: cleaning, hourly aggregation, masks, splits, graphs. Pure functions, unit-tested."""
from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

import re
from scipy.spatial import cKDTree


# ---------- cleaning and aggregation ----------
def clean_month(df: pl.DataFrame, ym: str, ws: datetime, we: datetime) -> tuple[pl.DataFrame, dict]:
    """De-duplicate by ride_id, keep rides whose start month equals the file month, drop impossible durations."""
    rep = {"n_in": df.height}
    d = pl.concat([df.filter(pl.col("ride_id").is_not_null()).unique(subset=["ride_id"], keep="first", maintain_order=True),
                   df.filter(pl.col("ride_id").is_null())])
    rep["n_duplicate"] = df.height - d.height
    ym_expr = pl.col("start_time").dt.year() * 100 + pl.col("start_time").dt.month()
    d2 = d.filter(ym_expr == int(ym))
    rep["n_wrong_month"] = d.height - d2.height
    dur = (pl.col("end_time") - pl.col("start_time")).dt.total_seconds()
    bad = ((dur < 0) | (dur > 86400)).fill_null(False)
    short_same = ((dur < 60) & (pl.col("start_station_id") == pl.col("end_station_id"))).fill_null(False)
    rep["n_bad_duration"] = int(d2.select(bad.sum()).item())
    rep["n_short_same_station"] = int(d2.select((short_same & ~bad).sum()).item())
    out = d2.filter(~(bad | short_same))
    rep["n_kept"] = out.height
    return out, rep


def hourly_partial(d: pl.DataFrame, ws: datetime, we: datetime) -> pl.DataFrame:
    """Per (station, local hour) outflow (by start time) and inflow (by end time) counts."""
    out = (d.filter(pl.col("start_station_id").is_not_null())
           .group_by(pl.col("start_station_id").alias("station_id"), pl.col("start_time").dt.truncate("1h").alias("hour"))
           .agg(pl.len().cast(pl.Int64).alias("n_out"))
           .with_columns(pl.lit(0, dtype=pl.Int64).alias("n_in")))
    inn = (d.filter(pl.col("end_station_id").is_not_null() & (pl.col("end_time") >= ws) & (pl.col("end_time") < we))
           .group_by(pl.col("end_station_id").alias("station_id"), pl.col("end_time").dt.truncate("1h").alias("hour"))
           .agg(pl.len().cast(pl.Int64).alias("n_in"))
           .with_columns(pl.lit(0, dtype=pl.Int64).alias("n_out")))
    return merge_partials([out, inn.select(out.columns)])


def merge_partials(parts: list[pl.DataFrame]) -> pl.DataFrame:
    return (pl.concat(parts).group_by("station_id", "hour")
            .agg(pl.col("n_out").sum(), pl.col("n_in").sum()).sort("station_id", "hour"))


def dst_masked_hours(tz: str, start: datetime, end_excl: datetime) -> list[datetime]:
    """Local naive hours that are ambiguous (repeated) or non-existent (skipped) because of daylight saving."""
    z, utc = ZoneInfo(tz), ZoneInfo("UTC")
    out, t = [], start
    while t < end_excl:
        a, b = t.replace(tzinfo=z, fold=0), t.replace(tzinfo=z, fold=1)
        ambiguous = a.utcoffset() != b.utcoffset()
        missing = a.astimezone(utc).astimezone(z).replace(tzinfo=None) != t
        if ambiguous or missing:
            out.append(t)
        t += timedelta(hours=1)
    return out


def build_dense(sparse: pl.DataFrame, station_ids: list[str], start: datetime, T: int) -> np.ndarray:
    """Sparse hourly counts -> uint16 array (T, N, 2) with channels [outflow, inflow]."""
    idx = pl.DataFrame({"station_id": station_ids, "sidx": list(range(len(station_ids)))},
                       schema={"station_id": pl.String, "sidx": pl.Int64})
    s = (sparse.join(idx, on="station_id", how="inner")
         .with_columns((pl.col("hour") - start).dt.total_hours().alias("hidx"))
         .filter((pl.col("hidx") >= 0) & (pl.col("hidx") < T)))
    counts = np.zeros((T, len(station_ids), 2), dtype=np.uint16)
    if s.height:
        if max(s["n_out"].max(), s["n_in"].max()) > np.iinfo(np.uint16).max:
            raise ValueError("hourly count exceeds uint16")
        h, i = s["hidx"].to_numpy(), s["sidx"].to_numpy()
        counts[h, i, 0] = s["n_out"].to_numpy()
        counts[h, i, 1] = s["n_in"].to_numpy()
    return counts


def open_day_mask(active: np.ndarray, outage_days: int) -> np.ndarray:
    """Days a station counts as operating: between first and last active day, minus long empty runs (outages)."""
    out = np.zeros(len(active), dtype=bool)
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return out
    first, last = idx[0], idx[-1]
    out[first:last + 1] = True
    run = 0
    for d in range(first, last + 1):
        if active[d]:
            if run >= outage_days:
                out[d - run:d] = False
            run = 0
        else:
            run += 1
    return out


def to_xy(lat: np.ndarray, lon: np.ndarray, center: tuple[float, float]) -> np.ndarray:
    x = (lon - center[1]) * 111_320.0 * math.cos(math.radians(center[0]))
    y = (lat - center[0]) * 111_000.0
    return np.column_stack([x, y])


def spatial_blocks(xy_m: np.ndarray, block_m: float, holdout_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid blocks, deterministically shuffled; whole blocks go to the holdout until ~holdout_frac of stations."""
    ix, iy = np.floor(xy_m[:, 0] / block_m).astype(int), np.floor(xy_m[:, 1] / block_m).astype(int)
    keys = [f"{a}_{b}" for a, b in zip(ix, iy)]
    uniq = sorted(set(keys))
    sizes = Counter(keys)
    target = holdout_frac * len(keys)
    chosen, total = set(), 0
    for o in np.random.default_rng(seed).permutation(len(uniq)):
        if total >= target:
            break
        k = uniq[o]
        if total + sizes[k] > 1.5 * target:  # never let one big block swallow the whole city
            continue
        chosen.add(k)
        total += sizes[k]
    if not chosen:  # tiny cities: fall back to the smallest block
        chosen.add(min(uniq, key=lambda k: (sizes[k], k)))
    return np.array(keys), np.array([k in chosen for k in keys])


def train_stats(counts: np.ndarray, valid: np.ndarray, train_end_idx: int, exclude: np.ndarray,
                chunk: int = 2000) -> dict:
    """Mean/std of [outflow, inflow] over valid training cells of non-excluded stations (chunked)."""
    keep = ~exclude
    n, s, ss = 0, np.zeros(2), np.zeros(2)
    for a in range(0, train_end_idx, chunk):
        b = min(a + chunk, train_end_idx)
        v = valid[a:b][:, keep]
        c = counts[a:b][:, keep, :].astype(np.float64)[v]
        n += c.shape[0]
        s += c.sum(0)
        ss += (c ** 2).sum(0)
    mean = s / max(n, 1)
    return {"count_mean": mean.tolist(), "count_std": np.sqrt(np.maximum(ss / max(n, 1) - mean ** 2, 0)).tolist(),
            "n_cells": int(n)}


# ---------- station identity resolution ----------
def _norm_name(x: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (x or "").lower())).strip()


def resolve_station_ids(st: pl.DataFrame, same_name_m: float = 100.0, replace_m: float = 30.0,
                        same_name_overlap_days: int = 45, replace_overlap_days: int = 14) -> pl.DataFrame:
    """Map station IDs that are the same physical station (operator re-issued the ID or renamed it) to one canonical ID.

    Rule `same_name`: identical normalised name, within same_name_m, activity periods overlap <= same_name_overlap_days.
    Rule `replacement`: within replace_m (any name), activity periods overlap <= replace_overlap_days.
    A merge is refused if it would put two stations that were both active at the same time in one group.
    Canonical ID = the member with the most trips. st needs: station_id, name, lat, lng, first_seen, last_seen, n_start, n_end.
    """
    n = st.height
    ids, names = st["station_id"].to_list(), [_norm_name(x) for x in st["name"].to_list()]
    first, last = st["first_seen"].to_list(), st["last_seen"].to_list()
    trips = (st["n_start"] + st["n_end"]).to_list()
    lat0, lon0 = float(st["lat"].mean()), float(st["lng"].mean())
    xy = to_xy(st["lat"].to_numpy(), st["lng"].to_numpy(), (lat0, lon0))

    def overlap(i: int, j: int) -> float:
        if None in (first[i], last[i], first[j], last[j]):
            return 1e9
        return max(0.0, (min(last[i], last[j]) - max(first[i], first[j])).total_seconds() / 86400)

    cands = []
    if n > 1:
        for i, j in cKDTree(xy).query_pairs(same_name_m):
            d, ov = float(np.hypot(*(xy[i] - xy[j]))), overlap(i, j)
            if names[i] and names[i] == names[j] and ov <= same_name_overlap_days:
                cands.append((d, i, j, "same_name"))
            elif d <= replace_m and ov <= replace_overlap_days:
                cands.append((d, i, j, "replacement"))
    cands.sort()
    group, members, rule_of = list(range(n)), {i: [i] for i in range(n)}, {}
    for _, i, j, rule in cands:
        gi, gj = group[i], group[j]
        if gi == gj:
            continue
        if any(overlap(a, b) > same_name_overlap_days for a in members[gi] for b in members[gj]):
            continue
        for m in members[gj]:
            group[m] = gi
        members[gi] += members.pop(gj)
        for m in members[gi]:
            rule_of.setdefault(m, rule)
    canon = {}
    for g, ms in members.items():
        c = max(ms, key=lambda m: (trips[m], ids[m]))
        for m in ms:
            canon[m] = c
    return pl.DataFrame({"station_id": ids, "canonical_id": [ids[canon[i]] for i in range(n)],
                         "rule": [rule_of.get(i, "") if canon[i] != i else "" for i in range(n)]})

# ---------- graphs (dense N x N float32, symmetric, zero diagonal) ----------
def pairwise_dist(xy: np.ndarray) -> np.ndarray:
    xy = xy.astype(np.float32)
    return np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))


def _topk_mask(score: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(k, score.shape[0] - 1)
    idx = np.argpartition(-score, k - 1, axis=1)[:, :k]
    return np.repeat(np.arange(score.shape[0]), k), idx.ravel()


def _sym(W: np.ndarray) -> np.ndarray:
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0)
    return W.astype(np.float32)


def graph_distance(D: np.ndarray, sigma_m: float, min_weight: float) -> np.ndarray:
    W = np.exp(-(D / sigma_m) ** 2).astype(np.float32)
    W[W < min_weight] = 0
    return _sym(W)


def graph_knn(D: np.ndarray, k: int) -> np.ndarray:
    S = -D.astype(np.float64)
    np.fill_diagonal(S, -np.inf)
    rows, cols = _topk_mask(S, k)
    W = np.zeros_like(D, dtype=np.float32)
    W[rows, cols] = 1.0
    return _sym(W)


def graph_flow(src: np.ndarray, dst: np.ndarray, cnt: np.ndarray, n: int, k: int, eligible: np.ndarray) -> np.ndarray:
    """Top-k trip-flow neighbours from training-period OD counts; ineligible (held-out) stations get no edges."""
    F = np.zeros((n, n), dtype=np.float64)
    F[src, dst] = cnt
    F = F + F.T
    np.fill_diagonal(F, 0)
    F[~eligible, :] = 0
    F[:, ~eligible] = 0
    rows, cols = _topk_mask(F, k)
    keep = np.zeros_like(F, dtype=bool)
    keep[rows, cols] = True
    W = np.where(keep & (F > 0), np.log1p(F), 0.0)
    if W.max() > 0:
        W = W / W.max()
    return _sym(W)


def graph_functional(X: np.ndarray, k: int) -> np.ndarray:
    """Top-k cosine similarity of standardised functional features (POI mix, transit access)."""
    X = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    rows, cols = _topk_mask(S, k)
    W = np.zeros_like(S, dtype=np.float64)
    W[rows, cols] = np.maximum(S[rows, cols], 0)
    return _sym(W)


def graph_composite(ws: list[np.ndarray]) -> np.ndarray:
    return _sym(sum(w / w.max() for w in ws if w.max() > 0) / len(ws))