"""Build the station graphs per city (COO .npz) from stations.parquet and training-period trips.

Graphs: distance (Gaussian kernel, fixed 1 km scale), knn (k nearest), flow (training-period OD, top-k, no edges for
held-out stations), functional (cosine similarity of POI mix and transit access), composite.
The adaptive (learned) graph is part of the model, not precomputed.
Output: data/processed/<city>/graph_<name>.npz [src, dst, weight, n] and graphs_summary.csv
Usage: python 02_preprocessing_and_graphs/03_build_graphs.py [--cities nyc,dc]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common import mobility as mob  # noqa: E402

FUNCTIONAL = ["poi_transit_400m", "poi_education_400m", "poi_food_400m", "poi_shop_400m", "poi_office_400m",
              "poi_leisure_400m", "dist_nearest_transit_m"]


def od_flows(city: str, st: pl.DataFrame) -> pl.DataFrame:
    """Training-period origin-destination counts among eligible (non-held-out) stations, as node indices."""
    eligible = st.filter(~pl.col("spatial_holdout"))["station_id"].to_list()
    last_month = int(f"{cfg.TRAIN_END.year}{cfg.TRAIN_END.month:02d}")  # first month NOT in training
    parts = []
    map_path = cfg.PROCESSED / city / "station_id_map.parquet"
    replace = {}
    if map_path.exists():
        m = pl.read_parquet(map_path).filter(pl.col("canonical_id") != pl.col("station_id"))
        replace = dict(zip(m["station_id"], m["canonical_id"]))
    for f in sorted((cfg.INTERIM_TRIPS / city).glob("*.parquet")):
        if int(f.stem) >= last_month:
            continue
        df = pl.read_parquet(f, columns=["start_time", "start_station_id", "end_station_id"])
        if replace:
            df = df.with_columns(pl.col("start_station_id").replace(replace), pl.col("end_station_id").replace(replace))
        parts.append(df.filter((pl.col("start_time") < cfg.TRAIN_END) & pl.col("start_station_id").is_in(eligible)
                               & pl.col("end_station_id").is_in(eligible)
                               & (pl.col("start_station_id") != pl.col("end_station_id")))
                     .group_by("start_station_id", "end_station_id").agg(pl.len().alias("cnt")))
    if not parts:
        return pl.DataFrame(schema={"src": pl.Int64, "dst": pl.Int64, "cnt": pl.Int64})
    idx = st.select("station_id", "node_idx")
    return (pl.concat(parts).group_by("start_station_id", "end_station_id").agg(pl.col("cnt").sum())
            .join(idx.rename({"station_id": "start_station_id", "node_idx": "src"}), on="start_station_id")
            .join(idx.rename({"station_id": "end_station_id", "node_idx": "dst"}), on="end_station_id")
            .select("src", "dst", "cnt"))


def save(path: Path, W: np.ndarray) -> dict:
    src, dst = np.nonzero(W)
    np.savez_compressed(path, src=src.astype(np.int32), dst=dst.astype(np.int32), weight=W[src, dst], n=W.shape[0])
    deg = (W > 0).sum(1)
    return {"n_directed_edges": int(src.size), "mean_degree": float(deg.mean()), "isolated_nodes": int((deg == 0).sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities")
    args = ap.parse_args()
    for city in cfg.select_cities(args.cities):
        d = cfg.PROCESSED / city
        if not (d / "stations.parquet").exists():
            print(f"[{city}] run 02_build_city_dataset.py first")
            continue
        st = pl.read_parquet(d / "stations.parquet").sort("node_idx")
        N = st.height
        D = mob.pairwise_dist(np.column_stack([st["x_m"].to_numpy(), st["y_m"].to_numpy()]))
        fl = od_flows(city, st)
        X = np.column_stack([np.log1p(st[c].to_numpy().astype(float)) for c in FUNCTIONAL])
        g = {"distance": mob.graph_distance(D, cfg.GRAPH_SIGMA_M, cfg.GRAPH_MIN_WEIGHT),
             "knn": mob.graph_knn(D, cfg.GRAPH_K),
             "flow": mob.graph_flow(fl["src"].to_numpy(), fl["dst"].to_numpy(), fl["cnt"].to_numpy(), N, cfg.GRAPH_K,
                                    ~st["spatial_holdout"].to_numpy()),
             "functional": mob.graph_functional(X, cfg.GRAPH_K)}
        g["composite"] = mob.graph_composite([g["distance"], g["flow"], g["functional"]])
        rows = []
        for name, W in g.items():
            rows.append({"city": city, "graph": name, **save(d / f"graph_{name}.npz", W)})
            print(f"[{city}] {rows[-1]}")
        pl.DataFrame(rows).write_csv(d / "graphs_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())