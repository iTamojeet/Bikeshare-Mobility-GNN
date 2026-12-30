"""Stage 4: train the spatio-temporal forecaster variants and evaluate with the Stage 3 protocol.

Variants: --graphs none,distance,knn,flow,functional,composite,adaptive   --geo on,off   --seeds 0,1,2
Training uses non-held-out stations only (loss, graph, inputs of other stations); evaluation covers all stations.
Output: results/stage4/<city>_models.csv, checkpoints/<city>_<variant>_s<seed>.pt, printed summary vs Stage 3 trees.
Usage: caffeinate -i python3 04_training/01_train.py --city boston --graphs none,distance,adaptive --geo on --epochs 6 --steps 200
caffeinate -i python3 04_training/01_train.py --city boston --graphs none,distance,adaptive --geo on --epochs 20 --steps 500 --hidden 64 --batch 16
caffeinate -i python3 04_training/01_train.py --city boston --graphs none,distance,knn,flow,functional,composite,adaptive --geo on --seeds 0,1,2 --epochs 14 --steps 500 --hidden 64 --batch 16 && caffeinate -i python3 04_training/01_train.py --city boston --graphs none,distance --geo off --seeds 0,1,2 --epochs 14 --steps 500 --hidden 64 --batch 16
python3 04_training/01_train.py --city nyc --graphs distance --geo on --epochs 1 --steps 40 --batch 8 --hidden 64
caffeinate -i python3 04_training/01_train.py --city nyc --graphs none,distance,knn --geo on --seeds 0,1 --epochs 10 --steps 800 --batch 8 --hidden 64 && caffeinate -i python3 04_training/01_train.py --city nyc --graphs none,distance --geo off --seeds 0,1 --epochs 10 --steps 800 --batch 8 --hidden 64
python3 04_training/01_train.py --city chicago --graphs none,distance --geo on --seeds 0 --epochs 14 --steps 500 --hidden 64 --batch 16
python3 04_training/01_train.py --city dc --graphs none,distance --geo on --seeds 0 --epochs 14 --steps 500 --hidden 64 --batch 16
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common import evalkit as ek  # noqa: E402
from common import stmodel as sm  # noqa: E402


def evaluate_rows(td: sm.TensorData, model, A_full, variant: str, graph: str, geo: str, seed: int) -> list[dict]:
    d = td.d
    fwd = lambda b: model(b, td.static, A_full, None)  # noqa: E731
    rows = []
    for split in ("val", "test"):
        preds = sm.predict_split(td, fwd, split)
        for h, p in preds.items():
            a, bnd = ek.target_range(d, split, h)
            for r in ek.metric_rows(d, variant, split, h, a, d.counts[a:bnd], p, ek.valid_cells(d, a, bnd)):
                rows.append({**r, "graph": graph, "geo": geo, "seed": seed})
    return rows


def snaive_mae(d: ek.CityData) -> pl.DataFrame:
    rows = []
    for split in ("val", "test"):
        for h in ek.HORIZONS:
            a, b = ek.target_range(d, split, h)
            rows += ek.metric_rows(d, "seasonal_naive", split, h, a, d.counts[a:b], ek.predict_seasonal_naive(d, a, b), ek.valid_cells(d, a, b))
    return (pl.DataFrame(rows).select("split", "horizon", "channel", "time_slice", "node_subset", pl.col("mae").alias("mae_snaive")))


def summarise(df: pl.DataFrame, city: str) -> None:
    t = df.filter((pl.col("split") == "test") & (pl.col("time_slice") == "all") & (pl.col("channel") == "out"))
    ref = cfg.ROOT / "results" / "stage3" / f"{city}_baselines.csv"
    b = None
    if ref.exists():
        b = (pl.read_csv(ref).filter((pl.col("split") == "test") & (pl.col("time_slice") == "all") & (pl.col("channel") == "out")
                                     & (pl.col("model") == "hgb_poisson"))
             .select(["horizon", "node_subset", "mae", "rmae_vs_snaive"]))
    for subset in ("seen", "holdout"):
        print(f"\n  test, outflow, stations={subset}   (mean over seeds: MAE / relative MAE vs seasonal naive)")
        if b is not None:
            r = b.filter(pl.col("node_subset") == subset).sort("horizon")
            print(f"    {'trees (stage 3)':24s} " + "   ".join(f"h{x['horizon']}: {x['mae']:.3f}/{x['rmae_vs_snaive']:.2f}" for x in r.iter_rows(named=True)))
        s = t.filter(pl.col("node_subset") == subset).group_by("model", "horizon").agg(pl.col("mae").mean(), pl.col("rmae_vs_snaive").mean(), pl.len().alias("k"))
        for m in sorted(s["model"].unique()):
            r = s.filter(pl.col("model") == m).sort("horizon")
            print(f"    {m:24s} " + "   ".join(f"h{x['horizon']}: {x['mae']:.3f}/{x['rmae_vs_snaive']:.2f}" for x in r.iter_rows(named=True)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="boston")
    ap.add_argument("--graphs", default="none,distance,adaptive")
    ap.add_argument("--geo", default="on")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--device")
    args = ap.parse_args()

    dev = sm.pick_device(args.device)
    d = ek.load_city(args.city)
    norm = json.loads((cfg.PROCESSED / args.city / "norm.json").read_text())
    td = sm.TensorData(d, dev, norm)
    print(f"[{args.city}] device={dev} nodes={d.N} holdout={int(d.holdout.sum())}")
    base = snaive_mae(d)
    out_dir, ck_dir = cfg.ROOT / "results" / "stage4", cfg.ROOT / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(exist_ok=True)
    all_rows = []
    for graph in args.graphs.split(","):
        for geo in args.geo.split(","):
            if graph == "adaptive" and geo == "off":
                print("skipping adaptive|off (the adaptive graph is learned from geographic features)")
                continue
            variant = f"{graph}_{geo}"
            A_raw = None if graph in ("none", "adaptive") else sm.load_graph_dense(args.city, graph, d.N)
            for seed in [int(s) for s in args.seeds.split(",")]:
                print(f"[{args.city}] {variant} seed {seed}")
                t0 = time.time()
                model, A_full, info = sm.train_model(td, graph, geo == "on", seed, A_raw, args.epochs, args.steps, args.batch, args.hidden)
                torch.save({"state": model.state_dict(), "graph": graph, "geo": geo, "seed": seed, "hidden": args.hidden,
                            "n_static": d.static.shape[1], "n_cov": d.temporal.shape[1]}, ck_dir / f"{args.city}_{variant}_s{seed}.pt")
                all_rows += evaluate_rows(td, model, A_full, variant, graph, geo, seed)
                print(f"    done in {time.time() - t0:.0f}s (best val NLL {info['best_val']:.4f})")
    df = pl.DataFrame(all_rows)
    df = (df.join(base, on=["split", "horizon", "channel", "time_slice", "node_subset"], how="left")
          .with_columns((pl.col("mae") / pl.col("mae_snaive")).alias("rmae_vs_snaive")).drop("mae_snaive"))
    path = out_dir / f"{args.city}_models.csv"
    if path.exists():
        old = pl.read_csv(path)
        df = pl.concat([old.join(df.select("model", "seed").unique(), on=["model", "seed"], how="anti"), df.select(old.columns)])
    df.write_csv(path)
    summarise(df, args.city)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())