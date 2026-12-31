"""Stage 6 report: how far does zero-shot transfer fall short, and which fix closes how much of the gap?

Reads results/stage6/transfer_<source>_to_<target>.csv plus the target's in-city references (Stage 3 trees and seasonal
naive; Stage 4 GRUs when trained). Prints, per target and horizon: MAE, relative MAE vs the target's seasonal naive,
and demand bias for each experiment, then paired effects of graph and geographic features on transfer.
Usage: python 06_domain_gap/03_report.py --source nyc --targets chicago,dc,boston --variant distance_on
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402

BASE_EXPERIMENTS = ["E0_zero_shot", "E1_target_norm", "E2_calibrated"]


def ref_mae(path: Path, model: str, subset: str, channel: str) -> dict[int, float]:
    if not path.exists():
        return {}
    df = pl.read_csv(path).filter((pl.col("split") == "test") & (pl.col("time_slice") == "all") & (pl.col("channel") == channel)
                                  & (pl.col("node_subset") == subset) & (pl.col("model").str.starts_with(model)))
    return dict(df.group_by("horizon").agg(pl.col("mae").mean()).iter_rows())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="nyc")
    ap.add_argument("--targets", default="chicago,dc,boston")
    ap.add_argument("--variant", default="distance_on")
    ap.add_argument("--channel", default="out")
    ap.add_argument("--subset", default="all")
    args = ap.parse_args()
    res = cfg.ROOT / "results"
    for target in args.targets.split(","):
        f = res / "stage6" / f"transfer_{args.source}_to_{target}.csv"
        if not f.exists():
            print(f"[{target}] no transfer results yet")
            continue
        df = pl.read_csv(f).filter((pl.col("channel") == args.channel) & (pl.col("node_subset") == args.subset))
        snaive = ref_mae(res / "stage3" / f"{target}_baselines.csv", "seasonal_naive", args.subset, args.channel)
        trees = ref_mae(res / "stage3" / f"{target}_baselines.csv", "hgb_poisson", args.subset, args.channel)
        gru = ref_mae(res / "stage4" / f"{target}_models.csv", args.variant, args.subset, args.channel)
        print(f"\n=== {args.source} -> {target}   model={args.variant}   outflow MAE / rel. MAE vs target seasonal naive / demand bias (pred/obs) ===")
        hs = [1, 24]
        print(f"    {'':26s}" + "".join(f"h{h:<30d}" for h in hs))
        cells = lambda m, b=None: "".join(  # noqa: E731
            f"{m[h]:.3f} / {m[h] / snaive[h]:.2f}".ljust(14) + (f"/ {b[h]:.2f}" if b else "").ljust(17) if h in m and h in snaive else "-".ljust(31) for h in hs)
        print(f"    {'seasonal naive (target)':26s}" + cells(snaive))
        found = df["experiment"].unique().to_list()
        for e in BASE_EXPERIMENTS + sorted(x for x in found if x.startswith("E3")):
            g = df.filter((pl.col("variant") == args.variant) & (pl.col("experiment") == e))
            if g.height == 0:
                continue
            a = g.group_by("horizon").agg(pl.col("mae").mean(), pl.col("bias").mean())
            m, b = dict(zip(a["horizon"], a["mae"])), dict(zip(a["horizon"], a["bias"]))
            print(f"    {e:26s}" + cells(m, b))
        if gru:
            print(f"    {'in-city GRU (same arch.)':26s}" + cells(gru))
        if trees:
            print(f"    {'in-city trees':26s}" + cells(trees))
        print("  paired effect on transfer MAE (h=1, % change, mean over seeds; negative = better)")
        for e in ("E0_zero_shot", "E1_target_norm", "E3_finetune_28d_spread"):
            for a_, b_ in (("distance_on", "none_on"), ("knn_on", "none_on"), ("none_off", "none_on"), ("distance_off", "distance_on")):
                x = df.filter((pl.col("experiment") == e) & (pl.col("horizon") == 1) & pl.col("variant").is_in([a_, b_]))
                p = x.pivot(on="variant", index="seed", values="mae") if x.height else None
                if p is None or a_ not in p.columns or b_ not in p.columns:
                    continue
                d = ((p[a_] - p[b_]) / p[b_] * 100)
                print(f"    {e:24s} {a_:13s} vs {b_:13s} {d.mean():+.1f}%  ({int((d < 0).sum())}/{d.len()} seeds better)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())