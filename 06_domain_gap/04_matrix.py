"""Stage 6: the transfer matrix. Rows = source city, columns = target city, zero-shot (E0) unless --experiment says otherwise.

Cell values: MAE of the source-trained model on the target's test period; the diagonal is the in-city model (Stage 4).
Second matrix: zero-shot MAE divided by the target's in-city MAE (1.00 = no loss from never seeing the city).
Usage: python 06_domain_gap/04_matrix.py --variant distance_on [--horizon 1] [--experiment E0_zero_shot]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402

CITIES = ["nyc", "chicago", "dc", "boston"]


def in_city(city: str, variant: str, h: int, subset: str, channel: str) -> float | None:
    f = cfg.ROOT / "results" / "stage4" / f"{city}_models.csv"
    if not f.exists():
        return None
    df = pl.read_csv(f).filter((pl.col("split") == "test") & (pl.col("time_slice") == "all") & (pl.col("channel") == channel)
                               & (pl.col("node_subset") == subset) & (pl.col("horizon") == h) & (pl.col("model") == variant))
    return float(df["mae"].mean()) if df.height else None


def snaive(city: str, h: int, subset: str, channel: str) -> float | None:
    f = cfg.ROOT / "results" / "stage3" / f"{city}_baselines.csv"
    if not f.exists():
        return None
    df = pl.read_csv(f).filter((pl.col("split") == "test") & (pl.col("time_slice") == "all") & (pl.col("channel") == channel)
                               & (pl.col("node_subset") == subset) & (pl.col("horizon") == h) & (pl.col("model") == "seasonal_naive"))
    return float(df["mae"][0]) if df.height else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="distance_on")
    ap.add_argument("--experiment", default="E0_zero_shot")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--subset", default="all")
    ap.add_argument("--channel", default="out")
    args = ap.parse_args()
    files = sorted((cfg.ROOT / "results" / "stage6").glob("transfer_*_to_*.csv"))
    if not files:
        raise SystemExit("no transfer results found; run 01_transfer.py first")
    df = pl.concat([pl.read_csv(f) for f in files], how="diagonal_relaxed").filter(
        (pl.col("experiment") == args.experiment) & (pl.col("variant") == args.variant) & (pl.col("horizon") == args.horizon)
        & (pl.col("node_subset") == args.subset) & (pl.col("channel") == args.channel))
    zs = {(r["source"], r["target"]): r["mae"] for r in df.group_by("source", "target").agg(pl.col("mae").mean()).iter_rows(named=True)}
    base = {c: in_city(c, args.variant, args.horizon, args.subset, args.channel) for c in CITIES}
    ref = {c: snaive(c, args.horizon, args.subset, args.channel) for c in CITIES}
    rows = []
    for s in CITIES:
        for t in CITIES:
            v = base[t] if s == t else zs.get((s, t))
            rows.append({"source": s, "target": t, "mae": v, "vs_in_city": (v / base[t]) if v and base[t] else None,
                         "rel_mae_vs_seasonal_naive": (v / ref[t]) if v and ref[t] else None})
    out = pl.DataFrame(rows)
    out.write_csv(cfg.ROOT / "results" / "stage6" / f"transfer_matrix_{args.variant}_{args.experiment}_h{args.horizon}.csv")
    fmt = lambda x: "   -  " if x is None else f"{x:6.3f}"  # noqa: E731
    for col, title in (("mae", "MAE (diagonal = in-city model)"), ("vs_in_city", "MAE relative to the target's in-city model (1.00 = no loss)"),
                       ("rel_mae_vs_seasonal_naive", "MAE relative to the target's seasonal naive (lower is better)")):
        print(f"\n  {args.variant}, {args.experiment}, h={args.horizon}, outflow, stations={args.subset}: {title}")
        print("    source \\ target " + "".join(f"{c:>8s}" for c in CITIES))
        for s in CITIES:
            print(f"    {s:15s} " + "".join(f"{fmt(out.filter((pl.col('source') == s) & (pl.col('target') == t))[col][0]):>8s}" for t in CITIES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())