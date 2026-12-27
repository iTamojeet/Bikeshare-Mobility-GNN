"""Stage 5: compare model variants across seeds with paired differences against the no-graph model.

For every seed the variant is compared with the baseline trained with the SAME seed, so the shared seed noise cancels.
Output: printed table and results/stage5/<city>_graph_ablation.csv
Usage: python 05_evaluation/01_compare.py --city boston [--channel out] [--baseline none_on]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402


def load(city: str, channel: str = "out", split: str = "test", time_slice: str = "all") -> pl.DataFrame:
    df = pl.read_csv(cfg.ROOT / "results" / "stage4" / f"{city}_models.csv")
    return df.filter((pl.col("split") == split) & (pl.col("channel") == channel) & (pl.col("time_slice") == time_slice))


def compare(df: pl.DataFrame, baseline: str = "none_on") -> pl.DataFrame:
    base = df.filter(pl.col("model") == baseline).select("seed", "horizon", "node_subset", pl.col("mae").alias("mae_base"))
    j = (df.join(base, on=["seed", "horizon", "node_subset"], how="left")
         .with_columns(((pl.col("mae") - pl.col("mae_base")) / pl.col("mae_base") * 100).alias("delta_pct")))
    return (j.group_by("model", "node_subset", "horizon")
            .agg(pl.col("mae").mean().alias("mae_mean"), pl.col("mae").std().alias("mae_sd"),
                 pl.col("delta_pct").mean().alias("delta_mean"), pl.col("delta_pct").std().alias("delta_sd"),
                 (pl.col("delta_pct") < 0).sum().alias("wins"), pl.col("delta_pct").count().alias("n_paired"),
                 pl.len().alias("n_seeds"))
            .sort("node_subset", "model", "horizon"))


def show(t: pl.DataFrame, baseline: str, trees: pl.DataFrame | None) -> None:
    for subset in ("seen", "holdout"):
        print(f"\n  test, stations={subset}: MAE mean±sd over seeds; paired change vs {baseline} (mean%, wins/seeds)")
        horizons = sorted(t["horizon"].unique())
        print(f"    {'':16s}" + "".join(f"h{h:<24d}" for h in horizons))
        if trees is not None:
            r = {x["horizon"]: x for x in trees.filter(pl.col("node_subset") == subset).iter_rows(named=True)}
            print(f"    {'trees (stage 3)':16s}" + "".join(f"{r[h]['mae']:.3f}{'':20s}" if h in r else f"{'-':25s}" for h in horizons))
        for m in t.filter(pl.col("node_subset") == subset)["model"].unique(maintain_order=True):
            cells = []
            for h in horizons:
                r = t.filter((pl.col("node_subset") == subset) & (pl.col("model") == m) & (pl.col("horizon") == h))
                if r.height == 0:
                    cells.append(f"{'-':25s}")
                    continue
                x = r.row(0, named=True)
                sd = x["mae_sd"] if x["mae_sd"] is not None else 0.0
                base = "" if m == baseline or x["n_paired"] == 0 else f" {x['delta_mean']:+.1f}% {x['wins']}/{x['n_paired']}"
                cells.append(f"{x['mae_mean']:.3f}±{sd:.3f}{base}".ljust(25))
            print(f"    {m:16s}" + "".join(cells))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="boston")
    ap.add_argument("--channel", default="out")
    ap.add_argument("--baseline", default="none_on")
    args = ap.parse_args()
    t = compare(load(args.city, args.channel), args.baseline)
    out = cfg.ROOT / "results" / "stage5"
    out.mkdir(parents=True, exist_ok=True)
    t.write_csv(out / f"{args.city}_graph_ablation.csv")
    ref = cfg.ROOT / "results" / "stage3" / f"{args.city}_baselines.csv"
    trees = None
    if ref.exists():
        trees = pl.read_csv(ref).filter((pl.col("split") == "test") & (pl.col("time_slice") == "all")
                                        & (pl.col("channel") == args.channel) & (pl.col("model") == "hgb_poisson"))
    show(t, args.baseline, trees)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())