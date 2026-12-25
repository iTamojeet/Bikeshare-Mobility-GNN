"""Stage 3: historical average, seasonal naive and gradient-boosted trees (Poisson), evaluated on val and test.

Protocol: forecast origin t (inclusive), horizon h in {1,3,6,24} hours, targets scored only on open, DST-unambiguous
cells. Trees are trained on non-held-out stations and training-period targets only. Observed weather at the target
hour stands in for a weather forecast (the same for every model). Held-out stations: seasonal naive and trees only;
the historical average needs station history and is undefined there.

Output: results/stage3/<city>_baselines.csv  (all slices) and a printed summary.
Usage: python 03_baselines/01_run_baselines.py [--cities nyc] [--horizons 1,3,6,24] [--hgb-rows 1500000] [--skip-hgb]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common import evalkit as ek  # noqa: E402


def run_city(d: ek.CityData, horizons, hgb_rows: int, skip_hgb: bool, seed: int = cfg.SEED) -> pl.DataFrame:
    rows = []
    ha_table = ek.fit_historical_average(d)
    cum = None if skip_hgb else ek.make_cum(d)
    for h in horizons:
        models = {}
        if not skip_hgb:
            t0 = time.time()
            models = {c: ek.fit_hgb(d, cum, h, c, hgb_rows, seed) for c in (0, 1)}
            print(f"[{d.city}] h={h}: trees fitted in {time.time() - t0:.0f}s")
        for split in ("val", "test"):
            a, b = ek.target_range(d, split, h)
            y, mask = d.counts[a:b], ek.valid_cells(d, a, b)
            preds = {"seasonal_naive": ek.predict_seasonal_naive(d, a, b), "historical_average": ek.predict_ha(d, ha_table, a, b)}
            if models:
                preds["hgb_poisson"] = ek.predict_hgb(d, cum, models, h, a, b)
            for name, p in preds.items():
                rows += ek.metric_rows(d, name, split, h, a, y, p, mask)
    df = pl.DataFrame(rows)
    base = (df.filter(pl.col("model") == "seasonal_naive")
            .select("split", "horizon", "channel", "time_slice", "node_subset", pl.col("mae").alias("mae_snaive")))
    return (df.join(base, on=["split", "horizon", "channel", "time_slice", "node_subset"], how="left")
            .with_columns((pl.col("mae") / pl.col("mae_snaive")).alias("rmae_vs_snaive")).drop("mae_snaive"))


def summarise(df: pl.DataFrame) -> None:
    t = df.filter((pl.col("split") == "test") & (pl.col("time_slice") == "all") & (pl.col("channel") == "out"))
    for subset in ("all", "seen", "holdout"):
        s = t.filter(pl.col("node_subset") == subset)
        if s.height == 0:
            continue
        print(f"\n  test, outflow, stations={subset}   (MAE / WAPE / relative MAE vs seasonal naive)")
        for model in s["model"].unique(maintain_order=True):
            cells = []
            for h in sorted(s["horizon"].unique()):
                r = s.filter((pl.col("model") == model) & (pl.col("horizon") == h))
                cells.append(f"h{h}: {r['mae'][0]:.3f}/{r['wape'][0]:.3f}/{r['rmae_vs_snaive'][0]:.2f}" if r.height else f"h{h}: -")
            print(f"    {model:20s} " + "   ".join(cells))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", default="nyc")
    ap.add_argument("--horizons", default=",".join(map(str, ek.HORIZONS)))
    ap.add_argument("--hgb-rows", type=int, default=1_500_000)
    ap.add_argument("--skip-hgb", action="store_true")
    args = ap.parse_args()
    out = cfg.ROOT / "results" / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    for city in cfg.select_cities(args.cities):
        d = ek.load_city(city)
        zero = float((d.counts[d.train_end:][ek.valid_cells(d, d.train_end, d.T)] == 0).mean())
        print(f"[{city}] nodes={d.N:,} train/val/test hours={d.train_end:,}/{d.val_end - d.train_end:,}/{d.T - d.val_end:,}; "
              f"zero share of valid post-train cells={zero:.1%}")
        df = run_city(d, [int(x) for x in args.horizons.split(",")], args.hgb_rows, args.skip_hgb)
        df.write_csv(out / f"{city}_baselines.csv")
        summarise(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())