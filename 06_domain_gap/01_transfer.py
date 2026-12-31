"""Stage 6: zero-shot transfer of source-city models to target cities, and what closes the gap.

Experiments for each (source checkpoint, target city), all scored on the target's test period:
  E0_zero_shot        target data standardised with the SOURCE city's statistics
  E1_target_norm      target data standardised with the target's own training statistics
  E2_calibrated       E1 + one global demand-scale factor per channel from the last 14 training days
  E3_finetune_<K>d    E1 + fine-tuning on the last K training days (held-out stations excluded)
Output: results/stage6/transfer_<source>_to_<target>.csv
Usage: python 06_domain_gap/01_transfer.py --source nyc --targets chicago,dc,boston [--variants distance_on,none_on] [--seeds 0,1]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg  # noqa: E402
from common import evalkit as ek  # noqa: E402
from common import stmodel as sm  # noqa: E402
from common import transfer as tr  # noqa: E402


def discover(source: str, variants: list[str] | None, seeds: list[int] | None) -> list[tuple[str, int, Path]]:
    out = []
    for p in sorted((cfg.ROOT / "checkpoints").glob(f"{source}_*_s*.pt")):
        variant, seed = p.stem.removeprefix(f"{source}_").rsplit("_s", 1)
        if (variants is None or variant in variants) and (seeds is None or int(seed) in seeds):
            out.append((variant, int(seed), p))
    return out


def run_target(source: str, target: str, ckpts, dev, ft_days: list[int], ft_steps: int, ft_lr: float, ft_modes: list[str],
               log=print) -> pl.DataFrame:
    d = ek.load_city(target)
    td_src = sm.TensorData(d, dev, tr.norm_for(target, source, "source"))
    td_tgt = sm.TensorData(d, dev, tr.norm_for(target, source, "target"))
    rows = []
    for variant, seed, path in ckpts:
        t0 = time.time()
        model, ck = tr.load_checkpoint(path, dev)
        graph = ck["graph"]
        A_raw = None if graph in ("none", "adaptive") else sm.load_graph_dense(target, graph, d.N)
        A_full = tr.adjacency(target, graph, d.N, dev)
        extra = {"source": source, "target": target, "variant": variant, "seed": seed}
        name = f"{variant}_s{seed}"
        rows += tr.eval_test_rows(d, tr.predict_test(td_src, model, A_full), name, {**extra, "experiment": "E0_zero_shot"})
        p1 = tr.predict_test(td_tgt, model, A_full)
        rows += tr.eval_test_rows(d, p1, name, {**extra, "experiment": "E1_target_norm"})
        scale = tr.calibration_scale(td_tgt, lambda b: model(b, td_tgt.static, A_full, None))
        rows += tr.eval_test_rows(d, tr.scale_preds(p1, scale), name, {**extra, "experiment": "E2_calibrated"})
        for k in ft_days:
            for mode in ft_modes:
                ft, A_ft = tr.finetune(model, td_tgt, graph, A_raw, k, steps=ft_steps, lr=ft_lr, seed=seed, mode=mode)
                rows += tr.eval_test_rows(d, tr.predict_test(td_tgt, ft, A_ft), name, {**extra, "experiment": f"E3_finetune_{k}d_{mode}"})
        log(f"  [{source}->{target}] {name}: done in {time.time() - t0:.0f}s (calibration scale out/in = {scale[0]:.2f}/{scale[1]:.2f})")
    return pl.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="nyc")
    ap.add_argument("--targets", default="chicago,dc,boston")
    ap.add_argument("--variants")
    ap.add_argument("--seeds")
    ap.add_argument("--ft-days", default="7,28", help='comma list; "" skips fine-tuning')
    ap.add_argument("--ft-modes", default="recent,spread")
    ap.add_argument("--ft-steps", type=int, default=300)
    ap.add_argument("--ft-lr", type=float, default=5e-4)
    ap.add_argument("--device")
    args = ap.parse_args()
    dev = sm.pick_device(args.device)
    ckpts = discover(args.source, args.variants.split(",") if args.variants else None,
                     [int(s) for s in args.seeds.split(",")] if args.seeds else None)
    if not ckpts:
        raise SystemExit(f"no checkpoints found for source '{args.source}' in {cfg.ROOT / 'checkpoints'}")
    print(f"device={dev}; {len(ckpts)} source models: {[f'{v}_s{s}' for v, s, _ in ckpts]}")
    out = cfg.ROOT / "results" / "stage6"
    out.mkdir(parents=True, exist_ok=True)
    for target in args.targets.split(","):
        df = run_target(args.source, target, ckpts, dev, [int(x) for x in args.ft_days.split(",") if x], args.ft_steps, args.ft_lr,
                        [m for m in args.ft_modes.split(",") if m])
        df.write_csv(out / f"transfer_{args.source}_to_{target}.csv")
        t = df.filter((pl.col("channel") == "out") & (pl.col("node_subset") == "all") & (pl.col("horizon") == 1))
        print(f"\n[{target}] outflow, h=1, all stations (mean over source models)")
        for r in t.group_by("experiment").agg(pl.col("mae").mean(), pl.col("bias").mean()).sort("experiment").iter_rows(named=True):
            print(f"    {r['experiment']:24s} MAE {r['mae']:.3f}   demand bias (predicted/observed) {r['bias']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())