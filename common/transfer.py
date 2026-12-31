"""Stage 6: cross-city transfer utilities (zero-shot evaluation, scale calibration, few-shot fine-tuning, city descriptors)."""
from __future__ import annotations

import copy
import json

import numpy as np
import torch

import config as cfg
from common import evalkit as ek
from common import stmodel as sm


def load_checkpoint(path, device: torch.device):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = sm.STNet(ck["n_static"], ck["n_cov"], ck["graph"], ck["geo"] == "on", ck["hidden"]).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck


def norm_for(city: str, source_city: str, mode: str) -> dict:
    """mode 'source': standardise the target's covariates with the SOURCE city's statistics (pure zero-shot);
    mode 'target': with the target city's own training statistics (per-city normalisation)."""
    return json.loads((cfg.PROCESSED / (source_city if mode == "source" else city) / "norm.json").read_text())


def adjacency(city: str, graph: str, n: int, device: torch.device):
    if graph in ("none", "adaptive"):
        return None
    return sm.row_norm(torch.as_tensor(sm.load_graph_dense(city, graph, n), device=device))


def predict_test(td: sm.TensorData, model, A_full) -> dict[int, np.ndarray]:
    return sm.predict_split(td, lambda b: model(b, td.static, A_full, None), "test")


@torch.no_grad()
def calibration_scale(td: sm.TensorData, forward_fn, days: int = 14, stride: int = 6, bs: int = 16) -> np.ndarray:
    """Per-channel ratio observed/predicted over the last `days` of the TRAINING period, non-held-out stations only."""
    d = td.d
    hi = d.train_end - sm.H_OUT
    origins = np.arange(max(ek.LOOKBACK, hi - days * 24), hi, stride)
    sp, sy = np.zeros(2), np.zeros(2)
    for s in range(0, len(origins), bs):
        b = td.batch(torch.as_tensor(origins[s:s + bs], device=td.device))
        out = forward_fn(b)
        m = (b["mask"] & td.seen[None, :, None])[..., None].to(out.dtype)
        sp += (out * m).sum((0, 1, 2)).float().cpu().numpy()
        sy += (b["y"] * m).sum((0, 1, 2)).float().cpu().numpy()
    return np.where(sp > 0, sy / np.maximum(sp, 1e-9), 1.0)


def finetune(model, td: sm.TensorData, graph: str, A_raw, days: int, steps: int = 300, lr: float = 5e-4, bs: int = 8,
             seed: int = 0, eval_every: int = 50, mode: str = "recent"):
    """Fine-tune a COPY of `model` on `days` days of the target's training period (non-held-out stations only).
    mode 'recent': the last `days` days before the validation period (seasonally close to validation, far from test).
    mode 'spread': `days` days drawn at random across the whole training period (no seasonal bias).
    The validation period is used only to pick the best checkpoint."""
    d, dev, seen = td.d, td.device, td.seen
    model = copy.deepcopy(model)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    A_full = A_train = None
    if graph not in ("none", "adaptive"):
        A = torch.as_tensor(A_raw, device=dev)
        A_full = sm.row_norm(A)
        A_train = sm.row_norm(A * seen[:, None].float() * seen[None, :].float())
    node_mask = seen if graph == "adaptive" else None
    hi = d.train_end - sm.H_OUT
    if mode == "recent":
        pool = np.arange(max(ek.LOOKBACK, hi - days * 24), hi)
    elif mode == "spread":
        first_day, last_day = ek.LOOKBACK // 24 + 1, hi // 24
        pick = np.random.default_rng(seed + 1000).choice(np.arange(first_day, last_day), size=min(days, last_day - first_day), replace=False)
        pool = (pick[:, None] * 24 + np.arange(24)[None, :]).ravel()
        pool = pool[(pool >= ek.LOOKBACK) & (pool < hi)]
    else:
        raise ValueError(f"unknown fine-tuning mode {mode}")
    val_t = torch.as_tensor(np.random.default_rng(0).integers(d.train_end - 1, d.val_end - sm.H_OUT, 64), device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def val_loss() -> float:
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for s in range(0, len(val_t), 16):
                bt = td.batch(val_t[s:s + 16])
                tot += sm.poisson_nll(model(bt, td.static, A_full, None), bt["y"], bt["mask"] & seen[None, :, None]).item() * len(bt["y"])
        return tot / len(val_t)

    best, best_state = val_loss(), copy.deepcopy(model.state_dict())
    for step in range(1, steps + 1):
        model.train()
        bt = td.batch(torch.as_tensor(rng.choice(pool, bs), device=dev))
        loss = sm.poisson_nll(model(bt, td.static, A_train, node_mask), bt["y"], bt["mask"] & seen[None, :, None])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == steps:
            v = val_loss()
            if v < best:
                best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), A_full


def bias_by_subset(d: ek.CityData, y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> dict:
    """Sum(prediction) / Sum(observed) per channel and station subset: the demand-scale error (1.0 = unbiased)."""
    ok = mask & np.isfinite(p).all(axis=2)
    ns, out = ek.node_subsets(d), {}
    for c, cname in enumerate(ek.CHANNELS):
        for sname in ("all", "seen", "holdout"):
            m = ok & ns[sname][None, :]
            sy = float(y[:, :, c][m].sum())
            out[(cname, sname)] = float(p[:, :, c][m].sum() / sy) if sy > 0 else float("nan")
    return out


def eval_test_rows(d: ek.CityData, preds: dict[int, np.ndarray], model_name: str, extra: dict) -> list[dict]:
    rows = []
    for h, p in preds.items():
        a, b = ek.target_range(d, "test", h)
        y, mask = d.counts[a:b], ek.valid_cells(d, a, b)
        bias = bias_by_subset(d, y, p, mask)
        for r in ek.metric_rows(d, model_name, "test", h, a, y, p, mask):
            if r["time_slice"] == "all":
                rows.append({**r, **extra, "bias": bias.get((r["channel"], r["node_subset"]), float("nan"))})
    return rows


def scale_preds(preds: dict[int, np.ndarray], scale: np.ndarray) -> dict[int, np.ndarray]:
    return {h: (p * scale[None, None, :]).astype(np.float32) for h, p in preds.items()}


# ---------- city descriptors ----------
def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits between two non-negative vectors (normalised internally); in [0, 1]."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(b > 0, b, 1)), 0.0)))  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def hourly_profiles(d: ek.CityData) -> tuple[np.ndarray, np.ndarray]:
    """Mean outflow per hour of day over valid training cells of non-held-out stations: (weekday, weekend)."""
    he = d.train_end
    idx = np.arange(he)
    m = ek.valid_cells(d, 0, he) & ~d.holdout[None, :]
    per_t = (d.counts[:he, :, 0] * m).sum(1) / np.maximum(m.sum(1), 1)
    hod, wk = ek.hour_of_day(d, idx), ek.day_of_week(d, idx) < 5
    prof = lambda sel: np.array([per_t[sel & (hod == k)].mean() for k in range(24)])  # noqa: E731
    return prof(wk), prof(~wk)