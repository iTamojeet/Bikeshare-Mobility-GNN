"""Stage 4: inductive spatio-temporal forecaster (shared-weight GRU + optional graph mixing), pure PyTorch.

One architecture, seven variants: graph in {none, distance, knn, flow, functional, composite, adaptive}, geo features on/off.
`none` is the shared GRU baseline (identical network without spatial mixing). `adaptive` learns the adjacency from
geographic features (so it also applies to stations and cities never seen in training). No station-ID embeddings anywhere.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as cfg
from common import evalkit as ek

L_HIST, H_OUT = 24, 24
GRAPHS = ("none", "distance", "knn", "flow", "functional", "composite", "adaptive")


def pick_device(arg: str | None = None) -> torch.device:
    if arg:
        return torch.device(arg)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def row_norm(A: torch.Tensor) -> torch.Tensor:
    return A / A.sum(1, keepdim=True).clamp_min(1e-9)


def load_graph_dense(city: str, name: str, n: int) -> np.ndarray:
    g = np.load(cfg.PROCESSED / city / f"graph_{name}.npz")
    assert int(g["n"]) == n, f"graph_{name} has {int(g['n'])} nodes, dataset has {n}"
    A = np.zeros((n, n), dtype=np.float32)
    A[g["src"], g["dst"]] = g["weight"]
    return A


class GraphMix(nn.Module):
    """Residual graph layer: h' = LayerNorm(h + ReLU(W_self h + W_nb (A h)))."""

    def __init__(self, d: int):
        super().__init__()
        self.self_lin, self.nb_lin, self.norm = nn.Linear(d, d), nn.Linear(d, d, bias=False), nn.LayerNorm(d)

    def forward(self, h: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        nb = torch.einsum("ij,bjd->bid", A, h)
        return self.norm(h + F.relu(self.self_lin(h) + self.nb_lin(nb)))


class STNet(nn.Module):
    def __init__(self, n_static: int, n_cov: int, graph: str = "none", use_static: bool = True, d: int = 48,
                 n_layers: int = 2, emb: int = 16):
        super().__init__()
        if graph not in GRAPHS:
            raise ValueError(f"unknown graph {graph}")
        if graph == "adaptive" and not use_static:
            raise ValueError("adaptive graph is learned from geographic features; it needs use_static=True")
        self.graph, self.use_static, self.d = graph, use_static, d
        self.inp, self.gru = nn.Linear(2 + n_cov, d), nn.GRU(d, d, batch_first=True)
        self.layers = nn.ModuleList([GraphMix(d) for _ in range(n_layers)]) if graph != "none" else nn.ModuleList()
        if use_static:
            self.static_enc = nn.Sequential(nn.Linear(n_static, d), nn.ReLU())
        if graph == "adaptive":
            self.node_emb = nn.Sequential(nn.Linear(n_static, 32), nn.ReLU(), nn.Linear(32, emb))
        din = d + (d if use_static else 0) + H_OUT * (n_cov + 2)
        self.dec = nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Linear(256, H_OUT * 2))

    def adaptive_A(self, static: torch.Tensor, node_mask: torch.Tensor | None) -> torch.Tensor:
        e = self.node_emb(static)
        logits = F.relu(e @ e.T)
        if node_mask is not None:
            logits = logits.masked_fill(~node_mask[None, :], -1e9)
        A = torch.softmax(logits, dim=1)
        return A * node_mask[:, None].to(A.dtype) if node_mask is not None else A

    def forward(self, batch: dict, static: torch.Tensor, A: torch.Tensor | None = None,
                node_mask: torch.Tensor | None = None) -> torch.Tensor:
        x, ch, cf, wk = batch["x"], batch["cov_hist"], batch["cov_fut"], batch["weekly"]
        B, N, L, _ = x.shape
        z = F.relu(self.inp(torch.cat([x, ch[:, None].expand(B, N, L, -1)], dim=-1))).reshape(B * N, L, self.d)
        h = self.gru(z)[1][0].reshape(B, N, self.d)
        if self.graph != "none":
            if self.graph == "adaptive":
                A = self.adaptive_A(static, node_mask)
            for layer in self.layers:
                h = layer(h, A)
        feats = [h]
        if self.use_static:
            feats.append(self.static_enc(static)[None].expand(B, -1, -1))
        feats += [cf.reshape(B, 1, -1).expand(B, N, -1), wk.reshape(B, N, -1)]
        out = self.dec(torch.cat(feats, dim=-1)).reshape(B, N, H_OUT, 2)
        return F.softplus(out) + 1e-4  # Poisson rate


class TensorData:
    """Whole city on the device; builds batches of forecast origins. History and weekly-lag inputs are <= origin."""

    def __init__(self, d: ek.CityData, device: torch.device, norm: dict):
        self.d, self.device = d, device
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=device)  # noqa: E731
        self.counts = t(d.counts)
        self.logc = torch.log1p(self.counts)
        self.cov = t(((d.temporal - np.array(norm["temporal_mean"], np.float32)) / np.array(norm["temporal_std"], np.float32)).astype(np.float32))
        sm = np.array([norm["static_mean"][c] for c in d.static_names], np.float32)
        ss = np.array([norm["static_std"][c] for c in d.static_names], np.float32)
        self.static = t(((d.static - sm) / ss).astype(np.float32))
        self.valid = t(d.open_mask & d.time_valid[:, None])
        self.seen = t(~d.holdout)
        self.ar_hist = torch.arange(-L_HIST + 1, 1, device=device)
        self.ar_fut = torch.arange(1, H_OUT + 1, device=device)

    def batch(self, t: torch.Tensor) -> dict:
        ih = t[:, None] + self.ar_hist
        iff = (t[:, None] + self.ar_fut).clamp(max=self.d.T - 1)  # only the last few evaluation origins are clamped
        return {"x": self.logc[ih].permute(0, 2, 1, 3), "cov_hist": self.cov[ih], "cov_fut": self.cov[iff],
                "weekly": self.logc[iff - ek.LOOKBACK].permute(0, 2, 1, 3),
                "y": self.counts[iff].permute(0, 2, 1, 3), "mask": self.valid[iff].permute(0, 2, 1)}


def poisson_nll(rate: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean Poisson negative log-likelihood (up to a constant) over masked (B,N,H) cells, both channels."""
    m = mask[..., None].to(rate.dtype)
    return ((rate - y * torch.log(rate)) * m).sum() / (m.sum() * rate.shape[-1]).clamp_min(1.0)


@torch.no_grad()
def predict_split(td: TensorData, forward_fn, split: str, horizons=ek.HORIZONS, bs: int = 24) -> dict[int, np.ndarray]:
    """For each horizon h: array (b-a, N, 2) of predictions for target hours [a, b), made from origin (target - h)."""
    a, b = ek.target_range(td.d, split, 1)
    preds = {h: np.zeros((b - a, td.d.N, 2), np.float32) for h in horizons}
    origins = np.arange(a - H_OUT, b - 1)
    for s in range(0, len(origins), bs):
        t = origins[s:s + bs]
        out = forward_fn(td.batch(torch.as_tensor(t, device=td.device))).float().cpu().numpy()
        for h in horizons:
            tt = t + h
            sel = (tt >= a) & (tt < b)
            if sel.any():
                preds[h][tt[sel] - a] = out[sel, :, h - 1, :]
    return preds


def train_model(td: TensorData, graph: str, use_static: bool, seed: int, A_raw: np.ndarray | None, epochs: int = 8,
                steps: int = 300, bs: int = 8, hidden: int = 48, lr: float = 2e-3, patience: int = 2, log=print):
    d, dev = td.d, td.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = STNet(d.static.shape[1], d.temporal.shape[1], graph, use_static, hidden).to(dev)
    seen = td.seen
    A_full = A_train = None
    if graph not in ("none", "adaptive"):
        A = torch.as_tensor(A_raw, device=dev)
        A_full = row_norm(A)
        A_train = row_norm(A * seen[:, None].float() * seen[None, :].float())  # held-out stations are not in the training graph
    node_mask_train = seen if graph == "adaptive" else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    lo, hi = ek.LOOKBACK, d.train_end - H_OUT
    v_lo, v_hi = d.train_end - 1, d.val_end - H_OUT
    val_t = torch.as_tensor(np.random.default_rng(0).integers(v_lo, v_hi, 96), device=dev)
    best, best_state, bad, hist = float("inf"), None, 0, []

    def val_loss() -> float:
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for s in range(0, len(val_t), 16):
                bt = td.batch(val_t[s:s + 16])
                tot += poisson_nll(model(bt, td.static, A_full, None), bt["y"], bt["mask"] & seen[None, :, None]).item() * len(bt["y"])
        return tot / len(val_t)

    v0 = val_loss()
    log(f"    initial val NLL {v0:.4f}")
    for ep in range(epochs):
        model.train()
        t0, run = time.time(), 0.0
        for _ in range(steps):
            bt = td.batch(torch.as_tensor(rng.integers(lo, hi, bs), device=dev))
            rate = model(bt, td.static, A_train, node_mask_train)
            loss = poisson_nll(rate, bt["y"], bt["mask"] & seen[None, :, None])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
        v = val_loss()
        hist.append({"epoch": ep + 1, "train": run / steps, "val": v})
        log(f"    epoch {ep + 1}/{epochs}: train NLL {run / steps:.4f}  val NLL {v:.4f}  ({time.time() - t0:.0f}s)")
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                log("    early stop")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, A_full, {"initial_val": v0, "best_val": best, "history": hist}