"""Stage 4 tests (CPU, synthetic): batch construction, leakage, holdout isolation, alignment, training smoke test."""
from __future__ import annotations

import dataclasses
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import evalkit as ek  # noqa: E402
from common import stmodel as sm  # noqa: E402

TN = ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "wind_speed_10m", "cloud_cover",
      "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday", "is_weekend"]
CPU = torch.device("cpu")


def _data(T=24 * 60, N=10, seed=0) -> ek.CityData:
    rng = np.random.default_rng(seed)
    pattern = rng.uniform(0, 4, size=(168, N, 2)).astype(np.float32)
    counts = rng.poisson(pattern[np.arange(T) % 168]).astype(np.float32)
    hold = np.zeros(N, bool)
    hold[-3:] = True
    return ek.CityData("syn", counts, np.ones((T, N), bool), np.ones(T, bool), rng.normal(size=(T, 12)).astype(np.float32),
                       rng.normal(size=(N, 4)).astype(np.float32), hold, 24 * 40, 24 * 50, datetime(2024, 1, 1),
                       [str(i) for i in range(N)], ["a", "b", "c", "d"], TN)


def _norm(d):
    return {"temporal_mean": [0.0] * 12, "temporal_std": [1.0] * 12,
            "static_mean": {c: 0.0 for c in d.static_names}, "static_std": {c: 1.0 for c in d.static_names}}


def _adj(N, seed=0):
    rng = np.random.default_rng(seed)
    A = (rng.random((N, N)) < 0.4).astype(np.float32)
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0)
    return A


def test_batch_has_no_lookahead_in_inputs():
    d = _data()
    t = torch.tensor([300, 500])
    b1 = sm.TensorData(d, CPU, _norm(d)).batch(t)
    d2 = dataclasses.replace(d, counts=d.counts.copy())
    d2.counts[501:] = 555.0
    b2 = sm.TensorData(d2, CPU, _norm(d2)).batch(t)
    for k in ("x", "weekly", "cov_hist"):
        assert torch.allclose(b1[k], b2[k]), k
    assert not torch.allclose(b1["y"], b2["y"])  # targets do change (sanity check of the test itself)
    assert b1["x"].shape == (2, d.N, sm.L_HIST, 2) and b1["y"].shape == (2, d.N, sm.H_OUT, 2) and b1["mask"].shape == (2, d.N, sm.H_OUT)


@pytest.mark.parametrize("graph", list(sm.GRAPHS))
def test_forward_shapes_and_positive_rates(graph):
    d = _data()
    td = sm.TensorData(d, CPU, _norm(d))
    A = sm.row_norm(torch.as_tensor(_adj(d.N))) if graph not in ("none", "adaptive") else None
    model = sm.STNet(4, 12, graph, True, d=16)
    out = model(td.batch(torch.tensor([300, 400, 500])), td.static, A, None)
    assert out.shape == (3, d.N, sm.H_OUT, 2) and bool((out > 0).all())


def test_adaptive_requires_geo_features():
    with pytest.raises(ValueError):
        sm.STNet(4, 12, "adaptive", False)


@pytest.mark.parametrize("graph", ["distance", "adaptive"])
def test_heldout_stations_are_isolated_in_training_but_not_in_evaluation(graph):
    d = _data()
    td = sm.TensorData(d, CPU, _norm(d))
    torch.manual_seed(0)
    model = sm.STNet(4, 12, graph, True, d=16).eval()
    seen = td.seen
    A_raw = torch.as_tensor(_adj(d.N))
    A_full = sm.row_norm(A_raw)
    A_train = sm.row_norm(A_raw * seen[:, None].float() * seen[None, :].float())
    b = td.batch(torch.tensor([300, 450]))
    b2 = {k: v.clone() for k, v in b.items()}
    b2["x"][:, ~seen] += 3.0  # change only the held-out stations' history
    nm = seen if graph == "adaptive" else None
    with torch.no_grad():
        tr1, tr2 = model(b, td.static, A_train, nm), model(b2, td.static, A_train, nm)
        ev1, ev2 = model(b, td.static, A_full, None), model(b2, td.static, A_full, None)
    assert torch.allclose(tr1[:, seen], tr2[:, seen], atol=1e-6)      # training graph: no information flows from held-out nodes
    assert not torch.allclose(ev1[:, seen], ev2[:, seen], atol=1e-6)  # evaluation graph: they are ordinary neighbours


def test_poisson_nll_masked_matches_manual():
    rate = torch.tensor([[[[2.0, 1.0]]], [[[3.0, 4.0]]]])      # (B=2,N=1,H=1,2)
    y = torch.tensor([[[[1.0, 0.0]]], [[[5.0, 2.0]]]])
    mask = torch.tensor([[[True]], [[False]]])
    got = sm.poisson_nll(rate, y, mask).item()
    manual = ((2 - 1 * np.log(2)) + (1 - 0)) / 2
    assert abs(got - manual) < 1e-6


def test_predict_split_alignment_with_oracle():
    d = _data()
    td = sm.TensorData(d, CPU, _norm(d))
    for split in ("val", "test"):
        preds = sm.predict_split(td, lambda b: b["y"], split, bs=17)
        for h, p in preds.items():
            a, b = ek.target_range(d, split, h)
            assert p.shape == (b - a, d.N, 2) and np.allclose(p, d.counts[a:b]), f"misaligned at h={h}, split={split}"


def test_training_smoke_and_evaluation_rows():
    d = _data()
    td = sm.TensorData(d, CPU, _norm(d))
    A = _adj(d.N)
    model, A_full, info = sm.train_model(td, "distance", True, 0, A, epochs=3, steps=40, bs=4, hidden=16, log=lambda *_: None)
    assert info["best_val"] < info["initial_val"]
    fwd = lambda b: model(b, td.static, A_full, None)  # noqa: E731
    preds = sm.predict_split(td, fwd, "test")
    a, b = ek.target_range(d, "test", 1)
    rows = ek.metric_rows(d, "m", "test", 1, a, d.counts[a:b], preds[1], ek.valid_cells(d, a, b))
    r = next(x for x in rows if x["channel"] == "out" and x["time_slice"] == "all" and x["node_subset"] == "holdout")
    assert np.isfinite(r["mae"]) and r["n_cells"] > 0