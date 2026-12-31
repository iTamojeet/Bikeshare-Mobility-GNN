"""Stage 6 tests (CPU, synthetic): calibration, leak-free fine-tuning, end-to-end transfer run, descriptors."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as cfg  # noqa: E402
from common import evalkit as ek  # noqa: E402
from common import stmodel as sm  # noqa: E402
from common import transfer as tr  # noqa: E402

TN = ["temperature_2m", "relative_humidity_2m", "precipitation", "snowfall", "wind_speed_10m", "cloud_cover",
      "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_holiday", "is_weekend"]
SN = ["s0", "s1", "s2", "s3"]
CPU = torch.device("cpu")
T, TRAIN_END, VAL_END = 24 * 120, 24 * 80, 24 * 100


def _script(folder, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / folder / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _write_city(proc: Path, name: str, N: int, scale: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    d = proc / name
    d.mkdir(parents=True, exist_ok=True)
    pat = rng.uniform(0, 3, (168, N, 2)) * scale
    np.save(d / "counts.npy", rng.poisson(pat[np.arange(T) % 168]).astype(np.uint16))
    np.save(d / "open_mask.npy", np.ones((T, N), bool))
    np.save(d / "time_valid.npy", np.ones(T, bool))
    np.save(d / "temporal.npy", rng.normal(size=(T, 12)).astype(np.float32))
    hold = np.zeros(N, bool)
    hold[-max(2, N // 5):] = True
    tbl = {"node_idx": np.arange(N), "station_id": [f"{name}{i}" for i in range(N)], "spatial_holdout": hold,
           "x_m": rng.uniform(0, 4000, N), "y_m": rng.uniform(0, 4000, N)}
    for c in SN:
        tbl[c] = rng.normal(size=N)
    pl.DataFrame(tbl).write_parquet(d / "stations.parquet")
    (d / "meta.json").write_text(json.dumps({"train_end_idx": TRAIN_END, "val_end_idx": VAL_END, "start": "2024-01-01 00:00:00",
                                             "static_features": SN, "temporal_features": TN}))
    (d / "norm.json").write_text(json.dumps({"temporal_mean": [0.0] * 12, "temporal_std": [1.0] * 12,
                                             "static_mean": {c: 0.0 for c in SN}, "static_std": {c: 1.0 for c in SN}}))
    A = rng.random((N, N)) < 0.3
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, False)
    s, t = np.nonzero(A)
    for g in ("distance", "knn"):
        np.savez(d / f"graph_{g}.npz", src=s, dst=t, weight=np.ones(len(s), np.float32), n=N)


@pytest.fixture()
def proj(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(cfg, "ROOT", tmp_path)
    return tmp_path


def _td(city, source="src", mode="target"):
    d = ek.load_city(city)
    return d, sm.TensorData(d, CPU, tr.norm_for(city, source, mode))


def test_js_divergence():
    p = np.array([1.0, 2, 3, 4])
    assert tr.js_divergence(p, p) < 1e-12
    assert abs(tr.js_divergence(np.array([1.0, 0]), np.array([0, 1.0])) - 1.0) < 1e-9
    q = np.array([4.0, 3, 2, 1])
    assert abs(tr.js_divergence(p, q) - tr.js_divergence(q, p)) < 1e-12 and 0 < tr.js_divergence(p, q) < 1


def test_calibration_scale_recovers_factor_and_ignores_heldout(proj):
    _write_city(cfg.PROCESSED, "tgt", 12, 1.0, 1)
    d, td = _td("tgt")

    def fwd(b):  # off by a factor of 3 on seen stations, wildly off on held-out stations
        out = b["y"] / 3.0
        out[:, ~td.seen] = b["y"][:, ~td.seen] * 100.0
        return out

    scale = tr.calibration_scale(td, fwd)
    assert np.allclose(scale, 3.0, rtol=1e-3)


@pytest.mark.parametrize("mode", ["recent", "spread"])
def test_finetune_is_leak_free(proj, mode):
    _write_city(cfg.PROCESSED, "tgt", 12, 1.0, 1)
    d1, td1 = _td("tgt")
    torch.manual_seed(0)
    base = sm.STNet(4, 12, "distance", True, d=16)
    A = sm.load_graph_dense("tgt", "distance", d1.N)
    m1, _ = tr.finetune(base, td1, "distance", A, days=7, steps=20, seed=3, eval_every=10, mode=mode)
    # corrupt everything the fine-tuning must not see: the test period and the held-out stations
    d2 = copy.copy(d1)
    d2.counts = d1.counts.copy()
    d2.counts[VAL_END:] = 500.0
    d2.counts[:, d1.holdout] = 500.0
    td2 = sm.TensorData(d2, CPU, tr.norm_for("tgt", "src", "target"))
    m2, _ = tr.finetune(base, td2, "distance", A, days=7, steps=20, seed=3, eval_every=10, mode=mode)
    for (k, v1), (_, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.allclose(v1, v2), k


def test_finetune_modes_differ_and_reject_unknown(proj):
    _write_city(cfg.PROCESSED, "tgt", 12, 1.0, 1)
    d, td = _td("tgt")
    base = sm.STNet(4, 12, "none", True, d=16)
    m_recent, _ = tr.finetune(base, td, "none", None, days=7, steps=20, seed=3, eval_every=10, mode="recent")
    m_spread, _ = tr.finetune(base, td, "none", None, days=7, steps=20, seed=3, eval_every=10, mode="spread")
    assert any(not torch.allclose(a, b) for a, b in zip(m_recent.state_dict().values(), m_spread.state_dict().values()))
    with pytest.raises(ValueError):
        tr.finetune(base, td, "none", None, days=7, steps=1, mode="bogus")


def test_transfer_pipeline_end_to_end(proj):
    _write_city(cfg.PROCESSED, "src", 16, 1.0, 1)
    _write_city(cfg.PROCESSED, "tgt", 12, 3.0, 2)  # three times the demand
    d, td = _td("src", "src", "source")
    model, _, _ = sm.train_model(td, "distance", True, 0, sm.load_graph_dense("src", "distance", d.N), epochs=2, steps=25, bs=4,
                                 hidden=16, log=lambda *_: None)
    (proj / "checkpoints").mkdir()
    torch.save({"state": model.state_dict(), "graph": "distance", "geo": "on", "seed": 0, "hidden": 16, "n_static": 4, "n_cov": 12},
               proj / "checkpoints" / "src_distance_on_s0.pt")
    mod = _script("06_domain_gap", "01_transfer")
    sys.argv = ["x", "--source", "src", "--targets", "tgt", "--ft-days", "7", "--ft-steps", "15", "--device", "cpu"]
    assert mod.main() == 0
    df = pl.read_csv(proj / "results" / "stage6" / "transfer_src_to_tgt.csv")
    assert set(df["experiment"]) == {"E0_zero_shot", "E1_target_norm", "E2_calibrated", "E3_finetune_7d_recent", "E3_finetune_7d_spread"}
    one = df.filter((pl.col("channel") == "out") & (pl.col("node_subset") == "all") & (pl.col("horizon") == 1))
    bias = dict(zip(one["experiment"], one["bias"]))
    assert abs(bias["E2_calibrated"] - 1) < abs(bias["E1_target_norm"] - 1)   # calibration fixes the demand-scale error
    assert bias["E1_target_norm"] < 0.8                                      # a model trained at 1x under-predicts a 3x city
    assert np.isfinite(one["mae"].to_numpy()).all()
    # the report, matrix and descriptors run on the same files
    rep = _script("06_domain_gap", "03_report")
    sys.argv = ["x", "--source", "src", "--targets", "tgt", "--variant", "distance_on"]
    assert rep.main() == 0
    mat = _script("06_domain_gap", "04_matrix")
    sys.argv = ["x", "--variant", "distance_on"]
    assert mat.main() == 0
    assert list((proj / "results" / "stage6").glob("transfer_matrix_distance_on_E0_zero_shot_h1.csv"))
    desc = _script("06_domain_gap", "02_city_descriptors")
    sys.argv = ["x", "--cities", "src,tgt", "--reference", "src"]
    assert desc.main() == 0
    dd = pl.read_csv(proj / "results" / "stage6" / "city_descriptors.csv")
    assert dd.filter(pl.col("city") == "src")["js_weekday_profile_vs_ref"][0] < 1e-9
    assert dd.filter(pl.col("city") == "tgt")["mean_outflow_per_station_hour"][0] > 2 * dd.filter(pl.col("city") == "src")["mean_outflow_per_station_hour"][0]