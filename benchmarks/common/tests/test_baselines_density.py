"""Unit tests for benchmarks.common.baselines_density."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from benchmarks.common.baselines_density import (
    DENSITY_METHODS,
    BaselineResult,
    run_method,
    snf_fuse,
)


def _make_panel(
    *,
    n_per_class: int = 20,
    length: int = 64,
    n_channels: int = 1,
    n_bg: int = 0,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic 1D or multi-channel panel with 3 well-separated signal classes."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 6.0 * np.pi, length)
    classes = []
    labels = []
    for c in range(3):
        block = np.empty((n_per_class, length, n_channels), dtype=np.float32)
        for d in range(n_channels):
            freq = (c + 1) * (1.0 + 0.35 * d)
            phase = 0.7 * d + 0.5 * c
            base = np.sin(freq * t + phase) + 0.3 * np.cos(0.5 * (c + 1) * t)
            block[:, :, d] = base[None, :] + rng.normal(0.0, 0.12, size=(n_per_class, length))
        classes.append(block)
        labels.append(np.full(n_per_class, c, dtype=np.int64))

    if n_bg > 0:
        bg = np.empty((n_bg, length, n_channels), dtype=np.float32)
        for i in range(n_bg):
            for d in range(n_channels):
                slope = rng.uniform(-1.5, 1.5)
                freq = rng.uniform(0.5, 8.0)
                bg[i, :, d] = slope * np.linspace(-1.0, 1.0, length) + 0.8 * np.sin(
                    freq * t + rng.uniform(0.0, 2.0 * np.pi)
                ) + rng.normal(0.0, 0.5, size=length)
        classes.append(bg)
        labels.append(np.full(n_bg, -1, dtype=np.int64))

    X = np.concatenate(classes, axis=0)
    y = np.concatenate(labels, axis=0)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


@pytest.mark.parametrize("method_id", DENSITY_METHODS)
@pytest.mark.parametrize("n_channels,n_bg", [(1, 0), (1, 15), (4, 0), (4, 15)])
def test_methods_1d_and_4d_both_noise_modes(method_id: str, n_channels: int, n_bg: int) -> None:
    X, y = _make_panel(n_per_class=20, length=64, n_channels=n_channels, n_bg=n_bg, seed=100 + n_channels + n_bg)
    # Also verify 2D (N, T) input handling on 1D panels
    X_in = X[:, :, 0] if (n_channels == 1 and n_bg == 0) else X

    res_bg = run_method(method_id, X_in, noise_mode="background", seed=7)
    res_assign = run_method(method_id, X_in, noise_mode="assign", seed=7)

    for noise_mode, res in (("background", res_bg), ("assign", res_assign)):
        assert isinstance(res, BaselineResult)
        assert res.labels.shape == (len(X),)
        assert res.labels.dtype == np.int64
        assert res.runtime_sec >= 0.0
        assert res.meta["method_id"] == method_id
        assert res.meta["mode"] == "unknown_k"
        assert res.meta["noise_mode"] == noise_mode
        assert res.meta["n_clusters"] == int(np.unique(res.labels[res.labels >= 0]).size)
        conf = res.meta["confidence_scores"]
        assert isinstance(conf, np.ndarray)
        assert conf.shape == (len(X),)
        assert conf.dtype == np.float64
        assert np.isfinite(conf).all()

    assert not np.any(res_assign.labels < 0), f"{method_id} assign mode left negative labels"
    if n_bg == 0:
        assert adjusted_rand_score(y, res_assign.labels) > 0.70


@pytest.mark.parametrize("method_id", DENSITY_METHODS)
def test_determinism(method_id: str) -> None:
    X, _ = _make_panel(n_per_class=16, length=64, n_channels=2, n_bg=10, seed=77)
    r1 = run_method(method_id, X, noise_mode="background", seed=42)
    r2 = run_method(method_id, X, noise_mode="background", seed=42)
    np.testing.assert_array_equal(r1.labels, r2.labels)
    np.testing.assert_allclose(r1.meta["confidence_scores"], r2.meta["confidence_scores"])


@pytest.mark.parametrize("method_id", ("catch22_plscan", "scattering_plscan", "snf_cluster"))
@pytest.mark.parametrize("pm", ("distance", "size"))
def test_plscan_persistence_measures(method_id: str, pm: str) -> None:
    X, _ = _make_panel(n_per_class=18, length=64, n_channels=2, n_bg=10, seed=55)
    res = run_method(method_id, X, noise_mode="background", persistence_measure=pm)
    assert res.labels.shape == (len(X),)
    assert res.meta["persistence_measure"] == pm
    assert np.isfinite(res.meta["confidence_scores"]).all()


def test_catch22_sanitizes_nan_inf_constant_channels() -> None:
    X, _ = _make_panel(n_per_class=15, length=64, n_channels=2, n_bg=0, seed=31)
    X_dirty = X.copy()
    X_dirty[0, :, 0] = 5.0          # constant channel
    X_dirty[1, 3, 1] = np.nan       # NaN in channel
    X_dirty[2, 5, 0] = np.inf       # Inf in channel

    for mid in ("catch22_hdbscan", "catch22_plscan"):
        res = run_method(mid, X_dirty, noise_mode="assign")
        assert res.labels.shape == (len(X_dirty),)
        assert not np.any(res.labels < 0)
        assert np.isfinite(res.meta["confidence_scores"]).all()


def test_zero_cluster_fallback_in_assign_mode() -> None:
    # Identical series -> 0 dense clusters; assign mode must return all 0s
    X = np.ones((24, 48, 1), dtype=np.float32)
    for mid in ("catch22_hdbscan", "catch22_plscan", "scattering_plscan", "snf_cluster"):
        res_bg = run_method(mid, X, noise_mode="background")
        res_as = run_method(mid, X, noise_mode="assign")
        assert (res_bg.labels == -1).all()
        assert (res_as.labels == 0).all()
        assert np.isfinite(res_as.meta["confidence_scores"]).all()


def test_snf_fuse_properties_and_multichannel_fusion() -> None:
    rng = np.random.default_rng(2026)
    n = 60
    y = np.repeat(np.arange(3), 20)
    # Channel 0 separates class 0 vs {1, 2}; channel 1 separates class 1 vs {0, 2}
    # Channel 2 separates class 2 vs {0, 1}; together all 3 classes are separated.
    v0 = np.where(y == 0, 0.0, 4.0) + rng.normal(0.0, 0.15, n)
    v1 = np.where(y == 1, 0.0, 4.0) + rng.normal(0.0, 0.15, n)
    v2 = np.where(y == 2, 0.0, 4.0) + rng.normal(0.0, 0.15, n)
    D0 = np.abs(v0[:, None] - v0[None, :])
    D1 = np.abs(v1[:, None] - v1[None, :])
    D2 = np.abs(v2[:, None] - v2[None, :])

    d_single = snf_fuse([D0], k=10, t=20, mu=0.5)
    assert d_single.shape == (n, n)
    assert d_single.dtype == np.float64
    np.testing.assert_allclose(d_single, d_single.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(d_single), 0.0, atol=1e-12)
    assert float(d_single.min()) >= 0.0
    assert float(d_single.max()) <= 1.0 + 1e-12

    d_fused = snf_fuse([D0, D1, D2], k=10, t=20, mu=0.5)
    assert d_fused.shape == (n, n)
    np.testing.assert_allclose(d_fused, d_fused.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(d_fused), 0.0, atol=1e-12)
    assert float(d_fused.min()) >= 0.0
    assert float(d_fused.max()) <= 1.0 + 1e-12

    # Intra-class distance must be strictly smaller than inter-class distance after fusion
    intra = [d_fused[i, j] for i in range(n) for j in range(i + 1, n) if y[i] == y[j]]
    inter = [d_fused[i, j] for i in range(n) for j in range(i + 1, n) if y[i] != y[j]]
    assert float(np.mean(intra)) < float(np.mean(inter))

    # Precomputed dist_matrices hook recovers all 3 classes via snf_cluster
    X_dummy = np.zeros((n, 40, 3), dtype=np.float32)
    res = run_method("snf_cluster", X_dummy, noise_mode="assign", dist_matrices=[D0, D1, D2], k=10)
    assert adjusted_rand_score(y, res.labels) > 0.90


def test_validation_errors() -> None:
    X = np.zeros((10, 40, 1), dtype=np.float32)
    with pytest.raises(ValueError):
        run_method("unknown_method", X)
    with pytest.raises(ValueError):
        run_method("catch22_hdbscan", X, noise_mode="invalid")
    with pytest.raises(ValueError):
        run_method("catch22_plscan", X, persistence_measure="invalid")
    with pytest.raises(ValueError):
        run_method("catch22_hdbscan", np.zeros((10,), dtype=np.float32))
    with pytest.raises(ValueError):
        snf_fuse([])
    with pytest.raises(ValueError):
        snf_fuse([np.zeros((4, 4)), np.zeros((5, 5))])
