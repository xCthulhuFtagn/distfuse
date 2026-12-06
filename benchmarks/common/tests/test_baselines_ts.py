"""Deterministic unit tests for ``benchmarks.common.baselines_ts``."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from benchmarks.common.baselines_ts import (
    TS_BASELINE_METHODS,
    BaselineResult,
    _fastpam1_kmedoids,
    _resolve_k_grid,
    _select_by_silhouette,
    abstain_by_confidence,
    run_method,
)


def _make_synthetic_panel(
    n_per_cluster: int = 10,
    length: int = 40,
    n_channels: int = 1,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 3 well-separated synthetic time-series clusters (1D or 3D)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, length)
    templates = [
        np.sin(t),
        np.sign(np.sin(2.0 * t)),
        np.linspace(-1.5, 1.5, length) + 0.4 * np.cos(3.0 * t),
    ]
    xs = []
    ys = []
    for c_idx, base in enumerate(templates):
        for _ in range(n_per_cluster):
            channels = []
            for d in range(n_channels):
                phase = 0.35 * d
                pattern = np.roll(base, int(round(phase * 3))) * (1.0 + 0.25 * d)
                channels.append(pattern + 0.08 * rng.standard_normal(length))
            xs.append(np.stack(channels, axis=1))
            ys.append(c_idx)
    X = np.stack(xs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


@pytest.mark.parametrize("method_id", TS_BASELINE_METHODS)
@pytest.mark.parametrize("n_channels", [1, 3])
def test_oracle_and_unknown_k_all_methods(method_id: str, n_channels: int) -> None:
    X, y = _make_synthetic_panel(n_per_cluster=8, length=36, n_channels=n_channels, seed=11)
    n_samples = X.shape[0]

    res_oracle = run_method(method_id, X, k=3, seed=42)
    assert isinstance(res_oracle, BaselineResult)
    assert res_oracle.labels.dtype == np.int64
    assert res_oracle.labels.shape == (n_samples,)
    assert res_oracle.runtime_sec >= 0.0
    assert res_oracle.meta["method_id"] == method_id
    assert res_oracle.meta["mode"] == "oracle_k"
    assert res_oracle.meta["k_selected"] == 3
    conf_oracle = res_oracle.meta["confidence_scores"]
    assert conf_oracle.shape == (n_samples,)
    assert conf_oracle.dtype == np.float64
    assert np.isfinite(conf_oracle).all()
    assert adjusted_rand_score(y, res_oracle.labels) > 0.7

    res_unknown = run_method(method_id, X, k=None, seed=42, k_grid=(2, 3, 4))
    assert res_unknown.labels.dtype == np.int64
    assert res_unknown.labels.shape == (n_samples,)
    assert res_unknown.meta["mode"] == "unknown_k"
    assert res_unknown.meta["k_selected"] in (2, 3, 4)
    assert res_unknown.meta["silhouette_scores"] is not None
    assert set(res_unknown.meta["silhouette_scores"].keys()) == {2, 3, 4}
    conf_unknown = res_unknown.meta["confidence_scores"]
    assert conf_unknown.shape == (n_samples,)
    assert np.isfinite(conf_unknown).all()


@pytest.mark.parametrize("method_id", TS_BASELINE_METHODS)
def test_seed_determinism(method_id: str) -> None:
    X, _ = _make_synthetic_panel(n_per_cluster=6, length=36, n_channels=2, seed=19)
    r1 = run_method(method_id, X, k=3, seed=123)
    r2 = run_method(method_id, X, k=3, seed=123)
    assert np.array_equal(r1.labels, r2.labels)
    assert np.allclose(r1.meta["confidence_scores"], r2.meta["confidence_scores"])


def test_2d_input_reshaping_and_float32() -> None:
    X3, y = _make_synthetic_panel(n_per_cluster=7, length=36, n_channels=1, seed=5)
    X2 = X3[:, :, 0]
    r2 = run_method("kmeans_znorm", X2, k=3, seed=0)
    r3 = run_method("kmeans_znorm", X3, k=3, seed=0)
    assert np.array_equal(r2.labels, r3.labels)
    assert r2.meta["n_channels"] == 1
    assert adjusted_rand_score(y, r2.labels) > 0.8


def test_abstain_by_confidence_and_wiring() -> None:
    labels = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0], dtype=np.int64)
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 1.0], dtype=np.float64)

    out_none = abstain_by_confidence(labels, scores, None)
    assert out_none.dtype == np.int64
    assert np.array_equal(out_none, labels)
    assert out_none is not labels

    out_20 = abstain_by_confidence(labels, scores, 0.2)
    assert out_20.dtype == np.int64
    assert int((out_20 == -2).sum()) == 2
    assert set(np.where(out_20 == -2)[0]) == {0, 2}

    X, _ = _make_synthetic_panel(n_per_cluster=8, length=36, n_channels=1, seed=23)
    res = run_method("kmedoids_dtw", X, k=3, seed=0, abstain_quantile=0.25)
    assert res.labels.dtype == np.int64
    assert int((res.labels == -2).sum()) == int(np.floor(0.25 * len(X)))
    assert np.all(np.isin(res.labels, [-2, 0, 1, 2]))


def test_kmedoids_precomputes_distance_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import benchmarks.common.baselines_ts as mod

    calls = {"dtw": 0}
    orig = mod.dtw_pairwise_distance

    def counted_dtw(*args, **kwargs):
        calls["dtw"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(mod, "dtw_pairwise_distance", counted_dtw)
    X, _ = _make_synthetic_panel(n_per_cluster=6, length=36, n_channels=1, seed=31)
    res = mod.run_method("kmedoids_dtw", X, k=None, seed=0, k_grid=(2, 3, 4))
    assert calls["dtw"] == 1
    assert res.meta["k_selected"] in (2, 3, 4)


def test_timeout_and_validation() -> None:
    X, _ = _make_synthetic_panel(n_per_cluster=6, length=36, n_channels=1, seed=37)
    with pytest.raises(TimeoutError):
        run_method("kmedoids_msm", X, k=None, k_grid=(2, 3, 4), timeout_sec=1e-9)
    with pytest.raises(TimeoutError):
        run_method("kmeans_znorm", X, k=3, timeout_sec=-1.0)
    with pytest.raises(ValueError):
        run_method("unknown_algo", X, k=3)
    with pytest.raises(ValueError):
        abstain_by_confidence(np.array([0, 1]), np.array([0.1, 0.2]), 1.5)


def test_default_k_grid_and_tie_break_smaller_k() -> None:
    assert _resolve_k_grid(25, None) == [2, 3, 4, 5]
    assert _resolve_k_grid(200, None) == list(range(2, 31))
    assert _resolve_k_grid(8, None) == [2]
    assert _resolve_k_grid(200, None, method_id="kshape") == [2, 3, 5, 8, 12, 18, 25, 30]
    assert _resolve_k_grid(200, None, method_id="kasba") == [2, 3, 5, 8, 12, 18, 25, 30]
    assert _resolve_k_grid(25, None, method_id="kshape") == [2, 3, 5]

    # Exact silhouette tie between k=2, k=3, k=4 must pick smaller k=2.
    k_sel, labels, _, scores = _select_by_silhouette(
        [2, 3, 4],
        lambda kv: (np.arange(10, dtype=np.int64) % kv, np.zeros(10, dtype=np.float64)),
        lambda _lbls: 0.5,
        10,
        deadline=None,
    )
    assert k_sel == 2
    assert scores == {2: 0.5, 3: 0.5, 4: 0.5}
    assert len(np.unique(labels)) == 2


def test_fastpam1_matches_aeon_pam_inertia() -> None:
    from aeon.clustering import TimeSeriesKMedoids
    from aeon.distances import dtw_pairwise_distance

    X, _ = _make_synthetic_panel(n_per_cluster=5, length=36, n_channels=1, seed=41)
    X_ndt = np.transpose(X.astype(np.float64), (0, 2, 1))
    D = dtw_pairwise_distance(X_ndt, n_jobs=1)

    labels_fast, meds_fast = _fastpam1_kmedoids(D, k=3, seed=0, n_init=10)
    inertia_fast = float(D[np.arange(len(X)), meds_fast[labels_fast]].sum())

    km = TimeSeriesKMedoids(
        n_clusters=3, init="random", distance="dtw", method="pam", n_init=10, random_state=0
    ).fit(X_ndt)
    assert inertia_fast <= km.inertia_ + 1e-6
