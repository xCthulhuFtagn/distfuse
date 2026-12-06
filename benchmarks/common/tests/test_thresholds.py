"""Unit and integration tests for ``benchmarks/common/thresholds.py``."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score

from benchmarks.common.thresholds import (
    ALL_SELECTORS,
    _compute_core_and_dc,
    dbcv_score,
    disco_samples,
    disco_score,
    select_stage1_thresholds,
)


def _make_blobs_with_noise(
    noise_fraction: float,
    *,
    n_signal: int = 120,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 3 well-separated 2D Gaussian blobs plus uniform background noise."""
    rng = np.random.default_rng(seed)
    centers = np.array([[-5.0, -5.0], [5.0, -5.0], [0.0, 5.0]])
    per_blob = n_signal // len(centers)
    signal_pts = []
    signal_lbl = []
    for k, c in enumerate(centers):
        pts = rng.normal(loc=c, scale=0.35, size=(per_blob, 2))
        signal_pts.append(pts)
        signal_lbl.append(np.full(per_blob, k, dtype=np.int64))

    X_sig = np.vstack(signal_pts)
    y_sig = np.concatenate(signal_lbl)

    if noise_fraction > 0.0:
        n_noise = int(round(len(X_sig) * noise_fraction / (1.0 - noise_fraction)))
        # Sample sparse uniform background in [-120, 120]^2 well outside the blob cluster hull
        noise_pts = []
        while len(noise_pts) < n_noise:
            cand = rng.uniform(-120.0, 120.0, size=(n_noise * 2, 2))
            dists = np.linalg.norm(cand[:, None, :] - centers[None, :, :], axis=2)
            keep = cand[dists.min(axis=1) > 15.0]
            noise_pts.extend(keep.tolist())
        X_noise = np.asarray(noise_pts[:n_noise], dtype=np.float64)
        y_noise = np.full(n_noise, -1, dtype=np.int64)
        X = np.vstack([X_sig, X_noise])
        y = np.concatenate([y_sig, y_noise])
    else:
        X = X_sig
        y = y_sig

    perm = rng.permutation(len(X))
    X = X[perm]
    y = y[perm]
    D = squareform(pdist(X, metric="euclidean"))
    return D, y


@pytest.mark.parametrize("noise_fraction", [0.0, 0.20, 0.50])
def test_dbcv_and_disco_rank_ground_truth_above_random_and_merged_noise(noise_fraction):
    D, y_true = _make_blobs_with_noise(noise_fraction, n_signal=120, seed=123)
    rng = np.random.default_rng(999)

    gt_dbcv = dbcv_score(D, y_true)
    gt_disco = disco_score(D, y_true)

    assert np.isfinite(gt_dbcv) and -1.0 <= gt_dbcv <= 1.0
    assert np.isfinite(gt_disco) and -1.0 <= gt_disco <= 1.0
    assert gt_dbcv > 0.3, f"Expected DBCV > 0.3 on ground truth (noise={noise_fraction}), got {gt_dbcv}"
    assert gt_disco > 0.3, f"Expected DISCO > 0.3 on ground truth (noise={noise_fraction}), got {gt_disco}"

    # Random clustering must score strictly lower than ground truth.
    y_rand = rng.integers(0, 3, size=len(y_true), dtype=np.int64)
    rand_dbcv = dbcv_score(D, y_rand)
    rand_disco = disco_score(D, y_rand)
    assert gt_dbcv > rand_dbcv + 0.2
    assert gt_disco > rand_disco + 0.2

    # Merging background noise into the nearest signal cluster must be penalized.
    if noise_fraction > 0.0:
        y_merged = y_true.copy()
        noise_idx = np.flatnonzero(y_true == -1)
        sig_idx = np.flatnonzero(y_true >= 0)
        nearest_sig = sig_idx[np.argmin(D[np.ix_(noise_idx, sig_idx)], axis=1)]
        y_merged[noise_idx] = y_true[nearest_sig]

        merged_dbcv = dbcv_score(D, y_merged)
        merged_disco = disco_score(D, y_merged)
        assert gt_dbcv > merged_dbcv, (
            f"DBCV failed to penalize merged noise ({noise_fraction}): gt={gt_dbcv}, merged={merged_dbcv}"
        )
        assert gt_disco > merged_disco, (
            f"DISCO failed to penalize merged noise ({noise_fraction}): gt={gt_disco}, merged={merged_disco}"
        )


def test_disco_explicit_noise_evaluation():
    """Verify DISCO rewards isolated sparse noise and penalizes mislabeled cluster points."""
    D, y_true = _make_blobs_with_noise(0.20, n_signal=120, seed=7)
    samples_gt = disco_samples(D, y_true, min_pts=5)
    noise_mask = y_true == -1
    assert samples_gt[noise_mask].mean() > 0.3

    # Relabel half of one dense blob as noise (-1): DISCO must penalize those points.
    y_bad_noise = y_true.copy()
    blob0 = np.flatnonzero(y_true == 0)
    corrupt = blob0[: len(blob0) // 2]
    y_bad_noise[corrupt] = -1
    samples_bad = disco_samples(D, y_bad_noise, min_pts=5)
    assert samples_bad[corrupt].mean() < 0.1
    assert disco_score(D, y_bad_noise) < disco_score(D, y_true)


@pytest.mark.parametrize("noise_fraction", [0.0, 0.20])
@pytest.mark.parametrize("selector", ALL_SELECTORS)
def test_all_selectors_recover_blobs(noise_fraction, selector):
    D, y_true = _make_blobs_with_noise(noise_fraction, n_signal=120, seed=2025)
    res = select_stage1_thresholds(D, selector)

    expected_keys = {
        "selector",
        "min_cluster_size",
        "min_samples",
        "labels",
        "score",
        "n_clusters",
        "core_fraction",
        "reliable",
        "runtime_sec",
        "meta",
    }
    assert set(res.keys()) == expected_keys
    assert res["selector"] == selector
    assert res["labels"].dtype == np.int64
    assert res["labels"].shape == (len(y_true),)
    assert isinstance(res["score"], float) and np.isfinite(res["score"])
    assert isinstance(res["min_cluster_size"], int)
    assert isinstance(res["min_samples"], int)
    assert res["n_clusters"] == 3
    assert res["reliable"] is True
    assert res["runtime_sec"] >= 0.0
    assert isinstance(res["meta"], dict)

    # Evaluate signal ARI + noise separation (singletonize -1 for true/pred noise).
    y_eval_true = y_true.copy()
    y_eval_pred = res["labels"].copy()
    if noise_fraction > 0.0:
        n_n_t = int((y_eval_true == -1).sum())
        y_eval_true[y_eval_true == -1] = np.arange(-1, -n_n_t - 1, -1)
        n_n_p = int((y_eval_pred == -1).sum())
        y_eval_pred[y_eval_pred == -1] = np.arange(-1, -n_n_p - 1, -1)
    ari = adjusted_rand_score(y_eval_true, y_eval_pred)
    assert ari > 0.85, f"Selector {selector} (noise={noise_fraction}) got low ARI={ari:.3f}"


def test_edge_cases_finite_without_nan_or_zerodiv():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(30, 3))
    D = squareform(pdist(X))

    # All-noise labels
    all_noise = np.full(len(D), -1, dtype=np.int64)
    assert dbcv_score(D, all_noise) == -1.0
    assert disco_score(D, all_noise) == -1.0

    # Single cluster without noise
    one_cluster = np.zeros(len(D), dtype=np.int64)
    assert dbcv_score(D, one_cluster) == -1.0
    assert disco_score(D, one_cluster) == 0.0

    # Single cluster with noise
    one_plus_noise = np.zeros(len(D), dtype=np.int64)
    one_plus_noise[:6] = -1
    assert dbcv_score(D, one_plus_noise) == -1.0
    sc_1n = disco_score(D, one_plus_noise)
    assert np.isfinite(sc_1n) and -1.0 <= sc_1n <= 1.0

    # Duplicate zero-distance points inside clusters and across identical clusters
    X_dup = np.vstack([
        np.zeros((10, 2)),
        np.full((10, 2), 10.0),
        np.array([[25.0, 25.0], [25.0, 25.0]]),
    ])
    D_dup = squareform(pdist(X_dup))
    labels_dup = np.array([0] * 10 + [1] * 10 + [-1, -1], dtype=np.int64)
    s_dbcv = dbcv_score(D_dup, labels_dup)
    s_disco = disco_score(D_dup, labels_dup, min_pts=5)
    assert np.isfinite(s_dbcv) and -1.0 <= s_dbcv <= 1.0
    assert np.isfinite(s_disco) and -1.0 <= s_disco <= 1.0
    assert s_dbcv > 0.9
    assert s_disco > 0.5

    # All identical points (every pairwise distance is 0.0)
    D_zero = np.zeros((12, 12), dtype=np.float64)
    labels_zero = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    assert np.isfinite(dbcv_score(D_zero, labels_zero))
    assert np.isfinite(disco_score(D_zero, labels_zero))

    # Unknown selector raises ValueError
    with pytest.raises(ValueError):
        select_stage1_thresholds(D, "unknown_selector")


def test_dc_distances_match_minimax_floyd_warshall():
    """Verify MST-based dc_dists matches exact minimax path distances on mutual reachability."""
    rng = np.random.default_rng(77)
    X = rng.normal(size=(18, 3))
    D = squareform(pdist(X))
    min_pts = 5
    core_ref = np.partition(D, min_pts - 1, axis=1)[:, min_pts - 1]
    mrd_ref = np.maximum(D, np.maximum(core_ref[:, None], core_ref[None, :]))
    np.fill_diagonal(mrd_ref, 0.0)

    # Exact all-pairs minimax path via Floyd-Warshall
    dc_fw = mrd_ref.copy()
    n = len(D)
    for k in range(n):
        dc_fw = np.minimum(dc_fw, np.maximum(dc_fw[:, k : k + 1], dc_fw[k : k + 1, :]))

    core_got, dc_got = _compute_core_and_dc(D, min_pts=min_pts)
    np.testing.assert_allclose(core_got, core_ref, atol=1e-12)
    np.testing.assert_allclose(dc_got, dc_fw, atol=1e-12)


def test_dbcv_and_disco_fallback_on_equidistant_no_structure():
    """When HDBSCAN finds < 2 clusters across the entire grid, fallback (30, 10) triggers."""
    n = 40
    D = np.ones((n, n), dtype=np.float64)
    np.fill_diagonal(D, 0.0)

    for sel in ("dbcv", "disco"):
        res = select_stage1_thresholds(D, sel)
        assert res["min_cluster_size"] == 30
        assert res["min_samples"] == 10
        assert res["reliable"] is False
        assert res["n_clusters"] == 0
        assert np.all(res["labels"] == -1)
        assert np.isfinite(res["score"])
