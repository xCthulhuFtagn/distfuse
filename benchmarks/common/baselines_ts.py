"""Classical and elastic time-series clustering baselines for DistFuse benchmarks.

Implements the five partition-based time-series clustering wrappers specified
in ``benchmarks/PROTOCOL.md`` (§7.2, §7.3):

- ``kmeans_znorm``: per-channel z-normalized Euclidean k-means (``n_init=10``)
- ``kshape``: per-channel z-normalized ``tslearn.clustering.KShape`` (SBD)
- ``kasba``: ``aeon.clustering.KASBA`` with Move-Split-Merge (MSM) metric
- ``kmedoids_dtw``: exact FastPAM1 k-medoids on precomputed DTW distances
- ``kmedoids_msm``: exact FastPAM1 k-medoids on precomputed MSM distances

All baselines accept canonical ``(N, T, D)`` (or ``(N, T)``) time-series
panels, enforce single-threaded BLAS/OpenMP via ``threadpoolctl``, support both
``mode="oracle_k"`` (``k=int``) and ``mode="unknown_k"`` (``k=None``, internal
silhouette selection over ``k_grid`` with smaller-``k`` tie-breaking), emit
per-object ``confidence_scores`` for risk-coverage evaluation, and support
quantile-based abstention (``-2``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from aeon.clustering import KASBA
from aeon.distances import dtw_pairwise_distance, msm_pairwise_distance
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
from tslearn.clustering import KShape
from tslearn.metrics import cdist_normalized_cc

TS_BASELINE_METHODS: tuple[str, ...] = (
    "kmeans_znorm",
    "kshape",
    "kasba",
    "kmedoids_dtw",
    "kmedoids_msm",
)


@dataclass
class BaselineResult:
    """Standardized output container for time-series clustering baselines.

    Attributes:
        labels: ``int64`` 1D array of shape ``(N,)`` with cluster IDs
            ``>= 0`` or ``-2`` for abstained samples.
        runtime_sec: Total wall-clock runtime in seconds.
        meta: Metadata dictionary containing at least ``method_id``,
            ``mode`` (``"unknown_k"`` or ``"oracle_k"``), ``k_selected``, and
            ``confidence_scores`` (``float64`` 1D array of shape ``(N,)``,
            higher means more confident cluster assignment).
    """

    labels: np.ndarray
    runtime_sec: float
    meta: dict


def _check_deadline(deadline: float | None, context: str = "") -> None:
    if deadline is not None and time.perf_counter() > deadline:
        suffix = f" during {context}" if context else ""
        raise TimeoutError(f"Baseline exceeded timeout_sec{suffix}")


def _prepare_panel(X: np.ndarray) -> np.ndarray:
    """Validate and convert input panel to contiguous float64 ``(N, T, D)``."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    elif arr.ndim != 3:
        raise ValueError(
            f"Expected X with 2 or 3 dimensions (N, T) or (N, T, D), got shape {arr.shape}"
        )
    n_samples, length, n_channels = arr.shape
    if n_samples < 1 or length < 1 or n_channels < 1:
        raise ValueError(f"Expected non-empty X, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Input X contains NaN or infinite values")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _znorm(X: np.ndarray) -> np.ndarray:
    """Per-sample, per-channel z-normalization along the time axis."""
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / np.where(sd > 1e-8, sd, 1.0)


def _symmetrize_distance_matrix(D: np.ndarray) -> np.ndarray:
    """Ensure finite, symmetric, non-negative distance matrix with zero diagonal."""
    out = np.array(D, dtype=np.float64, copy=True)
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 0.0)
    np.maximum(out, 0.0, out=out)
    if not np.isfinite(out).all():
        finite_max = np.nanmax(out[np.isfinite(out)]) if np.isfinite(out).any() else 1.0
        out = np.nan_to_num(out, nan=finite_max, posinf=finite_max, neginf=0.0)
        np.fill_diagonal(out, 0.0)
    return out


ITERATIVE_SHAPE_K_GRID: tuple[int, ...] = (2, 3, 5, 8, 12, 18, 25, 30)
ITERATIVE_SHAPE_METHODS: frozenset[str] = frozenset({"kshape", "kasba"})


def _resolve_k_grid(
    n_samples: int,
    k_grid: Sequence[int] | None,
    *,
    method_id: str | None = None,
) -> list[int]:
    """Resolve candidate ``k`` grid per ``PROTOCOL.md`` §7.2."""
    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples for clustering, got N={n_samples}")
    if k_grid is None:
        upper = min(30, max(2, n_samples // 5))
        cap = min(upper, n_samples - 1)
        if method_id in ITERATIVE_SHAPE_METHODS:
            candidates = [val for val in ITERATIVE_SHAPE_K_GRID if val <= cap]
        else:
            candidates = list(range(2, cap + 1))
        return candidates if candidates else [min(2, n_samples)]

    cleaned = sorted({int(val) for val in k_grid})
    if not cleaned:
        raise ValueError("k_grid must not be empty")
    for val in cleaned:
        if val < 2:
            raise ValueError(f"Candidate k in k_grid must be >= 2, got {val}")
    if n_samples > 2:
        valid = [val for val in cleaned if val < n_samples]
        if valid:
            return valid
    return [min(cleaned[0], n_samples)]


def _select_by_silhouette(
    k_grid: list[int],
    fit_fn: Callable[[int], tuple[np.ndarray, np.ndarray]],
    silhouette_fn: Callable[[np.ndarray], float],
    n_samples: int,
    deadline: float | None,
) -> tuple[int, np.ndarray, np.ndarray, dict[int, float]]:
    """Sweep sorted ``k_grid`` and pick ``k`` maximizing silhouette (tie-break: smaller k)."""
    best_k = k_grid[0]
    best_sil = float("-inf")
    best_labels: np.ndarray | None = None
    best_conf: np.ndarray | None = None
    scores: dict[int, float] = {}

    for k_val in k_grid:
        _check_deadline(deadline, f"silhouette sweep k={k_val}")
        labels, conf = fit_fn(k_val)
        n_unique = int(np.unique(labels).size)
        if 2 <= n_unique < n_samples:
            sil = float(silhouette_fn(labels))
        else:
            sil = float("-inf")
        scores[int(k_val)] = sil
        # Strict '>' preserves smaller k on ties because k_grid is ascending.
        if best_labels is None or (np.isfinite(sil) and (not np.isfinite(best_sil) or sil > best_sil)):
            best_k = int(k_val)
            best_sil = sil
            best_labels = labels
            best_conf = conf

    assert best_labels is not None and best_conf is not None
    return best_k, best_labels, best_conf, scores


def _sbd_pairwise_matrix(Z: np.ndarray, norms: np.ndarray) -> np.ndarray:
    """Compute symmetric Shape-Based Distance (SBD) matrix for k-Shape silhouette."""
    n_samples = Z.shape[0]
    cc = cdist_normalized_cc(Z, Z, norms1=norms, norms2=norms, self_similarity=False)
    sbd = 1.0 - cc
    sbd = _symmetrize_distance_matrix(sbd)
    # Zero-norm series yield cc=0 -> sbd=1 except to themselves where distance is 0.
    np.fill_diagonal(sbd, 0.0)
    if sbd.shape != (n_samples, n_samples):
        raise RuntimeError(f"Unexpected SBD shape {sbd.shape}")
    return sbd


def _fastpam1_kmedoids(
    D: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    n_init: int = 10,
    max_iter: int = 300,
    deadline: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run exact FastPAM1 (Schubert & Rousseeuw, 2019) on precomputed matrix ``D``.

    Returns:
        ``(labels, medoid_indices)`` where ``labels`` has shape ``(N,)`` and
        ``medoid_indices`` has shape ``(k,)``.
    """
    n_samples = D.shape[0]
    if k <= 1:
        medoid = int(np.argmin(D.sum(axis=1)))
        return np.zeros(n_samples, dtype=np.int64), np.array([medoid], dtype=np.int64)
    if k >= n_samples:
        medoids = np.arange(n_samples, dtype=np.int64)
        return np.arange(n_samples, dtype=np.int64), medoids

    rng = np.random.default_rng(seed)
    best_inertia = float("inf")
    best_labels: np.ndarray | None = None
    best_medoids: np.ndarray | None = None
    row_idx = np.arange(n_samples)

    for _ in range(max(1, n_init)):
        _check_deadline(deadline, "FastPAM1 init")
        medoids = rng.choice(n_samples, size=k, replace=False).astype(np.int64)
        for _ in range(max_iter):
            _check_deadline(deadline, "FastPAM1 swap iteration")
            D_m = D[medoids]
            order = np.argpartition(D_m, kth=(0, 1), axis=0)
            m1 = order[0]
            d1 = D_m[m1, row_idx]
            d2 = D_m[order[1], row_idx]

            base_gain = np.sum(np.minimum(D - d1[:, None], 0.0), axis=0)
            is_med = np.zeros(n_samples, dtype=bool)
            is_med[medoids] = True

            best_delta = 0.0
            best_swap: tuple[int, int] | None = None
            for i in range(k):
                mask_i = m1 == i
                if np.any(mask_i):
                    rows = D[mask_i]
                    corr = np.sum(
                        np.minimum(rows, d2[mask_i, None]) - np.minimum(rows, d1[mask_i, None]),
                        axis=0,
                    )
                    deltas = base_gain + corr
                else:
                    deltas = base_gain.copy()
                deltas[is_med] = np.inf
                c_best = int(np.argmin(deltas))
                delta_val = float(deltas[c_best])
                if delta_val < best_delta - 1e-12:
                    best_delta = delta_val
                    best_swap = (i, c_best)

            if best_swap is None:
                break
            medoids[best_swap[0]] = best_swap[1]

        D_final = D[medoids]
        labels = np.argmin(D_final, axis=0).astype(np.int64)
        inertia = float(np.sum(D_final[labels, row_idx]))
        if best_labels is None or inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_medoids = medoids.copy()

    assert best_labels is not None and best_medoids is not None
    return best_labels, best_medoids


def _fit_kmeans_znorm(
    Z_flat: np.ndarray,
    k_val: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if k_val == 1:
        center = Z_flat.mean(axis=0, keepdims=True)
        dists = np.linalg.norm(Z_flat - center, axis=1)
        return np.zeros(Z_flat.shape[0], dtype=np.int64), -dists.astype(np.float64)
    km = KMeans(n_clusters=k_val, n_init=10, random_state=seed)
    labels = km.fit_predict(Z_flat).astype(np.int64)
    dists = np.linalg.norm(Z_flat - km.cluster_centers_[labels], axis=1)
    return labels, -dists.astype(np.float64)


def _fit_kshape(
    Z: np.ndarray,
    norms_Z: np.ndarray,
    k_val: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_samples = Z.shape[0]
    if k_val == 1:
        ks = KShape(n_clusters=1, n_init=1, random_state=seed).fit(Z)
        dists = 1.0 - cdist_normalized_cc(
            Z, ks.cluster_centers_, norms1=norms_Z, norms2=ks.norms_centroids_, self_similarity=False
        )
        dists = np.maximum(np.nan_to_num(dists, nan=1.0), 0.0)
        return np.zeros(n_samples, dtype=np.int64), -dists[:, 0].astype(np.float64)

    ks = KShape(n_clusters=k_val, n_init=1, random_state=seed).fit(Z)
    if ks.cluster_centers_ is None or ks.labels_ is None:
        # Degenerate fallback if all KShape random initializations hit empty clusters.
        labels = np.zeros(n_samples, dtype=np.int64)
        conf = np.zeros(n_samples, dtype=np.float64)
        return labels, conf
    labels = np.asarray(ks.labels_, dtype=np.int64)
    dists = 1.0 - cdist_normalized_cc(
        Z, ks.cluster_centers_, norms1=norms_Z, norms2=ks.norms_centroids_, self_similarity=False
    )
    dists = np.maximum(np.nan_to_num(dists, nan=1.0), 0.0)
    conf = -dists[np.arange(n_samples), labels].astype(np.float64)
    return labels, conf


def _fit_kasba(
    X_ndt: np.ndarray,
    k_val: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_samples = X_ndt.shape[0]
    kasba = KASBA(n_clusters=k_val, distance="msm", random_state=seed)
    kasba.fit(X_ndt)
    labels = np.asarray(kasba.labels_, dtype=np.int64)
    pw = msm_pairwise_distance(X_ndt, kasba.cluster_centers_, n_jobs=1)
    conf = -np.maximum(pw[np.arange(n_samples), labels], 0.0).astype(np.float64)
    return labels, conf


def abstain_by_confidence(
    labels: np.ndarray,
    confidence_scores: np.ndarray,
    abstain_quantile: float | None,
) -> np.ndarray:
    """Mark the lowest-confidence ``abstain_quantile`` fraction as ``-2``.

    Args:
        labels: 1D integer cluster labels of length ``N``.
        confidence_scores: 1D float array of length ``N`` (higher = more confident).
        abstain_quantile: Fraction in ``[0.0, 1.0]`` to abstain on, or ``None``
            to return an unmodified ``int64`` copy.

    Returns:
        New ``np.ndarray`` of dtype ``np.int64`` and shape ``(N,)``.
    """
    out = np.array(labels, dtype=np.int64, copy=True)
    if out.ndim != 1:
        raise ValueError(f"Expected 1D labels, got shape {out.shape}")
    scores = np.asarray(confidence_scores, dtype=np.float64)
    if scores.shape != out.shape:
        raise ValueError(
            f"confidence_scores shape {scores.shape} does not match labels shape {out.shape}"
        )
    if abstain_quantile is None:
        return out
    q = float(abstain_quantile)
    if not np.isfinite(q) or q < 0.0 or q > 1.0:
        raise ValueError(f"abstain_quantile must be in [0.0, 1.0], got {abstain_quantile}")
    n_samples = out.shape[0]
    if n_samples == 0 or q == 0.0:
        return out
    if q == 1.0:
        out[:] = -2
        return out

    n_abstain = int(np.floor(q * n_samples))
    if n_abstain <= 0:
        return out
    lowest_idx = np.argsort(scores, kind="stable")[:n_abstain]
    out[lowest_idx] = -2
    return out


def run_method(
    method_id: str,
    X: np.ndarray,
    *,
    k: int | None = None,
    seed: int = 0,
    k_grid: Sequence[int] | None = None,
    abstain_quantile: float | None = None,
    timeout_sec: float = 600.0,
) -> BaselineResult:
    """Run one standardized time-series clustering baseline.

    Args:
        method_id: One of ``"kmeans_znorm"``, ``"kshape"``, ``"kasba"``,
            ``"kmedoids_dtw"``, ``"kmedoids_msm"``.
        X: Time-series panel of shape ``(N, T, D)`` or ``(N, T)``.
        k: True number of clusters for ``mode="oracle_k"``, or ``None`` for
            ``mode="unknown_k"`` (silhouette selection over ``k_grid``).
        seed: Deterministic random seed.
        k_grid: Optional candidate cluster counts for ``mode="unknown_k"``.
            Defaults to ``[2, ..., min(30, max(2, N // 5))]``.
        abstain_quantile: Optional fraction in ``[0.0, 1.0]`` of lowest
            confidence objects to mark as ``-2``.
        timeout_sec: Soft wall-clock deadline in seconds; raises
            ``TimeoutError`` if exceeded.

    Returns:
        ``BaselineResult`` with ``int64`` labels, ``runtime_sec``, and ``meta``.
    """
    if method_id not in TS_BASELINE_METHODS:
        raise ValueError(
            f"Unknown method_id {method_id!r}; expected one of {TS_BASELINE_METHODS}"
        )
    if timeout_sec <= 0.0:
        raise TimeoutError(f"timeout_sec must be positive, got {timeout_sec}")

    t0 = time.perf_counter()
    deadline = t0 + float(timeout_sec)
    X64 = _prepare_panel(X)
    n_samples, length, n_channels = X64.shape

    if k is not None:
        k_int = int(k)
        if k_int < 1 or k_int > n_samples:
            raise ValueError(f"k must be in [1, {n_samples}], got {k_int}")
        mode = "oracle_k"
        resolved_grid = [k_int]
    else:
        mode = "unknown_k"
        resolved_grid = _resolve_k_grid(n_samples, k_grid, method_id=method_id)

    silhouette_scores: dict[int, float] | None = None

    with threadpool_limits(limits=1):
        _check_deadline(deadline, "setup")

        if method_id == "kmeans_znorm":
            Z_flat = np.ascontiguousarray(_znorm(X64).reshape(n_samples, -1))
            if mode == "oracle_k":
                k_selected = resolved_grid[0]
                labels, conf = _fit_kmeans_znorm(Z_flat, k_selected, seed)
            else:
                k_selected, labels, conf, silhouette_scores = _select_by_silhouette(
                    resolved_grid,
                    lambda kv: _fit_kmeans_znorm(Z_flat, kv, seed),
                    lambda lbls: float(silhouette_score(Z_flat, lbls, metric="euclidean")),
                    n_samples,
                    deadline,
                )

        elif method_id == "kshape":
            Z = np.ascontiguousarray(_znorm(X64))
            norms_Z = np.linalg.norm(Z, axis=(1, 2))
            if mode == "oracle_k":
                k_selected = resolved_grid[0]
                labels, conf = _fit_kshape(Z, norms_Z, k_selected, seed)
            else:
                D_sbd = _sbd_pairwise_matrix(Z, norms_Z)
                _check_deadline(deadline, "SBD pairwise distance")
                k_selected, labels, conf, silhouette_scores = _select_by_silhouette(
                    resolved_grid,
                    lambda kv: _fit_kshape(Z, norms_Z, kv, seed),
                    lambda lbls: float(silhouette_score(D_sbd, lbls, metric="precomputed")),
                    n_samples,
                    deadline,
                )

        elif method_id == "kasba":
            X_ndt = np.ascontiguousarray(np.transpose(X64, (0, 2, 1)), dtype=np.float64)
            if mode == "oracle_k":
                k_selected = resolved_grid[0]
                labels, conf = _fit_kasba(X_ndt, k_selected, seed)
            else:
                D_msm = _symmetrize_distance_matrix(msm_pairwise_distance(X_ndt, n_jobs=1))
                _check_deadline(deadline, "KASBA MSM pairwise distance")
                k_selected, labels, conf, silhouette_scores = _select_by_silhouette(
                    resolved_grid,
                    lambda kv: _fit_kasba(X_ndt, kv, seed),
                    lambda lbls: float(silhouette_score(D_msm, lbls, metric="precomputed")),
                    n_samples,
                    deadline,
                )

        else:  # kmedoids_dtw or kmedoids_msm
            X_ndt = np.ascontiguousarray(np.transpose(X64, (0, 2, 1)), dtype=np.float64)
            dist_fn = dtw_pairwise_distance if method_id == "kmedoids_dtw" else msm_pairwise_distance
            D_pair = _symmetrize_distance_matrix(dist_fn(X_ndt, n_jobs=1))
            _check_deadline(deadline, f"{method_id} pairwise distance")
            row_idx = np.arange(n_samples)

            def _fit_medoids(kv: int) -> tuple[np.ndarray, np.ndarray]:
                lbls, medoids = _fastpam1_kmedoids(
                    D_pair, kv, seed=seed, n_init=10, max_iter=300, deadline=deadline
                )
                return lbls, -D_pair[row_idx, medoids[lbls]].astype(np.float64)

            if mode == "oracle_k":
                k_selected = resolved_grid[0]
                labels, conf = _fit_medoids(k_selected)
            else:
                k_selected, labels, conf, silhouette_scores = _select_by_silhouette(
                    resolved_grid,
                    _fit_medoids,
                    lambda lbls: float(silhouette_score(D_pair, lbls, metric="precomputed")),
                    n_samples,
                    deadline,
                )

    _check_deadline(deadline, "post-processing")
    labels = abstain_by_confidence(labels, conf, abstain_quantile)
    runtime_sec = float(time.perf_counter() - t0)

    meta = {
        "method_id": method_id,
        "mode": mode,
        "k_selected": int(k_selected),
        "k_grid": resolved_grid,
        "silhouette_scores": silhouette_scores,
        "confidence_scores": np.asarray(conf, dtype=np.float64),
        "abstain_quantile": abstain_quantile,
        "seed": int(seed),
        "n_samples": int(n_samples),
        "length": int(length),
        "n_channels": int(n_channels),
    }
    return BaselineResult(labels=labels, runtime_sec=runtime_sec, meta=meta)
