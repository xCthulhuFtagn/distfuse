"""Density-based and multi-channel fusion baselines for DistFuse benchmarks.

Implements the ``unknown_k`` density and graph clustering baselines defined in
``benchmarks/PROTOCOL.md`` (§7.2, §7.3):

- ``catch22_hdbscan``: per-channel ``catch22`` features + ``StandardScaler`` + ``HDBSCAN``.
- ``catch22_plscan``: per-channel ``catch22`` features + ``StandardScaler`` + ``PLSCAN``.
- ``scattering_plscan``: per-channel ``ScatteringDistance`` averaged across channels + ``select_plscan``.
- ``snf_cluster``: Similarity Network Fusion (Wang et al., Nature Methods 2014) over
  per-channel DistFuse distance matrices + ``select_plscan``.
- ``knn_leiden``: DistFuse fused distance matrix -> kNN affinity graph -> ``igraph`` Leiden.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Sequence

import fast_plscan
import igraph
import numpy as np
import pycatch22
from scipy.spatial.distance import cdist
from sklearn.cluster import HDBSCAN
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from distfuse.cluster._stage1_auto import FALLBACK, select_plscan
from distfuse.distances import DistanceMatrices, FusedDistance, ScatteringDistance
from distfuse.distances._storage import Scratch

DENSITY_METHODS: tuple[str, ...] = (
    "catch22_hdbscan",
    "catch22_plscan",
    "scattering_plscan",
    "snf_cluster",
    "knn_leiden",
)
NOISE_MODES: tuple[str, ...] = ("background", "assign")
PERSISTENCE_MEASURES: tuple[str, ...] = ("distance", "size")


@dataclass
class BaselineResult:
    """Standardized output container shared across benchmark baseline wrappers."""

    labels: np.ndarray
    runtime_sec: float
    meta: dict = field(default_factory=dict)


def _as_3d_panel(X: np.ndarray) -> np.ndarray:
    """Normalize input array to canonical 3D shape ``(N, T, D)``."""
    arr = np.asarray(X)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    elif arr.ndim != 3:
        raise ValueError(f"Expected X with 2 or 3 dimensions (N, T[, D]), got shape {arr.shape}")
    if min(arr.shape) <= 0:
        raise ValueError(f"X must have non-empty dimensions, got shape {arr.shape}")
    return arr


def _relabel_contiguous(labels: np.ndarray) -> np.ndarray:
    """Map non-negative cluster labels contiguously to ``0..K-1``, preserving ``-1``."""
    out = np.asarray(labels, dtype=np.int64).copy()
    valid = np.unique(out[out >= 0])
    if len(valid) == 0:
        return out
    remap = np.full(int(valid.max()) + 1, -1, dtype=np.int64)
    remap[valid] = np.arange(len(valid), dtype=np.int64)
    mask = out >= 0
    out[mask] = remap[out[mask]]
    return out


def _assign_noise_from_distances(
    labels: np.ndarray,
    dist_matrix: np.ndarray,
    noise_mode: str,
    core_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Handle ``noise_mode`` using an ``(N, N)`` pairwise distance matrix."""
    out = _relabel_contiguous(labels)
    if noise_mode == "background":
        return out
    assigned_mask = out >= 0
    if not assigned_mask.any():
        return np.zeros(len(out), dtype=np.int64)
    todo = np.flatnonzero(~assigned_mask)
    if len(todo) == 0:
        return out
    cores = np.flatnonzero((core_mask & assigned_mask) if core_mask is not None else assigned_mask)
    if len(cores) == 0:
        cores = np.flatnonzero(assigned_mask)
    nearest = np.argmin(dist_matrix[np.ix_(todo, cores)], axis=1)
    out[todo] = out[cores[nearest]]
    return out


def _assign_noise_from_features(
    labels: np.ndarray,
    features: np.ndarray,
    noise_mode: str,
    core_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Handle ``noise_mode`` by assigning ``-1`` to nearest cluster core point in feature space."""
    out = _relabel_contiguous(labels)
    if noise_mode == "background":
        return out
    assigned_mask = out >= 0
    if not assigned_mask.any():
        return np.zeros(len(out), dtype=np.int64)
    todo = np.flatnonzero(~assigned_mask)
    if len(todo) == 0:
        return out
    cores = np.flatnonzero((core_mask & assigned_mask) if core_mask is not None else assigned_mask)
    if len(cores) == 0:
        cores = np.flatnonzero(assigned_mask)
    dists = cdist(features[todo], features[cores], metric="euclidean")
    nearest = np.argmin(dists, axis=1)
    out[todo] = out[cores[nearest]]
    return out


def _confidence_from_distances(
    labels: np.ndarray,
    dist_matrix: np.ndarray,
    originally_assigned: np.ndarray | None = None,
) -> np.ndarray:
    """Compute finite ``(N,)`` float64 confidence scores from cluster medoid distances.

    Originally assigned cluster members receive ``1 / (1 + d_medoid)`` in ``(0.5, 1]``
    (for distances in ``[0, 1]``), noise-reassigned members receive ``0.5 / (1 + d_medoid)``,
    and unclustered ``-1`` points receive ``0.0``.
    """
    n = len(labels)
    scores = np.zeros(n, dtype=np.float64)
    cluster_ids = np.unique(labels[labels >= 0])
    if len(cluster_ids) == 0:
        return scores
    if originally_assigned is None:
        originally_assigned = labels >= 0
    for cid in cluster_ids:
        members = np.flatnonzero(labels == cid)
        pool = np.flatnonzero((labels == cid) & originally_assigned)
        if len(pool) == 0:
            pool = members
        sub_d = dist_matrix[np.ix_(pool, pool)]
        medoid = pool[int(np.argmin(sub_d.sum(axis=1)))]
        d_to_medoid = np.maximum(dist_matrix[members, medoid], 0.0)
        scale = np.where(originally_assigned[members], 1.0, 0.5)
        scores[members] = scale / (1.0 + d_to_medoid)
    return np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float64)


def _extract_catch22_features(X: np.ndarray) -> np.ndarray:
    """Extract standardized ``(N, 22*D)`` catch22 feature matrix from ``(N, T, D)`` panel."""
    n, _, d = X.shape
    raw = np.zeros((n, 22 * d), dtype=np.float64)
    for c in range(d):
        offset = 22 * c
        for i in range(n):
            series = np.asarray(X[i, :, c], dtype=np.float64)
            if not np.isfinite(series).all() or np.ptp(series) == 0.0:
                continue
            vals = np.asarray(pycatch22.catch22_all(series)["values"], dtype=np.float64)
            raw[i, offset:offset + 22] = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    scaled = StandardScaler().fit_transform(raw)
    return np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)


def _run_select_plscan(
    dist_matrix: np.ndarray,
    noise_mode: str,
    persistence_measure: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run ``distfuse.cluster._stage1_auto.select_plscan`` on a dense distance matrix."""
    n = len(dist_matrix)
    with Scratch(None, n, copies=4) as scratch:
        d_map = scratch.newmap("dmat", n, np.float64)
        d_map[:] = dist_matrix
        d_map.flush()
        info, raw_labels = select_plscan(
            d_map,
            scratch,
            mode="auto",
            persistence_measure=persistence_measure,
        )
    raw_labels = np.asarray(raw_labels, dtype=np.int64)
    orig_assigned = raw_labels >= 0
    labels = _assign_noise_from_distances(raw_labels, dist_matrix, noise_mode)
    confidence = _confidence_from_distances(labels, dist_matrix, orig_assigned)
    return labels, confidence, info


def _snf_full_normalize(affinity: np.ndarray) -> np.ndarray:
    """Wang et al. (2014) Eq. (1) full-kernel normalization with 0.5 self-similarity."""
    w = 0.5 * (affinity + affinity.T)
    np.fill_diagonal(w, 0.0)
    row_sums = w.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    p = np.where(row_sums > 0.0, w / (2.0 * safe_sums), 0.0)
    np.fill_diagonal(p, np.where(row_sums[:, 0] > 0.0, 0.5, 1.0))
    return 0.5 * (p + p.T)


def _snf_sparse_local_kernel(affinity: np.ndarray, k: int) -> np.ndarray:
    """Wang et al. (2014) Eq. (2) k-nearest-neighbor row-normalized local kernel ``S``."""
    n = len(affinity)
    w_off = np.array(affinity, dtype=np.float64, copy=True)
    np.fill_diagonal(w_off, -np.inf)
    idx = np.argpartition(w_off, -k, axis=1)[:, -k:]
    s = np.zeros((n, n), dtype=np.float64)
    rows = np.arange(n)[:, None]
    s[rows, idx] = np.maximum(affinity[rows, idx], 0.0)
    row_sums = s.sum(axis=1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    s = np.where(row_sums > 0.0, s / safe_sums, 0.0)
    zero_rows = row_sums[:, 0] <= 0.0
    if zero_rows.any():
        s[zero_rows, zero_rows] = 1.0
    return s


def _snf_scaled_affinity(dist: np.ndarray, k: int, mu: float) -> np.ndarray:
    """Scaled exponential similarity kernel ``W_c`` from pairwise distance matrix ``dist``."""
    d = np.array(dist, dtype=np.float64, copy=True)
    finite_off = d[np.isfinite(d)]
    fill_val = float(finite_off.max()) if len(finite_off) else 1.0
    d = np.where(np.isfinite(d), d, fill_val)
    np.clip(d, 0.0, None, out=d)
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)

    mean_knn = np.sort(d, axis=1)[:, 1:k + 1].mean(axis=1)
    eps_ij = (mean_knn[:, None] + mean_knn[None, :] + d) / 3.0
    denom = np.maximum(mu * eps_ij, 1e-12)
    exponent = np.where(d == 0.0, 0.0, (d * d) / denom)
    w = np.exp(-exponent)
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 1.0)
    return w


def snf_fuse(
    dist_matrices: Sequence[np.ndarray],
    *,
    k: int | None = None,
    t: int = 20,
    mu: float = 0.5,
) -> np.ndarray:
    """Fuse multiple ``(N, N)`` distance matrices via Similarity Network Fusion (Wang et al., 2014).

    Parameters
    ----------
    dist_matrices : sequence of ndarray of shape (N, N)
        Per-channel (or per-view) symmetric non-negative distance matrices.
    k : int or None, default None
        Neighborhood size; defaults to ``min(20, max(5, N // 10))`` clamped to ``[1, N - 1]``.
    t : int, default 20
        Number of SNF message-passing iterations.
    mu : float, default 0.5
        Bandwidth scaling hyperparameter in ``W_c = exp(-D_c^2 / (mu * eps_ij))``.

    Returns
    -------
    D_snf : ndarray of shape (N, N), dtype float64
        Symmetric fused distance matrix in ``[0, 1]`` with zero diagonal.
    """
    mats = [np.asarray(m, dtype=np.float64) for m in dist_matrices]
    if not mats:
        raise ValueError("dist_matrices must be non-empty")
    n = mats[0].shape[0]
    for m in mats:
        if m.ndim != 2 or m.shape != (n, n):
            raise ValueError(f"All distance matrices must have identical square shape ({n}, {n}), got {m.shape}")
    if t < 0:
        raise ValueError(f"t must be >= 0, got {t}")
    if mu <= 0.0 or not np.isfinite(mu):
        raise ValueError(f"mu must be finite and > 0, got {mu}")
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float64)

    k_default = min(20, max(5, n // 10))
    k_eff = min(max(1, int(k_default if k is None else k)), n - 1)

    affinities = [_snf_scaled_affinity(m, k_eff, float(mu)) for m in mats]
    if len(affinities) == 1:
        w_fused = affinities[0]
    else:
        p_list = [_snf_full_normalize(w) for w in affinities]
        s_list = [_snf_sparse_local_kernel(w, k_eff) for w in affinities]
        n_views = len(p_list)
        for _ in range(int(t)):
            p_sum = sum(p_list)
            p_next = []
            for c in range(n_views):
                p_other = (p_sum - p_list[c]) / (n_views - 1)
                p_next.append(_snf_full_normalize(s_list[c] @ p_other @ s_list[c].T))
            p_list = p_next
        w_fused = 0.5 * (np.mean(p_list, axis=0) + np.mean(p_list, axis=0).T)

    w_max = float(w_fused.max())
    if w_max > 0.0:
        d_snf = 1.0 - w_fused / w_max
    else:
        d_snf = np.ones((n, n), dtype=np.float64)
    d_snf = 0.5 * (d_snf + d_snf.T)
    np.clip(d_snf, 0.0, None, out=d_snf)
    np.fill_diagonal(d_snf, 0.0)
    return d_snf


def _run_catch22_hdbscan(
    X: np.ndarray,
    *,
    noise_mode: str,
    kwargs: dict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(X)
    feats = _extract_catch22_features(X)
    if n < 3:
        labels = np.full(n, -1 if noise_mode == "background" else 0, dtype=np.int64)
        return labels, np.zeros(n, dtype=np.float64), {}

    mcs_default = max(5, min(15, max(5, n // 20)))
    ms_default = max(3, min(10, int(round(np.log2(max(8, n))))))
    mcs = max(2, min(int(kwargs.get("min_cluster_size", mcs_default)), n - 1))
    ms = max(1, min(int(kwargs.get("min_samples", ms_default)), n - 1))

    est = HDBSCAN(min_cluster_size=mcs, min_samples=ms, copy=True).fit(feats)
    raw_labels = np.asarray(est.labels_, dtype=np.int64)
    probs = np.nan_to_num(np.asarray(est.probabilities_, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    core_mask = (raw_labels >= 0) & (probs > 0.0)
    labels = _assign_noise_from_features(raw_labels, feats, noise_mode, core_mask=core_mask)
    return labels, probs, {"min_cluster_size": mcs, "min_samples": ms}


def _run_catch22_plscan(
    X: np.ndarray,
    *,
    noise_mode: str,
    persistence_measure: str,
    kwargs: dict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(X)
    feats = _extract_catch22_features(X)
    ms_default = 3 if persistence_measure == "distance" else 5
    ms = max(2, min(int(kwargs.get("min_samples", ms_default)), max(2, n - 1)))
    if n <= ms or n < 4:
        labels = np.full(n, -1 if noise_mode == "background" else 0, dtype=np.int64)
        return labels, np.zeros(n, dtype=np.float64), {"min_samples": ms}

    d_mat = pairwise_distances(feats, metric="euclidean").astype(np.float64, copy=False)
    d_mat = 0.5 * (d_mat + d_mat.T)
    np.fill_diagonal(d_mat, 0.0)

    mcs_default = float(max(5, ms))
    max_cs_default = float(max(mcs_default + 1.0, n // 3))
    mcs = float(kwargs.get("min_cluster_size", mcs_default))
    max_cs = float(kwargs.get("max_cluster_size", max_cs_default))
    if max_cs <= mcs:
        max_cs = mcs + 1.0

    if float(d_mat.max()) <= 0.0:
        labels = np.full(n, -1 if noise_mode == "background" else 0, dtype=np.int64)
        return labels, np.zeros(n, dtype=np.float64), {
            "min_samples": ms,
            "min_cluster_size": mcs_default,
            "max_cluster_size": max_cs_default,
            "persistence_measure": persistence_measure,
        }

    est = fast_plscan.PLSCAN(
        min_samples=ms,
        metric="precomputed",
        min_cluster_size=mcs,
        max_cluster_size=max_cs,
        persistence_measure=persistence_measure,
        num_threads=1,
    ).fit(d_mat)
    raw_labels = np.asarray(est.labels_, dtype=np.int64)
    probs = np.nan_to_num(np.asarray(est.probabilities_, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    core_mask = (raw_labels >= 0) & (probs > 0.0)
    labels = _assign_noise_from_features(raw_labels, feats, noise_mode, core_mask=core_mask)
    return labels, probs, {
        "min_samples": ms,
        "min_cluster_size": mcs,
        "max_cluster_size": max_cs,
        "persistence_measure": persistence_measure,
    }


def _run_scattering_plscan(
    X: np.ndarray,
    *,
    noise_mode: str,
    persistence_measure: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    dist_spec = FusedDistance([("sc", ScatteringDistance())])
    with DistanceMatrices(distance=dist_spec, fused=True, views=False, blas_threads=1).transform(X) as pd_dist:
        d_mat = np.array(pd_dist.fused, dtype=np.float64, copy=True)
    labels, confidence, info = _run_select_plscan(d_mat, noise_mode, persistence_measure)
    return labels, confidence, {
        "persistence_measure": info.get("persistence_measure", persistence_measure),
        "min_cluster_size": info.get("min_cluster_size", FALLBACK[0]),
        "min_samples": info.get("min_samples", FALLBACK[1]),
    }


def _zero_cluster_result(n: int, noise_mode: str, extra: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return all-background (or single cluster 0 in assign mode) when no structure exists."""
    labels = np.full(n, -1 if noise_mode == "background" else 0, dtype=np.int64)
    return labels, np.zeros(n, dtype=np.float64), extra


def _run_snf_cluster(
    X: np.ndarray,
    *,
    noise_mode: str,
    persistence_measure: str,
    kwargs: dict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    precomputed = kwargs.get("dist_matrices")
    if precomputed is not None:
        dist_mats = [np.asarray(m, dtype=np.float64) for m in precomputed]
    else:
        if np.all(np.ptp(X, axis=1) == 0.0):
            return _zero_cluster_result(
                len(X),
                noise_mode,
                {"n_views": X.shape[2], "snf_t": int(kwargs.get("t", 20)), "snf_mu": float(kwargs.get("mu", 0.5)), "persistence_measure": persistence_measure},
            )
        with DistanceMatrices(distance=None, fused=False, views=True, blas_threads=1).transform(X) as pd_dist:
            dist_mats = [np.array(m, dtype=np.float64, copy=True) for m in pd_dist.views.values()]

    k = kwargs.get("k")
    t = int(kwargs.get("t", 20))
    mu = float(kwargs.get("mu", 0.5))
    d_snf = snf_fuse(dist_mats, k=k, t=t, mu=mu)
    labels, confidence, info = _run_select_plscan(d_snf, noise_mode, persistence_measure)
    return labels, confidence, {
        "n_views": len(dist_mats),
        "snf_t": t,
        "snf_mu": mu,
        "persistence_measure": info.get("persistence_measure", persistence_measure),
        "min_cluster_size": info.get("min_cluster_size", FALLBACK[0]),
        "min_samples": info.get("min_samples", FALLBACK[1]),
    }


def _run_knn_leiden(
    X: np.ndarray,
    *,
    noise_mode: str,
    seed: int,
    kwargs: dict,
) -> tuple[np.ndarray, np.ndarray, dict]:
    n = len(X)
    if n < 2 or np.all(np.ptp(X, axis=1) == 0.0):
        return _zero_cluster_result(n, noise_mode, {"k": 0})
    with DistanceMatrices(distance=None, fused=True, views=False, blas_threads=1).transform(X) as pd_dist:
        d_mat = np.array(pd_dist.fused, dtype=np.float64, copy=True)

    k_default = max(5, min(20, int(round(np.log2(max(8, n)))) + 2))
    k = min(max(1, int(kwargs.get("k", k_default))), n - 1)
    mutual = bool(kwargs.get("mutual", True))

    d_tmp = d_mat.copy()
    np.fill_diagonal(d_tmp, np.inf)
    nn_idx = np.argpartition(d_tmp, k, axis=1)[:, :k]
    directed_knn = np.zeros((n, n), dtype=bool)
    rows = np.arange(n)[:, None]
    directed_knn[rows, nn_idx] = True

    adj_mask = (directed_knn & directed_knn.T) if mutual else (directed_knn | directed_knn.T)
    if not adj_mask.any():
        adj_mask = directed_knn | directed_knn.T

    sigma = max(float(np.median(d_tmp[rows, nn_idx])), 1e-6)
    upper_i, upper_j = np.nonzero(np.triu(adj_mask, 1))
    weights = np.exp(-0.5 * (d_mat[upper_i, upper_j] / sigma) ** 2)

    graph = igraph.Graph(n=n, edges=list(zip(upper_i.tolist(), upper_j.tolist())), directed=False)
    igraph.set_random_number_generator(random.Random(int(seed)))
    try:
        partition = graph.community_leiden(
            objective_function="modularity",
            weights=weights.tolist(),
            n_iterations=-1,
        )
    finally:
        igraph.set_random_number_generator(None)

    membership = np.asarray(partition.membership, dtype=np.int64)
    min_comm_default = max(3, min(10, n // 30))
    min_comm_size = max(1, int(kwargs.get("min_comm_size", min_comm_default)))
    degrees = np.asarray(graph.degree(), dtype=np.int64)
    counts = np.bincount(membership)
    valid_comm = (counts[membership] >= min_comm_size) & (degrees > 0)

    raw_labels = np.where(valid_comm, membership, -1)
    # Deterministic community ordering: sort by (-size, min_vertex_index)
    valid_ids = np.unique(raw_labels[raw_labels >= 0])
    if len(valid_ids) > 0:
        ordered = sorted(
            valid_ids.tolist(),
            key=lambda cid: (-int((raw_labels == cid).sum()), int(np.flatnonzero(raw_labels == cid)[0])),
        )
        remap = {old: new for new, old in enumerate(ordered)}
        raw_labels = np.array([remap[int(lbl)] if lbl >= 0 else -1 for lbl in raw_labels], dtype=np.int64)

    labels = _assign_noise_from_distances(raw_labels, d_mat, noise_mode)

    # Confidence: fraction of incident graph weight within assigned community (scaled by medoid proximity)
    adj_weights = np.zeros((n, n), dtype=np.float64)
    adj_weights[upper_i, upper_j] = weights
    adj_weights[upper_j, upper_i] = weights
    total_w = adj_weights.sum(axis=1)
    internal_ratio = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if labels[i] >= 0 and total_w[i] > 0.0:
            same = labels == labels[i]
            internal_ratio[i] = adj_weights[i, same].sum() / total_w[i]
    dist_conf = _confidence_from_distances(labels, d_mat, originally_assigned=(raw_labels >= 0))
    confidence = np.where(
        labels < 0,
        0.0,
        0.5 * internal_ratio + 0.5 * dist_conf,
    )
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float64)
    return labels, confidence, {
        "k": k,
        "min_comm_size": min_comm_size,
        "mutual": mutual,
        "n_isolated": int((degrees == 0).sum()),
    }


def run_method(
    method_id: str,
    X: np.ndarray,
    *,
    noise_mode: str = "background",
    seed: int = 0,
    persistence_measure: str = "distance",
    **kwargs,
) -> BaselineResult:
    """Run a density or multi-channel fusion baseline under ``mode="unknown_k"``.

    Parameters
    ----------
    method_id : str
        One of ``DENSITY_METHODS``.
    X : ndarray of shape (N, T, D) or (N, T)
        Input time-series panel.
    noise_mode : {"background", "assign"}, default "background"
        ``"background"`` retains noise/outliers as ``-1``; ``"assign"`` assigns ``-1``
        objects to the nearest cluster core point.
    seed : int, default 0
        Random seed (used for stochastic steps such as ``knn_leiden``).
    persistence_measure : {"distance", "size"}, default "distance"
        PLSCAN persistence measure for ``catch22_plscan``, ``scattering_plscan``, and ``snf_cluster``.
    **kwargs
        Optional method-specific hyperparameters.
    """
    if method_id not in DENSITY_METHODS:
        raise ValueError(f"Unknown method_id {method_id!r}; expected one of {DENSITY_METHODS}")
    if noise_mode not in NOISE_MODES:
        raise ValueError(f"Invalid noise_mode {noise_mode!r}; expected one of {NOISE_MODES}")
    if persistence_measure not in PERSISTENCE_MEASURES:
        raise ValueError(
            f"Invalid persistence_measure {persistence_measure!r}; expected one of {PERSISTENCE_MEASURES}"
        )

    panel = _as_3d_panel(X)
    with threadpool_limits(limits=1):
        started = time.perf_counter()
        if method_id == "catch22_hdbscan":
            labels, confidence, extra = _run_catch22_hdbscan(
                panel, noise_mode=noise_mode, kwargs=kwargs
            )
        elif method_id == "catch22_plscan":
            labels, confidence, extra = _run_catch22_plscan(
                panel,
                noise_mode=noise_mode,
                persistence_measure=persistence_measure,
                kwargs=kwargs,
            )
        elif method_id == "scattering_plscan":
            labels, confidence, extra = _run_scattering_plscan(
                panel,
                noise_mode=noise_mode,
                persistence_measure=persistence_measure,
            )
        elif method_id == "snf_cluster":
            labels, confidence, extra = _run_snf_cluster(
                panel,
                noise_mode=noise_mode,
                persistence_measure=persistence_measure,
                kwargs=kwargs,
            )
        else:
            labels, confidence, extra = _run_knn_leiden(
                panel, noise_mode=noise_mode, seed=seed, kwargs=kwargs
            )
        runtime_sec = float(time.perf_counter() - started)

    labels = np.asarray(labels, dtype=np.int64)
    confidence = np.asarray(confidence, dtype=np.float64)
    n_clusters = int(np.unique(labels[labels >= 0]).size)
    meta = {
        "method_id": method_id,
        "mode": "unknown_k",
        "noise_mode": noise_mode,
        "n_clusters": n_clusters,
        "confidence_scores": confidence,
        "seed": int(seed),
        **extra,
    }
    return BaselineResult(labels=labels, runtime_sec=runtime_sec, meta=meta)
