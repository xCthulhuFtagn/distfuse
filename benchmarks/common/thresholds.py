"""Label-free Stage 1 threshold selectors and internal density validity indices.

Provides precomputed-distance implementations of:

1. **DBCV** (Moulavi et al., SDM 2014): Density-Based Clustering Validation
   using per-cluster all-points core distances, internal MSTs, Density
   Sparseness of a Cluster (``DSC``), and Density Separation of a Pair of
   Clusters (``DSPC``).
2. **DISCO** (Beer et al., ``arXiv:2503.00127``, ICLR 2026): Density-based
   Internal Score for Clusterings with nOise, evaluating both clustered points
   (Silhouette on density-connectivity distances :math:`d_{dc}`) and noise
   points labeled ``-1`` (via ``min(p_sparse, p_far)``).
3. **Unified Stage 1 threshold selector API** (``select_stage1_thresholds``)
   supporting all 6 selectors: ``"plscan_distance"``, ``"plscan_size"``,
   ``"plscan_35log"``, ``"a5m"``, ``"dbcv"``, and ``"disco"``.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.metrics import silhouette_samples

from distfuse.cluster._stage1 import dense_hdbscan, dense_hdbscan_grid
from distfuse.cluster._stage1_auto import (
    FALLBACK,
    mcs_grid,
    ms_options,
    select_plscan,
    select_thresholds,
)
from distfuse.distances._storage import Scratch

ALL_SELECTORS: tuple[str, ...] = (
    "plscan_distance",
    "plscan_size",
    "plscan_35log",
    "a5m",
    "dbcv",
    "disco",
)

_EPS = 1e-12


def _validate_inputs(D: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize a symmetric ``(N, N)`` distance matrix and 1D labels."""
    dist = np.asarray(D, dtype=np.float64)
    if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
        raise ValueError(f"D must be a square 2D matrix, got shape {dist.shape}")
    n = dist.shape[0]
    if n == 0:
        raise ValueError("D must be non-empty")
    lab = np.asarray(labels, dtype=np.int64).ravel()
    if lab.shape[0] != n:
        raise ValueError(f"labels length ({lab.shape[0]}) does not match D shape ({n})")
    dist_sym = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist_sym, 0.0)
    return dist_sym, lab


def _all_points_core_distance(D_sub: np.ndarray, d_eff: float, eps: float = _EPS) -> np.ndarray:
    """Compute Moulavi et al. (2014) all-points core distance inside a cluster.

    For cluster :math:`C_i` with :math:`n_i = |C_i| \\ge 2`:

    .. math::
        a_{\\text{pts}}(o) = \\left(
            \\frac{1}{n_i - 1} \\sum_{p \\in C_i \\setminus \\{o\\}}
            \\left(\\frac{1}{\\max(D(o, p), \\varepsilon)}\\right)^{d_{\\text{eff}}}
        \\right)^{-1 / d_{\\text{eff}}}

    Distances are scaled by the minimum nonzero off-diagonal distance prior to
    exponentiation to prevent overflow/underflow for arbitrary ``d_eff > 0``.
    """
    n_i = D_sub.shape[0]
    D_safe = np.maximum(D_sub, eps)
    np.fill_diagonal(D_safe, 0.0)
    off_diag = ~np.eye(n_i, dtype=bool)
    scale = float(D_safe[off_diag].min())
    inv_scaled = np.zeros((n_i, n_i), dtype=np.float64)
    inv_scaled[off_diag] = (scale / D_safe[off_diag]) ** d_eff
    mean_inv = inv_scaled.sum(axis=1) / float(n_i - 1)
    return scale * (mean_inv ** (-1.0 / d_eff))


def dbcv_score(D: np.ndarray, labels: np.ndarray, *, d_eff: float = 1.0) -> float:
    """Compute Density-Based Clustering Validation (DBCV; Moulavi et al., SDM 2014).

    Parameters
    ----------
    D : array-like of shape (N, N)
        Precomputed symmetric pairwise distance matrix.
    labels : array-like of shape (N,)
        Cluster labels, with ``-1`` denoting noise points.
    d_eff : float, default=1.0
        Effective dimensionality exponent :math:`d` used in
        ``all_points_core_distance``. Must be strictly positive.

    Returns
    -------
    score : float
        DBCV index in ``[-1.0, 1.0]``. Returns ``-1.0`` if fewer than 2 valid
        clusters (of size ``>= 2``) exist or if all points are noise.

    References
    ----------
    Moulavi, D., Jaskowiak, P. A., Campello, R. J. G. B., Zimek, A., & Sander, J.
    (2014). Density-based clustering validation. In *Proceedings of the 2014 SIAM
    International Conference on Data Mining (SDM)*, pp. 839-847.
    """
    if d_eff <= 0:
        raise ValueError(f"d_eff must be > 0, got {d_eff}")
    D_sym, lab = _validate_inputs(D, labels)
    n = D_sym.shape[0]

    # Singletons have no internal MST edges; treat only |C_i| >= 2 as density clusters.
    cluster_indices = [
        np.flatnonzero(lab == cid)
        for cid in np.unique(lab)
        if cid != -1
    ]
    valid_clusters = [idx for idx in cluster_indices if len(idx) >= 2]
    if len(valid_clusters) < 2:
        return -1.0

    n_clusters = len(valid_clusters)
    dsc = np.empty(n_clusters, dtype=np.float64)
    internal_nodes: list[np.ndarray] = []
    internal_cores: list[np.ndarray] = []

    for i, idx_i in enumerate(valid_clusters):
        n_i = len(idx_i)
        D_ii = np.maximum(D_sym[np.ix_(idx_i, idx_i)], _EPS)
        np.fill_diagonal(D_ii, 0.0)

        core_i = _all_points_core_distance(D_ii, float(d_eff), eps=_EPS)
        mrd_ii = np.maximum(D_ii, np.maximum(core_i[:, None], core_i[None, :]))
        np.fill_diagonal(mrd_ii, 0.0)

        # Off-diagonal entries are >= _EPS > 0, so MST never drops zero-distance pairs.
        mst = minimum_spanning_tree(mrd_ii).tocoo()
        u = mst.row
        v = mst.col
        w = mst.data

        deg = np.bincount(np.concatenate([u, v]), minlength=n_i)
        is_internal = deg > 1
        internal_edge_mask = is_internal[u] & is_internal[v]

        if np.any(internal_edge_mask):
            dsc[i] = float(w[internal_edge_mask].max())
        elif len(w) > 0:
            dsc[i] = float(w.max())
        else:
            dsc[i] = 0.0

        node_mask = is_internal if np.any(is_internal) else np.ones(n_i, dtype=bool)
        internal_nodes.append(idx_i[node_mask])
        internal_cores.append(core_i[node_mask])

    # Pairwise Density Separation DSPC(C_i, C_j) over internal nodes of MST(C_i), MST(C_j).
    dspc = np.full((n_clusters, n_clusters), np.inf, dtype=np.float64)
    for i in range(n_clusters):
        nodes_i = internal_nodes[i]
        cores_i = internal_cores[i]
        for j in range(i + 1, n_clusters):
            nodes_j = internal_nodes[j]
            cores_j = internal_cores[j]
            D_ij = np.maximum(D_sym[np.ix_(nodes_i, nodes_j)], _EPS)
            mrd_ij = np.maximum(D_ij, np.maximum(cores_i[:, None], cores_j[None, :]))
            sep = float(mrd_ij.min())
            dspc[i, j] = sep
            dspc[j, i] = sep

    total = 0.0
    for i, idx_i in enumerate(valid_clusters):
        min_dspc = float(dspc[i].min())
        denom = max(min_dspc, float(dsc[i]))
        v_c = (min_dspc - float(dsc[i])) / denom if denom > 0.0 else 0.0
        total += (len(idx_i) / float(n)) * v_c
    return float(np.clip(total, -1.0, 1.0))


def _compute_core_and_dc(
    D_sym: np.ndarray, min_pts: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute core distances and full density-connectivity matrix ``dc_dists``.

    Matches ``DCTree`` / ``calculate_reachability_distance`` in Beer et al.
    (``arXiv:2503.00127``):

    1. Core distance :math:`\\kappa(x)` is the distance to the ``k_eff``-th
       nearest neighbor (including self, where ``k_eff = min(min_pts, N)``).
    2. Mutual reachability distance:
       :math:`d_m(x, y) = \\max(\\kappa(x), \\kappa(y), D(x, y))` for :math:`x \\neq y`,
       and ``0`` on the diagonal (for ``k_eff == 1``, :math:`d_m = D`).
    3. Density-connectivity distance :math:`d_{dc}(x, y)` is the minimax path
       distance on the MST of :math:`d_m`, computed via Kruskal's Union-Find
       over MST edges (shifting off-diagonal MST weights by ``+1.0`` before
       calling ``minimum_spanning_tree`` so zero-weight edges are never dropped).
    """
    n = D_sym.shape[0]
    k_eff = min(int(min_pts), n)
    if k_eff > 1:
        core_dists = np.partition(D_sym, k_eff - 1, axis=1)[:, k_eff - 1].astype(np.float64)
        mrd = np.maximum(D_sym, np.maximum(core_dists[:, None], core_dists[None, :]))
        np.fill_diagonal(mrd, 0.0)
    else:
        core_dists = np.zeros(n, dtype=np.float64)
        mrd = D_sym.copy()

    if n <= 1:
        return core_dists, np.zeros((n, n), dtype=np.float64)

    # Shift all off-diagonal weights by +1.0 (invariant for MST edge selection)
    # so scipy.sparse.csgraph.minimum_spanning_tree preserves zero-distance edges.
    mrd_shifted = mrd + 1.0
    np.fill_diagonal(mrd_shifted, 0.0)
    mst = minimum_spanning_tree(mrd_shifted).tocoo()
    u = mst.row
    v = mst.col
    w = mrd[u, v]

    order = np.argsort(w, kind="mergesort")
    u = u[order]
    v = v[order]
    w = w[order]

    parent = list(range(n))
    members: list[list[int]] = [[i] for i in range(n)]
    dc_dists = np.zeros((n, n), dtype=np.float64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, wt in zip(u, v, w):
        ra = _find(int(a))
        rb = _find(int(b))
        if ra == rb:
            continue
        la = members[ra]
        lb = members[rb]
        if len(la) < len(lb):
            ra, rb = rb, ra
            la, lb = lb, la
        dc_dists[np.ix_(la, lb)] = wt
        dc_dists[np.ix_(lb, la)] = wt
        la.extend(lb)
        members[rb] = []
        parent[rb] = ra

    return core_dists, dc_dists


def _disco_samples_from_precomputed(
    lab: np.ndarray,
    core_dists: np.ndarray,
    dc_dists: np.ndarray,
) -> np.ndarray:
    """Evaluate pointwise DISCO scores from precomputed ``core_dists`` and ``dc_dists``."""
    n = len(lab)
    label_set = set(lab.tolist())

    if label_set == {-1}:
        return np.full(n, -1.0, dtype=np.float64)
    if len(label_set) == 1:
        return np.zeros(n, dtype=np.float64)

    scores = np.empty(n, dtype=np.float64)
    noise_mask = lab == -1
    non_noise_mask = ~noise_mask
    cluster_ids = sorted(label_set - {-1})

    # Clustered points: p_cluster = Silhouette over dc_dists (excluding noise when >= 2 clusters).
    if len(cluster_ids) == 1 and -1 in label_set:
        # Single cluster + noise: treat each noise point as its own singleton for b(x).
        l_tmp = lab.copy()
        n_noise = int(noise_mask.sum())
        l_tmp[noise_mask] = np.arange(-1, -n_noise - 1, -1, dtype=np.int64)
        if len(set(l_tmp.tolist())) == n:
            scores[non_noise_mask] = 0.0
        else:
            scores[non_noise_mask] = silhouette_samples(
                dc_dists, l_tmp, metric="precomputed"
            )[non_noise_mask]
    else:
        non_noise_lab = lab[non_noise_mask]
        if len(cluster_ids) == len(non_noise_lab):
            scores[non_noise_mask] = 0.0
        else:
            non_noise_dc = dc_dists[np.ix_(non_noise_mask, non_noise_mask)]
            scores[non_noise_mask] = silhouette_samples(
                non_noise_dc, non_noise_lab, metric="precomputed"
            )

    # Noise points: min(p_sparse, p_far) against all clusters.
    if np.any(noise_mask):
        n_noise = int(noise_mask.sum())
        noise_core = core_dists[noise_mask]
        max_core_per_cluster = np.array(
            [core_dists[lab == cid].max() for cid in cluster_ids],
            dtype=np.float64,
        )

        p_sparse = np.full(n_noise, np.inf, dtype=np.float64)
        p_far = np.full(n_noise, np.inf, dtype=np.float64)

        for idx_c, cid in enumerate(cluster_ids):
            mc = max_core_per_cluster[idx_c]

            num_s = noise_core - mc
            den_s = np.maximum(noise_core, mc)
            ps_i = np.divide(num_s, den_s, out=np.zeros_like(num_s), where=den_s > 0.0)
            p_sparse = np.minimum(p_sparse, ps_i)

            min_dc_i = dc_dists[np.ix_(noise_mask, lab == cid)].min(axis=1)
            num_f = min_dc_i - mc
            den_f = np.maximum(min_dc_i, mc)
            pf_i = np.divide(num_f, den_f, out=np.zeros_like(num_f), where=den_f > 0.0)
            p_far = np.minimum(p_far, pf_i)

        scores[noise_mask] = np.minimum(p_sparse, p_far)

    return np.clip(scores, -1.0, 1.0)


def disco_samples(D: np.ndarray, labels: np.ndarray, *, min_pts: int = 5) -> np.ndarray:
    """Compute pointwise DISCO scores (Beer et al., ``arXiv:2503.00127``).

    For each object :math:`x \\in X`, DISCO defines :math:`\\rho(x) \\in [-1, 1]`:

    - **Clustered points** (:math:`l(x) \\neq -1`):
      Silhouette coefficient evaluated over the density-connectivity distance
      :math:`d_{dc}` (minimax path distance on the MST of the mutual-reachability
      graph with ``min_pts``):

      .. math::
          \\rho_{\\text{cluster}}(x) = \\frac{b(x) - a(x)}{\\max(a(x), b(x))}

      where :math:`a(x)` is the mean intra-cluster :math:`d_{dc}` and :math:`b(x)`
      is the minimum mean :math:`d_{dc}` to any other cluster (when only one
      cluster plus noise exists, each noise point acts as a singleton for
      :math:`b(x)`).

    - **Noise points** (:math:`l(x) = -1`):
      Evaluated explicitly against every cluster :math:`C_i` via:

      .. math::
          \\rho_{\\text{sparse}}(x) = \\min_{C_i}
          \\frac{\\kappa(x) - \\max_{y \\in C_i} \\kappa(y)}
               {\\max(\\kappa(x), \\max_{y \\in C_i} \\kappa(y))},
          \\qquad
          \\rho_{\\text{far}}(x) = \\min_{C_i}
          \\frac{\\min_{y \\in C_i} d_{dc}(x, y) - \\max_{y \\in C_i} \\kappa(y)}
               {\\max(\\min_{y \\in C_i} d_{dc}(x, y), \\max_{y \\in C_i} \\kappa(y))},

      with :math:`\\rho_{\\text{noise}}(x) = \\min(\\rho_{\\text{sparse}}(x), \\rho_{\\text{far}}(x))`.

    - **Edge cases**: all noise returns ``-1.0`` per sample; single cluster
      without noise returns ``0.0`` per sample.

    References
    ----------
    Beer, A., Krieger, L., Weber, P., Ritzert, M., Assent, I., & Plant, C.
    (2025). DISCO: Evaluating Density-based Clustering (Internal Evaluation of
    Density-Based Clusterings with Noise). *arXiv:2503.00127* (ICLR 2026).
    """
    if min_pts < 1:
        raise ValueError(f"min_pts must be >= 1, got {min_pts}")
    D_sym, lab = _validate_inputs(D, labels)
    label_set = set(lab.tolist())
    if label_set == {-1}:
        return np.full(len(lab), -1.0, dtype=np.float64)
    if len(label_set) == 1:
        return np.zeros(len(lab), dtype=np.float64)
    core_dists, dc_dists = _compute_core_and_dc(D_sym, int(min_pts))
    return _disco_samples_from_precomputed(lab, core_dists, dc_dists)


def disco_score(D: np.ndarray, labels: np.ndarray, *, min_pts: int = 5) -> float:
    """Compute global DISCO internal validity score (mean over all points).

    See :func:`disco_samples` for the exact equations from Beer et al.
    (``arXiv:2503.00127``).
    """
    return float(np.mean(disco_samples(D, labels, min_pts=min_pts)))


def select_stage1_thresholds(
    D: np.ndarray,
    selector: str,
    *,
    method: str = "eom",
    min_ms: int | None = None,
) -> dict[str, Any]:
    """Select Stage 1 HDBSCAN thresholds on a precomputed ``(N, N)`` distance matrix.

    Parameters
    ----------
    D : array-like of shape (N, N)
        Precomputed symmetric pairwise distance matrix.
    selector : {"plscan_distance", "plscan_size", "plscan_35log", "a5m", "dbcv", "disco"}
        Threshold selection strategy.
    method : {"eom", "leaf"}, default="eom"
        HDBSCAN cluster selection method used to extract labels.
    min_ms : int or None, default=None
        Optional lower bound on ``min_samples`` (passed to ``select_plscan`` or
        applied to ``ms_options(N)`` for ``dbcv``/``disco``).

    Returns
    -------
    result : dict
        Dictionary with keys:
        ``selector``, ``min_cluster_size``, ``min_samples``, ``labels`` (``int64``),
        ``score`` (float), ``n_clusters`` (int), ``core_fraction`` (float),
        ``reliable`` (bool), ``runtime_sec`` (float), ``meta`` (dict).
    """
    if selector not in ALL_SELECTORS:
        raise ValueError(f"Unknown selector {selector!r}; expected one of {ALL_SELECTORS}")

    dist = np.asarray(D)
    if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
        raise ValueError(f"D must be a square 2D matrix, got shape {dist.shape}")
    n = dist.shape[0]
    if n == 0:
        raise ValueError("D must be non-empty")

    started = time.perf_counter()

    with Scratch(n=n) as scratch:
        if selector in ("plscan_distance", "plscan_size", "plscan_35log"):
            mode_map = {
                "plscan_distance": "distance",
                "plscan_size": "size",
                "plscan_35log": "plscan_35log",
            }
            info, raw_labels = select_plscan(
                dist,
                scratch,
                mode=mode_map[selector],
                method=method,
                min_ms=min_ms,
            )
            labels = np.asarray(raw_labels, dtype=np.int64)
            mcs = int(info["min_cluster_size"])
            ms = int(info["min_samples"])
            score = float(info["persistence"])
            reliable = bool(info["reliable"])
            n_clusters = int(len(set(labels.tolist()) - {-1}))
            core_fraction = float((labels != -1).mean())
            meta = {
                "proposed": info["proposed"],
                "persistence": float(info["persistence"]),
                "persistence_measure": info["persistence_measure"],
                "curves": info["curves"],
            }

        elif selector == "a5m":
            info = select_thresholds(dist, scratch)
            mcs = int(info["min_cluster_size"])
            ms = int(info["min_samples"])
            labels = np.asarray(
                dense_hdbscan(dist, mcs, ms, scratch, method=method),
                dtype=np.int64,
            )
            score = float(info["plateau"])
            reliable = bool(info["reliable"])
            n_clusters = int(len(set(labels.tolist()) - {-1}))
            core_fraction = float((labels != -1).mean())
            meta = {
                "proposed": info["proposed"],
                "plateau": int(info["plateau"]),
                "null_core_fraction": info["null_core_fraction"],
                "curves": info["curves"],
            }

        else:
            # "dbcv" or "disco": sweep ms_options(N) x mcs_grid(N) via dense_hdbscan_grid.
            grid = mcs_grid(n)
            base_ms = ms_options(n)
            if min_ms is not None:
                ms_pool = sorted({max(int(m), int(min_ms)) for m in base_ms})
            else:
                ms_pool = base_ms

            D_sym = 0.5 * (np.asarray(dist, dtype=np.float64) + np.asarray(dist, dtype=np.float64).T)
            np.fill_diagonal(D_sym, 0.0)
            if selector == "disco":
                core_dists, dc_dists = _compute_core_and_dc(D_sym, 5)
                scorer = lambda lab: float(
                    np.mean(_disco_samples_from_precomputed(lab, core_dists, dc_dists))
                )
            else:
                scorer = lambda lab: dbcv_score(D_sym, lab)

            best: dict[str, Any] | None = None
            candidates: list[dict[str, Any]] = []

            for ms_val in ms_pool:
                parts = dense_hdbscan_grid(dist, grid, ms_val, scratch, method=method)
                for mcs_val, part in zip(grid, parts):
                    part_i64 = np.asarray(part, dtype=np.int64)
                    k = int(len(set(part_i64.tolist()) - {-1}))
                    if k < 2:
                        candidates.append(
                            {
                                "ms": int(ms_val),
                                "mcs": int(mcs_val),
                                "n_clusters": k,
                                "score": None,
                            }
                        )
                        continue
                    sc = float(scorer(part_i64))
                    candidates.append(
                        {
                            "ms": int(ms_val),
                            "mcs": int(mcs_val),
                            "n_clusters": k,
                            "score": sc,
                        }
                    )
                    key = (sc, int(ms_val), -int(mcs_val))
                    if best is None or key > best["key"]:
                        best = {
                            "key": key,
                            "ms": int(ms_val),
                            "mcs": int(mcs_val),
                            "score": sc,
                            "labels": part_i64,
                            "n_clusters": k,
                        }

            if best is not None:
                mcs = best["mcs"]
                ms = best["ms"]
                labels = best["labels"]
                score = best["score"]
                n_clusters = best["n_clusters"]
                reliable = True
            else:
                mcs, ms = FALLBACK
                labels = np.asarray(
                    dense_hdbscan(dist, mcs, ms, scratch, method=method),
                    dtype=np.int64,
                )
                score = float(scorer(labels))
                n_clusters = int(len(set(labels.tolist()) - {-1}))
                reliable = False

            core_fraction = float((labels != -1).mean())
            meta = {
                "grid": list(grid),
                "ms_pool": list(ms_pool),
                "candidates": candidates,
                "fallback": FALLBACK,
            }

    return {
        "selector": selector,
        "min_cluster_size": int(mcs),
        "min_samples": int(ms),
        "labels": labels,
        "score": float(score),
        "n_clusters": int(n_clusters),
        "core_fraction": float(core_fraction),
        "reliable": bool(reliable),
        "runtime_sec": float(time.perf_counter() - started),
        "meta": meta,
    }
