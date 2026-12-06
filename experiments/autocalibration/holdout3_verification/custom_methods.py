"""Picklable DistFuse selector and paired min_ms wrappers for holdout3 verification.

Frozen commit: ``v0.4.1-paper-freeze`` (``c384a42``).
Does NOT modify ``distfuse/`` or ``benchmarks/common/``; invokes the exact frozen
public APIs and threshold selectors from ``benchmarks/common/thresholds.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

import distfuse
from benchmarks.common.thresholds import select_stage1_thresholds
from distfuse.cluster._background import background_rule as apply_background_rule
from distfuse.cluster._background import three_valued
from distfuse.cluster._stage1_auto import select_plscan
from distfuse.distances import DistanceMatrices
from distfuse.distances._storage import Scratch


def run_distlagfuse_selector(
    X: np.ndarray,
    *,
    noise_mode: str = "background",
    selector: str = "dbcv",
    **kwargs: Any,
) -> np.ndarray:
    """Run DistLagFuse with a specified Stage-1 threshold selector (DBCV, DISCO, A5m, legacy 30/10)."""
    del kwargs
    noise = "assign" if noise_mode in ("assign", "none") else "background"
    bg_rule = None if noise == "assign" else "LR"
    sel = str(selector)

    if sel == "a5m":
        bg_mcs: Any = "a5m" if noise == "background" else 30
        bg_ms: Any = "a5m" if noise == "background" else 10
        est = distfuse.DistLagFuse(
            min_cluster_size="a5m",
            min_samples="a5m",
            background_min_cluster_size=bg_mcs,
            background_min_samples=bg_ms,
            noise=noise,
            background_rule=bg_rule,
            blas_threads=1,
        )
        return np.asarray(est.fit_predict(X), dtype=np.int64)

    if sel == "legacy_30_10":
        est = distfuse.DistLagFuse(
            min_cluster_size=30,
            min_samples=10,
            background_min_cluster_size=30,
            background_min_samples=10,
            noise=noise,
            background_rule=bg_rule,
            blas_threads=1,
        )
        return np.asarray(est.fit_predict(X), dtype=np.int64)

    if sel in ("dbcv", "disco"):
        need_views = noise == "background"
        with DistanceMatrices(views=need_views, blas_threads=1).fit_transform(X) as dist:
            fused = np.asarray(dist.fused, dtype=np.float64)
            sel_res = select_stage1_thresholds(fused, selector=sel, method="eom", min_ms=None)
            mcs = int(sel_res["min_cluster_size"])
            ms = int(sel_res["min_samples"])
            est = distfuse.DistLagFuse(
                distance="precomputed",
                min_cluster_size=mcs,
                min_samples=ms,
                background_min_cluster_size=mcs,
                background_min_samples=ms,
                noise=noise,
                background_rule=bg_rule,
                blas_threads=1,
            ).fit(dist)
            return np.asarray(est.labels_, dtype=np.int64)

    raise ValueError(f"Unsupported selector={sel!r}")


def run_distlagfuse_minms3(
    X: np.ndarray,
    *,
    noise_mode: str = "background",
    **kwargs: Any,
) -> np.ndarray:
    """Paired comparator for models.py:193 min_ms scaling: fixed per-view min_ms=3 on D >= 2."""
    del kwargs
    if noise_mode in ("assign", "none"):
        est = distfuse.DistLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            noise="assign",
            background_rule=None,
            blas_threads=1,
        )
        return np.asarray(est.fit_predict(X), dtype=np.int64)

    n = int(len(X))
    with DistanceMatrices(views=True, blas_threads=1).fit_transform(X) as dist:
        est = distfuse.DistLagFuse(
            distance="precomputed",
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            noise="background",
            background_rule=None,
            blas_threads=1,
        ).fit(dist)
        unanimous = np.ones(n, dtype=bool)
        with Scratch(None, n, copies=2) as scratch:
            for ch_name in dist.view_channels:
                _, v_lab = select_plscan(
                    dist.views[ch_name],
                    scratch,
                    mode="auto",
                    method="eom",
                    min_ms=3,
                    persistence_measure="distance",
                )
                unanimous &= np.asarray(v_lab, dtype=np.int64) < 0
        lab_lr, src_lr = apply_background_rule(
            np.asarray(est.partition_, dtype=np.int64),
            np.asarray(est.source_, dtype=object),
            unanimous,
            "LR",
        )
        return np.asarray(three_valued(lab_lr, src_lr), dtype=np.int64)
