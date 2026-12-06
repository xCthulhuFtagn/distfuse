#!/usr/bin/env python3
"""Phase 4.1: Strict one-shot confirming verification on the untouched ``holdout3`` split.

Frozen configuration: ``v0.4.1-paper-freeze`` (commit ``c384a42``).
Evaluates the exact frozen default ``DistLagFuse`` (``min_cluster_size="auto"``,
``min_samples="auto"``, ``persistence_measure="distance"``, ``models.py:193 min_ms``
scaling on ``D >= 2``, ``noise="assign"`` on clean / ``noise="background"`` with
``background_rule="LR"`` on background runs) ONCE with zero re-tuning across three
``holdout3`` blocks:

1. Synthetic ``holdout3`` (``SYNTH_HOLDOUT3_SEEDS = 202699001..202699005``, 5 seeds):
   - ``HIST-1D`` (bg/nobg), ``HIST-2D`` (bg/nobg),
     ``D-sweep shared`` & ``distractor`` (``D in {1,2,4,8,16}``, bg/nobg),
     ``N-sweep`` (``npc in {5,10,20,40,80}``, bg/nobg),
     ``imbalance_20_1`` (+20% bg), ``noncyclic_shift_J20`` (bg/nobg).
   - Frozen ``DistLagFuse (PLSCAN dist)`` vs selectors (``PLSCAN size``, ``DBCV``,
     ``DISCO``, ``A5m``, ``legacy 30/10``) and baselines (``catch22_plscan``,
     ``kmeans_znorm``).
   - Paired ``min_ms`` check (``models.py:193`` vs fixed ``min_ms=3``) on all
     ``D >= 2`` synthetic ``holdout3`` ``bg`` scenarios.
2. UEA ``holdout3`` (6 unseen datasets: ``Epilepsy``, ``ERing``, ``LSST``,
   ``HandMovementDirection``, ``FingerMovements``, ``Heartbeat``):
   - Clean (``seed=0``) + Scale stress (``SCALE_SEED_HOLDOUT3=904`` on clean).
   - ``+30%`` background (``ood`` via ``DONORS_UEA_HOLDOUT3``, ``iaaft``,
     ``singletons`` via Level-1 ``DONORS_UEA_HOLDOUT3`` + Level-2
     ``DONORS_UCR_HOLDOUT3 + SINGLETON_EXTRA_HOLDOUT3``) across
     ``INJECTION_SEEDS_HOLDOUT3 = [901, 902, 903]`` (``kshape``/``kasba`` on seed ``901``).
3. UCR ``holdout3`` (6 unseen datasets: ``MedicalImages``, ``ChlorineConcentration``,
   ``Ham``, ``Fish``, ``Earthquakes``, ``Haptics``):
   - Clean (``seed=0``) + ``+30%`` background (``ood`` via ``DONORS_UCR_HOLDOUT3``,
     ``iaaft``, ``singletons`` via ``DONORS_UCR_HOLDOUT3 + SINGLETON_EXTRA_HOLDOUT3``)
     across ``INJECTION_SEEDS_HOLDOUT3 = [901, 902, 903]`` (``kshape``/``kasba`` on seed ``901``).

Enforces:
- Single-threaded BLAS/OpenMP/Numba (``OPENBLAS_NUM_THREADS=1`` etc. + ``threadpool_limits(1)``).
- Resumable disk cache under ``experiments/autocalibration/holdout3_verification/cache/``.
- Symmetric two-stage timeout policy (Pass 1 ``600.0s`` -> Pass 2 ``7200.0s``) and
  ``apply_timeout_cap(..., 7200.0)`` before artifact generation.
"""

from __future__ import annotations

import os

for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_var] = "1"

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

RESULTS_DIR = EXP_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = EXP_DIR / "cache"
TMP_DIR = CACHE_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
for _tmp_var in ("TMPDIR", "TEMP", "TMP"):
    os.environ[_tmp_var] = str(TMP_DIR)

import distfuse
from distfuse.datasets import synthetic as syn
from benchmarks.common.background import (
    apply_scale_stress,
    inject_background,
    load_ood_donor,
)
from benchmarks.common.baselines_ts import TS_BASELINE_METHODS
from benchmarks.common.datasets import (
    DONORS_UCR_HOLDOUT3,
    DONORS_UEA_HOLDOUT3,
    INJECTION_SEEDS_HOLDOUT3,
    SCALE_SEED_HOLDOUT3,
    SINGLETON_EXTRA_HOLDOUT3,
    SYNTH_HOLDOUT3_SEEDS,
    UCR_HOLDOUT3,
    UEA_HOLDOUT3,
    load_ucr,
    load_uea,
)
from benchmarks.common.runner import (
    BenchmarkRunner,
    apply_timeout_cap,
    make_cache_key,
    write_metrics_json,
    write_summary_csv,
)
from benchmarks.common.stats import (
    friedman_wilcoxon_holm,
    paired_wilcoxon,
    plot_cd_diagram,
    sign_test,
)
from custom_methods import run_distlagfuse_minms3, run_distlagfuse_selector

BENCHMARK_ID = "holdout3_verification"
SPLIT = "holdout3"
FROZEN_GIT_TAG = "v0.4.1-paper-freeze"
BG_TYPES: tuple[str, ...] = ("ood", "iaaft", "singletons")
IMBALANCE_SIZES: tuple[int, ...] = (10, 12, 16, 22, 30, 42, 60, 90, 135, 200)

# Exact duplicate synthetic scenarios excluded from paired p-value counts to prevent double counting:
# - synth/D-sweep/distractor/D=1 is identical to synth/D-sweep/shared/D=1
# - synth/N-sweep/npc=40 is identical to synth/D-sweep/shared/D=2
SYNTH_DUPLICATE_IDS: frozenset[str] = frozenset(
    {
        "synth/D-sweep/distractor/D=1",
        "synth/N-sweep/npc=40",
    }
)

# Canonical method labels for plots & tables
METHOD_LABELS: dict[str, str] = {
    "distlagfuse_plscan_dist_assign": "DistLagFuse (PLSCAN dist)",
    "distlagfuse_plscan_dist_lr": "DistLagFuse (PLSCAN dist+LR)",
    "distlagfuse_plscan_dist_lr_minms3": "DistLagFuse (min_ms=3)",
    "distlagfuse_plscan_size_assign": "DistLagFuse (PLSCAN size)",
    "distlagfuse_plscan_size_lr": "DistLagFuse (PLSCAN size+LR)",
    "distlagfuse_dbcv_assign": "DistLagFuse (DBCV)",
    "distlagfuse_dbcv_lr": "DistLagFuse (DBCV+LR)",
    "distlagfuse_disco_assign": "DistLagFuse (DISCO)",
    "distlagfuse_disco_lr": "DistLagFuse (DISCO+LR)",
    "distlagfuse_a5m_assign": "DistLagFuse (A5m)",
    "distlagfuse_a5m_lr": "DistLagFuse (A5m+LR)",
    "distlagfuse_legacy_30_10_assign": "DistLagFuse (30/10)",
    "distlagfuse_legacy_30_10_lr": "DistLagFuse (30/10+LR)",
    "distlabellagfuse_plscan_dist": "DistLabelLagFuse",
    "catch22_plscan": "catch22 + PLSCAN",
    "catch22_hdbscan": "catch22 + HDBSCAN",
    "scattering_plscan": "Scattering + PLSCAN",
    "knn_leiden": "kNN + Leiden",
    "kmeans_znorm": "k-means (z-norm)",
    "kshape": "k-Shape",
    "kasba": "KASBA",
}

# Unified method family name across bg (_lr) and nobg (_assign) for pooled synthetic comparisons
SYNTH_FAMILY_MAP: dict[str, str] = {
    "distlagfuse_plscan_dist_lr": "DistLagFuse (PLSCAN dist)",
    "distlagfuse_plscan_dist_assign": "DistLagFuse (PLSCAN dist)",
    "distlagfuse_plscan_size_lr": "DistLagFuse (PLSCAN size)",
    "distlagfuse_plscan_size_assign": "DistLagFuse (PLSCAN size)",
    "distlagfuse_dbcv_lr": "DistLagFuse (DBCV)",
    "distlagfuse_dbcv_assign": "DistLagFuse (DBCV)",
    "distlagfuse_disco_lr": "DistLagFuse (DISCO)",
    "distlagfuse_disco_assign": "DistLagFuse (DISCO)",
    "distlagfuse_a5m_lr": "DistLagFuse (A5m)",
    "distlagfuse_a5m_assign": "DistLagFuse (A5m)",
    "distlagfuse_legacy_30_10_lr": "DistLagFuse (30/10)",
    "distlagfuse_legacy_30_10_assign": "DistLagFuse (30/10)",
    "catch22_plscan": "catch22 + PLSCAN",
    "kmeans_znorm": "k-means (z-norm)",
}

SYNTH_CORE_FAMILIES: tuple[str, ...] = (
    "DistLagFuse (PLSCAN dist)",
    "DistLagFuse (PLSCAN size)",
    "DistLagFuse (DBCV)",
    "DistLagFuse (DISCO)",
    "DistLagFuse (A5m)",
    "DistLagFuse (30/10)",
    "catch22 + PLSCAN",
    "k-means (z-norm)",
)

UEA_CLEAN_METHODS: tuple[tuple[str, str], ...] = (
    ("distlagfuse_plscan_dist_assign", "assign"),
    ("distlabellagfuse_plscan_dist", "assign"),
    ("distlagfuse_plscan_size_assign", "assign"),
    ("distlagfuse_dbcv_assign", "assign"),
    ("distlagfuse_disco_assign", "assign"),
    ("catch22_plscan", "assign"),
    ("scattering_plscan", "assign"),
    ("knn_leiden", "assign"),
    ("kmeans_znorm", "none"),
    ("kshape", "none"),
    ("kasba", "none"),
)

UEA_SCALE_METHODS: tuple[tuple[str, str], ...] = (
    ("distlagfuse_plscan_dist_assign", "assign"),
    ("distlabellagfuse_plscan_dist", "assign"),
    ("catch22_plscan", "assign"),
    ("scattering_plscan", "assign"),
    ("knn_leiden", "assign"),
    ("kmeans_znorm", "none"),
    ("kshape", "none"),
    ("kasba", "none"),
)

UEA_BG_SCALABLE_METHODS: tuple[tuple[str, str], ...] = (
    ("distlagfuse_plscan_dist_lr", "background"),
    ("distlabellagfuse_plscan_dist", "background"),
    ("distlagfuse_plscan_size_lr", "background"),
    ("distlagfuse_dbcv_lr", "background"),
    ("distlagfuse_disco_lr", "background"),
    ("catch22_plscan", "background"),
    ("catch22_hdbscan", "background"),
    ("scattering_plscan", "background"),
    ("knn_leiden", "background"),
    ("kmeans_znorm", "none"),
)

UEA_BG_HEAVY_METHODS: tuple[tuple[str, str], ...] = (
    ("kshape", "none"),
    ("kasba", "none"),
)

UCR_CLEAN_METHODS: tuple[tuple[str, str], ...] = (
    ("distlagfuse_plscan_dist_assign", "assign"),
    ("distlagfuse_plscan_size_assign", "assign"),
    ("distlagfuse_dbcv_assign", "assign"),
    ("distlagfuse_disco_assign", "assign"),
    ("catch22_plscan", "assign"),
    ("kmeans_znorm", "none"),
    ("kshape", "none"),
    ("kasba", "none"),
)

UCR_BG_SCALABLE_METHODS: tuple[tuple[str, str], ...] = (
    ("distlagfuse_plscan_dist_lr", "background"),
    ("distlagfuse_plscan_size_lr", "background"),
    ("distlagfuse_dbcv_lr", "background"),
    ("distlagfuse_disco_lr", "background"),
    ("catch22_plscan", "background"),
    ("catch22_hdbscan", "background"),
    ("kmeans_znorm", "none"),
)

UCR_BG_HEAVY_METHODS: tuple[tuple[str, str], ...] = (
    ("kshape", "none"),
    ("kasba", "none"),
)


# ---------------------------------------------------------------------------
# Synthetic holdout3 generators (matching Phase 2.1 & 2.2 verbatim)
# ---------------------------------------------------------------------------


def make_imbalance_dataset(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """10 signal classes [10..200] (N_sig=617) + 20% bg (N_bg=154), D=2, T=500."""
    rs = np.random.RandomState(seed)
    data: list[np.ndarray] = []
    labels: list[int] = []
    for cid, n_c in enumerate(IMBALANCE_SIZES):
        typ = cid % syn.N_TYPES
        variant = cid // syn.N_TYPES
        for _ in range(n_c):
            ch0 = syn.noisy(syn.SHAPES[typ](variant), rs)
            ch1 = syn.noisy(syn.SHAPES[(typ + 1) % syn.N_TYPES](variant), rs)
            data.append(np.column_stack([ch0, ch1]))
            labels.append(cid)
    n_sig = len(labels)
    n_bg = int(round(n_sig * 0.20 / 0.80))
    for _ in range(n_bg):
        data.append(np.column_stack([syn.background(rs), syn.background(rs)]))
        labels.append(-1)
    X = np.array(data, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    order = rs.permutation(len(y))
    return X[order], y[order]


def _extended_shape(typ: int, variant: int, j_max: int = 20, length: int = 500) -> np.ndarray:
    t = np.arange(-j_max, length + j_max, dtype=float)
    L = float(length)
    ph = syn.PHASES[variant]
    if typ == 0:
        return (
            0.3 * np.exp(1.5 * t / L)
            + 0.2 * np.sin(2 * np.pi * t / 80.0 + ph) * (1 + t / L)
            + 0.1 * np.sin(2 * np.pi * t / 13.0 + 1.3 * ph)
        )
    if typ == 1:
        return (
            0.3 * np.exp(1.5 * (1 - t / L))
            + 0.2 * np.sin(2 * np.pi * t / 70.0 + ph) * (2 - t / L)
            + 0.1 * np.sin(2 * np.pi * t / 11.0 + 1.3 * ph)
        )
    if typ == 2:
        return (
            1.0
            + 0.6 * np.sin(2 * np.pi * t / 52.0 + ph)
            + 0.25 * np.sin(2 * np.pi * t / 26.0 + 0.7 * ph)
            + 0.15 * np.sin(2 * np.pi * t / 4.3)
            + 0.3 * t / L
        )
    if typ == 3:
        p1, p2, p3, a1, a2, a3 = syn.BURST_EVENTS[variant]
        return (
            0.2
            + a1 * np.exp(-0.5 * ((t - p1) / 22.0) ** 2)
            + a2 * np.exp(-0.5 * ((t - p2) / 30.0) ** 2)
            + a3 * np.exp(-0.5 * ((t - p3) / 18.0) ** 2)
            + 0.1 * np.sin(2 * np.pi * t / 10.0)
        )
    if typ == 4:
        t1, t2 = syn.REGIME_SWITCHES[variant]
        r1 = 0.5 + 0.3 * np.sin(2 * np.pi * t / 30.0)
        r2 = 1.2 + 0.5 * np.sin(2 * np.pi * t / 15.0)
        r3 = 0.8 + 0.2 * np.sin(2 * np.pi * t / 45.0)
        s1 = 1 / (1 + np.exp(-0.1 * (t - t1)))
        s2 = 1 / (1 + np.exp(-0.1 * (t - t2)))
        return r1 * (1 - s1) + r2 * s1 * (1 - s2) + r3 * s2
    raise ValueError(f"Unknown typ={typ}")


def make_noncyclic_shift_dataset(
    jitter_max: int,
    seed: int,
    *,
    with_bg: bool = True,
    n_classes: int = 10,
    n_per_class: int = 30,
    j_max_ext: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-cyclic temporal shifts via cropping from extended horizon T_ext=540 (NO np.roll)."""
    rs = np.random.RandomState(seed)
    T = syn.T
    data: list[np.ndarray] = []
    labels: list[int] = []
    for cid in range(n_classes):
        typ = cid % syn.N_TYPES
        variant = cid // syn.N_TYPES
        ext0 = _extended_shape(typ, variant, j_max=j_max_ext, length=T)
        ext1 = _extended_shape((typ + 1) % syn.N_TYPES, variant, j_max=j_max_ext, length=T)
        for _ in range(n_per_class):
            s0 = int(rs.randint(-jitter_max, jitter_max + 1)) if jitter_max > 0 else 0
            s1 = int(rs.randint(-jitter_max, jitter_max + 1)) if jitter_max > 0 else 0
            b0 = ext0[j_max_ext - s0 : j_max_ext - s0 + T]
            b1 = ext1[j_max_ext - s1 : j_max_ext - s1 + T]
            ch0 = syn.noisy(b0, rs, jitter=0.0)
            ch1 = syn.noisy(b1, rs, jitter=0.0)
            data.append(np.column_stack([ch0, ch1]))
            labels.append(cid)
    if with_bg:
        n_sig = len(labels)
        n_bg = int(round(n_sig * 0.20 / 0.80))
        for _ in range(n_bg):
            data.append(np.column_stack([syn.background(rs), syn.background(rs)]))
            labels.append(-1)
    X = np.array(data, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    order = rs.permutation(len(y))
    return X[order], y[order]


def build_synthetic_scenarios() -> list[dict[str, Any]]:
    """Build exact Phase 2 synthetic holdout3 scenario list."""
    scenarios: list[dict[str, Any]] = []
    for d in (1, 2):
        scenarios.append(
            {"dataset_id": f"synth/HIST-{d}D", "kind": "hist", "D": d, "bg_modes": ("bg", "nobg")}
        )
    for sc in ("shared", "distractor"):
        for d in (1, 2, 4, 8, 16):
            scenarios.append(
                {
                    "dataset_id": f"synth/D-sweep/{sc}/D={d}",
                    "kind": "d_sweep",
                    "scenario": sc,
                    "D": d,
                    "bg_modes": ("bg", "nobg"),
                }
            )
    for npc in (5, 10, 20, 40, 80):
        scenarios.append(
            {
                "dataset_id": f"synth/N-sweep/npc={npc}",
                "kind": "n_sweep",
                "npc": npc,
                "D": 2,
                "bg_modes": ("bg", "nobg"),
            }
        )
    scenarios.append(
        {
            "dataset_id": "synth/imbalance_20_1",
            "kind": "imbalance_20_1",
            "D": 2,
            "bg_modes": ("bg",),
        }
    )
    scenarios.append(
        {
            "dataset_id": "synth/noncyclic_shift_J20",
            "kind": "noncyclic_shift",
            "jitter_max": 20,
            "D": 2,
            "bg_modes": ("bg", "nobg"),
        }
    )
    return scenarios


def generate_synthetic(spec: dict[str, Any], seed: int, bg_mode: str) -> tuple[np.ndarray, np.ndarray]:
    if seed not in SYNTH_HOLDOUT3_SEEDS:
        raise ValueError(f"Seed {seed} is not in SYNTH_HOLDOUT3_SEEDS!")
    kind = spec["kind"]
    if kind == "hist":
        X, y = syn.make_hist(spec["D"], seed)
        if bg_mode == "nobg":
            keep = y >= 0
            X, y = X[keep], y[keep]
    elif kind == "d_sweep":
        X, y = syn.make_scaling(spec["D"], spec["scenario"], seed, n_per_class=40)
        if bg_mode == "nobg":
            keep = y >= 0
            X, y = X[keep], y[keep]
    elif kind == "n_sweep":
        X, y = syn.make_scaling(2, "shared", seed, n_per_class=spec["npc"])
        if bg_mode == "nobg":
            keep = y >= 0
            X, y = X[keep], y[keep]
    elif kind == "imbalance_20_1":
        X, y = make_imbalance_dataset(seed)
    elif kind == "noncyclic_shift":
        X, y = make_noncyclic_shift_dataset(spec["jitter_max"], seed, with_bg=(bg_mode == "bg"))
    else:
        raise ValueError(f"Unknown synthetic kind={kind!r}")
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64)


# ---------------------------------------------------------------------------
# Method dispatch helper
# ---------------------------------------------------------------------------


def _method_dispatch(method_id: str, *, timeout_sec: float) -> tuple[Any, dict[str, Any]]:
    """Return (method_fn, method_kwargs) for custom or registered methods."""
    if method_id in ("distlagfuse_dbcv_assign", "distlagfuse_dbcv_lr"):
        return run_distlagfuse_selector, {"selector": "dbcv"}
    if method_id in ("distlagfuse_disco_assign", "distlagfuse_disco_lr"):
        return run_distlagfuse_selector, {"selector": "disco"}
    if method_id in ("distlagfuse_a5m_assign", "distlagfuse_a5m_lr"):
        return run_distlagfuse_selector, {"selector": "a5m"}
    if method_id in ("distlagfuse_legacy_30_10_assign", "distlagfuse_legacy_30_10_lr"):
        return run_distlagfuse_selector, {"selector": "legacy_30_10"}
    if method_id == "distlagfuse_plscan_dist_lr_minms3":
        return run_distlagfuse_minms3, {}
    if method_id in TS_BASELINE_METHODS:
        return None, {"timeout_sec": float(timeout_sec)}
    return None, {}


def _mk_task(
    *,
    X: np.ndarray,
    y: np.ndarray,
    dataset_id: str,
    bg_type: str,
    bg_fraction_target: float,
    n_bg_target: int | None = None,
    scale_stress: bool = False,
    seed: int = 0,
    method_id: str,
    mode: str = "unknown_k",
    noise_mode: str,
    timeout_sec: float,
) -> dict[str, Any]:
    m_fn, m_kw = _method_dispatch(method_id, timeout_sec=timeout_sec)
    return {
        "X": X,
        "y_true": y,
        "dataset_id": dataset_id,
        "split": SPLIT,
        "method_id": method_id,
        "method_fn": m_fn,
        "method_kwargs": m_kw,
        "bg_type": bg_type,
        "bg_fraction_target": float(bg_fraction_target),
        "n_bg_target": n_bg_target,
        "scale_stress": bool(scale_stress),
        "seed": int(seed),
        "mode": mode,
        "noise_mode": noise_mode,
    }


# ---------------------------------------------------------------------------
# Holdout3 donor pools (strictly holdout3 only, allow_holdout3=True)
# ---------------------------------------------------------------------------


def build_holdout3_singleton_pools() -> tuple[
    dict[tuple[str, int], np.ndarray],
    dict[tuple[str, int], np.ndarray],
    dict[str, Any],
]:
    """Build strictly isolated holdout3 singleton pools for UCR (1D) and UEA (L1+L2)."""
    ucr_pool: dict[tuple[str, int], np.ndarray] = {}
    donor_inventory: dict[str, Any] = {"uea_donors": {}, "ucr_donors": {}}

    for ds_name in DONORS_UCR_HOLDOUT3 + SINGLETON_EXTRA_HOLDOUT3:
        bundle = load_ucr(ds_name, allow_holdout3=True)
        donor_inventory["ucr_donors"][ds_name] = {
            "shape": list(bundle.X.shape),
            "n_classes": int(bundle.meta["n_classes"]),
            "pool_role": "ood+singletons" if ds_name in DONORS_UCR_HOLDOUT3 else "singletons_extra",
        }
        for cls_id in np.unique(bundle.y):
            if cls_id >= 0:
                ucr_pool[(ds_name, int(cls_id))] = bundle.X[bundle.y == cls_id]

    uea_pool: dict[tuple[str, int], np.ndarray] = dict(ucr_pool)  # Level 2 (1D tuples)
    for ds_name in DONORS_UEA_HOLDOUT3:
        bundle = load_uea(ds_name, allow_holdout3=True)
        donor_inventory["uea_donors"][ds_name] = {
            "shape": list(bundle.X.shape),
            "n_classes": int(bundle.meta["n_classes"]),
            "pool_role": "ood+singletons_tier1",
        }
        for cls_id in np.unique(bundle.y):
            if cls_id >= 0:
                uea_pool[(ds_name, int(cls_id))] = bundle.X[bundle.y == cls_id]

    donor_inventory["ucr_singleton_k_pool"] = int(len(ucr_pool))
    donor_inventory["uea_singleton_k_pool_tier1"] = int(
        sum(1 for arr in uea_pool.values() if arr.shape[2] >= 2)
    )
    donor_inventory["uea_singleton_k_pool_total"] = int(len(uea_pool))
    return uea_pool, ucr_pool, donor_inventory


# ---------------------------------------------------------------------------
# Block task builders & execution (Pass 1 600s -> Pass 2 7200s)
# ---------------------------------------------------------------------------


def _run_tasks_two_stage(
    tasks: list[dict[str, Any]],
    *,
    label: str,
    outer_workers: int,
    pass1_timeout: float,
    pass2_timeout: float,
    skip_pass2: bool,
) -> list[dict[str, Any]]:
    runner_p1 = BenchmarkRunner(
        benchmark_id=BENCHMARK_ID,
        split=SPLIT,
        cache_dir=CACHE_DIR,
        timeout_sec=float(pass1_timeout),
        outer_workers=int(outer_workers),
    )
    with threadpool_limits(limits=1):
        recs = runner_p1.run_many(tasks)

    n_ok = sum(1 for r in recs if r["status"] == "ok")
    n_to = sum(1 for r in recs if r["status"] == "timeout")
    n_err = len(recs) - n_ok - n_to
    print(f"  [{label}] Pass 1: {n_ok}/{len(recs)} ok, {n_to} timeout, {n_err} error", flush=True)

    if not skip_pass2 and n_to > 0:
        retry_indices: list[int] = []
        retry_tasks: list[dict[str, Any]] = []
        for idx, (rec, task) in enumerate(zip(recs, tasks)):
            rt = float((rec.get("metrics") or {}).get("runtime_sec") or 0.0)
            if rec["status"] == "timeout" and rt < float(pass2_timeout) - 1.0:
                t2 = dict(task)
                if t2["method_id"] in TS_BASELINE_METHODS:
                    t2["method_kwargs"] = {"timeout_sec": float(pass2_timeout)}
                t2["rerun_errors"] = True
                retry_indices.append(idx)
                retry_tasks.append(t2)
        if retry_tasks:
            print(
                f"  [{label}] Pass 2: retrying {len(retry_tasks)} timeout(s) at {pass2_timeout:.0f}s...",
                flush=True,
            )
            runner_p2 = BenchmarkRunner(
                benchmark_id=BENCHMARK_ID,
                split=SPLIT,
                cache_dir=CACHE_DIR,
                timeout_sec=float(pass2_timeout),
                outer_workers=int(outer_workers),
            )
            with threadpool_limits(limits=1):
                p2_recs = runner_p2.run_many(retry_tasks)
            for idx, new_rec in zip(retry_indices, p2_recs):
                recs[idx] = new_rec
            n_p2_ok = sum(1 for r in p2_recs if r["status"] == "ok")
            print(
                f"  [{label}] Pass 2 done: {n_p2_ok}/{len(p2_recs)} recovered as ok.",
                flush=True,
            )
    return recs


def run_block_synthetic(
    *,
    outer_workers: int,
    pass1_timeout: float,
    pass2_timeout: float,
    skip_pass2: bool,
) -> list[dict[str, Any]]:
    print("=== Block 1: Synthetic holdout3 (5 seeds) ===", flush=True)
    scenarios = build_synthetic_scenarios()
    all_records: list[dict[str, Any]] = []

    for s_idx, spec in enumerate(scenarios, start=1):
        ds_id = spec["dataset_id"]
        tasks: list[dict[str, Any]] = []
        for bg_mode in spec["bg_modes"]:
            for seed in SYNTH_HOLDOUT3_SEEDS:
                X, y = generate_synthetic(spec, int(seed), bg_mode)
                n_total = len(y)
                n_bg = int(np.sum(y < 0))
                bg_frac = round(float(n_bg / n_total), 6) if bg_mode == "bg" else 0.0
                bg_type = "ood" if bg_mode == "bg" else "none"

                if bg_mode == "bg":
                    methods: list[tuple[str, str]] = [
                        ("distlagfuse_plscan_dist_lr", "background"),
                        ("distlagfuse_plscan_size_lr", "background"),
                        ("distlagfuse_dbcv_lr", "background"),
                        ("distlagfuse_disco_lr", "background"),
                        ("distlagfuse_a5m_lr", "background"),
                        ("distlagfuse_legacy_30_10_lr", "background"),
                        ("catch22_plscan", "background"),
                        ("kmeans_znorm", "none"),
                    ]
                    if int(spec["D"]) >= 2:
                        methods.append(("distlagfuse_plscan_dist_lr_minms3", "background"))
                else:
                    methods = [
                        ("distlagfuse_plscan_dist_assign", "assign"),
                        ("distlagfuse_plscan_size_assign", "assign"),
                        ("distlagfuse_dbcv_assign", "assign"),
                        ("distlagfuse_disco_assign", "assign"),
                        ("distlagfuse_a5m_assign", "assign"),
                        ("distlagfuse_legacy_30_10_assign", "assign"),
                        ("catch22_plscan", "assign"),
                        ("kmeans_znorm", "none"),
                    ]

                for m_id, n_mode in methods:
                    tasks.append(
                        _mk_task(
                            X=X,
                            y=y,
                            dataset_id=ds_id,
                            bg_type=bg_type,
                            bg_fraction_target=bg_frac,
                            n_bg_target=n_bg,
                            scale_stress=False,
                            seed=int(seed),
                            method_id=m_id,
                            mode="unknown_k",
                            noise_mode=n_mode,
                            timeout_sec=pass1_timeout,
                        )
                    )
        recs = _run_tasks_two_stage(
            tasks,
            label=f"synth {s_idx:02d}/{len(scenarios)} {ds_id}",
            outer_workers=outer_workers,
            pass1_timeout=pass1_timeout,
            pass2_timeout=pass2_timeout,
            skip_pass2=skip_pass2,
        )
        all_records.extend(recs)
    return all_records


def run_block_uea(
    uea_singleton_pool: dict[tuple[str, int], np.ndarray],
    *,
    outer_workers: int,
    pass1_timeout: float,
    pass2_timeout: float,
    skip_pass2: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("=== Block 2: UEA holdout3 (6 unseen datasets) ===", flush=True)
    all_records: list[dict[str, Any]] = []
    ds_inventory: dict[str, Any] = {}

    for idx, ds_name in enumerate(UEA_HOLDOUT3, start=1):
        bundle = load_uea(ds_name, allow_holdout3=True)
        X_sig, y_sig = bundle.X, bundle.y
        ds_inventory[ds_name] = {
            "shape": list(X_sig.shape),
            "n_classes": int(bundle.meta["n_classes"]),
        }
        ood_donor = load_ood_donor(ds_name, target_length=None, allow_holdout3=True)
        X_scaled = apply_scale_stress(X_sig, seed=SCALE_SEED_HOLDOUT3)

        tasks: list[dict[str, Any]] = []

        # 1. Clean (seed=0)
        for m_id, n_mode in UEA_CLEAN_METHODS:
            tasks.append(
                _mk_task(
                    X=X_sig,
                    y=y_sig,
                    dataset_id=ds_name,
                    bg_type="none",
                    bg_fraction_target=0.0,
                    n_bg_target=0,
                    scale_stress=False,
                    seed=0,
                    method_id=m_id,
                    mode="unknown_k",
                    noise_mode=n_mode,
                    timeout_sec=pass1_timeout,
                )
            )

        # 2. Scale stress on clean (SCALE_SEED_HOLDOUT3=904, seed=0)
        for m_id, n_mode in UEA_SCALE_METHODS:
            tasks.append(
                _mk_task(
                    X=X_scaled,
                    y=y_sig,
                    dataset_id=ds_name,
                    bg_type="none",
                    bg_fraction_target=0.0,
                    n_bg_target=0,
                    scale_stress=True,
                    seed=0,
                    method_id=m_id,
                    mode="unknown_k",
                    noise_mode=n_mode,
                    timeout_sec=pass1_timeout,
                )
            )

        # 3. +30% background (ood, iaaft, singletons) x seeds [901, 902, 903]
        for bg_type in BG_TYPES:
            for seed in INJECTION_SEEDS_HOLDOUT3:
                X_mix, y_mix, mix_meta = inject_background(
                    X_sig,
                    y_sig,
                    bg_type=bg_type,
                    bg_fraction=0.30,
                    seed=int(seed),
                    donor_X=ood_donor if bg_type == "ood" else None,
                    donor_pool_by_class=uea_singleton_pool if bg_type == "singletons" else None,
                )
                n_bg_t = int(mix_meta["n_bg_target"])
                for m_id, n_mode in UEA_BG_SCALABLE_METHODS:
                    tasks.append(
                        _mk_task(
                            X=X_mix,
                            y=y_mix,
                            dataset_id=ds_name,
                            bg_type=bg_type,
                            bg_fraction_target=0.30,
                            n_bg_target=n_bg_t,
                            scale_stress=False,
                            seed=int(seed),
                            method_id=m_id,
                            mode="unknown_k",
                            noise_mode=n_mode,
                            timeout_sec=pass1_timeout,
                        )
                    )
                if int(seed) == int(INJECTION_SEEDS_HOLDOUT3[0]):
                    for m_id, n_mode in UEA_BG_HEAVY_METHODS:
                        tasks.append(
                            _mk_task(
                                X=X_mix,
                                y=y_mix,
                                dataset_id=ds_name,
                                bg_type=bg_type,
                                bg_fraction_target=0.30,
                                n_bg_target=n_bg_t,
                                scale_stress=False,
                                seed=int(seed),
                                method_id=m_id,
                                mode="unknown_k",
                                noise_mode=n_mode,
                                timeout_sec=pass1_timeout,
                            )
                        )
        del ood_donor
        recs = _run_tasks_two_stage(
            tasks,
            label=f"UEA {idx}/{len(UEA_HOLDOUT3)} {ds_name}",
            outer_workers=outer_workers,
            pass1_timeout=pass1_timeout,
            pass2_timeout=pass2_timeout,
            skip_pass2=skip_pass2,
        )
        all_records.extend(recs)
    return all_records, ds_inventory


def run_block_ucr(
    ucr_singleton_pool: dict[tuple[str, int], np.ndarray],
    *,
    outer_workers: int,
    pass1_timeout: float,
    pass2_timeout: float,
    skip_pass2: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("=== Block 3: UCR holdout3 (6 unseen datasets) ===", flush=True)
    all_records: list[dict[str, Any]] = []
    ds_inventory: dict[str, Any] = {}

    for idx, ds_name in enumerate(UCR_HOLDOUT3, start=1):
        bundle = load_ucr(ds_name, allow_holdout3=True)
        X_sig, y_sig = bundle.X, bundle.y
        ds_inventory[ds_name] = {
            "shape": list(X_sig.shape),
            "n_classes": int(bundle.meta["n_classes"]),
        }
        ood_donor = load_ood_donor(ds_name, target_length=X_sig.shape[1], allow_holdout3=True)

        tasks: list[dict[str, Any]] = []

        # 1. Clean (seed=0)
        for m_id, n_mode in UCR_CLEAN_METHODS:
            tasks.append(
                _mk_task(
                    X=X_sig,
                    y=y_sig,
                    dataset_id=ds_name,
                    bg_type="none",
                    bg_fraction_target=0.0,
                    n_bg_target=0,
                    scale_stress=False,
                    seed=0,
                    method_id=m_id,
                    mode="unknown_k",
                    noise_mode=n_mode,
                    timeout_sec=pass1_timeout,
                )
            )

        # 2. +30% background (ood, iaaft, singletons) x seeds [901, 902, 903]
        for bg_type in BG_TYPES:
            for seed in INJECTION_SEEDS_HOLDOUT3:
                X_mix, y_mix, mix_meta = inject_background(
                    X_sig,
                    y_sig,
                    bg_type=bg_type,
                    bg_fraction=0.30,
                    seed=int(seed),
                    donor_X=ood_donor if bg_type == "ood" else None,
                    donor_pool_by_class=ucr_singleton_pool if bg_type == "singletons" else None,
                )
                n_bg_t = int(mix_meta["n_bg_target"])
                for m_id, n_mode in UCR_BG_SCALABLE_METHODS:
                    tasks.append(
                        _mk_task(
                            X=X_mix,
                            y=y_mix,
                            dataset_id=ds_name,
                            bg_type=bg_type,
                            bg_fraction_target=0.30,
                            n_bg_target=n_bg_t,
                            scale_stress=False,
                            seed=int(seed),
                            method_id=m_id,
                            mode="unknown_k",
                            noise_mode=n_mode,
                            timeout_sec=pass1_timeout,
                        )
                    )
                if int(seed) == int(INJECTION_SEEDS_HOLDOUT3[0]):
                    for m_id, n_mode in UCR_BG_HEAVY_METHODS:
                        tasks.append(
                            _mk_task(
                                X=X_mix,
                                y=y_mix,
                                dataset_id=ds_name,
                                bg_type=bg_type,
                                bg_fraction_target=0.30,
                                n_bg_target=n_bg_t,
                                scale_stress=False,
                                seed=int(seed),
                                method_id=m_id,
                                mode="unknown_k",
                                noise_mode=n_mode,
                                timeout_sec=pass1_timeout,
                            )
                        )
        del ood_donor
        recs = _run_tasks_two_stage(
            tasks,
            label=f"UCR {idx}/{len(UCR_HOLDOUT3)} {ds_name}",
            outer_workers=outer_workers,
            pass1_timeout=pass1_timeout,
            pass2_timeout=pass2_timeout,
            skip_pass2=skip_pass2,
        )
        all_records.extend(recs)
    return all_records, ds_inventory


# ---------------------------------------------------------------------------
# Statistical analysis & publication figures
# ---------------------------------------------------------------------------


def _git_info() -> dict[str, str]:
    def _cmd(args: list[str]) -> str:
        try:
            return subprocess.check_output(
                args, cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL, text=True, timeout=5.0
            ).strip()
        except Exception:
            return "unknown"

    return {
        "git_commit": _cmd(["git", "rev-parse", "--short", "HEAD"]),
        "git_tag": _cmd(["git", "describe", "--tags", "--exact-match"]) or FROZEN_GIT_TAG,
    }


def _paired_comparison(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Paired Sign test + Wilcoxon signed-rank on finite paired observations."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(xa) & np.isfinite(ya)
    xv, yv = xa[valid], ya[valid]
    if len(xv) == 0:
        return {"n_paired": 0, "wilcoxon": None, "sign": None}
    w = paired_wilcoxon(xv, yv)
    s = sign_test(xv, yv)
    return {
        "n_paired": int(len(xv)),
        "median_a": float(np.median(xv)),
        "median_b": float(np.median(yv)),
        "mean_a": float(np.mean(xv)),
        "mean_b": float(np.mean(yv)),
        "median_diff": float(w["median_diff"]),
        "mean_diff": float(w["mean_diff"]),
        "wins": int(w["wins"]),
        "ties": int(w["ties"]),
        "losses": int(w["losses"]),
        "wilcoxon_stat": float(w["statistic"]),
        "wilcoxon_p": float(w["p_value"]),
        "sign_p": float(s["p_value"]),
    }


def _summarize_friedman(res: dict[str, Any], piv_used: pd.DataFrame | None = None) -> dict[str, Any]:
    pw = res.get("pairwise")
    out: dict[str, Any] = {
        "friedman_stat": float(res["friedman_stat"]),
        "friedman_p": float(res["friedman_p"]),
        "nemenyi_cd": float(res["nemenyi_cd"]),
        "n_datasets_used": int(res["n_datasets_used"]),
        "n_datasets_total": int(res["n_datasets_total"]),
        "nan_policy": str(res["nan_policy"]),
        "avg_ranks": {str(k): float(v) for k, v in res["avg_ranks"].items()},
        "cliques_wilcoxon_holm": res["cliques_wilcoxon_holm"],
        "cliques_nemenyi": res["cliques_nemenyi"],
        "pairwise": pw.to_dict(orient="records") if isinstance(pw, pd.DataFrame) else [],
    }
    if piv_used is not None:
        out["medians"] = {str(c): float(piv_used[c].median()) for c in res["avg_ranks"].keys()}
    return out


def _run_cd_dual(
    piv: pd.DataFrame,
    *,
    title: str,
    fname_base: str,
) -> dict[str, Any]:
    """Compute Friedman + CD for both All (penalize) and strict common intersection (drop)."""
    cols = [c for c in piv.columns if piv[c].notna().any()]
    p = piv[cols].copy()
    out: dict[str, Any] = {}

    if p.shape[1] >= 2 and p.dropna(how="all").shape[0] >= 2:
        res_all = plot_cd_diagram(
            p,
            FIGURES_DIR / f"{fname_base}_all.png",
            title=f"{title} (All, penalize)",
            higher_is_better=True,
            method="wilcoxon_holm",
            nan_policy="penalize",
        )
        plot_cd_diagram(
            p,
            FIGURES_DIR / f"{fname_base}_all.svg",
            title=f"{title} (All, penalize)",
            higher_is_better=True,
            method="wilcoxon_holm",
            nan_policy="penalize",
        )
        out["all_penalize"] = _summarize_friedman(res_all, p)

    p_inter = p.dropna(axis=0, how="any")
    if p_inter.shape[1] >= 2 and p_inter.shape[0] >= 2:
        res_inter = plot_cd_diagram(
            p_inter,
            FIGURES_DIR / f"{fname_base}_intersection.png",
            title=f"{title} (Intersection n={len(p_inter)}/{len(p)})",
            higher_is_better=True,
            method="wilcoxon_holm",
            nan_policy="drop",
        )
        plot_cd_diagram(
            p_inter,
            FIGURES_DIR / f"{fname_base}_intersection.svg",
            title=f"{title} (Intersection n={len(p_inter)}/{len(p)})",
            higher_is_better=True,
            method="wilcoxon_holm",
            nan_policy="drop",
        )
        inter_sum = _summarize_friedman(res_inter, p_inter)
        inter_sum["excluded_rows"] = [str(x) for x in p.index.difference(p_inter.index)]
        out["intersection_drop"] = inter_sum
    else:
        out["intersection_drop"] = {
            "n_datasets_used": int(len(p_inter)),
            "n_datasets_total": int(len(p)),
            "note": "Too few complete rows for strict common intersection.",
        }
    return out


def _completion_summary(df: pd.DataFrame) -> dict[str, Any]:
    rt = pd.to_numeric(df["runtime_sec"], errors="coerce")
    per_method: list[dict[str, Any]] = []
    for m_id, grp in df.groupby("method_id", sort=True):
        ok = grp[grp["status"] == "ok"]
        rt_m = pd.to_numeric(grp["runtime_sec"], errors="coerce")
        ok_rt = pd.to_numeric(ok["runtime_sec"], errors="coerce").dropna()
        per_method.append(
            {
                "method_id": str(m_id),
                "label": METHOD_LABELS.get(str(m_id), str(m_id)),
                "n_total": int(len(grp)),
                "n_completed": int(len(ok)),
                "n_timeout": int((grp["status"] == "timeout").sum()),
                "n_error": int(grp["status"].isin(["error", "oom", "unavailable"]).sum()),
                "n_gt_600s": int((rt_m > 600.0).sum()),
                "n_ok_gt_600s": int(((grp["status"] == "ok") & (rt_m > 600.0)).sum()),
                "runtime_sec_median_ok": float(ok_rt.median()) if len(ok_rt) else None,
                "runtime_sec_max_ok": float(ok_rt.max()) if len(ok_rt) else None,
            }
        )
    ok_rt_all = pd.to_numeric(df[df["status"] == "ok"]["runtime_sec"], errors="coerce").dropna()
    return {
        "n_total": int(len(df)),
        "n_completed": int((df["status"] == "ok").sum()),
        "n_timeout": int((df["status"] == "timeout").sum()),
        "n_error": int(df["status"].isin(["error", "oom", "unavailable"]).sum()),
        "n_gt_600s": int((rt > 600.0).sum()),
        "n_ok_gt_600s": int(((df["status"] == "ok") & (rt > 600.0)).sum()),
        "n_gt_7200s": int((rt > 7200.0).sum()),
        "max_runtime_sec_ok": float(ok_rt_all.max()) if len(ok_rt_all) else None,
        "per_method": per_method,
    }


def _block_tag(dataset_id: str) -> str:
    if dataset_id.startswith("synth/"):
        return "synthetic"
    if dataset_id in UEA_HOLDOUT3:
        return "uea"
    if dataset_id in UCR_HOLDOUT3:
        return "ucr"
    return "other"


def analyze_and_plot(
    df: pd.DataFrame,
    *,
    records: list[dict[str, Any]] | None = None,
    donor_inventory: dict[str, Any] | None = None,
    uea_inventory: dict[str, Any] | None = None,
    ucr_inventory: dict[str, Any] | None = None,
    outer_workers: int = 6,
    cap_timeout: float = 7200.0,
) -> dict[str, Any]:
    """Compute all paired Sign+Wilcoxon tests, Friedman+CD (All & Intersection), and figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for col in (
        "ari_all",
        "ari_strict",
        "ari_signal",
        "pair_f1",
        "coverage",
        "background_f1",
        "background_leak",
        "abstain_share",
        "n_clusters",
        "outlier_f_star",
        "runtime_sec",
        "peak_ram_mb",
        "bg_fraction_target",
        "bg_fraction_actual",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["block"] = df["dataset_id"].map(_block_tag)

    git_meta = _git_info()
    stats_out: dict[str, Any] = {
        "provenance": {
            "benchmark_id": BENCHMARK_ID,
            "split": SPLIT,
            "distfuse_version": str(getattr(distfuse, "__version__", "unknown")),
            "git_commit": git_meta["git_commit"],
            "git_tag": git_meta["git_tag"],
            "protocol_version": "1.0-freeze",
            "blas_threads": 1,
            "outer_workers": int(outer_workers),
            "pass1_timeout_sec": 600.0,
            "timeout_cap_sec": float(cap_timeout),
            "synth_seeds": list(SYNTH_HOLDOUT3_SEEDS),
            "injection_seeds": list(INJECTION_SEEDS_HOLDOUT3),
            "scale_seed": int(SCALE_SEED_HOLDOUT3),
            "uea_datasets": list(UEA_HOLDOUT3),
            "ucr_datasets": list(UCR_HOLDOUT3),
            "uea_inventory": uea_inventory or {},
            "ucr_inventory": ucr_inventory or {},
            "donor_inventory": donor_inventory or {},
        },
        "completion": {
            "global": _completion_summary(df),
            "by_block": {
                blk: _completion_summary(df[df["block"] == blk])
                for blk in ("synthetic", "uea", "ucr")
                if (df["block"] == blk).any()
            },
        },
        "synthetic": {},
        "uea": {},
        "ucr": {},
        "combined_real": {},
        "failure_analysis": {},
    }

    # =========================================================================
    # BLOCK 1: SYNTHETIC HOLDOUT3
    # =========================================================================
    sdf = df[df["block"] == "synthetic"].copy()
    if not sdf.empty:
        sdf["bg_mode"] = np.where(sdf["bg_type"] == "none", "nobg", "bg")
        sdf["primary_ari"] = np.where(sdf["bg_mode"] == "bg", sdf["ari_all"], sdf["ari_strict"])
        sdf["method_family"] = sdf["method_id"].map(SYNTH_FAMILY_MAP)
        sdf["is_unique_scenario"] = ~sdf["dataset_id"].isin(SYNTH_DUPLICATE_IDS)

        # Unique scenarios pivot (excluding exact duplicates distractor/D=1 and N-sweep/npc=40)
        s_core = sdf[sdf["is_unique_scenario"] & sdf["method_family"].notna()].copy()
        piv_all = s_core.pivot_table(
            index=["dataset_id", "bg_mode", "seed"],
            columns="method_family",
            values="primary_ari",
            aggfunc="first",
        ).reindex(columns=list(SYNTH_CORE_FAMILIES))
        piv_bg = piv_all.loc[piv_all.index.get_level_values("bg_mode") == "bg"]
        piv_nobg = piv_all.loc[piv_all.index.get_level_values("bg_mode") == "nobg"]

        frozen_col = "DistLagFuse (PLSCAN dist)"
        best_per_row = piv_all.max(axis=1)

        synth_method_summary: list[dict[str, Any]] = []
        for m in SYNTH_CORE_FAMILIES:
            col_all = piv_all[m].dropna()
            col_bg = piv_bg[m].dropna()
            col_nobg = piv_nobg[m].dropna()
            sub_m = s_core[s_core["method_family"] == m]
            sub_bg_ok = sub_m[(sub_m["bg_mode"] == "bg") & (sub_m["status"] == "ok")]
            delta_best = (piv_all[m] - best_per_row).dropna()
            synth_method_summary.append(
                {
                    "method": m,
                    "n_completed": int((sub_m["status"] == "ok").sum()),
                    "n_total": int(len(sub_m)),
                    "primary_ari_median": float(col_all.median()) if len(col_all) else None,
                    "primary_ari_iqr": float(np.percentile(col_all, 75) - np.percentile(col_all, 25))
                    if len(col_all)
                    else None,
                    "primary_ari_mean": float(col_all.mean()) if len(col_all) else None,
                    "bg_ari_all_median": float(col_bg.median()) if len(col_bg) else None,
                    "bg_f1_median": float(sub_bg_ok["background_f1"].median())
                    if len(sub_bg_ok)
                    else None,
                    "bg_leak_median": float(sub_bg_ok["background_leak"].median())
                    if len(sub_bg_ok)
                    else None,
                    "nobg_ari_strict_median": float(col_nobg.median()) if len(col_nobg) else None,
                    "cat_fail_lt_m010_vs_best": float((delta_best < -0.10).mean())
                    if len(delta_best)
                    else None,
                    "runtime_sec_median": float(sub_m[sub_m["status"] == "ok"]["runtime_sec"].median())
                    if (sub_m["status"] == "ok").any()
                    else None,
                }
            )

        synth_paired: dict[str, dict[str, Any]] = {"all": {}, "bg": {}, "nobg": {}}
        for subset_name, piv_sub in (("all", piv_all), ("bg", piv_bg), ("nobg", piv_nobg)):
            for other in SYNTH_CORE_FAMILIES:
                if other == frozen_col:
                    continue
                synth_paired[subset_name][other] = _paired_comparison(
                    piv_sub[frozen_col].to_numpy(), piv_sub[other].to_numpy()
                )

        synth_cd = {
            "all": _run_cd_dual(
                piv_all,
                title="Synthetic holdout3 (Unique Scenarios, 5 Seeds)",
                fname_base="cd_synth_all",
            ),
            "bg": _run_cd_dual(
                piv_bg,
                title="Synthetic holdout3 — With Background (ARI_all)",
                fname_base="cd_synth_bg",
            ),
            "nobg": _run_cd_dual(
                piv_nobg,
                title="Synthetic holdout3 — Clean No-Bg (ARI_strict)",
                fname_base="cd_synth_nobg",
            ),
        }

        # Per-scenario breakdown (including ALL scenarios for full curves)
        per_scenario: list[dict[str, Any]] = []
        for (ds_id, bg_mode), grp in sdf[sdf["method_family"].notna()].groupby(
            ["dataset_id", "bg_mode"], sort=True
        ):
            row: dict[str, Any] = {
                "dataset_id": str(ds_id),
                "bg_mode": str(bg_mode),
                "n_total": int(grp["n_total"].iloc[0]),
                "n_channels": int(grp["n_channels"].iloc[0]),
                "n_classes_true": int(grp["n_classes_true"].iloc[0]),
                "is_unique_scenario": bool(ds_id not in SYNTH_DUPLICATE_IDS),
                "methods": {},
            }
            for m in SYNTH_CORE_FAMILIES:
                mg = grp[(grp["method_family"] == m) & (grp["status"] == "ok")]
                vals = mg["primary_ari"].dropna()
                row["methods"][m] = {
                    "n_ok": int(len(mg)),
                    "median": float(vals.median()) if len(vals) else None,
                    "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25))
                    if len(vals)
                    else None,
                    "bg_f1_median": float(mg["background_f1"].median())
                    if bg_mode == "bg" and len(mg)
                    else None,
                }
            per_scenario.append(row)

        # Paired min_ms check (models.py:193 vs fixed min_ms=3) on unique D >= 2 bg scenarios
        ms_df = sdf[
            (sdf["bg_mode"] == "bg")
            & (sdf["n_channels"] >= 2)
            & (sdf["is_unique_scenario"])
            & (sdf["method_id"].isin(["distlagfuse_plscan_dist_lr", "distlagfuse_plscan_dist_lr_minms3"]))
        ].copy()
        min_ms_audit: dict[str, Any] = {}
        if not ms_df.empty:
            for metric_col in ("ari_all", "background_f1", "background_leak", "coverage", "outlier_f_star"):
                p_ms = ms_df.pivot_table(
                    index=["dataset_id", "seed", "n_channels", "n_total"],
                    columns="method_id",
                    values=metric_col,
                    aggfunc="first",
                )
                if (
                    "distlagfuse_plscan_dist_lr" in p_ms.columns
                    and "distlagfuse_plscan_dist_lr_minms3" in p_ms.columns
                ):
                    min_ms_audit[f"all_d_ge_2__{metric_col}"] = _paired_comparison(
                        p_ms["distlagfuse_plscan_dist_lr"].to_numpy(),
                        p_ms["distlagfuse_plscan_dist_lr_minms3"].to_numpy(),
                    )
                    p_d8 = p_ms.loc[p_ms.index.get_level_values("n_channels") >= 8]
                    if len(p_d8) > 0:
                        min_ms_audit[f"d_ge_8__{metric_col}"] = _paired_comparison(
                            p_d8["distlagfuse_plscan_dist_lr"].to_numpy(),
                            p_d8["distlagfuse_plscan_dist_lr_minms3"].to_numpy(),
                        )
                    p_npc5 = p_ms.loc[
                        p_ms.index.get_level_values("dataset_id") == "synth/N-sweep/npc=5"
                    ]
                    if len(p_npc5) > 0:
                        min_ms_audit[f"npc5_edge__{metric_col}"] = _paired_comparison(
                            p_npc5["distlagfuse_plscan_dist_lr"].to_numpy(),
                            p_npc5["distlagfuse_plscan_dist_lr_minms3"].to_numpy(),
                        )

        stats_out["synthetic"] = {
            "n_unique_dataset_seed_instances": int(len(piv_all)),
            "n_bg_instances": int(len(piv_bg)),
            "n_nobg_instances": int(len(piv_nobg)),
            "method_summary": synth_method_summary,
            "paired_vs_frozen": synth_paired,
            "cd": synth_cd,
            "min_ms_audit": min_ms_audit,
            "per_scenario": per_scenario,
        }

        # Synthetic summary plot: D-sweep, N-sweep, and min_ms bg_F1 gain
        _plot_synthetic_summary(sdf, FIGURES_DIR / "synth_holdout3_overview")

    # =========================================================================
    # BLOCK 2: UEA HOLDOUT3
    # =========================================================================
    udf = df[df["block"] == "uea"].copy()
    if not udf.empty:
        stats_out["uea"] = _analyze_real_block(
            udf,
            block_name="uea",
            datasets=UEA_HOLDOUT3,
            clean_methods=[m for m, _ in UEA_CLEAN_METHODS],
            bg_scalable_methods=[m for m, _ in UEA_BG_SCALABLE_METHODS],
            bg_all_methods=[m for m, _ in UEA_BG_SCALABLE_METHODS + UEA_BG_HEAVY_METHODS],
            scale_methods=[m for m, _ in UEA_SCALE_METHODS],
        )

    # =========================================================================
    # BLOCK 3: UCR HOLDOUT3
    # =========================================================================
    cdf = df[df["block"] == "ucr"].copy()
    if not cdf.empty:
        stats_out["ucr"] = _analyze_real_block(
            cdf,
            block_name="ucr",
            datasets=UCR_HOLDOUT3,
            clean_methods=[m for m, _ in UCR_CLEAN_METHODS],
            bg_scalable_methods=[m for m, _ in UCR_BG_SCALABLE_METHODS],
            bg_all_methods=[m for m, _ in UCR_BG_SCALABLE_METHODS + UCR_BG_HEAVY_METHODS],
            scale_methods=None,
        )

    # =========================================================================
    # COMBINED REAL HOLDOUT3 (UEA + UCR = 12 unseen datasets)
    # =========================================================================
    rdf = df[df["block"].isin(["uea", "ucr"])].copy()
    if not rdf.empty:
        common_clean = [
            "distlagfuse_plscan_dist_assign",
            "distlagfuse_plscan_size_assign",
            "distlagfuse_dbcv_assign",
            "distlagfuse_disco_assign",
            "catch22_plscan",
            "kmeans_znorm",
            "kshape",
            "kasba",
        ]
        common_bg_all = [
            "distlagfuse_plscan_dist_lr",
            "distlagfuse_plscan_size_lr",
            "distlagfuse_dbcv_lr",
            "distlagfuse_disco_lr",
            "catch22_plscan",
            "catch22_hdbscan",
            "kmeans_znorm",
            "kshape",
            "kasba",
        ]
        common_bg_scal = [m for m in common_bg_all if m not in ("kshape", "kasba")]

        # Clean (12 datasets)
        rc = rdf[(rdf["bg_type"] == "none") & (~rdf["scale_stress"]) & (rdf["method_id"].isin(common_clean))]
        piv_rc = (
            rc.pivot_table(index="dataset_id", columns="method_id", values="ari_strict", aggfunc="first")
            .reindex(index=list(UEA_HOLDOUT3) + list(UCR_HOLDOUT3), columns=common_clean)
            .rename(columns=METHOD_LABELS)
        )
        clean_paired_12 = {}
        f_clean_lbl = METHOD_LABELS["distlagfuse_plscan_dist_assign"]
        for col in piv_rc.columns:
            if col != f_clean_lbl:
                clean_paired_12[col] = _paired_comparison(piv_rc[f_clean_lbl].to_numpy(), piv_rc[col].to_numpy())

        # +30% bg pooled (12 datasets x 3 bg types = 36 instances)
        # Seed 901 (all 9 common methods)
        rb_901 = rdf[
            (rdf["bg_type"].isin(BG_TYPES))
            & (rdf["seed"] == INJECTION_SEEDS_HOLDOUT3[0])
            & (rdf["method_id"].isin(common_bg_all))
        ]
        piv_rb901 = (
            rb_901.pivot_table(
                index=["dataset_id", "bg_type"], columns="method_id", values="ari_all", aggfunc="first"
            )
            .reindex(columns=common_bg_all)
            .rename(columns=METHOD_LABELS)
        )
        piv_rb901_fstar = (
            rb_901.pivot_table(
                index=["dataset_id", "bg_type"], columns="method_id", values="outlier_f_star", aggfunc="first"
            )
            .reindex(columns=common_bg_all)
            .rename(columns=METHOD_LABELS)
        )
        # 3-seed median (7 scalable common methods)
        rb_3s = rdf[(rdf["bg_type"].isin(BG_TYPES)) & (rdf["method_id"].isin(common_bg_scal))]
        piv_rb3s = (
            rb_3s.groupby(["dataset_id", "bg_type", "method_id"], as_index=False)["ari_all"]
            .median()
            .pivot(index=["dataset_id", "bg_type"], columns="method_id", values="ari_all")
            .reindex(columns=common_bg_scal)
            .rename(columns=METHOD_LABELS)
        )
        piv_rb3s_fstar = (
            rb_3s.groupby(["dataset_id", "bg_type", "method_id"], as_index=False)["outlier_f_star"]
            .median()
            .pivot(index=["dataset_id", "bg_type"], columns="method_id", values="outlier_f_star")
            .reindex(columns=common_bg_scal)
            .rename(columns=METHOD_LABELS)
        )

        f_bg_lbl = METHOD_LABELS["distlagfuse_plscan_dist_lr"]
        bg901_paired = {}
        bg901_paired_fstar = {}
        for col in piv_rb901.columns:
            if col != f_bg_lbl:
                bg901_paired[col] = _paired_comparison(piv_rb901[f_bg_lbl].to_numpy(), piv_rb901[col].to_numpy())
                bg901_paired_fstar[col] = _paired_comparison(
                    piv_rb901_fstar[f_bg_lbl].to_numpy(), piv_rb901_fstar[col].to_numpy()
                )
        bg3s_paired = {}
        bg3s_paired_fstar = {}
        for col in piv_rb3s.columns:
            if col != f_bg_lbl:
                bg3s_paired[col] = _paired_comparison(piv_rb3s[f_bg_lbl].to_numpy(), piv_rb3s[col].to_numpy())
                bg3s_paired_fstar[col] = _paired_comparison(
                    piv_rb3s_fstar[f_bg_lbl].to_numpy(), piv_rb3s_fstar[col].to_numpy()
                )

        stats_out["combined_real"] = {
            "clean_12_datasets": {
                "paired_vs_frozen_ari_strict": clean_paired_12,
                "cd_ari_strict": _run_cd_dual(
                    piv_rc,
                    title="Real holdout3 Clean (6 UEA + 6 UCR, ARI_strict)",
                    fname_base="cd_real_clean_12",
                ),
            },
            "bg30_pooled_seed901_36_instances": {
                "paired_vs_frozen_ari_all": bg901_paired,
                "paired_vs_frozen_outlier_f_star": bg901_paired_fstar,
                "cd_ari_all": _run_cd_dual(
                    piv_rb901,
                    title="Real holdout3 +30% Bg (12 datasets x 3 types, seed 901, ARI_all)",
                    fname_base="cd_real_bg30_seed901",
                ),
            },
            "bg30_pooled_3seed_median_36_instances": {
                "paired_vs_frozen_ari_all": bg3s_paired,
                "paired_vs_frozen_outlier_f_star": bg3s_paired_fstar,
                "cd_ari_all": _run_cd_dual(
                    piv_rb3s,
                    title="Real holdout3 +30% Bg (12 datasets x 3 types, 3-seed med, ARI_all)",
                    fname_base="cd_real_bg30_3seed",
                ),
            },
        }
        _plot_real_overview(rdf, FIGURES_DIR / "real_holdout3_overview")

    # =========================================================================
    # HONEST FAILURE ANALYSIS
    # =========================================================================
    stats_out["failure_analysis"] = _build_failure_analysis(df, records=records)

    stats_path = RESULTS_DIR / "stats_summary.json"
    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(stats_out, fh, indent=2, allow_nan=False)
    return stats_out


def _analyze_real_block(
    bdf: pd.DataFrame,
    *,
    block_name: str,
    datasets: tuple[str, ...],
    clean_methods: list[str],
    bg_scalable_methods: list[str],
    bg_all_methods: list[str],
    scale_methods: list[str] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. Clean (seed=0, scale_stress=False)
    clean_df = bdf[(bdf["bg_type"] == "none") & (~bdf["scale_stress"]) & (bdf["method_id"].isin(clean_methods))]
    piv_clean = (
        clean_df.pivot_table(index="dataset_id", columns="method_id", values="ari_strict", aggfunc="first")
        .reindex(index=list(datasets), columns=clean_methods)
        .rename(columns=METHOD_LABELS)
    )
    f_clean = METHOD_LABELS["distlagfuse_plscan_dist_assign"]
    clean_summary: list[dict[str, Any]] = []
    for m_id in clean_methods:
        sub = clean_df[clean_df["method_id"] == m_id]
        ok = sub[sub["status"] == "ok"]
        vals = ok["ari_strict"].dropna()
        clean_summary.append(
            {
                "method_id": m_id,
                "label": METHOD_LABELS.get(m_id, m_id),
                "n_completed": int(len(ok)),
                "n_total": int(len(sub)),
                "ari_strict_median": float(vals.median()) if len(vals) else None,
                "ari_strict_iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)) if len(vals) else None,
                "ari_strict_mean": float(vals.mean()) if len(vals) else None,
                "runtime_sec_median": float(ok["runtime_sec"].median()) if len(ok) else None,
            }
        )
    clean_paired = {
        col: _paired_comparison(piv_clean[f_clean].to_numpy(), piv_clean[col].to_numpy())
        for col in piv_clean.columns
        if col != f_clean
    }
    out["clean"] = {
        "method_summary": clean_summary,
        "paired_vs_frozen_ari_strict": clean_paired,
        "per_dataset_ari_strict": {
            ds: {str(c): (None if pd.isna(piv_clean.loc[ds, c]) else float(piv_clean.loc[ds, c])) for c in piv_clean.columns}
            for ds in datasets
        },
        "cd_ari_strict": _run_cd_dual(
            piv_clean,
            title=f"{block_name.upper()} holdout3 Clean (6 datasets, ARI_strict)",
            fname_base=f"cd_{block_name}_clean",
        ),
    }

    # 2. Scale stress (UEA only)
    if scale_methods is not None:
        sc_df = bdf[(bdf["bg_type"] == "none") & (bdf["scale_stress"]) & (bdf["method_id"].isin(scale_methods))]
        piv_sc = (
            sc_df.pivot_table(index="dataset_id", columns="method_id", values="ari_strict", aggfunc="first")
            .reindex(index=list(datasets), columns=scale_methods)
            .rename(columns=METHOD_LABELS)
        )
        scale_summary: list[dict[str, Any]] = []
        for m_id in scale_methods:
            lbl = METHOD_LABELS.get(m_id, m_id)
            c_vals = piv_clean[lbl].to_numpy(dtype=np.float64) if lbl in piv_clean.columns else np.array([])
            s_vals = piv_sc[lbl].to_numpy(dtype=np.float64) if lbl in piv_sc.columns else np.array([])
            valid = np.isfinite(c_vals) & np.isfinite(s_vals)
            deltas = s_vals[valid] - c_vals[valid]
            scale_summary.append(
                {
                    "method_id": m_id,
                    "label": lbl,
                    "n_paired": int(valid.sum()),
                    "clean_median": float(np.median(c_vals[valid])) if valid.any() else None,
                    "scale_median": float(np.median(s_vals[valid])) if valid.any() else None,
                    "delta_median": float(np.median(deltas)) if len(deltas) else None,
                    "max_abs_delta": float(np.max(np.abs(deltas))) if len(deltas) else None,
                }
            )
        out["scale_stress"] = {
            "summary": scale_summary,
            "per_dataset_ari_strict": {
                ds: {str(c): (None if pd.isna(piv_sc.loc[ds, c]) else float(piv_sc.loc[ds, c])) for c in piv_sc.columns}
                for ds in datasets
            },
        }

    # 3. +30% background (per bg_type and pooled)
    f_bg = METHOD_LABELS["distlagfuse_plscan_dist_lr"]
    bg_by_type: dict[str, Any] = {}
    for bg_type in BG_TYPES:
        sub_t = bdf[(bdf["bg_type"] == bg_type) & (bdf["method_id"].isin(bg_all_methods))]
        m_rows: list[dict[str, Any]] = []
        for m_id in bg_all_methods:
            sm = sub_t[sub_t["method_id"] == m_id]
            ok = sm[sm["status"] == "ok"]
            m_rows.append(
                {
                    "method_id": m_id,
                    "label": METHOD_LABELS.get(m_id, m_id),
                    "n_completed": int(len(ok)),
                    "n_total": int(len(sm)),
                    "ari_all_median": float(ok["ari_all"].median()) if len(ok) else None,
                    "ari_all_iqr": float(np.percentile(ok["ari_all"].dropna(), 75) - np.percentile(ok["ari_all"].dropna(), 25))
                    if len(ok["ari_all"].dropna())
                    else None,
                    "outlier_f_star_median": float(ok["outlier_f_star"].median()) if len(ok) else None,
                    "background_f1_median": float(ok["background_f1"].median()) if len(ok) else None,
                    "background_leak_median": float(ok["background_leak"].median()) if len(ok) else None,
                    "abstain_share_median": float(ok["abstain_share"].median()) if len(ok) else None,
                    "coverage_median": float(ok["coverage"].median()) if len(ok) else None,
                    "runtime_sec_median": float(ok["runtime_sec"].median()) if len(ok) else None,
                }
            )
        # Per-dataset median across seeds (for scalable methods) and seed 901 (for all methods)
        piv_t_901 = (
            sub_t[sub_t["seed"] == INJECTION_SEEDS_HOLDOUT3[0]]
            .pivot_table(index="dataset_id", columns="method_id", values="ari_all", aggfunc="first")
            .reindex(index=list(datasets), columns=bg_all_methods)
            .rename(columns=METHOD_LABELS)
        )
        piv_t_3s = (
            sub_t[sub_t["method_id"].isin(bg_scalable_methods)]
            .groupby(["dataset_id", "method_id"], as_index=False)["ari_all"]
            .median()
            .pivot(index="dataset_id", columns="method_id", values="ari_all")
            .reindex(index=list(datasets), columns=bg_scalable_methods)
            .rename(columns=METHOD_LABELS)
        )
        # Paired over all (dataset, seed) runs for scalable methods (18 pairs per bg_type)
        piv_t_runs = (
            sub_t[sub_t["method_id"].isin(bg_scalable_methods)]
            .pivot_table(index=["dataset_id", "seed"], columns="method_id", values="ari_all", aggfunc="first")
            .reindex(columns=bg_scalable_methods)
            .rename(columns=METHOD_LABELS)
        )
        bg_by_type[bg_type] = {
            "method_summary": m_rows,
            "paired_seed901_n6": {
                col: _paired_comparison(piv_t_901[f_bg].to_numpy(), piv_t_901[col].to_numpy())
                for col in piv_t_901.columns
                if col != f_bg
            },
            "paired_3seed_runs_n18": {
                col: _paired_comparison(piv_t_runs[f_bg].to_numpy(), piv_t_runs[col].to_numpy())
                for col in piv_t_runs.columns
                if col != f_bg
            },
            "per_dataset_3seed_median_ari_all": {
                ds: {str(c): (None if pd.isna(piv_t_3s.loc[ds, c]) else float(piv_t_3s.loc[ds, c])) for c in piv_t_3s.columns}
                for ds in datasets
            },
            "per_dataset_seed901_ari_all": {
                ds: {str(c): (None if pd.isna(piv_t_901.loc[ds, c]) else float(piv_t_901.loc[ds, c])) for c in piv_t_901.columns}
                for ds in datasets
            },
        }

    # Pooled across 3 bg types (6 datasets x 3 bg types = 18 dataset-regime instances)
    bg_all_df = bdf[(bdf["bg_type"].isin(BG_TYPES)) & (bdf["method_id"].isin(bg_all_methods))]
    piv_pool_901 = (
        bg_all_df[bg_all_df["seed"] == INJECTION_SEEDS_HOLDOUT3[0]]
        .pivot_table(index=["dataset_id", "bg_type"], columns="method_id", values="ari_all", aggfunc="first")
        .reindex(columns=bg_all_methods)
        .rename(columns=METHOD_LABELS)
    )
    piv_pool_3s = (
        bg_all_df[bg_all_df["method_id"].isin(bg_scalable_methods)]
        .groupby(["dataset_id", "bg_type", "method_id"], as_index=False)["ari_all"]
        .median()
        .pivot(index=["dataset_id", "bg_type"], columns="method_id", values="ari_all")
        .reindex(columns=bg_scalable_methods)
        .rename(columns=METHOD_LABELS)
    )
    piv_pool_3s_fstar = (
        bg_all_df[bg_all_df["method_id"].isin(bg_scalable_methods)]
        .groupby(["dataset_id", "bg_type", "method_id"], as_index=False)["outlier_f_star"]
        .median()
        .pivot(index=["dataset_id", "bg_type"], columns="method_id", values="outlier_f_star")
        .reindex(columns=bg_scalable_methods)
        .rename(columns=METHOD_LABELS)
    )
    out["bg30_by_type"] = bg_by_type
    out["bg30_pooled"] = {
        "paired_seed901_n18_ari_all": {
            col: _paired_comparison(piv_pool_901[f_bg].to_numpy(), piv_pool_901[col].to_numpy())
            for col in piv_pool_901.columns
            if col != f_bg
        },
        "paired_3seed_median_n18_ari_all": {
            col: _paired_comparison(piv_pool_3s[f_bg].to_numpy(), piv_pool_3s[col].to_numpy())
            for col in piv_pool_3s.columns
            if col != f_bg
        },
        "paired_3seed_median_n18_f_star": {
            col: _paired_comparison(piv_pool_3s_fstar[f_bg].to_numpy(), piv_pool_3s_fstar[col].to_numpy())
            for col in piv_pool_3s_fstar.columns
            if col != f_bg
        },
        "cd_seed901_ari_all": _run_cd_dual(
            piv_pool_901,
            title=f"{block_name.upper()} holdout3 +30% Bg (6 ds x 3 types, seed 901, ARI_all)",
            fname_base=f"cd_{block_name}_bg30_seed901",
        ),
        "cd_3seed_median_ari_all": _run_cd_dual(
            piv_pool_3s,
            title=f"{block_name.upper()} holdout3 +30% Bg (6 ds x 3 types, 3-seed med, ARI_all)",
            fname_base=f"cd_{block_name}_bg30_3seed",
        ),
    }
    return out


def _build_failure_analysis(
    df: pd.DataFrame,
    records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Explicitly catalog timeouts, errors, and every case where frozen DistLagFuse underperforms."""
    if records is not None:
        non_ok = [
            {
                "block": _block_tag(r["dataset_id"]),
                "dataset_id": r["dataset_id"],
                "bg_type": r["bg_type"],
                "scale_stress": bool(r["scale_stress"]),
                "seed": int(r["seed"]),
                "method_id": r["method_id"],
                "status": r["status"],
                "runtime_sec": (r.get("metrics") or {}).get("runtime_sec"),
                "error_message": r.get("error_message"),
            }
            for r in records
            if r.get("status") != "ok"
        ]
    else:
        cols = ["block", "dataset_id", "bg_type", "scale_stress", "seed", "method_id", "status", "runtime_sec"]
        non_ok = df[df["status"] != "ok"][cols].to_dict(orient="records")

    # Frozen DistLagFuse losses (Δ < -0.05 vs best competitor) or low ARI (< 0.10) on UEA/UCR
    real_losses: list[dict[str, Any]] = []
    rdf = df[df["block"].isin(["uea", "ucr"]) & (~df["scale_stress"])].copy()
    for (blk, ds_id, bg_type), grp in rdf.groupby(["block", "dataset_id", "bg_type"], sort=True):
        metric = "ari_strict" if bg_type == "none" else "ari_all"
        frozen_id = "distlagfuse_plscan_dist_assign" if bg_type == "none" else "distlagfuse_plscan_dist_lr"
        med_by_m = grp[grp["status"] == "ok"].groupby("method_id")[metric].median()
        if frozen_id not in med_by_m.index:
            continue
        f_val = float(med_by_m[frozen_id])
        others = med_by_m.drop(index=[frozen_id], errors="ignore")
        if others.empty:
            continue
        best_other_m = str(others.idxmax())
        best_other_v = float(others.max())
        delta = f_val - best_other_v
        if delta < -0.05 or f_val < 0.10:
            real_losses.append(
                {
                    "block": str(blk),
                    "dataset_id": str(ds_id),
                    "bg_type": str(bg_type),
                    "metric": metric,
                    "frozen_distlagfuse": f_val,
                    "best_other_method": best_other_m,
                    "best_other_value": best_other_v,
                    "delta": float(delta),
                }
            )
    real_losses.sort(key=lambda r: r["delta"])

    # Synthetic frozen DistLagFuse low-ARI scenarios (< 0.50 median)
    synth_low: list[dict[str, Any]] = []
    sdf = df[df["block"] == "synthetic"].copy()
    if not sdf.empty:
        sdf["bg_mode"] = np.where(sdf["bg_type"] == "none", "nobg", "bg")
        sdf["primary_ari"] = np.where(sdf["bg_mode"] == "bg", sdf["ari_all"], sdf["ari_strict"])
        for (ds_id, bg_mode), grp in sdf.groupby(["dataset_id", "bg_mode"], sort=True):
            frozen_id = "distlagfuse_plscan_dist_assign" if bg_mode == "nobg" else "distlagfuse_plscan_dist_lr"
            f_vals = grp[(grp["method_id"] == frozen_id) & (grp["status"] == "ok")]["primary_ari"].dropna()
            if len(f_vals) and float(f_vals.median()) < 0.50:
                synth_low.append(
                    {
                        "dataset_id": str(ds_id),
                        "bg_mode": str(bg_mode),
                        "frozen_median_ari": float(f_vals.median()),
                        "n_channels": int(grp["n_channels"].iloc[0]),
                    }
                )

    return {
        "n_non_ok": int(len(non_ok)),
        "non_ok_records": non_ok,
        "real_frozen_losses_or_low_ari": real_losses,
        "synthetic_frozen_low_ari_lt_050": synth_low,
    }


def _plot_synthetic_summary(sdf: pd.DataFrame, out_base: Path) -> None:
    """3-panel synthetic holdout3 summary: D-sweep, N-sweep, and min_ms bg_F1 gain."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=220)
    d_vals = [1, 2, 4, 8, 16]
    npc_vals = [5, 10, 20, 40, 80]

    palette = {
        "distlagfuse_plscan_dist_lr": ("#0072B2", "o", "-", "DistLagFuse (dist, frozen)"),
        "distlagfuse_plscan_size_lr": ("#56B4E9", "s", "--", "DistLagFuse (size)"),
        "distlagfuse_dbcv_lr": ("#009E73", "^", "-.", "DistLagFuse (DBCV)"),
        "distlagfuse_disco_lr": ("#CC79A7", "D", "-.", "DistLagFuse (DISCO)"),
        "distlagfuse_legacy_30_10_lr": ("#D55E00", "v", ":", "DistLagFuse (30/10)"),
        "catch22_plscan": ("#E69F00", "P", ":", "catch22 + PLSCAN"),
        "kmeans_znorm": ("#64748B", "x", ":", "k-means (z-norm)"),
    }

    bg_df = sdf[(sdf["bg_type"] != "none") & (sdf["status"] == "ok")]

    # Panel A: D-sweep shared (bg)
    ax = axes[0]
    for m_id, (col, mk, ls, lbl) in palette.items():
        ys, q25s, q75s = [], [], []
        for d in d_vals:
            v = bg_df[(bg_df["dataset_id"] == f"synth/D-sweep/shared/D={d}") & (bg_df["method_id"] == m_id)]["ari_all"].dropna()
            ys.append(float(v.median()) if len(v) else np.nan)
            q25s.append(float(np.percentile(v, 25)) if len(v) else np.nan)
            q75s.append(float(np.percentile(v, 75)) if len(v) else np.nan)
        ax.plot(d_vals, ys, color=col, marker=mk, ls=ls, lw=2.0 if "dist_lr" in m_id else 1.4, label=lbl)
        if "dist_lr" in m_id:
            ax.fill_between(d_vals, q25s, q75s, color=col, alpha=0.14)
    ax.set_xscale("log", base=2)
    ax.set_xticks(d_vals)
    ax.set_xticklabels([str(d) for d in d_vals])
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Channels D")
    ax.set_ylabel("ARI_all (median ± IQR, 5 seeds)")
    ax.set_title("A. Synthetic holdout3: D-sweep Shared (bg)", fontweight="bold")
    ax.grid(alpha=0.25, ls="--")

    # Panel B: N-sweep (bg)
    ax = axes[1]
    for m_id, (col, mk, ls, lbl) in palette.items():
        ys = []
        for npc in npc_vals:
            v = bg_df[(bg_df["dataset_id"] == f"synth/N-sweep/npc={npc}") & (bg_df["method_id"] == m_id)]["ari_all"].dropna()
            ys.append(float(v.median()) if len(v) else np.nan)
        ax.plot(npc_vals, ys, color=col, marker=mk, ls=ls, lw=2.0 if "dist_lr" in m_id else 1.4, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(npc_vals)
    ax.set_xticklabels([str(n) for n in npc_vals])
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Objects per class (npc, D=2)")
    ax.set_title("B. Synthetic holdout3: N-sweep (bg)", fontweight="bold")
    ax.grid(alpha=0.25, ls="--")

    # Panel C: Paired min_ms check (models.py:193 vs fixed min_ms=3) on D-sweep shared D>=2
    ax = axes[2]
    d_ge2 = [2, 4, 8, 16]
    for m_id, col, lbl in (
        ("distlagfuse_plscan_dist_lr", "#0072B2", "models.py:193 min_ms (frozen)"),
        ("distlagfuse_plscan_dist_lr_minms3", "#D55E00", "Fixed min_ms = 3"),
    ):
        ys, q25s, q75s = [], [], []
        for d in d_ge2:
            v = bg_df[(bg_df["dataset_id"] == f"synth/D-sweep/shared/D={d}") & (bg_df["method_id"] == m_id)]["background_f1"].dropna()
            ys.append(float(v.median()) if len(v) else np.nan)
            q25s.append(float(np.percentile(v, 25)) if len(v) else np.nan)
            q75s.append(float(np.percentile(v, 75)) if len(v) else np.nan)
        ax.plot(d_ge2, ys, color=col, marker="o", lw=2.2, label=lbl)
        ax.fill_between(d_ge2, q25s, q75s, color=col, alpha=0.14)
    ax.set_xscale("log", base=2)
    ax.set_xticks(d_ge2)
    ax.set_xticklabels([str(d) for d in d_ge2])
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Channels D (>= 2)")
    ax.set_ylabel("Background F1 (median ± IQR)")
    ax.set_title("C. Paired min_ms Scaling Audit (D >= 2)", fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower left")
    ax.grid(alpha=0.25, ls="--")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=8.5, frameon=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    for ext in ("png", "svg"):
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight", dpi=220)
    plt.close(fig)


def _plot_real_overview(rdf: pd.DataFrame, out_base: Path) -> None:
    """2x2 overview of UEA holdout3 and UCR holdout3 (Clean ARI_strict vs +30% Bg ARI_all)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), dpi=220)
    panels = [
        (axes[0, 0], "uea", "none", "ari_strict", "A. UEA holdout3 Clean (6 datasets, ARI_strict)"),
        (axes[0, 1], "uea", "bg", "ari_all", "B. UEA holdout3 +30% Bg (6 ds x 3 types, ARI_all)"),
        (axes[1, 0], "ucr", "none", "ari_strict", "C. UCR holdout3 Clean (6 datasets, ARI_strict)"),
        (axes[1, 1], "ucr", "bg", "ari_all", "D. UCR holdout3 +30% Bg (6 ds x 3 types, ARI_all)"),
    ]
    for ax, blk, regime, metric, title in panels:
        sub = rdf[(rdf["block"] == blk) & (~rdf["scale_stress"]) & (rdf["status"] == "ok")].copy()
        if regime == "none":
            sub = sub[sub["bg_type"] == "none"]
            g = sub.groupby("method_id")[metric].agg(["median", lambda s: np.percentile(s, 25), lambda s: np.percentile(s, 75)])
        else:
            sub = sub[sub["bg_type"].isin(BG_TYPES)]
            # First median over seeds per (dataset, bg_type, method), then across 18 instances
            ds_med = sub.groupby(["dataset_id", "bg_type", "method_id"], as_index=False)[metric].median()
            g = ds_med.groupby("method_id")[metric].agg(["median", lambda s: np.percentile(s, 25), lambda s: np.percentile(s, 75)])
        g.columns = ["median", "q25", "q75"]
        g = g.sort_values("median", ascending=True)
        y_pos = np.arange(len(g))
        colors = [
            "#0072B2" if m.startswith("distlagfuse_plscan_dist_") else ("#009E73" if m.startswith("distlabellagfuse") else "#64748B")
            for m in g.index
        ]
        ax.barh(y_pos, g["median"].values, color=colors, alpha=0.88, height=0.62)
        ax.errorbar(
            g["median"].values,
            y_pos,
            xerr=[g["median"].values - g["q25"].values, g["q75"].values - g["median"].values],
            fmt="none",
            ecolor="#111827",
            elinewidth=1.1,
            capsize=2.5,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([METHOD_LABELS.get(m, m) for m in g.index], fontsize=8.5)
        ax.set_xlabel(f"Median {metric} (± IQR)", fontsize=9.0)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_xlim(-0.05, 1.0)
        ax.grid(axis="x", alpha=0.25, ls="--")

    fig.suptitle("One-Shot holdout3 Verification (v0.4.1-paper-freeze, 6 UEA + 6 UCR)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    for ext in ("png", "svg"):
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4.1: One-shot holdout3 verification")
    parser.add_argument("--outer-workers", type=int, default=6, help="Outer parallel workers (default: 6)")
    parser.add_argument("--pass1-timeout", type=float, default=600.0, help="Pass 1 timeout (default: 600.0)")
    parser.add_argument("--pass2-timeout", type=float, default=7200.0, help="Pass 2 timeout (default: 7200.0)")
    parser.add_argument("--cap-timeout", type=float, default=7200.0, help="Symmetric aggregation cap (default: 7200.0)")
    parser.add_argument("--skip-pass2", action="store_true", help="Skip Pass 2 retry of timeouts")
    parser.add_argument("--only-postprocess", action="store_true", help="Re-run stats & plots from results/summary.csv")
    parser.add_argument(
        "--blocks",
        nargs="+",
        choices=["synthetic", "uea", "ucr"],
        default=["synthetic", "uea", "ucr"],
        help="Blocks to execute (default: synthetic uea ucr)",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if args.only_postprocess:
        metrics_path = RESULTS_DIR / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing {metrics_path}")
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        capped = apply_timeout_cap(payload["records"], float(args.cap_timeout))
        write_metrics_json(
            RESULTS_DIR / "metrics.json",
            capped,
            benchmark_id=BENCHMARK_ID,
            split=SPLIT,
            outer_workers=int(args.outer_workers),
            timeout_sec=float(args.cap_timeout),
        )
        write_summary_csv(RESULTS_DIR / "summary.csv", capped, benchmark_id=BENCHMARK_ID)
        df = pd.read_csv(RESULTS_DIR / "summary.csv")
        _, _, donor_inv = build_holdout3_singleton_pools()
        uea_inv = {
            ds: {
                "shape": list(load_uea(ds, allow_holdout3=True).X.shape),
                "n_classes": int(load_uea(ds, allow_holdout3=True).meta["n_classes"]),
            }
            for ds in UEA_HOLDOUT3
        }
        ucr_inv = {
            ds: {
                "shape": list(load_ucr(ds, allow_holdout3=True).X.shape),
                "n_classes": int(load_ucr(ds, allow_holdout3=True).meta["n_classes"]),
            }
            for ds in UCR_HOLDOUT3
        }
        analyze_and_plot(
            df,
            records=capped,
            donor_inventory=donor_inv,
            uea_inventory=uea_inv,
            ucr_inventory=ucr_inv,
            outer_workers=int(args.outer_workers),
            cap_timeout=float(args.cap_timeout),
        )
        print(f"Post-processing complete in {time.perf_counter() - t0:.1f}s.", flush=True)
        return 0

    all_records: list[dict[str, Any]] = []
    donor_inventory: dict[str, Any] = {}
    uea_inventory: dict[str, Any] = {}
    ucr_inventory: dict[str, Any] = {}

    need_real = ("uea" in args.blocks) or ("ucr" in args.blocks)
    uea_pool: dict[tuple[str, int], np.ndarray] = {}
    ucr_pool: dict[tuple[str, int], np.ndarray] = {}
    if need_real:
        print("Building isolated holdout3 singleton donor pools...", flush=True)
        uea_pool, ucr_pool, donor_inventory = build_holdout3_singleton_pools()
        print(
            f"  Pools ready: UCR 1D={donor_inventory['ucr_singleton_k_pool']} classes; "
            f"UEA Tier1={donor_inventory['uea_singleton_k_pool_tier1']}, "
            f"UEA Total={donor_inventory['uea_singleton_k_pool_total']} classes.",
            flush=True,
        )

    if "synthetic" in args.blocks:
        all_records.extend(
            run_block_synthetic(
                outer_workers=int(args.outer_workers),
                pass1_timeout=float(args.pass1_timeout),
                pass2_timeout=float(args.pass2_timeout),
                skip_pass2=bool(args.skip_pass2),
            )
        )

    if "uea" in args.blocks:
        uea_recs, uea_inventory = run_block_uea(
            uea_pool,
            outer_workers=int(args.outer_workers),
            pass1_timeout=float(args.pass1_timeout),
            pass2_timeout=float(args.pass2_timeout),
            skip_pass2=bool(args.skip_pass2),
        )
        all_records.extend(uea_recs)

    if "ucr" in args.blocks:
        ucr_recs, ucr_inventory = run_block_ucr(
            ucr_pool,
            outer_workers=int(args.outer_workers),
            pass1_timeout=float(args.pass1_timeout),
            pass2_timeout=float(args.pass2_timeout),
            skip_pass2=bool(args.skip_pass2),
        )
        all_records.extend(ucr_recs)

    # Deduplicate by cache key (safety) and apply symmetric 7200s cap
    dedup: dict[str, dict[str, Any]] = {}
    for rec in all_records:
        k = make_cache_key(
            dataset_id=rec["dataset_id"],
            bg_type=rec["bg_type"],
            bg_fraction_target=rec["bg_fraction_target"],
            scale_stress=rec["scale_stress"],
            seed=rec["seed"],
            method_id=rec["method_id"],
            mode=rec["mode"],
            noise_mode=rec["noise_mode"],
        )
        dedup[k] = rec
    ordered = sorted(
        dedup.values(),
        key=lambda r: (
            _block_tag(r["dataset_id"]),
            r["dataset_id"],
            r["bg_type"],
            bool(r["scale_stress"]),
            int(r["seed"]),
            r["method_id"],
        ),
    )

    capped_records = apply_timeout_cap(ordered, float(args.cap_timeout))
    json_path = write_metrics_json(
        RESULTS_DIR / "metrics.json",
        capped_records,
        benchmark_id=BENCHMARK_ID,
        split=SPLIT,
        outer_workers=int(args.outer_workers),
        timeout_sec=float(args.cap_timeout),
    )
    csv_path = write_summary_csv(
        RESULTS_DIR / "summary.csv",
        capped_records,
        benchmark_id=BENCHMARK_ID,
    )
    df = pd.read_csv(csv_path)
    stats_out = analyze_and_plot(
        df,
        records=capped_records,
        donor_inventory=donor_inventory,
        uea_inventory=uea_inventory,
        ucr_inventory=ucr_inventory,
        outer_workers=int(args.outer_workers),
        cap_timeout=float(args.cap_timeout),
    )

    g = stats_out["completion"]["global"]
    print(
        f"[holdout3_verification] COMPLETE in {time.perf_counter() - t0:.1f}s | "
        f"ok={g['n_completed']}/{g['n_total']} timeout={g['n_timeout']} err={g['n_error']} "
        f">600s={g['n_gt_600s']}",
        flush=True,
    )
    print(f"  JSON:  {json_path}", flush=True)
    print(f"  CSV:   {csv_path}", flush=True)
    print(f"  STATS: {RESULTS_DIR / 'stats_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
