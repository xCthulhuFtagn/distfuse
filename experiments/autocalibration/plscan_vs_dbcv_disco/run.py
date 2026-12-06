#!/usr/bin/env python3
"""Phase 2.3: Unsupervised Stage-1 threshold selectors (PLSCAN vs DBCV vs DISCO vs A5m),
D >= 2 per-channel background scaling audit (models.py:193), and distance-vs-size freeze study.

Strictly uses `dev` synthetic datasets (SYNTH_DEV_SEEDS = 202611001..202611005).
Never touches any `holdout3` seeds or UEA/UCR datasets.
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
import hashlib
import json
import multiprocessing as mp
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

_EXP_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _EXP_DIR.parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common.runner import (
    evaluate_run,
    write_metrics_json,
    write_summary_csv,
)
from benchmarks.common.stats import (
    friedman_wilcoxon_holm,
    paired_wilcoxon,
    plot_cd_diagram,
    sign_test,
)
from benchmarks.common.thresholds import ALL_SELECTORS, select_stage1_thresholds
from distfuse import DistLagFuse
from distfuse.cluster._background import background_rule as apply_background_rule
from distfuse.cluster._background import three_valued
from distfuse.cluster._stage1_auto import select_plscan
from distfuse.datasets.synthetic import (
    N_TYPES,
    N_VARIANTS,
    SHAPES,
    T as BASE_T,
    aggregate,
    background,
    make_hist,
    make_scaling,
    noisy,
)
from distfuse.distances import DistanceMatrices
from distfuse.distances._storage import Scratch

BENCHMARK_ID = "plscan_vs_dbcv_disco"
SYNTH_DEV_SEEDS: tuple[int, ...] = (202611001, 202611002, 202611003, 202611004, 202611005)
# Guard against accidental holdout3 leakage
assert not any(202699001 <= s <= 202699005 for s in SYNTH_DEV_SEEDS)

IMBALANCE_20_1_SIZES: tuple[int, ...] = (10, 12, 16, 22, 30, 42, 60, 90, 135, 200)
# 10 distinct classes spanning all 5 shape families (2 variants per shape family)
IMBALANCE_20_1_LABELS: tuple[int, ...] = (0, 2, 4, 6, 8, 10, 12, 14, 16, 18)

SELECTOR_METHODS: tuple[str, ...] = (*ALL_SELECTORS, "fixed_30_10")
SCALABLE_SELECTOR_METHODS: tuple[str, ...] = (
    "plscan_distance",
    "plscan_size",
    "plscan_35log",
    "a5m",
    "fixed_30_10",
)

METHOD_LABELS: dict[str, str] = {
    "plscan_distance": "PLSCAN(dist)",
    "plscan_size": "PLSCAN(size)",
    "plscan_35log": "PLSCAN(35log)",
    "a5m": "A5m",
    "dbcv": "DBCV",
    "disco": "DISCO",
    "fixed_30_10": "Fixed 30/10",
}

CACHE_DIR = _REPO_ROOT / "benchmarks" / "data" / "_cache_plscan_vs_dbcv_disco"
SCRATCH_DIR = CACHE_DIR / "_scratch"
RESULTS_DIR = _EXP_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


@dataclass(frozen=True)
class DatasetSpec:
    tier: str          # "tier1_le2000" or "tier2_large_n"
    family: str        # "D_shared", "D_distractor", "N_sweep", "T_sweep", "imbalance_20_1", "hist_1d"
    scenario: str      # human-readable scenario id without seed/mode
    kind: str          # "scaling", "t_sweep", "imbalance_20_1", "hist"
    seed: int
    mode: str          # "bg" or "nobg"
    d: int
    npc: int
    length: int
    scaling_scenario: str = "shared"

    @property
    def dataset_id(self) -> str:
        return f"{self.scenario}__{self.mode}"

    @property
    def cache_key(self) -> str:
        raw = f"v1|{self.tier}|{self.dataset_id}|{self.seed}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def build_dataset_specs() -> list[DatasetSpec]:
    """Construct the full dev benchmark suite (190 Tier-1 + 20 Tier-2 = 210 datasets)."""
    specs: list[DatasetSpec] = []
    for mode in ("bg", "nobg"):
        for seed in SYNTH_DEV_SEEDS:
            # 1. D-sweep shared: D in {1, 2, 4, 8, 16, 32} (D=2 also serves npc=40 & T=500)
            for d in (1, 2, 4, 8, 16, 32):
                specs.append(
                    DatasetSpec(
                        tier="tier1_le2000",
                        family="D_shared",
                        scenario=f"shared_D{d}",
                        kind="scaling",
                        seed=seed,
                        mode=mode,
                        d=d,
                        npc=40,
                        length=500,
                        scaling_scenario="shared",
                    )
                )
            # 2. D-sweep distractor: D in {2, 4, 8, 16, 32}
            for d in (2, 4, 8, 16, 32):
                specs.append(
                    DatasetSpec(
                        tier="tier1_le2000",
                        family="D_distractor",
                        scenario=f"distractor_D{d}",
                        kind="scaling",
                        seed=seed,
                        mode=mode,
                        d=d,
                        npc=40,
                        length=500,
                        scaling_scenario="distractor",
                    )
                )
            # 3. N-sweep: npc in {5, 10, 20, 80} at D=2 (npc=40 is shared_D2; npc=160 is Tier 2)
            for npc in (5, 10, 20, 80):
                specs.append(
                    DatasetSpec(
                        tier="tier1_le2000",
                        family="N_sweep",
                        scenario=f"N_sweep_npc{npc}",
                        kind="scaling",
                        seed=seed,
                        mode=mode,
                        d=2,
                        npc=npc,
                        length=500,
                        scaling_scenario="shared",
                    )
                )
            # 4. T-sweep: T in {125, 250, 1000} at D=2, npc=40 (T=500 is shared_D2)
            for length in (125, 250, 1000):
                specs.append(
                    DatasetSpec(
                        tier="tier1_le2000",
                        family="T_sweep",
                        scenario=f"T_sweep_T{length}",
                        kind="t_sweep",
                        seed=seed,
                        mode=mode,
                        d=2,
                        npc=40,
                        length=length,
                        scaling_scenario="shared",
                    )
                )
            # 5. 20:1 class imbalance (PROTOCOL.md §5.2): N_sig=617, N_bg=154 (20% bg), D=2, T=500
            specs.append(
                DatasetSpec(
                    tier="tier1_le2000",
                    family="imbalance_20_1",
                    scenario="imbalance_20_1",
                    kind="imbalance_20_1",
                    seed=seed,
                    mode=mode,
                    d=2,
                    npc=0,
                    length=500,
                    scaling_scenario="shared",
                )
            )
            # 6. Tier-2 large-N: npc=160 (N=3840 bg / 3200 nobg) & HIST-1D (N=4800 bg / 4000 nobg)
            specs.append(
                DatasetSpec(
                    tier="tier2_large_n",
                    family="N_sweep",
                    scenario="N_sweep_npc160",
                    kind="scaling",
                    seed=seed,
                    mode=mode,
                    d=2,
                    npc=160,
                    length=500,
                    scaling_scenario="shared",
                )
            )
            specs.append(
                DatasetSpec(
                    tier="tier2_large_n",
                    family="hist_1d",
                    scenario="HIST_1D",
                    kind="hist",
                    seed=seed,
                    mode=mode,
                    d=1,
                    npc=200,
                    length=500,
                    scaling_scenario="shared",
                )
            )
    return specs


def make_imbalance_20_1(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate PROTOCOL.md §5.2 20:1 class-imbalance dataset (D=2, T=500, N_sig=617, N_bg=154)."""
    sig_labels = np.concatenate(
        [
            np.full(sz, cls_idx, dtype=np.int64)
            for cls_idx, sz in enumerate(IMBALANCE_20_1_SIZES)
        ]
    )
    n_sig = len(sig_labels)
    n_bg = int(round(n_sig * 0.20 / 0.80))  # 154
    y_raw = np.concatenate([sig_labels, np.full(n_bg, -1, dtype=np.int64)])
    d = 2
    x = np.empty((len(y_raw), BASE_T, d), dtype=np.float32)
    for channel in range(d):
        rs = np.random.RandomState(seed + 1009 * channel)
        for i, lbl in enumerate(y_raw):
            if lbl < 0:
                x[i, :, channel] = background(rs, scale=1)
                continue
            code = IMBALANCE_20_1_LABELS[int(lbl)]
            typ, variant = divmod(code, N_VARIANTS)
            typ = (typ + channel) % N_TYPES
            x[i, :, channel] = noisy(SHAPES[typ](variant, scale=1), rs, scale=1)
    order = np.random.default_rng(seed + 991).permutation(len(y_raw))
    return x[order], y_raw[order]


def generate_dataset(spec: DatasetSpec) -> tuple[np.ndarray, np.ndarray]:
    """Generate (X, y) deterministically for a dev DatasetSpec."""
    if spec.kind == "scaling":
        x, y = make_scaling(spec.d, spec.scaling_scenario, spec.seed, n_per_class=spec.npc)
    elif spec.kind == "t_sweep":
        x_fine, y = make_scaling(spec.d, "shared", spec.seed, n_per_class=spec.npc, scale=4)
        x = aggregate(x_fine, spec.length)
    elif spec.kind == "imbalance_20_1":
        x, y = make_imbalance_20_1(spec.seed)
    elif spec.kind == "hist":
        x, y = make_hist(spec.d, spec.seed)
    else:
        raise ValueError(f"Unknown dataset kind: {spec.kind!r}")

    if spec.mode == "nobg":
        keep = y >= 0
        x = x[keep]
        y = y[keep]
    return x, y


def _cluster_size_stats(labels: np.ndarray) -> dict[str, float | int]:
    """Unsupervised cluster-size statistics from Stage-1 labels (zero ground-truth labels)."""
    n = len(labels)
    assigned = labels[labels >= 0]
    if len(assigned) == 0:
        return {
            "s1_n_clusters": 0,
            "s1_core_fraction": 0.0,
            "s1_max_cluster_frac": 0.0,
            "s1_min_cluster_frac": 0.0,
            "s1_size_ratio": 1.0,
            "s1_size_cv": 0.0,
        }
    _, counts = np.unique(assigned, return_counts=True)
    return {
        "s1_n_clusters": int(len(counts)),
        "s1_core_fraction": float(len(assigned) / max(n, 1)),
        "s1_max_cluster_frac": float(counts.max() / max(n, 1)),
        "s1_min_cluster_frac": float(counts.min() / max(n, 1)),
        "s1_size_ratio": float(counts.max() / max(int(counts.min()), 1)),
        "s1_size_cv": float(counts.std() / max(float(counts.mean()), 1e-12)),
    }


def _matrix_stats(fused: np.ndarray) -> dict[str, float]:
    """Unsupervised matrix & local-density statistics (zero ground-truth labels)."""
    n = len(fused)
    k3 = min(3, n - 1)
    k5 = min(5, n - 1)
    core3 = np.partition(fused, k3, axis=1)[:, k3]
    core5 = np.partition(fused, k5, axis=1)[:, k5]
    iu = np.triu_indices(n, 1)
    tri = fused[iu]
    return {
        "core3_q95_q50": float(np.quantile(core3, 0.95) / max(float(np.quantile(core3, 0.50)), 1e-8)),
        "core5_q95_q50": float(np.quantile(core5, 0.95) / max(float(np.quantile(core5, 0.50)), 1e-8)),
        "fused_q90_q10": float(np.quantile(tri, 0.90) / max(float(np.quantile(tri, 0.10)), 1e-8)),
        "fused_iqr": float(np.quantile(tri, 0.75) - np.quantile(tri, 0.25)),
    }


def _make_record(
    spec: DatasetSpec,
    y: np.ndarray,
    method_id: str,
    metrics: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_sig = int((y >= 0).sum())
    n_bg_actual = int((y < 0).sum())
    n_total = int(len(y))
    n_classes_true = int(len(np.unique(y[y >= 0])))
    bg_frac = float(n_bg_actual / n_total) if n_total > 0 else 0.0
    rec: dict[str, Any] = {
        "benchmark_id": BENCHMARK_ID,
        "dataset_id": spec.dataset_id,
        "split": "dev",
        "n_sig": n_sig,
        "n_bg_target": n_bg_actual,
        "n_bg_actual": n_bg_actual,
        "n_total": n_total,
        "length": int(spec.length),
        "n_channels": int(spec.d),
        "n_classes_true": n_classes_true,
        "bg_type": "none" if spec.mode == "nobg" else "iaaft",  # placeholder overwritten below? No: use exact schema
        "bg_fraction_target": bg_frac,
        "bg_fraction_actual": bg_frac,
        "scale_stress": False,
        "seed": int(spec.seed),
        "method_id": method_id,
        "mode": "unknown_k",
        "noise_mode": "assign" if spec.mode == "nobg" else "background",
        "status": "ok",
        "error_message": None,
        "metrics": metrics,
    }
    # For synthetic data with built-in polynomial+harmonic background, keep PROTOCOL enum clean:
    # "none" when nobg, "synthetic" when bg (write_metrics_json preserves exact string).
    rec["bg_type"] = "none" if spec.mode == "nobg" else "synthetic"
    if extra is not None:
        rec["extra"] = extra
    return rec


def process_single_dataset(spec: DatasetSpec, *, use_cache: bool = True) -> dict[str, Any]:
    """Run all selectors + Stage 2 + D>=2 min_ms audit on ONE precomputed DistFuse panel."""
    cache_file = CACHE_DIR / f"{spec.cache_key}.json"
    if use_cache and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("version") == 1:
                return cached
        except Exception:
            pass

    with threadpool_limits(limits=1):
        x, y = generate_dataset(spec)
        n = len(x)
        need_views = spec.mode == "bg"

        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with DistanceMatrices(views=need_views, scratch_dir=str(SCRATCH_DIR)).fit_transform(x) as dist:
            matrix_runtime_sec = float(time.perf_counter() - t0)
            fused = np.asarray(dist.fused, dtype=np.float64)
            mstats = _matrix_stats(fused)

            selectors = (
                SELECTOR_METHODS if spec.tier == "tier1_le2000" else SCALABLE_SELECTOR_METHODS
            )

            # 1. Run each Stage-1 selector on the IDENTICAL fused matrix
            sel_results: dict[str, dict[str, Any]] = {}
            for sel in selectors:
                if sel == "fixed_30_10":
                    sel_results[sel] = {
                        "selector": "fixed_30_10",
                        "min_cluster_size": 30,
                        "min_samples": 10,
                        "score": 0.0,
                        "n_clusters": 0,
                        "core_fraction": 0.0,
                        "reliable": True,
                        "runtime_sec": 0.0,
                        "s1_stats": {},
                    }
                else:
                    r = select_stage1_thresholds(fused, sel, method="eom", min_ms=None)
                    sel_results[sel] = {
                        "selector": sel,
                        "min_cluster_size": int(r["min_cluster_size"]),
                        "min_samples": int(r["min_samples"]),
                        "score": float(r["score"]),
                        "n_clusters": int(r["n_clusters"]),
                        "core_fraction": float(r["core_fraction"]),
                        "reliable": bool(r["reliable"]),
                        "runtime_sec": float(r["runtime_sec"]),
                        "s1_stats": _cluster_size_stats(r["labels"]),
                    }

            # Fill fixed_30_10 s1_stats cleanly if needed (not used for meta-rule, just completeness)
            # 2. Run Stage 2 once per unique (mcs, ms) with shared_thresh background rule
            stage2_shared_cache: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
            # Also for bg mode + PLSCAN (distance & size): cache Stage 2 WITHOUT background rule
            # so we can cleanly apply per_view_min_ms vs per_view_unscaled on identical Stage 2 output!
            stage2_nobg_rule_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]] = {}

            def run_stage2_shared(mcs: int, ms: int) -> tuple[np.ndarray, float]:
                key = (int(mcs), int(ms))
                if key not in stage2_shared_cache:
                    t_s2 = time.perf_counter()
                    if spec.mode == "nobg":
                        est = DistLagFuse(
                            distance="precomputed",
                            min_cluster_size=int(mcs),
                            min_samples=int(ms),
                            noise="assign",
                            background_rule=None,
                            blas_threads=1,
                            scratch_dir=str(SCRATCH_DIR),
                        ).fit(dist)
                    else:
                        est = DistLagFuse(
                            distance="precomputed",
                            min_cluster_size=int(mcs),
                            min_samples=int(ms),
                            background_min_cluster_size=int(mcs),
                            background_min_samples=int(ms),
                            noise="background",
                            background_rule="LR",
                            blas_threads=1,
                            scratch_dir=str(SCRATCH_DIR),
                        ).fit(dist)
                    dt_s2 = float(time.perf_counter() - t_s2)
                    stage2_shared_cache[key] = (np.asarray(est.labels_, dtype=np.int64), dt_s2)
                return stage2_shared_cache[key]

            def run_stage2_for_per_view(mcs: int, ms: int) -> tuple[np.ndarray, np.ndarray, float]:
                key = (int(mcs), int(ms))
                if key not in stage2_nobg_rule_cache:
                    t_s2 = time.perf_counter()
                    est = DistLagFuse(
                        distance="precomputed",
                        min_cluster_size=int(mcs),
                        min_samples=int(ms),
                        noise="background",
                        background_rule=None,
                        blas_threads=1,
                        scratch_dir=str(SCRATCH_DIR),
                    ).fit(dist)
                    dt_s2 = float(time.perf_counter() - t_s2)
                    stage2_nobg_rule_cache[key] = (
                        np.asarray(est.partition_, dtype=np.int64),
                        np.asarray(est.source_, dtype=object),
                        dt_s2,
                    )
                return stage2_nobg_rule_cache[key]

            records: list[dict[str, Any]] = []
            selector_rows: list[dict[str, Any]] = []
            min_ms_rows: list[dict[str, Any]] = []

            for sel in selectors:
                sr = sel_results[sel]
                mcs, ms = sr["min_cluster_size"], sr["min_samples"]
                labels, dt_s2 = run_stage2_shared(mcs, ms)
                end2end_sec = matrix_runtime_sec + sr["runtime_sec"] + dt_s2
                ev = evaluate_run(y, labels, runtime_sec=end2end_sec, peak_ram_mb=None, status="ok")
                extra = {
                    "tier": spec.tier,
                    "family": spec.family,
                    "scenario": spec.scenario,
                    "selector": sel,
                    "selected_mcs": mcs,
                    "selected_ms": ms,
                    "selector_score": sr["score"],
                    "selector_reliable": sr["reliable"],
                    "selector_runtime_sec": sr["runtime_sec"],
                    "stage2_runtime_sec": dt_s2,
                    "matrix_runtime_sec": matrix_runtime_sec,
                    **sr["s1_stats"],
                    **mstats,
                }
                records.append(
                    _make_record(spec, y, f"selector_{sel}", ev, extra=extra)
                )
                selector_rows.append(
                    {
                        "tier": spec.tier,
                        "family": spec.family,
                        "scenario": spec.scenario,
                        "dataset_id": spec.dataset_id,
                        "mode": spec.mode,
                        "seed": spec.seed,
                        "n_total": int(n),
                        "n_sig": int((y >= 0).sum()),
                        "n_bg": int((y < 0).sum()),
                        "length": int(spec.length),
                        "n_channels": int(spec.d),
                        "n_classes_true": int(len(np.unique(y[y >= 0]))),
                        "selector": sel,
                        "selected_mcs": mcs,
                        "selected_ms": ms,
                        "selector_score": sr["score"],
                        "selector_reliable": sr["reliable"],
                        "selector_runtime_sec": sr["runtime_sec"],
                        "stage2_runtime_sec": dt_s2,
                        "matrix_runtime_sec": matrix_runtime_sec,
                        "total_runtime_sec": end2end_sec,
                        **ev,
                        **sr["s1_stats"],
                        **mstats,
                    }
                )

            # 3. Goal 2: D >= 2 per-channel background scaling audit (and D=1 native comparison)
            if spec.mode == "bg" and spec.d >= 2:
                scaled_min_ms = max(3, min(10, int(round(np.log2(max(8, n))))))
                for pm_mode, sel_name in (("distance", "plscan_distance"), ("size", "plscan_size")):
                    sr = sel_results[sel_name]
                    mcs_f, ms_f = sr["min_cluster_size"], sr["min_samples"]
                    base_part, base_src, dt_s2_base = run_stage2_for_per_view(mcs_f, ms_f)

                    # Variant A: shared_thresh (already evaluated in Goal 1)
                    shared_rec = [r for r in records if r["method_id"] == f"selector_{sel_name}"][0]
                    min_ms_rows.append(
                        {
                            "tier": spec.tier,
                            "family": spec.family,
                            "scenario": spec.scenario,
                            "dataset_id": spec.dataset_id,
                            "seed": spec.seed,
                            "n_total": int(n),
                            "n_channels": int(spec.d),
                            "length": int(spec.length),
                            "n_classes_true": int(len(np.unique(y[y >= 0]))),
                            "persistence_measure": pm_mode,
                            "bg_variant": "shared_thresh",
                            "min_ms_bound": None,
                            "mean_view_ms": float(ms_f),
                            "mean_view_mcs": float(mcs_f),
                            "view_runtime_sec": 0.0,
                            **shared_rec["metrics"],
                        }
                    )

                    # Variant B (per_view_min_ms: models.py:193) and Variant C (per_view_unscaled: min_ms=None)
                    for bg_var, min_ms_val in (
                        ("per_view_min_ms", scaled_min_ms),
                        ("per_view_unscaled", None),
                    ):
                        t_v = time.perf_counter()
                        unanimous = np.ones(n, dtype=bool)
                        v_ms_list: list[int] = []
                        v_mcs_list: list[int] = []
                        with Scratch(str(SCRATCH_DIR), n, copies=2) as sc:
                            for ch_name in dist.view_channels:
                                v_info, v_lab = select_plscan(
                                    dist.views[ch_name],
                                    sc,
                                    mode="auto",
                                    method="eom",
                                    min_ms=min_ms_val,
                                    persistence_measure=pm_mode,
                                )
                                unanimous &= np.asarray(v_lab) < 0
                                v_ms_list.append(int(v_info["min_samples"]))
                                v_mcs_list.append(int(v_info["min_cluster_size"]))
                        dt_views = float(time.perf_counter() - t_v)
                        lab_lr, src_lr = apply_background_rule(base_part, base_src, unanimous, "LR")
                        final_lab = three_valued(lab_lr, src_lr)
                        tot_sec = matrix_runtime_sec + sr["runtime_sec"] + dt_s2_base + dt_views
                        ev_v = evaluate_run(y, final_lab, runtime_sec=tot_sec, peak_ram_mb=None, status="ok")
                        records.append(
                            _make_record(
                                spec,
                                y,
                                f"distlagfuse_{sel_name}_{bg_var}",
                                ev_v,
                                extra={
                                    "tier": spec.tier,
                                    "family": spec.family,
                                    "scenario": spec.scenario,
                                    "persistence_measure": pm_mode,
                                    "bg_variant": bg_var,
                                    "min_ms_bound": min_ms_val,
                                    "mean_view_ms": float(np.mean(v_ms_list)),
                                    "mean_view_mcs": float(np.mean(v_mcs_list)),
                                    "view_runtime_sec": dt_views,
                                },
                            )
                        )
                        min_ms_rows.append(
                            {
                                "tier": spec.tier,
                                "family": spec.family,
                                "scenario": spec.scenario,
                                "dataset_id": spec.dataset_id,
                                "seed": spec.seed,
                                "n_total": int(n),
                                "n_channels": int(spec.d),
                                "length": int(spec.length),
                                "n_classes_true": int(len(np.unique(y[y >= 0]))),
                                "persistence_measure": pm_mode,
                                "bg_variant": bg_var,
                                "min_ms_bound": min_ms_val,
                                "mean_view_ms": float(np.mean(v_ms_list)),
                                "mean_view_mcs": float(np.mean(v_mcs_list)),
                                "view_runtime_sec": dt_views,
                                **ev_v,
                            }
                        )

    payload = {
        "version": 1,
        "dataset_id": spec.dataset_id,
        "seed": spec.seed,
        "records": records,
        "selector_rows": selector_rows,
        "min_ms_rows": min_ms_rows,
    }
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{spec.cache_key}.", suffix=".tmp", dir=CACHE_DIR)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, allow_nan=False)
            os.replace(tmp_name, cache_file)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    return payload


def _worker_call(args: tuple[DatasetSpec, bool]) -> dict[str, Any]:
    spec, use_cache = args
    return process_single_dataset(spec, use_cache=use_cache)


def _primary_ari(df: pd.DataFrame) -> pd.Series:
    return np.where(df["mode"] == "bg", df["ari_all"], df["ari_strict"])


def analyze_results(sel_df: pd.DataFrame, min_ms_df: pd.DataFrame) -> dict[str, Any]:
    """Compute all statistical tests, failure rates, min_ms audit, and meta-rule evaluation."""
    sel_df = sel_df.copy()
    sel_df["primary_ari"] = _primary_ari(sel_df)

    # --- 1. Tier 1 (all 7 methods on identical 190 datasets) ---
    t1 = sel_df[sel_df["tier"] == "tier1_le2000"].copy()
    t1_piv = t1.pivot_table(
        index=["dataset_id", "seed", "mode", "family", "scenario", "n_total", "n_channels"],
        columns="selector",
        values="primary_ari",
    )
    best_per_ds = t1_piv.max(axis=1)
    best_fixed = t1_piv["fixed_30_10"]

    tier1_summary: list[dict[str, Any]] = []
    for m in SELECTOR_METHODS:
        sub = t1[t1["selector"] == m]
        vals = t1_piv[m].to_numpy(dtype=np.float64)
        deltas_best = vals - best_per_ds.to_numpy(dtype=np.float64)
        deltas_fixed = vals - best_fixed.to_numpy(dtype=np.float64)
        sub_bg = sub[sub["mode"] == "bg"]
        sub_nobg = sub[sub["mode"] == "nobg"]
        tier1_summary.append(
            {
                "selector": m,
                "label": METHOD_LABELS[m],
                "n_datasets": int(len(sub)),
                "primary_ari_median": float(np.median(vals)),
                "primary_ari_iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                "primary_ari_mean": float(np.mean(vals)),
                "bg_ari_all_median": float(sub_bg["ari_all"].median()),
                "bg_ari_all_iqr": float(sub_bg["ari_all"].quantile(0.75) - sub_bg["ari_all"].quantile(0.25)),
                "bg_f1_median": float(sub_bg["background_f1"].median()),
                "nobg_ari_strict_median": float(sub_nobg["ari_strict"].median()),
                "nobg_ari_strict_iqr": float(
                    sub_nobg["ari_strict"].quantile(0.75) - sub_nobg["ari_strict"].quantile(0.25)
                ),
                "cat_fail_lt_m010_vs_best": float(np.mean(deltas_best < -0.10)),
                "fail_lt_m005_vs_best": float(np.mean(deltas_best < -0.05)),
                "cat_fail_lt_m010_vs_30_10": float(np.mean(deltas_fixed < -0.10)),
                "selector_time_median_s": float(sub["selector_runtime_sec"].median()),
                "selector_time_mean_s": float(sub["selector_runtime_sec"].mean()),
                "total_time_median_s": float(sub["total_runtime_sec"].median()),
            }
        )

    # Friedman + Wilcoxon-Holm on Tier 1 (all 190, bg 95, nobg 95)
    piv_for_cd = t1_piv[list(SELECTOR_METHODS)].rename(columns=METHOD_LABELS)
    cd_all = plot_cd_diagram(
        piv_for_cd,
        FIGURES_DIR / "cd_diagram_all_tier1.png",
        title="Stage-1 Selectors: All Dev Datasets (N <= 1920, n=190)",
        higher_is_better=True,
        method="wilcoxon_holm",
    )
    cd_bg = plot_cd_diagram(
        piv_for_cd.loc[piv_for_cd.index.get_level_values("mode") == "bg"],
        FIGURES_DIR / "cd_diagram_bg_tier1.png",
        title="Stage-1 Selectors: With Background (n=95)",
        higher_is_better=True,
        method="wilcoxon_holm",
    )
    cd_nobg = plot_cd_diagram(
        piv_for_cd.loc[piv_for_cd.index.get_level_values("mode") == "nobg"],
        FIGURES_DIR / "cd_diagram_nobg_tier1.png",
        title="Stage-1 Selectors: Without Background (n=95)",
        higher_is_better=True,
        method="wilcoxon_holm",
    )

    # Pairwise Wilcoxon + sign tests: plscan_distance vs every other selector across subsets
    pairwise_tests: list[dict[str, Any]] = []
    subsets: dict[str, pd.DataFrame] = {
        "all_tier1": t1_piv,
        "bg_tier1": t1_piv[t1_piv.index.get_level_values("mode") == "bg"],
        "nobg_tier1": t1_piv[t1_piv.index.get_level_values("mode") == "nobg"],
        "D_shared": t1_piv[t1_piv.index.get_level_values("family") == "D_shared"],
        "D_distractor": t1_piv[t1_piv.index.get_level_values("family") == "D_distractor"],
        "N_sweep": t1_piv[t1_piv.index.get_level_values("family") == "N_sweep"],
        "T_sweep": t1_piv[t1_piv.index.get_level_values("family") == "T_sweep"],
        "imbalance_20_1": t1_piv[t1_piv.index.get_level_values("family") == "imbalance_20_1"],
    }
    for sub_name, piv in subsets.items():
        x_dist = piv["plscan_distance"].to_numpy(dtype=np.float64)
        for other in SELECTOR_METHODS:
            if other == "plscan_distance":
                continue
            y_oth = piv[other].to_numpy(dtype=np.float64)
            w = paired_wilcoxon(x_dist, y_oth)
            st = sign_test(x_dist, y_oth)
            pairwise_tests.append(
                {
                    "subset": sub_name,
                    "a": "plscan_distance",
                    "b": other,
                    "n": int(len(x_dist)),
                    "median_diff": float(w["median_diff"]),
                    "mean_diff": float(w["mean_diff"]),
                    "wins": int(w["wins"]),
                    "ties": int(w["ties"]),
                    "losses": int(w["losses"]),
                    "wilcoxon_p": float(w["p_value"]),
                    "sign_p": float(st["p_value"]),
                }
            )
    # Also plscan_size vs others on all_tier1 and imbalance_20_1
    for sub_name in ("all_tier1", "bg_tier1", "nobg_tier1", "imbalance_20_1"):
        piv = subsets[sub_name]
        x_sz = piv["plscan_size"].to_numpy(dtype=np.float64)
        for other in ("plscan_35log", "a5m", "dbcv", "disco", "fixed_30_10"):
            y_oth = piv[other].to_numpy(dtype=np.float64)
            w = paired_wilcoxon(x_sz, y_oth)
            st = sign_test(x_sz, y_oth)
            pairwise_tests.append(
                {
                    "subset": sub_name,
                    "a": "plscan_size",
                    "b": other,
                    "n": int(len(x_sz)),
                    "median_diff": float(w["median_diff"]),
                    "mean_diff": float(w["mean_diff"]),
                    "wins": int(w["wins"]),
                    "ties": int(w["ties"]),
                    "losses": int(w["losses"]),
                    "wilcoxon_p": float(w["p_value"]),
                    "sign_p": float(st["p_value"]),
                }
            )

    # --- 2. Full 210 datasets for the 5 scalable selectors ---
    all_scal = sel_df[sel_df["selector"].isin(SCALABLE_SELECTOR_METHODS)].copy()
    all_piv = all_scal.pivot_table(
        index=["tier", "dataset_id", "seed", "mode", "family", "scenario"],
        columns="selector",
        values="primary_ari",
    )
    w_all_dist_size = paired_wilcoxon(
        all_piv["plscan_distance"].to_numpy(),
        all_piv["plscan_size"].to_numpy(),
    )
    st_all_dist_size = sign_test(
        all_piv["plscan_distance"].to_numpy(),
        all_piv["plscan_size"].to_numpy(),
    )

    tier2_summary: list[dict[str, Any]] = []
    t2 = all_scal[all_scal["tier"] == "tier2_large_n"]
    for m in SCALABLE_SELECTOR_METHODS:
        sub = t2[t2["selector"] == m]
        tier2_summary.append(
            {
                "selector": m,
                "n_datasets": int(len(sub)),
                "primary_ari_median": float(sub["primary_ari"].median()),
                "primary_ari_iqr": float(sub["primary_ari"].quantile(0.75) - sub["primary_ari"].quantile(0.25)),
                "selector_time_median_s": float(sub["selector_runtime_sec"].median()),
                "total_time_median_s": float(sub["total_runtime_sec"].median()),
            }
        )

    # Scenario-by-scenario breakdown (median primary_ari)
    scen_piv = t1.groupby(["family", "scenario", "mode", "selector"])["primary_ari"].median().unstack("selector")
    scen_records = [
        {
            "family": idx[0],
            "scenario": idx[1],
            "mode": idx[2],
            **{m: float(row[m]) for m in SELECTOR_METHODS},
        }
        for idx, row in scen_piv.iterrows()
    ]

    # --- 3. Goal 2: D >= 2 per-channel min_ms audit ---
    audit_summary: list[dict[str, Any]] = []
    audit_tests: list[dict[str, Any]] = []
    if not min_ms_df.empty:
        for pm_mode in ("distance", "size"):
            sub_pm = min_ms_df[min_ms_df["persistence_measure"] == pm_mode]
            for bg_var in ("per_view_min_ms", "per_view_unscaled", "shared_thresh"):
                sv = sub_pm[sub_pm["bg_variant"] == bg_var]
                audit_summary.append(
                    {
                        "persistence_measure": pm_mode,
                        "bg_variant": bg_var,
                        "n_datasets": int(len(sv)),
                        "ari_all_median": float(sv["ari_all"].median()),
                        "ari_all_iqr": float(sv["ari_all"].quantile(0.75) - sv["ari_all"].quantile(0.25)),
                        "ari_all_mean": float(sv["ari_all"].mean()),
                        "background_f1_median": float(sv["background_f1"].median()),
                        "background_leak_median": float(sv["background_leak"].median()),
                        "coverage_median": float(sv["coverage"].median()),
                        "abstain_share_median": float(sv["abstain_share"].median()),
                        "mean_view_ms": float(sv["mean_view_ms"].mean()),
                    }
                )
            piv_a = sub_pm.pivot_table(
                index=["dataset_id", "seed", "family", "scenario", "n_channels", "n_total"],
                columns="bg_variant",
                values=["ari_all", "background_f1", "background_leak", "coverage"],
            )
            for metric in ("ari_all", "background_f1", "background_leak", "coverage"):
                x_s = piv_a[(metric, "per_view_min_ms")].to_numpy(dtype=np.float64)
                y_u = piv_a[(metric, "per_view_unscaled")].to_numpy(dtype=np.float64)
                w_su = paired_wilcoxon(x_s, y_u)
                st_su = sign_test(x_s, y_u)
                audit_tests.append(
                    {
                        "persistence_measure": pm_mode,
                        "comparison": "per_view_min_ms_vs_unscaled",
                        "metric": metric,
                        "subset": "all_D_ge_2",
                        "n": int(len(x_s)),
                        "median_diff": float(w_su["median_diff"]),
                        "mean_diff": float(w_su["mean_diff"]),
                        "wins": int(w_su["wins"]),
                        "ties": int(w_su["ties"]),
                        "losses": int(w_su["losses"]),
                        "wilcoxon_p": float(w_su["p_value"]),
                        "sign_p": float(st_su["p_value"]),
                    }
                )
            # Check npc=5 (N=120) vs N >= 240 specifically for ari_all and coverage
            for mask_name, mask_fn in (
                ("npc5_N120", lambda idx: idx.get_level_values("scenario") == "N_sweep_npc5"),
                ("N_ge_240", lambda idx: idx.get_level_values("scenario") != "N_sweep_npc5"),
                ("D_ge_8", lambda idx: idx.get_level_values("n_channels") >= 8),
                ("D_distractor", lambda idx: idx.get_level_values("family") == "D_distractor"),
            ):
                m_idx = mask_fn(piv_a.index)
                for metric in ("ari_all", "background_f1", "coverage"):
                    x_s = piv_a.loc[m_idx, (metric, "per_view_min_ms")].to_numpy(dtype=np.float64)
                    y_u = piv_a.loc[m_idx, (metric, "per_view_unscaled")].to_numpy(dtype=np.float64)
                    w_su = paired_wilcoxon(x_s, y_u)
                    audit_tests.append(
                        {
                            "persistence_measure": pm_mode,
                            "comparison": "per_view_min_ms_vs_unscaled",
                            "metric": metric,
                            "subset": mask_name,
                            "n": int(len(x_s)),
                            "median_diff": float(w_su["median_diff"]),
                            "mean_diff": float(w_su["mean_diff"]),
                            "wins": int(w_su["wins"]),
                            "ties": int(w_su["ties"]),
                            "losses": int(w_su["losses"]),
                            "wilcoxon_p": float(w_su["p_value"]),
                            "sign_p": float(sign_test(x_s, y_u)["p_value"]),
                        }
                    )

        # Native DistLagFuse end-to-end comparison (distance vs size with per_view_min_ms on bg + nobg)
        native_bg = min_ms_df[min_ms_df["bg_variant"] == "per_view_min_ms"].pivot_table(
            index=["dataset_id", "seed", "family", "scenario"],
            columns="persistence_measure",
            values="ari_all",
        )
        w_nat_bg = paired_wilcoxon(native_bg["distance"].to_numpy(), native_bg["size"].to_numpy())
        st_nat_bg = sign_test(native_bg["distance"].to_numpy(), native_bg["size"].to_numpy())
    else:
        w_nat_bg = {}
        st_nat_bg = {}

    # --- 3b. Full Native DistLagFuse Comparison (per_view_min_ms for D>=2 bg; nobg/D=1 as-is) ---
    native_summary: list[dict[str, Any]] = []
    native_pairwise: list[dict[str, Any]] = []
    native_meta_eval: list[dict[str, Any]] = []
    cd_native_info: dict[str, Any] = {}
    if not min_ms_df.empty:
        nat_parts = []
        extra_cols = [
            "core3_q95_q50",
            "s1_size_ratio",
            "s1_n_clusters",
            "s1_min_cluster_frac",
            "s1_core_fraction",
        ]
        keys = ["dataset_id", "seed", "mode"]
        for pm_m in ("distance", "size"):
            s_sub = sel_df[
                (sel_df["selector"] == f"plscan_{pm_m}")
                & ((sel_df["mode"] == "nobg") | (sel_df["n_channels"] == 1))
            ][keys + ["tier", "family", "scenario", "primary_ari", "background_f1", "selector_runtime_sec"] + extra_cols].copy()
            s_sub["method"] = f"native_{pm_m}"
            m_sub = min_ms_df[
                (min_ms_df["persistence_measure"] == pm_m)
                & (min_ms_df["bg_variant"] == "per_view_min_ms")
            ].copy()
            m_sub["mode"] = "bg"
            m_sub["primary_ari"] = m_sub["ari_all"]
            m_sub["method"] = f"native_{pm_m}"
            m_sub = m_sub.merge(
                sel_df[sel_df["selector"] == f"plscan_{pm_m}"][keys + ["selector_runtime_sec"] + extra_cols],
                on=keys,
                how="left",
            )
            nat_parts.extend(
                [
                    s_sub,
                    m_sub[keys + ["tier", "family", "scenario", "primary_ari", "background_f1", "selector_runtime_sec"] + extra_cols + ["method"]],
                ]
            )
        nat_df = pd.concat(nat_parts, ignore_index=True)
        other_t1 = t1[t1["selector"].isin(("a5m", "dbcv", "disco", "fixed_30_10"))][
            keys + ["tier", "family", "scenario", "primary_ari", "background_f1", "selector_runtime_sec", "selector"]
        ].rename(columns={"selector": "method"})
        nat_t1_all = pd.concat([nat_df[nat_df["tier"] == "tier1_le2000"], other_t1], ignore_index=True)
        nat_piv = nat_t1_all.pivot_table(
            index=["dataset_id", "seed", "mode", "family", "scenario"],
            columns="method",
            values="primary_ari",
        )
        nat_methods = ("native_distance", "native_size", "a5m", "dbcv", "disco", "fixed_30_10")
        nat_labels = {
            "native_distance": "PLSCAN(dist)+min_ms",
            "native_size": "PLSCAN(size)+min_ms",
            "a5m": "A5m",
            "dbcv": "DBCV",
            "disco": "DISCO",
            "fixed_30_10": "Fixed 30/10",
        }
        nat_best = nat_piv[list(nat_methods)].max(axis=1)
        for m in nat_methods:
            sub_m = nat_t1_all[nat_t1_all["method"] == m]
            vals = nat_piv[m].to_numpy(dtype=np.float64)
            sub_bg = sub_m[sub_m["mode"] == "bg"]
            sub_nobg = sub_m[sub_m["mode"] == "nobg"]
            native_summary.append(
                {
                    "method": m,
                    "label": nat_labels[m],
                    "n_datasets": int(len(sub_m)),
                    "primary_ari_median": float(np.median(vals)),
                    "primary_ari_iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                    "primary_ari_mean": float(np.mean(vals)),
                    "bg_ari_all_median": float(sub_bg["primary_ari"].median()),
                    "bg_f1_median": float(sub_bg["background_f1"].median()),
                    "nobg_ari_strict_median": float(sub_nobg["primary_ari"].median()),
                    "cat_fail_lt_m010_vs_best": float(np.mean((vals - nat_best.to_numpy()) < -0.10)),
                    "selector_time_median_s": float(sub_m["selector_runtime_sec"].median()),
                }
            )
        cd_nat = plot_cd_diagram(
            nat_piv[list(nat_methods)].rename(columns=nat_labels),
            FIGURES_DIR / "cd_diagram_native_tier1.png",
            title="Native DistLagFuse (with D>=2 min_ms) vs Other Selectors (n=190)",
            higher_is_better=True,
            method="wilcoxon_holm",
        )
        cd_native_info = {
            "friedman_stat": float(cd_nat["friedman_stat"]),
            "friedman_p": float(cd_nat["friedman_p"]),
            "nemenyi_cd": float(cd_nat["nemenyi_cd"]),
            "avg_ranks": {k: float(v) for k, v in cd_nat["avg_ranks"].items()},
            "cliques_wilcoxon_holm": cd_nat["cliques_wilcoxon_holm"],
        }
        for other in ("native_size", "a5m", "dbcv", "disco", "fixed_30_10"):
            w = paired_wilcoxon(nat_piv["native_distance"].to_numpy(), nat_piv[other].to_numpy())
            st = sign_test(nat_piv["native_distance"].to_numpy(), nat_piv[other].to_numpy())
            native_pairwise.append(
                {
                    "subset": "tier1_190",
                    "a": "native_distance",
                    "b": other,
                    "n": int(len(nat_piv)),
                    "median_diff": float(w["median_diff"]),
                    "mean_diff": float(w["mean_diff"]),
                    "wins": int(w["wins"]),
                    "ties": int(w["ties"]),
                    "losses": int(w["losses"]),
                    "wilcoxon_p": float(w["p_value"]),
                    "sign_p": float(st["p_value"]),
                }
            )
        # All 210 native distance vs size (plus subsets)
        nat_ds_piv = nat_df.pivot_table(
            index=["tier", "family", "scenario", "dataset_id", "mode", "seed"],
            columns="method",
            values="primary_ari",
        )
        for s_name, s_piv in (
            ("all_210", nat_ds_piv),
            ("bg_105", nat_ds_piv[nat_ds_piv.index.get_level_values("mode") == "bg"]),
            ("nobg_105", nat_ds_piv[nat_ds_piv.index.get_level_values("mode") == "nobg"]),
            ("imbalance_20_1_10", nat_ds_piv[nat_ds_piv.index.get_level_values("family") == "imbalance_20_1"]),
            ("D_shared_60", nat_ds_piv[nat_ds_piv.index.get_level_values("family") == "D_shared"]),
            ("D_distractor_50", nat_ds_piv[nat_ds_piv.index.get_level_values("family") == "D_distractor"]),
            ("N_sweep_50", nat_ds_piv[nat_ds_piv.index.get_level_values("family") == "N_sweep"]),
            ("T_sweep_30", nat_ds_piv[nat_ds_piv.index.get_level_values("family") == "T_sweep"]),
            ("HIST_1D_10", nat_ds_piv[nat_ds_piv.index.get_level_values("family") == "hist_1d"]),
        ):
            xd = s_piv["native_distance"].to_numpy(dtype=np.float64)
            xs = s_piv["native_size"].to_numpy(dtype=np.float64)
            w = paired_wilcoxon(xd, xs)
            st = sign_test(xd, xs)
            native_pairwise.append(
                {
                    "subset": s_name,
                    "a": "native_distance",
                    "b": "native_size",
                    "n": int(len(xd)),
                    "median_diff": float(w["median_diff"]),
                    "mean_diff": float(w["mean_diff"]),
                    "wins": int(w["wins"]),
                    "ties": int(w["ties"]),
                    "losses": int(w["losses"]),
                    "wilcoxon_p": float(w["p_value"]),
                    "sign_p": float(st["p_value"]),
                }
            )
        # Native meta-rules evaluation across all 210 datasets
        nd_rows = nat_df[nat_df["method"] == "native_distance"].set_index(
            ["tier", "dataset_id", "seed", "mode"]
        )
        ns_rows = nat_df[nat_df["method"] == "native_size"].set_index(
            ["tier", "dataset_id", "seed", "mode"]
        )
        nidx = nd_rows.index
        nad = nd_rows.loc[nidx, "primary_ari"].to_numpy(dtype=np.float64)
        nas = ns_rows.loc[nidx, "primary_ari"].to_numpy(dtype=np.float64)
        n_oracle = np.maximum(nad, nas)
        nat_rules = {
            "always_distance": np.ones(len(nidx), dtype=bool),
            "always_size": np.zeros(len(nidx), dtype=bool),
            "q95_q50_gt_1p5_dist": nd_rows.loc[nidx, "core3_q95_q50"].to_numpy() > 1.5,
            "dist_if_imbalanced_k_or_size": (
                (nd_rows.loc[nidx, "s1_size_ratio"].to_numpy() > 3.0)
                | (nd_rows.loc[nidx, "s1_n_clusters"].to_numpy() > ns_rows.loc[nidx, "s1_n_clusters"].to_numpy() + 2)
            ),
            "size_if_dist_fragments": ~(
                (nd_rows.loc[nidx, "s1_n_clusters"].to_numpy() > 25)
                | (nd_rows.loc[nidx, "s1_min_cluster_frac"].to_numpy() < 0.015)
            ),
        }
        for rn, mask in nat_rules.items():
            ar = np.where(mask, nad, nas)
            wd = paired_wilcoxon(ar, nad)
            ws = paired_wilcoxon(ar, nas)
            native_meta_eval.append(
                {
                    "rule": rn,
                    "frac_picked_distance": float(np.mean(mask)),
                    "primary_ari_median": float(np.median(ar)),
                    "primary_ari_iqr": float(np.percentile(ar, 75) - np.percentile(ar, 25)),
                    "primary_ari_mean": float(np.mean(ar)),
                    "cat_fail_lt_m010_vs_oracle_ds": float(np.mean((ar - n_oracle) < -0.10)),
                    "wilcoxon_p_vs_distance": float(wd["p_value"]),
                    "wins_losses_vs_distance": f"{wd['wins']}/{wd['ties']}/{wd['losses']}",
                    "wilcoxon_p_vs_size": float(ws["p_value"]),
                    "wins_losses_vs_size": f"{ws['wins']}/{ws['ties']}/{ws['losses']}",
                }
            )

    # --- 4. Goal 3: Unsupervised meta-rules (distance vs size, zero labels!) ---
    d_rows = all_scal[all_scal["selector"] == "plscan_distance"].set_index(
        ["tier", "dataset_id", "seed", "mode", "family", "scenario"]
    )
    s_rows = all_scal[all_scal["selector"] == "plscan_size"].set_index(
        ["tier", "dataset_id", "seed", "mode", "family", "scenario"]
    )
    common_idx = d_rows.index.intersection(s_rows.index)
    d_sub = d_rows.loc[common_idx]
    s_sub = s_rows.loc[common_idx]

    ari_d = d_sub["primary_ari"].to_numpy(dtype=np.float64)
    ari_s = s_sub["primary_ari"].to_numpy(dtype=np.float64)
    ari_oracle_ds = np.maximum(ari_d, ari_s)

    meta_rules_eval: list[dict[str, Any]] = []
    candidate_rules = {
        "always_distance": np.ones(len(common_idx), dtype=bool),
        "always_size": np.zeros(len(common_idx), dtype=bool),
        # Choose distance if core3_q95_q50 > 1.5, else size
        "q95_q50_gt_1p5_dist": d_sub["core3_q95_q50"].to_numpy() > 1.5,
        # Choose distance if distance finds more clusters AND size_ratio > 3 (imbalance check)
        "dist_if_imbalanced_k_or_size": (
            (d_sub["s1_size_ratio"].to_numpy() > 3.0)
            | (d_sub["s1_n_clusters"].to_numpy() > s_sub["s1_n_clusters"].to_numpy() + 2)
        ),
        # Choose size when distance fragments (s1_n_clusters > 25 or min_cluster_frac < 0.015), else distance
        "size_if_dist_fragments": ~(
            (d_sub["s1_n_clusters"].to_numpy() > 25)
            | (d_sub["s1_min_cluster_frac"].to_numpy() < 0.015)
        ),
        # Choose distance if distance is reliable & core_fraction >= 0.4, else size
        "dist_if_core_ge_04": d_sub["s1_core_fraction"].to_numpy() >= 0.40,
    }
    for r_name, pick_dist in candidate_rules.items():
        ari_r = np.where(pick_dist, ari_d, ari_s)
        w_vs_d = paired_wilcoxon(ari_r, ari_d)
        w_vs_s = paired_wilcoxon(ari_r, ari_s)
        meta_rules_eval.append(
            {
                "rule": r_name,
                "frac_picked_distance": float(np.mean(pick_dist)),
                "primary_ari_median": float(np.median(ari_r)),
                "primary_ari_iqr": float(np.percentile(ari_r, 75) - np.percentile(ari_r, 25)),
                "primary_ari_mean": float(np.mean(ari_r)),
                "cat_fail_lt_m010_vs_oracle_ds": float(np.mean((ari_r - ari_oracle_ds) < -0.10)),
                "wilcoxon_p_vs_distance": float(w_vs_d["p_value"]),
                "wins_losses_vs_distance": f"{w_vs_d['wins']}/{w_vs_d['ties']}/{w_vs_d['losses']}",
                "wilcoxon_p_vs_size": float(w_vs_s["p_value"]),
                "wins_losses_vs_size": f"{w_vs_s['wins']}/{w_vs_s['ties']}/{w_vs_s['losses']}",
            }
        )

    return {
        "n_datasets_tier1": int(len(t1_piv)),
        "n_datasets_total": int(len(all_piv)),
        "n_datasets_min_ms_audit": int(len(min_ms_df["dataset_id"].str.cat(min_ms_df["seed"].astype(str), sep="_").unique()))
        if not min_ms_df.empty
        else 0,
        "tier1_summary": tier1_summary,
        "tier2_summary": tier2_summary,
        "scenario_summary": scen_records,
        "cd_all_tier1": {
            "friedman_stat": float(cd_all["friedman_stat"]),
            "friedman_p": float(cd_all["friedman_p"]),
            "nemenyi_cd": float(cd_all["nemenyi_cd"]),
            "avg_ranks": {k: float(v) for k, v in cd_all["avg_ranks"].items()},
            "cliques_wilcoxon_holm": cd_all["cliques_wilcoxon_holm"],
        },
        "cd_bg_tier1": {
            "friedman_stat": float(cd_bg["friedman_stat"]),
            "friedman_p": float(cd_bg["friedman_p"]),
            "avg_ranks": {k: float(v) for k, v in cd_bg["avg_ranks"].items()},
            "cliques_wilcoxon_holm": cd_bg["cliques_wilcoxon_holm"],
        },
        "cd_nobg_tier1": {
            "friedman_stat": float(cd_nobg["friedman_stat"]),
            "friedman_p": float(cd_nobg["friedman_p"]),
            "avg_ranks": {k: float(v) for k, v in cd_nobg["avg_ranks"].items()},
            "cliques_wilcoxon_holm": cd_nobg["cliques_wilcoxon_holm"],
        },
        "pairwise_tests": pairwise_tests,
        "all_210_dist_vs_size": {
            "wilcoxon": w_all_dist_size,
            "sign_test": st_all_dist_size,
        },
        "native_bg_D_ge_2_dist_vs_size": {
            "wilcoxon": w_nat_bg,
            "sign_test": st_nat_bg,
        },
        "min_ms_audit_summary": audit_summary,
        "min_ms_audit_tests": audit_tests,
        "meta_rules_eval": meta_rules_eval,
        "native_tier1_summary": native_summary,
        "cd_native_tier1": cd_native_info,
        "native_pairwise_tests": native_pairwise,
        "native_meta_rules_eval": native_meta_eval,
    }


def make_figures(sel_df: pd.DataFrame, min_ms_df: pd.DataFrame) -> None:
    """Generate publication-quality figures in results/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sel_df = sel_df.copy()
    sel_df["primary_ari"] = _primary_ari(sel_df)
    t1 = sel_df[sel_df["tier"] == "tier1_le2000"].copy()

    # Palette (Okabe-Ito)
    palette = {
        "plscan_distance": "#0072B2",
        "plscan_size": "#D55E00",
        "plscan_35log": "#56B4E9",
        "a5m": "#009E73",
        "dbcv": "#CC79A7",
        "disco": "#E69F00",
        "fixed_30_10": "#6B7280",
    }

    with plt.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    ):
        # Figure 1: Box + strip plot of Primary ARI across all 7 selectors (bg vs nobg)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
        for ax, mode_val, title in zip(
            axes,
            ("bg", "nobg"),
            ("With Background (ARI_all, n=95)", "Without Background (ARI_strict, n=95)"),
        ):
            sub_m = t1[t1["mode"] == mode_val]
            data = [sub_m[sub_m["selector"] == m]["primary_ari"].to_numpy() for m in SELECTOR_METHODS]
            bp = ax.boxplot(
                data,
                positions=np.arange(len(SELECTOR_METHODS)),
                widths=0.52,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#111827", "linewidth": 2.0},
            )
            rng = np.random.default_rng(0)
            for idx, (patch, m) in enumerate(zip(bp["boxes"], SELECTOR_METHODS)):
                patch.set_facecolor(palette[m])
                patch.set_alpha(0.35)
                patch.set_edgecolor(palette[m])
                vals = data[idx]
                jitter = rng.uniform(-0.16, 0.16, size=len(vals))
                ax.scatter(
                    np.full_like(vals, idx) + jitter,
                    vals,
                    color=palette[m],
                    s=14,
                    alpha=0.55,
                    zorder=3,
                )
            ax.set_xticks(np.arange(len(SELECTOR_METHODS)))
            ax.set_xticklabels([METHOD_LABELS[m] for m in SELECTOR_METHODS], rotation=24, ha="right")
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_ylim(-0.02, 1.05)
            ax.grid(axis="y", alpha=0.25, linestyle="--")
        axes[0].set_ylabel("Primary ARI", fontsize=10.5)
        fig.suptitle(
            "Stage-1 Threshold Selectors on Identical Precomputed DistFuse Matrices (Tier 1, n=190)",
            fontsize=12.5,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "selector_ari_box_strip.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

        # Figure 2: Pareto chart (Selector wall-time vs Median Primary ARI + failure rate)
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        t1_piv = t1.pivot_table(
            index=["dataset_id", "seed", "mode"],
            columns="selector",
            values="primary_ari",
        )
        best_ds = t1_piv.max(axis=1)
        for m in SELECTOR_METHODS:
            sub = t1[t1["selector"] == m]
            med_ari = float(sub["primary_ari"].median())
            med_time = float(sub["selector_runtime_sec"].median())
            cat_fail = float(np.mean((t1_piv[m] - best_ds) < -0.10)) * 100.0
            # Floor 0.001s for fixed_30_10 on log x-axis
            x_t = max(med_time, 0.005)
            ax.scatter(
                x_t,
                med_ari,
                s=180 + 8.0 * cat_fail,
                color=palette[m],
                edgecolors="#111827",
                linewidth=1.1,
                alpha=0.9,
                zorder=4,
            )
            dx = 1.12 if m != "fixed_30_10" else 1.15
            dy = 0.003 if m not in ("plscan_size",) else -0.006
            ax.annotate(
                f"{METHOD_LABELS[m]}\n(ARI={med_ari:.3f}, fail={cat_fail:.1f}%)",
                xy=(x_t, med_ari),
                xytext=(x_t * dx, med_ari + dy),
                fontsize=8.5,
                color="#1F2937",
            )
        ax.set_xscale("log")
        ax.set_xlabel("Median Selector Wall-Time (s, log scale; Fixed 30/10 plotted at 0.005 s)", fontsize=10)
        ax.set_ylabel("Median Primary ARI (n=190)", fontsize=10)
        ax.set_title("Quality vs. Selector Overhead Pareto Frontier (bubble size ~ fail rate Δ<-0.10)", fontsize=11.5, fontweight="bold")
        ax.grid(True, which="both", alpha=0.25, linestyle="--")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "pareto_quality_vs_time.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

        # Figure 3: Scenario breakdown (20:1 imbalance, N-sweep, D-sweep shared & distractor)
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), sharey=True)
        # Panel A: 20:1 imbalance (bg vs nobg)
        imb = t1[t1["family"] == "imbalance_20_1"]
        x_pos = np.arange(len(SELECTOR_METHODS))
        w = 0.36
        for off, md, col_alpha, lbl in ((-w / 2, "bg", 0.9, "bg (ARI_all)"), (w / 2, "nobg", 0.45, "nobg (ARI_strict)")):
            vals = [float(imb[(imb["selector"] == m) & (imb["mode"] == md)]["primary_ari"].median()) for m in SELECTOR_METHODS]
            axes[0].bar(
                x_pos + off,
                vals,
                width=w,
                color=[palette[m] for m in SELECTOR_METHODS],
                alpha=col_alpha,
                edgecolor="#111827",
                linewidth=0.6,
                label=lbl,
            )
        axes[0].set_xticks(x_pos)
        axes[0].set_xticklabels([METHOD_LABELS[m] for m in SELECTOR_METHODS], rotation=28, ha="right", fontsize=8.5)
        axes[0].set_title("20:1 Class Imbalance (n=5 seeds)", fontsize=10.5, fontweight="bold")
        axes[0].set_ylabel("Median Primary ARI")
        axes[0].legend(fontsize=8, loc="lower left")
        axes[0].grid(axis="y", alpha=0.25, linestyle="--")

        # Panel B: N-sweep (npc=5..80, bg)
        ns_map = {"N_sweep_npc5": 5, "N_sweep_npc10": 10, "N_sweep_npc20": 20, "shared_D2": 40, "N_sweep_npc80": 80}
        ns_sub = t1[(t1["scenario"].isin(ns_map)) & (t1["mode"] == "bg")].copy()
        ns_sub["npc"] = ns_sub["scenario"].map(ns_map)
        for m in ("plscan_distance", "plscan_size", "a5m", "dbcv", "disco", "fixed_30_10"):
            grp = ns_sub[ns_sub["selector"] == m].groupby("npc")["ari_all"].median().sort_index()
            axes[1].plot(grp.index, grp.values, marker="o", lw=2.0, color=palette[m], label=METHOD_LABELS[m])
        axes[1].set_xscale("log")
        axes[1].set_xticks([5, 10, 20, 40, 80])
        axes[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axes[1].set_xlabel("Objects per class (npc, log scale)")
        axes[1].set_title("N-Sweep with Background (D=2)", fontsize=10.5, fontweight="bold")
        axes[1].legend(fontsize=8, loc="lower right")
        axes[1].grid(True, alpha=0.25, linestyle="--")

        # Panel C: D-sweep distractor (bg)
        ds_map = {f"distractor_D{d}": d for d in (2, 4, 8, 16, 32)}
        ds_sub = t1[(t1["scenario"].isin(ds_map)) & (t1["mode"] == "bg")].copy()
        ds_sub["D"] = ds_sub["scenario"].map(ds_map)
        for m in ("plscan_distance", "plscan_size", "a5m", "dbcv", "disco", "fixed_30_10"):
            grp = ds_sub[ds_sub["selector"] == m].groupby("D")["ari_all"].median().sort_index()
            axes[2].plot(grp.index, grp.values, marker="s", lw=2.0, color=palette[m], label=METHOD_LABELS[m])
        axes[2].set_xscale("log", base=2)
        axes[2].set_xticks([2, 4, 8, 16, 32])
        axes[2].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axes[2].set_xlabel("Channels D (1 signal + D-1 distractors)")
        axes[2].set_title("Distractor D-Sweep with Background", fontsize=10.5, fontweight="bold")
        axes[2].grid(True, alpha=0.25, linestyle="--")
        axes[0].set_ylim(0.0, 1.05)

        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "scenario_breakdown.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

        # Figure 4: Goal 2 — Audit of models.py:193 min_ms scaling on D >= 2
        if not min_ms_df.empty:
            fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8))
            var_colors = {
                "per_view_min_ms": "#0072B2",
                "per_view_unscaled": "#D55E00",
                "shared_thresh": "#009E73",
            }
            var_labels = {
                "per_view_min_ms": "per-view PLSCAN + min_ms (0.4.1 default)",
                "per_view_unscaled": "per-view PLSCAN (min_ms=None)",
                "shared_thresh": "shared fused (mcs, ms)",
            }

            # Top row: D-sweep shared & distractor (D=2..32)
            for col_idx, (fam_key, fam_title) in enumerate(
                (("D_shared", "D-sweep Shared (bg)"), ("D_distractor", "D-sweep Distractor (bg)"))
            ):
                ax = axes[0, col_idx]
                sub_f = min_ms_df[
                    (min_ms_df["family"] == fam_key) & (min_ms_df["persistence_measure"] == "distance")
                ]
                for var in ("per_view_min_ms", "per_view_unscaled", "shared_thresh"):
                    grp = sub_f[sub_f["bg_variant"] == var].groupby("n_channels")["ari_all"].median().sort_index()
                    ax.plot(grp.index, grp.values, marker="o", lw=2.0, color=var_colors[var], label=var_labels[var])
                ax.set_xscale("log", base=2)
                ax.set_xticks([2, 4, 8, 16, 32])
                ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
                ax.set_xlabel("Channels D")
                ax.set_ylabel("Median ARI_all (PLSCAN distance)")
                ax.set_title(fam_title, fontsize=10.5, fontweight="bold")
                ax.set_ylim(0.0, 1.05)
                ax.grid(True, alpha=0.25, linestyle="--")
                if col_idx == 0:
                    ax.legend(fontsize=8.2, loc="lower left")

            # Bottom left: N-sweep (npc=5..160) coverage & ARI_all for min_ms vs unscaled
            ns_map_full = {
                "N_sweep_npc5": 5,
                "N_sweep_npc10": 10,
                "N_sweep_npc20": 20,
                "shared_D2": 40,
                "N_sweep_npc80": 80,
                "N_sweep_npc160": 160,
            }
            sub_ns = min_ms_df[
                (min_ms_df["scenario"].isin(ns_map_full)) & (min_ms_df["persistence_measure"] == "distance")
            ].copy()
            sub_ns["npc"] = sub_ns["scenario"].map(ns_map_full)
            ax = axes[1, 0]
            for var in ("per_view_min_ms", "per_view_unscaled", "shared_thresh"):
                grp = sub_ns[sub_ns["bg_variant"] == var].groupby("npc")["ari_all"].median().sort_index()
                ax.plot(grp.index, grp.values, marker="o", lw=2.0, color=var_colors[var], label=var_labels[var])
            ax.set_xscale("log")
            ax.set_xticks([5, 10, 20, 40, 80, 160])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_xlabel("Objects per class (npc, D=2)")
            ax.set_ylabel("Median ARI_all (PLSCAN distance)")
            ax.set_title("N-Sweep: min_ms vs Unscaled (note npc=5 where min_ms=7 > 5!)", fontsize=10.5, fontweight="bold")
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, alpha=0.25, linestyle="--")

            # Bottom right: Overall D>=2 summary bars (ari_all, background_f1, coverage) for distance & size
            ax = axes[1, 1]
            metrics_plot = ["ari_all", "background_f1", "coverage"]
            x_b = np.arange(len(metrics_plot))
            width = 0.18
            combos = [
                ("distance", "per_view_min_ms", "#0072B2", "dist + min_ms"),
                ("distance", "per_view_unscaled", "#56B4E9", "dist + unscaled"),
                ("size", "per_view_min_ms", "#D55E00", "size + min_ms"),
                ("size", "per_view_unscaled", "#E69F00", "size + unscaled"),
            ]
            for i_c, (pm_m, bv, col, lbl) in enumerate(combos):
                sub_c = min_ms_df[(min_ms_df["persistence_measure"] == pm_m) & (min_ms_df["bg_variant"] == bv)]
                vals = [float(sub_c[mt].median()) for mt in metrics_plot]
                ax.bar(x_b + (i_c - 1.5) * width, vals, width=width, color=col, edgecolor="#111827", lw=0.5, label=lbl)
            ax.set_xticks(x_b)
            ax.set_xticklabels(["ARI_all", "Background F1", "Signal Coverage"])
            ax.set_ylim(0.0, 1.08)
            ax.set_ylabel("Median across all 95 D>=2 bg datasets")
            ax.set_title("Overall D >= 2 Per-Channel Scaling Audit (n=95)", fontsize=10.5, fontweight="bold")
            ax.legend(fontsize=8, ncol=2, loc="lower right")
            ax.grid(axis="y", alpha=0.25, linestyle="--")

            fig.suptitle("Audit of models.py:193 Per-Channel Background min_ms Scaling (D >= 2)", fontsize=12.5, fontweight="bold")
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / "min_ms_audit.png", dpi=220, bbox_inches="tight")
            plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 2.3 Stage-1 autocalibration comparison.")
    parser.add_argument("--workers", type=int, default=4, help="Outer dataset parallel workers (default: 4)")
    parser.add_argument("--no-cache", action="store_true", help="Recompute all datasets ignoring disk cache")
    args = parser.parse_args()

    outer_workers = max(1, int(args.workers))
    use_cache = not bool(args.no_cache)

    specs = build_dataset_specs()
    print(f"Running {len(specs)} dev datasets with outer_workers={outer_workers} (use_cache={use_cache})...")
    started = time.perf_counter()

    results: list[dict[str, Any]] = []
    if outer_workers <= 1:
        for i, spec in enumerate(specs, 1):
            results.append(process_single_dataset(spec, use_cache=use_cache))
            if i % 25 == 0 or i == len(specs):
                print(f"  [{i}/{len(specs)}] elapsed {time.perf_counter() - started:.1f}s")
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=outer_workers, mp_context=ctx) as pool:
            futs = [pool.submit(_worker_call, (s, use_cache)) for s in specs]
            done = 0
            for fut in as_completed(futs):
                results.append(fut.result())
                done += 1
                if done % 25 == 0 or done == len(specs):
                    print(f"  [{done}/{len(specs)}] elapsed {time.perf_counter() - started:.1f}s")

    all_records: list[dict[str, Any]] = []
    all_sel_rows: list[dict[str, Any]] = []
    all_min_ms_rows: list[dict[str, Any]] = []
    for res in results:
        all_records.extend(res["records"])
        all_sel_rows.extend(res["selector_rows"])
        all_min_ms_rows.extend(res["min_ms_rows"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    sel_df = pd.DataFrame(all_sel_rows).sort_values(["tier", "mode", "family", "scenario", "seed", "selector"])
    min_ms_df = (
        pd.DataFrame(all_min_ms_rows).sort_values(
            ["family", "scenario", "seed", "persistence_measure", "bg_variant"]
        )
        if all_min_ms_rows
        else pd.DataFrame()
    )

    sel_df.to_csv(RESULTS_DIR / "selector_details.csv", index=False)
    if not min_ms_df.empty:
        min_ms_df.to_csv(RESULTS_DIR / "min_ms_audit.csv", index=False)

    write_metrics_json(
        RESULTS_DIR / "metrics.json",
        all_records,
        benchmark_id=BENCHMARK_ID,
        split="dev",
        outer_workers=outer_workers,
        timeout_sec=600.0,
    )
    write_summary_csv(
        RESULTS_DIR / "summary.csv",
        all_records,
        benchmark_id=BENCHMARK_ID,
    )

    analysis = analyze_results(sel_df, min_ms_df)
    analysis["wall_time_sec"] = float(time.perf_counter() - started)
    analysis["outer_workers"] = outer_workers
    with (RESULTS_DIR / "analysis.json").open("w", encoding="utf-8") as fh:
        json.dump(analysis, fh, indent=2, allow_nan=False)

    make_figures(sel_df, min_ms_df)

    print(f"Completed in {analysis['wall_time_sec']:.1f}s. Artifacts saved to {RESULTS_DIR}.")
    print("\n--- Tier-1 Summary (n=190) ---")
    print(pd.DataFrame(analysis["tier1_summary"]).to_string(index=False))
    print("\n--- min_ms Audit Summary (n=95 D>=2 bg) ---")
    print(pd.DataFrame(analysis["min_ms_audit_summary"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
