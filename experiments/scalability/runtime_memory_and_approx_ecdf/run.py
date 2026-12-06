#!/usr/bin/env python3
"""Scalability, resource profiling, and approximate-ECDF verification for DistLagFuse.

Implements Phase 2.6 of ``docs/arxiv-v1-plan.md``:
1. Scaling grids: N-grid (200..20000), T-grid (100..2000), D-grid (1..32) with
   wall-time, peak RSS, peak scratch disk, and component-level timing breakdown.
2. Baseline runtime/RAM comparison on N in {200, 500, 1000, 2000, 5000}
   (timeout=300s per run): DistLagFuse (PLSCAN dist) vs KASBA (k=20),
   KShape (k=20), catch22_plscan, kmeans_znorm (k=20).
3. Direct verification of approximate sampled float32 ECDF (N > exact_max_n,
   4M pairs) vs exact float64 ECDF on N in {2000, 5000, 10000} across
   SYNTH_DEV_SEEDS[:3] ([202611001, 202611002, 202611003]).
"""

from __future__ import annotations

import os

for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RESULTS_DIR = EXP_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SYNTH_DEV_SEEDS_3 = [202611001, 202611002, 202611003]
N_GRID = [200, 500, 1000, 2000, 5000, 10000, 20000]
T_GRID = [100, 250, 500, 1000, 2000]
D_GRID = [1, 2, 4, 8, 16, 32]
BASELINE_N_GRID = [200, 500, 1000, 2000, 5000]
BASELINE_METHODS = [
    "distfuse",
    "kasba",
    "kshape",
    "catch22_plscan",
    "kmeans_znorm",
]
ECDF_N_GRID = [2000, 5000, 10000]
BASELINE_TIMEOUT_SEC = 300.0
WORKER_PREFIX = "WORKER_RESULT_JSON:"


def generate_synthetic_panel(
    n: int,
    t: int,
    d: int,
    seed: int,
    bg_frac: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic (N, T, D) panel with 20 signal classes and ``bg_frac`` background."""
    from distfuse.datasets.synthetic import (
        N_TYPES,
        N_VARIANTS,
        SHAPES,
        aggregate,
        background,
        noisy,
    )

    n_bg = int(round(bg_frac * n))
    n_sig = n - n_bg
    q, r = divmod(n_sig, 20)
    sig_labels = np.concatenate(
        [np.full(q + (1 if c < r else 0), c, dtype=np.int64) for c in range(20)]
    )
    y = np.concatenate([sig_labels, np.full(n_bg, -1, dtype=np.int64)])

    if t == 500:
        scale = 1
        t_gen = 500
    elif 2000 % t == 0:
        scale = 4
        t_gen = 2000
    else:
        raise ValueError(f"Unsupported T={t}; expected 500 or divisor of 2000")

    x = np.empty((len(y), t_gen, d), dtype=np.float32)
    for channel in range(d):
        rs = np.random.RandomState(seed + 1009 * channel)
        for i, label in enumerate(y):
            if label < 0:
                x[i, :, channel] = background(rs, scale=scale)
                continue
            typ, variant = divmod(int(label), N_VARIANTS)
            typ = (typ + channel) % N_TYPES
            x[i, :, channel] = noisy(SHAPES[typ](variant, scale=scale), rs, scale=scale)

    if t != t_gen:
        x = aggregate(x, t)

    order = np.random.default_rng(seed + 991).permutation(len(y))
    return x[order], y[order]


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for root, _, files in os.walk(path):
            for fname in files:
                try:
                    total += os.path.getsize(os.path.join(root, fname))
                except OSError:
                    pass
    except OSError:
        pass
    return total


class ScratchMonitor:
    """Poll scratch directory size in a background daemon thread during fit."""

    def __init__(self, path: Path, interval: float = 0.05) -> None:
        self.path = path
        self.interval = interval
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            sz = _dir_size_bytes(self.path)
            if sz > self.peak_bytes:
                self.peak_bytes = sz
            self._stop.wait(self.interval)

    def __enter__(self) -> "ScratchMonitor":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        sz = _dir_size_bytes(self.path)
        if sz > self.peak_bytes:
            self.peak_bytes = sz
        self._stop.set()
        self._thread.join(timeout=1.0)


def _run_distfuse_worker(payload: dict) -> dict:
    import resource
    import distfuse.cluster.models as df_models
    import distfuse.distances.matrices as df_matrices
    from distfuse.cluster import DistLagFuse
    from distfuse.distances.ordinal import OrdinalDistance
    from distfuse.distances.scattering import ScatteringDistance
    from distfuse.distances.spearman import SpearmanDistance
    from distfuse.metrics import ari_all, ari_strict, background_f1

    n = int(payload["n"])
    t = int(payload["t"])
    d = int(payload["d"])
    seed = int(payload["seed"])
    exact_max_n = int(payload.get("exact_max_n", 10000))
    save_labels_path = payload.get("save_labels_path")

    x, y = generate_synthetic_panel(n, t, d, seed)

    sub_timings = {
        "scattering": 0.0,
        "spearman": 0.0,
        "ordinal": 0.0,
        "ecdf": 0.0,
        "plscan": 0.0,
        "stage2": 0.0,
        "background_rule": 0.0,
    }

    orig_scat = ScatteringDistance._matrix
    orig_spear = SpearmanDistance._matrix
    orig_ord = OrdinalDistance._matrix
    orig_ecdf = df_matrices.ecdf_map
    orig_plscan = df_models.select_plscan
    orig_prep = df_models.prepare_groups
    orig_labelled = df_models.labelled
    orig_bg_rule = df_models.apply_background_rule

    def wrap_scat(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_scat(self, *args, **kwargs)
        finally:
            sub_timings["scattering"] += time.perf_counter() - t0

    def wrap_spear(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_spear(self, *args, **kwargs)
        finally:
            sub_timings["spearman"] += time.perf_counter() - t0

    def wrap_ord(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_ord(self, *args, **kwargs)
        finally:
            sub_timings["ordinal"] += time.perf_counter() - t0

    def wrap_ecdf(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_ecdf(*args, **kwargs)
        finally:
            sub_timings["ecdf"] += time.perf_counter() - t0

    def wrap_plscan(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_plscan(*args, **kwargs)
        finally:
            sub_timings["plscan"] += time.perf_counter() - t0

    def wrap_prep(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_prep(*args, **kwargs)
        finally:
            sub_timings["stage2"] += time.perf_counter() - t0

    def wrap_labelled(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_labelled(*args, **kwargs)
        finally:
            sub_timings["stage2"] += time.perf_counter() - t0

    def wrap_bg_rule(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig_bg_rule(*args, **kwargs)
        finally:
            sub_timings["background_rule"] += time.perf_counter() - t0

    ScatteringDistance._matrix = wrap_scat
    SpearmanDistance._matrix = wrap_spear
    OrdinalDistance._matrix = wrap_ord
    df_matrices.ecdf_map = wrap_ecdf
    df_models.select_plscan = wrap_plscan
    df_models.prepare_groups = wrap_prep
    df_models.labelled = wrap_labelled
    df_models.apply_background_rule = wrap_bg_rule

    scratch_root = RESULTS_DIR / "_tmp_scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="df_run_", dir=scratch_root) as sdir:
        sdir_path = Path(sdir)
        est = DistLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            exact_max_n=exact_max_n,
            blas_threads=1,
            scratch_dir=str(sdir_path),
        )
        with ScratchMonitor(sdir_path) as mon, threadpool_limits(limits=1):
            t0 = time.perf_counter()
            est.fit(x)
            wall_sec = time.perf_counter() - t0

    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    peak_disk_mb = mon.peak_bytes / (1024.0 * 1024.0)

    if save_labels_path:
        np.save(save_labels_path, est.labels_)

    bg_f1 = background_f1(y, est.labels_)
    return {
        "status": "ok",
        "method": "distfuse",
        "n": n,
        "t": t,
        "d": d,
        "seed": seed,
        "exact_max_n": exact_max_n,
        "wall_time_sec": float(wall_sec),
        "peak_ram_mb": float(peak_ram_mb),
        "peak_disk_mb": float(peak_disk_mb),
        "n_clusters": int(est.n_clusters_),
        "n_background": int(est.n_background_),
        "n_abstain": int(est.n_abstain_),
        "ari_all": float(ari_all(y, est.labels_)),
        "ari_strict": float(ari_strict(y, est.labels_)),
        "background_f1": float(bg_f1) if not np.isnan(bg_f1) else None,
        "timings": {k: float(v) for k, v in est.timings_.items()},
        "sub_timings": {k: float(v) for k, v in sub_timings.items()},
    }


def _run_baseline_worker(payload: dict) -> dict:
    import resource
    from benchmarks.common.baselines_density import run_method as run_density_method
    from benchmarks.common.baselines_ts import run_method as run_ts_method
    from distfuse.metrics import ari_all, ari_strict, background_f1

    method = str(payload["method"])
    n = int(payload["n"])
    t = int(payload["t"])
    d = int(payload["d"])
    seed = int(payload["seed"])
    timeout_sec = float(payload.get("timeout_sec", BASELINE_TIMEOUT_SEC))

    x, y = generate_synthetic_panel(n, t, d, seed)
    try:
        with threadpool_limits(limits=1):
            t0 = time.perf_counter()
            if method in ("kasba", "kshape", "kmeans_znorm"):
                res = run_ts_method(
                    method,
                    x,
                    k=20,
                    seed=seed,
                    timeout_sec=timeout_sec,
                )
            elif method == "catch22_plscan":
                res = run_density_method(
                    method,
                    x,
                    noise_mode="background",
                    persistence_measure="distance",
                    seed=seed,
                )
            else:
                raise ValueError(f"Unsupported baseline method: {method}")
            wall_sec = time.perf_counter() - t0
    except TimeoutError:
        return {
            "status": "timeout",
            "method": method,
            "n": n,
            "t": t,
            "d": d,
            "seed": seed,
            "wall_time_sec": float(timeout_sec),
            "peak_ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            "peak_disk_mb": 0.0,
        }

    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    bg_f1 = background_f1(y, res.labels)
    return {
        "status": "ok",
        "method": method,
        "n": n,
        "t": t,
        "d": d,
        "seed": seed,
        "wall_time_sec": float(wall_sec),
        "peak_ram_mb": float(peak_ram_mb),
        "peak_disk_mb": 0.0,
        "n_clusters": int(np.unique(res.labels[res.labels >= 0]).size),
        "ari_all": float(ari_all(y, res.labels)),
        "ari_strict": float(ari_strict(y, res.labels)),
        "background_f1": float(bg_f1) if not np.isnan(bg_f1) else None,
    }


def _run_ecdf_matrix_diff_worker(payload: dict) -> dict:
    from distfuse.distances import DistanceMatrices

    n = int(payload["n"])
    t = int(payload["t"])
    d = int(payload["d"])
    seed = int(payload["seed"])
    x, _ = generate_synthetic_panel(n, t, d, seed)

    scratch_root = RESULTS_DIR / "_tmp_scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(prefix="ecdf_exact_", dir=scratch_root) as dir_ex,
        tempfile.TemporaryDirectory(prefix="ecdf_approx_", dir=scratch_root) as dir_ap,
        threadpool_limits(limits=1),
    ):
        dm_exact = DistanceMatrices(exact_max_n=20000, views=False, blas_threads=1, scratch_dir=dir_ex)
        dm_approx = DistanceMatrices(exact_max_n=1000, views=False, blas_threads=1, scratch_dir=dir_ap)
        with dm_exact.fit_transform(x) as p_ex, dm_approx.fit_transform(x) as p_ap:
            m_ex = p_ex.fused
            m_ap = p_ap.fused
            tri_diffs = np.empty(n * (n - 1) // 2, dtype=np.float32)
            pos = 0
            chunk = 256
            for i in range(0, n, chunk):
                j_end = min(n, i + chunk)
                block_ex = np.asarray(m_ex[i:j_end], dtype=np.float64)
                block_ap = np.asarray(m_ap[i:j_end], dtype=np.float64)
                diff = np.abs(block_ex - block_ap)
                for local_r, r in enumerate(range(i, j_end)):
                    rem = n - r - 1
                    if rem > 0:
                        tri_diffs[pos : pos + rem] = diff[local_r, r + 1 :].astype(np.float32)
                        pos += rem
            max_diff = float(np.max(tri_diffs))
            mean_diff = float(np.mean(tri_diffs, dtype=np.float64))
            p99_diff = float(np.percentile(tri_diffs, 99.0))

    return {
        "status": "ok",
        "n": n,
        "t": t,
        "d": d,
        "seed": seed,
        "matrix_abs_diff_max": max_diff,
        "matrix_abs_diff_mean": mean_diff,
        "matrix_abs_diff_p99": p99_diff,
    }


def _invoke_worker(kind: str, payload: dict, timeout_sec: float = 1200.0) -> dict:
    env = os.environ.copy()
    for k in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[k] = "1"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", kind, json.dumps(payload)]
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "method": payload.get("method", kind),
            "n": payload.get("n"),
            "t": payload.get("t"),
            "d": payload.get("d"),
            "seed": payload.get("seed"),
            "wall_time_sec": float(timeout_sec),
            "peak_ram_mb": None,
            "peak_disk_mb": None,
        }

    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed (rc={proc.returncode}) for {kind} {payload}:\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(WORKER_PREFIX):
            return json.loads(line[len(WORKER_PREFIX) :])
    raise RuntimeError(f"Missing worker output for {kind} {payload}:\n{proc.stdout[-1000:]}")


def _fit_power_law_exponent(xs: list[float], ys: list[float]) -> float:
    x_arr = np.log(np.asarray(xs, dtype=np.float64))
    y_arr = np.log(np.asarray(ys, dtype=np.float64))
    slope, _ = np.polyfit(x_arr, y_arr, 1)
    return float(slope)


def _generate_figures(
    n_rows: list[dict],
    t_rows: list[dict],
    d_rows: list[dict],
    base_rows: list[dict],
    ecdf_rows: list[dict],
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Log-log scaling curves (N, T, D)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    grids = [
        (axes[0], n_rows, "n", "N (T=500, D=2)", "N-scaling"),
        (axes[1], t_rows, "t", "T (N=1000, D=2)", "T-scaling"),
        (axes[2], d_rows, "d", "D (N=1000, T=500)", "D-scaling"),
    ]
    for ax, rows, key, xlabel, title in grids:
        xs = [r[key] for r in rows]
        ys_t = [r["wall_time_sec"] for r in rows]
        ys_ram = [r["peak_ram_mb"] for r in rows]
        exp_t = _fit_power_law_exponent(xs, ys_t)
        ax.loglog(xs, ys_t, "o-", color="#1f77b4", lw=2, label=f"Time (slope={exp_t:.2f})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Wall time (s)", color="#1f77b4")
        ax.set_title(title)
        ax2 = ax.twinx()
        ax2.loglog(xs, ys_ram, "s--", color="#d62728", lw=1.6, label="Peak RSS (MB)")
        ax2.set_ylabel("Peak RSS (MB)", color="#d62728")
        ax2.grid(False)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "scaling_ntd_loglog.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Step breakdown stacked bar on N-grid
    fig, ax = plt.subplots(figsize=(9, 4.8))
    comp_keys = [
        ("scattering", "Scattering"),
        ("spearman", "Spearman"),
        ("ordinal", "Ordinal"),
        ("ecdf", "ECDF"),
        ("plscan", "PLSCAN"),
        ("stage2", "Stage 2"),
        ("background_rule", "BG rule"),
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b", "#e377c2"]
    x_pos = np.arange(len(n_rows))
    bottoms = np.zeros(len(n_rows))
    for (ckey, clabel), col in zip(comp_keys, colors):
        vals = np.array([r["sub_timings"][ckey] for r in n_rows], dtype=np.float64)
        totals = np.array([max(r["wall_time_sec"], 1e-9) for r in n_rows], dtype=np.float64)
        pcts = 100.0 * vals / totals
        ax.bar(x_pos, pcts, bottom=bottoms, label=clabel, color=col, width=0.65)
        bottoms += pcts
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"N={r['n']}\n({r['wall_time_sec']:.1f}s)" for r in n_rows], fontsize=8)
    ax.set_ylabel("Share of fit wall-time (%)")
    ax.set_title("DistLagFuse Component Breakdown across N (T=500, D=2)")
    ax.set_ylim(0, 108)
    ax.legend(ncol=4, loc="upper center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "step_breakdown_n.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Baseline runtime comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    method_labels = {
        "distfuse": "DistLagFuse (PLSCAN dist)",
        "kasba": "KASBA (k=20)",
        "kshape": "KShape (k=20)",
        "catch22_plscan": "catch22 + PLSCAN",
        "kmeans_znorm": "k-means z-norm (k=20)",
    }
    for m in BASELINE_METHODS:
        m_rows = sorted([r for r in base_rows if r["method"] == m], key=lambda r: r["n"])
        ok_rows = [r for r in m_rows if r["status"] == "ok"]
        to_rows = [r for r in m_rows if r["status"] == "timeout"]
        if ok_rows:
            ax.loglog(
                [r["n"] for r in ok_rows],
                [r["wall_time_sec"] for r in ok_rows],
                "o-",
                lw=2,
                label=method_labels[m],
            )
        if to_rows:
            ax.scatter(
                [r["n"] for r in to_rows],
                [r["wall_time_sec"] for r in to_rows],
                marker="x",
                s=70,
                color="black",
                zorder=5,
            )
    ax.axhline(BASELINE_TIMEOUT_SEC, ls="--", color="gray", lw=1.2, label="Timeout (300s)")
    ax.set_xlabel("N (T=500, D=2)")
    ax.set_ylabel("Wall time (s)")
    ax.set_title("Runtime Comparison vs Baselines (x = 300s timeout)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "baseline_runtime_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Approx ECDF matrix error & clustering delta
    df_ecdf = pd.DataFrame(ecdf_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ns = sorted(df_ecdf["n"].unique())
    x_idx = np.arange(len(ns))
    means_p99 = [df_ecdf[df_ecdf["n"] == n]["matrix_abs_diff_p99"].mean() for n in ns]
    means_avg = [df_ecdf[df_ecdf["n"] == n]["matrix_abs_diff_mean"].mean() for n in ns]
    means_max = [df_ecdf[df_ecdf["n"] == n]["matrix_abs_diff_max"].mean() for n in ns]
    axes[0].plot(x_idx, means_avg, "o-", label="Mean |D_exact - D_approx|")
    axes[0].plot(x_idx, means_p99, "s-", label="99th pct |D_exact - D_approx|")
    axes[0].plot(x_idx, means_max, "^--", label="Max |D_exact - D_approx|")
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels([str(n) for n in ns])
    axes[0].set_xlabel("N (T=500, D=2)")
    axes[0].set_ylabel("Absolute matrix difference")
    axes[0].set_title("Sampled Float32 ECDF vs Exact Float64 ECDF")
    axes[0].legend(fontsize=8)

    ari_pair = [df_ecdf[df_ecdf["n"] == n]["ari_exact_vs_approx"].mean() for n in ns]
    d_ari_all = [df_ecdf[df_ecdf["n"] == n]["delta_ari_all"].mean() for n in ns]
    axes[1].plot(x_idx, ari_pair, "o-", color="#2ca02c", label="ARI(labels_exact, labels_approx)")
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels([str(n) for n in ns])
    axes[1].set_xlabel("N (T=500, D=2)")
    axes[1].set_ylabel("Label agreement ARI", color="#2ca02c")
    axes[1].set_ylim(0.9, 1.01)
    axes[1].set_title("Clustering Stability: Exact vs Approx ECDF")
    ax_r = axes[1].twinx()
    ax_r.bar(x_idx, d_ari_all, width=0.35, alpha=0.4, color="#1f77b4", label="Delta ARI_all")
    ax_r.set_ylabel("Delta ARI_all (approx - exact)", color="#1f77b4")
    ax_r.grid(False)
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "approx_ecdf_accuracy.png", bbox_inches="tight")
    plt.close(fig)


def run_all(quick: bool = False) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    n_grid = [200, 500, 1000, 2000] if quick else N_GRID
    t_grid = [100, 500, 1000] if quick else T_GRID
    d_grid = [1, 2, 8] if quick else D_GRID
    base_n_grid = [200, 500, 1000] if quick else BASELINE_N_GRID
    ecdf_n_grid = [2000] if quick else ECDF_N_GRID
    ecdf_seeds = SYNTH_DEV_SEEDS_3[:1] if quick else SYNTH_DEV_SEEDS_3

    seed0 = SYNTH_DEV_SEEDS_3[0]
    summary_rows: list[dict] = []

    print("[1/4] Running N-grid...", flush=True)
    n_rows = []
    for n in n_grid:
        res = _invoke_worker(
            "distfuse",
            {"method": "distfuse", "n": n, "t": 500, "d": 2, "seed": seed0, "exact_max_n": 10000},
        )
        res["experiment"] = "n_grid"
        n_rows.append(res)
        summary_rows.append(res)
        print(f"  N={n}: {res['wall_time_sec']:.2f}s, RSS={res['peak_ram_mb']:.1f}MB, disk={res['peak_disk_mb']:.1f}MB", flush=True)

    print("[2/4] Running T-grid...", flush=True)
    t_rows = []
    for t in t_grid:
        res = _invoke_worker(
            "distfuse",
            {"method": "distfuse", "n": 1000, "t": t, "d": 2, "seed": seed0, "exact_max_n": 10000},
        )
        res["experiment"] = "t_grid"
        t_rows.append(res)
        summary_rows.append(res)
        print(f"  T={t}: {res['wall_time_sec']:.2f}s, RSS={res['peak_ram_mb']:.1f}MB", flush=True)

    print("[3/4] Running D-grid...", flush=True)
    d_rows = []
    for d in d_grid:
        res = _invoke_worker(
            "distfuse",
            {"method": "distfuse", "n": 1000, "t": 500, "d": d, "seed": seed0, "exact_max_n": 10000},
        )
        res["experiment"] = "d_grid"
        d_rows.append(res)
        summary_rows.append(res)
        print(f"  D={d}: {res['wall_time_sec']:.2f}s, RSS={res['peak_ram_mb']:.1f}MB, disk={res['peak_disk_mb']:.1f}MB", flush=True)

    print("[4/4] Running baseline comparison & approx ECDF verification...", flush=True)
    base_rows = []
    for n in base_n_grid:
        for m in BASELINE_METHODS:
            if m == "distfuse":
                existing = next((r for r in n_rows if r["n"] == n), None)
                if existing is not None:
                    row = dict(existing)
                    row["experiment"] = "baseline_cmp"
                    base_rows.append(row)
                    summary_rows.append(row)
                    print(f"  baseline {m} N={n}: {row['wall_time_sec']:.2f}s (reused)", flush=True)
                    continue
            kind = "distfuse" if m == "distfuse" else "baseline"
            res = _invoke_worker(
                kind,
                {"method": m, "n": n, "t": 500, "d": 2, "seed": seed0, "timeout_sec": BASELINE_TIMEOUT_SEC},
                timeout_sec=BASELINE_TIMEOUT_SEC + 15.0,
            )
            res["experiment"] = "baseline_cmp"
            base_rows.append(res)
            summary_rows.append(res)
            print(f"  baseline {m} N={n}: status={res['status']}, t={res['wall_time_sec']:.2f}s", flush=True)

    ecdf_rows = []
    with tempfile.TemporaryDirectory(prefix="ecdf_labels_", dir=RESULTS_DIR) as ldir:
        ldir_path = Path(ldir)
        for n in ecdf_n_grid:
            for seed in ecdf_seeds:
                lbl_ex_path = str(ldir_path / f"ex_{n}_{seed}.npy")
                lbl_ap_path = str(ldir_path / f"ap_{n}_{seed}.npy")
                res_ex = _invoke_worker(
                    "distfuse",
                    {
                        "method": "distfuse",
                        "n": n,
                        "t": 500,
                        "d": 2,
                        "seed": seed,
                        "exact_max_n": 20000,
                        "save_labels_path": lbl_ex_path,
                    },
                )
                res_ap = _invoke_worker(
                    "distfuse",
                    {
                        "method": "distfuse",
                        "n": n,
                        "t": 500,
                        "d": 2,
                        "seed": seed,
                        "exact_max_n": 1000,
                        "save_labels_path": lbl_ap_path,
                    },
                )
                mat_diff = _invoke_worker(
                    "ecdf_diff",
                    {"n": n, "t": 500, "d": 2, "seed": seed},
                )
                lbl_ex = np.load(lbl_ex_path)
                lbl_ap = np.load(lbl_ap_path)
                ari_pair = float(adjusted_rand_score(lbl_ex, lbl_ap))
                row = {
                    "n": n,
                    "t": 500,
                    "d": 2,
                    "seed": seed,
                    "exact_wall_sec": res_ex["wall_time_sec"],
                    "approx_wall_sec": res_ap["wall_time_sec"],
                    "time_speedup": res_ex["wall_time_sec"] / max(res_ap["wall_time_sec"], 1e-9),
                    "exact_peak_ram_mb": res_ex["peak_ram_mb"],
                    "approx_peak_ram_mb": res_ap["peak_ram_mb"],
                    "ram_saving_mb": res_ex["peak_ram_mb"] - res_ap["peak_ram_mb"],
                    "exact_peak_disk_mb": res_ex["peak_disk_mb"],
                    "approx_peak_disk_mb": res_ap["peak_disk_mb"],
                    "ari_all_exact": res_ex["ari_all"],
                    "ari_all_approx": res_ap["ari_all"],
                    "delta_ari_all": res_ap["ari_all"] - res_ex["ari_all"],
                    "ari_strict_exact": res_ex["ari_strict"],
                    "ari_strict_approx": res_ap["ari_strict"],
                    "delta_ari_strict": res_ap["ari_strict"] - res_ex["ari_strict"],
                    "bg_f1_exact": res_ex["background_f1"],
                    "bg_f1_approx": res_ap["background_f1"],
                    "delta_background_f1": (
                        res_ap["background_f1"] - res_ex["background_f1"]
                        if res_ex["background_f1"] is not None and res_ap["background_f1"] is not None
                        else None
                    ),
                    "ari_exact_vs_approx": ari_pair,
                    "matrix_abs_diff_max": mat_diff["matrix_abs_diff_max"],
                    "matrix_abs_diff_mean": mat_diff["matrix_abs_diff_mean"],
                    "matrix_abs_diff_p99": mat_diff["matrix_abs_diff_p99"],
                }
                ecdf_rows.append(row)
                print(
                    f"  ECDF N={n} seed={seed}: ARI(ex,ap)={ari_pair:.4f}, "
                    f"dARI_all={row['delta_ari_all']:+.4f}, p99_diff={row['matrix_abs_diff_p99']:.4e}",
                    flush=True,
                )

    shutil.rmtree(RESULTS_DIR / "_tmp_scratch", ignore_errors=True)

    # Save summary.csv
    flat_rows = []
    for r in summary_rows:
        st = r.get("sub_timings") or {}
        tm = r.get("timings") or {}
        flat_rows.append(
            {
                "experiment": r["experiment"],
                "method": r["method"],
                "status": r["status"],
                "n": r["n"],
                "t": r["t"],
                "d": r["d"],
                "seed": r["seed"],
                "wall_time_sec": r["wall_time_sec"],
                "peak_ram_mb": r.get("peak_ram_mb"),
                "peak_disk_mb": r.get("peak_disk_mb"),
                "n_clusters": r.get("n_clusters"),
                "ari_all": r.get("ari_all"),
                "ari_strict": r.get("ari_strict"),
                "background_f1": r.get("background_f1"),
                "t_matrices": tm.get("матрицы"),
                "t_autocal": tm.get("автокалибровка stage 1"),
                "t_views": tm.get("записи по отдельности"),
                "t_stage12": tm.get("stage 1 + 2"),
                "sub_scattering": st.get("scattering"),
                "sub_spearman": st.get("spearman"),
                "sub_ordinal": st.get("ordinal"),
                "sub_ecdf": st.get("ecdf"),
                "sub_plscan": st.get("plscan"),
                "sub_stage2": st.get("stage2"),
                "sub_bg_rule": st.get("background_rule"),
            }
        )
    pd.DataFrame(flat_rows).to_csv(RESULTS_DIR / "summary.csv", index=False)
    pd.DataFrame(ecdf_rows).to_csv(RESULTS_DIR / "approx_ecdf.csv", index=False)

    exponents = {
        "n_time_exponent": _fit_power_law_exponent([r["n"] for r in n_rows], [r["wall_time_sec"] for r in n_rows]),
        "n_ram_exponent": _fit_power_law_exponent([r["n"] for r in n_rows], [r["peak_ram_mb"] for r in n_rows]),
        "t_time_exponent": _fit_power_law_exponent([r["t"] for r in t_rows], [r["wall_time_sec"] for r in t_rows]),
        "d_time_exponent": _fit_power_law_exponent([r["d"] for r in d_rows], [r["wall_time_sec"] for r in d_rows]),
    }

    metrics_payload = {
        "protocol": {
            "distfuse_config": "DistLagFuse(min_cluster_size='auto', min_samples='auto', persistence_measure='distance')",
            "seeds": SYNTH_DEV_SEEDS_3,
            "single_threaded": True,
            "baseline_timeout_sec": BASELINE_TIMEOUT_SEC,
        },
        "exponents": exponents,
        "n_grid": n_rows,
        "t_grid": t_rows,
        "d_grid": d_rows,
        "baseline_comparison": base_rows,
        "approx_ecdf": ecdf_rows,
    }
    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    _generate_figures(n_rows, t_rows, d_rows, base_rows, ecdf_rows)
    print("Saved results to", RESULTS_DIR, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run a small subset for smoke testing.")
    parser.add_argument("--worker", nargs=2, metavar=("KIND", "PAYLOAD"), help="Internal isolated worker mode.")
    args = parser.parse_args()

    if args.worker:
        kind, raw_payload = args.worker
        payload = json.loads(raw_payload)
        if kind == "distfuse":
            res = _run_distfuse_worker(payload)
        elif kind == "baseline":
            res = _run_baseline_worker(payload)
        elif kind == "ecdf_diff":
            res = _run_ecdf_matrix_diff_worker(payload)
        else:
            raise ValueError(f"Unknown worker kind: {kind}")
        print(f"{WORKER_PREFIX}{json.dumps(res)}", flush=True)
        return

    run_all(quick=args.quick)


if __name__ == "__main__":
    main()
