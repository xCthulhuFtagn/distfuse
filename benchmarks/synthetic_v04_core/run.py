#!/usr/bin/env python3
"""Benchmark 2.1: Core synthetic suite (HIST-1D/2D/3D, D/N/T-sweep) on DistFuse 0.4.1 vs 0.3.0.

Implements PROTOCOL.md §5.2 & §7 using ONLY SYNTH_DEV_SEEDS (never holdout3):
- Single-threaded inner BLAS/OpenMP/Numba (threadpool_limits(1) + env vars).
- Outer ProcessPoolExecutor across independent (scenario, bg_mode, seed) jobs.
- Smart compute reuse: DistanceMatrices(views=True) is built ONCE per
  (scenario, bg_mode, seed, matrix_variant) and reused across all models
  sharing those matrices.
- Resume-safe per-job JSON cache under benchmarks/data/cache/synthetic_v04_core/.
- Outputs:
  - results/metrics.json (PROTOCOL.md §7.4)
  - results/summary.csv (PROTOCOL.md §7.4)
  - results/figures/*.png (median ± IQR across 5 dev seeds)
"""

from __future__ import annotations

import os

for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import argparse
import hashlib
import json
import resource
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import distfuse
from distfuse.datasets.synthetic import aggregate, make_hist, make_scaling

from benchmarks.common.datasets import SYNTH_DEV_SEEDS
from benchmarks.common.runner import (
    evaluate_run,
    write_metrics_json,
    write_summary_csv,
)

BENCHMARK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCHMARK_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = REPO_ROOT / "benchmarks" / "data" / "cache" / "synthetic_v04_core"
SCRATCH_DIR = REPO_ROOT / "benchmarks" / "data" / "scratch" / "synthetic_v04_core"

BENCHMARK_ID = "synthetic_v04_core"
SPLIT = "dev"

ALL_MODELS: tuple[str, ...] = (
    "distlagfuse_v041_dist_autotune",
    "distlagfuse_v041_size_autotune",
    "distlagfuse_v041_dist_autolag",
    "distlagfuse_v041_shift1_autotune",
    "distlabellagfuse_v041_dist_autotune",
    "distlagfuse_v041_noshift",
    "distlagfuse_v030_legacy_30_10",
)

# Matrix variant -> list of models sharing that DistanceMatrices(views=True)
MATRIX_VARIANTS: dict[str, tuple[str, ...]] = {
    "default": (
        "distlagfuse_v041_dist_autotune",
        "distlagfuse_v041_size_autotune",
        "distlagfuse_v041_dist_autolag",
        "distlabellagfuse_v041_dist_autotune",
        "distlagfuse_v041_noshift",
    ),
    "shift1": ("distlagfuse_v041_shift1_autotune",),
    "legacy": ("distlagfuse_v030_legacy_30_10",),
}


def build_scenarios() -> list[dict[str, Any]]:
    """Return the exact PROTOCOL.md §5.2 scenario specifications."""
    scenarios: list[dict[str, Any]] = []

    for d in (1, 2, 3):
        scenarios.append({"dataset_id": f"HIST-{d}D", "kind": "hist", "D": d})

    for sc_name in ("shared", "distractor"):
        for d in (1, 2, 4, 8, 16, 32):
            scenarios.append(
                {
                    "dataset_id": f"D-sweep/{sc_name}/D={d}",
                    "kind": "d_sweep",
                    "scenario": sc_name,
                    "D": d,
                }
            )

    for npc in (5, 10, 20, 40, 80, 160):
        scenarios.append({"dataset_id": f"N-sweep/npc={npc}", "kind": "n_sweep", "npc": npc})

    for t_target in (125, 250, 500, 1000, 2000):
        scenarios.append(
            {"dataset_id": f"T-sweep/T={t_target}", "kind": "t_sweep", "T_target": t_target}
        )

    return scenarios


def generate_dataset(spec: dict[str, Any], seed: int, bg_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Generate (X, y) for one (scenario, seed, bg_mode) without touching holdout3."""
    if seed not in SYNTH_DEV_SEEDS:
        raise ValueError(f"Seed {seed} is not in SYNTH_DEV_SEEDS!")

    kind = spec["kind"]
    if kind == "hist":
        x, y = make_hist(spec["D"], seed)
    elif kind == "d_sweep":
        x, y = make_scaling(spec["D"], spec["scenario"], seed, n_per_class=40)
    elif kind == "n_sweep":
        x, y = make_scaling(2, "shared", seed, n_per_class=spec["npc"])
    elif kind == "t_sweep":
        x_fine, y = make_scaling(2, "shared", seed, n_per_class=40, scale=4)
        x = aggregate(x_fine, spec["T_target"])
    else:
        raise ValueError(f"Unknown scenario kind: {kind!r}")

    if bg_mode == "nobg":
        mask = y >= 0
        x = x[mask]
        y = y[mask]
    elif bg_mode != "bg":
        raise ValueError(f"Unknown bg_mode: {bg_mode!r}")

    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.int64)


def _peak_ram_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_mb = float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0
    try:
        rss_mb = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        rss_mb = 0.0
    return max(ru_mb, rss_mb)


def _make_stage1_distance(variant: str) -> Any:
    if variant == "default":
        return None
    if variant == "shift1":
        return distfuse.FusedDistance(
            [
                ("sp", distfuse.SpearmanDistance(lag="auto")),
                ("sc", distfuse.ScatteringDistance()),
                ("ord", distfuse.OrdinalDistance()),
            ]
        )
    if variant == "legacy":
        return distfuse.FusedDistance(
            [
                ("sp", distfuse.SpearmanDistance(preprocess="legacy")),
                ("sc", distfuse.ScatteringDistance(preprocess="legacy")),
                ("ord", distfuse.OrdinalDistance()),
            ]
        )
    raise ValueError(f"Unknown matrix variant: {variant!r}")


def _build_estimator(model_id: str, *, bg_mode: str, dataset_id: str, scratch_dir: str | None = None) -> Any:
    noise = "assign" if bg_mode == "nobg" else "background"
    bg_rule = None if bg_mode == "nobg" else "LR"

    if model_id == "distlagfuse_v041_dist_autotune":
        return distfuse.DistLagFuse(
            distance="precomputed",
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            noise=noise,
            background_rule=bg_rule,
            stage2=distfuse.SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None),
            blas_threads=1,
            scratch_dir=scratch_dir,
        )
    if model_id == "distlagfuse_v041_size_autotune":
        return distfuse.DistLagFuse(
            distance="precomputed",
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="size",
            noise=noise,
            background_rule=bg_rule,
            stage2=distfuse.SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None),
            blas_threads=1,
            scratch_dir=scratch_dir,
        )
    if model_id == "distlagfuse_v041_dist_autolag":
        return distfuse.DistLagFuse(
            distance="precomputed",
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            noise=noise,
            background_rule=bg_rule,
            blas_threads=1,
            scratch_dir=scratch_dir,
        )
    if model_id == "distlagfuse_v041_shift1_autotune":
        return distfuse.DistLagFuse(
            distance="precomputed",
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            noise=noise,
            background_rule=bg_rule,
            stage2=distfuse.SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None),
            blas_threads=1,
            scratch_dir=scratch_dir,
        )
    if model_id == "distlabellagfuse_v041_dist_autotune":
        return distfuse.DistLabelLagFuse(
            distance="precomputed",
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            noise=noise,
            stage2=distfuse.SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None),
            blas_threads=1,
            scratch_dir=scratch_dir,
        )
    if model_id == "distlagfuse_v041_noshift":
        return distfuse.DistLagFuse(
            distance="precomputed",
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            noise=noise,
            background_rule=bg_rule,
            stage2=distfuse.SpearmanDistance(lag=None, denoise_window=7, preprocess=None),
            blas_threads=1,
            scratch_dir=scratch_dir,
        )
    if model_id == "distlagfuse_v030_legacy_30_10":
        is_hist3d = dataset_id == "HIST-3D"
        mcs, ms = (15, 5) if is_hist3d else (30, 10)
        return distfuse.DistLagFuse(
            distance="precomputed",
            min_cluster_size=mcs,
            min_samples=ms,
            background_min_cluster_size=mcs,
            background_min_samples=ms,
            persistence_measure="distance",
            noise=noise,
            background_rule=bg_rule,
            stage2=distfuse.SpearmanDistance(lag=10),
            blas_threads=1,
            scratch_dir=scratch_dir,
        )
    raise ValueError(f"Unknown model_id: {model_id!r}")


def _job_cache_path(cache_dir: Path, dataset_id: str, bg_mode: str, seed: int) -> Path:
    key = hashlib.sha256(f"{dataset_id}|{bg_mode}|{seed}".encode("utf-8")).hexdigest()
    return cache_dir / f"{key}.json"


def _load_job_cache(path: Path, expected_models: tuple[str, ...]) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return None
        have = {rec.get("method_id") for rec in data}
        if set(expected_models).issubset(have):
            return [rec for rec in data if rec.get("method_id") in expected_models]
    except Exception:
        return None
    return None


def _save_job_cache(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".job_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(records, fh, allow_nan=False, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def run_job(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Run all models for one (scenario, bg_mode, seed) with DistanceMatrices reuse."""
    spec: dict[str, Any] = task["spec"]
    bg_mode: str = task["bg_mode"]
    seed: int = int(task["seed"])
    models: tuple[str, ...] = tuple(task["models"])
    cache_dir: Path = Path(task["cache_dir"])
    force: bool = bool(task.get("force", False))

    dataset_id = spec["dataset_id"]
    cpath = _job_cache_path(cache_dir, dataset_id, bg_mode, seed)
    if not force:
        cached = _load_job_cache(cpath, models)
        if cached is not None:
            return cached

    x, y = generate_dataset(spec, seed, bg_mode)
    n_total, length, n_channels = map(int, x.shape)
    n_sig = int(np.sum(y >= 0))
    n_bg_actual = int(np.sum(y < 0))
    n_classes_true = int(np.unique(y[y >= 0]).size)
    bg_type = "none" if bg_mode == "nobg" else "ood"
    bg_frac_actual = round(float(n_bg_actual / n_total) if n_total > 0 else 0.0, 6)
    bg_frac_target = 0.0 if bg_mode == "nobg" else bg_frac_actual
    noise_mode = "assign" if bg_mode == "nobg" else "background"

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    scratch_arg = str(SCRATCH_DIR)
    records: list[dict[str, Any]] = []
    with threadpool_limits(limits=1):
        for variant, variant_models in MATRIX_VARIANTS.items():
            active_models = [m for m in variant_models if m in models]
            if not active_models:
                continue

            stage1_dist = _make_stage1_distance(variant)
            t_mat_start = time.perf_counter()
            with distfuse.DistanceMatrices(
                distance=stage1_dist,
                views=True,
                exact_max_n=10000,
                blas_threads=1,
                scratch_dir=scratch_arg,
            ).transform(x) as pm:
                t_mat = time.perf_counter() - t_mat_start

                for model_id in active_models:
                    t_c0 = time.perf_counter()
                    status = "ok"
                    error_message = None
                    labels = None
                    try:
                        est = _build_estimator(
                            model_id,
                            bg_mode=bg_mode,
                            dataset_id=dataset_id,
                            scratch_dir=scratch_arg,
                        )
                        labels = np.asarray(est.fit_predict(pm), dtype=np.int64)
                    except MemoryError as exc:
                        status = "oom"
                        error_message = f"MemoryError: {exc}"
                    except Exception as exc:
                        status = "error"
                        error_message = f"{type(exc).__name__}: {exc}"
                    t_cluster = time.perf_counter() - t_c0

                    metrics = evaluate_run(
                        y,
                        labels,
                        runtime_sec=t_mat + t_cluster,
                        peak_ram_mb=_peak_ram_mb(),
                        status=status,
                    )
                    records.append(
                        {
                            "dataset_id": dataset_id,
                            "split": SPLIT,
                            "n_sig": n_sig,
                            "n_bg_target": n_bg_actual,
                            "n_bg_actual": n_bg_actual,
                            "n_total": n_total,
                            "length": length,
                            "n_channels": n_channels,
                            "n_classes_true": n_classes_true,
                            "bg_type": bg_type,
                            "bg_fraction_target": bg_frac_target,
                            "bg_fraction_actual": bg_frac_actual,
                            "scale_stress": False,
                            "seed": seed,
                            "method_id": model_id,
                            "mode": "unknown_k",
                            "noise_mode": noise_mode,
                            "status": status,
                            "error_message": error_message,
                            "metrics": metrics,
                        }
                    )

    _save_job_cache(cpath, records)
    return records


def _med_iqr(vals: list[float]) -> tuple[float, float, float]:
    if not vals:
        return float("nan"), float("nan"), float("nan")
    arr = np.asarray(vals, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return med, float(q25), float(q75)


def make_figures(records: list[dict[str, Any]], fig_dir: Path) -> list[Path]:
    """Generate publication-ready median ± IQR figures from records."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in records:
        if r["status"] != "ok":
            continue
        m = r["metrics"]
        rows.append(
            {
                "dataset_id": r["dataset_id"],
                "noise_mode": r["noise_mode"],
                "seed": r["seed"],
                "method_id": r["method_id"],
                "ari_all": m["ari_all"],
                "ari_strict": m["ari_strict"],
                "runtime_sec": m["runtime_sec"],
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return []

    short_names = {
        "distlagfuse_v041_dist_autotune": "0.4.1 dist + auto_tune",
        "distlagfuse_v041_size_autotune": "0.4.1 size + auto_tune",
        "distlagfuse_v041_dist_autolag": "0.4.1 dist + auto",
        "distlagfuse_v041_shift1_autotune": "0.4.1 shift1 + auto_tune",
        "distlabellagfuse_v041_dist_autotune": "0.4.1 LabelLag + auto_tune",
        "distlagfuse_v041_noshift": "0.4.1 dist + noshift",
        "distlagfuse_v030_legacy_30_10": "0.3.0 legacy (30/10)",
    }
    colors = {
        "distlagfuse_v041_dist_autotune": "#0072B2",
        "distlagfuse_v041_size_autotune": "#56B4E9",
        "distlagfuse_v041_dist_autolag": "#009E73",
        "distlagfuse_v041_shift1_autotune": "#E69F00",
        "distlabellagfuse_v041_dist_autotune": "#CC79A7",
        "distlagfuse_v041_noshift": "#8C564B",
        "distlagfuse_v030_legacy_30_10": "#D55E00",
    }

    created: list[Path] = []

    # 1. HIST-1D / 2D (/ 3D if present) comparison (bg: ari_all, nobg: ari_strict)
    hist_ds = [ds for ds in ("HIST-1D", "HIST-2D", "HIST-3D") if (df["dataset_id"] == ds).any()]
    if hist_ds:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharey=True)
        key_models = [
            "distlagfuse_v041_dist_autotune",
            "distlagfuse_v041_size_autotune",
            "distlagfuse_v041_dist_autolag",
            "distlabellagfuse_v041_dist_autotune",
            "distlagfuse_v041_noshift",
            "distlagfuse_v030_legacy_30_10",
        ]
        x_pos = np.arange(len(hist_ds))
        width = 0.13
        for ax, (nm, metric_col, title_s) in zip(
            axes,
            [("background", "ari_all", "With Background (ARI_all)"), ("assign", "ari_strict", "No Background (ARI_strict)")],
        ):
            sub = df[df["noise_mode"] == nm]
            for idx, mid in enumerate(key_models):
                meds, err_lo, err_hi = [], [], []
                for ds in hist_ds:
                    vals = sub[(sub["dataset_id"] == ds) & (sub["method_id"] == mid)][metric_col].dropna().tolist()
                    if vals:
                        med, q25, q75 = _med_iqr(vals)
                    else:
                        med, q25, q75 = np.nan, np.nan, np.nan
                    meds.append(med)
                    err_lo.append(med - q25)
                    err_hi.append(q75 - med)
                offset = (idx - (len(key_models) - 1) / 2.0) * width
                ax.bar(
                    x_pos + offset,
                    meds,
                    width=width,
                    label=short_names[mid],
                    color=colors[mid],
                    alpha=0.9,
                    yerr=[err_lo, err_hi],
                    capsize=2.5,
                    error_kw={"lw": 1.0},
                )
            ax.set_xticks(x_pos)
            ax.set_xticklabels(hist_ds)
            ax.set_ylim(0.0, 1.05)
            ax.set_title(title_s, fontweight="bold")
            ax.grid(axis="y", alpha=0.3, linestyle="--")
        axes[0].set_ylabel("Median ± IQR (5 dev seeds)")
        axes[1].legend(fontsize=8.0, loc="lower left", ncol=2)
        fig.suptitle(f"{' / '.join(hist_ds)}: DistFuse 0.4.1 vs 0.3.0 (legacy, 30/10)", fontweight="bold")
        fig.tight_layout()
        p1 = fig_dir / "hist_v030_vs_v041.png"
        fig.savefig(p1, dpi=220, bbox_inches="tight")
        plt.close(fig)
        created.append(p1)

    # 2. D-sweep: shared vs distractor (bg + nobg)
    if df["dataset_id"].str.startswith("D-sweep/").any():
        d_vals = [1, 2, 4, 8, 16, 32]
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), sharex=True, sharey=True)
        plot_models = [
            "distlagfuse_v041_dist_autotune",
            "distlagfuse_v041_dist_autolag",
            "distlagfuse_v041_shift1_autotune",
            "distlabellagfuse_v041_dist_autotune",
            "distlagfuse_v030_legacy_30_10",
        ]
        for r_idx, sc in enumerate(["shared", "distractor"]):
            for c_idx, (nm, metric_col, bg_lbl) in enumerate(
                [("background", "ari_all", "bg (ARI_all)"), ("assign", "ari_strict", "nobg (ARI_strict)")]
            ):
                ax = axes[r_idx, c_idx]
                sub = df[df["noise_mode"] == nm]
                for mid in plot_models:
                    meds, q25s, q75s = [], [], []
                    for d in d_vals:
                        vals = sub[(sub["dataset_id"] == f"D-sweep/{sc}/D={d}") & (sub["method_id"] == mid)][metric_col].dropna().tolist()
                        med, q25, q75 = _med_iqr(vals)
                        meds.append(med)
                        q25s.append(q25)
                        q75s.append(q75)
                    ax.plot(d_vals, meds, marker="o", lw=1.8, color=colors[mid], label=short_names[mid])
                    ax.fill_between(d_vals, q25s, q75s, color=colors[mid], alpha=0.14)
                ax.set_xscale("log", base=2)
                ax.set_xticks(d_vals)
                ax.set_xticklabels([str(d) for d in d_vals])
                ax.set_ylim(0.0, 1.05)
                ax.grid(True, alpha=0.3, linestyle="--")
                ax.set_title(f"D-sweep ({sc}) — {bg_lbl}", fontweight="bold")
                if r_idx == 1:
                    ax.set_xlabel("Channels D")
                if c_idx == 0:
                    ax.set_ylabel("Median ± IQR")
        axes[0, 1].legend(fontsize=8.0, loc="lower left")
        fig.suptitle("D-sweep Scaling: Shared vs Distractor Channels (5 dev seeds)", fontweight="bold")
        fig.tight_layout()
        p2 = fig_dir / "d_sweep_shared_vs_distractor.png"
        fig.savefig(p2, dpi=220, bbox_inches="tight")
        plt.close(fig)
        created.append(p2)

    # 3. N-sweep & T-sweep
    if df["dataset_id"].str.startswith("N-sweep/").any() and df["dataset_id"].str.startswith("T-sweep/").any():
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
        npc_vals = [5, 10, 20, 40, 80, 160]
        n_totals = [24 * npc for npc in npc_vals]
        t_vals = [125, 250, 500, 1000, 2000]
        plot_models = [
            "distlagfuse_v041_dist_autotune",
            "distlagfuse_v041_dist_autolag",
            "distlagfuse_v041_shift1_autotune",
            "distlabellagfuse_v041_dist_autotune",
            "distlagfuse_v030_legacy_30_10",
        ]
        sub_bg = df[df["noise_mode"] == "background"]
        for mid in plot_models:
            meds, q25s, q75s = [], [], []
            for npc in npc_vals:
                vals = sub_bg[(sub_bg["dataset_id"] == f"N-sweep/npc={npc}") & (sub_bg["method_id"] == mid)]["ari_all"].dropna().tolist()
                med, q25, q75 = _med_iqr(vals)
                meds.append(med); q25s.append(q25); q75s.append(q75)
            axes[0].plot(n_totals, meds, marker="o", lw=1.8, color=colors[mid], label=short_names[mid])
            axes[0].fill_between(n_totals, q25s, q75s, color=colors[mid], alpha=0.14)

            meds_t, q25s_t, q75s_t = [], [], []
            for t in t_vals:
                vals = sub_bg[(sub_bg["dataset_id"] == f"T-sweep/T={t}") & (sub_bg["method_id"] == mid)]["ari_all"].dropna().tolist()
                med, q25, q75 = _med_iqr(vals)
                meds_t.append(med); q25s_t.append(q25); q75s_t.append(q75)
            axes[1].plot(t_vals, meds_t, marker="o", lw=1.8, color=colors[mid], label=short_names[mid])
            axes[1].fill_between(t_vals, q25s_t, q75s_t, color=colors[mid], alpha=0.14)

        axes[0].set_xscale("log")
        axes[0].set_xticks(n_totals)
        axes[0].set_xticklabels([str(n) for n in n_totals])
        axes[0].set_xlabel("Total objects N (with background)")
        axes[0].set_ylabel("ARI_all (Median ± IQR)")
        axes[0].set_title("N-sweep (D=2, shared, bg)", fontweight="bold")
        axes[0].set_ylim(0.0, 1.05)
        axes[0].grid(True, alpha=0.3, linestyle="--")

        axes[1].set_xscale("log", base=2)
        axes[1].set_xticks(t_vals)
        axes[1].set_xticklabels([str(t) for t in t_vals])
        axes[1].set_xlabel("Series length T")
        axes[1].set_title("T-sweep (D=2, shared, bg)", fontweight="bold")
        axes[1].grid(True, alpha=0.3, linestyle="--")
        axes[1].legend(fontsize=8.0, loc="lower right")
        fig.suptitle("Sample Size (N) and Length (T) Sweeps (5 dev seeds)", fontweight="bold")
        fig.tight_layout()
        p3 = fig_dir / "nt_sweep_scaling.png"
        fig.savefig(p3, dpi=220, bbox_inches="tight")
        plt.close(fig)
        created.append(p3)

    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="Run synthetic_v04_core benchmark (Phase 2.1)")
    parser.add_argument("--outer-workers", type=int, default=4, help="Parallel (scenario, seed) workers")
    parser.add_argument("--force", action="store_true", help="Ignore job cache and recompute")
    parser.add_argument("--smoke", action="store_true", help="Fast 1-seed HIST-1D smoke test only")
    parser.add_argument("--skip-hist3d", action="store_true", help="Skip HIST-3D (N=20,000) scenarios")
    parser.add_argument("--hist3d-core-only", action="store_true", help="Run only default+legacy matrix variants on HIST-3D")
    args = parser.parse_args()

    t_start = time.perf_counter()
    scenarios = build_scenarios()
    seeds = (SYNTH_DEV_SEEDS[0],) if args.smoke else SYNTH_DEV_SEEDS
    if args.smoke:
        scenarios = [s for s in scenarios if s["dataset_id"] == "HIST-1D"]
    elif args.skip_hist3d:
        scenarios = [s for s in scenarios if s["dataset_id"] != "HIST-3D"]

    tasks: list[dict[str, Any]] = []
    for spec in scenarios:
        models_for_spec = ALL_MODELS
        if args.hist3d_core_only and spec["dataset_id"] == "HIST-3D":
            models_for_spec = MATRIX_VARIANTS["default"] + MATRIX_VARIANTS["legacy"]
        for bg_mode in ("bg", "nobg"):
            for seed in seeds:
                tasks.append(
                    {
                        "spec": spec,
                        "bg_mode": bg_mode,
                        "seed": int(seed),
                        "models": models_for_spec,
                        "cache_dir": str(CACHE_DIR),
                        "force": args.force,
                    }
                )

    print(
        f"[synthetic_v04_core] Running {len(tasks)} jobs "
        f"({len(scenarios)} scenarios x 2 bg_modes x {len(seeds)} seeds) "
        f"with outer_workers={args.outer_workers}..."
    )

    all_records: list[dict[str, Any]] = []
    if args.outer_workers <= 1 or len(tasks) <= 1:
        for i, task in enumerate(tasks, 1):
            recs = run_job(task)
            all_records.extend(recs)
            if i % 10 == 0 or i == len(tasks):
                print(f"  completed {i}/{len(tasks)} jobs ({time.perf_counter() - t_start:.1f}s)")
    else:
        with ProcessPoolExecutor(max_workers=args.outer_workers) as pool:
            futs = [pool.submit(run_job, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                all_records.extend(fut.result())
                if i % 20 == 0 or i == len(tasks):
                    print(f"  completed {i}/{len(tasks)} jobs ({time.perf_counter() - t_start:.1f}s)")

    # Deterministic ordering
    all_records.sort(
        key=lambda r: (
            r["dataset_id"],
            r["noise_mode"],
            r["seed"],
            ALL_MODELS.index(r["method_id"]) if r["method_id"] in ALL_MODELS else 999,
        )
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = write_metrics_json(
        RESULTS_DIR / "metrics.json",
        all_records,
        benchmark_id=BENCHMARK_ID,
        split=SPLIT,
        outer_workers=args.outer_workers,
        timeout_sec=600.0,
    )
    csv_path = write_summary_csv(
        RESULTS_DIR / "summary.csv",
        all_records,
        benchmark_id=BENCHMARK_ID,
    )
    figs = make_figures(all_records, FIGURES_DIR)

    n_err = sum(1 for r in all_records if r["status"] != "ok")
    elapsed = time.perf_counter() - t_start
    print(f"[synthetic_v04_core] Done in {elapsed:.1f}s. Records={len(all_records)}, non-ok={n_err}")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")
    print(f"  Figs: {[p.name for p in figs]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
