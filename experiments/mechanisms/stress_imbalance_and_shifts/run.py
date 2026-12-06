"""Stress tests for DistFuse (PROTOCOL.md §5.2, Phase 2.2):

1. Class-size imbalance (20:1): 10 signal classes [10..200] + 20% background (N=771, D=2, T=500).
   Evaluates standard PROTOCOL.md metrics plus rare-class (size <= 22) vs large-class (size >= 90)
   recall and purity.
2. Non-cyclic temporal shifts (NO np.roll): extended horizon T_ext=540 cropped to T=500 with
   uniform integer shifts in [-J, +J] for J in (0, 5, 10, 20), jitter=0.0, D=2, 10 classes x 30,
   both with 20% background (N=375) and clean nobg (N=300).
3. Distractor channel degradation curve: D in (8, 16), 20 classes x 40 + 160 background (N=960, T=500),
   coherent signal-channel fraction in {1.00, 0.75, 0.50, 0.25, 0.125}.

Uses ONLY SYNTH_DEV_SEEDS = [202611001..202611005]. Never touches holdout3.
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
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import distfuse
from distfuse.datasets import synthetic as syn
from benchmarks.common.runner import BenchmarkRunner, make_cache_key

SYNTH_DEV_SEEDS: list[int] = [
    202611001,
    202611002,
    202611003,
    202611004,
    202611005,
]

EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = EXP_DIR / ".cache"
LABELS_DIR = CACHE_DIR / "labels"

IMBALANCE_SIZES: list[int] = [10, 12, 16, 22, 30, 42, 60, 90, 135, 200]
SHIFT_JITTERS: tuple[int, ...] = (0, 5, 10, 20)
DISTRACTOR_DS: tuple[int, ...] = (8, 16)
COHERENT_FRACTIONS: tuple[float, ...] = (1.00, 0.75, 0.50, 0.25, 0.125)


# ---------------------------------------------------------------------------
# Custom picklable DistFuse estimator wrapper for stress-test variants
# ---------------------------------------------------------------------------


def run_stress_distfuse(
    X: np.ndarray,
    *,
    noise_mode: str = "background",
    variant: str = "distlagfuse_plscan_dist",
    **kwargs: Any,
) -> np.ndarray:
    """Top-level picklable function for stress-test DistFuse configurations."""
    del kwargs
    noise = "assign" if noise_mode in ("assign", "none") else "background"
    bg_rule = None if noise == "assign" else "LR"
    v = str(variant)

    if v == "distlagfuse_30_10":
        est = distfuse.DistLagFuse(
            min_cluster_size=30,
            min_samples=10,
            background_rule=bg_rule,
            noise=noise,
            blas_threads=1,
        )
    elif v == "distlagfuse_plscan_dist":
        est = distfuse.DistLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            background_rule=bg_rule,
            noise=noise,
            blas_threads=1,
        )
    elif v == "distlagfuse_plscan_size":
        est = distfuse.DistLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="size",
            background_rule=bg_rule,
            noise=noise,
            blas_threads=1,
        )
    elif v == "distlabellagfuse_plscan_dist":
        est = distfuse.DistLabelLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            noise=noise,
            blas_threads=1,
        )
    elif v == "distlagfuse_stage2_nolag":
        est = distfuse.DistLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            stage2=distfuse.SpearmanDistance(lag=None, denoise_window=7, preprocess=None),
            background_rule=bg_rule,
            noise=noise,
            blas_threads=1,
        )
    elif v == "distlagfuse_stage2_auto":
        est = distfuse.DistLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            stage2=distfuse.SpearmanDistance(lag="auto", denoise_window=7, preprocess=None),
            background_rule=bg_rule,
            noise=noise,
            blas_threads=1,
        )
    elif v == "distlagfuse_stage2_autotune":
        est = distfuse.DistLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            stage2=distfuse.SpearmanDistance(
                lag="auto_tune",
                denoise_window=7,
                preprocess=None,
                candidate_lags=(0, 3, 6, 10, 18, 30),
            ),
            background_rule=bg_rule,
            noise=noise,
            blas_threads=1,
        )
    elif v == "distlagfuseshift1_autotune":
        dist1 = distfuse.FusedDistance([
            ("sp", distfuse.SpearmanDistance(lag="auto")),
            ("sc", distfuse.ScatteringDistance()),
            ("ord", distfuse.OrdinalDistance()),
        ])
        bg_dist = None if bg_rule is None else distfuse.FusedDistance()
        est = distfuse.DistLagFuse(
            distance=dist1,
            background_distance=bg_dist,
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            stage2=distfuse.SpearmanDistance(
                lag="auto_tune",
                denoise_window=7,
                preprocess=None,
                candidate_lags=(0, 3, 6, 10, 18, 30),
            ),
            background_rule=bg_rule,
            noise=noise,
            blas_threads=1,
        )
    else:
        raise ValueError(f"Unknown variant={v!r}")

    return np.asarray(est.fit_predict(X), dtype=np.int64)


# ---------------------------------------------------------------------------
# Dataset generators for the 3 stress tests
# ---------------------------------------------------------------------------


def make_imbalance_dataset(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """10 signal classes with sizes [10..200] (N_sig=617) + 20% bg (N_bg=154), D=2, T=500."""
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
    """Evaluate DistFuse synthetic shape on extended axis t in [-j_max, length + j_max)."""
    t = np.arange(-j_max, length + j_max, dtype=float)
    L = float(length)
    ph = syn.PHASES[variant]
    if typ == 0:  # mono_up
        return (
            0.3 * np.exp(1.5 * t / L)
            + 0.2 * np.sin(2 * np.pi * t / 80.0 + ph) * (1 + t / L)
            + 0.1 * np.sin(2 * np.pi * t / 13.0 + 1.3 * ph)
        )
    if typ == 1:  # mono_down
        return (
            0.3 * np.exp(1.5 * (1 - t / L))
            + 0.2 * np.sin(2 * np.pi * t / 70.0 + ph) * (2 - t / L)
            + 0.1 * np.sin(2 * np.pi * t / 11.0 + 1.3 * ph)
        )
    if typ == 2:  # seasonal
        return (
            1.0
            + 0.6 * np.sin(2 * np.pi * t / 52.0 + ph)
            + 0.25 * np.sin(2 * np.pi * t / 26.0 + 0.7 * ph)
            + 0.15 * np.sin(2 * np.pi * t / 4.3)
            + 0.3 * t / L
        )
    if typ == 3:  # burst
        p1, p2, p3, a1, a2, a3 = syn.BURST_EVENTS[variant]
        return (
            0.2
            + a1 * np.exp(-0.5 * ((t - p1) / 22.0) ** 2)
            + a2 * np.exp(-0.5 * ((t - p2) / 30.0) ** 2)
            + a3 * np.exp(-0.5 * ((t - p3) / 18.0) ** 2)
            + 0.1 * np.sin(2 * np.pi * t / 10.0)
        )
    if typ == 4:  # regime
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


def make_distractor_fraction_dataset(
    d: int,
    coherent_frac: float,
    seed: int,
    n_per_class: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """20 classes x 40 + 160 bg (N=960, T=500) with coherent_frac of D channels carrying class."""
    n_coherent = max(1, int(round(d * coherent_frac)))
    y = np.r_[np.repeat(np.arange(20), n_per_class), np.full(4 * n_per_class, -1)]
    x = np.empty((len(y), syn.T, d), np.float32)
    for channel in range(d):
        rs = np.random.RandomState(seed + 1009 * channel)
        for i, label in enumerate(y):
            if label < 0:
                x[i, :, channel] = syn.background(rs)
                continue
            typ, variant = divmod(int(label), syn.N_VARIANTS)
            if channel >= n_coherent:
                typ, variant = rs.randint(5), rs.randint(4)
            else:
                typ = (typ + channel) % syn.N_TYPES
            x[i, :, channel] = syn.noisy(syn.SHAPES[typ](variant), rs)
    order = np.random.default_rng(seed + 991).permutation(len(y))
    return x[order], y[order]


# ---------------------------------------------------------------------------
# Rare-class vs large-class recovery helper (Stress Test 1)
# ---------------------------------------------------------------------------


def compute_class_recovery_metrics(
    y_true: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    """Compute per-class recall and dominant-cluster purity, plus small (<=22) vs large (>=90)."""
    per_class: list[dict[str, Any]] = []
    for cid, c_size in enumerate(IMBALANCE_SIZES):
        mask_c = y_true == cid
        n_c = int(mask_c.sum())
        lbl_c = labels[mask_c]
        assigned_c = lbl_c[lbl_c >= 0]
        if assigned_c.size == 0:
            recall = 0.0
            purity = 0.0
            f1 = 0.0
        else:
            uniq, counts = np.unique(assigned_c, return_counts=True)
            best_idx = int(np.argmax(counts))
            best_k = int(uniq[best_idx])
            tp = int(counts[best_idx])
            n_pred_k = int((labels == best_k).sum())
            recall = float(tp / n_c)
            purity = float(tp / n_pred_k) if n_pred_k > 0 else 0.0
            f1 = float(2 * tp / (n_c + n_pred_k)) if (n_c + n_pred_k) > 0 else 0.0
        per_class.append(
            {
                "class_id": cid,
                "class_size": c_size,
                "recall": recall,
                "purity": purity,
                "f1": f1,
            }
        )

    small = [c for c in per_class if c["class_size"] <= 22]
    large = [c for c in per_class if c["class_size"] >= 90]
    return {
        "small_recall_mean": float(np.mean([c["recall"] for c in small])),
        "small_purity_mean": float(np.mean([c["purity"] for c in small])),
        "small_f1_mean": float(np.mean([c["f1"] for c in small])),
        "large_recall_mean": float(np.mean([c["recall"] for c in large])),
        "large_purity_mean": float(np.mean([c["purity"] for c in large])),
        "large_f1_mean": float(np.mean([c["f1"] for c in large])),
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# Task builder & execution
# ---------------------------------------------------------------------------


def build_tasks() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build all benchmark tasks across the 3 stress tests and 5 dev seeds."""
    tasks: list[dict[str, Any]] = []
    meta_by_key: dict[str, dict[str, Any]] = {}

    def add_task(
        *,
        stress_test: str,
        dataset_id: str,
        X: np.ndarray,
        y: np.ndarray,
        bg_type: str,
        bg_fraction_target: float,
        seed: int,
        method_id: str,
        method_fn: Any,
        mode: str,
        noise_mode: str,
        extra_meta: dict[str, Any],
    ) -> None:
        key = make_cache_key(
            dataset_id=dataset_id,
            bg_type=bg_type,
            bg_fraction_target=bg_fraction_target,
            scale_stress=False,
            seed=seed,
            method_id=method_id,
            mode=mode,
            noise_mode=noise_mode,
        )
        meta_by_key[key] = {
            "stress_test": stress_test,
            "dataset_id": dataset_id,
            "seed": seed,
            "method_id": method_id,
            "mode": mode,
            "noise_mode": noise_mode,
            "bg_fraction_target": bg_fraction_target,
            **extra_meta,
        }
        tasks.append(
            {
                "X": X,
                "y_true": y,
                "dataset_id": dataset_id,
                "bg_type": bg_type,
                "bg_fraction_target": bg_fraction_target,
                "scale_stress": False,
                "seed": seed,
                "method_id": method_id,
                "method_fn": run_stress_distfuse if method_fn is not None else None,
                "method_kwargs": {"variant": method_id} if method_fn is not None else {},
                "mode": mode,
                "noise_mode": noise_mode,
                "save_labels_dir": LABELS_DIR,
                "rerun_errors": True,
            }
        )

    # 1. Class-size imbalance (20:1)
    imbalance_methods: list[tuple[str, Any, str, str]] = [
        ("distlagfuse_plscan_dist", True, "unknown_k", "background"),
        ("distlagfuse_plscan_size", True, "unknown_k", "background"),
        ("distlagfuse_30_10", True, "unknown_k", "background"),
        ("distlabellagfuse_plscan_dist", True, "unknown_k", "background"),
        ("kmeans_znorm", None, "unknown_k", "background"),
        ("kmeans_znorm", None, "oracle_k", "background"),
        ("catch22_plscan", None, "unknown_k", "background"),
    ]
    for seed in SYNTH_DEV_SEEDS:
        X, y = make_imbalance_dataset(seed)
        for m_id, m_fn, mode, noise_mode in imbalance_methods:
            add_task(
                stress_test="imbalance_20_1",
                dataset_id="stress_imbalance_20_1",
                X=X,
                y=y,
                bg_type="ood",
                bg_fraction_target=0.20,
                seed=seed,
                method_id=m_id,
                method_fn=m_fn,
                mode=mode,
                noise_mode=noise_mode,
                extra_meta={"jitter_max": None, "n_channels": 2, "coherent_frac": 1.0},
            )

    # 2. Non-cyclic temporal shifts (NO np.roll)
    shift_methods: list[tuple[str, Any, str]] = [
        ("distlagfuse_stage2_nolag", True, "unknown_k"),
        ("distlagfuse_stage2_auto", True, "unknown_k"),
        ("distlagfuse_stage2_autotune", True, "unknown_k"),
        ("distlagfuseshift1_autotune", True, "unknown_k"),
        ("kshape", None, "unknown_k"),
        ("kshape", None, "oracle_k"),
        ("kmeans_znorm", None, "unknown_k"),
    ]
    for with_bg in (True, False):
        bg_type = "ood" if with_bg else "none"
        bg_frac = 0.20 if with_bg else 0.0
        noise_mode = "background" if with_bg else "assign"
        tag = "bg" if with_bg else "nobg"
        for jitter_max in SHIFT_JITTERS:
            ds_id = f"stress_noncyclic_shift_J{jitter_max}_{tag}"
            for seed in SYNTH_DEV_SEEDS:
                X, y = make_noncyclic_shift_dataset(jitter_max, seed, with_bg=with_bg)
                for m_id, m_fn, mode in shift_methods:
                    add_task(
                        stress_test="noncyclic_shifts",
                        dataset_id=ds_id,
                        X=X,
                        y=y,
                        bg_type=bg_type,
                        bg_fraction_target=bg_frac,
                        seed=seed,
                        method_id=m_id,
                        method_fn=m_fn,
                        mode=mode,
                        noise_mode=noise_mode,
                        extra_meta={"jitter_max": jitter_max, "n_channels": 2, "coherent_frac": 1.0},
                    )

    # 3. Distractor channel degradation curve
    distractor_methods: list[tuple[str, Any, str, str]] = [
        ("distlagfuse_plscan_dist", True, "unknown_k", "background"),
        ("distlagfuse_plscan_size", True, "unknown_k", "background"),
        ("distlabellagfuse_plscan_dist", True, "unknown_k", "background"),
        ("snf_cluster", None, "unknown_k", "background"),
        ("catch22_plscan", None, "unknown_k", "background"),
    ]
    for d in DISTRACTOR_DS:
        for frac in COHERENT_FRACTIONS:
            frac_tag = f"{int(round(frac * 100)):03d}"
            ds_id = f"stress_distractor_D{d}_frac{frac_tag}"
            for seed in SYNTH_DEV_SEEDS:
                X, y = make_distractor_fraction_dataset(d, frac, seed)
                for m_id, m_fn, mode, noise_mode in distractor_methods:
                    add_task(
                        stress_test="distractor_curve",
                        dataset_id=ds_id,
                        X=X,
                        y=y,
                        bg_type="ood",
                        bg_fraction_target=0.166667,
                        seed=seed,
                        method_id=m_id,
                        method_fn=m_fn,
                        mode=mode,
                        noise_mode=noise_mode,
                        extra_meta={"jitter_max": None, "n_channels": d, "coherent_frac": frac},
                    )

    return tasks, meta_by_key


# ---------------------------------------------------------------------------
# Aggregation & plotting
# ---------------------------------------------------------------------------


def _method_label(method_id: str, mode: str) -> str:
    if mode == "oracle_k":
        return f"{method_id} (oracle_k)"
    if method_id in ("kmeans_znorm", "kshape"):
        return f"{method_id} (unknown_k)"
    return method_id


def _median_iqr(vals: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return med, float(q25), float(q75)


def analyze_and_save_extras(
    records: list[dict[str, Any]],
    meta_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute rare-class vs large-class recovery and scenario aggregates."""
    recovery_rows: list[dict[str, Any]] = []
    for rec in records:
        key = make_cache_key(
            dataset_id=rec["dataset_id"],
            bg_type=rec["bg_type"],
            bg_fraction_target=rec["bg_fraction_target"],
            scale_stress=rec["scale_stress"],
            seed=rec["seed"],
            method_id=rec["method_id"],
            mode=rec["mode"],
            noise_mode=rec["noise_mode"],
        )
        meta = meta_by_key[key]
        if meta["stress_test"] != "imbalance_20_1" or rec["status"] != "ok":
            continue
        lbl_path = LABELS_DIR / f"{key}.npy"
        if not lbl_path.exists():
            continue
        _, y_true = make_imbalance_dataset(int(rec["seed"]))
        labels = np.load(lbl_path, allow_pickle=False)
        cr = compute_class_recovery_metrics(y_true, labels)
        recovery_rows.append(
            {
                "seed": int(rec["seed"]),
                "method_id": rec["method_id"],
                "mode": rec["mode"],
                "method_label": _method_label(rec["method_id"], rec["mode"]),
                "ari_all": rec["metrics"]["ari_all"],
                "ari_signal": rec["metrics"]["ari_signal"],
                "background_f1": rec["metrics"]["background_f1"],
                "small_recall_mean": cr["small_recall_mean"],
                "small_purity_mean": cr["small_purity_mean"],
                "small_f1_mean": cr["small_f1_mean"],
                "large_recall_mean": cr["large_recall_mean"],
                "large_purity_mean": cr["large_purity_mean"],
                "large_f1_mean": cr["large_f1_mean"],
            }
        )

    rec_csv = RESULTS_DIR / "imbalance_recovery.csv"
    if recovery_rows:
        with rec_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(recovery_rows[0].keys()))
            writer.writeheader()
            writer.writerows(recovery_rows)

    return {"recovery_rows": recovery_rows}


def make_figures(
    records: list[dict[str, Any]],
    meta_by_key: dict[str, dict[str, Any]],
    recovery_rows: list[dict[str, Any]],
) -> None:
    """Generate publication-ready degradation curves and imbalance comparison plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Attach stress_test metadata to records
    enriched: list[dict[str, Any]] = []
    for rec in records:
        key = make_cache_key(
            dataset_id=rec["dataset_id"],
            bg_type=rec["bg_type"],
            bg_fraction_target=rec["bg_fraction_target"],
            scale_stress=rec["scale_stress"],
            seed=rec["seed"],
            method_id=rec["method_id"],
            mode=rec["mode"],
            noise_mode=rec["noise_mode"],
        )
        m = rec["metrics"]
        enriched.append(
            {
                **meta_by_key[key],
                "method_label": _method_label(rec["method_id"], rec["mode"]),
                "status": rec["status"],
                **m,
            }
        )
    df = pd.DataFrame(enriched)

    # --- Figure 1: Class-size imbalance (20:1) ---
    df_imb = df[(df["stress_test"] == "imbalance_20_1") & (df["status"] == "ok")]
    df_rec = pd.DataFrame(recovery_rows)
    if not df_imb.empty and not df_rec.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        order = [
            "distlagfuse_plscan_dist",
            "distlagfuse_plscan_size",
            "distlagfuse_30_10",
            "distlabellagfuse_plscan_dist",
            "catch22_plscan",
            "kmeans_znorm (unknown_k)",
            "kmeans_znorm (oracle_k)",
        ]
        order = [o for o in order if o in set(df_imb["method_label"])]

        # Panel A: ARI_all & ARI_signal
        x = np.arange(len(order))
        w = 0.36
        for idx, (col, label, color) in enumerate([
            ("ari_all", "ARI_all", "#1f77b4"),
            ("ari_signal", "ARI_signal", "#ff7f0e"),
        ]):
            meds, err_lo, err_hi = [], [], []
            for m_lbl in order:
                vals = df_imb[df_imb["method_label"] == m_lbl][col].dropna().tolist()
                med, q25, q75 = _median_iqr(vals)
                meds.append(med)
                err_lo.append(med - q25)
                err_hi.append(q75 - med)
            axes[0].bar(
                x + (idx - 0.5) * w,
                meds,
                width=w,
                yerr=[err_lo, err_hi],
                capsize=3,
                label=label,
                color=color,
                alpha=0.88,
            )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(order, rotation=28, ha="right", fontsize=8.5)
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_ylabel("Score (median ± IQR)")
        axes[0].set_title("A. Overall Clustering under 20:1 Imbalance")
        axes[0].legend(loc="upper right", fontsize=8.5)

        # Panel B: Small (<=22) vs Large (>=90) class recall
        for idx, (col, label, color) in enumerate([
            ("small_recall_mean", "Small classes (n <= 22)", "#2ca02c"),
            ("large_recall_mean", "Large classes (n >= 90)", "#9467bd"),
        ]):
            meds, err_lo, err_hi = [], [], []
            for m_lbl in order:
                vals = df_rec[df_rec["method_label"] == m_lbl][col].dropna().tolist()
                med, q25, q75 = _median_iqr(vals)
                meds.append(med)
                err_lo.append(med - q25)
                err_hi.append(q75 - med)
            axes[1].bar(
                x + (idx - 0.5) * w,
                meds,
                width=w,
                yerr=[err_lo, err_hi],
                capsize=3,
                label=label,
                color=color,
                alpha=0.88,
            )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(order, rotation=28, ha="right", fontsize=8.5)
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_ylabel("Mean Class Recall (median ± IQR)")
        axes[1].set_title("B. Rare-Class vs Large-Class Recovery")
        axes[1].legend(loc="upper right", fontsize=8.5)

        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "stress1_imbalance_20_1.png", dpi=180)
        plt.close(fig)

    # --- Figure 2: Non-cyclic temporal shifts ---
    df_sh = df[(df["stress_test"] == "noncyclic_shifts") & (df["status"] == "ok")]
    if not df_sh.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
        palette = {
            "distlagfuse_stage2_nolag": ("#d62728", "o", "--"),
            "distlagfuse_stage2_auto": ("#1f77b4", "s", "-"),
            "distlagfuse_stage2_autotune": ("#2ca02c", "^", "-"),
            "distlagfuseshift1_autotune": ("#9467bd", "D", "-"),
            "kshape (unknown_k)": ("#ff7f0e", "v", ":"),
            "kshape (oracle_k)": ("#8c564b", "P", ":"),
            "kmeans_znorm (unknown_k)": ("#7f7f7f", "x", "-."),
        }
        panels = [
            (0.20, "ari_all", "A. Non-Cyclic Shifts (20% Background, ARI_all)"),
            (0.0, "ari_strict", "B. Non-Cyclic Shifts (Clean No-Bg, ARI_strict)"),
        ]
        for ax, (bg_f, metric_col, title) in zip(axes, panels):
            sub = df_sh[df_sh["bg_fraction_target"] == bg_f]
            for m_lbl, (color, marker, ls) in palette.items():
                msub = sub[sub["method_label"] == m_lbl]
                if msub.empty:
                    continue
                xs, meds, q25s, q75s = [], [], [], []
                for j_val in SHIFT_JITTERS:
                    vals = msub[msub["jitter_max"] == j_val][metric_col].dropna().tolist()
                    if vals:
                        med, q25, q75 = _median_iqr(vals)
                        xs.append(j_val)
                        meds.append(med)
                        q25s.append(q25)
                        q75s.append(q75)
                ax.plot(xs, meds, label=m_lbl, color=color, marker=marker, linestyle=ls, linewidth=2.0)
                ax.fill_between(xs, q25s, q75s, color=color, alpha=0.14)
            ax.set_xticks(list(SHIFT_JITTERS))
            ax.set_xlabel("Max Non-Cyclic Shift J (samples)")
            ax.set_title(title)
            ax.set_ylim(-0.02, 1.05)
        axes[0].set_ylabel("Score (median ± IQR)")
        axes[1].legend(loc="lower left", fontsize=8.0, ncol=1)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "stress2_noncyclic_shifts.png", dpi=180)
        plt.close(fig)

    # --- Figure 3: Distractor channel degradation curve ---
    df_dis = df[(df["stress_test"] == "distractor_curve") & (df["status"] == "ok")]
    if not df_dis.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
        palette = {
            "distlagfuse_plscan_dist": ("#1f77b4", "o", "-"),
            "distlagfuse_plscan_size": ("#2ca02c", "s", "-"),
            "distlabellagfuse_plscan_dist": ("#9467bd", "^", "--"),
            "snf_cluster": ("#ff7f0e", "D", "-."),
            "catch22_plscan": ("#d62728", "v", ":"),
        }
        for ax, d_val in zip(axes, DISTRACTOR_DS):
            sub = df_dis[df_dis["n_channels"] == d_val]
            for m_lbl, (color, marker, ls) in palette.items():
                msub = sub[sub["method_label"] == m_lbl]
                if msub.empty:
                    continue
                xs, meds, q25s, q75s = [], [], [], []
                for frac in sorted(COHERENT_FRACTIONS):
                    vals = msub[msub["coherent_frac"] == frac]["ari_all"].dropna().tolist()
                    if vals:
                        med, q25, q75 = _median_iqr(vals)
                        xs.append(frac * 100.0)
                        meds.append(med)
                        q25s.append(q25)
                        q75s.append(q75)
                ax.plot(xs, meds, label=m_lbl, color=color, marker=marker, linestyle=ls, linewidth=2.0)
                ax.fill_between(xs, q25s, q75s, color=color, alpha=0.14)
            ax.set_xticks([f * 100.0 for f in sorted(COHERENT_FRACTIONS)])
            ax.set_xlabel("Coherent Signal Channels (%)")
            ax.set_title(f"Distractor Degradation (D = {d_val}, 20 classes + 160 bg)")
            ax.set_ylim(-0.02, 1.05)
        axes[0].set_ylabel("ARI_all (median ± IQR)")
        axes[1].legend(loc="upper left", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "stress3_distractor_degradation.png", dpi=180)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run DistFuse Phase 2.2 stress tests")
    parser.add_argument("--outer-workers", type=int, default=4)
    parser.add_argument("--timeout-sec", type=float, default=600.0)
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    tasks, meta_by_key = build_tasks()
    print(f"Prepared {len(tasks)} stress-test runs across {len(SYNTH_DEV_SEEDS)} dev seeds (outer_workers={args.outer_workers}).")

    runner = BenchmarkRunner(
        benchmark_id="stress_imbalance_and_shifts",
        split="dev",
        cache_dir=CACHE_DIR,
        timeout_sec=args.timeout_sec,
        outer_workers=args.outer_workers,
    )
    records = runner.run_many(tasks)
    json_path, csv_path = runner.save_artifacts(RESULTS_DIR, records)
    extras = analyze_and_save_extras(records, meta_by_key)
    make_figures(records, meta_by_key, extras["recovery_rows"])

    n_ok = sum(1 for r in records if r["status"] == "ok")
    n_fail = len(records) - n_ok
    print(f"Completed: {n_ok}/{len(records)} ok, {n_fail} non-ok.")
    print(f"Saved: {json_path}, {csv_path}, and figures in {FIGURES_DIR}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
