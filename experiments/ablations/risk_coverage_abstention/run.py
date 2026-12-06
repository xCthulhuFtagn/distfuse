"""Risk-coverage curves, baseline abstention comparison, and 3-valued source decomposition (Task 2.5).

Evaluates:
1. DistLagFuse(min_cluster_size="auto", min_samples="auto", persistence_measure="distance")
   sweeping `conf` in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95].
2. DistLabelLagFuse(min_cluster_size="auto", min_samples="auto", persistence_measure="distance")
   sweeping `reject` in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0].
3. Baseline selective abstention:
   - kmeans_znorm (unknown_k) abstaining bottom quantiles [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
   - catch22_hdbscan (noise_mode="background") abstaining by probabilities_ < tau for
     tau in [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99].
4. Diagnostic decomposition of -1 (background) vs -2 (abstain) via `est.source_` and
   direct comparison of 3-valued (k/-1/-2) vs collapsed 2-valued outputs.

Strictly uses SYNTH_DEV_SEEDS and 4 Public UEA datasets + 30% OOD background.
Never touches holdout3 datasets or seeds.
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import distfuse
from benchmarks.common.background import inject_background, load_ood_donor
from benchmarks.common.baselines_density import run_method as run_density_baseline
from benchmarks.common.baselines_ts import abstain_by_confidence, run_method as run_ts_baseline
from benchmarks.common.datasets import (
    INJECTION_SEEDS_PUBLIC,
    SYNTH_DEV_SEEDS,
    load_uea,
)
from distfuse.datasets import synthetic as syn
from distfuse.distances import DistanceMatrices
from distfuse.metrics import evaluate as distfuse_evaluate
from distfuse.metrics import pair_f1 as distfuse_pair_f1

EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = EXP_DIR / "cache"

CONF_GRID: tuple[float, ...] = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
REJECT_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
KMEANS_QUANTILES: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
HDBSCAN_PROBS: tuple[float, ...] = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)

UEA_SUBSET: tuple[str, ...] = (
    "BasicMotions",
    "Libras",
    "Handwriting",
    "ArticularyWordRecognition",
)
IMBALANCE_SIZES: tuple[int, ...] = (10, 12, 16, 22, 30, 42, 60, 90, 135, 200)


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


def load_dataset_pair(suite: str, dataset_id: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Load or generate a single (suite, dataset_id, seed) panel."""
    if suite == "synthetic":
        if dataset_id == "HIST-1D":
            return syn.make_hist(1, seed)
        if dataset_id == "scaling_2_shared":
            return syn.make_scaling(2, "shared", seed, 40)
        if dataset_id == "scaling_8_shared":
            return syn.make_scaling(8, "shared", seed, 40)
        if dataset_id == "imbalance_20_1":
            return make_imbalance_dataset(seed)
        raise ValueError(f"Unknown synthetic dataset_id={dataset_id!r}")
    if suite == "uea_bg":
        bundle = load_uea(dataset_id, allow_holdout3=False)
        donor_X = load_ood_donor(dataset_id, allow_holdout3=False)
        X_mix, y_mix, _ = inject_background(
            bundle.X,
            bundle.y,
            bg_type="ood",
            bg_fraction=0.30,
            seed=seed,
            donor_X=donor_X,
        )
        return X_mix, y_mix
    raise ValueError(f"Unknown suite={suite!r}")


def _clean_float(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if np.isfinite(f) else None


def compute_selective_metrics(y: np.ndarray, labels: np.ndarray, runtime_sec: float = 0.0) -> dict[str, Any]:
    """Compute PROTOCOL.md metrics plus assigned-only selective metrics."""
    ev = distfuse_evaluate(y, labels)
    sig_assigned = (y >= 0) & (labels >= 0)
    if int(sig_assigned.sum()) >= 2:
        ari_sig_assigned = float(adjusted_rand_score(y[sig_assigned], labels[sig_assigned]))
    else:
        ari_sig_assigned = None

    assigned_mask = labels >= 0
    if int(assigned_mask.sum()) >= 2 and int((y[assigned_mask] >= 0).sum()) >= 2:
        pf1_assigned = float(distfuse_pair_f1(y[assigned_mask], labels[assigned_mask]))
    else:
        pf1_assigned = 0.0

    return {
        "ari_signal_assigned": _clean_float(ari_sig_assigned),
        "pair_f1_assigned": _clean_float(pf1_assigned),
        "ari_all": _clean_float(ev.get("ari_all")),
        "ari_strict": _clean_float(ev.get("ari_strict")),
        "ari_signal": _clean_float(ev.get("ari_signal")),
        "pair_f1": _clean_float(ev.get("pair_f1")),
        "coverage": _clean_float(ev.get("coverage")),
        "background_f1": _clean_float(ev.get("background_f1")),
        "background_leak": _clean_float(ev.get("background_leak")),
        "abstain_share": _clean_float(ev.get("abstain_share")),
        "background_share": _clean_float(ev.get("background_share")),
        "n_clusters": int(ev.get("n_clusters", 0)),
        "runtime_sec": float(runtime_sec),
    }


def assign_abstain_to_nearest(dist_matrix: np.ndarray, labels: np.ndarray, k: int = 15) -> np.ndarray:
    """Force -2 (abstain) objects into nearest assigned cluster k>=0, keeping -1 (background) as -1."""
    out = np.asarray(labels, dtype=np.int64).copy()
    assigned = np.flatnonzero(out >= 0)
    abstain_idx = np.flatnonzero(out == -2)
    if len(assigned) == 0 or len(abstain_idx) == 0:
        return out
    k_eff = min(k, len(assigned))
    for start in range(0, len(abstain_idx), 256):
        rows = abstain_idx[start : start + 256]
        block = np.asarray(dist_matrix[rows], dtype=np.float64)[:, assigned]
        nearest = np.argpartition(block, k_eff - 1, axis=1)[:, :k_eff]
        for row, votes in zip(rows, out[assigned][nearest]):
            vals, cnts = np.unique(votes, return_counts=True)
            out[row] = vals[cnts.argmax()]
    return out


def source_breakdown(y: np.ndarray, labels: np.ndarray, source: np.ndarray) -> dict[str, dict[str, int]]:
    """Count source_ codes overall and split by true signal (y>=0) vs background (y<0)."""
    src_arr = np.asarray(source, dtype=object)
    codes = sorted({str(c) for c in np.unique(src_arr) if str(c) != ""})
    out: dict[str, dict[str, int]] = {}
    sig_mask = y >= 0
    bg_mask = y < 0
    for code in codes:
        m = src_arr == code
        out[code] = {
            "total": int(m.sum()),
            "true_signal": int((m & sig_mask).sum()),
            "true_background": int((m & bg_mask).sum()),
            "n_label_bg": int((m & (labels == -1)).sum()),
            "n_label_abstain": int((m & (labels == -2)).sum()),
        }
    out["_assigned"] = {
        "total": int((labels >= 0).sum()),
        "true_signal": int(((labels >= 0) & sig_mask).sum()),
        "true_background": int(((labels >= 0) & bg_mask).sum()),
        "n_label_bg": 0,
        "n_label_abstain": 0,
    }
    return out


def run_single_pair(task: tuple[str, str, int]) -> dict[str, Any]:
    """Run all sweeps, baselines, and 3v2 / source diagnostics for one (suite, dataset_id, seed)."""
    suite, dataset_id, seed = task
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{suite}__{dataset_id}__{seed}.json"
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    with threadpool_limits(limits=1):
        X, y = load_dataset_pair(suite, dataset_id, seed)
        n_total, length, n_channels = X.shape
        n_sig = int((y >= 0).sum())
        n_bg = int((y < 0).sum())

        sweep_rows: list[dict[str, Any]] = []
        three_vs_two_rows: list[dict[str, Any]] = []
        source_rows: list[dict[str, Any]] = []

        t_mat0 = time.perf_counter()
        with DistanceMatrices(fused=True, views=True, blas_threads=1).transform(X) as distances:
            t_mat = time.perf_counter() - t_mat0

            # 1. DistLagFuse conf sweep
            for conf in CONF_GRID:
                t0 = time.perf_counter()
                est = distfuse.DistLagFuse(
                    distance="precomputed",
                    min_cluster_size="auto",
                    min_samples="auto",
                    persistence_measure="distance",
                    background_rule="LR",
                    conf=conf,
                    noise="background",
                    blas_threads=1,
                )
                labels = est.fit_predict(distances)
                dt = (time.perf_counter() - t0) + (t_mat if conf == CONF_GRID[0] else 0.0)
                m = compute_selective_metrics(y, labels, runtime_sec=dt)
                sweep_rows.append(
                    {
                        "suite": suite,
                        "dataset_id": dataset_id,
                        "seed": seed,
                        "n_total": n_total,
                        "n_sig": n_sig,
                        "n_bg": n_bg,
                        "method_id": "distlagfuse",
                        "param_name": "conf",
                        "param_value": float(conf),
                        **m,
                    }
                )
                if abs(conf - 0.8) < 1e-9:
                    # 3-valued vs collapsed 2-valued comparison
                    lbl_3 = labels
                    lbl_2_merge = np.where(lbl_3 == -2, -1, lbl_3)
                    lbl_2_assign = assign_abstain_to_nearest(distances.fused, lbl_3, k=15)
                    for variant, lbl_v in (
                        ("3valued", lbl_3),
                        ("2valued_merge_bg", lbl_2_merge),
                        ("2valued_assign_abstain", lbl_2_assign),
                    ):
                        mv = compute_selective_metrics(y, lbl_v, runtime_sec=dt)
                        three_vs_two_rows.append(
                            {
                                "suite": suite,
                                "dataset_id": dataset_id,
                                "seed": seed,
                                "method_id": "distlagfuse",
                                "variant": variant,
                                **mv,
                            }
                        )
                    sb = source_breakdown(y, lbl_3, est.source_)
                    for code, counts in sb.items():
                        source_rows.append(
                            {
                                "suite": suite,
                                "dataset_id": dataset_id,
                                "seed": seed,
                                "method_id": "distlagfuse",
                                "n_total": n_total,
                                "n_sig": n_sig,
                                "n_bg": n_bg,
                                "source_code": code,
                                **counts,
                            }
                        )

            # 2. DistLabelLagFuse reject sweep
            for reject in REJECT_GRID:
                t0 = time.perf_counter()
                est = distfuse.DistLabelLagFuse(
                    distance="precomputed",
                    min_cluster_size="auto",
                    min_samples="auto",
                    persistence_measure="distance",
                    min_support=5,
                    reject=reject,
                    conf=0.8,
                    noise="background",
                    blas_threads=1,
                )
                labels = est.fit_predict(distances)
                dt = time.perf_counter() - t0
                m = compute_selective_metrics(y, labels, runtime_sec=dt)
                sweep_rows.append(
                    {
                        "suite": suite,
                        "dataset_id": dataset_id,
                        "seed": seed,
                        "n_total": n_total,
                        "n_sig": n_sig,
                        "n_bg": n_bg,
                        "method_id": "distlabellagfuse",
                        "param_name": "reject",
                        "param_value": float(reject),
                        **m,
                    }
                )
                if abs(reject - 1.0) < 1e-9:
                    lbl_3 = labels
                    lbl_2_merge = np.where(lbl_3 == -2, -1, lbl_3)
                    lbl_2_assign = assign_abstain_to_nearest(distances.fused, lbl_3, k=15)
                    for variant, lbl_v in (
                        ("3valued", lbl_3),
                        ("2valued_merge_bg", lbl_2_merge),
                        ("2valued_assign_abstain", lbl_2_assign),
                    ):
                        mv = compute_selective_metrics(y, lbl_v, runtime_sec=dt)
                        three_vs_two_rows.append(
                            {
                                "suite": suite,
                                "dataset_id": dataset_id,
                                "seed": seed,
                                "method_id": "distlabellagfuse",
                                "variant": variant,
                                **mv,
                            }
                        )
                    sb = source_breakdown(y, lbl_3, est.source_)
                    for code, counts in sb.items():
                        source_rows.append(
                            {
                                "suite": suite,
                                "dataset_id": dataset_id,
                                "seed": seed,
                                "method_id": "distlabellagfuse",
                                "n_total": n_total,
                                "n_sig": n_sig,
                                "n_bg": n_bg,
                                "source_code": code,
                                **counts,
                            }
                        )

        # 3. kmeans_znorm (unknown_k) quantile abstention
        res_km = run_ts_baseline("kmeans_znorm", X, k=None, seed=seed, abstain_quantile=None)
        km_scores = res_km.meta["confidence_scores"]
        for q in KMEANS_QUANTILES:
            lbl_q = abstain_by_confidence(res_km.labels, km_scores, q)
            m = compute_selective_metrics(y, lbl_q, runtime_sec=res_km.runtime_sec)
            sweep_rows.append(
                {
                    "suite": suite,
                    "dataset_id": dataset_id,
                    "seed": seed,
                    "n_total": n_total,
                    "n_sig": n_sig,
                    "n_bg": n_bg,
                    "method_id": "kmeans_znorm",
                    "param_name": "abstain_quantile",
                    "param_value": float(q),
                    **m,
                }
            )

        # 4. catch22_hdbscan (background) probability threshold abstention
        res_c22 = run_density_baseline("catch22_hdbscan", X, noise_mode="background", seed=seed)
        c22_probs = res_c22.meta["confidence_scores"]
        for tau in HDBSCAN_PROBS:
            lbl_tau = np.where((res_c22.labels >= 0) & (c22_probs < tau), -2, res_c22.labels)
            m = compute_selective_metrics(y, lbl_tau, runtime_sec=res_c22.runtime_sec)
            sweep_rows.append(
                {
                    "suite": suite,
                    "dataset_id": dataset_id,
                    "seed": seed,
                    "n_total": n_total,
                    "n_sig": n_sig,
                    "n_bg": n_bg,
                    "method_id": "catch22_hdbscan",
                    "param_name": "prob_threshold",
                    "param_value": float(tau),
                    **m,
                }
            )

    payload = {
        "suite": suite,
        "dataset_id": dataset_id,
        "seed": seed,
        "sweep_rows": sweep_rows,
        "three_vs_two_rows": three_vs_two_rows,
        "source_rows": source_rows,
    }
    tmp_path = cache_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, allow_nan=False)
    tmp_path.replace(cache_path)
    return payload


def _curve_aurc(cov: np.ndarray, risk: np.ndarray) -> tuple[float | None, float | None, float, float]:
    """Compute (aurc_raw, aurc_norm, cov_min, cov_max) on sorted valid (coverage, risk) points."""
    valid = np.isfinite(cov) & np.isfinite(risk)
    if not valid.any():
        return None, None, 0.0, 0.0
    c = cov[valid]
    r = risk[valid]
    order = np.argsort(c)
    c_sorted = c[order]
    r_sorted = r[order]
    # Deduplicate identical coverage values by averaging risk
    uniq_c, inv = np.unique(c_sorted, return_inverse=True)
    mean_r = np.array([r_sorted[inv == i].mean() for i in range(len(uniq_c))], dtype=np.float64)
    c_min, c_max = float(uniq_c[0]), float(uniq_c[-1])
    if len(uniq_c) == 1 or c_max <= c_min + 1e-12:
        val = float(mean_r[0])
        return 0.0, val, c_min, c_max
    area = float(np.trapezoid(mean_r, uniq_c))
    norm = float(area / (c_max - c_min))
    return area, norm, c_min, c_max


def compute_aurc_table(sweep_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(suite, dataset_id, method_id) AURC across seeds (median & IQR)."""
    per_seed_rows: list[dict[str, Any]] = []
    for (suite, dataset_id, seed, method_id), grp in sweep_df.groupby(
        ["suite", "dataset_id", "seed", "method_id"], sort=False
    ):
        cov = grp["coverage"].to_numpy(dtype=np.float64)
        ari_sa = grp["ari_signal_assigned"].to_numpy(dtype=np.float64)
        pf1_a = grp["pair_f1_assigned"].to_numpy(dtype=np.float64)
        risk_ari = 1.0 - ari_sa
        risk_pf1 = 1.0 - pf1_a
        aurc_ari_raw, aurc_ari_norm, c_min, c_max = _curve_aurc(cov, risk_ari)
        aurc_pf1_raw, aurc_pf1_norm, _, _ = _curve_aurc(cov, risk_pf1)
        per_seed_rows.append(
            {
                "suite": suite,
                "dataset_id": dataset_id,
                "seed": int(seed),
                "method_id": method_id,
                "aurc_ari_raw": aurc_ari_raw,
                "aurc_ari_norm": aurc_ari_norm,
                "aurc_pf1_raw": aurc_pf1_raw,
                "aurc_pf1_norm": aurc_pf1_norm,
                "cov_min": c_min,
                "cov_max": c_max,
            }
        )
    ps_df = pd.DataFrame(per_seed_rows)
    agg_rows: list[dict[str, Any]] = []
    for (suite, dataset_id, method_id), grp in ps_df.groupby(
        ["suite", "dataset_id", "method_id"], sort=False
    ):
        row: dict[str, Any] = {
            "suite": suite,
            "dataset_id": dataset_id,
            "method_id": method_id,
            "n_seeds": int(len(grp)),
        }
        for col in ("aurc_ari_norm", "aurc_ari_raw", "aurc_pf1_norm", "aurc_pf1_raw", "cov_min", "cov_max"):
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            if len(vals):
                row[f"{col}_median"] = float(np.median(vals))
                row[f"{col}_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            else:
                row[f"{col}_median"] = None
                row[f"{col}_iqr"] = None
        agg_rows.append(row)
    return pd.DataFrame(agg_rows)


def _plot_risk_coverage(
    sweep_df: pd.DataFrame,
    aurc_df: pd.DataFrame,
    suite: str,
    title: str,
    out_path: Path,
) -> None:
    sub = sweep_df[sweep_df["suite"] == suite]
    datasets = list(dict.fromkeys(sub["dataset_id"].tolist()))
    methods = ["distlagfuse", "distlabellagfuse", "kmeans_znorm", "catch22_hdbscan"]
    labels_map = {
        "distlagfuse": "DistLagFuse (conf)",
        "distlabellagfuse": "DistLabelLagFuse (reject)",
        "kmeans_znorm": "kmeans_znorm (quantile)",
        "catch22_hdbscan": "catch22+HDBSCAN (prob)",
    }
    colors = {
        "distlagfuse": "#1f77b4",
        "distlabellagfuse": "#2ca02c",
        "kmeans_znorm": "#ff7f0e",
        "catch22_hdbscan": "#d62728",
    }
    markers = {
        "distlagfuse": "o",
        "distlabellagfuse": "s",
        "kmeans_znorm": "^",
        "catch22_hdbscan": "D",
    }

    fig, axes = plt.subplots(2, len(datasets), figsize=(4.2 * len(datasets), 7.4), sharex="col", sharey="row")
    if len(datasets) == 1:
        axes = axes[:, np.newaxis]

    for col_idx, ds in enumerate(datasets):
        ds_sub = sub[sub["dataset_id"] == ds]
        for row_idx, (metric_col, risk_label) in enumerate(
            [
                ("ari_signal_assigned", "Risk (1 - ARI_signal_assigned)"),
                ("pair_f1_assigned", "Risk (1 - Pair-F1_assigned)"),
            ]
        ):
            ax = axes[row_idx, col_idx]
            for mid in methods:
                m_sub = ds_sub[ds_sub["method_id"] == mid]
                if m_sub.empty:
                    continue
                curve = (
                    m_sub.groupby("param_value", as_index=False)
                    .agg(cov=("coverage", "median"), val=(metric_col, "median"))
                    .dropna(subset=["cov", "val"])
                    .sort_values("cov")
                )
                if curve.empty:
                    continue
                risk = 1.0 - curve["val"].to_numpy(dtype=np.float64)
                cov = curve["cov"].to_numpy(dtype=np.float64)
                aurc_row = aurc_df[
                    (aurc_df["suite"] == suite)
                    & (aurc_df["dataset_id"] == ds)
                    & (aurc_df["method_id"] == mid)
                ]
                aurc_col = "aurc_ari_norm_median" if row_idx == 0 else "aurc_pf1_norm_median"
                aurc_val = aurc_row[aurc_col].iloc[0] if not aurc_row.empty else None
                lbl = labels_map[mid]
                if aurc_val is not None and np.isfinite(aurc_val):
                    lbl = f"{lbl} [AURC={aurc_val:.3f}]"
                ax.plot(
                    cov,
                    risk,
                    marker=markers[mid],
                    color=colors[mid],
                    linewidth=1.8,
                    markersize=5,
                    label=lbl,
                )
            if row_idx == 0:
                ax.set_title(ds, fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(risk_label, fontsize=10)
            if row_idx == 1:
                ax.set_xlabel("Coverage", fontsize=10)
            ax.set_xlim(-0.02, 1.04)
            ax.set_ylim(-0.02, 1.04)
            ax.grid(True, alpha=0.3, linestyle="--")
            ax.legend(fontsize=7.5, loc="upper left", framealpha=0.88)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_three_vs_two(tv2_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    variants = ["3valued", "2valued_merge_bg", "2valued_assign_abstain"]
    var_labels = {
        "3valued": "3-valued (k / -1 / -2)",
        "2valued_merge_bg": "2-valued (merge -2 -> -1)",
        "2valued_assign_abstain": "2-valued (assign -2 -> k)",
    }
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    metrics = [
        ("background_f1", "Background F1"),
        ("ari_signal_assigned", "ARI (assigned signals)"),
        ("ari_all", "ARI_all"),
        ("background_leak", "Background Leak (lower=better)"),
    ]
    groups = [("synthetic", "distlagfuse"), ("synthetic", "distlabellagfuse"), ("uea_bg", "distlagfuse"), ("uea_bg", "distlabellagfuse")]
    group_labels = ["Synth\nDistLagFuse", "Synth\nDistLabelLagFuse", "UEA+bg\nDistLagFuse", "UEA+bg\nDistLabelLagFuse"]

    x = np.arange(len(groups))
    width = 0.25
    for ax, (m_col, m_title) in zip(axes.ravel(), metrics):
        for i, var in enumerate(variants):
            vals = []
            for suite, mid in groups:
                sub = tv2_df[(tv2_df["suite"] == suite) & (tv2_df["method_id"] == mid) & (tv2_df["variant"] == var)]
                vals.append(float(sub[m_col].median()) if not sub.empty else 0.0)
            ax.bar(x + (i - 1) * width, vals, width, label=var_labels[var], color=colors[i], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(group_labels, fontsize=9)
        ax.set_title(m_title, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        if ax is axes[0, 0]:
            ax.legend(fontsize=8.5, loc="best")

    fig.suptitle("3-Valued Output (k / -1 / -2) vs Collapsed 2-Valued Baselines (Median across Datasets & Seeds)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_source_decomposition(src_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, mid, title in [
        (axes[0], "distlagfuse", "DistLagFuse (conf=0.8) source_"),
        (axes[1], "distlabellagfuse", "DistLabelLagFuse (reject=1.0) source_"),
    ]:
        sub = src_df[(src_df["method_id"] == mid) & (src_df["source_code"] != "_assigned")]
        if sub.empty:
            continue
        codes = ["S1", "N1", "S3", "N2"] if mid == "distlagfuse" else ["C1", "CX"]
        code_colors = {
            "S1": "#1f77b4",
            "N1": "#6baed6",
            "S3": "#ff7f0e",
            "N2": "#fdae6b",
            "C1": "#2ca02c",
            "CX": "#d62728",
        }
        suites = ["synthetic", "uea_bg"]
        categories = []
        for s in suites:
            categories.append((s, "true_signal", f"{s}\nTrue Signal"))
            categories.append((s, "true_background", f"{s}\nTrue Bg"))

        x = np.arange(len(categories))
        bottoms = np.zeros(len(categories))
        for code in codes:
            heights = []
            for s, col_key, _ in categories:
                s_sub = sub[(sub["suite"] == s) & (sub["source_code"] == code)]
                if s_sub.empty:
                    heights.append(0.0)
                else:
                    denom_col = "n_sig" if col_key == "true_signal" else "n_bg"
                    fracs = s_sub[col_key].to_numpy(dtype=np.float64) / np.maximum(s_sub[denom_col].to_numpy(dtype=np.float64), 1.0)
                    heights.append(float(np.mean(fracs)))
            h_arr = np.array(heights)
            ax.bar(x, h_arr, bottom=bottoms, width=0.55, label=code, color=code_colors.get(code, "#7f7f7f"))
            bottoms += h_arr
        ax.set_xticks(x)
        ax.set_xticklabels([c[2] for c in categories], fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        ax.legend(title="source_", fontsize=8.5)
    axes[0].set_ylabel("Mean fraction of true group", fontsize=10)
    fig.suptitle("Diagnostic Decomposition of -1 (S1/N1/C1) and -2 (S3/N2/CX) by True Class", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 2.5 risk-coverage & abstention study.")
    parser.add_argument("--workers", type=int, default=4, help="Outer ProcessPoolExecutor workers.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str, int]] = []
    for ds in ("HIST-1D", "scaling_2_shared", "scaling_8_shared", "imbalance_20_1"):
        for seed in SYNTH_DEV_SEEDS:
            tasks.append(("synthetic", ds, int(seed)))
    for ds in UEA_SUBSET:
        for seed in INJECTION_SEEDS_PUBLIC:
            tasks.append(("uea_bg", ds, int(seed)))

    t_start = time.perf_counter()
    all_sweep: list[dict[str, Any]] = []
    all_tv2: list[dict[str, Any]] = []
    all_src: list[dict[str, Any]] = []

    if args.workers <= 1:
        for t in tasks:
            res = run_single_pair(t)
            all_sweep.extend(res["sweep_rows"])
            all_tv2.extend(res["three_vs_two_rows"])
            all_src.extend(res["source_rows"])
            print(f"[done] {t[0]}/{t[1]} seed={t[2]}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_single_pair, t): t for t in tasks}
            for fut in as_completed(futs):
                t = futs[fut]
                res = fut.result()
                all_sweep.extend(res["sweep_rows"])
                all_tv2.extend(res["three_vs_two_rows"])
                all_src.extend(res["source_rows"])
                print(f"[done] {t[0]}/{t[1]} seed={t[2]}", flush=True)

    elapsed = time.perf_counter() - t_start
    sweep_df = pd.DataFrame(all_sweep)
    tv2_df = pd.DataFrame(all_tv2)
    src_df = pd.DataFrame(all_src)
    aurc_df = compute_aurc_table(sweep_df)

    # Save CSVs
    sweep_df.to_csv(RESULTS_DIR / "summary.csv", index=False)
    aurc_df.to_csv(RESULTS_DIR / "aurc_summary.csv", index=False)
    tv2_df.to_csv(RESULTS_DIR / "three_vs_two.csv", index=False)
    src_df.to_csv(RESULTS_DIR / "source_decomposition.csv", index=False)

    # Suite-level summaries for metrics.json
    suite_aurc = (
        aurc_df.groupby(["suite", "method_id"], as_index=False)
        .agg(
            aurc_ari_norm_median=("aurc_ari_norm_median", "median"),
            aurc_pf1_norm_median=("aurc_pf1_norm_median", "median"),
            cov_min_median=("cov_min_median", "median"),
            cov_max_median=("cov_max_median", "median"),
        )
        .to_dict(orient="records")
    )
    suite_tv2 = (
        tv2_df.groupby(["suite", "method_id", "variant"], as_index=False)
        .agg(
            background_f1_median=("background_f1", "median"),
            ari_signal_assigned_median=("ari_signal_assigned", "median"),
            ari_all_median=("ari_all", "median"),
            background_leak_median=("background_leak", "median"),
            coverage_median=("coverage", "median"),
        )
        .to_dict(orient="records")
    )

    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT, text=True).strip()
    except Exception:
        git_commit = "unknown"

    metrics_payload = {
        "schema_version": "1.0",
        "experiment_id": "risk_coverage_abstention",
        "distfuse_version": getattr(distfuse, "__version__", "0.4.1"),
        "git_commit": git_commit,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "blas_threads": 1,
            "outer_workers": args.workers,
            "total_wall_sec": round(elapsed, 2),
        },
        "n_dataset_seed_pairs": len(tasks),
        "n_sweep_rows": len(sweep_df),
        "suite_aurc_summary": suite_aurc,
        "suite_three_vs_two_summary": suite_tv2,
        "aurc_by_dataset": aurc_df.to_dict(orient="records"),
    }
    with (RESULTS_DIR / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2, allow_nan=False)

    # Figures
    _plot_risk_coverage(
        sweep_df,
        aurc_df,
        "synthetic",
        "Risk-Coverage Curves on Synthetic Benchmarks with Background (Median across 5 seeds)",
        FIGURES_DIR / "risk_coverage_synthetic.png",
    )
    _plot_risk_coverage(
        sweep_df,
        aurc_df,
        "uea_bg",
        "Risk-Coverage Curves on Public UEA + 30% OOD Background (Median across 3 seeds)",
        FIGURES_DIR / "risk_coverage_uea.png",
    )
    _plot_three_vs_two(tv2_df, FIGURES_DIR / "three_vs_two_valued.png")
    _plot_source_decomposition(src_df, FIGURES_DIR / "source_decomposition.png")

    print(f"Completed {len(tasks)} dataset-seed pairs in {elapsed:.1f}s. Artifacts saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
