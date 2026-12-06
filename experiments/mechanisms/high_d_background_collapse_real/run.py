"""High-D Background Collapse: Analytical, Synthetic & Real Multivariate Verification.

Implements Phase 3.4 of ``docs/arxiv-v1-plan.md``:
1. Analytical + Synthetic Mechanism Verification (SYNTH_DEV_SEEDS = 202611001..202611005,
   ``make_scaling(D, "shared", seed, 40)`` for D in {1, 2, 4, 8, 16, 32}):
   - Pairwise distance std compression ``std(D_fused)`` vs ``1 / sqrt(D)`` theoretical curve;
   - Background-to-background vs signal-to-signal distance gap;
   - Empirical per-channel noise unanimity ``prod(p_c)`` vs actual L-rule recall
     (both with ``models.py:193`` ``min_ms`` and unscaled ``min_ms=None``);
   - Spurious pure-background cluster rate (``>= 80%`` bg) vs mixed-in-signal bg rate.
2. Real Multivariate Verification (Public UEA across D = 2..64 + BDG2 multi-meter D = 2
   with 30% OOD / IAAFT / S&P 500 background, INJECTION_SEEDS_PUBLIC = [101, 202, 303]):
   - Evaluates 8 methods:
     * ``distlagfuse_plscan_dist_lr`` (frozen default with ``models.py:193`` ``min_ms``)
     * ``distlagfuse_plscan_dist_lr_unscaled_ms`` (``min_ms=None`` in per-view PLSCAN)
     * ``distlagfuse_plscan_dist_nobg`` (``background_rule=None``)
     * ``distlabellagfuse_plscan_dist`` (per-channel label tuple consensus)
     * ``catch22_hdbscan``, ``catch22_plscan``, ``scattering_plscan``, ``snf_cluster``
3. Mitigation Trade-off Analysis:
   - Quantifies how ``min_ms`` and ``DistLabelLagFuse`` suppress spurious high-D
     background clusters and measures the ``coverage`` vs ``background_f1`` / ``ari_all`` trade-off.

NEVER touches ``holdout3``. Enforces single-threaded BLAS/OpenMP/Numba = 1.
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
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import distfuse
from distfuse.cluster._stage1 import dense_hdbscan
from distfuse.cluster._stage1_auto import select_plscan
from distfuse.datasets import synthetic as syn
from distfuse.distances import DistanceMatrices
from benchmarks.common.background import inject_background, load_ood_donor
from benchmarks.common.datasets import (
    INJECTION_SEEDS_PUBLIC,
    SYNTH_DEV_SEEDS,
    load_bdg2,
    load_sp500,
    load_uea,
)
from benchmarks.common.runner import (
    make_cache_key,
    run_single_isolated,
    write_metrics_json,
    write_summary_csv,
)

EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = EXP_DIR / "cache"
LABELS_DIR = CACHE_DIR / "labels"

SYNTH_DS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
UEA_LADDER: tuple[str, ...] = (
    "Libras",                     # D=2
    "Handwriting",                # D=3
    "BasicMotions",               # D=6
    "SelfRegulationSCP2",         # D=7
    "ArticularyWordRecognition",  # D=9
    "NATOPS",                     # D=24
    "MotorImagery",               # D=64
)
BG_TYPES: tuple[str, ...] = ("ood", "iaaft")
BG_FRACTION: float = 0.30

SYNTH_METHODS: tuple[str, ...] = (
    "distlagfuse_plscan_dist_lr",
    "distlagfuse_plscan_dist_lr_unscaled_ms",
    "distlagfuse_plscan_dist_nobg",
    "distlabellagfuse_plscan_dist",
)

REAL_METHODS: tuple[str, ...] = (
    "distlagfuse_plscan_dist_lr",
    "distlagfuse_plscan_dist_lr_unscaled_ms",
    "distlagfuse_plscan_dist_nobg",
    "distlabellagfuse_plscan_dist",
    "catch22_hdbscan",
    "catch22_plscan",
    "scattering_plscan",
    "snf_cluster",
)

METHOD_LABELS: dict[str, str] = {
    "distlagfuse_plscan_dist_lr": "DistLagFuse (LR, min_ms)",
    "distlagfuse_plscan_dist_lr_unscaled_ms": "DistLagFuse (LR, min_ms=None)",
    "distlagfuse_plscan_dist_nobg": "DistLagFuse (no bg_rule)",
    "distlabellagfuse_plscan_dist": "DistLabelLagFuse",
    "catch22_hdbscan": "catch22 + HDBSCAN",
    "catch22_plscan": "catch22 + PLSCAN",
    "scattering_plscan": "Scattering + PLSCAN",
    "snf_cluster": "SNF + PLSCAN",
}


# ---------------------------------------------------------------------------
# Picklable DistFuse estimators (including unscaled min_ms=None ablation)
# ---------------------------------------------------------------------------


class DistLagFuseUnscaledViewMS(distfuse.DistLagFuse):
    """DistLagFuse variant with per-view PLSCAN ``min_ms=None`` (disables models.py:193)."""

    def _view_stage1(self, m, scratch, n_views=1):
        pl_mode = self._per_view_plscan_mode()
        if pl_mode is not None:
            pm = self.persistence_measure if pl_mode in ("auto", "plscan") else None
            info, labels = select_plscan(
                m,
                scratch,
                mode=pl_mode,
                method=self.stage1_method,
                min_ms=None,
                persistence_measure=pm,
            )
            self._view_plscan_info.append(info)
            return labels
        mcs, ms = self._background_thresholds()
        return dense_hdbscan(m, mcs, ms, scratch, self.stage1_method)


def run_distfuse_variant(
    X: np.ndarray,
    *,
    noise_mode: str = "background",
    variant: str = "distlagfuse_plscan_dist_lr",
    **kwargs: Any,
) -> np.ndarray:
    """Top-level picklable wrapper for DistFuse high-D collapse variants."""
    del kwargs
    noise = "assign" if noise_mode in ("assign", "none") else "background"
    v = str(variant)

    if v == "distlagfuse_plscan_dist_lr":
        est = distfuse.DistLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            background_rule="LR" if noise == "background" else None,
            noise=noise,
            blas_threads=1,
        )
    elif v == "distlagfuse_plscan_dist_lr_unscaled_ms":
        est = DistLagFuseUnscaledViewMS(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            background_rule="LR" if noise == "background" else None,
            noise=noise,
            blas_threads=1,
        )
    elif v == "distlagfuse_plscan_dist_nobg":
        est = distfuse.DistLagFuse(
            min_cluster_size="auto",
            min_samples="auto",
            persistence_measure="distance",
            background_rule=None,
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
    else:
        raise ValueError(f"Unknown DistFuse variant: {v!r}")

    return np.asarray(est.fit_predict(X), dtype=np.int64)


# ---------------------------------------------------------------------------
# Collapse diagnostics
# ---------------------------------------------------------------------------


def compute_collapse_diagnostics(
    y_true: np.ndarray,
    labels: np.ndarray,
    *,
    pure_bg_threshold: float = 0.80,
) -> dict[str, float | int]:
    """Decompose background leakage into pure-background clusters vs signal clusters."""
    y_arr = np.asarray(y_true, dtype=np.int64).ravel()
    lbl_arr = np.asarray(labels, dtype=np.int64).ravel()
    bg_mask = y_arr < 0
    n_bg = int(bg_mask.sum())

    if n_bg == 0:
        return {
            "bg_in_pure_bg_clusters": 0.0,
            "bg_in_signal_clusters": 0.0,
            "n_pure_bg_clusters": 0,
            "n_total_clusters": int(np.unique(lbl_arr[lbl_arr >= 0]).size),
            "bg_flagged_neg1": 0.0,
            "bg_abstained_neg2": 0.0,
        }

    cluster_ids = np.unique(lbl_arr[lbl_arr >= 0])
    bg_pure = 0
    bg_sig = 0
    n_pure_bg_clusters = 0

    for cid in cluster_ids:
        c_mask = lbl_arr == cid
        c_size = int(c_mask.sum())
        c_bg = int((c_mask & bg_mask).sum())
        if c_size > 0 and (c_bg / c_size) >= pure_bg_threshold:
            n_pure_bg_clusters += 1
            bg_pure += c_bg
        else:
            bg_sig += c_bg

    return {
        "bg_in_pure_bg_clusters": float(bg_pure / n_bg),
        "bg_in_signal_clusters": float(bg_sig / n_bg),
        "n_pure_bg_clusters": int(n_pure_bg_clusters),
        "n_total_clusters": int(len(cluster_ids)),
        "bg_flagged_neg1": float(np.mean(lbl_arr[bg_mask] == -1)),
        "bg_abstained_neg2": float(np.mean(lbl_arr[bg_mask] == -2)),
    }


# ---------------------------------------------------------------------------
# Part 1: Analytical + Synthetic Mechanism Verification
# ---------------------------------------------------------------------------


def _analyze_synth_mechanism_one(d_channels: int, seed: int) -> dict[str, Any]:
    """Compute distance compression, distance gaps, and per-channel unanimity for (D, seed)."""
    cache_file = CACHE_DIR / f"synth_mech_D{d_channels}_s{seed}.json"
    if cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    with threadpool_limits(limits=1):
        X, y = syn.make_scaling(d_channels, "shared", seed, 40)
        n = len(y)
        bg_mask = y < 0
        iu, ju = np.triu_indices(n, 1)

        with DistanceMatrices(fused=True, views=True, blas_threads=1).transform(X) as pd_dist:
            d_fused = np.asarray(pd_dist.fused, dtype=np.float64)
            fused_vals = d_fused[iu, ju]
            std_fused = float(np.std(fused_vals))
            ch_stds = [
                float(np.std(np.asarray(pd_dist.views[ch], dtype=np.float64)[iu, ju]))
                for ch in pd_dist.view_channels
            ]
            std_ch_mean = float(np.mean(ch_stds))

            # Pairwise distance subsets
            bg_i = bg_mask[iu]
            bg_j = bg_mask[ju]
            both_bg = bg_i & bg_j
            both_sig = (~bg_i) & (~bg_j)
            same_cls = both_sig & (y[iu] == y[ju])
            diff_cls = both_sig & (y[iu] != y[ju])
            bg_sig = bg_i ^ bg_j

            bg_bg_vals = fused_vals[both_bg]
            sig_within_vals = fused_vals[same_cls]
            sig_between_vals = fused_vals[diff_cls]
            bg_sig_vals = fused_vals[bg_sig]

            est_scaled = distfuse.DistLagFuse(
                distance="precomputed",
                min_cluster_size="auto",
                min_samples="auto",
                persistence_measure="distance",
                background_rule="LR",
                noise="background",
                blas_threads=1,
            ).fit(pd_dist)

            est_unscaled = DistLagFuseUnscaledViewMS(
                distance="precomputed",
                min_cluster_size="auto",
                min_samples="auto",
                persistence_measure="distance",
                background_rule="LR",
                noise="background",
                blas_threads=1,
            ).fit(pd_dist)

        s1_bg_in_cluster = float(np.mean(est_scaled.stage1_labels_[bg_mask] >= 0))

        # Per-channel noise recall p_c and unanimity prod(p_c) vs actual L-rule recall
        v_scaled = est_scaled.view_stage1_labels_[bg_mask] < 0
        p_c_scaled = np.mean(v_scaled, axis=0)
        prod_p_c_scaled = float(np.prod(p_c_scaled))
        actual_unanimous_scaled = float(np.mean(np.all(v_scaled, axis=1)))

        v_unscaled = est_unscaled.view_stage1_labels_[bg_mask] < 0
        p_c_unscaled = np.mean(v_unscaled, axis=0)
        prod_p_c_unscaled = float(np.prod(p_c_unscaled))
        actual_unanimous_unscaled = float(np.mean(np.all(v_unscaled, axis=1)))

    rec = {
        "D": int(d_channels),
        "seed": int(seed),
        "n_total": int(n),
        "n_bg": int(bg_mask.sum()),
        "std_fused": std_fused,
        "std_ch_mean": std_ch_mean,
        "bg_bg_mean": float(np.mean(bg_bg_vals)),
        "bg_bg_median": float(np.median(bg_bg_vals)),
        "bg_bg_std": float(np.std(bg_bg_vals)),
        "sig_within_mean": float(np.mean(sig_within_vals)),
        "sig_within_median": float(np.median(sig_within_vals)),
        "sig_between_mean": float(np.mean(sig_between_vals)),
        "sig_between_median": float(np.median(sig_between_vals)),
        "bg_sig_mean": float(np.mean(bg_sig_vals)),
        "bg_sig_median": float(np.median(bg_sig_vals)),
        "gap_bg_sig_minus_bg_bg_mean": float(np.mean(bg_sig_vals) - np.mean(bg_bg_vals)),
        "gap_bg_bg_minus_sig_within_mean": float(np.mean(bg_bg_vals) - np.mean(sig_within_vals)),
        "stage1_bg_in_cluster": s1_bg_in_cluster,
        "mean_p_c_scaled": float(np.mean(p_c_scaled)),
        "prod_p_c_scaled": prod_p_c_scaled,
        "actual_unanimous_recall_scaled": actual_unanimous_scaled,
        "mean_p_c_unscaled": float(np.mean(p_c_unscaled)),
        "prod_p_c_unscaled": prod_p_c_unscaled,
        "actual_unanimous_recall_unscaled": actual_unanimous_unscaled,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with cache_file.open("w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2)
    return rec


# ---------------------------------------------------------------------------
# Task Execution & Caching
# ---------------------------------------------------------------------------


def _execute_task(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one isolated benchmark task and attach collapse diagnostics."""
    extra_meta = dict(task.pop("extra_meta"))
    rec = run_single_isolated(**task)
    cache_key = make_cache_key(
        dataset_id=task["dataset_id"],
        bg_type=task["bg_type"],
        bg_fraction_target=task["bg_fraction_target"],
        scale_stress=task["scale_stress"],
        seed=task["seed"],
        method_id=task["method_id"],
        mode=task["mode"],
        noise_mode=task["noise_mode"],
    )
    diag = {
        "dataset_id": task["dataset_id"],
        "split": task["split"],
        "n_channels": int(extra_meta["D"]),
        "bg_type": task["bg_type"],
        "seed": int(task["seed"]),
        "method_id": task["method_id"],
        "status": rec["status"],
        **rec["metrics"],
    }
    if rec["status"] == "ok":
        lbl_path = LABELS_DIR / f"{cache_key}.npy"
        if lbl_path.exists():
            labels = np.load(lbl_path, allow_pickle=False)
            c_diag = compute_collapse_diagnostics(task["y_true"], labels)
            diag.update(c_diag)
        else:
            diag.update(
                {
                    "bg_in_pure_bg_clusters": None,
                    "bg_in_signal_clusters": None,
                    "n_pure_bg_clusters": None,
                    "n_total_clusters": None,
                    "bg_flagged_neg1": None,
                    "bg_abstained_neg2": None,
                }
            )
    else:
        diag.update(
            {
                "bg_in_pure_bg_clusters": None,
                "bg_in_signal_clusters": None,
                "n_pure_bg_clusters": None,
                "n_total_clusters": None,
                "bg_flagged_neg1": None,
                "bg_abstained_neg2": None,
            }
        )
    diag["part"] = extra_meta["part"]
    return rec, diag


def _run_parallel(tasks: list[dict[str, Any]], outer_workers: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    diags: list[dict[str, Any]] = []
    total = len(tasks)
    if outer_workers <= 1:
        for idx, t in enumerate(tasks, 1):
            rec, diag = _execute_task(t)
            records.append(rec)
            diags.append(diag)
            if idx % 20 == 0 or idx == total or rec["status"] != "ok":
                print(
                    f"[{idx}/{total}] {rec['dataset_id']} {rec['bg_type']} s={rec['seed']} "
                    f"{rec['method_id']} -> {rec['status']} (ari_all={rec['metrics'].get('ari_all')})",
                    flush=True,
                )
        return records, diags

    with ProcessPoolExecutor(max_workers=outer_workers) as pool:
        futures = {pool.submit(_execute_task, t): t for t in tasks}
        for idx, fut in enumerate(as_completed(futures), 1):
            rec, diag = fut.result()
            records.append(rec)
            diags.append(diag)
            if idx % 20 == 0 or idx == total or rec["status"] != "ok":
                print(
                    f"[{idx}/{total}] {rec['dataset_id']} {rec['bg_type']} s={rec['seed']} "
                    f"{rec['method_id']} -> {rec['status']} (ari_all={rec['metrics'].get('ari_all')})",
                    flush=True,
                )
    return records, diags


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _plot_fig1_synth_mechanism(mech_df: pd.DataFrame, diag_synth_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # Panel A: std(D_fused) / std(D=1) vs 1/sqrt(D)
    ax = axes[0]
    ds = sorted(mech_df["D"].unique())
    med_ratio = [mech_df[mech_df["D"] == d]["std_ratio_vs_d1"].median() for d in ds]
    q25_ratio = [mech_df[mech_df["D"] == d]["std_ratio_vs_d1"].quantile(0.25) for d in ds]
    q75_ratio = [mech_df[mech_df["D"] == d]["std_ratio_vs_d1"].quantile(0.75) for d in ds]
    theory = [1.0 / np.sqrt(d) for d in ds]

    ax.plot(ds, theory, "--", color="black", lw=1.8, label=r"Theory $1/\sqrt{D}$")
    ax.plot(ds, med_ratio, "o-", color="#1f77b4", lw=2.0, label=r"Empirical $\mathrm{std}(D_{\mathrm{fused}}) / \mathrm{std}(D_1)$")
    ax.fill_between(ds, q25_ratio, q75_ratio, color="#1f77b4", alpha=0.2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ds)
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_xlabel("Number of channels $D$")
    ax.set_ylabel("Normalized distance std")
    ax.set_title("(A) Pairwise distance std compression")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel B: Per-channel unanimity prod(p_c) vs actual L-rule recall
    ax = axes[1]
    for col, label, style, col_c in [
        ("prod_p_c_unscaled", r"Pred $\prod p_c$ ($min\_ms$=None)", "--", "#d62728"),
        ("actual_unanimous_recall_unscaled", r"Actual L-rule ($min\_ms$=None)", "o-", "#d62728"),
        ("prod_p_c_scaled", r"Pred $\prod p_c$ ($min\_ms$)", "--", "#2ca02c"),
        ("actual_unanimous_recall_scaled", r"Actual L-rule ($min\_ms$)", "s-", "#2ca02c"),
    ]:
        med = [mech_df[mech_df["D"] == d][col].median() for d in ds]
        ax.plot(ds, med, style, color=col_c, lw=1.8, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ds)
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Number of channels $D$")
    ax.set_ylabel("Background unanimity / recall")
    ax.set_title(r"(B) Unanimity decay vs $min\_ms$ rescue")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)

    # Panel C: Spurious pure-background cluster rate across D
    ax = axes[2]
    colors = {
        "distlagfuse_plscan_dist_nobg": "#7f7f7f",
        "distlagfuse_plscan_dist_lr_unscaled_ms": "#d62728",
        "distlagfuse_plscan_dist_lr": "#2ca02c",
        "distlabellagfuse_plscan_dist": "#1f77b4",
    }
    for m in SYNTH_METHODS:
        sub = diag_synth_df[(diag_synth_df["method_id"] == m) & (diag_synth_df["status"] == "ok")]
        med = [sub[sub["n_channels"] == d]["bg_in_pure_bg_clusters"].median() for d in ds]
        ax.plot(ds, med, "o-", color=colors[m], lw=1.9, label=METHOD_LABELS[m])
    ax.set_xscale("log", base=2)
    ax.set_xticks(ds)
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Number of channels $D$")
    ax.set_ylabel("Share of bg in pure-bg clusters (>=80%)")
    ax.set_title("(C) Spurious background cluster formation")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)

    fig.savefig(FIGURES_DIR / "fig1_synth_mechanism.png", dpi=180)
    plt.close(fig)


def _plot_fig2_real_high_d_collapse(diag_real_df: pd.DataFrame) -> None:
    uea_df = diag_real_df[(diag_real_df["dataset_id"] != "BDG2_2m") & (diag_real_df["status"] == "ok")].copy()
    ds_order = (
        uea_df[["dataset_id", "n_channels"]]
        .drop_duplicates()
        .sort_values("n_channels")
        .itertuples(index=False, name=None)
    )
    ds_list = list(ds_order)
    x_pos = np.arange(len(ds_list))
    x_labels = [f"{name}\n(D={d})" for name, d in ds_list]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5), constrained_layout=True, sharex=True)
    palette = {
        "distlagfuse_plscan_dist_lr": "#2ca02c",
        "distlagfuse_plscan_dist_lr_unscaled_ms": "#d62728",
        "distlagfuse_plscan_dist_nobg": "#7f7f7f",
        "distlabellagfuse_plscan_dist": "#1f77b4",
        "catch22_hdbscan": "#ff7f0e",
        "catch22_plscan": "#8c564b",
        "scattering_plscan": "#9467bd",
        "snf_cluster": "#e377c2",
    }

    for col_idx, bg_t in enumerate(BG_TYPES):
        sub_bg = uea_df[uea_df["bg_type"] == bg_t]
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]
        for m in REAL_METHODS:
            sub_m = sub_bg[sub_bg["method_id"] == m]
            pure_med = []
            ari_med = []
            for ds_name, _ in ds_list:
                cell = sub_m[sub_m["dataset_id"] == ds_name]
                pure_med.append(cell["bg_in_pure_bg_clusters"].median() if len(cell) else np.nan)
                ari_med.append(cell["ari_all"].median() if len(cell) else np.nan)
            ax_top.plot(x_pos, pure_med, "o-", color=palette[m], lw=1.7, ms=4.5, label=METHOD_LABELS[m])
            ax_bot.plot(x_pos, ari_med, "o-", color=palette[m], lw=1.7, ms=4.5, label=METHOD_LABELS[m])

        ax_top.set_title(f"Public UEA + 30% {bg_t.upper()}: Spurious pure-bg cluster share")
        ax_top.set_ylabel("bg in pure-bg clusters (>=80%)")
        ax_top.set_ylim(-0.03, 1.05)
        ax_top.grid(True, alpha=0.3)

        ax_bot.set_title(f"Public UEA + 30% {bg_t.upper()}: Overall ARI_all")
        ax_bot.set_ylabel("ARI_all (median)")
        ax_bot.set_ylim(-0.03, 1.05)
        ax_bot.set_xticks(x_pos)
        ax_bot.set_xticklabels(x_labels, rotation=20, ha="right", fontsize=8.5)
        ax_bot.grid(True, alpha=0.3)

    axes[0, 1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5)
    fig.savefig(FIGURES_DIR / "fig2_real_high_d_collapse.png", dpi=180)
    plt.close(fig)


def _plot_fig3_mitigation_tradeoff(diag_real_df: pd.DataFrame) -> None:
    ok_df = diag_real_df[diag_real_df["status"] == "ok"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), constrained_layout=True)

    palette = {
        "distlagfuse_plscan_dist_lr": "#2ca02c",
        "distlagfuse_plscan_dist_lr_unscaled_ms": "#d62728",
        "distlagfuse_plscan_dist_nobg": "#7f7f7f",
        "distlabellagfuse_plscan_dist": "#1f77b4",
        "catch22_hdbscan": "#ff7f0e",
        "catch22_plscan": "#8c564b",
        "scattering_plscan": "#9467bd",
        "snf_cluster": "#e377c2",
    }

    agg = (
        ok_df.groupby("method_id", as_index=False)[
            ["coverage", "background_f1", "ari_all", "bg_in_pure_bg_clusters"]
        ]
        .median()
    )

    for ax, y_col, y_label, title in [
        (axes[0], "background_f1", "Background F1 (median)", "(A) Coverage vs Background F1"),
        (axes[1], "ari_all", "ARI_all (median)", "(B) Coverage vs ARI_all"),
    ]:
        for _, row in agg.iterrows():
            m = row["method_id"]
            sz = 120 + 450 * float(row["bg_in_pure_bg_clusters"])
            ax.scatter(
                row["coverage"],
                row[y_col],
                s=sz,
                color=palette[m],
                alpha=0.88,
                edgecolors="black",
                linewidths=0.8,
                label=f"{METHOD_LABELS[m]} (pure-bg={row['bg_in_pure_bg_clusters']:.2f})",
            )
            ax.annotate(
                METHOD_LABELS[m].replace("DistLagFuse ", "DLF "),
                (row["coverage"], row[y_col]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=7.8,
            )
        ax.set_xlabel("Signal Coverage (median)")
        ax.set_ylabel(y_label)
        ax.set_title(title)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    axes[1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.0, title="Marker size ~ pure-bg collapse")
    fig.savefig(FIGURES_DIR / "fig3_mitigation_tradeoff.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="High-D background collapse study (Phase 3.4)")
    parser.add_argument("--outer-workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--timeout-sec", type=float, default=600.0, help="Per-run subprocess timeout")
    parser.add_argument("--rerun-errors", action="store_true", help="Re-run cached non-ok tasks")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    # 1. Analytical + Synthetic Mechanism Verification
    print("=== Part 1: Analytical & Synthetic Mechanism Verification ===", flush=True)
    mech_rows = []
    for d in SYNTH_DS:
        for seed in SYNTH_DEV_SEEDS:
            mech_rows.append(_analyze_synth_mechanism_one(d, seed))
    mech_df = pd.DataFrame(mech_rows)
    d1_stds = mech_df[mech_df["D"] == 1].set_index("seed")["std_fused"].to_dict()
    mech_df["std_ratio_vs_d1"] = mech_df.apply(lambda r: r["std_fused"] / d1_stds[int(r["seed"])], axis=1)
    mech_df["theoretical_1_over_sqrt_d"] = 1.0 / np.sqrt(mech_df["D"])
    mech_df.to_csv(RESULTS_DIR / "synth_mechanism.csv", index=False)

    tasks: list[dict[str, Any]] = []
    for d in SYNTH_DS:
        for seed in SYNTH_DEV_SEEDS:
            X, y = syn.make_scaling(d, "shared", seed, 40)
            for method_id in SYNTH_METHODS:
                tasks.append(
                    {
                        "X": X,
                        "y_true": y,
                        "dataset_id": f"synth_scaling_D{d}",
                        "split": "dev",
                        "method_id": method_id,
                        "method_fn": run_distfuse_variant,
                        "method_kwargs": {"variant": method_id},
                        "bg_type": "none",
                        "bg_fraction_target": 0.166667,
                        "n_bg_target": 160,
                        "scale_stress": False,
                        "seed": seed,
                        "mode": "unknown_k",
                        "noise_mode": "background",
                        "timeout_sec": args.timeout_sec,
                        "cache_dir": CACHE_DIR,
                        "save_labels_dir": LABELS_DIR,
                        "rerun_errors": args.rerun_errors,
                        "extra_meta": {"D": d, "part": "synth_scaling"},
                    }
                )

    # 2. Real Multivariate Verification (Public UEA + BDG2)
    print("=== Part 2: Loading Public UEA & BDG2 + S&P 500 ===", flush=True)
    real_bundles: list[tuple[str, Any, Any]] = []
    for ds_name in UEA_LADDER:
        bundle = load_uea(ds_name, allow_holdout3=False)
        donor_X = load_ood_donor(ds_name, allow_holdout3=False)
        real_bundles.append((ds_name, bundle, donor_X))

    bdg2_bundle = load_bdg2(freq="D", meters=("electricity", "chilledwater"))
    sp500_bundle = load_sp500(freq="B", values=("close",), use_returns=True)
    real_bundles.append(("BDG2_2m", bdg2_bundle, sp500_bundle.X))

    for ds_name, bundle, donor_X in real_bundles:
        d_ch = int(bundle.X.shape[2])
        for bg_type in BG_TYPES:
            for seed in INJECTION_SEEDS_PUBLIC:
                X_mix, y_mix, meta = inject_background(
                    bundle.X,
                    bundle.y,
                    bg_type=bg_type,
                    bg_fraction=BG_FRACTION,
                    seed=seed,
                    donor_X=donor_X if bg_type == "ood" else None,
                )
                for method_id in REAL_METHODS:
                    is_df = method_id in SYNTH_METHODS
                    tasks.append(
                        {
                            "X": X_mix,
                            "y_true": y_mix,
                            "dataset_id": ds_name,
                            "split": "public",
                            "method_id": method_id,
                            "method_fn": run_distfuse_variant if is_df else None,
                            "method_kwargs": {"variant": method_id} if is_df else {},
                            "bg_type": bg_type,
                            "bg_fraction_target": BG_FRACTION,
                            "n_bg_target": meta["n_bg_target"],
                            "scale_stress": False,
                            "seed": seed,
                            "mode": "unknown_k",
                            "noise_mode": "background",
                            "timeout_sec": args.timeout_sec,
                            "cache_dir": CACHE_DIR,
                            "save_labels_dir": LABELS_DIR,
                            "rerun_errors": args.rerun_errors,
                            "extra_meta": {"D": d_ch, "part": "real_multivariate"},
                        }
                    )

    print(f"Running {len(tasks)} total isolated tasks (outer_workers={args.outer_workers})...", flush=True)
    records, diags = _run_parallel(tasks, args.outer_workers)

    write_metrics_json(
        RESULTS_DIR / "metrics.json",
        records,
        benchmark_id="high_d_background_collapse_real",
        split="public",
        outer_workers=args.outer_workers,
        timeout_sec=args.timeout_sec,
    )
    write_summary_csv(
        RESULTS_DIR / "summary.csv",
        records,
        benchmark_id="high_d_background_collapse_real",
    )
    diag_df = pd.DataFrame(diags)
    diag_df.to_csv(RESULTS_DIR / "collapse_diagnostics.csv", index=False)

    _plot_fig1_synth_mechanism(mech_df, diag_df[diag_df["part"] == "synth_scaling"])
    _plot_fig2_real_high_d_collapse(diag_df[diag_df["part"] == "real_multivariate"])
    _plot_fig3_mitigation_tradeoff(diag_df[diag_df["part"] == "real_multivariate"])

    elapsed = time.perf_counter() - t_start
    n_ok = sum(1 for r in records if r["status"] == "ok")
    print(f"Done in {elapsed:.1f}s: {n_ok}/{len(records)} ok.", flush=True)


if __name__ == "__main__":
    main()
