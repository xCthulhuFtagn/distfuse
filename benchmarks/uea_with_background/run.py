"""UEA with background injection benchmark (PROTOCOL.md §3.2, §6, §7).

Evaluates DistFuse (frozen v0.4.1 default: ``min_cluster_size="auto"``,
``min_samples="auto"``, ``persistence_measure="distance"``, ``background_rule="LR"``)
against density, graph, feature-based, and partition-based baselines on all 14 Core
Public UEA datasets under three background regimes (``ood``, ``iaaft``, ``singletons``)
and three target background fractions (``0.15``, ``0.30``, ``0.50``).

Parts:
1. Main 3x3 Background Grid (14 Core UEA x 3 bg_types x 3 bg_fractions x 3 seeds = 378
   instances) across 7 scalable/density/core methods (2,646 runs).
2. Full 9-Method Head-to-Head Slice at canonical ``bg_fraction = 0.30``: adds
   ``kshape`` and ``kasba`` on all 14 Core UEA at canonical ``seed=101``
   (using the 8-point ``unknown_k`` grid ``{2,3,5,8,12,18,25,30}`` per PROTOCOL.md §7.2).
3. Two-stage timeout policy (PROTOCOL.md §7.3): Pass 1 at ``timeout_sec=600.0``,
   followed by Pass 2 at ``timeout_sec=7200.0`` with ``rerun_errors=True`` for any
   ``status="timeout"`` entries so no 600s timeouts leave missing metrics.
4. Full 3-valued metrics, Friedman + Wilcoxon-Holm CD diagrams (``ood``, ``iaaft``,
   ``singletons``), degradation curves, and explicit ``singletons`` analysis.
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
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.common.background import (
    build_public_donor_pool,
    inject_background,
    load_ood_donor,
)
from benchmarks.common.datasets import (
    INJECTION_SEEDS_PUBLIC,
    UEA_PUBLIC,
    UEA_PUBLIC_CORE,
    load_uea,
)
from benchmarks.common.runner import BenchmarkRunner, apply_timeout_cap
from benchmarks.common.stats import (
    friedman_wilcoxon_holm,
    paired_wilcoxon,
    plot_cd_diagram,
)

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = BENCH_DIR / "cache"
TMP_DIR = CACHE_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP_DIR)

BG_TYPES: tuple[str, ...] = ("ood", "iaaft", "singletons")
BG_FRACTIONS: tuple[float, ...] = (0.15, 0.30, 0.50)
SEEDS: tuple[int, ...] = INJECTION_SEEDS_PUBLIC  # (101, 202, 303)
HEAVY_SLICE_N_MAX: int = 600

GRID_METHODS: list[tuple[str, str]] = [
    ("distlagfuse_plscan_dist_lr", "background"),
    ("distlabellagfuse_plscan_dist", "background"),
    ("catch22_hdbscan", "background"),
    ("catch22_plscan", "background"),
    ("scattering_plscan", "background"),
    ("knn_leiden", "background"),
    ("kmeans_znorm", "none"),
]

HEAVY_SLICE_METHODS: list[tuple[str, str]] = [
    ("kshape", "none"),
    ("kasba", "none"),
]

TS_METHODS: frozenset[str] = frozenset({"kmeans_znorm", "kshape", "kasba"})

ALL_9_METHODS: list[str] = [m for m, _ in GRID_METHODS + HEAVY_SLICE_METHODS]
GRID_7_METHODS: list[str] = [m for m, _ in GRID_METHODS]

METHOD_LABELS: dict[str, str] = {
    "distlagfuse_plscan_dist_lr": "DistLagFuse (LR)",
    "distlabellagfuse_plscan_dist": "DistLabelLagFuse",
    "catch22_hdbscan": "catch22 + HDBSCAN",
    "catch22_plscan": "catch22 + PLSCAN",
    "scattering_plscan": "Scattering + PLSCAN",
    "knn_leiden": "kNN + Leiden",
    "kmeans_znorm": "k-means (z-norm)",
    "kshape": "k-Shape",
    "kasba": "KASBA",
}

METHOD_COLORS: dict[str, str] = {
    "distlagfuse_plscan_dist_lr": "#0072B2",
    "distlabellagfuse_plscan_dist": "#009E73",
    "catch22_hdbscan": "#E69F00",
    "catch22_plscan": "#D55E00",
    "scattering_plscan": "#CC79A7",
    "knn_leiden": "#56B4E9",
    "kmeans_znorm": "#64748B",
    "kshape": "#8B5CF6",
    "kasba": "#111827",
}

UEA_TWINS: dict[str, tuple[str, ...]] = {
    "SelfRegulationSCP1": ("SelfRegulationSCP2",),
    "SelfRegulationSCP2": ("SelfRegulationSCP1",),
}


def _load_resources(
    datasets: tuple[str, ...],
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, dict[tuple[str, int], np.ndarray]],
]:
    """Pre-load Public UEA datasets and per-target singleton pools (allow_holdout3=False)."""
    loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ds_name in datasets:
        bundle = load_uea(ds_name, allow_holdout3=False)
        loaded[ds_name] = (bundle.X, bundle.y)

    # Pre-build Public UEA singleton donor pool once (155..192 unique classes per target)
    full_uea_pool = build_public_donor_pool(
        include_ucr=False,
        include_uea=True,
        uea_datasets=UEA_PUBLIC,
    )
    singleton_pools: dict[str, dict[tuple[str, int], np.ndarray]] = {}
    for ds_name in datasets:
        excluded = {ds_name, *UEA_TWINS.get(ds_name, ())}
        singleton_pools[ds_name] = {
            key: arr for key, arr in full_uea_pool.items() if key[0] not in excluded
        }

    return loaded, singleton_pools


def _build_dataset_tasks(
    ds_name: str,
    X_sig: np.ndarray,
    y_sig: np.ndarray,
    ood_donor: np.ndarray,
    singleton_pool: dict[tuple[str, int], np.ndarray],
    *,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    """Build all Part 1 + Part 2 benchmark tasks for one UEA dataset."""
    n_sig = int(X_sig.shape[0])
    tasks: list[dict[str, Any]] = []

    for bg_type in BG_TYPES:
        for bg_frac in BG_FRACTIONS:
            for seed in SEEDS:
                X_mix, y_mix, mix_meta = inject_background(
                    X_sig,
                    y_sig,
                    bg_type=bg_type,
                    bg_fraction=bg_frac,
                    seed=seed,
                    donor_X=ood_donor if bg_type == "ood" else None,
                    donor_pool_by_class=singleton_pool if bg_type == "singletons" else None,
                )
                n_bg_target = int(mix_meta["n_bg_target"])

                # Part 1: 7 scalable/density/core methods across full 3x3 grid
                for method_id, noise_mode in GRID_METHODS:
                    tasks.append(
                        {
                            "X": X_mix,
                            "y_true": y_mix,
                            "dataset_id": ds_name,
                            "method_id": method_id,
                            "method_kwargs": {"timeout_sec": float(timeout_sec)}
                            if method_id in TS_METHODS
                            else None,
                            "bg_type": bg_type,
                            "bg_fraction_target": float(bg_frac),
                            "n_bg_target": n_bg_target,
                            "scale_stress": False,
                            "seed": int(seed),
                            "mode": "unknown_k",
                            "noise_mode": noise_mode,
                        }
                    )

                # Part 2: kshape & kasba at canonical bg_fraction=0.30, seed=101 (PROTOCOL.md §7.2)
                if abs(bg_frac - 0.30) < 1e-9 and seed == SEEDS[0]:
                    for method_id, noise_mode in HEAVY_SLICE_METHODS:
                        tasks.append(
                            {
                                "X": X_mix,
                                "y_true": y_mix,
                                "dataset_id": ds_name,
                                "method_id": method_id,
                                "method_kwargs": {"timeout_sec": float(timeout_sec)},
                                "bg_type": bg_type,
                                "bg_fraction_target": float(bg_frac),
                                "n_bg_target": n_bg_target,
                                "scale_stress": False,
                                "seed": int(seed),
                                "mode": "unknown_k",
                                "noise_mode": noise_mode,
                            }
                        )
    return tasks


def _run_two_stage(
    datasets: tuple[str, ...],
    loaded: dict[str, tuple[np.ndarray, np.ndarray]],
    singleton_pools: dict[str, dict[tuple[str, int], np.ndarray]],
    *,
    outer_workers: int,
    pass1_timeout: float,
    pass2_timeout: float,
    skip_pass2: bool = False,
) -> list[dict[str, Any]]:
    """Run Pass 1 (600s) dataset-by-dataset, then Pass 2 (7200s) on any timeouts."""
    runner_p1 = BenchmarkRunner(
        benchmark_id="uea_with_background",
        split="public",
        cache_dir=CACHE_DIR,
        timeout_sec=pass1_timeout,
        outer_workers=outer_workers,
    )

    all_records: list[dict[str, Any]] = []
    timeout_tasks: list[tuple[int, dict[str, Any]]] = []

    for idx, ds_name in enumerate(datasets, start=1):
        X_sig, y_sig = loaded[ds_name]
        # Load OOD donor at native length; make_ood_background resamples only drawn objects
        ood_donor = load_ood_donor(ds_name, target_length=None, allow_holdout3=False)
        tasks = _build_dataset_tasks(
            ds_name,
            X_sig,
            y_sig,
            ood_donor,
            singleton_pools[ds_name],
            timeout_sec=pass1_timeout,
        )
        del ood_donor
        with threadpool_limits(limits=1):
            recs = runner_p1.run_many(tasks)

        n_ok = sum(1 for r in recs if r.get("status") == "ok")
        n_to = sum(1 for r in recs if r.get("status") == "timeout")
        n_err = sum(1 for r in recs if r.get("status") not in ("ok", "timeout"))
        print(
            f"[{idx:2d}/{len(datasets)}] {ds_name:26s} N={X_sig.shape[0]:4d} "
            f"tasks={len(recs):3d} ok={n_ok:3d} timeout={n_to:2d} err={n_err}",
            flush=True,
        )

        base_idx = len(all_records)
        all_records.extend(recs)
        if not skip_pass2 and n_to > 0:
            for local_i, (rec, task) in enumerate(zip(recs, tasks)):
                if (
                    rec.get("status") == "timeout"
                    and float((rec.get("metrics") or {}).get("runtime_sec") or 0.0) < float(pass2_timeout) - 1.0
                ):
                    t_p2 = dict(task)
                    if t_p2["method_id"] in TS_METHODS:
                        t_p2["method_kwargs"] = {"timeout_sec": float(pass2_timeout)}
                    t_p2["rerun_errors"] = True
                    timeout_tasks.append((base_idx + local_i, t_p2))

    if timeout_tasks and not skip_pass2:
        print(
            f"Pass 2: re-running {len(timeout_tasks)} timed-out tasks with "
            f"timeout_sec={pass2_timeout:.1f}s (rerun_errors=True)...",
            flush=True,
        )
        runner_p2 = BenchmarkRunner(
            benchmark_id="uea_with_background",
            split="public",
            cache_dir=CACHE_DIR,
            timeout_sec=pass2_timeout,
            outer_workers=outer_workers,
        )
        p2_only = [t for _, t in timeout_tasks]
        with threadpool_limits(limits=1):
            p2_recs = runner_p2.run_many(p2_only)
        for (rec_idx, _), new_rec in zip(timeout_tasks, p2_recs):
            all_records[rec_idx] = new_rec
        n_p2_ok = sum(1 for r in p2_recs if r.get("status") == "ok")
        print(f"Pass 2 complete: {n_p2_ok}/{len(p2_recs)} recovered as ok.", flush=True)

    return all_records


def _summarize_stats_dict(res: dict[str, Any]) -> dict[str, Any]:
    pairwise_records = []
    if isinstance(res.get("pairwise"), pd.DataFrame) and not res["pairwise"].empty:
        pairwise_records = res["pairwise"].to_dict(orient="records")
    return {
        "friedman_stat": float(res["friedman_stat"]),
        "friedman_p": float(res["friedman_p"]),
        "nemenyi_cd": float(res["nemenyi_cd"]),
        "avg_ranks": {str(k): float(v) for k, v in res["avg_ranks"].items()},
        "cliques_wilcoxon_holm": res["cliques_wilcoxon_holm"],
        "cliques_nemenyi": res["cliques_nemenyi"],
        "n_datasets_total": int(res["n_datasets_total"]),
        "n_datasets_used": int(res["n_datasets_used"]),
        "nan_policy": str(res["nan_policy"]),
        "pairwise": pairwise_records,
    }


def _build_pivot(
    df: pd.DataFrame,
    *,
    datasets: tuple[str, ...],
    methods: list[str],
    bg_type: str,
    bg_fraction: float,
    metric: str,
    seed: int | None = None,
) -> pd.DataFrame:
    """Build dataset x method score matrix (single seed or median across seeds)."""
    sub = df[
        (df["bg_type"] == bg_type)
        & (np.isclose(df["bg_fraction_target"], bg_fraction))
        & (df["dataset_id"].isin(datasets))
        & (df["method_id"].isin(methods))
    ].copy()
    if seed is not None:
        sub = sub[sub["seed"] == seed]
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    grouped = sub.groupby(["dataset_id", "method_id"], as_index=False)[metric].median()
    piv = grouped.pivot(index="dataset_id", columns="method_id", values=metric)
    piv = piv.reindex(index=list(datasets), columns=methods)
    piv.columns = [METHOD_LABELS.get(c, c) for c in piv.columns]
    return piv


def _plot_degradation_curves(df: pd.DataFrame, out_base: Path) -> None:
    """Plot 4 metrics x 3 bg_types degradation curves across 15% / 30% / 50%."""
    metrics = [
        ("ari_all", "ARI (all)", True),
        ("outlier_f_star", "Outlier F* (arXiv:2602.14855)", True),
        ("background_f1", "Background F1", True),
        ("background_leak", "Background Leak (lower=better)", False),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 13.0), dpi=200, sharex=True)

    for row_idx, (metric, ylabel, _) in enumerate(metrics):
        for col_idx, bg_type in enumerate(BG_TYPES):
            ax = axes[row_idx, col_idx]
            for method_id in GRID_7_METHODS:
                sub = df[
                    (df["bg_type"] == bg_type)
                    & (df["method_id"] == method_id)
                    & (df["status"] == "ok")
                ].copy()
                sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
                # Dataset-level median over seeds first, then median & IQR across 14 datasets
                ds_med = (
                    sub.groupby(["bg_fraction_target", "dataset_id"], as_index=False)[metric]
                    .median()
                )
                xs = []
                ys = []
                q25s = []
                q75s = []
                for frac in BG_FRACTIONS:
                    vals = ds_med[np.isclose(ds_med["bg_fraction_target"], frac)][metric].dropna()
                    if len(vals) > 0:
                        xs.append(frac * 100.0)
                        ys.append(float(vals.median()))
                        q25s.append(float(np.percentile(vals, 25)))
                        q75s.append(float(np.percentile(vals, 75)))
                if xs:
                    lw = 2.4 if method_id == "distlagfuse_plscan_dist_lr" else 1.5
                    marker = "o" if method_id == "distlagfuse_plscan_dist_lr" else "s"
                    ax.plot(
                        xs,
                        ys,
                        label=METHOD_LABELS[method_id],
                        color=METHOD_COLORS[method_id],
                        lw=lw,
                        marker=marker,
                        markersize=5,
                    )
                    if method_id == "distlagfuse_plscan_dist_lr":
                        ax.fill_between(xs, q25s, q75s, color=METHOD_COLORS[method_id], alpha=0.14)

            if row_idx == 0:
                ax.set_title(f"bg_type = {bg_type}", fontsize=11, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontsize=9.5)
            if row_idx == len(metrics) - 1:
                ax.set_xlabel("Target background fraction (%)", fontsize=9.5)
            ax.set_xticks([15, 30, 50])
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        fontsize=8.5,
        frameon=True,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    for ext in ("png", "svg"):
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def _plot_singletons_deep_dive(df: pd.DataFrame, out_base: Path) -> None:
    """Plot singletons deep-dive: ARI_all vs F*, abstention, actual bg cap, per-dataset."""
    sing = df[(df["bg_type"] == "singletons") & (df["status"] == "ok")].copy()
    for col in ("ari_all", "outlier_f_star", "abstain_share", "bg_fraction_actual"):
        sing[col] = pd.to_numeric(sing[col], errors="coerce")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=200)

    # Panel A: Per-dataset DistLagFuse (LR) vs best other grid method at bg=0.30
    ax = axes[0]
    s30 = sing[np.isclose(sing["bg_fraction_target"], 0.30)]
    ds_order = list(UEA_PUBLIC_CORE)
    dlf_vals = []
    best_other_vals = []
    abstain_vals = []
    for ds in ds_order:
        sub_ds = s30[s30["dataset_id"] == ds]
        dlf = sub_ds[sub_ds["method_id"] == "distlagfuse_plscan_dist_lr"]["ari_all"].median()
        abst = sub_ds[sub_ds["method_id"] == "distlagfuse_plscan_dist_lr"]["abstain_share"].median()
        others = sub_ds[
            (sub_ds["method_id"] != "distlagfuse_plscan_dist_lr")
            & (sub_ds["method_id"].isin(GRID_7_METHODS))
        ].groupby("method_id")["ari_all"].median()
        dlf_vals.append(float(dlf) if np.isfinite(dlf) else 0.0)
        best_other_vals.append(float(others.max()) if len(others) else 0.0)
        abstain_vals.append(float(abst) if np.isfinite(abst) else 0.0)

    y_pos = np.arange(len(ds_order))
    ax.barh(y_pos - 0.18, dlf_vals, height=0.35, color="#0072B2", label="DistLagFuse (LR)")
    ax.barh(y_pos + 0.18, best_other_vals, height=0.35, color="#D55E00", alpha=0.8, label="Best baseline (6)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ds_order, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Median ARI (all) at 30% singletons")
    ax.set_title("A. Per-Dataset Singletons (30%)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: ari_all vs outlier_f_star across all 7 grid methods on singletons (30%)
    ax = axes[1]
    for m_id in GRID_7_METHODS:
        m_sub = s30[s30["method_id"] == m_id]
        x_v = float(m_sub["ari_all"].median())
        y_v = float(m_sub["outlier_f_star"].median())
        ax.scatter([x_v], [y_v], color=METHOD_COLORS[m_id], s=75, label=METHOD_LABELS[m_id], zorder=3)
    ax.plot([0, 1], [0, 1], ls="--", color="#9CA3AF", lw=1.0)
    ax.set_xlabel("Median ARI (all)")
    ax.set_ylabel("Median Outlier F*")
    ax.set_title("B. ARI (all) vs Outlier F* (30% singletons)", fontsize=10, fontweight="bold")
    ax.set_xlim(-0.02, 0.85)
    ax.set_ylim(-0.02, 0.85)
    ax.legend(fontsize=7.2, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Actual vs Target bg fraction and DistLagFuse abstention (-2) share
    ax = axes[2]
    dlf_sing = sing[sing["method_id"] == "distlagfuse_plscan_dist_lr"]
    for frac, col in zip(BG_FRACTIONS, ("#56B4E9", "#0072B2", "#004C78")):
        f_sub = dlf_sing[np.isclose(dlf_sing["bg_fraction_target"], frac)]
        ax.scatter(
            f_sub["bg_fraction_actual"],
            f_sub["abstain_share"],
            color=col,
            alpha=0.75,
            s=36,
            label=f"target={int(frac*100)}%",
        )
    ax.set_xlabel("Actual singleton fraction (capped by K_pool)")
    ax.set_ylabel("DistLagFuse abstain_share (-2)")
    ax.set_title("C. Pool Cap & Abstention (-2) on Singletons", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_base.with_suffix(f".{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def analyze_and_plot(df: pd.DataFrame) -> dict[str, Any]:
    """Compute all statistical summaries, CD diagrams, and analysis plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 9-Method CD Diagrams at canonical bg_fraction = 0.30 (seed=101, all 14 Core UEA)
    cd_results: dict[str, Any] = {}
    for bg_type in BG_TYPES:
        cd_results[bg_type] = {}
        for metric, higher in (
            ("ari_all", True),
            ("outlier_f_star", True),
            ("background_f1", True),
        ):
            piv9 = _build_pivot(
                df,
                datasets=UEA_PUBLIC_CORE,
                methods=ALL_9_METHODS,
                bg_type=bg_type,
                bg_fraction=0.30,
                metric=metric,
                seed=SEEDS[0],
            )
            title = f"UEA 30% {bg_type} — 9 Methods ({metric}, seed=101)"
            out_png = FIGURES_DIR / f"cd_uea_bg30_{bg_type}_{metric}.png"
            out_svg = FIGURES_DIR / f"cd_uea_bg30_{bg_type}_{metric}.svg"
            res = plot_cd_diagram(
                piv9,
                out_png,
                title=title,
                higher_is_better=higher,
                nan_policy="penalize",
            )
            plot_cd_diagram(
                piv9,
                out_svg,
                title=title,
                higher_is_better=higher,
                nan_policy="penalize",
            )
            cd_results[bg_type][metric] = _summarize_stats_dict(res)

        # Also 7-method 3-seed median Friedman/Wilcoxon-Holm across all 14 datasets
        for metric in ("ari_all", "outlier_f_star", "background_f1"):
            piv7 = _build_pivot(
                df,
                datasets=UEA_PUBLIC_CORE,
                methods=GRID_7_METHODS,
                bg_type=bg_type,
                bg_fraction=0.30,
                metric=metric,
                seed=None,
            )
            res7 = friedman_wilcoxon_holm(piv7, higher_is_better=True, nan_policy="penalize")
            cd_results[bg_type][f"{metric}_7methods_3seed_median"] = _summarize_stats_dict(res7)

    # 1b. Strict intersection check (all 9 methods completed at bg=0.30, seed=101, nan_policy="drop")
    cd_intersection: dict[str, Any] = {}
    for bg_type in BG_TYPES:
        cd_intersection[bg_type] = {}
        for metric in ("ari_all", "outlier_f_star", "background_f1"):
            piv9 = _build_pivot(
                df,
                datasets=UEA_PUBLIC_CORE,
                methods=ALL_9_METHODS,
                bg_type=bg_type,
                bg_fraction=0.30,
                metric=metric,
                seed=SEEDS[0],
            )
            complete_rows = piv9.dropna(axis=0, how="any")
            res_drop = friedman_wilcoxon_holm(piv9, higher_is_better=True, nan_policy="drop")
            summary_drop = _summarize_stats_dict(res_drop)
            summary_drop["datasets_used"] = list(complete_rows.index)
            summary_drop["medians_on_intersection"] = {
                str(col): float(complete_rows[col].median()) for col in complete_rows.columns
            }
            cd_intersection[bg_type][metric] = summary_drop

    # 1c. 7-method 3-seed median at bg_fraction = 0.50 (nan_policy="drop" intersection)
    cd_bg50: dict[str, Any] = {}
    for bg_type in BG_TYPES:
        cd_bg50[bg_type] = {}
        for metric in ("ari_all", "outlier_f_star"):
            piv7_50 = _build_pivot(
                df,
                datasets=UEA_PUBLIC_CORE,
                methods=GRID_7_METHODS,
                bg_type=bg_type,
                bg_fraction=0.50,
                metric=metric,
                seed=None,
            )
            complete_50 = piv7_50.dropna(axis=0, how="any")
            res50 = friedman_wilcoxon_holm(piv7_50, higher_is_better=True, nan_policy="drop")
            s50 = _summarize_stats_dict(res50)
            s50["datasets_used"] = list(complete_50.index)
            s50["medians_on_intersection"] = {
                str(col): float(complete_50[col].median()) for col in complete_50.columns
            }
            cd_bg50[bg_type][metric] = s50

    # 2. Per-(bg_type, bg_fraction, method_id) summary table
    grid_summary: list[dict[str, Any]] = []
    metric_cols = (
        "ari_all",
        "ari_strict",
        "ari_signal",
        "pair_f1",
        "coverage",
        "background_f1",
        "background_leak",
        "abstain_share",
        "outlier_f_star",
        "runtime_sec",
        "peak_ram_mb",
    )
    for bg_type in BG_TYPES:
        for bg_frac in BG_FRACTIONS:
            methods_here = ALL_9_METHODS if abs(bg_frac - 0.30) < 1e-9 else GRID_7_METHODS
            for m_id in methods_here:
                sub = df[
                    (df["bg_type"] == bg_type)
                    & (np.isclose(df["bg_fraction_target"], bg_frac))
                    & (df["method_id"] == m_id)
                ]
                if len(sub) == 0:
                    continue
                ok = sub[sub["status"] == "ok"]
                row_summary: dict[str, Any] = {
                    "bg_type": bg_type,
                    "bg_fraction_target": float(bg_frac),
                    "method_id": m_id,
                    "label": METHOD_LABELS.get(m_id, m_id),
                    "n_total": int(len(sub)),
                    "n_completed": int(len(ok)),
                    "n_timeout": int((sub["status"] == "timeout").sum()),
                    "n_error": int(sub["status"].isin(["error", "oom", "unavailable"]).sum()),
                }
                for mc in metric_cols:
                    vals = pd.to_numeric(ok[mc], errors="coerce").dropna()
                    if len(vals) > 0:
                        row_summary[f"{mc}_median"] = float(vals.median())
                        row_summary[f"{mc}_iqr"] = float(
                            np.percentile(vals, 75) - np.percentile(vals, 25)
                        )
                    else:
                        row_summary[f"{mc}_median"] = None
                        row_summary[f"{mc}_iqr"] = None
                grid_summary.append(row_summary)

    # 3. Singletons failure/boundary analysis & DistLagFuse vs all grid baselines Wilcoxon
    sing30 = df[
        (df["bg_type"] == "singletons")
        & (np.isclose(df["bg_fraction_target"], 0.30))
        & (df["status"] == "ok")
    ].copy()
    dlf_s30 = (
        sing30[sing30["method_id"] == "distlagfuse_plscan_dist_lr"]
        .groupby("dataset_id")[
            [
                "n_sig",
                "n_channels",
                "n_classes_true",
                "ari_all",
                "outlier_f_star",
                "background_f1",
                "background_leak",
                "abstain_share",
                "bg_fraction_actual",
            ]
        ]
        .median()
        .reindex(list(UEA_PUBLIC_CORE))
    )
    dllf_s30 = (
        sing30[sing30["method_id"] == "distlabellagfuse_plscan_dist"]
        .groupby("dataset_id")[["ari_all", "outlier_f_star"]]
        .median()
        .reindex(list(UEA_PUBLIC_CORE))
    )
    sing30_ari_piv = (
        sing30[sing30["method_id"].isin(GRID_7_METHODS)]
        .groupby(["dataset_id", "method_id"])["ari_all"]
        .median()
        .unstack()
        .reindex(index=list(UEA_PUBLIC_CORE), columns=GRID_7_METHODS)
    )
    sing30_fst_piv = (
        sing30[sing30["method_id"].isin(GRID_7_METHODS)]
        .groupby(["dataset_id", "method_id"])["outlier_f_star"]
        .median()
        .unstack()
        .reindex(index=list(UEA_PUBLIC_CORE), columns=GRID_7_METHODS)
    )
    vs_all_grid: dict[str, Any] = {}
    for other_m in GRID_7_METHODS:
        if other_m == "distlagfuse_plscan_dist_lr":
            continue
        vs_all_grid[other_m] = {
            "ari_all": paired_wilcoxon(
                sing30_ari_piv["distlagfuse_plscan_dist_lr"].to_numpy(),
                sing30_ari_piv[other_m].to_numpy(),
            ),
            "outlier_f_star": paired_wilcoxon(
                sing30_fst_piv["distlagfuse_plscan_dist_lr"].to_numpy(),
                sing30_fst_piv[other_m].to_numpy(),
            ),
        }

    per_dataset_30pct: list[dict[str, Any]] = []
    other_grid_methods = [m for m in GRID_7_METHODS if m != "distlagfuse_plscan_dist_lr"]
    for ds in UEA_PUBLIC_CORE:
        others_row = sing30_ari_piv.loc[ds, other_grid_methods]
        best_other_m = str(others_row.idxmax())
        best_other_v = float(others_row.max())
        dlf_v = float(dlf_s30.loc[ds, "ari_all"])
        per_dataset_30pct.append(
            {
                "dataset_id": ds,
                "n_sig": int(dlf_s30.loc[ds, "n_sig"]),
                "n_channels": int(dlf_s30.loc[ds, "n_channels"]),
                "n_classes_true": int(dlf_s30.loc[ds, "n_classes_true"]),
                "bg_fraction_actual": float(dlf_s30.loc[ds, "bg_fraction_actual"]),
                "distlagfuse_ari_all": dlf_v,
                "distlagfuse_outlier_f_star": float(dlf_s30.loc[ds, "outlier_f_star"]),
                "distlagfuse_background_f1": float(dlf_s30.loc[ds, "background_f1"]),
                "distlagfuse_background_leak": float(dlf_s30.loc[ds, "background_leak"]),
                "distlagfuse_abstain_share": float(dlf_s30.loc[ds, "abstain_share"]),
                "best_other_method": best_other_m,
                "best_other_ari_all": best_other_v,
                "delta_vs_best_other": float(dlf_v - best_other_v),
            }
        )

    singletons_analysis = {
        "distlagfuse_vs_distlabellagfuse_ari_all": paired_wilcoxon(
            dlf_s30["ari_all"].to_numpy(), dllf_s30["ari_all"].to_numpy()
        ),
        "distlagfuse_vs_distlabellagfuse_f_star": paired_wilcoxon(
            dlf_s30["outlier_f_star"].to_numpy(), dllf_s30["outlier_f_star"].to_numpy()
        ),
        "distlagfuse_vs_all_grid": vs_all_grid,
        "wins_vs_best_other_grid": int(sum(1 for r in per_dataset_30pct if r["delta_vs_best_other"] > 0.0)),
        "per_dataset_30pct": per_dataset_30pct,
    }

    # 3b. Global & per-method completion / runtime summary (symmetric 7200s cap)
    rt_all = pd.to_numeric(df["runtime_sec"], errors="coerce")
    per_method_rt: list[dict[str, Any]] = []
    for m_id in ALL_9_METHODS:
        sub_m = df[df["method_id"] == m_id]
        ok_m = sub_m[sub_m["status"] == "ok"]
        rt_m = pd.to_numeric(sub_m["runtime_sec"], errors="coerce")
        ok_rt_m = pd.to_numeric(ok_m["runtime_sec"], errors="coerce").dropna()
        per_method_rt.append(
            {
                "method_id": m_id,
                "label": METHOD_LABELS.get(m_id, m_id),
                "n_total": int(len(sub_m)),
                "n_ok": int(len(ok_m)),
                "n_timeout": int((sub_m["status"] == "timeout").sum()),
                "n_error": int(sub_m["status"].isin(["error", "oom", "unavailable"]).sum()),
                "n_gt_600s": int((rt_m > 600.0).sum()),
                "n_ok_gt_600s": int(((sub_m["status"] == "ok") & (rt_m > 600.0)).sum()),
                "runtime_sec_median_ok": float(ok_rt_m.median()) if len(ok_rt_m) else None,
            }
        )
    runtime_summary = {
        "n_total": int(len(df)),
        "n_ok": int((df["status"] == "ok").sum()),
        "n_timeout": int((df["status"] == "timeout").sum()),
        "n_error": int(df["status"].isin(["error", "oom", "unavailable"]).sum()),
        "n_gt_600s": int((rt_all > 600.0).sum()),
        "n_ok_gt_600s": int(((df["status"] == "ok") & (rt_all > 600.0)).sum()),
        "n_timeout_gt_600s": int(((df["status"] == "timeout") & (rt_all > 600.0)).sum()),
        "n_gt_7200s": int((rt_all > 7200.0).sum()),
        "max_runtime_sec_ok": float(pd.to_numeric(df[df["status"] == "ok"]["runtime_sec"], errors="coerce").max()),
        "per_method": per_method_rt,
    }

    # 4. Plots
    _plot_degradation_curves(df, FIGURES_DIR / "degradation_curves")
    _plot_singletons_deep_dive(df, FIGURES_DIR / "singletons_deep_dive")

    stats_payload = {
        "runtime_summary": runtime_summary,
        "cd_bg30": cd_results,
        "cd_bg30_intersection": cd_intersection,
        "cd_bg50_7methods": cd_bg50,
        "grid_summary": grid_summary,
        "singletons_analysis": singletons_analysis,
    }
    with (RESULTS_DIR / "stats_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(stats_payload, fh, indent=2, allow_nan=False)
    return stats_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Public UEA with background benchmark")
    parser.add_argument("--outer-workers", type=int, default=4)
    parser.add_argument("--timeout-sec", type=float, default=600.0)
    parser.add_argument("--pass2-timeout-sec", type=float, default=7200.0)
    parser.add_argument("--skip-pass2", action="store_true", help="Skip 7200s retry pass (debug)")
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Recompute stats_summary.json and figures from existing results/summary.csv",
    )
    args = parser.parse_args(argv)

    if args.analyze_only:
        csv_path = RESULTS_DIR / "summary.csv"
        df = pd.read_csv(csv_path)
        stats_payload = analyze_and_plot(df)
        print(f"Re-analyzed {csv_path} ({len(df)} records).", flush=True)
        return 0

    datasets = UEA_PUBLIC_CORE
    print(
        f"Pre-loading {len(datasets)} Core Public UEA datasets, OOD donors, "
        f"and Public UEA singleton pool (allow_holdout3=False)...",
        flush=True,
    )
    loaded, singleton_pools = _load_resources(datasets)

    records = _run_two_stage(
        datasets,
        loaded,
        singleton_pools,
        outer_workers=args.outer_workers,
        pass1_timeout=args.timeout_sec,
        pass2_timeout=args.pass2_timeout_sec,
        skip_pass2=args.skip_pass2,
    )

    effective_timeout = float(
        args.pass2_timeout_sec if not args.skip_pass2 else args.timeout_sec
    )
    records = apply_timeout_cap(records, effective_timeout)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    saver = BenchmarkRunner(
        benchmark_id="uea_with_background",
        split="public",
        cache_dir=CACHE_DIR,
        timeout_sec=effective_timeout,
        outer_workers=args.outer_workers,
    )
    json_path, csv_path = saver.save_artifacts(RESULTS_DIR, records)
    print(f"Saved {json_path} and {csv_path} ({len(records)} records).", flush=True)

    df = pd.read_csv(csv_path)
    stats_payload = analyze_and_plot(df)

    print("\nSummary at bg_fraction = 0.30 (median ARI_all):")
    for bg_type in BG_TYPES:
        print(f"  [{bg_type}]")
        rows = [
            r
            for r in stats_payload["grid_summary"]
            if r["bg_type"] == bg_type and abs(r["bg_fraction_target"] - 0.30) < 1e-9
        ]
        for r in rows:
            ari_s = f"{r['ari_all_median']:.4f}" if r["ari_all_median"] is not None else "NaN"
            fst_s = f"{r['outlier_f_star_median']:.4f}" if r["outlier_f_star_median"] is not None else "NaN"
            print(
                f"    {r['method_id']:30s} ok={r['n_completed']:2d}/{r['n_total']:2d} "
                f"ari_all={ari_s} F*={fst_s}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
