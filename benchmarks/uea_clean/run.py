"""Clean multivariate UEA benchmark (PROTOCOL.md §3.2, §6.4, §7).

Evaluates DistFuse (frozen v0.4.1 default + diagnostics) against partition-based,
feature-based, and graph/fusion baselines on all 18 Public UEA datasets (14 Core +
4 Extreme) with strict anti-leakage (``allow_holdout3=False``), single-threaded
BLAS/OpenMP/Numba, subprocess isolation (``timeout_sec=600.0``), and resumable
disk caching.

Parts:
1. Main clean UEA benchmark (18 Public UEA, ``bg_type="none"``, ``seed=0``) in
   both ``mode="unknown_k"`` (primary) and ``mode="oracle_k"`` (ceiling).
2. Stage 2 lag ablation on 14 Core UEA: ``lag=None`` vs ``lag="auto"`` vs
   ``lag="auto_tune"`` (``candidate_lags=(0, 3, 10, 25)``).
3. Scale stress test on 14 Core UEA (``apply_scale_stress``, ``SCALE_SEED_PUBLIC=404``).
4. Friedman + Wilcoxon-Holm post-hoc analysis, CD diagrams, and summary plots.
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

from benchmarks.common.background import apply_scale_stress
from benchmarks.common.baselines_ts import TS_BASELINE_METHODS
from benchmarks.common.datasets import (
    SCALE_SEED_PUBLIC,
    UEA_PUBLIC,
    UEA_PUBLIC_CORE,
    UEA_PUBLIC_EXTREME,
    load_uea,
)
from benchmarks.common.runner import BenchmarkRunner, apply_timeout_cap
from benchmarks.common.stats import (
    friedman_wilcoxon_holm,
    paired_wilcoxon,
    plot_cd_diagram,
)
from distfuse.distances import SpearmanDistance

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = BENCH_DIR / "cache"
TMP_DIR = CACHE_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
for _tmp_var in ("TMPDIR", "TEMP", "TMP"):
    os.environ[_tmp_var] = str(TMP_DIR)

UNKNOWN_K_METHODS: list[tuple[str, str]] = [
    ("distlagfuse_plscan_dist_assign", "assign"),
    ("distlagfuse_plscan_size_assign", "assign"),
    ("distlabellagfuse_plscan_dist_assign", "assign"),
    ("kmeans_znorm", "none"),
    ("kshape", "none"),
    ("kasba", "none"),
    ("catch22_plscan", "assign"),
    ("scattering_plscan", "assign"),
    ("snf_cluster", "assign"),
    ("knn_leiden", "assign"),
]

ORACLE_K_METHODS: list[tuple[str, str]] = [
    ("kmeans_znorm", "none"),
    ("kshape", "none"),
    ("kasba", "none"),
    ("kmedoids_dtw", "none"),
    ("kmedoids_msm", "none"),
]

SCALE_STRESS_METHODS: list[tuple[str, str]] = [
    ("distlagfuse_plscan_dist_assign", "assign"),
    ("kmeans_znorm", "none"),
    ("kshape", "none"),
    ("catch22_plscan", "assign"),
]

STAGE2_LAG_METHODS: dict[str, dict[str, Any]] = {
    "lag_none": {
        "method_id": "distlagfuse_plscan_dist_assign_noshift",
        "method_kwargs": {
            "stage2": SpearmanDistance(lag=None, denoise_window=7, preprocess=None)
        },
    },
    "lag_auto": {
        "method_id": "distlagfuse_plscan_dist_assign",
        "method_kwargs": None,
    },
    "lag_auto_tune": {
        "method_id": "distlagfuse_plscan_dist_assign_autotune",
        "method_kwargs": {
            "stage2": SpearmanDistance(
                lag="auto_tune",
                denoise_window=7,
                preprocess=None,
                candidate_lags=(0, 3, 10, 25),
            )
        },
    },
}

METHOD_LABELS: dict[str, str] = {
    "distlagfuse_plscan_dist_assign": "DistLagFuse (PLSCAN-dist)",
    "distlagfuse_plscan_size_assign": "DistLagFuse (PLSCAN-size)",
    "distlabellagfuse_plscan_dist_assign": "DistLabelLagFuse (PLSCAN-dist)",
    "kmeans_znorm": "k-means (z-norm)",
    "kshape": "k-Shape",
    "kasba": "KASBA",
    "kmedoids_dtw": "k-medoids (DTW)",
    "kmedoids_msm": "k-medoids (MSM)",
    "catch22_plscan": "catch22 + PLSCAN",
    "scattering_plscan": "Scattering + PLSCAN",
    "snf_cluster": "SNF + PLSCAN",
    "knn_leiden": "kNN + Leiden",
}


def _load_public_uea(datasets: tuple[str, ...]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in datasets:
        bundle = load_uea(name, allow_holdout3=False)
        loaded[name] = (bundle.X, bundle.y)
    return loaded


def _build_tasks(
    loaded: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    skip_extreme: bool = False,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    main_datasets = UEA_PUBLIC_CORE if skip_extreme else UEA_PUBLIC

    # Part 1: Main clean UEA benchmark (18 Public UEA, bg_type="none", seed=0)
    for ds_name in main_datasets:
        X, y = loaded[ds_name]
        for method_id, noise_mode in UNKNOWN_K_METHODS:
            tasks.append(
                {
                    "X": X,
                    "y_true": y,
                    "dataset_id": ds_name,
                    "method_id": method_id,
                    "bg_type": "none",
                    "bg_fraction_target": 0.0,
                    "scale_stress": False,
                    "seed": 0,
                    "mode": "unknown_k",
                    "noise_mode": noise_mode,
                }
            )
        for method_id, noise_mode in ORACLE_K_METHODS:
            tasks.append(
                {
                    "X": X,
                    "y_true": y,
                    "dataset_id": ds_name,
                    "method_id": method_id,
                    "bg_type": "none",
                    "bg_fraction_target": 0.0,
                    "scale_stress": False,
                    "seed": 0,
                    "mode": "oracle_k",
                    "noise_mode": noise_mode,
                }
            )

    # Part 2: Stage 2 lag comparison on 14 Core UEA (lag=None and lag="auto_tune";
    # lag="auto" is already run in Part 1 as distlagfuse_plscan_dist_assign)
    for ds_name in UEA_PUBLIC_CORE:
        X, y = loaded[ds_name]
        for key in ("lag_none", "lag_auto_tune"):
            cfg = STAGE2_LAG_METHODS[key]
            tasks.append(
                {
                    "X": X,
                    "y_true": y,
                    "dataset_id": ds_name,
                    "method_id": cfg["method_id"],
                    "method_kwargs": cfg["method_kwargs"],
                    "bg_type": "none",
                    "bg_fraction_target": 0.0,
                    "scale_stress": False,
                    "seed": 0,
                    "mode": "unknown_k",
                    "noise_mode": "assign",
                }
            )

    # Part 3: Scale stress test on 14 Core UEA (SCALE_SEED_PUBLIC = 404)
    for ds_name in UEA_PUBLIC_CORE:
        X, y = loaded[ds_name]
        X_scaled = apply_scale_stress(X, seed=SCALE_SEED_PUBLIC)
        for method_id, noise_mode in SCALE_STRESS_METHODS:
            tasks.append(
                {
                    "X": X_scaled,
                    "y_true": y,
                    "dataset_id": ds_name,
                    "method_id": method_id,
                    "bg_type": "none",
                    "bg_fraction_target": 0.0,
                    "scale_stress": True,
                    "seed": 0,
                    "mode": "unknown_k",
                    "noise_mode": noise_mode,
                }
            )

    return tasks


def _records_to_pivot(
    df: pd.DataFrame,
    *,
    datasets: tuple[str, ...],
    methods: list[str],
    metric: str,
    mode: str,
    scale_stress: bool = False,
) -> pd.DataFrame:
    sub = df[
        (df["mode"] == mode)
        & (df["scale_stress"] == scale_stress)
        & (df["dataset_id"].isin(datasets))
        & (df["method_id"].isin(methods))
    ].copy()
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    piv = sub.pivot(index="dataset_id", columns="method_id", values=metric)
    piv = piv.reindex(index=list(datasets), columns=methods)
    piv.columns = [METHOD_LABELS.get(c, c) for c in piv.columns]
    return piv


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


def _plot_lag_ablation(lag_df: pd.DataFrame, out_path: Path) -> None:
    order = ["lag=None", "lag=\"auto\"", "lag=\"auto_tune\""]
    colors = ["#64748B", "#0072B2", "#009E73"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=200)
    data_ari = [lag_df[col].dropna().to_numpy() for col in order]
    bp1 = ax1.boxplot(data_ari, tick_labels=order, patch_artist=True, widths=0.5)
    for patch, c in zip(bp1["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
    for idx, vals in enumerate(data_ari, start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax1.scatter(np.full(len(vals), idx) + jitter, vals, color=colors[idx - 1], s=24, zorder=3)
    ax1.set_ylabel("ARI (strict)")
    ax1.set_title("Stage 2 Lag Ablation (14 Core UEA)")
    ax1.grid(axis="y", alpha=0.25)

    # Paired delta vs lag=None
    d_auto = lag_df['lag="auto"'] - lag_df["lag=None"]
    d_tune = lag_df['lag="auto_tune"'] - lag_df["lag=None"]
    y_pos = np.arange(len(lag_df))
    ax2.barh(y_pos - 0.18, d_auto, height=0.34, color="#0072B2", alpha=0.85, label='lag="auto" − None')
    ax2.barh(y_pos + 0.18, d_tune, height=0.34, color="#009E73", alpha=0.85, label='lag="auto_tune" − None')
    ax2.axvline(0.0, color="#111827", lw=1.0, ls="--")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(lag_df.index, fontsize=8)
    ax2.set_xlabel("Δ ARI vs lag=None")
    ax2.set_title("Per-Dataset Δ ARI vs lag=None")
    ax2.legend(fontsize=8, loc="best")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def _plot_scale_stress(stress_df: pd.DataFrame, out_path: Path) -> None:
    methods = [m for m, _ in SCALE_STRESS_METHODS]
    labels = [METHOD_LABELS[m] for m in methods]
    unscaled_meds = [float(stress_df[(m, "unscaled")].median()) for m in methods]
    stressed_meds = [float(stress_df[(m, "stressed")].median()) for m in methods]

    x = np.arange(len(methods))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=200)
    b1 = ax.bar(x - width / 2, unscaled_meds, width, label="Unscaled", color="#0072B2", alpha=0.85)
    b2 = ax.bar(x + width / 2, stressed_meds, width, label="Scale-stressed (10^U[-2,2])", color="#D55E00", alpha=0.85)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Median ARI (14 Core UEA)")
    ax.set_ylim(0.0, min(1.05, max(unscaled_meds + stressed_meds) + 0.12))
    ax.set_title("Scale-Stress Invariance (14 Core UEA, seed=404)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def analyze_and_plot(df: pd.DataFrame) -> dict[str, Any]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    unknown_methods = [m for m, _ in UNKNOWN_K_METHODS]
    oracle_methods = [m for m, _ in ORACLE_K_METHODS]

    # 1. CD diagrams & Friedman/Wilcoxon-Holm tests
    piv_unk_ari_all = _records_to_pivot(
        df, datasets=UEA_PUBLIC, methods=unknown_methods, metric="ari_strict", mode="unknown_k"
    )
    piv_unk_ari_core = _records_to_pivot(
        df, datasets=UEA_PUBLIC_CORE, methods=unknown_methods, metric="ari_strict", mode="unknown_k"
    )
    piv_unk_pf1_all = _records_to_pivot(
        df, datasets=UEA_PUBLIC, methods=unknown_methods, metric="pair_f1", mode="unknown_k"
    )
    piv_ora_ari_all = _records_to_pivot(
        df, datasets=UEA_PUBLIC, methods=oracle_methods, metric="ari_strict", mode="oracle_k"
    )
    piv_ora_ari_core = _records_to_pivot(
        df, datasets=UEA_PUBLIC_CORE, methods=oracle_methods, metric="ari_strict", mode="oracle_k"
    )

    cd_unk_ari_res = plot_cd_diagram(
        piv_unk_ari_all,
        FIGURES_DIR / "cd_uea_clean_unknown_k_ari.png",
        title="Clean Public UEA (unknown_k, ARI)",
        nan_policy="penalize",
    )
    plot_cd_diagram(
        piv_unk_ari_all,
        FIGURES_DIR / "cd_uea_clean_unknown_k_ari.svg",
        title="Clean Public UEA (unknown_k, ARI)",
        nan_policy="penalize",
    )
    cd_unk_pf1_res = plot_cd_diagram(
        piv_unk_pf1_all,
        FIGURES_DIR / "cd_uea_clean_unknown_k_pairf1.png",
        title="Clean Public UEA (unknown_k, Pair F1)",
        nan_policy="penalize",
    )
    cd_ora_ari_res = plot_cd_diagram(
        piv_ora_ari_all,
        FIGURES_DIR / "cd_uea_clean_oracle_k_ari.png",
        title="Clean Public UEA (oracle_k, ARI)",
        nan_policy="penalize",
    )

    core_unk_ari_res = friedman_wilcoxon_holm(piv_unk_ari_core, nan_policy="drop")
    core_ora_ari_res = friedman_wilcoxon_holm(piv_ora_ari_core, nan_policy="drop")

    # 2. Per-method summary across Core 14 and All 18
    method_summaries: dict[str, list[dict[str, Any]]] = {"unknown_k": [], "oracle_k": []}
    for mode_name, m_list in (("unknown_k", unknown_methods), ("oracle_k", oracle_methods)):
        for m_id in m_list:
            sub_all = df[(df["mode"] == mode_name) & (~df["scale_stress"]) & (df["method_id"] == m_id) & (df["dataset_id"].isin(UEA_PUBLIC))]
            sub_core = sub_all[sub_all["dataset_id"].isin(UEA_PUBLIC_CORE)]
            ok_all = sub_all[sub_all["status"] == "ok"]
            ok_core = sub_core[sub_core["status"] == "ok"]
            ari_all_vals = pd.to_numeric(ok_all["ari_strict"], errors="coerce").dropna()
            ari_core_vals = pd.to_numeric(ok_core["ari_strict"], errors="coerce").dropna()
            pf1_core_vals = pd.to_numeric(ok_core["pair_f1"], errors="coerce").dropna()
            rt_core_vals = pd.to_numeric(ok_core["runtime_sec"], errors="coerce").dropna()
            method_summaries[mode_name].append(
                {
                    "method_id": m_id,
                    "label": METHOD_LABELS.get(m_id, m_id),
                    "n_completed_all": int(len(ok_all)),
                    "n_total_all": int(len(sub_all)),
                    "n_completed_core": int(len(ok_core)),
                    "n_total_core": int(len(sub_core)),
                    "core_ari_median": float(ari_core_vals.median()) if len(ari_core_vals) else None,
                    "core_ari_iqr": float(np.percentile(ari_core_vals, 75) - np.percentile(ari_core_vals, 25)) if len(ari_core_vals) else None,
                    "core_pair_f1_median": float(pf1_core_vals.median()) if len(pf1_core_vals) else None,
                    "core_runtime_median": float(rt_core_vals.median()) if len(rt_core_vals) else None,
                    "all_ari_median_ok": float(ari_all_vals.median()) if len(ari_all_vals) else None,
                }
            )

    # 3. Stage 2 lag ablation (14 Core UEA)
    lag_sub = df[
        (df["mode"] == "unknown_k")
        & (~df["scale_stress"])
        & (df["dataset_id"].isin(UEA_PUBLIC_CORE))
        & (df["method_id"].isin([v["method_id"] for v in STAGE2_LAG_METHODS.values()]))
    ].copy()
    lag_sub["ari_strict"] = pd.to_numeric(lag_sub["ari_strict"], errors="coerce")
    lag_piv = lag_sub.pivot(index="dataset_id", columns="method_id", values="ari_strict").reindex(
        index=list(UEA_PUBLIC_CORE)
    )
    lag_df = pd.DataFrame(
        {
            "lag=None": lag_piv[STAGE2_LAG_METHODS["lag_none"]["method_id"]],
            'lag="auto"': lag_piv[STAGE2_LAG_METHODS["lag_auto"]["method_id"]],
            'lag="auto_tune"': lag_piv[STAGE2_LAG_METHODS["lag_auto_tune"]["method_id"]],
        },
        index=list(UEA_PUBLIC_CORE),
    )
    _plot_lag_ablation(lag_df, FIGURES_DIR / "uea_clean_stage2_lag_ablation.png")
    lag_stats = {
        "medians": {col: float(lag_df[col].median()) for col in lag_df.columns},
        "iqrs": {col: float(np.percentile(lag_df[col], 75) - np.percentile(lag_df[col], 25)) for col in lag_df.columns},
        "wilcoxon_auto_vs_none": paired_wilcoxon(lag_df['lag="auto"'].to_numpy(), lag_df["lag=None"].to_numpy()),
        "wilcoxon_autotune_vs_none": paired_wilcoxon(lag_df['lag="auto_tune"'].to_numpy(), lag_df["lag=None"].to_numpy()),
        "wilcoxon_autotune_vs_auto": paired_wilcoxon(lag_df['lag="auto_tune"'].to_numpy(), lag_df['lag="auto"'].to_numpy()),
    }

    # 4. Scale stress test (14 Core UEA)
    stress_cols: dict[tuple[str, str], pd.Series] = {}
    stress_summary: list[dict[str, Any]] = []
    for m_id, _ in SCALE_STRESS_METHODS:
        un_s = (
            df[(df["mode"] == "unknown_k") & (~df["scale_stress"]) & (df["method_id"] == m_id) & (df["dataset_id"].isin(UEA_PUBLIC_CORE))]
            .set_index("dataset_id")["ari_strict"]
            .reindex(list(UEA_PUBLIC_CORE))
        )
        st_s = (
            df[(df["mode"] == "unknown_k") & (df["scale_stress"]) & (df["method_id"] == m_id) & (df["dataset_id"].isin(UEA_PUBLIC_CORE))]
            .set_index("dataset_id")["ari_strict"]
            .reindex(list(UEA_PUBLIC_CORE))
        )
        un_v = pd.to_numeric(un_s, errors="coerce")
        st_v = pd.to_numeric(st_s, errors="coerce")
        stress_cols[(m_id, "unscaled")] = un_v
        stress_cols[(m_id, "stressed")] = st_v
        diff = st_v - un_v
        stress_summary.append(
            {
                "method_id": m_id,
                "label": METHOD_LABELS.get(m_id, m_id),
                "unscaled_median": float(un_v.median()),
                "stressed_median": float(st_v.median()),
                "median_delta": float(diff.median()),
                "max_abs_delta": float(diff.abs().max()),
            }
        )
    stress_df = pd.DataFrame(stress_cols, index=list(UEA_PUBLIC_CORE))
    _plot_scale_stress(stress_df, FIGURES_DIR / "uea_clean_scale_stress.png")

    stats_payload = {
        "cd_unknown_k_ari_all18": _summarize_stats_dict(cd_unk_ari_res),
        "cd_unknown_k_ari_core14": _summarize_stats_dict(core_unk_ari_res),
        "cd_unknown_k_pairf1_all18": _summarize_stats_dict(cd_unk_pf1_res),
        "cd_oracle_k_ari_all18": _summarize_stats_dict(cd_ora_ari_res),
        "cd_oracle_k_ari_core14": _summarize_stats_dict(core_ora_ari_res),
        "method_summaries": method_summaries,
        "stage2_lag_ablation": lag_stats,
        "scale_stress": stress_summary,
    }
    with (RESULTS_DIR / "stats_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(stats_payload, fh, indent=2, allow_nan=False)
    return stats_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run clean Public UEA benchmark")
    parser.add_argument("--outer-workers", type=int, default=4)
    parser.add_argument("--timeout-sec", type=float, default=600.0)
    parser.add_argument(
        "--retry-timeout-sec",
        type=float,
        default=7200.0,
        help="Pass-2 timeout in seconds for Pass-1 timeout tasks (0 to disable)",
    )
    parser.add_argument("--skip-extreme", action="store_true", help="Run only 14 Core datasets (debug)")
    args = parser.parse_args(argv)

    datasets = UEA_PUBLIC_CORE if args.skip_extreme else UEA_PUBLIC
    print(f"Loading {len(datasets)} Public UEA datasets (allow_holdout3=False)...", flush=True)
    loaded = _load_public_uea(datasets)

    tasks = _build_tasks(loaded, skip_extreme=args.skip_extreme)
    print(
        f"Pass 1: running {len(tasks)} tasks (outer_workers={args.outer_workers}, timeout={args.timeout_sec}s)...",
        flush=True,
    )

    runner = BenchmarkRunner(
        benchmark_id="uea_clean",
        split="public",
        cache_dir=CACHE_DIR,
        timeout_sec=args.timeout_sec,
        outer_workers=args.outer_workers,
    )
    with threadpool_limits(limits=1):
        records = runner.run_many(tasks)

    # Pass 2: re-run only Pass-1 timeouts that have not already exhausted retry_timeout_sec (PROTOCOL.md §7.3)
    timeout_indices = [
        i for i, r in enumerate(records)
        if r.get("status") == "timeout"
        and float((r.get("metrics") or {}).get("runtime_sec") or 0.0) < float(args.retry_timeout_sec) - 1.0
    ]
    if args.retry_timeout_sec > 0 and timeout_indices:
        print(
            f"Pass 2: retrying {len(timeout_indices)} timeout tasks with timeout={args.retry_timeout_sec}s...",
            flush=True,
        )
        retry_tasks: list[dict[str, Any]] = []
        for idx in timeout_indices:
            t = dict(tasks[idx])
            t["rerun_errors"] = True
            t["timeout_sec"] = float(args.retry_timeout_sec)
            if t["method_id"] in TS_BASELINE_METHODS:
                mk = dict(t.get("method_kwargs") or {})
                mk["timeout_sec"] = float(args.retry_timeout_sec)
                t["method_kwargs"] = mk
            retry_tasks.append(t)

        retry_runner = BenchmarkRunner(
            benchmark_id="uea_clean",
            split="public",
            cache_dir=CACHE_DIR,
            timeout_sec=args.retry_timeout_sec,
            outer_workers=args.outer_workers,
        )
        with threadpool_limits(limits=1):
            retry_records = retry_runner.run_many(retry_tasks)
        for idx, rec in zip(timeout_indices, retry_records):
            records[idx] = rec

    effective_timeout = float(
        args.retry_timeout_sec if args.retry_timeout_sec > 0 else args.timeout_sec
    )
    records = apply_timeout_cap(records, effective_timeout)
    artifact_runner = BenchmarkRunner(
        benchmark_id="uea_clean",
        split="public",
        cache_dir=CACHE_DIR,
        timeout_sec=effective_timeout,
        outer_workers=args.outer_workers,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = artifact_runner.save_artifacts(RESULTS_DIR, records)
    print(f"Saved {json_path} and {csv_path} ({len(records)} records).", flush=True)

    df = pd.read_csv(csv_path)
    stats_payload = analyze_and_plot(df)
    print("Unknown-k Core 14 medians:")
    for row in stats_payload["method_summaries"]["unknown_k"]:
        print(
            f"  {row['method_id']:38s} ok={row['n_completed_all']}/{row['n_total_all']} "
            f"CoreARI={row['core_ari_median']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
