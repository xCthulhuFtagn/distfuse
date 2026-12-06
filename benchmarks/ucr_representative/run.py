#!/usr/bin/env python3
"""Benchmark runner for Representative UCR Suite (Phase 3, Task 3.3).

Implements ``benchmarks/PROTOCOL.md`` §4.1, §6, §7 using ONLY ``UCR_PUBLIC``
(34 datasets) and ``DONORS_UCR_PUBLIC`` (12 datasets) with ``allow_holdout3=False``.

Experimental scope (all 4 parts):
1. Clean UCR slice (34 datasets, ``bg_type="none"``, ``noise_mode="assign"``, ``seed=0``):
   - ``mode="unknown_k"``: ``distlagfuse_plscan_dist_assign`` (frozen default),
     ``distlagfuse_plscan_size_assign`` (diagnostic), ``kmeans_znorm``, ``kshape``,
     ``kasba``, ``catch22_plscan``.
   - ``mode="oracle_k"``: ``kmeans_znorm``, ``kshape``, ``kasba``, ``kmedoids_dtw``.
2. UCR + 30% Background slice (34 datasets, ``bg_fraction=0.30``,
   ``bg_type in ("ood", "iaaft")``):
   - Scalable methods (3 seeds ``[101, 202, 303]``):
     ``distlagfuse_plscan_dist_lr``, ``catch22_plscan``, ``catch22_hdbscan``,
     ``kmeans_znorm`` (``unknown_k``).
   - Heavy methods (``kshape``, ``kasba``, ``unknown_k``): canonical ``seed=101``
     across all 34 datasets (using the 8-point ``unknown_k`` grid per PROTOCOL.md §7.2).
3. Validation cross-check vs published ``tsml-eval`` (``KASBA`` / ``k-Shape`` / ``k-AVG``)
   on the 4 anchor datasets (``ACSF1``, ``OSULeaf``, ``ArrowHead``, ``GunPoint``)
   and all overlapping ``UCR_PUBLIC`` datasets.
4. Statistical analysis (Friedman + Wilcoxon-Holm + CD diagrams) and Spearman
   correlation / regime breakdown of DistFuse ``ΔARI`` vs ``(N, T, K)``.

Two-stage timeout policy (``PROTOCOL.md`` §7.3):
- Pass 1: ``timeout_sec=600.0`` across all tasks.
- Pass 2: automatically re-runs any ``status=="timeout"`` tasks with
  ``timeout_sec=7200.0`` and ``rerun_errors=True`` (passing ``timeout_sec=7200.0``
  to ``baselines_ts`` as well) so no unresolved 600s timeouts remain.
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
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.common.background import inject_background, load_ood_donor
from benchmarks.common.baselines_ts import TS_BASELINE_METHODS
from benchmarks.common.datasets import (
    DEFAULT_DATA_DIR,
    INJECTION_SEEDS_PUBLIC,
    UCR_PUBLIC,
    assert_not_holdout3,
    load_ucr,
)
from benchmarks.common.runner import (
    BenchmarkRunner,
    apply_timeout_cap,
    make_cache_key,
    write_metrics_json,
    write_summary_csv,
)
from benchmarks.common.stats import friedman_wilcoxon_holm, plot_cd_diagram

BENCHMARK_ID = "ucr_representative"
SPLIT = "public"

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = BENCH_DIR / "cache"
TMP_DIR = CACHE_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP_DIR)
PUBLISHED_DIR = CACHE_DIR / "published"

TSML_BASE_URL = (
    "https://raw.githubusercontent.com/time-series-machine-learning/kasba-clustering-2026/"
    "main/results/combined"
)

# Fallback published tsml-eval numbers verified in experiments/benchmarks/ucr_bundled.ipynb
ANCHOR_TSML_FALLBACK: dict[str, dict[str, float]] = {
    "ACSF1": {"tsml_kasba": 0.220, "tsml_kshape": 0.146, "tsml_kmeans": 0.167},
    "OSULeaf": {"tsml_kasba": 0.310, "tsml_kshape": 0.262, "tsml_kmeans": 0.145},
    "ArrowHead": {"tsml_kasba": 0.234, "tsml_kshape": 0.193, "tsml_kmeans": 0.196},
}
ANCHOR_DATASETS: tuple[str, ...] = ("ACSF1", "OSULeaf", "ArrowHead", "GunPoint")

CLEAN_UNKNOWN_K_METHODS: tuple[str, ...] = (
    "distlagfuse_plscan_dist_assign",
    "distlagfuse_plscan_size_assign",
    "kmeans_znorm",
    "kshape",
    "kasba",
    "catch22_plscan",
)

CLEAN_ORACLE_K_METHODS: tuple[str, ...] = (
    "kmeans_znorm",
    "kshape",
    "kasba",
    "kmedoids_dtw",
)

BG_SCALABLE_METHODS: tuple[tuple[str, str], ...] = (
    ("distlagfuse_plscan_dist_lr", "background"),
    ("catch22_plscan", "background"),
    ("catch22_hdbscan", "background"),
    ("kmeans_znorm", "assign"),
)

BG_HEAVY_METHODS: tuple[tuple[str, str], ...] = (
    ("kshape", "assign"),
    ("kasba", "assign"),
)

METHOD_LABELS: dict[str, str] = {
    "distlagfuse_plscan_dist_assign": "DistLagFuse (dist)",
    "distlagfuse_plscan_size_assign": "DistLagFuse (size)",
    "distlagfuse_plscan_dist_lr": "DistLagFuse (dist+LR)",
    "catch22_plscan": "catch22+PLSCAN",
    "catch22_hdbscan": "catch22+HDBSCAN",
    "kmeans_znorm": "k-means (z-norm)",
    "kshape": "k-Shape",
    "kasba": "KASBA",
    "kmedoids_dtw": "k-medoids (DTW)",
}

PALETTE: dict[str, str] = {
    "distlagfuse_plscan_dist_assign": "#0072B2",
    "distlagfuse_plscan_dist_lr": "#0072B2",
    "distlagfuse_plscan_size_assign": "#56B4E9",
    "catch22_plscan": "#009E73",
    "catch22_hdbscan": "#E69F00",
    "kmeans_znorm": "#CC79A7",
    "kshape": "#D55E00",
    "kasba": "#7B4BC4",
    "kmedoids_dtw": "#4B5563",
}


def _build_tasks_for_dataset(ds_name: str, *, pass_timeout: float) -> list[dict[str, Any]]:
    """Build all Part 1 + Part 2 tasks for a single UCR_PUBLIC dataset."""
    assert_not_holdout3(ds_name, allow_holdout3=False)
    bundle = load_ucr(ds_name, allow_holdout3=False)
    n_sig, length, _ = bundle.X.shape
    tasks: list[dict[str, Any]] = []

    def _mk_task(
        *,
        X: np.ndarray,
        y: np.ndarray,
        bg_type: str,
        bg_fraction: float,
        seed: int,
        method_id: str,
        mode: str,
        noise_mode: str,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        if method_id in TS_BASELINE_METHODS and pass_timeout != 600.0:
            kw["timeout_sec"] = float(pass_timeout)
        return {
            "X": X,
            "y_true": y,
            "dataset_id": ds_name,
            "split": SPLIT,
            "method_id": method_id,
            "method_kwargs": kw,
            "bg_type": bg_type,
            "bg_fraction_target": float(bg_fraction),
            "scale_stress": False,
            "seed": int(seed),
            "mode": mode,
            "noise_mode": noise_mode,
        }

    # Part 1: Clean UCR slice (seed=0, noise_mode="assign")
    for m_id in CLEAN_UNKNOWN_K_METHODS:
        tasks.append(
            _mk_task(
                X=bundle.X,
                y=bundle.y,
                bg_type="none",
                bg_fraction=0.0,
                seed=0,
                method_id=m_id,
                mode="unknown_k",
                noise_mode="assign",
            )
        )
    for m_id in CLEAN_ORACLE_K_METHODS:
        tasks.append(
            _mk_task(
                X=bundle.X,
                y=bundle.y,
                bg_type="none",
                bg_fraction=0.0,
                seed=0,
                method_id=m_id,
                mode="oracle_k",
                noise_mode="assign",
            )
        )

    # Part 2: UCR + 30% Background slice (ood & iaaft)
    donor_X = load_ood_donor(ds_name, target_length=length, allow_holdout3=False)
    heavy_seeds = [INJECTION_SEEDS_PUBLIC[0]]

    for bg_type in ("ood", "iaaft"):
        for seed in INJECTION_SEEDS_PUBLIC:
            X_mix, y_mix, _ = inject_background(
                bundle.X,
                bundle.y,
                bg_type=bg_type,
                bg_fraction=0.30,
                seed=int(seed),
                donor_X=donor_X if bg_type == "ood" else None,
            )
            for m_id, n_mode in BG_SCALABLE_METHODS:
                tasks.append(
                    _mk_task(
                        X=X_mix,
                        y=y_mix,
                        bg_type=bg_type,
                        bg_fraction=0.30,
                        seed=int(seed),
                        method_id=m_id,
                        mode="unknown_k",
                        noise_mode=n_mode,
                    )
                )
            if seed in heavy_seeds:
                for m_id, n_mode in BG_HEAVY_METHODS:
                    tasks.append(
                        _mk_task(
                            X=X_mix,
                            y=y_mix,
                            bg_type=bg_type,
                            bg_fraction=0.30,
                            seed=int(seed),
                            method_id=m_id,
                            mode="unknown_k",
                            noise_mode=n_mode,
                        )
                    )
    return tasks


def _build_single_mix(ds_name: str, bg_type: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct (X, y) for a single (dataset, bg_type, seed) during Pass 2 retry."""
    assert_not_holdout3(ds_name, allow_holdout3=False)
    bundle = load_ucr(ds_name, allow_holdout3=False)
    if bg_type == "none":
        return bundle.X, bundle.y
    donor_X = (
        load_ood_donor(ds_name, target_length=bundle.X.shape[1], allow_holdout3=False)
        if bg_type == "ood"
        else None
    )
    X_mix, y_mix, _ = inject_background(
        bundle.X,
        bundle.y,
        bg_type=bg_type,
        bg_fraction=0.30,
        seed=int(seed),
        donor_X=donor_X,
    )
    return X_mix, y_mix


def _record_key(rec: dict[str, Any]) -> str:
    return make_cache_key(
        dataset_id=rec["dataset_id"],
        bg_type=rec["bg_type"],
        bg_fraction_target=rec["bg_fraction_target"],
        scale_stress=rec["scale_stress"],
        seed=rec["seed"],
        method_id=rec["method_id"],
        mode=rec["mode"],
        noise_mode=rec["noise_mode"],
    )


def _fetch_tsml_published() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Download or load cached tsml-eval published ARI tables (filtered strictly to UCR_PUBLIC)."""
    PUBLISHED_DIR.mkdir(parents=True, exist_ok=True)
    allowed = list(UCR_PUBLIC)
    files = {
        "kshape_cmp": (
            PUBLISHED_DIR / "kasba_kshape_compare_ari_public.csv",
            f"{TSML_BASE_URL}/k-shape-compare/ari_mean.csv",
        ),
        "sec51": (
            PUBLISHED_DIR / "kasba_section51_ari_public.csv",
            f"{TSML_BASE_URL}/section-5.1/ari_mean.csv",
        ),
    }
    dfs: dict[str, pd.DataFrame | None] = {}
    for key, (path, url) in files.items():
        if not path.exists():
            try:
                raw_df = pd.read_csv(url, index_col=0)
                filtered = raw_df.loc[raw_df.index.intersection(allowed)].copy()
                filtered.to_csv(path)
                dfs[key] = filtered
                continue
            except Exception as exc:
                print(f"[warn] Could not download tsml-eval {key}: {exc}")
                dfs[key] = None
                continue
        try:
            cached = pd.read_csv(path, index_col=0)
            dfs[key] = cached.loc[cached.index.intersection(allowed)].copy()
        except Exception as exc:
            print(f"[warn] Could not parse tsml-eval {key}: {exc}")
            dfs[key] = None
    return dfs["kshape_cmp"], dfs["sec51"]


def _build_tsml_crosscheck(df: pd.DataFrame) -> pd.DataFrame:
    """Compare our oracle_k ARI against published tsml-eval results."""
    pub_kshape, pub_sec51 = _fetch_tsml_published()
    clean_oracle = df[(df["bg_type"] == "none") & (df["mode"] == "oracle_k")].copy()
    clean_unk = df[(df["bg_type"] == "none") & (df["mode"] == "unknown_k")].copy()

    piv_oracle = clean_oracle.pivot(index="dataset_id", columns="method_id", values="ari_strict")
    piv_unk = clean_unk.pivot(index="dataset_id", columns="method_id", values="ari_strict")

    rows: list[dict[str, Any]] = []
    for ds_name in UCR_PUBLIC:
        in_anchor = ds_name in ANCHOR_DATASETS
        pub_kasba = np.nan
        pub_ks = np.nan
        pub_km = np.nan
        if pub_kshape is not None and ds_name in pub_kshape.index:
            if "KASBA" in pub_kshape.columns:
                pub_kasba = float(pub_kshape.loc[ds_name, "KASBA"])
            if "k-Shape" in pub_kshape.columns:
                pub_ks = float(pub_kshape.loc[ds_name, "k-Shape"])
            if "k-AVG" in pub_kshape.columns:
                pub_km = float(pub_kshape.loc[ds_name, "k-AVG"])
        if pub_sec51 is not None and ds_name in pub_sec51.index:
            if np.isnan(pub_kasba) and "KASBA" in pub_sec51.columns:
                pub_kasba = float(pub_sec51.loc[ds_name, "KASBA"])
            if np.isnan(pub_ks) and "k-Shape" in pub_sec51.columns:
                pub_ks = float(pub_sec51.loc[ds_name, "k-Shape"])
            if np.isnan(pub_km) and "Euclid" in pub_sec51.columns:
                pub_km = float(pub_sec51.loc[ds_name, "Euclid"])
        if ds_name in ANCHOR_TSML_FALLBACK:
            fb = ANCHOR_TSML_FALLBACK[ds_name]
            if np.isnan(pub_kasba):
                pub_kasba = fb["tsml_kasba"]
            if np.isnan(pub_ks):
                pub_ks = fb["tsml_kshape"]
            if np.isnan(pub_km):
                pub_km = fb["tsml_kmeans"]

        our_kasba = float(piv_oracle.loc[ds_name, "kasba"]) if ds_name in piv_oracle.index and "kasba" in piv_oracle.columns else np.nan
        our_ks = float(piv_oracle.loc[ds_name, "kshape"]) if ds_name in piv_oracle.index and "kshape" in piv_oracle.columns else np.nan
        our_km = float(piv_oracle.loc[ds_name, "kmeans_znorm"]) if ds_name in piv_oracle.index and "kmeans_znorm" in piv_oracle.columns else np.nan
        our_dtw = float(piv_oracle.loc[ds_name, "kmedoids_dtw"]) if ds_name in piv_oracle.index and "kmedoids_dtw" in piv_oracle.columns else np.nan
        our_df = float(piv_unk.loc[ds_name, "distlagfuse_plscan_dist_assign"]) if ds_name in piv_unk.index and "distlagfuse_plscan_dist_assign" in piv_unk.columns else np.nan

        if in_anchor or not (np.isnan(pub_kasba) and np.isnan(pub_ks) and np.isnan(pub_km)):
            rows.append(
                {
                    "dataset_id": ds_name,
                    "is_anchor": bool(in_anchor),
                    "our_kasba_oracle_k": our_kasba,
                    "tsml_kasba": pub_kasba,
                    "diff_kasba": our_kasba - pub_kasba if np.isfinite(our_kasba) and np.isfinite(pub_kasba) else np.nan,
                    "our_kshape_oracle_k": our_ks,
                    "tsml_kshape": pub_ks,
                    "diff_kshape": our_ks - pub_ks if np.isfinite(our_ks) and np.isfinite(pub_ks) else np.nan,
                    "our_kmeans_oracle_k": our_km,
                    "tsml_kmeans": pub_km,
                    "diff_kmeans": our_km - pub_km if np.isfinite(our_km) and np.isfinite(pub_km) else np.nan,
                    "our_kmedoids_dtw_oracle_k": our_dtw,
                    "our_distlagfuse_unknown_k": our_df,
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "tsml_crosscheck.csv", index=False)
    return out_df


def _run_stats_and_figures(df: pd.DataFrame, tsml_df: pd.DataFrame) -> dict[str, Any]:
    """Run Friedman + Wilcoxon-Holm + CD diagrams + intersection checks + (N, T, K) Spearman analysis."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    analysis: dict[str, Any] = {
        "cd_tests": {},
        "cd_tests_intersection": {},
        "spearman_ntk": {},
        "regimes": {},
    }

    def _run_cd(slice_name: str, piv: pd.DataFrame, title: str, fname: str) -> None:
        # Order columns cleanly with human-readable labels
        cols = [c for c in piv.columns if piv[c].notna().any()]
        piv_clean = piv[cols].rename(columns=METHOD_LABELS)
        nan_pol = "penalize" if piv_clean.isna().any().any() else "drop"
        res_svg = plot_cd_diagram(
            piv_clean,
            FIGURES_DIR / f"{fname}.svg",
            title=title,
            higher_is_better=True,
            method="wilcoxon_holm",
            nan_policy=nan_pol,
        )
        plot_cd_diagram(
            piv_clean,
            FIGURES_DIR / f"{fname}.png",
            title=title,
            higher_is_better=True,
            method="wilcoxon_holm",
            nan_policy=nan_pol,
        )
        pw = res_svg["pairwise"]
        analysis["cd_tests"][slice_name] = {
            "nan_policy": nan_pol,
            "friedman_stat": float(res_svg["friedman_stat"]),
            "friedman_p": float(res_svg["friedman_p"]),
            "nemenyi_cd": float(res_svg["nemenyi_cd"]),
            "n_datasets_used": int(res_svg["n_datasets_used"]),
            "n_datasets_total": int(res_svg["n_datasets_total"]),
            "avg_ranks": {str(k): float(v) for k, v in res_svg["avg_ranks"].items()},
            "cliques_wilcoxon_holm": res_svg["cliques_wilcoxon_holm"],
            "pairwise": pw.to_dict(orient="records") if isinstance(pw, pd.DataFrame) else [],
        }

        # Common-intersection ranking (PROTOCOL.md §7.3, nan_policy="drop")
        piv_inter = piv_clean.dropna(axis=0, how="any")
        res_inter = friedman_wilcoxon_holm(piv_inter, higher_is_better=True, nan_policy="drop")
        pw_inter = res_inter["pairwise"]
        analysis["cd_tests_intersection"][slice_name] = {
            "nan_policy": "drop",
            "friedman_stat": float(res_inter["friedman_stat"]),
            "friedman_p": float(res_inter["friedman_p"]),
            "nemenyi_cd": float(res_inter["nemenyi_cd"]),
            "n_datasets_used": int(res_inter["n_datasets_used"]),
            "n_datasets_total": int(len(piv_clean)),
            "datasets_excluded": sorted(set(piv_clean.index) - set(piv_inter.index)),
            "avg_ranks": {str(k): float(v) for k, v in res_inter["avg_ranks"].items()},
            "medians_intersection": {
                str(k): float(piv_inter[k].median()) for k in res_inter["avg_ranks"].keys()
            },
            "cliques_wilcoxon_holm": res_inter["cliques_wilcoxon_holm"],
            "pairwise": pw_inter.to_dict(orient="records") if isinstance(pw_inter, pd.DataFrame) else [],
        }

    # 1. Clean unknown_k (ari_strict)
    c_unk = df[(df["bg_type"] == "none") & (df["mode"] == "unknown_k")]
    piv_c_unk = c_unk.pivot(index="dataset_id", columns="method_id", values="ari_strict")
    _run_cd(
        "clean_unknown_k",
        piv_c_unk,
        "UCR Clean (34 datasets, unknown k) — ARI strict",
        "cd_clean_unknown_k",
    )

    # 2. Clean oracle_k (ari_strict) — kept separate per PROTOCOL.md §7.2
    c_ora = df[(df["bg_type"] == "none") & (df["mode"] == "oracle_k")]
    piv_c_ora = c_ora.pivot(index="dataset_id", columns="method_id", values="ari_strict")
    _run_cd(
        "clean_oracle_k",
        piv_c_ora,
        "UCR Clean (34 datasets, oracle k) — ARI strict",
        "cd_clean_oracle_k",
    )

    # 3. +30% OOD (ari_all, mean across available seeds per dataset)
    ood_df = df[(df["bg_type"] == "ood") & (df["mode"] == "unknown_k")]
    piv_ood = ood_df.groupby(["dataset_id", "method_id"])["ari_all"].mean().unstack("method_id")
    _run_cd(
        "ood_30_unknown_k",
        piv_ood,
        "UCR + 30% OOD Background (34 datasets, unknown k) — ARI all",
        "cd_ood_30_unknown_k",
    )

    # 4. +30% IAAFT (ari_all, mean across available seeds per dataset)
    iaaft_df = df[(df["bg_type"] == "iaaft") & (df["mode"] == "unknown_k")]
    piv_iaaft = iaaft_df.groupby(["dataset_id", "method_id"])["ari_all"].mean().unstack("method_id")
    _run_cd(
        "iaaft_30_unknown_k",
        piv_iaaft,
        "UCR + 30% IAAFT Background (34 datasets, unknown k) — ARI all",
        "cd_iaaft_30_unknown_k",
    )

    # Spearman correlation of DistFuse gain (ΔARI) vs (N, T, K)
    ds_meta = (
        df[df["bg_type"] == "none"][["dataset_id", "n_sig", "length", "n_classes_true"]]
        .drop_duplicates("dataset_id")
        .set_index("dataset_id")
    )

    def _compute_ntk_gain(piv: pd.DataFrame, df_col: str, bl_cols: list[str], slice_key: str) -> None:
        common = piv.index.intersection(ds_meta.index)
        sub = piv.loc[common].copy()
        meta = ds_meta.loc[common]
        avail_bl = [c for c in bl_cols if c in sub.columns]
        best_bl = sub[avail_bl].max(axis=1)
        delta_best = sub[df_col] - best_bl
        spearman_out: dict[str, Any] = {}
        for var_name, col_name in (("N", "n_sig"), ("T", "length"), ("K", "n_classes_true")):
            valid = delta_best.notna() & meta[col_name].notna()
            rho, pval = stats.spearmanr(meta.loc[valid, col_name], delta_best.loc[valid])
            spearman_out[f"delta_vs_best_baseline__{var_name}"] = {
                "rho": float(rho),
                "p_value": float(pval),
                "n": int(valid.sum()),
            }
            for bl in ("kshape", "kasba", "kmeans_znorm"):
                if bl in sub.columns:
                    d_bl = sub[df_col] - sub[bl]
                    v2 = d_bl.notna() & meta[col_name].notna()
                    r2, p2 = stats.spearmanr(meta.loc[v2, col_name], d_bl.loc[v2])
                    spearman_out[f"delta_vs_{bl}__{var_name}"] = {
                        "rho": float(r2),
                        "p_value": float(p2),
                        "n": int(v2.sum()),
                    }
        analysis["spearman_ntk"][slice_key] = spearman_out

        # Regime breakdown
        reg_df = pd.DataFrame(
            {
                "N": meta["n_sig"],
                "T": meta["length"],
                "K": meta["n_classes_true"],
                "distfuse": sub[df_col],
                "best_baseline": best_bl,
                "delta_best": delta_best,
            }
        )
        reg_summary: dict[str, Any] = {}
        reg_summary["N_bins"] = (
            reg_df.assign(bin=pd.cut(reg_df["N"], bins=[0, 500, 1500, 100000], labels=["N<=500", "500<N<=1500", "N>1500"]))
            .groupby("bin", observed=False)[["distfuse", "best_baseline", "delta_best"]]
            .median()
            .to_dict(orient="index")
        )
        reg_summary["T_bins"] = (
            reg_df.assign(bin=pd.cut(reg_df["T"], bins=[0, 200, 600, 100000], labels=["T<=200", "200<T<=600", "T>600"]))
            .groupby("bin", observed=False)[["distfuse", "best_baseline", "delta_best"]]
            .median()
            .to_dict(orient="index")
        )
        reg_summary["K_bins"] = (
            reg_df.assign(bin=pd.cut(reg_df["K"], bins=[0, 5, 15, 1000], labels=["K<=5", "5<K<=15", "K>15"]))
            .groupby("bin", observed=False)[["distfuse", "best_baseline", "delta_best"]]
            .median()
            .to_dict(orient="index")
        )
        analysis["regimes"][slice_key] = reg_summary

    _compute_ntk_gain(
        piv_c_unk,
        "distlagfuse_plscan_dist_assign",
        ["kmeans_znorm", "kshape", "kasba", "catch22_plscan"],
        "clean_unknown_k",
    )
    _compute_ntk_gain(
        piv_ood,
        "distlagfuse_plscan_dist_lr",
        ["catch22_plscan", "catch22_hdbscan", "kmeans_znorm", "kshape", "kasba"],
        "ood_30_unknown_k",
    )
    _compute_ntk_gain(
        piv_iaaft,
        "distlagfuse_plscan_dist_lr",
        ["catch22_plscan", "catch22_hdbscan", "kmeans_znorm", "kshape", "kasba"],
        "iaaft_30_unknown_k",
    )

    # Additional summary figures:
    # Fig 1: Clean vs +30% OOD vs +30% IAAFT median + IQR comparison bar/box
    with plt.rc_context({"font.family": "sans-serif", "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=True)
        slices = [
            ("Clean (no bg, ARI strict)", piv_c_unk),
            ("+30% OOD (ARI all)", piv_ood),
            ("+30% IAAFT (ARI all)", piv_iaaft),
        ]
        for ax, (stitle, piv) in zip(axes, slices):
            meds = piv.median().sort_values(ascending=True)
            q25 = piv.quantile(0.25).reindex(meds.index)
            q75 = piv.quantile(0.75).reindex(meds.index)
            y_pos = np.arange(len(meds))
            colors = [PALETTE.get(m, "#6B7280") for m in meds.index]
            labels = [METHOD_LABELS.get(m, m) for m in meds.index]
            ax.barh(y_pos, meds.values, color=colors, alpha=0.88, height=0.62)
            ax.errorbar(
                meds.values,
                y_pos,
                xerr=[meds.values - q25.values, q75.values - meds.values],
                fmt="none",
                ecolor="#111827",
                elinewidth=1.2,
                capsize=3,
            )
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=9)
            ax.set_xlim(-0.05, 1.0)
            ax.set_xlabel("Median ARI (± IQR)", fontsize=9.5)
            ax.set_title(stitle, fontsize=10.5, fontweight="bold")
            ax.grid(axis="x", alpha=0.25, linestyle="--")
        fig.suptitle("Representative UCR (34 datasets, unknown k): Clean vs +30% Background", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "ucr_clean_vs_bg_overview.png", dpi=220, bbox_inches="tight")
        fig.savefig(FIGURES_DIR / "ucr_clean_vs_bg_overview.svg", bbox_inches="tight")
        plt.close(fig)

        # Fig 2: ΔARI vs (N, T, K) scatter for +30% OOD
        common_ood = piv_ood.index.intersection(ds_meta.index)
        meta_ood = ds_meta.loc[common_ood]
        delta_ood = piv_ood.loc[common_ood, "distlagfuse_plscan_dist_lr"] - piv_ood.loc[
            common_ood, [c for c in ("catch22_plscan", "catch22_hdbscan", "kmeans_znorm", "kshape", "kasba") if c in piv_ood.columns]
        ].max(axis=1)
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
        for ax, (col, xlabel, logx) in zip(
            axes,
            [("n_sig", "Dataset Size N (log scale)", True), ("length", "Series Length T (log scale)", True), ("n_classes_true", "Number of Classes K", False)],
        ):
            xvals = meta_ood[col].to_numpy(dtype=float)
            yvals = delta_ood.to_numpy(dtype=float)
            rho, pval = stats.spearmanr(xvals, yvals)
            ax.axhline(0.0, color="#6B7280", ls="--", lw=1.0)
            ax.scatter(xvals, yvals, color="#0072B2", alpha=0.8, edgecolor="white", s=45)
            if logx:
                ax.set_xscale("log")
            ax.set_xlabel(xlabel, fontsize=9.5)
            ax.set_title(f"Spearman ρ = {rho:+.3f} (p = {pval:.3g})", fontsize=10)
            ax.grid(alpha=0.25, ls="--")
        axes[0].set_ylabel("ΔARI (DistLagFuse − best baseline)", fontsize=9.5)
        fig.suptitle("DistFuse Gain (+30% OOD) vs Dataset Properties (N, T, K)", fontsize=11.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "ucr_delta_vs_ntk.png", dpi=220, bbox_inches="tight")
        fig.savefig(FIGURES_DIR / "ucr_delta_vs_ntk.svg", bbox_inches="tight")
        plt.close(fig)

        # Fig 3: tsml-eval cross-check parity plot
        valid_tsml = tsml_df.dropna(subset=["tsml_kasba", "our_kasba_oracle_k"], how="all")
        if not valid_tsml.empty:
            fig, ax = plt.subplots(figsize=(5.5, 5.0))
            for col_pub, col_our, label, col_hex in [
                ("tsml_kasba", "our_kasba_oracle_k", "KASBA", "#7B4BC4"),
                ("tsml_kshape", "our_kshape_oracle_k", "k-Shape", "#D55E00"),
                ("tsml_kmeans", "our_kmeans_oracle_k", "k-means", "#CC79A7"),
            ]:
                sub = valid_tsml.dropna(subset=[col_pub, col_our])
                if not sub.empty:
                    ax.scatter(sub[col_pub], sub[col_our], label=f"{label} (n={len(sub)})", color=col_hex, alpha=0.82, s=42)
            ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="y = x")
            ax.set_xlabel("Published tsml-eval ARI (10-seed mean)", fontsize=9.5)
            ax.set_ylabel("Our harness ARI (oracle k, seed=0)", fontsize=9.5)
            ax.set_title("Harness Validation vs Published tsml-eval", fontsize=11, fontweight="bold")
            ax.legend(fontsize=8.5)
            ax.grid(alpha=0.25, ls="--")
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / "tsml_crosscheck.png", dpi=220, bbox_inches="tight")
            fig.savefig(FIGURES_DIR / "tsml_crosscheck.svg", bbox_inches="tight")
            plt.close(fig)

    return analysis


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Representative UCR Benchmark (Task 3.3)")
    parser.add_argument("--outer-workers", type=int, default=4, help="Parallel dataset/run workers (default: 4)")
    parser.add_argument("--pass1-timeout", type=float, default=600.0, help="Pass 1 timeout in seconds (default: 600.0)")
    parser.add_argument("--pass2-timeout", type=float, default=7200.0, help="Pass 2 retry timeout in seconds (default: 7200.0)")
    parser.add_argument("--skip-pass2", action="store_true", help="Skip Pass 2 retry of timeouts")
    parser.add_argument("--only-postprocess", action="store_true", help="Recompute stats/figures from existing metrics.json")
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if args.only_postprocess:
        json_path = RESULTS_DIR / "metrics.json"
        csv_path = RESULTS_DIR / "summary.csv"
        df = pd.read_csv(csv_path)
        tsml_df = _build_tsml_crosscheck(df)
        analysis = _run_stats_and_figures(df, tsml_df)
        with json_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        prev_tp = dict((payload.get("analysis") or {}).get("timeout_policy") or {})
        prev_tp.update(
            {
                "n_total": int(len(df)),
                "n_ok": int((df["status"] == "ok").sum()),
                "n_timeout": int((df["status"] == "timeout").sum()),
                "n_error": int((~df["status"].isin(["ok", "timeout"])).sum()),
                "n_runtime_gt_600": int((df["runtime_sec"] > 600.0).sum()),
                "n_ok_runtime_gt_600": int(((df["status"] == "ok") & (df["runtime_sec"] > 600.0)).sum()),
            }
        )
        analysis["timeout_policy"] = prev_tp
        payload["analysis"] = analysis
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False)
        print("Post-processing complete.")
        return 0

    runner_p1 = BenchmarkRunner(
        benchmark_id=BENCHMARK_ID,
        split=SPLIT,
        cache_dir=CACHE_DIR,
        timeout_sec=float(args.pass1_timeout),
        outer_workers=int(args.outer_workers),
    )

    def _safe_run_many(runner: BenchmarkRunner, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        try:
            return runner.run_many(tasks)
        except Exception as exc:
            print(f"[warn] run_many failed ({type(exc).__name__}: {exc}); falling back to sequential run_one", flush=True)
            out: list[dict[str, Any]] = []
            for t in tasks:
                try:
                    out.append(runner.run_one(**t))
                except Exception as exc2:
                    print(f"[warn] run_one failed for {t.get('dataset_id')}/{t.get('method_id')}: {exc2}", flush=True)
            return out

    all_records: list[dict[str, Any]] = []
    n_ds = len(UCR_PUBLIC)
    for idx, ds_name in enumerate(UCR_PUBLIC, 1):
        ds_tasks = _build_tasks_for_dataset(ds_name, pass_timeout=float(args.pass1_timeout))
        ds_records = _safe_run_many(runner_p1, ds_tasks)
        all_records.extend(ds_records)
        n_ok = sum(1 for r in ds_records if r["status"] == "ok")
        n_to = sum(1 for r in ds_records if r["status"] == "timeout")
        n_err = len(ds_records) - n_ok - n_to
        print(
            f"[{idx:02d}/{n_ds}] {ds_name}: {n_ok}/{len(ds_records)} ok, {n_to} timeout, {n_err} error",
            flush=True,
        )

    pass1_timeouts = [
        r for r in all_records
        if r["status"] == "timeout"
        and float((r.get("metrics") or {}).get("runtime_sec") or 0.0) < float(args.pass2_timeout) - 1.0
    ]
    print(
        f"Pass 1 complete: {len(all_records)} total runs, "
        f"{sum(1 for r in all_records if r['status'] == 'ok')} ok, "
        f"{len(pass1_timeouts)} timeout(s).",
        flush=True,
    )

    # Pass 2: mandatory retry of all Pass 1 timeouts with timeout_sec=7200.0 & rerun_errors=True
    pass2_retried = 0
    pass2_resolved = 0
    if pass1_timeouts and not args.skip_pass2:
        print(
            f"Starting Pass 2 retry for {len(pass1_timeouts)} timeout(s) "
            f"with timeout_sec={args.pass2_timeout}s...",
            flush=True,
        )
        runner_p2 = BenchmarkRunner(
            benchmark_id=BENCHMARK_ID,
            split=SPLIT,
            cache_dir=CACHE_DIR,
            timeout_sec=float(args.pass2_timeout),
            outer_workers=int(args.outer_workers),
        )
        mix_cache: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
        retry_tasks: list[dict[str, Any]] = []
        for rec in pass1_timeouts:
            m_key = (rec["dataset_id"], rec["bg_type"], int(rec["seed"]))
            if m_key not in mix_cache:
                mix_cache[m_key] = _build_single_mix(*m_key)
            X_r, y_r = mix_cache[m_key]
            kw: dict[str, Any] = {}
            if rec["method_id"] in TS_BASELINE_METHODS:
                kw["timeout_sec"] = float(args.pass2_timeout)
            retry_tasks.append(
                {
                    "X": X_r,
                    "y_true": y_r,
                    "dataset_id": rec["dataset_id"],
                    "split": SPLIT,
                    "method_id": rec["method_id"],
                    "method_kwargs": kw,
                    "bg_type": rec["bg_type"],
                    "bg_fraction_target": float(rec["bg_fraction_target"]),
                    "scale_stress": False,
                    "seed": int(rec["seed"]),
                    "mode": rec["mode"],
                    "noise_mode": rec["noise_mode"],
                    "timeout_sec": float(args.pass2_timeout),
                    "rerun_errors": True,
                }
            )
        p2_records = _safe_run_many(runner_p2, retry_tasks)
        p2_by_key = {_record_key(r): r for r in p2_records}
        for i, rec in enumerate(all_records):
            rk = _record_key(rec)
            if rk in p2_by_key:
                all_records[i] = p2_by_key[rk]
        pass2_retried = len(p2_records)
        pass2_resolved = sum(1 for r in p2_records if r["status"] == "ok")
        print(f"Pass 2 complete: {pass2_resolved}/{pass2_retried} resolved as ok.", flush=True)

    effective_timeout = float(
        args.pass2_timeout if not args.skip_pass2 else args.pass1_timeout
    )
    all_records = apply_timeout_cap(all_records, effective_timeout)
    json_path = write_metrics_json(
        RESULTS_DIR / "metrics.json",
        all_records,
        benchmark_id=BENCHMARK_ID,
        split=SPLIT,
        outer_workers=int(args.outer_workers),
        timeout_sec=effective_timeout,
    )
    csv_path = write_summary_csv(
        RESULTS_DIR / "summary.csv",
        all_records,
        benchmark_id=BENCHMARK_ID,
    )

    df = pd.read_csv(csv_path)
    tsml_df = _build_tsml_crosscheck(df)
    analysis = _run_stats_and_figures(df, tsml_df)
    analysis["timeout_policy"] = {
        "pass1_timeout_sec": float(args.pass1_timeout),
        "pass2_timeout_sec": float(args.pass2_timeout),
        "pass1_timeouts": len(pass1_timeouts),
        "pass2_retried": pass2_retried,
        "pass2_resolved": pass2_resolved,
    }

    with json_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    payload["analysis"] = analysis
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)

    n_ok_final = int((df["status"] == "ok").sum())
    print(f"Done: {n_ok_final}/{len(df)} ok. Saved {json_path} and {csv_path}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
