#!/usr/bin/env python3
"""Task 2.4: Component, Fusion Weight/Normalization, Stage 2, and Background Rule Ablation.

Strict anti-leakage: uses ONLY SYNTH_DEV_SEEDS (202611001..202611005) and 4 public UEA
datasets (BasicMotions, Libras, Handwriting, ArticularyWordRecognition) with
INJECTION_SEEDS_PUBLIC = [101, 202, 303]. Never touches holdout3.

Frozen Stage 1 default (from Task 2.3):
    min_cluster_size="auto", min_samples="auto", persistence_measure="distance"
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
import tempfile
import time
import resource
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
from threadpoolctl import threadpool_limits

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import distfuse
from distfuse import (
    DistLagFuse,
    OrdinalDistance,
    PanelDistances,
    ScatteringDistance,
    SpearmanDistance,
)
from distfuse.cluster._background import assign_unlabelled, background_rule, three_valued
from distfuse.datasets import make_hist, make_scaling
from distfuse.distances._ecdf import ecdf_map
from distfuse.distances._storage import Scratch
from benchmarks.common.background import inject_background, load_ood_donor
from benchmarks.common.datasets import (
    INJECTION_SEEDS_PUBLIC,
    SYNTH_DEV_SEEDS,
    load_uea,
)
from benchmarks.common.runner import (
    SUMMARY_CSV_COLUMNS,
    compute_aggregates,
    evaluate_run,
    write_metrics_json,
    write_summary_csv,
)

EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = EXP_DIR / "cache"

PUBLIC_UEA_SUBSET: tuple[str, ...] = (
    "BasicMotions",
    "Libras",
    "Handwriting",
    "ArticularyWordRecognition",
)

FROZEN_STAGE1_KWARGS: dict[str, Any] = {
    "min_cluster_size": "auto",
    "min_samples": "auto",
    "persistence_measure": "distance",
    "blas_threads": 1,
}


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _peak_ram_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


def _load_instance_data(spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    kind = spec["kind"]
    seed = int(spec["seed"])
    regime = spec["regime"]  # "bg" or "nobg"

    if kind == "synth":
        gen = spec["generator"]
        if gen == "HIST-1D":
            X, y = make_hist(1, seed)
        elif gen == "Scaling-D2":
            X, y = make_scaling(2, "shared", seed, 40)
        elif gen == "Scaling-D8":
            X, y = make_scaling(8, "shared", seed, 40)
        else:
            raise ValueError(f"Unknown generator {gen}")

        if regime == "nobg":
            mask = y >= 0
            X = X[mask]
            y = y[mask]
            bg_type = "none"
            bg_frac_target = 0.0
            bg_frac_actual = 0.0
            n_bg_target = 0
            n_bg_actual = 0
        else:
            bg_type = "ood"  # synthetic background
            n_bg_actual = int(np.sum(y < 0))
            n_bg_target = n_bg_actual
            bg_frac_target = round(n_bg_actual / len(y), 6)
            bg_frac_actual = bg_frac_target

        meta = {
            "n_sig": int(np.sum(y >= 0)),
            "n_bg_target": n_bg_target,
            "n_bg_actual": n_bg_actual,
            "n_total": int(len(y)),
            "bg_type": bg_type,
            "bg_fraction_target": float(bg_frac_target),
            "bg_fraction_actual": float(bg_frac_actual),
        }
        return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64), meta

    # Public UEA
    ds_name = spec["dataset_id"]
    bundle = load_uea(ds_name, allow_holdout3=False)
    if regime == "nobg":
        X_mix, y_mix, mix_meta = inject_background(
            bundle.X,
            bundle.y,
            bg_type="none",
            bg_fraction=0.0,
            seed=seed,
        )
    else:
        donor_X = load_ood_donor(ds_name, target_length=bundle.X.shape[1], allow_holdout3=False)
        X_mix, y_mix, mix_meta = inject_background(
            bundle.X,
            bundle.y,
            bg_type="ood",
            bg_fraction=0.30,
            seed=seed,
            donor_X=donor_X,
        )
    return X_mix, y_mix, mix_meta


def _normalize_matrix(raw: np.ndarray, mode: str, scratch: Scratch, tag: str) -> np.ndarray:
    n = raw.shape[0]
    if mode == "ecdf":
        arr = np.array(ecdf_map(raw, scratch, tag, exact_max_n=10000), dtype=np.float64)
        np.fill_diagonal(arr, 0.0)
        return arr

    iu = np.triu_indices(n, 1)
    vals = raw[iu].astype(np.float64, copy=False)
    finite = np.isfinite(vals)
    if not finite.any():
        raise ValueError(f"No finite off-diagonal entries for {tag}")
    work = raw.astype(np.float64, copy=True)
    if not finite.all():
        fill = float(vals[finite].max() + 1.0)
        work[~np.isfinite(work)] = fill
        vals = work[iu]

    if mode == "znorm":
        mu = float(vals.mean())
        sd = float(vals.std())
        if sd < 1e-12:
            out = np.zeros_like(work)
        else:
            out = (work - mu) / sd
            out = out - float(out[iu].min())
            np.clip(out, 0.0, None, out=out)
    elif mode == "minmax":
        vmin = float(vals.min())
        vmax = float(vals.max())
        if vmax - vmin < 1e-12:
            out = np.zeros_like(work)
        else:
            out = (work - vmin) / (vmax - vmin)
            np.clip(out, 0.0, 1.0, out=out)
    else:
        raise ValueError(f"Unknown norm mode: {mode}")

    np.fill_diagonal(out, 0.0)
    return out


def _build_panel_distances(
    X: np.ndarray,
    norm_mats: dict[tuple[int, str], np.ndarray],
    weights: dict[str, float],
) -> PanelDistances:
    n, _, d = X.shape
    active = [(k, w) for k, w in weights.items() if w > 0]
    w_sum = float(sum(w for _, w in active))
    fused = np.zeros((n, n), dtype=np.float64)
    views: dict[str, np.ndarray] = {}
    view_channels: dict[str, list[int]] = {}
    for c in range(d):
        vc = np.zeros((n, n), dtype=np.float64)
        for comp, w in active:
            m = norm_mats[(c, comp)]
            vc += m * (w / w_sum)
            fused += m * (w / w_sum / d)
        np.fill_diagonal(vc, 0.0)
        ch_name = f"ch{c}"
        views[ch_name] = vc
        view_channels[ch_name] = [c]
    np.fill_diagonal(fused, 0.0)
    return PanelDistances(X, fused, views, view_channels=view_channels)


def _run_instance(spec: dict[str, Any]) -> list[dict[str, Any]]:
    cache_file = CACHE_DIR / f"{spec['instance_key']}.json"
    if cache_file.exists():
        try:
            with cache_file.open("r", encoding="utf-8") as fh:
                cached = json.load(fh)
            if isinstance(cached, list) and cached:
                return cached
        except Exception:
            pass

    with threadpool_limits(limits=1):
        X, y, meta = _load_instance_data(spec)
        n_total, length, n_channels = map(int, X.shape)
        n_classes_true = int(np.unique(y[y >= 0]).size)
        regime = spec["regime"]
        is_bg = regime == "bg"
        noise_mode = "background" if is_bg else "assign"
        default_bg_rule = "LR" if is_bg else None

        # Step 1: compute raw per-channel component matrices ONCE
        raw_mats: dict[tuple[int, str], np.ndarray] = {}
        comp_times: dict[str, float] = {"sp": 0.0, "sc": 0.0, "ord": 0.0}
        comp_objs = {
            "sp": SpearmanDistance(),
            "sc": ScatteringDistance(),
            "ord": OrdinalDistance(),
        }
        for c in range(n_channels):
            xc = X[:, :, c]
            for cname, cobj in comp_objs.items():
                t0 = time.perf_counter()
                raw = cobj.fit(xc).pairwise(xc)
                np.fill_diagonal(raw, 0.0)
                raw_mats[(c, cname)] = np.asarray(raw, dtype=np.float64)
                comp_times[cname] += time.perf_counter() - t0

        # Step 2: precompute ECDF, z-norm, min-max normalized matrices
        norm_mats: dict[str, dict[tuple[int, str], np.ndarray]] = {"ecdf": {}, "znorm": {}, "minmax": {}}
        norm_times: dict[str, dict[str, float]] = {
            "ecdf": {"sp": 0.0, "sc": 0.0, "ord": 0.0},
            "znorm": {"sp": 0.0, "sc": 0.0, "ord": 0.0},
            "minmax": {"sp": 0.0, "sc": 0.0, "ord": 0.0},
        }
        with Scratch() as sc:
            for mode in ("ecdf", "znorm", "minmax"):
                for c in range(n_channels):
                    for cname in ("sp", "sc", "ord"):
                        t0 = time.perf_counter()
                        norm_mats[mode][(c, cname)] = _normalize_matrix(
                            raw_mats[(c, cname)], mode, sc, f"{mode}_{cname}_{c}"
                        )
                        norm_times[mode][cname] += time.perf_counter() - t0

        def _make_record(method_id: str, labels: np.ndarray, runtime_sec: float) -> dict[str, Any]:
            metrics = evaluate_run(y, labels, runtime_sec, _peak_ram_mb(), status="ok")
            return {
                "dataset_id": spec["dataset_id"],
                "split": spec["split"],
                "n_sig": meta["n_sig"],
                "n_bg_target": meta["n_bg_target"],
                "n_bg_actual": meta["n_bg_actual"],
                "n_total": meta["n_total"],
                "length": length,
                "n_channels": n_channels,
                "n_classes_true": n_classes_true,
                "bg_type": meta["bg_type"],
                "bg_fraction_target": meta["bg_fraction_target"],
                "bg_fraction_actual": round(float(meta["bg_fraction_actual"]), 6),
                "scale_stress": False,
                "seed": int(spec["seed"]),
                "method_id": method_id,
                "mode": "unknown_k",
                "noise_mode": noise_mode,
                "status": "ok",
                "error_message": None,
                "metrics": metrics,
            }

        def _fit_variant(
            method_id: str,
            weights: dict[str, float],
            norm_mode: str = "ecdf",
            stage2: Any = None,
            bg_rule: str | None = default_bg_rule,
            no_stage2: bool = False,
        ) -> dict[str, Any]:
            active_comps = [k for k, w in weights.items() if w > 0]
            base_time = sum(comp_times[k] + norm_times[norm_mode][k] for k in active_comps)
            t0 = time.perf_counter()
            pd_obj = _build_panel_distances(X, norm_mats[norm_mode], weights)
            est = DistLagFuse(
                distance="precomputed",
                stage2=stage2,
                background_rule=bg_rule,
                noise=noise_mode,
                **FROZEN_STAGE1_KWARGS,
            ).fit(pd_obj)

            if no_stage2:
                coarse = est.stage1_labels_
                if is_bg:
                    src0 = np.where(coarse < 0, "S1", "").astype(object)
                    if bg_rule is not None and est.view_stage1_labels_ is not None:
                        unanimous = np.all(est.view_stage1_labels_ < 0, axis=1)
                        lab, src = background_rule(coarse, src0, unanimous, bg_rule)
                    else:
                        lab, src = coarse, src0
                    labels = three_valued(lab, src)
                else:
                    labels = assign_unlabelled(pd_obj.fused, coarse)
            else:
                labels = est.labels_

            elapsed = base_time + (time.perf_counter() - t0)
            return _make_record(method_id, np.asarray(labels, dtype=np.int64), elapsed)

        records: list[dict[str, Any]] = []

        # Part 1: Stage 1 component ablation
        comp_configs = [
            ("comp_sp", {"sp": 1, "sc": 0, "ord": 0}),
            ("comp_sc", {"sp": 0, "sc": 1, "ord": 0}),
            ("comp_ord", {"sp": 0, "sc": 0, "ord": 1}),
            ("comp_sp_sc", {"sp": 1, "sc": 2, "ord": 0}),
            ("comp_sp_ord", {"sp": 1, "sc": 0, "ord": 1}),
            ("comp_sc_ord", {"sp": 0, "sc": 2, "ord": 1}),
            ("comp_full_121", {"sp": 1, "sc": 2, "ord": 1}),
        ]
        for mid, w in comp_configs:
            records.append(_fit_variant(mid, w))

        # Part 2a: Weight sensitivity (ECDF)
        weight_configs = [
            ("w_111", {"sp": 1, "sc": 1, "ord": 1}),
            ("w_141", {"sp": 1, "sc": 4, "ord": 1}),
            ("w_211", {"sp": 2, "sc": 1, "ord": 1}),
            ("w_122", {"sp": 1, "sc": 2, "ord": 2}),
        ]
        for mid, w in weight_configs:
            records.append(_fit_variant(mid, w))

        # Part 2b: Matrix normalization comparison (1:2:1)
        for mid, nmode in (("norm_znorm", "znorm"), ("norm_minmax", "minmax")):
            records.append(_fit_variant(mid, {"sp": 1, "sc": 2, "ord": 1}, norm_mode=nmode))

        # Part 3a: Stage 2 ablation (1:2:1 ECDF)
        records.append(_fit_variant("s2_no_stage2", {"sp": 1, "sc": 2, "ord": 1}, no_stage2=True))
        records.append(
            _fit_variant(
                "s2_lag_none",
                {"sp": 1, "sc": 2, "ord": 1},
                stage2=SpearmanDistance(lag=None, denoise_window=7, preprocess=None),
            )
        )
        records.append(
            _fit_variant(
                "s2_lag_autotune",
                {"sp": 1, "sc": 2, "ord": 1},
                stage2=SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None),
            )
        )

        # Part 3b: Background rule ablation (bg datasets only)
        if is_bg:
            for mid, brule in (("bg_rule_none", None), ("bg_rule_L", "L"), ("bg_rule_R", "R")):
                records.append(_fit_variant(mid, {"sp": 1, "sc": 2, "ord": 1}, bg_rule=brule))

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{spec['instance_key']}.", suffix=".tmp", dir=CACHE_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(records, fh, allow_nan=False)
        os.replace(tmp_path, cache_file)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    return records


def _build_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for gen in ("HIST-1D", "Scaling-D2", "Scaling-D8"):
        for regime in ("bg", "nobg"):
            for seed in SYNTH_DEV_SEEDS:
                specs.append(
                    {
                        "instance_key": f"synth_{gen}_{regime}_{seed}",
                        "kind": "synth",
                        "generator": gen,
                        "dataset_id": f"{gen}_{regime}",
                        "split": "dev",
                        "regime": regime,
                        "seed": int(seed),
                    }
                )
    for ds in PUBLIC_UEA_SUBSET:
        specs.append(
            {
                "instance_key": f"uea_{ds}_nobg_0",
                "kind": "uea",
                "dataset_id": ds,
                "split": "public",
                "regime": "nobg",
                "seed": 0,
            }
        )
        for seed in INJECTION_SEEDS_PUBLIC:
            specs.append(
                {
                    "instance_key": f"uea_{ds}_bg_{seed}",
                    "kind": "uea",
                    "dataset_id": ds,
                    "split": "public",
                    "regime": "bg",
                    "seed": int(seed),
                }
            )
    return specs


def _make_figures(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Helper to tag testbed & regime
    def _group(row: pd.Series) -> str:
        tb = "Synth" if row["split"] == "dev" else "UEA"
        reg = "bg" if row["noise_mode"] == "background" else "nobg"
        return f"{tb} ({reg})"

    df = df.copy()
    df["group"] = df.apply(_group, axis=1)
    df["main_ari"] = np.where(df["noise_mode"] == "background", df["ari_all"], df["ari_strict"])

    groups = ["Synth (bg)", "Synth (nobg)", "UEA (bg)", "UEA (nobg)"]
    colors = ["#0072B2", "#56B4E9", "#D55E00", "#E69F00"]

    # Figure 1: Stage 1 Component Ablation
    comp_order = [
        ("comp_sp", "sp"),
        ("comp_sc", "sc"),
        ("comp_ord", "ord"),
        ("comp_sp_sc", "sp+sc"),
        ("comp_sp_ord", "sp+ord"),
        ("comp_sc_ord", "sc+ord"),
        ("comp_full_121", "Full 1:2:1"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(comp_order))
    width = 0.19
    for gi, (grp, col) in enumerate(zip(groups, colors)):
        sub = df[df["group"] == grp]
        meds = [sub[sub["method_id"] == m]["main_ari"].median() for m, _ in comp_order]
        ax.bar(x + (gi - 1.5) * width, meds, width, label=grp, color=col, edgecolor="#1F2937", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in comp_order], fontsize=9.5)
    ax.set_ylabel("Median ARI (ari_all for bg, ari_strict for nobg)")
    ax.set_title("Stage 1 Component Ablation (PLSCAN distance, auto thresholds)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_component_ablation.png", dpi=200)
    plt.close(fig)

    # Figure 2: Weight Sensitivity & Matrix Normalization (ECDF vs z-norm vs min-max)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), sharey=True)
    w_order = [
        ("w_111", "1:1:1"),
        ("comp_full_121", "1:2:1 (def)"),
        ("w_141", "1:4:1"),
        ("w_211", "2:1:1"),
        ("w_122", "1:2:2"),
    ]
    xw = np.arange(len(w_order))
    for gi, (grp, col) in enumerate(zip(groups, colors)):
        sub = df[df["group"] == grp]
        meds = [sub[sub["method_id"] == m]["main_ari"].median() for m, _ in w_order]
        ax1.bar(xw + (gi - 1.5) * width, meds, width, label=grp, color=col, edgecolor="#1F2937", linewidth=0.5)
    ax1.set_xticks(xw)
    ax1.set_xticklabels([lbl for _, lbl in w_order], fontsize=9)
    ax1.set_ylabel("Median ARI")
    ax1.set_title("ECDF Weight Sensitivity")
    ax1.set_ylim(0, 1.05)
    ax1.grid(axis="y", alpha=0.25)

    n_order = [
        ("comp_full_121", "ECDF"),
        ("norm_znorm", "z-norm (>=0)"),
        ("norm_minmax", "min-max [0,1]"),
    ]
    xn = np.arange(len(n_order))
    for gi, (grp, col) in enumerate(zip(groups, colors)):
        sub = df[df["group"] == grp]
        meds = [sub[sub["method_id"] == m]["main_ari"].median() for m, _ in n_order]
        ax2.bar(xn + (gi - 1.5) * width, meds, width, label=grp, color=col, edgecolor="#1F2937", linewidth=0.5)
    ax2.set_xticks(xn)
    ax2.set_xticklabels([lbl for _, lbl in n_order], fontsize=9.5)
    ax2.set_title("Matrix Normalization (1:2:1 weights)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_weights_and_normalization.png", dpi=200)
    plt.close(fig)

    # Figure 3: Stage 2 & Background Rule Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))
    s2_order = [
        ("s2_no_stage2", "No Stage 2"),
        ("s2_lag_none", "lag=None"),
        ("comp_full_121", "lag='auto'"),
        ("s2_lag_autotune", "lag='auto_tune'"),
    ]
    xs = np.arange(len(s2_order))
    for gi, (grp, col) in enumerate(zip(groups, colors)):
        sub = df[df["group"] == grp]
        meds = [sub[sub["method_id"] == m]["main_ari"].median() for m, _ in s2_order]
        ax1.bar(xs + (gi - 1.5) * width, meds, width, label=grp, color=col, edgecolor="#1F2937", linewidth=0.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in s2_order], fontsize=9)
    ax1.set_ylabel("Median ARI")
    ax1.set_title("Stage 2 Ablation")
    ax1.set_ylim(0, 1.05)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, ncol=2, loc="lower right")

    bg_order = [
        ("bg_rule_none", "None"),
        ("bg_rule_L", "L"),
        ("bg_rule_R", "R"),
        ("comp_full_121", "LR (def)"),
    ]
    xb = np.arange(len(bg_order))
    bg_df = df[df["noise_mode"] == "background"]
    bg_metrics = [("ari_all", "ARI_all", "#0072B2"), ("background_f1", "Background F1", "#009E73")]
    w_bg = 0.35
    for mi, (mcol, mlbl, col) in enumerate(bg_metrics):
        meds = [bg_df[bg_df["method_id"] == m][mcol].median() for m, _ in bg_order]
        ax2.bar(xb + (mi - 0.5) * w_bg, meds, w_bg, label=mlbl, color=col, edgecolor="#1F2937", linewidth=0.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in bg_order], fontsize=9.5)
    ax2.set_ylabel("Median Score (all bg datasets)")
    ax2.set_title("Background Rule Ablation (bg datasets)")
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_stage2_and_bg_rule.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t_start = time.perf_counter()
    specs = _build_specs()
    all_records: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_run_instance, spec): spec["instance_key"] for spec in specs}
        done_cnt = 0
        for fut in as_completed(futures):
            key = futures[fut]
            recs = fut.result()
            all_records.extend(recs)
            done_cnt += 1
            print(f"[{done_cnt}/{len(specs)}] {key}: {len(recs)} runs", flush=True)

    # Sort deterministically
    all_records.sort(
        key=lambda r: (
            r["split"],
            r["dataset_id"],
            r["bg_type"],
            r["seed"],
            r["method_id"],
        )
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    aggregates = compute_aggregates(all_records)
    write_metrics_json(
        RESULTS_DIR / "metrics.json",
        all_records,
        benchmark_id="component_and_fusion_ablation",
        split="public",
        outer_workers=args.workers,
        timeout_sec=600.0,
        aggregates=aggregates,
    )
    write_summary_csv(
        RESULTS_DIR / "summary.csv",
        all_records,
        benchmark_id="component_and_fusion_ablation",
    )

    df = pd.read_csv(RESULTS_DIR / "summary.csv")
    _make_figures(df)
    print(f"Done: {len(all_records)} records in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
