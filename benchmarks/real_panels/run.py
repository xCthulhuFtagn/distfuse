"""Benchmark runner for real-world panels (Phase 3, Task 3.5).

Evaluates DistFuse 0.4.1 frozen default (``min_cluster_size="auto"``,
``min_samples="auto"``, ``persistence_measure="distance"``) and baselines on:
1. S&P 500 & GICS sectors (daily & weekly grids; raw & market-removed returns).
2. Building Data Genome 2 (BDG2):
   (a) Site classification (daily & weekly electricity);
   (b) Building type on 2 meters (electricity + chilledwater, D=2, plus D=1 control);
   (c) Foreign series separation (251 S&P 500 stocks injected into 1,256 BDG2 buildings).
3. Optional business/transaction panels availability check (Berka, Rossmann, Low Carbon London).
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
import zipfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.common.datasets import (
    DEFAULT_DATA_DIR,
    LEGACY_BENCH_DATA_DIR,
    check_optional_panel,
    load_bdg2,
    load_sp500,
)
from benchmarks.common.runner import BenchmarkRunner, apply_timeout_cap, make_cache_key
from distfuse.distances import FusedDistance

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = BENCH_DIR / "cache"
LABELS_DIR = CACHE_DIR / "labels"

BLUE, ORANGE, AQUA, YELLOW, PURPLE, RED, INK3 = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#7b4bc4",
    "#d23c3c",
    "#8a8984",
)


def _remove_market_factor(returns: np.ndarray) -> np.ndarray:
    """Remove cross-sectional market factor via OLS beta: r_i - beta_i * m."""
    r = returns[:, :, 0].astype(np.float64)
    market = r.mean(axis=0)
    mc = market - market.mean()
    denom = float(mc @ mc)
    if denom <= 0.0:
        return returns.copy()
    beta = (r - r.mean(axis=1, keepdims=True)) @ mc / denom
    neutral = r - beta[:, None] * market[None, :]
    return neutral[:, :, None].astype(np.float32)


def _load_sp500_close_tail(n_days: int) -> pd.DataFrame:
    """Load aligned S&P 500 close prices (last ``n_days`` trading days) for BDG2 injection."""
    legacy_zip = LEGACY_BENCH_DATA_DIR / "sp500" / "individual_stocks_5yr.zip"
    default_zip = DEFAULT_DATA_DIR / "sp500" / "individual_stocks_5yr.zip"
    zip_path = legacy_zip if legacy_zip.exists() else default_zip
    if not zip_path.exists():
        # Trigger standard loader to cache the zip if needed.
        load_sp500(freq="B", use_returns=True)
        zip_path = legacy_zip if legacy_zip.exists() else default_zip

    with zipfile.ZipFile(zip_path) as zf:
        frames = [
            pd.read_csv(zf.open(m))
            for m in zf.namelist()
            if m.endswith(".csv")
            and "__MACOSX" not in m
            and not m.rsplit("/", 1)[-1].startswith("._")
        ]
    prices = pd.concat(frames, ignore_index=True)
    close = prices.pivot_table(index="date", columns="Name", values="close").sort_index()
    return close.dropna(axis=1).iloc[-n_days:]


def _mixing_majority(labels: np.ndarray, foreign: np.ndarray) -> dict[str, int]:
    """Compute majority-cluster mixing metrics matching ``experiments/benchmarks/common.py``."""
    labels = np.asarray(labels, dtype=np.int64)
    foreign = np.asarray(foreign, dtype=bool)
    host_major: list[int] = []
    foreign_major: list[int] = []
    tie: list[int] = []
    for k in np.unique(labels[labels >= 0]):
        n_foreign = int(foreign[labels == k].sum())
        n_host = int((labels == k).sum()) - n_foreign
        if n_host > n_foreign:
            host_major.append(int(k))
        elif n_foreign > n_host:
            foreign_major.append(int(k))
        else:
            tie.append(int(k))
    in_host = np.isin(labels, host_major)
    in_foreign = np.isin(labels, foreign_major)
    in_tie = np.isin(labels, tie)

    mixed_strict = {
        int(k)
        for k in np.unique(labels[labels >= 0])
        if foreign[labels == k].any() and (~foreign[labels == k]).any()
    }
    in_mixed_strict = foreign & np.isin(labels, list(mixed_strict))
    return {
        "foreign_in_host": int((foreign & in_host).sum()),
        "foreign_in_foreign": int((foreign & in_foreign).sum()),
        "foreign_unassigned": int((foreign & (labels < 0)).sum()),
        "foreign_in_tie": int((foreign & in_tie).sum()),
        "host_in_foreign": int((~foreign & in_foreign).sum()),
        "foreign_in_any_mixed_strict": int(in_mixed_strict.sum()),
    }


def _sp_only_distance() -> FusedDistance:
    return FusedDistance(weights={"sc": 0.0, "ord": 0.0})


def _build_assign_tasks(
    dataset_id: str,
    X: np.ndarray,
    y: np.ndarray,
    *,
    include_sp_only: bool = False,
    include_label_fuse: bool = False,
    seed: int = 0,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    common = {
        "X": X,
        "y_true": y,
        "dataset_id": dataset_id,
        "bg_type": "none",
        "bg_fraction_target": 0.0,
        "scale_stress": False,
        "seed": seed,
        "noise_mode": "assign",
        "save_labels_dir": LABELS_DIR,
    }

    # DistFuse 0.4.1 frozen default + size diagnostic
    tasks.append({**common, "method_id": "distlagfuse_plscan_dist_nobg", "mode": "unknown_k"})
    tasks.append({**common, "method_id": "distlagfuse_plscan_size_nobg", "mode": "unknown_k"})
    if include_sp_only:
        tasks.append(
            {
                **common,
                "method_id": "distlagfuse_sp_plscan_dist_nobg",
                "mode": "unknown_k",
                "method_kwargs": {"distance": _sp_only_distance()},
            }
        )
        tasks.append(
            {
                **common,
                "method_id": "distlagfuse_sp_plscan_size_nobg",
                "mode": "unknown_k",
                "method_kwargs": {"distance": _sp_only_distance()},
            }
        )
    if include_label_fuse:
        tasks.append({**common, "method_id": "distlabellagfuse_plscan_dist", "mode": "unknown_k"})

    # Density & graph baselines (unknown_k)
    for m in ("catch22_plscan", "scattering_plscan", "snf_cluster", "knn_leiden"):
        tasks.append({**common, "method_id": m, "mode": "unknown_k"})

    # Partition baselines (unknown_k & oracle_k)
    for m in ("kmeans_znorm", "kshape", "kasba"):
        tasks.append({**common, "method_id": m, "mode": "unknown_k"})
        tasks.append({**common, "method_id": m, "mode": "oracle_k"})

    return tasks


def _build_background_tasks(
    dataset_id: str,
    X: np.ndarray,
    y: np.ndarray,
    *,
    bg_fraction_target: float,
    n_bg_target: int,
    seed: int = 0,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    common = {
        "X": X,
        "y_true": y,
        "dataset_id": dataset_id,
        "bg_type": "ood",
        "bg_fraction_target": float(bg_fraction_target),
        "n_bg_target": int(n_bg_target),
        "scale_stress": False,
        "seed": seed,
        "noise_mode": "background",
        "save_labels_dir": LABELS_DIR,
    }

    for m in (
        "distlagfuse_plscan_dist_lr",
        "distlagfuse_plscan_size_lr",
        "distlabellagfuse_plscan_dist",
        "catch22_hdbscan",
        "catch22_plscan",
        "scattering_plscan",
        "snf_cluster",
        "knn_leiden",
    ):
        tasks.append({**common, "method_id": m, "mode": "unknown_k"})

    for m in ("kmeans_znorm", "kshape", "kasba"):
        tasks.append({**common, "method_id": m, "mode": "unknown_k"})
        tasks.append({**common, "method_id": m, "mode": "oracle_k"})

    return tasks


def _generate_figures(df: pd.DataFrame, mixing_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "font.size": 9,
        }
    )

    # 1. S&P 500 figure: 4 panels (daily/weekly x raw/market-removed)
    sp_datasets = [
        ("sp500_daily_raw", "S&P 500 Daily Raw"),
        ("sp500_daily_market_removed", "S&P 500 Daily Market-Removed"),
        ("sp500_weekly_raw", "S&P 500 Weekly Raw"),
        ("sp500_weekly_market_removed", "S&P 500 Weekly Market-Removed"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    for ax, (ds_id, title) in zip(axes.flat, sp_datasets):
        sub = df[(df["dataset_id"] == ds_id) & (df["status"] == "ok")].copy()
        sub["label"] = sub["method_id"] + " (" + sub["mode"] + ")"
        sub = sub.sort_values("ari_strict", ascending=True)
        colors = [
            BLUE
            if "distlagfuse" in m and "dist" in m
            else PURPLE
            if "distlagfuse" in m
            else ORANGE
            if mode == "oracle_k"
            else AQUA
            for m, mode in zip(sub["method_id"], sub["mode"])
        ]
        ax.barh(sub["label"], sub["ari_strict"].fillna(0.0), color=colors)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("ARI strict (GICS Sector)")
        for i, v in enumerate(sub["ari_strict"].fillna(0.0)):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7.5)
    fig.suptitle("S&P 500 GICS Sector Clustering (DistFuse 0.4.1 Frozen Default vs Baselines)", fontsize=12)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "sp500_sectors.png", dpi=150)
    plt.close(fig)

    # 2. BDG2 Site & 2-meter Building Type figure
    bdg_datasets = [
        ("bdg2_site_daily", "BDG2 Site (Daily Electricity, K=16)", "ari_strict"),
        ("bdg2_site_weekly", "BDG2 Site (Weekly Electricity, K=16)", "ari_strict"),
        ("bdg2_2meter_type_daily", "BDG2 Type (2-Meter Elec+CHW, K=12)", "ari_strict"),
        ("bdg2_1meter_elec_type_daily", "BDG2 Type (1-Meter Elec Control, K=12)", "ari_strict"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    for ax, (ds_id, title, col) in zip(axes.flat, bdg_datasets):
        sub = df[(df["dataset_id"] == ds_id) & (df["status"] == "ok")].copy()
        sub["label"] = sub["method_id"] + " (" + sub["mode"] + ")"
        sub = sub.sort_values(col, ascending=True)
        colors = [
            BLUE
            if "dist" in m and ("distlagfuse" in m or "distlabellagfuse" in m)
            else PURPLE
            if "distlagfuse" in m
            else ORANGE
            if mode == "oracle_k"
            else AQUA
            for m, mode in zip(sub["method_id"], sub["mode"])
        ]
        ax.barh(sub["label"], sub[col].fillna(0.0), color=colors)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("ARI strict")
        for i, v in enumerate(sub[col].fillna(0.0)):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7.5)
    fig.suptitle("BDG2 Site Classification & 2-Meter Building Type", fontsize=12)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "bdg2_site_and_type.png", dpi=150)
    plt.close(fig)

    # 3. Stocks-in-buildings separation figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    inj = df[(df["dataset_id"] == "bdg2_stocks_injected_daily") & (df["status"] == "ok")].copy()
    inj["label"] = inj["method_id"] + " (" + inj["mode"] + ")"
    inj = inj.sort_values("ari_all", ascending=True)
    y_pos = np.arange(len(inj))
    h = 0.28
    ax1.barh(y_pos + h, inj["ari_all"].fillna(0.0), height=h, color=BLUE, label="ARI all")
    ax1.barh(y_pos, inj["background_f1"].fillna(0.0), height=h, color=AQUA, label="Background F1")
    ax1.barh(y_pos - h, inj["outlier_f_star"].fillna(0.0), height=h, color=ORANGE, label="Outlier F*")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(inj["label"])
    ax1.set_xlabel("Score (higher is better)")
    ax1.set_title("BDG2 + 251 S&P 500 Stocks: Protocol Metrics", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8)

    mix = mixing_df.copy()
    mix["label"] = mix["method_id"] + " (" + mix["mode"] + ")"
    mix = mix.sort_values("foreign_in_host", ascending=False)
    y2 = np.arange(len(mix))
    ax2.barh(y2, mix["foreign_in_host"], color=RED, label="Stocks in building clusters")
    ax2.barh(
        y2,
        mix["foreign_unassigned"],
        left=mix["foreign_in_host"],
        color=AQUA,
        label="Stocks unassigned (-1)",
    )
    ax2.barh(
        y2,
        mix["foreign_in_foreign"],
        left=mix["foreign_in_host"] + mix["foreign_unassigned"],
        color=BLUE,
        label="Stocks in own clusters",
    )
    ax2.set_yticks(y2)
    ax2.set_yticklabels(mix["label"])
    ax2.set_xlabel("Count of 251 injected stocks")
    ax2.set_title("Foreign Series Disposition (Majority-Cluster Mixing)", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "stocks_in_buildings.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run real_panels benchmark (Task 3.5)")
    parser.add_argument("--outer-workers", type=int, default=4)
    parser.add_argument("--timeout-sec", type=float, default=600.0)
    parser.add_argument("--rerun-errors", action="store_true")
    args = parser.parse_args(argv)

    runner = BenchmarkRunner(
        benchmark_id="real_panels",
        split="public",
        cache_dir=CACHE_DIR,
        timeout_sec=float(args.timeout_sec),
        outer_workers=int(args.outer_workers),
    )

    # 1. Load S&P 500 (daily & weekly; raw & market-removed)
    sp_daily = load_sp500(freq="B", use_returns=True)
    sp_weekly = load_sp500(freq="W", use_returns=True)
    sp_daily_mr = _remove_market_factor(sp_daily.X)
    sp_weekly_mr = _remove_market_factor(sp_weekly.X)

    # 2. Load BDG2
    bdg_daily = load_bdg2(freq="D", meters=("electricity",), label_col="primaryspaceusage")
    bdg_weekly = load_bdg2(freq="W", meters=("electricity",), label_col="primaryspaceusage")
    bdg_2m = load_bdg2(
        freq="D", meters=("electricity", "chilledwater"), label_col="primaryspaceusage"
    )
    bdg_site_daily_y = np.asarray(bdg_daily.meta["site_y"], dtype=np.int64)
    bdg_site_weekly_y = np.asarray(bdg_weekly.meta["site_y"], dtype=np.int64)

    # 2c. BDG2 + 251 S&P 500 stocks injected
    n_bg = int(0.2 * len(bdg_daily.X))  # 251
    close_tail = _load_sp500_close_tail(bdg_daily.X.shape[1])
    rng = np.random.default_rng(0)
    chosen_cols = rng.choice(close_tail.columns, n_bg, replace=False)
    stocks_x = close_tail[chosen_cols].to_numpy().T[:, :, None].astype(np.float32)
    X_inj = np.concatenate([bdg_daily.X, stocks_x], axis=0)
    y_inj = np.concatenate([bdg_daily.y, np.full(n_bg, -1, dtype=np.int64)])
    foreign_mask = np.concatenate(
        [np.zeros(len(bdg_daily.X), dtype=bool), np.ones(n_bg, dtype=bool)]
    )
    bg_frac_target = round(n_bg / len(X_inj), 6)

    tasks: list[dict[str, Any]] = []
    # Part 1: S&P 500
    tasks.extend(_build_assign_tasks("sp500_daily_raw", sp_daily.X, sp_daily.y, include_sp_only=True))
    tasks.extend(
        _build_assign_tasks("sp500_daily_market_removed", sp_daily_mr, sp_daily.y, include_sp_only=True)
    )
    tasks.extend(_build_assign_tasks("sp500_weekly_raw", sp_weekly.X, sp_weekly.y, include_sp_only=True))
    tasks.extend(
        _build_assign_tasks(
            "sp500_weekly_market_removed", sp_weekly_mr, sp_weekly.y, include_sp_only=True
        )
    )

    # Part 2a: BDG2 site classification
    tasks.extend(
        _build_assign_tasks("bdg2_site_daily", bdg_daily.X, bdg_site_daily_y, include_sp_only=True)
    )
    tasks.extend(
        _build_assign_tasks("bdg2_site_weekly", bdg_weekly.X, bdg_site_weekly_y, include_sp_only=True)
    )

    # Part 2b: BDG2 building type on 2 meters (+ 1-meter control)
    tasks.extend(
        _build_assign_tasks(
            "bdg2_2meter_type_daily", bdg_2m.X, bdg_2m.y, include_label_fuse=True
        )
    )
    tasks.extend(
        _build_assign_tasks(
            "bdg2_1meter_elec_type_daily", bdg_2m.X[:, :, :1], bdg_2m.y, include_label_fuse=True
        )
    )

    # Part 2c: BDG2 + S&P 500 stocks injected
    tasks.extend(
        _build_background_tasks(
            "bdg2_stocks_injected_daily",
            X_inj,
            y_inj,
            bg_fraction_target=bg_frac_target,
            n_bg_target=n_bg,
            seed=0,
        )
    )

    for task in tasks:
        if args.rerun_errors:
            ck = make_cache_key(
                dataset_id=task["dataset_id"],
                bg_type=task["bg_type"],
                bg_fraction_target=task["bg_fraction_target"],
                scale_stress=task["scale_stress"],
                seed=task["seed"],
                method_id=task["method_id"],
                mode=task["mode"],
                noise_mode=task["noise_mode"],
            )
            cfile = CACHE_DIR / f"{ck}.json"
            should_rerun = True
            if cfile.exists():
                with cfile.open("r", encoding="utf-8") as fh:
                    cached = json.load(fh)
                if cached.get("status") == "ok" or (
                    cached.get("status") == "timeout"
                    and float((cached.get("metrics") or {}).get("runtime_sec") or 0.0)
                    >= float(args.timeout_sec)
                ):
                    should_rerun = False
            task["rerun_errors"] = should_rerun
        if task["method_id"] in ("kmeans_znorm", "kshape", "kasba"):
            mk = dict(task.get("method_kwargs") or {})
            mk.setdefault("timeout_sec", float(args.timeout_sec))
            task["method_kwargs"] = mk

    print(f"Running {len(tasks)} isolated tasks (outer_workers={args.outer_workers})...")
    records = runner.run_many(tasks)
    records = apply_timeout_cap(records, float(args.timeout_sec))
    json_path, csv_path = runner.save_artifacts(RESULTS_DIR, records)

    # Part 3: Optional panels check
    optional_panels = [
        check_optional_panel(name, probe_remote=False)
        for name in ("Berka", "Rossmann", "Low Carbon London")
    ]
    with json_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    payload["optional_panels"] = optional_panels
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)

    # Compute stocks-in-buildings mixing_majority table
    mixing_rows: list[dict[str, Any]] = []
    for rec in records:
        if rec["dataset_id"] != "bdg2_stocks_injected_daily":
            continue
        ck = make_cache_key(
            dataset_id=rec["dataset_id"],
            bg_type=rec["bg_type"],
            bg_fraction_target=rec["bg_fraction_target"],
            scale_stress=rec["scale_stress"],
            seed=rec["seed"],
            method_id=rec["method_id"],
            mode=rec["mode"],
            noise_mode=rec["noise_mode"],
        )
        lbl_path = LABELS_DIR / f"{ck}.npy"
        row: dict[str, Any] = {
            "method_id": rec["method_id"],
            "mode": rec["mode"],
            "status": rec["status"],
            "n_clusters": rec["metrics"]["n_clusters"],
            "ari_all": rec["metrics"]["ari_all"],
            "background_f1": rec["metrics"]["background_f1"],
            "background_leak": rec["metrics"]["background_leak"],
            "outlier_f_star": rec["metrics"]["outlier_f_star"],
        }
        if rec["status"] == "ok" and lbl_path.exists():
            labels = np.load(lbl_path)
            row.update(_mixing_majority(labels, foreign_mask))
        else:
            row.update(
                {
                    "foreign_in_host": None,
                    "foreign_in_foreign": None,
                    "foreign_unassigned": None,
                    "foreign_in_tie": None,
                    "host_in_foreign": None,
                    "foreign_in_any_mixed_strict": None,
                }
            )
        mixing_rows.append(row)

    mixing_df = pd.DataFrame(mixing_rows)
    mixing_df.to_csv(RESULTS_DIR / "stocks_in_buildings_mixing.csv", index=False)

    summary_df = pd.read_csv(csv_path)
    _generate_figures(summary_df, mixing_df.dropna(subset=["foreign_in_host"]))

    n_ok = int((summary_df["status"] == "ok").sum())
    print(f"Completed: {n_ok}/{len(summary_df)} runs ok. Artifacts in {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
