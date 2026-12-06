#!/usr/bin/env python3
"""Programmatic LaTeX table and publication-grade PDF figure builder for DistFuse arXiv v1.

Reads EXCLUSIVELY from `paper/data/master_results.json` (built by `paper/scripts/audit_numbers.py`).
Never reads raw benchmark caches and never hardcodes numeric results (except conceptual
architecture labels in Fig 1).

Outputs:
  paper/tables/*.tex  (9 booktabs LaTeX tables)
  paper/figures/*.pdf (14 vector PDF figures: fig1, fig2, fig3a..fig3d, fig4, fig5, fig6a..fig6d, fig7a, fig7b)

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \\
        .venv/bin/python paper/scripts/build_figures.py [--allow-missing-holdout3]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any

# Pin thread counts before importing numpy/matplotlib
for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MASTER = REPO_ROOT / "paper" / "data" / "master_results.json"
DEFAULT_TABLES_DIR = REPO_ROOT / "paper" / "tables"
DEFAULT_FIGURES_DIR = REPO_ROOT / "paper" / "figures"

# ---------------------------------------------------------------------------
# Visual theme: colorblind-safe Okabe-Ito + Paul Tol publication palette
# ---------------------------------------------------------------------------

PALETTE = {
    "blue": "#0072B2",       # DistLagFuse (primary)
    "vermilion": "#D55E00",  # DistLabelLagFuse / highlight
    "green": "#009E73",      # kNN + Leiden / rescue / positive
    "orange": "#E69F00",     # catch22 + PLSCAN / secondary accent
    "purple": "#CC79A7",     # k-Shape / catch22 + HDBSCAN
    "skyblue": "#56B4E9",    # Scattering + PLSCAN / secondary blue
    "indigo": "#332288",     # KASBA
    "brown": "#8C564B",      # SNF
    "gray": "#6E7781",       # k-means / neutral baseline
    "darkgray": "#24292F",   # primary text / axes
    "lightgray": "#D0D7DE",  # subtle dividers / grid
    "bg_tint": "#F6F8FA",    # soft panel tint
    "blue_tint": "#E8F3FA",
    "green_tint": "#E6F6F0",
    "orange_tint": "#FEF4E5",
    "purple_tint": "#F9EDF4",
    "red_tint": "#FDECE6",
}

METHOD_DISPLAY: dict[str, str] = {
    "distlagfuse_plscan_dist_assign": "DistLagFuse (dist)",
    "distlagfuse_plscan_size_assign": "DistLagFuse (size)",
    "distlagfuse_plscan_dist_lr": "DistLagFuse (LR)",
    "distlagfuse_plscan_dist_nobg": "DistLagFuse (no-BG)",
    "distlagfuse_plscan_size_lr": "DistLagFuse (size+LR)",
    "distlagfuse_plscan_size_nobg": "DistLagFuse (size, no-BG)",
    "distlagfuse_sp_plscan_dist_nobg": "DistLagFuse-Sp (dist)",
    "distlagfuse_sp_plscan_size_nobg": "DistLagFuse-Sp (size)",
    "distlagfuse_plscan_dist_lr_unscaled_ms": "DistLagFuse (unscaled ms)",
    "distlabellagfuse_plscan_dist_assign": "DistLabelLagFuse",
    "distlabellagfuse_plscan_dist": "DistLabelLagFuse",
    "distlagfuse_v041_dist_autolag": "DistLagFuse (dist, auto-lag)",
    "distlagfuse_v041_dist_autotune": "DistLagFuse (dist, auto\\_tune)",
    "distlagfuse_v041_size_autotune": "DistLagFuse (size, auto\\_tune)",
    "distlagfuse_v041_noshift": "DistLagFuse (no-shift)",
    "distlagfuse_v041_shift1_autotune": "DistLagFuseShift1",
    "distlabellagfuse_v041_dist_autotune": "DistLabelLagFuse",
    "kmeans_znorm": "$k$-means (z-norm)",
    "kshape": "$k$-Shape",
    "kasba": "KASBA",
    "kmedoids_dtw": "$k$-medoids (DTW)",
    "kmedoids_msm": "$k$-medoids (MSM)",
    "catch22_plscan": "catch22 + PLSCAN",
    "catch22_hdbscan": "catch22 + HDBSCAN",
    "scattering_plscan": "Scattering + PLSCAN",
    "snf_cluster": "SNF + PLSCAN",
    "knn_leiden": "kNN + Leiden",
}

PLAIN_METHOD_DISPLAY: dict[str, str] = {
    "distlagfuse_plscan_dist_assign": "DistLagFuse (dist)",
    "distlagfuse_plscan_size_assign": "DistLagFuse (size)",
    "distlagfuse_plscan_dist_lr": "DistLagFuse (LR)",
    "distlagfuse_plscan_dist_lr_unscaled_ms": "DistLagFuse (unscaled)",
    "distlagfuse_plscan_dist_nobg": "DistLagFuse (no-BG)",
    "distlabellagfuse_plscan_dist_assign": "DistLabelLagFuse",
    "distlabellagfuse_plscan_dist": "DistLabelLagFuse",
    "kmeans_znorm": "k-means (z-norm)",
    "kshape": "k-Shape",
    "kasba": "KASBA",
    "kmedoids_dtw": "k-medoids (DTW)",
    "kmedoids_msm": "k-medoids (MSM)",
    "catch22_plscan": "catch22 + PLSCAN",
    "catch22_hdbscan": "catch22 + HDBSCAN",
    "scattering_plscan": "Scattering + PLSCAN",
    "snf_cluster": "SNF + PLSCAN",
    "knn_leiden": "kNN + Leiden",
    "DistLagFuse (dist+LR)": "DistLagFuse (LR)",
    "DistLagFuse (dist)": "DistLagFuse (dist)",
    "DistLagFuse (size)": "DistLagFuse (size)",
    "DistLagFuse (LR)": "DistLagFuse (LR)",
    "DistLagFuse (PLSCAN dist)": "DistLagFuse (default: PLSCAN-dist)",
    "DistLagFuse (PLSCAN size)": "DistLagFuse [S1: PLSCAN-size]",
    "DistLagFuse (PLSCAN dist+LR)": "DistLagFuse (default+LR)",
    "DistLagFuse (PLSCAN size+LR)": "DistLagFuse [S1: size+LR]",
    "DistLagFuse (DBCV)": "DistLagFuse [S1: DBCV]",
    "DistLagFuse (DISCO)": "DistLagFuse [S1: DISCO]",
    "DistLagFuse (DBCV+LR)": "DistLagFuse [S1: DBCV+LR]",
    "DistLagFuse (DISCO+LR)": "DistLagFuse [S1: DISCO+LR]",
    "DistLagFuse (A5m)": "DistLagFuse [S1: A5m]",
    "catch22+PLSCAN": "catch22 + PLSCAN",
    "catch22+HDBSCAN": "catch22 + HDBSCAN",
}


def setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "mathtext.fontset": "stixsans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "semibold",
            "axes.labelsize": 8.5,
            "axes.labelcolor": PALETTE["darkgray"],
            "axes.edgecolor": "#4B5563",
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "xtick.color": PALETTE["darkgray"],
            "ytick.color": PALETTE["darkgray"],
            "legend.fontsize": 7.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": PALETTE["lightgray"],
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


# ---------------------------------------------------------------------------
# Formatting & LaTeX escaping utilities
# ---------------------------------------------------------------------------


def tex_escape(text: str) -> str:
    """Escape LaTeX special characters in plain text strings."""
    s = str(text)
    repl = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ]
    for a, b in repl:
        s = s.replace(a, b)
    return s


def is_valid_num(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float)) and not (math.isnan(x) or math.isinf(x))


def fmt_num(x: Any, decimals: int = 3, bold: bool = False, dash: str = "--") -> str:
    if not is_valid_num(x):
        return dash
    s = f"{float(x):.{decimals}f}"
    return f"\\textbf{{{s}}}" if bold else s


def fmt_signed(x: Any, decimals: int = 3, bold: bool = False) -> str:
    if not is_valid_num(x):
        return "--"
    s = f"{float(x):+.{decimals}f}"
    return f"\\textbf{{{s}}}" if bold else s


def fmt_med_iqr(med: Any, iqr: Any, decimals: int = 3, bold: bool = False) -> str:
    if not is_valid_num(med):
        return "--"
    m_str = f"{float(med):.{decimals}f}"
    if is_valid_num(iqr):
        i_str = f"{float(iqr):.{decimals}f}"
        body = f"{m_str} \\pm {i_str}"
    else:
        body = m_str
    return f"$\\mathbf{{{body}}}$" if bold else f"${body}$"


def fmt_pct(x: Any, decimals: int = 1, bold: bool = False) -> str:
    if not is_valid_num(x):
        return "--"
    s = f"{100.0 * float(x):.{decimals}f}\\%"
    return f"\\textbf{{{s}}}" if bold else s


def fmt_sec(x: Any, decimals: int = 1) -> str:
    if not is_valid_num(x):
        return "--"
    val = float(x)
    if val >= 1000.0:
        return f"{val:,.0f}"
    if val >= 100.0:
        return f"{val:.1f}"
    return f"{val:.{decimals}f}"


def fmt_pval(p: Any) -> str:
    if not is_valid_num(p):
        return "--"
    pv = float(p)
    if pv < 1e-4:
        exp = int(math.floor(math.log10(pv))) if pv > 0 else -16
        mant = pv / (10**exp) if pv > 0 else 0.0
        if pv == 0.0:
            return "$< 10^{-16}$"
        return f"${mant:.1f} \\times 10^{{{exp}}}$"
    return f"${pv:.4f}$"


def fmt_pval_plain(p: Any) -> str:
    if not is_valid_num(p):
        return "n/a"
    pv = float(p)
    if pv == 0.0:
        return "p < 1e-16"
    if pv < 1e-3:
        return f"p = {pv:.1e}"
    return f"p = {pv:.3f}"


def best_indices(values: list[float | None], higher_is_better: bool = True, tol: float = 1e-9) -> set[int]:
    valid = [(i, float(v)) for i, v in enumerate(values) if is_valid_num(v)]
    if not valid:
        return set()
    target = max(v for _, v in valid) if higher_is_better else min(v for _, v in valid)
    return {i for i, v in valid if abs(v - target) <= tol}


def write_tex(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "% Auto-generated by paper/scripts/build_figures.py from paper/data/master_results.json\n"
        "% DO NOT EDIT MANUALLY — re-run build_figures.py after updating master_results.json.\n"
    )
    path.write_text(header + content.strip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# TABLE 1: Synthetic Core Benchmark (Study 2.1)
# ---------------------------------------------------------------------------


def build_tab_synthetic_v04(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["synthetic_v04_core"]
    by_ds = study["headline_tables"]["by_dataset_bg_method"]
    aggs = study["headline_tables"]["aggregates"]

    method_order = [
        "distlagfuse_v041_dist_autolag",
        "distlagfuse_v041_dist_autotune",
        "distlagfuse_v041_size_autotune",
        "distlagfuse_v041_shift1_autotune",
        "distlagfuse_v041_noshift",
        "distlabellagfuse_v041_dist_autotune",
    ]

    # Index by (method_id, bg_type, dataset_id)
    idx: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in by_ds:
        idx[(r["method_id"], r["bg_type"], r["dataset_id"])] = r

    agg_idx: dict[tuple[str, str, float], dict[str, Any]] = {}
    for a in aggs:
        gb = a["group_by"]
        agg_idx[(gb["method_id"], gb["bg_type"], round(float(gb["bg_fraction_target"]), 3))] = a

    def group_med_iqr(method_id: str, bg_type: str, prefix: str, metric: str) -> tuple[float | None, float | None]:
        rows = [
            r
            for (m, bg, ds), r in idx.items()
            if m == method_id and bg == bg_type and ds.startswith(prefix)
        ]
        if len(rows) == 1:
            return rows[0][f"{metric}_median"], rows[0][f"{metric}_iqr"]
        vals = [r[f"{metric}_median"] for r in rows if is_valid_num(r.get(f"{metric}_median"))]
        if not vals:
            return None, None
        q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        return float(q50), float(q75 - q25)

    rows_data: list[dict[str, Any]] = []
    for mid in method_order:
        clean_agg = agg_idx[(mid, "none", 0.0)]
        ood_agg = agg_idx[(mid, "ood", 0.167)]
        h1_c = group_med_iqr(mid, "none", "HIST-1D", "ari_strict")
        h2_c = group_med_iqr(mid, "none", "HIST-2D", "ari_strict")
        ns_c = group_med_iqr(mid, "none", "N-sweep/", "ari_strict")
        ds_sh_b = group_med_iqr(mid, "ood", "D-sweep/shared/", "ari_all")
        ds_di_b = group_med_iqr(mid, "ood", "D-sweep/distractor/", "ari_all")
        bf1_b = group_med_iqr(mid, "ood", "", "background_f1")
        rows_data.append(
            {
                "mid": mid,
                "label": METHOD_DISPLAY[mid],
                "h1_c": h1_c,
                "h2_c": h2_c,
                "ns_c": ns_c,
                "clean_all": (clean_agg["ari_all_median"], clean_agg["ari_all_iqr"]),
                "ds_sh_b": ds_sh_b,
                "ds_di_b": ds_di_b,
                "ood_all": (ood_agg["ari_all_median"], ood_agg["ari_all_iqr"]),
                "bf1_b": bf1_b[0],
            }
        )

    best_clean = best_indices([r["clean_all"][0] for r in rows_data], True)
    best_ood = best_indices([r["ood_all"][0] for r in rows_data], True)
    best_h1 = best_indices([r["h1_c"][0] for r in rows_data], True)
    best_h2 = best_indices([r["h2_c"][0] for r in rows_data], True)
    best_ns = best_indices([r["ns_c"][0] for r in rows_data], True)
    best_sh = best_indices([r["ds_sh_b"][0] for r in rows_data], True)
    best_di = best_indices([r["ds_di_b"][0] for r in rows_data], True)
    best_bf1 = best_indices([r["bf1_b"] for r in rows_data], True)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Synthetic core benchmark (\texttt{synthetic\_v04\_core}, 6 architectures $\times$ 25 configurations $\times$ 2 regimes $\times$ 5 dev seeds = 1{,}500/1{,}500 completed runs). Values report median $\pm$ IQR: \textsc{HIST-1D}/\textsc{2D} (20/100-class panels) over 5 dev seeds; sweeps over configuration medians (\emph{N-sweep}: panel size; \emph{D-shared}: all channels informative; \emph{D-distr.}: 1 informative + $D{-}1$ distractor channels); \emph{All Clean} ($n=125$, 0\% background, scored by $\text{ARI}_{\text{strict}}$ $\uparrow$, which merges unassigned labels) and \emph{All +BG} ($n=120$ at 16.7\% unstructured random synthetic background, excluding \textsc{HIST-3D} at 9.1\%, $n=5$, scored by singletonized $\text{ARI}_{\text{all}}$ $\uparrow$ and explicit \texttt{-1} BG $\text{F}_1$ $\uparrow$).}",
        r"\label{tab:synthetic-v04}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccc|cccc}",
        r"\toprule",
        r" & \multicolumn{4}{c}{\textbf{Clean ($\text{ARI}_{\text{strict}}$)}} & \multicolumn{4}{c}{\textbf{+Random BG ($\text{ARI}_{\text{all}}$ / BG $\text{F}_1$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"\textbf{Method} & \textbf{HIST-1D} & \textbf{HIST-2D} & \textbf{N-sweep} & \textbf{All Clean} & \textbf{D-shared} & \textbf{D-distr.} & \textbf{All +BG} & \textbf{BG F$_1$} \\",
        r"\midrule",
    ]
    for i, r in enumerate(rows_data):
        if i == len(rows_data) - 1:
            lines.append(r"\midrule")
        cells = [
            r["label"],
            fmt_med_iqr(*r["h1_c"], bold=(i in best_h1)),
            fmt_med_iqr(*r["h2_c"], bold=(i in best_h2)),
            fmt_num(r["ns_c"][0], bold=(i in best_ns)),
            fmt_med_iqr(*r["clean_all"], bold=(i in best_clean)),
            fmt_num(r["ds_sh_b"][0], bold=(i in best_sh)),
            fmt_num(r["ds_di_b"][0], bold=(i in best_di)),
            fmt_med_iqr(*r["ood_all"], bold=(i in best_ood)),
            fmt_num(r["bf1_b"], bold=(i in best_bf1)),
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    out_path = out_dir / "tab_synthetic_v04.tex"
    write_tex(out_path, "\n".join(lines))
    return out_path


# ---------------------------------------------------------------------------
# TABLE 2: Auto-Calibration Selectors & min_ms Audit (Study 2.3)
# ---------------------------------------------------------------------------


def build_tab_autocal_selectors(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["plscan_vs_dbcv_disco"]
    ht = study["headline_tables"]
    st = study["statistical_tests"]

    native_t1 = ht["native_tier1_summary"]
    tier1 = {r["selector"]: r for r in ht["tier1_summary"]}
    min_ms_rows = ht["min_ms_audit_summary"]
    counts = ht["counts"]

    # Order for Panel A: 5 native label-free selectors + 3 unscaled (shared-threshold) PLSCAN variants
    panel_a = [
        (
            "{[S1: PLSCAN-dist]} + $\\text{min\\_ms}$ (frozen default)",
            native_t1[0]["primary_ari_median"],
            native_t1[0]["primary_ari_iqr"],
            native_t1[0]["primary_ari_mean"],
            native_t1[0]["bg_ari_all_median"],
            native_t1[0]["bg_f1_median"],
            native_t1[0]["nobg_ari_strict_median"],
            native_t1[0]["cat_fail_lt_m010_vs_best"],
            native_t1[0]["selector_time_median_s"],
        ),
        (
            "{[S1: PLSCAN-size]} + $\\text{min\\_ms}$",
            native_t1[1]["primary_ari_median"],
            native_t1[1]["primary_ari_iqr"],
            native_t1[1]["primary_ari_mean"],
            native_t1[1]["bg_ari_all_median"],
            native_t1[1]["bg_f1_median"],
            native_t1[1]["nobg_ari_strict_median"],
            native_t1[1]["cat_fail_lt_m010_vs_best"],
            native_t1[1]["selector_time_median_s"],
        ),
        (
            "{[S1: A5m]} (perm-null grid heuristic)",
            native_t1[2]["primary_ari_median"],
            native_t1[2]["primary_ari_iqr"],
            native_t1[2]["primary_ari_mean"],
            native_t1[2]["bg_ari_all_median"],
            native_t1[2]["bg_f1_median"],
            native_t1[2]["nobg_ari_strict_median"],
            native_t1[2]["cat_fail_lt_m010_vs_best"],
            native_t1[2]["selector_time_median_s"],
        ),
        (
            "{[S1: DISCO]} (density validity index)",
            native_t1[4]["primary_ari_median"],
            native_t1[4]["primary_ari_iqr"],
            native_t1[4]["primary_ari_mean"],
            native_t1[4]["bg_ari_all_median"],
            native_t1[4]["bg_f1_median"],
            native_t1[4]["nobg_ari_strict_median"],
            native_t1[4]["cat_fail_lt_m010_vs_best"],
            native_t1[4]["selector_time_median_s"],
        ),
        (
            "{[S1: DBCV]} (density validity index)",
            native_t1[3]["primary_ari_median"],
            native_t1[3]["primary_ari_iqr"],
            native_t1[3]["primary_ari_mean"],
            native_t1[3]["bg_ari_all_median"],
            native_t1[3]["bg_f1_median"],
            native_t1[3]["nobg_ari_strict_median"],
            native_t1[3]["cat_fail_lt_m010_vs_best"],
            native_t1[3]["selector_time_median_s"],
        ),
        (
            "{[S1: PLSCAN-dist]} unscaled (shared thresh.)",
            tier1["plscan_distance"]["primary_ari_median"],
            tier1["plscan_distance"]["primary_ari_iqr"],
            tier1["plscan_distance"]["primary_ari_mean"],
            tier1["plscan_distance"]["bg_ari_all_median"],
            tier1["plscan_distance"]["bg_f1_median"],
            tier1["plscan_distance"]["nobg_ari_strict_median"],
            tier1["plscan_distance"]["cat_fail_lt_m010_vs_best"],
            tier1["plscan_distance"]["selector_time_median_s"],
        ),
        (
            "{[S1: PLSCAN-size]} unscaled (shared thresh.)",
            tier1["plscan_size"]["primary_ari_median"],
            tier1["plscan_size"]["primary_ari_iqr"],
            tier1["plscan_size"]["primary_ari_mean"],
            tier1["plscan_size"]["bg_ari_all_median"],
            tier1["plscan_size"]["bg_f1_median"],
            tier1["plscan_size"]["nobg_ari_strict_median"],
            tier1["plscan_size"]["cat_fail_lt_m010_vs_best"],
            tier1["plscan_size"]["selector_time_median_s"],
        ),
        (
            "{[S1: PLSCAN-35log]} unscaled ($m_s \\in \\{3,5,\\log_2 N\\}$)",
            tier1["plscan_35log"]["primary_ari_median"],
            tier1["plscan_35log"]["primary_ari_iqr"],
            tier1["plscan_35log"]["primary_ari_mean"],
            tier1["plscan_35log"]["bg_ari_all_median"],
            tier1["plscan_35log"]["bg_f1_median"],
            tier1["plscan_35log"]["nobg_ari_strict_median"],
            tier1["plscan_35log"]["cat_fail_lt_m010_vs_best"],
            tier1["plscan_35log"]["selector_time_median_s"],
        ),
    ]

    b_med = best_indices([x[1] for x in panel_a[:5]], True)
    b_mean = best_indices([x[3] for x in panel_a[:5]], True)
    b_bg = best_indices([x[4] for x in panel_a[:5]], True)
    b_bf1 = best_indices([x[5] for x in panel_a[:5]], True)
    b_cl = best_indices([x[6] for x in panel_a[:5]], True)
    b_fail = best_indices([x[7] for x in panel_a[:5]], False)

    # Panel B: min_ms audit (95 dev BG datasets)
    variant_labels = {
        "per_view_min_ms": "Per-view $\\text{min\\_ms}$ (frozen)",
        "per_view_unscaled": "Per-view unscaled ($ms$)",
        "shared_thresh": "Shared threshold",
    }

    nat_p = st.get("native_bg_D_ge_2_dist_vs_size", {})
    w_nat = nat_p.get("wilcoxon", {})
    p_str = fmt_pval(w_nat.get("p_value")) if w_nat else "--"
    wl_str = f" ({w_nat['wins']}W/{w_nat['ties']}T/{w_nat['losses']}L)" if w_nat else ""

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{Controlled Stage-1 scale-selector calibration study (\\texttt{{plscan\\_vs\\_dbcv\\_disco}}, "
            f"strictly on \\texttt{{dev}} split: $N={counts['n_datasets_tier1']}$ Tier-1 datasets; "
            f"$N={counts['n_datasets_min_ms_audit']}$ unstructured random-background datasets for the $\\text{{min\\_ms}}$ audit; "
            f"0 holdout3 leakage). Every row holds the entire DistLagFuse pipeline identical (Stage~0 ECDF alignment, "
            f"Stage~2a--2b lag alignment and refinement, LR background rule) and replaces only the Stage-1 scale selector on the same fused matrix $\\bar{{U}}$. "
            f"\\emph{{Metrics:}} Primary ARI ($\\uparrow$) is singletonized $\\text{{ARI}}_{{\\text{{all}}}}$ on BG panels and $\\text{{ARI}}_{{\\text{{strict}}}}$ on clean panels; "
            f"BG $\\text{{F}}_1$ ($\\uparrow$) scores explicit \\texttt{{-1}} claims only; BG Leak ($\\downarrow$) is the fraction of true background leaked into signal clusters; "
            f"Cat.\\ Fail ($\\downarrow$) is the share of panels trailing the best selector by $>0.10$ ARI; $\\text{{min\\_ms}}$ is the adaptive logarithmic per-channel neighborhood floor. "
            f"Native \\texttt{{[S1: PLSCAN-dist]}}+\\minms\\ matches \\texttt{{[S1: A5m]}} at "
            f"\\textbf{{{native_t1[2]['selector_time_median_s']/native_t1[0]['selector_time_median_s']:.1f}$\\times$}} lower selector overhead; "
            f"dist vs.\\ size on native $D\\ge 2$ BG gives Wilcoxon $p={p_str.strip('$')}${wl_str}.}}"
        ),
        r"\label{tab:autocal-selectors}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{(a) Tier-1 Stage-1 Label-Free Scale-Selector Calibration ($N=190$ dev datasets; 100\% completed)}} \\",
        r"\midrule",
        r"\textbf{Stage-1 Scale Selector} & \textbf{Primary ARI (Med $\pm$ IQR)} & \textbf{Mean} & \textbf{BG ARI$_{\text{all}}$} & \textbf{BG F$_1$} & \textbf{Clean ARI$_{\text{strict}}$} & \textbf{Cat.\ Fail $\downarrow$} & \textbf{Sel.\ Time (s)} \\",
        r"\midrule",
    ]
    for i, row in enumerate(panel_a):
        if i == 5:
            lines.append(r"\midrule")
        cells = [
            row[0],
            fmt_med_iqr(row[1], row[2], bold=(i in b_med)),
            fmt_num(row[3], bold=(i in b_mean)),
            fmt_num(row[4], bold=(i in b_bg)),
            fmt_num(row[5], bold=(i in b_bf1)),
            fmt_num(row[6], bold=(i in b_cl)),
            fmt_pct(row[7], bold=(i in b_fail)),
            fmt_sec(row[8], decimals=2),
        ]
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\midrule",
            f"\\multicolumn{{8}}{{l}}{{\\textbf{{(b) Background-Rule $\\text{{min\\_ms}}$ Scaling Audit ($N={counts['n_datasets_min_ms_audit']}$ dev BG datasets)}}}} \\\\",
            r"\midrule",
            r"\textbf{Persistence / BG Rule Variant} & \textbf{ARI$_{\text{all}}$ (Med $\pm$ IQR)} & \textbf{Mean} & \textbf{BG F$_1$} & \textbf{BG Leak} & \textbf{Coverage} & \textbf{Abstain} & \textbf{Mean view $ms$} \\",
            r"\midrule",
        ]
    )
    b_m_ari = best_indices([r["ari_all_median"] for r in min_ms_rows], True)
    b_m_bf1 = best_indices([r["background_f1_median"] for r in min_ms_rows], True)
    b_m_leak = best_indices([r["background_leak_median"] for r in min_ms_rows], False)
    for i, r in enumerate(min_ms_rows):
        lbl = f"PLSCAN({r['persistence_measure']}) -- {variant_labels.get(r['bg_variant'], tex_escape(r['bg_variant']))}"
        cells = [
            lbl,
            fmt_med_iqr(r["ari_all_median"], r["ari_all_iqr"], bold=(i in b_m_ari)),
            fmt_num(r["ari_all_mean"]),
            fmt_num(r["background_f1_median"], bold=(i in b_m_bf1)),
            fmt_num(r["background_leak_median"], bold=(i in b_m_leak)),
            fmt_num(r["coverage_median"]),
            fmt_num(r["abstain_share_median"]),
            fmt_num(r["mean_view_ms"], decimals=1),
        ]
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    out_path = out_dir / "tab_autocal_selectors.tex"
    write_tex(out_path, "\n".join(lines))
    return out_path


# ---------------------------------------------------------------------------
# TABLE 3: Component, Fusion, Stage-2, and BG-Rule Ablations (Study 2.4)
# ---------------------------------------------------------------------------


def build_tab_ablations(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["component_and_fusion_ablation"]
    rows = study["headline_tables"]["by_suite_and_method"]
    by_m: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_m.setdefault(r["method_id"], {})[r["suite"]] = r

    groups = [
        (
            "Stage-1 Distance Components (ECDF, $w=(1,2,1)$)",
            [
                ("comp_full_121", "Full: Spearman + Scattering + Ordinal (1:2:1)"),
                ("comp_sp_sc", "Spearman + Scattering (drop Ordinal)"),
                ("comp_sp_ord", "Spearman + Ordinal (drop Scattering)"),
                ("comp_sc_ord", "Scattering + Ordinal (drop Spearman)"),
                ("comp_sp", "Spearman only"),
                ("comp_sc", "Scattering only"),
                ("comp_ord", "Ordinal only"),
            ],
        ),
        (
            "Fusion Normalization \\& Component Weights",
            [
                ("norm_znorm", "z-score normalization (replaces ECDF)"),
                ("norm_minmax", "Min-Max normalization (replaces ECDF)"),
                ("w_111", "Weights (1:1:1)"),
                ("w_122", "Weights (1:2:2)"),
                ("w_141", "Weights (1:4:1)"),
                ("w_211", "Weights (2:1:1)"),
            ],
        ),
        (
            "Stage-2 Lag Refinement",
            [
                ("s2_lag_autotune", "Stage 2: \\texttt{max\\_lag=auto\\_tune}"),
                ("s2_lag_none", "Stage 2: \\texttt{max\\_lag=None} (zero-lag)"),
                ("s2_no_stage2", "No Stage 2 (Stage 1 only)"),
            ],
        ),
        (
            "Background Rule Variants",
            [
                ("bg_rule_L", "L-rule only (unanimous noise $\\to -1$)"),
                ("bg_rule_R", "R-rule only (unconfirmed S1 $\\to -2$)"),
                ("bg_rule_none", "No LR rule (PLSCAN noise only)"),
            ],
        ),
    ]

    cnt = study["provenance"]["counts"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{Component, fusion, Stage-2, and background-rule ablations "
            f"(\\texttt{{component\\_and\\_fusion\\_ablation}}, {cnt['n_ok']}/{cnt['n_total']} completed runs). "
            f"Medians across 15 synthetic clean, 15 synthetic +Random BG (unstructured synthetic background), "
            f"4 UEA clean, and 12 UEA +BG (real panels with injected background) configurations. "
            f"Reference default is \\emph{{Full (1:2:1)}} with ECDF fusion, Stage-2 \\texttt{{auto}} lag, and the \\texttt{{LR}} rule "
            f"(\\texttt{{L}}: unanimous per-channel noise $\\to -1$; \\texttt{{R}}: unconfirmed Stage-1 noise $\\to -2$). "
            f"\\emph{{Metrics:}} $\\text{{ARI}}_{{\\text{{strict}}}}$ ($\\uparrow$, clean), singletonized $\\text{{ARI}}_{{\\text{{all}}}}$ ($\\uparrow$, +BG), "
            f"BG $\\text{{F}}_1$ ($\\uparrow$, explicit \\texttt{{-1}} only), and Leak ($\\downarrow$, fraction of true BG leaked into signal clusters).}}"
        ),
        r"\label{tab:ablations}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lc|ccc|c|ccc}",
        r"\toprule",
        r" & \textbf{Synth Clean} & \multicolumn{3}{c}{\textbf{Synth +BG ($n=15$)}} & \textbf{UEA Clean} & \multicolumn{3}{c}{\textbf{UEA +BG ($n=12$)}} \\",
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-9}",
        r"\textbf{Ablation Variant} & \textbf{ARI$_{\text{strict}}$} & \textbf{ARI$_{\text{all}}$} & \textbf{BG F$_1$} & \textbf{Leak} & \textbf{ARI$_{\text{strict}}$} & \textbf{ARI$_{\text{all}}$} & \textbf{BG F$_1$} & \textbf{Leak} \\",
        r"\midrule",
    ]

    for gi, (gtitle, items) in enumerate(groups):
        if gi > 0:
            lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{gtitle}}}}} \\\\")
        # Compute best within each ablation group
        vals_sc = [by_m.get(m, {}).get("synth_nobg", {}).get("ari_strict_median") for m, _ in items]
        vals_sb = [by_m.get(m, {}).get("synth_bg", {}).get("ari_all_median") for m, _ in items]
        vals_sf = [by_m.get(m, {}).get("synth_bg", {}).get("background_f1_median") for m, _ in items]
        vals_sl = [by_m.get(m, {}).get("synth_bg", {}).get("background_leak_median") for m, _ in items]
        vals_uc = [by_m.get(m, {}).get("uea_nobg", {}).get("ari_strict_median") for m, _ in items]
        vals_ub = [by_m.get(m, {}).get("uea_bg", {}).get("ari_all_median") for m, _ in items]
        vals_uf = [by_m.get(m, {}).get("uea_bg", {}).get("background_f1_median") for m, _ in items]
        vals_ul = [by_m.get(m, {}).get("uea_bg", {}).get("background_leak_median") for m, _ in items]

        b_sc = best_indices(vals_sc, True)
        b_sb = best_indices(vals_sb, True)
        b_sf = best_indices(vals_sf, True)
        b_sl = best_indices(vals_sl, False)
        b_uc = best_indices(vals_uc, True)
        b_ub = best_indices(vals_ub, True)
        b_uf = best_indices(vals_uf, True)
        b_ul = best_indices(vals_ul, False)

        for i, (mid, label) in enumerate(items):
            cells = [
                label,
                fmt_num(vals_sc[i], bold=(i in b_sc)),
                fmt_num(vals_sb[i], bold=(i in b_sb)),
                fmt_num(vals_sf[i], bold=(i in b_sf)),
                fmt_num(vals_sl[i], bold=(i in b_sl)),
                fmt_num(vals_uc[i], bold=(i in b_uc)),
                fmt_num(vals_ub[i], bold=(i in b_ub)),
                fmt_num(vals_uf[i], bold=(i in b_uf)),
                fmt_num(vals_ul[i], bold=(i in b_ul)),
            ]
            lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    out_path = out_dir / "tab_ablations.tex"
    write_tex(out_path, "\n".join(lines))
    return out_path


# ---------------------------------------------------------------------------
# TABLE 4: UEA Clean Benchmark (Study 3.1)
# ---------------------------------------------------------------------------


def build_tab_uea_clean(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["uea_clean"]
    ht = study["headline_tables"]
    st = study["statistical_tests"]

    unk_rows = ht["method_summaries"]["unknown_k"]
    orc_rows = ht["method_summaries"]["oracle_k"]
    inter_10 = st["cd_unknown_k_ari_intersection_10m"]
    inter_7 = st["cd_unknown_k_ari_intersection_7m"]
    inter_orc = st["cd_oracle_k_ari_intersection_5m"]
    lag_ab = ht["stage2_lag_ablation"]
    scale_rows = ht["scale_stress"]

    # Sort unknown_k by 7m intersection rank then 10m rank
    r10 = inter_10["avg_ranks"]
    r7 = inter_7["avg_ranks"]
    rorc = inter_orc["avg_ranks"]

    unk_sorted = sorted(unk_rows, key=lambda r: (r7.get(r["method_id"], 99.0), r10.get(r["method_id"], 99.0)))
    orc_sorted = sorted(orc_rows, key=lambda r: rorc.get(r["method_id"], 99.0))

    b_u_core = best_indices([r["core_ari_median"] for r in unk_sorted], True)
    b_u_pf1 = best_indices([r["core_pair_f1_median"] for r in unk_sorted], True)
    b_u_all = best_indices([r["all_ari_median_ok"] for r in unk_sorted], True)
    b_u_r7 = best_indices([r7.get(r["method_id"]) for r in unk_sorted], False)
    b_u_r10 = best_indices([r10.get(r["method_id"]) for r in unk_sorted], False)

    b_o_core = best_indices([r["core_ari_median"] for r in orc_sorted], True)
    b_o_pf1 = best_indices([r["core_pair_f1_median"] for r in orc_sorted], True)
    b_o_all = best_indices([r["all_ari_median_ok"] for r in orc_sorted], True)
    b_o_r = best_indices([rorc.get(r["method_id"]) for r in orc_sorted], False)

    w_auto = lag_ab["wilcoxon_auto_vs_none"]
    w_tune = lag_ab["wilcoxon_autotune_vs_none"]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{UEA Clean multivariate benchmark (\\texttt{{uea\\_clean}}, 0\\% background, All-18 and Core-14 subsets, "
            f"symmetric 7{{,}}200\\,s Pass-2 timeout cap). \\emph{{Modes:}} \\emph{{unknown-$k$}} provides no ground-truth cluster count $K$ "
            f"(partitional baselines sweep $k$ by silhouette); \\emph{{oracle-$k$}} supplies true $K$ as an upper bound. "
            f"\\emph{{Metrics:}} $\\text{{ARI}}_{{\\text{{strict}}}}$ ($\\uparrow$), Pair-$\\text{{F}}_1$ (co-clustered pair precision--recall, $\\uparrow$), "
            f"and strict zero-timeout common-intersection Friedman ranks ($\\downarrow$ lower = better): "
            f"$N={inter_7['n_datasets_used']}$ (7 fast methods, Friedman $p={fmt_pval(inter_7['friedman_p']).strip('$')}$), "
            f"$N={inter_10['n_datasets_used']}$ (all 10 unknown-$k$ methods, $p={fmt_pval(inter_10['friedman_p']).strip('$')}$), and "
            f"$N={inter_orc['n_datasets_used']}$ (5 oracle-$k$ methods, $p={fmt_pval(inter_orc['friedman_p']).strip('$')}$).}}"
        ),
        r"\label{tab:uea-clean}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Comp.\ (All/Core)} & \textbf{Core-14 ARI$_{\text{strict}}$} & \textbf{Core-14 Pair-F$_1$} & \textbf{All-18 ARI$_{\text{ok}}$} & \textbf{Time (s)} & \textbf{Rank ($N{=}17$)} & \textbf{Rank ($N{=}7$ / $9$)} \\",
        r"\midrule",
        r"\multicolumn{8}{l}{\textit{(a) Unknown-$k$ regime (no ground-truth $k$ provided)}} \\",
    ]
    for i, r in enumerate(unk_sorted):
        mid = r["method_id"]
        cells = [
            METHOD_DISPLAY.get(mid, tex_escape(r["label"])),
            f"{r['n_completed_all']}/{r['n_total_all']} ({r['n_completed_core']}/{r['n_total_core']})",
            fmt_med_iqr(r["core_ari_median"], r["core_ari_iqr"], bold=(i in b_u_core)),
            fmt_num(r["core_pair_f1_median"], bold=(i in b_u_pf1)),
            fmt_num(r["all_ari_median_ok"], bold=(i in b_u_all)),
            fmt_sec(r["core_runtime_median"]),
            fmt_num(r7.get(mid), decimals=2, bold=(i in b_u_r7)),
            fmt_num(r10.get(mid), decimals=2, bold=(i in b_u_r10)),
        ]
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{8}{l}{\textit{(b) Oracle-$k$ regime (ground-truth $k$ supplied; common intersection $N=9$)}} \\",
        ]
    )
    for i, r in enumerate(orc_sorted):
        mid = r["method_id"]
        cells = [
            METHOD_DISPLAY.get(mid, tex_escape(r["label"])),
            f"{r['n_completed_all']}/{r['n_total_all']} ({r['n_completed_core']}/{r['n_total_core']})",
            fmt_med_iqr(r["core_ari_median"], r["core_ari_iqr"], bold=(i in b_o_core)),
            fmt_num(r["core_pair_f1_median"], bold=(i in b_o_pf1)),
            fmt_num(r["all_ari_median_ok"], bold=(i in b_o_all)),
            fmt_sec(r["core_runtime_median"]),
            "--",
            fmt_num(rorc.get(mid), decimals=2, bold=(i in b_o_r)),
        ]
        lines.append(" & ".join(cells) + r" \\")

    # Compact footnote / panel (c) for lag & scale-stress highlights
    sc_parts = []
    for sr in scale_rows:
        lbl = METHOD_DISPLAY.get(sr["method_id"], tex_escape(sr["label"]))
        sc_parts.append(f"{lbl}: $\\Delta_{{\\text{{med}}}}={sr['median_delta']:.3f}$, $\\max|\\Delta|={sr['max_abs_delta']:.3f}$")
    lag_note = (
        f"Stage-2 lag ablation on Core-14: \\texttt{{None}}={lag_ab['medians']['lag=None']:.3f}, "
        f"\\texttt{{auto}}={lag_ab['medians']['lag=\"auto\"']:.3f} (Wilcoxon $p={w_auto['p_value']:.3f}$), "
        f"\\texttt{{auto\\_tune}}={lag_ab['medians']['lag=\"auto_tune\"']:.3f} ($p={w_tune['p_value']:.3f}$). "
        f"Scale stress ($10^{{U[-2,2]}}$, $0.01\\times$--$100\\times$): " + "; ".join(sc_parts) + "."
    )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"\begin{minipage}{\linewidth}\footnotesize",
            f"\\textit{{Diagnostics.}} {lag_note}",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    out_path = out_dir / "tab_uea_clean.tex"
    write_tex(out_path, "\n".join(lines))
    return out_path


# ---------------------------------------------------------------------------
# TABLE 5: UEA with Background — MAIN PAPER TABLE (Study 3.2)
# ---------------------------------------------------------------------------


def build_tab_uea_bg(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["uea_with_background"]
    grid = study["headline_tables"]["grid_summary"]
    st = study["statistical_tests"]

    # Index grid by (bg_type, bg_frac, method_id)
    gidx = {(r["bg_type"], round(float(r["bg_fraction_target"]), 2), r["method_id"]): r for r in grid}

    # Map label -> method_id for CD ranks
    label_to_mid = {
        "DistLagFuse (LR)": "distlagfuse_plscan_dist_lr",
        "DistLabelLagFuse": "distlabellagfuse_plscan_dist",
        "kNN + Leiden": "knn_leiden",
        "Scattering + PLSCAN": "scattering_plscan",
        "catch22 + PLSCAN": "catch22_plscan",
        "catch22 + HDBSCAN": "catch22_hdbscan",
        "k-means (z-norm)": "kmeans_znorm",
        "k-Shape": "kshape",
        "KASBA": "kasba",
    }

    def get_ranks(cd_dict: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for lbl, rk in (cd_dict or {}).get("avg_ranks", {}).items():
            mid = label_to_mid.get(lbl, lbl)
            out[mid] = float(rk)
        return out

    method_order_9 = [
        "distlagfuse_plscan_dist_lr",
        "knn_leiden",
        "scattering_plscan",
        "catch22_plscan",
        "catch22_hdbscan",
        "distlabellagfuse_plscan_dist",
        "kmeans_znorm",
        "kshape",
        "kasba",
    ]
    method_order_7 = method_order_9[:7]

    regimes = [
        (
            "(a) +30\\% IAAFT Surrogates (unstructured phase-randomized noise; 14 datasets $\\times$ 3 seeds; 7m $N{=}14$, 9m $N{=}7$)",
            "iaaft",
            0.30,
            method_order_9,
            get_ranks(st["cd_bg30"]["iaaft"]["ari_all_7methods_3seed_median"]),
            get_ranks(st["cd_bg30_intersection"]["iaaft"]["ari_all"]),
        ),
        (
            "(b) +30\\% Singletons (unique $\\le 1$/class donor outliers, no peers; 14 datasets $\\times$ 3 seeds; 7m $N{=}14$, 9m $N{=}7$)",
            "singletons",
            0.30,
            method_order_9,
            get_ranks(st["cd_bg30"]["singletons"]["ari_all_7methods_3seed_median"]),
            get_ranks(st["cd_bg30_intersection"]["singletons"]["ari_all"]),
        ),
        (
            "(c) +30\\% OOD Donor Classes (coherent external-donor series, z-matched; 14 datasets $\\times$ 3 seeds; 7m $N{=}14$, 9m $N{=}7$)",
            "ood",
            0.30,
            method_order_9,
            get_ranks(st["cd_bg30"]["ood"]["ari_all_7methods_3seed_median"]),
            get_ranks(st["cd_bg30_intersection"]["ood"]["ari_all"]),
        ),
        (
            "(d) +50\\% IAAFT Stress Regime (unstructured phase-randomized surrogates; 7 fast methods; 14 datasets $\\times$ 3 seeds)",
            "iaaft",
            0.50,
            method_order_7,
            get_ranks(st["cd_bg50_7methods"]["iaaft"]["ari_all"]),
            {},
        ),
    ]

    rt = study["headline_tables"]["runtime_summary"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{Main UEA-with-Background benchmark (\\texttt{{uea\\_with\\_background}}, Core-14, "
            f"unknown-$k$, {rt['n_ok']}/{rt['n_total']} ok, {rt['n_timeout']} timeout under symmetric 7{{,}}200\\,s cap). "
            f"\\emph{{Background regimes:}} \\textsc{{IAAFT}} = unstructured phase-randomized surrogates (matched spectrum \\& marginal distribution, destroyed phase); "
            f"\\emph{{Singletons}} = unique single-instance donor classes ($\\le 1$/class); "
            f"\\textsc{{OOD}} = coherent external-donor archive series (z-matched per channel). "
            f"\\emph{{Metrics:}} $\\text{{ARI}}_{{\\text{{all}}}}$ ($\\uparrow$, singletonizes background/unassigned), Outlier $F^*$ ($\\uparrow$, outlier-aware set matching), "
            f"BG $\\text{{F}}_1$ ($\\uparrow$, explicit \\texttt{{-1}} only), BG Leak ($\\downarrow$, fraction of true BG leaked into signal clusters), "
            f"and Friedman ranks ($\\downarrow$ lower = better; \\emph{{7m}}: zero-timeout $N=14$ at 30\\%; \\emph{{9m}}: strict common intersection $N=7$). "
            f"Fast methods run 3 seeds (42 runs/regime); \\textsc{{k-Shape}} and \\textsc{{KASBA}} run 1 seed at 30\\% (14 runs).}}"
        ),
        r"\label{tab:uea-bg}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Comp.} & \textbf{ARI$_{\text{all}}$} & \textbf{Outlier F$^*$} & \textbf{BG F$_1$} & \textbf{BG Leak $\downarrow$} & \textbf{Time (s)} & \textbf{Rank (7m)} & \textbf{Rank (9m)} \\",
        r"\midrule",
    ]

    for ri, (title, bgt, frac, mlist, rk7, rk9) in enumerate(regimes):
        if ri > 0:
            lines.append(r"\midrule")
        lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{title}}}}} \\\\")
        rows_r = [gidx[(bgt, frac, m)] for m in mlist if (bgt, frac, m) in gidx]
        # Bold best among methods that completed >= 90% of runs so partial-subset medians don't mislead
        full_mask = [r["n_completed"] >= 0.9 * r["n_total"] for r in rows_r]
        b_ari = best_indices([r["ari_all_median"] if full_mask[i] else None for i, r in enumerate(rows_r)], True)
        b_fs = best_indices([r["outlier_f_star_median"] if full_mask[i] else None for i, r in enumerate(rows_r)], True)
        b_bf1 = best_indices([r["background_f1_median"] if full_mask[i] else None for i, r in enumerate(rows_r)], True)
        b_leak = best_indices([r["background_leak_median"] if full_mask[i] else None for i, r in enumerate(rows_r)], False)
        b_rk7 = best_indices([rk7.get(r["method_id"]) for r in rows_r], False)
        b_rk9 = best_indices([rk9.get(r["method_id"]) for r in rows_r], False)

        for i, r in enumerate(rows_r):
            mid = r["method_id"]
            comp_str = f"{r['n_completed']}/{r['n_total']}"
            if r["n_timeout"] > 0:
                comp_str += "$^{\\dagger}$"
            cells = [
                METHOD_DISPLAY.get(mid, tex_escape(r["label"])),
                comp_str,
                fmt_num(r["ari_all_median"], bold=(i in b_ari)),
                fmt_num(r["outlier_f_star_median"], bold=(i in b_fs)),
                fmt_num(r["background_f1_median"], bold=(i in b_bf1)),
                fmt_num(r["background_leak_median"], bold=(i in b_leak)),
                fmt_sec(r["runtime_sec_median"]),
                fmt_num(rk7.get(mid), decimals=2, bold=(i in b_rk7)),
                fmt_num(rk9.get(mid), decimals=2, bold=(i in b_rk9)),
            ]
            lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"\begin{minipage}{\linewidth}\footnotesize",
            r"$^{\dagger}$Incomplete subset due to 7{,}200\,s timeout cap; boldface highlights the best score among methods completing $\ge 90\%$ of runs. Strict common-intersection ranks ($N=7$) compare all 9 methods on identical completed datasets.",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    out_path = out_dir / "tab_uea_bg.tex"
    write_tex(out_path, "\n".join(lines))
    return out_path


# ---------------------------------------------------------------------------
# TABLE 6: UCR-34 Benchmark + tsml-eval Sanity Cross-Check (Study 3.3)
# ---------------------------------------------------------------------------


def build_tab_ucr(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["ucr_representative"]
    ht = study["headline_tables"]
    st = study["statistical_tests"]

    mbr = ht.get("method_by_regime_dataset_agg") or ht["method_by_regime"]
    ridx = {(r["bg_type"], round(float(r["bg_fraction_target"]), 2), r["mode"], r["method_id"]): r for r in mbr}
    cd_inter = st["cd_tests_intersection"]

    label_to_mid = {
        "DistLagFuse (dist)": "distlagfuse_plscan_dist_assign",
        "DistLagFuse (size)": "distlagfuse_plscan_size_assign",
        "DistLagFuse (dist+LR)": "distlagfuse_plscan_dist_lr",
        "catch22+PLSCAN": "catch22_plscan",
        "catch22+HDBSCAN": "catch22_hdbscan",
        "k-Shape": "kshape",
        "KASBA": "kasba",
        "k-means (z-norm)": "kmeans_znorm",
        "k-medoids (DTW)": "kmedoids_dtw",
    }

    def ranks_map(cd_key: str) -> tuple[int, float, dict[str, float]]:
        d = cd_inter[cd_key]
        rmap = {label_to_mid.get(k, k): float(v) for k, v in d["avg_ranks"].items()}
        return int(d["n_datasets_used"]), float(d["friedman_p"]), rmap

    regimes = [
        (
            "Clean (0\\% BG), unknown-$k$",
            "none",
            0.0,
            "unknown_k",
            "clean_unknown_k",
            "ari_strict",
            [
                "distlagfuse_plscan_dist_assign",
                "distlagfuse_plscan_size_assign",
                "catch22_plscan",
                "kshape",
                "kasba",
                "kmeans_znorm",
            ],
        ),
        (
            "Clean (0\\% BG), oracle-$k$ (true $K$ supplied)",
            "none",
            0.0,
            "oracle_k",
            "clean_oracle_k",
            "ari_strict",
            ["kasba", "kshape", "kmedoids_dtw", "kmeans_znorm"],
        ),
        (
            "+30\\% IAAFT (unstructured phase-randomized surrogates), unknown-$k$",
            "iaaft",
            0.30,
            "unknown_k",
            "iaaft_30_unknown_k",
            "ari_all",
            [
                "distlagfuse_plscan_dist_lr",
                "kshape",
                "catch22_hdbscan",
                "catch22_plscan",
                "kasba",
                "kmeans_znorm",
            ],
        ),
        (
            "+30\\% OOD (coherent external-donor series, z-matched), unknown-$k$",
            "ood",
            0.30,
            "unknown_k",
            "ood_30_unknown_k",
            "ari_all",
            [
                "distlagfuse_plscan_dist_lr",
                "kmeans_znorm",
                "kshape",
                "catch22_hdbscan",
                "kasba",
                "catch22_plscan",
            ],
        ),
    ]

    cnt = study["provenance"]["counts"]
    tsml = ht["tsml_crosscheck_summary"]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{UCR-34 representative univariate ($D=1$) benchmark (\\texttt{{ucr\\_representative}}, "
            f"{cnt['n_ok']}/{cnt['n_total']} ok, {cnt['n_timeout']} timeout under symmetric 7{{,}}200\\,s cap) "
            f"and \\texttt{{tsml-eval}} sanity cross-check. \\emph{{Background regimes:}} \\textsc{{IAAFT}} = unstructured phase-randomized surrogates; "
            f"\\textsc{{OOD}} = coherent external-donor series (z-matched). \\emph{{Metrics:}} Primary ARI ($\\uparrow$) is $\\text{{ARI}}_{{\\text{{strict}}}}$ on clean panels "
            f"and singletonized $\\text{{ARI}}_{{\\text{{all}}}}$ on +BG panels; Outlier $F^*$ ($\\uparrow$), BG $\\text{{F}}_1$ ($\\uparrow$, explicit \\texttt{{-1}} only), "
            f"BG Leak ($\\downarrow$, true BG in signal clusters), and strict common-intersection rank ($\\downarrow$ lower = better). "
            f"For multi-seed +30\\% regimes, metrics are averaged over 3 seeds per dataset before taking median $\\pm$ IQR over the 34 datasets. "
            f"Dashes (--) denote background metrics undefined on 0\\% background regimes.}}"
        ),
        r"\label{tab:ucr}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Comp.} & \textbf{Primary ARI} & \textbf{Outlier F$^*$} & \textbf{BG F$_1$} & \textbf{BG Leak $\downarrow$} & \textbf{Time (s)} & \textbf{Inter.\ Rank} \\",
        r"\midrule",
    ]

    for ri, (title, bgt, frac, mode, cd_key, ari_col, mlist) in enumerate(regimes):
        if ri > 0:
            lines.append(r"\midrule")
        n_used, fp, rmap = ranks_map(cd_key)
        lines.append(
            f"\\multicolumn{{8}}{{l}}{{\\textit{{{title} (strict intersection $N={n_used}$, Friedman $p={fmt_pval(fp).strip('$')}$)}}}} \\\\"
        )
        rows_r = [ridx[(bgt, frac, mode, m)] for m in mlist if (bgt, frac, mode, m) in ridx]
        is_bg = bgt != "none"
        b_ari = best_indices([r[f"{ari_col}_median"] for r in rows_r], True)
        b_fs = best_indices([r["outlier_f_star_median"] for r in rows_r], True)
        b_bf1 = best_indices([r["background_f1_median"] for r in rows_r], True) if is_bg else set()
        b_lk = best_indices([r["background_leak_median"] for r in rows_r], False) if is_bg else set()
        b_rk = best_indices([rmap.get(r["method_id"]) for r in rows_r], False)

        for i, r in enumerate(rows_r):
            mid = r["method_id"]
            n_ok_v = r.get("n_runs_ok", r.get("n_ok"))
            n_tot_v = r.get("n_runs_total", r.get("n_total"))
            cells = [
                METHOD_DISPLAY.get(mid, tex_escape(mid)),
                f"{n_ok_v}/{n_tot_v}",
                fmt_med_iqr(r[f"{ari_col}_median"], r[f"{ari_col}_iqr"], bold=(i in b_ari)),
                fmt_num(r["outlier_f_star_median"], bold=(i in b_fs)),
                fmt_num(r["background_f1_median"], bold=(i in b_bf1)) if is_bg else "--",
                fmt_num(r["background_leak_median"], bold=(i in b_lk)) if is_bg else "--",
                fmt_sec(r["runtime_sec_median"]),
                fmt_num(rmap.get(mid), decimals=2, bold=(i in b_rk)),
            ]
            lines.append(" & ".join(cells) + r" \\")

    # Panel B: tsml-eval cross-check
    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{8}{l}{\textbf{Sanity Cross-Check vs.\ Published \texttt{tsml-eval} (Oracle-$k$ ARI on UCR-34)}} \\",
            r"\midrule",
            r"\textbf{Baseline} & \textbf{$n_{\text{paired}}$} & \textbf{Pearson $r$} & \textbf{MAE} & \textbf{Mean Bias} & \textbf{Med.\ Ours} & \textbf{Med.\ \texttt{tsml}} & \textbf{$p$-value} \\",
            r"\midrule",
        ]
    )
    for key, label in (("kasba", "KASBA"), ("kshape", "$k$-Shape"), ("kmeans", "$k$-means (z-norm)")):
        t = tsml[key]
        cells = [
            label,
            str(t["n_paired"]),
            fmt_num(t["pearson_r"], decimals=3),
            fmt_num(t["mae"], decimals=3),
            fmt_signed(t["mean_bias"], decimals=3),
            fmt_num(t["median_our"], decimals=3),
            fmt_num(t["median_tsml"], decimals=3),
            fmt_pval(t["pearson_p"]),
        ]
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    out_path = out_dir / "tab_ucr.tex"
    write_tex(out_path, "\n".join(lines))
    return out_path


# ---------------------------------------------------------------------------
# TABLE 7: Real Applied Panels — S&P 500 + BDG2 + Mixing (Study 3.5)
# ---------------------------------------------------------------------------


def build_tab_real_panels(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["real_panels"]
    recs = study["headline_tables"]["records_table"]
    mixing = study["headline_tables"]["stocks_in_buildings_mixing"]
    cnt = study["provenance"]["counts"]

    # Index clean panels by (dataset_id, mode, method_id) and derive exact panel sizes
    ridx = {(r["dataset_id"], r["mode"], r["method_id"]): r for r in recs}
    ds_meta = {r["dataset_id"]: r for r in recs}

    def _fmt_int_tex(val: int) -> str:
        return f"{int(val):,}".replace(",", "{,}")

    n_sp500 = int(ds_meta["sp500_daily_market_removed"]["n_sig"])
    n_bdg2_site = int(ds_meta["bdg2_site_daily"]["n_sig"])
    n_bdg2_type = int(ds_meta["bdg2_2meter_type_daily"]["n_sig"])
    n_mix_host = int(ds_meta["bdg2_stocks_injected_daily"]["n_sig"])
    n_mix_foreign = int(ds_meta["bdg2_stocks_injected_daily"]["n_bg_actual"])

    clean_panels = [
        ("sp500_daily_market_removed", "S\\&P 500 D (mkt-rem)"),
        ("sp500_weekly_market_removed", "S\\&P 500 W (mkt-rem)"),
        ("sp500_daily_raw", "S\\&P 500 D (raw)"),
        ("sp500_weekly_raw", "S\\&P 500 W (raw)"),
        ("bdg2_site_daily", "BDG2 Site D"),
        ("bdg2_site_weekly", "BDG2 Site W"),
        ("bdg2_1meter_elec_type_daily", "BDG2 1m Type"),
        ("bdg2_2meter_type_daily", "BDG2 2m Type"),
    ]

    method_rows = [
        ("unknown_k", "distlagfuse_plscan_dist_nobg", "DistLagFuse (dist)"),
        ("unknown_k", "distlagfuse_plscan_size_nobg", "DistLagFuse (size)"),
        ("unknown_k", "distlagfuse_sp_plscan_dist_nobg", "DistLagFuse-Sp (dist)"),
        ("unknown_k", "knn_leiden", "kNN + Leiden"),
        ("unknown_k", "snf_cluster", "SNF + PLSCAN"),
        ("unknown_k", "scattering_plscan", "Scattering + PLSCAN"),
        ("unknown_k", "catch22_plscan", "catch22 + PLSCAN"),
        ("unknown_k", "kmeans_znorm", "$k$-means (unknown-$k$)"),
        ("unknown_k", "kshape", "$k$-Shape (unknown-$k$)"),
        ("unknown_k", "kasba", "KASBA (unknown-$k$)"),
        ("oracle_k", "kmeans_znorm", "$k$-means (oracle-$k$)"),
        ("oracle_k", "kshape", "$k$-Shape (oracle-$k$)"),
        ("oracle_k", "kasba", "KASBA (oracle-$k$)"),
    ]

    # Best per column within unknown_k (first 10 rows)
    col_best_unk: dict[str, set[int]] = {}
    for ds_id, _ in clean_panels:
        vals = []
        for mode, mid, _ in method_rows[:10]:
            rec = ridx.get((ds_id, mode, mid))
            vals.append(rec["ari_strict"] if rec and rec["status"] == "ok" else None)
        col_best_unk[ds_id] = best_indices(vals, True)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{Real applied time-series panels (\\texttt{{real\\_panels}}, {cnt['n_ok']}/{cnt['n_total']} ok, "
            f"{cnt['n_timeout']} timeout at 7{{,}}200\\,s cap). Panel~(a) reports $\\text{{ARI}}_{{\\text{{strict}}}}$ ($\\uparrow$) on "
            f"S\\&P 500 equity returns (GICS sectors, $N={_fmt_int_tex(n_sp500)}$; \\emph{{mkt-rem}} = market-factor-removed; D/W = daily/weekly) and BDG2 building meters "
            f"(site $N={_fmt_int_tex(n_bdg2_site)}$; \\emph{{1m}}/\\emph{{2m}} = 1-meter electricity vs.\\ 2-meter electricity+chilled water, $N={_fmt_int_tex(n_bdg2_type)}$); "
            f"boldface marks best unknown-$k$ score (oracle-$k$ supplies true $K$ as ceiling). "
            f"Panel~(b) evaluates coherent cross-domain \\textsc{{OOD}} contamination when {_fmt_int_tex(n_mix_foreign)} S\\&P 500 stocks "
            f"are injected into {_fmt_int_tex(n_mix_host)} BDG2 buildings: \\emph{{For.$\\to$Host}} ($\\downarrow$) = stocks placed in building-majority clusters, "
            f"\\emph{{Host$\\to$For.}} ($\\downarrow$) = buildings placed in stock-majority clusters, \\emph{{Mixed Strict}} ($\\downarrow$) = stocks in any cluster containing $\\ge 1$ building, "
            f"and \\emph{{For.\\ Unasgn.}} = stocks marked \\texttt{{-1}} or \\texttt{{-2}} (with singletonized $\\text{{ARI}}_{{\\text{{all}}}}$ $\\uparrow$, Outlier $F^*$ $\\uparrow$, BG $\\text{{F}}_1$ $\\uparrow$, BG Leak $\\downarrow$).}}"
        ),
        r"\label{tab:real-panels}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{(a) Clean Real Panels ($\text{ARI}_{\text{strict}}$; T/O = 7{,}200\,s timeout)}} \\",
        r"\midrule",
        r"\textbf{Method} & " + " & ".join(f"\\textbf{{{lbl}}}" for _, lbl in clean_panels) + r" \\",
        r"\midrule",
    ]

    for i, (mode, mid, lbl) in enumerate(method_rows):
        if i == 10:
            lines.append(r"\midrule")
        cells = [lbl]
        for ds_id, _ in clean_panels:
            rec = ridx.get((ds_id, mode, mid))
            if rec is None:
                cells.append("--")
            elif rec["status"] == "timeout":
                cells.append("T/O")
            else:
                cells.append(fmt_num(rec["ari_strict"], bold=(i < 10 and i in col_best_unk[ds_id])))
        lines.append(" & ".join(cells) + r" \\")

    # Panel B: stocks-in-buildings mixing
    mix_order = [
        ("unknown_k", "distlagfuse_plscan_dist_lr", "DistLagFuse (dist+LR)"),
        ("unknown_k", "distlagfuse_plscan_size_lr", "DistLagFuse (size+LR)"),
        ("unknown_k", "distlabellagfuse_plscan_dist", "DistLabelLagFuse"),
        ("unknown_k", "snf_cluster", "SNF + PLSCAN"),
        ("unknown_k", "knn_leiden", "kNN + Leiden"),
        ("unknown_k", "catch22_hdbscan", "catch22 + HDBSCAN"),
        ("unknown_k", "catch22_plscan", "catch22 + PLSCAN"),
        ("unknown_k", "scattering_plscan", "Scattering + PLSCAN"),
        ("unknown_k", "kmeans_znorm", "$k$-means (unknown-$k$)"),
        ("unknown_k", "kshape", "$k$-Shape (unknown-$k$)"),
        ("unknown_k", "kasba", "KASBA (unknown-$k$)"),
        ("oracle_k", "kmeans_znorm", "$k$-means (oracle-$k$)"),
    ]
    midx = {(r["mode"], r["method_id"]): r for r in mixing}
    lines.extend(
        [
            r"\midrule",
            (
                f"\\multicolumn{{9}}{{l}}{{\\textbf{{(b) Cross-Domain Mixing Stress Test: "
                f"{_fmt_int_tex(n_mix_foreign)} S\\&P 500 Stocks Injected into "
                f"{_fmt_int_tex(n_mix_host)} BDG2 Buildings}}}} \\\\"
            ),
            r"\midrule",
            r"\textbf{Method} & \textbf{ARI$_{\text{all}}$} & \textbf{Outlier F$^*$} & \textbf{BG F$_1$} & \textbf{BG Leak $\downarrow$} & \textbf{For.$\to$Host $\downarrow$} & \textbf{Host$\to$For. $\downarrow$} & \textbf{Mixed Strict $\downarrow$} & \textbf{For.\ Unasgn.} \\",
            r"\midrule",
        ]
    )
    ok_mix_rows = [midx.get((mo, mi)) for mo, mi, _ in mix_order]
    b_ma = best_indices([r["ari_all"] if r and r["status"] == "ok" else None for r in ok_mix_rows], True)
    b_mf = best_indices([r["background_f1"] if r and r["status"] == "ok" else None for r in ok_mix_rows], True)
    b_ms = best_indices([r["foreign_in_any_mixed_strict"] if r and r["status"] == "ok" else None for r in ok_mix_rows], False)

    for i, (mo, mi, lbl) in enumerate(mix_order):
        r = midx.get((mo, mi))
        if r is None or r["status"] == "timeout":
            cells = [lbl, "T/O", "T/O", "T/O", "T/O", "T/O", "T/O", "T/O", "T/O"]
        else:
            cells = [
                lbl,
                fmt_num(r["ari_all"], bold=(i in b_ma)),
                fmt_num(r["outlier_f_star"]),
                fmt_num(r["background_f1"], bold=(i in b_mf)),
                fmt_num(r["background_leak"]),
                f"{int(round(r['foreign_in_host']))}",
                f"{int(round(r['host_in_foreign']))}",
                (
                    f"\\textbf{{{int(round(r['foreign_in_any_mixed_strict']))}}}"
                    if i in b_ms
                    else f"{int(round(r['foreign_in_any_mixed_strict']))}"
                ),
                f"{int(round(r['foreign_unassigned']))}",
            ]
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    out_path = out_dir / "tab_real_panels.tex"
    write_tex(out_path, "\n".join(lines))
    return out_path


# ---------------------------------------------------------------------------
# TABLE 8: Scalability & Approximate ECDF Parity (Study 2.6)
# ---------------------------------------------------------------------------


def build_tab_scalability(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["runtime_memory_and_approx_ecdf"]
    ht = study["headline_tables"]
    exp = ht["exponents"]
    n_grid = ht["n_grid"]
    t_grid = ht["t_grid"]
    d_grid = ht["d_grid"]
    approx = ht["approx_ecdf_by_n"]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{Single-threaded runtime/memory scalability and approximate-ECDF fidelity on synthetic +20\\% random-background panels "
            f"(\\texttt{{runtime\\_memory\\_and\\_approx\\_ecdf}}). Empirical power-law exponents: "
            f"$T_{{\\text{{wall}}}} \\propto N^{{{exp['n_time_exponent']:.2f}}}$ ($N\\in[200, 20\\text{{k}}]$, $T=500$, $D=2$), "
            f"$\\text{{RAM}} \\propto N^{{{exp['n_ram_exponent']:.2f}}}$, "
            f"$T_{{\\text{{wall}}}} \\propto T^{{{exp['t_time_exponent']:.2f}}}$ ($T\\in[100,2000]$), and "
            f"$T_{{\\text{{wall}}}} \\propto D^{{{exp['d_time_exponent']:.2f}}}$ ($D\\in[1,32]$). "
            f"Panel~(b) compares exact \\texttt{{float64}} ECDF vs.\\ 4M-pair sampled \\texttt{{float32}} approximate ECDF via singletonized $\\text{{ARI}}_{{\\text{{all}}}}$ ($\\uparrow$), "
            f"partition agreement ARI(Ex.,\\ Ap.) ($\\uparrow$), and max entrywise matrix difference $\\max|\\Delta D|$ ($\\downarrow$).}}"
        ),
        r"\label{tab:scalability}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{(a) DistFuse $N$-Scaling ($T=500, D=2$, 1 CPU thread; sub-stage wall times in seconds)}} \\",
        r"\midrule",
        r"\textbf{Config ($N$)} & \textbf{Wall (s)} & \textbf{Peak RAM (MB)} & \textbf{Scatt.+Sp.+Ord.} & \textbf{ECDF (s)} & \textbf{PLSCAN (s)} & \textbf{Stage 2+BG (s)} & \textbf{ARI$_{\text{all}}$} \\",
        r"\midrule",
    ]
    for r in n_grid:
        st = r["sub_timings"]
        feat_t = float(st["scattering"]) + float(st["spearman"]) + float(st["ordinal"])
        s2_t = float(st["stage2"]) + float(st["background_rule"])
        ecdf_note = " (approx)" if int(r["n"]) > int(r["exact_max_n"]) else ""
        cells = [
            f"$N = {int(r['n']):,}$" + ecdf_note,
            fmt_sec(r["wall_time_sec"], decimals=2),
            f"{float(r['peak_ram_mb']):,.1f}",
            fmt_sec(feat_t, decimals=2),
            fmt_sec(st["ecdf"], decimals=2),
            fmt_sec(st["plscan"], decimals=2),
            fmt_sec(s2_t, decimals=2),
            fmt_num(r["ari_all"]),
        ]
        lines.append(" & ".join(cells) + r" \\")

    # Compact T-grid and D-grid summary lines (N derived programmatically from grid)
    t_n = int(t_grid[0]["n"])
    t_d = int(t_grid[0]["d"])
    d_t = int(d_grid[0]["t"])
    t_str = ", ".join(f"$T={int(r['t'])}$: {r['wall_time_sec']:.2f}\\,s" for r in t_grid)
    d_str = ", ".join(f"$D={int(r['d'])}$: {r['wall_time_sec']:.2f}\\,s" for r in d_grid)

    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{8}{l}{\textbf{(b) Sampled Approx.\ ECDF vs.\ Exact ECDF Fidelity (3 seeds per $N$, $T=500, D=2$)}} \\",
            r"\midrule",
            r"\textbf{$N$} & \textbf{Exact (s)} & \textbf{Approx (s)} & \textbf{RAM Saved (MB)} & \textbf{ARI$_{\text{exact}}$} & \textbf{ARI$_{\text{approx}}$} & \textbf{ARI(Ex., Ap.)} & \textbf{Max $|\Delta D|$} \\",
            r"\midrule",
        ]
    )
    for r in approx:
        cells = [
            f"$N = {int(r['n']):,}$",
            fmt_sec(r["exact_wall_sec_median"], decimals=2),
            fmt_sec(r["approx_wall_sec_median"], decimals=2),
            f"{float(r['ram_saving_mb_median']):+,.1f}",
            fmt_num(r["ari_all_exact_median"], decimals=4),
            fmt_num(r["ari_all_approx_median"], decimals=4),
            fmt_num(r["ari_exact_vs_approx_median"], decimals=4),
            f"{float(r['matrix_abs_diff_max_median']):.4f}",
        ]
        lines.append(" & ".join(cells) + r" \\")

    t_n_tex = f"{t_n:,}".replace(",", "{,}")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"\begin{minipage}{\linewidth}\footnotesize",
            f"\\textit{{Length \\& channel grids ($N={t_n_tex}$):}} $D={t_d}$: {t_str} ($\\propto T^{{{exp['t_time_exponent']:.2f}}}$); $T={d_t}$: {d_str} ($\\propto D^{{{exp['d_time_exponent']:.2f}}}$).",
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    out_path = out_dir / "tab_scalability.tex"
    write_tex(out_path, "\n".join(lines))
    return out_path


# ---------------------------------------------------------------------------
# TABLE 9: Holdout3 Verification (Study 4.1 — auto-generated once present)
# ---------------------------------------------------------------------------


def build_tab_holdout3(master: dict[str, Any], out_dir: Path, allow_missing: bool) -> Path | None:
    study = master["studies"].get("holdout3_verification", {})
    out_path = out_dir / "tab_holdout3.tex"
    if study.get("status") != "present":
        if not allow_missing:
            raise RuntimeError("holdout3_verification is missing from master_results.json (pass --allow-missing-holdout3 to skip).")
        write_tex(
            out_path,
            "% Placeholder: holdout3_verification (Phase 4.1) pending. Re-run build_figures.py once master_results.json reaches 12/12.\n",
        )
        return out_path

    ht = study["headline_tables"]
    st = study["statistical_tests"]
    comp = ht["completion"]["global"]
    git_short = str(study["provenance"].get("git_commit") or "")[:7]

    # --- Panel A: Synthetic holdout3 (165 unique instances, 7 methods without 30/10) + min_ms audit ---
    syn_rows = [r for r in ht["synthetic_method_summary"] if r["method"] != "DistLagFuse (30/10)"]
    syn_cd7 = st["synthetic"]["cd_all_7methods_no3010"]
    syn_ranks = syn_cd7["avg_ranks"]
    syn_fp = syn_cd7["friedman_p"]
    syn_paired = st["synthetic"]["paired_vs_frozen_no3010"]
    syn_sorted = sorted(syn_rows, key=lambda r: syn_ranks.get(r["method"], 99.0))

    b_s_ari = best_indices([r["primary_ari_median"] for r in syn_sorted], True)
    b_s_bg = best_indices([r["bg_ari_all_median"] for r in syn_sorted], True)
    b_s_bf1 = best_indices([r["bg_f1_median"] for r in syn_sorted], True)
    b_s_cl = best_indices([r["nobg_ari_strict_median"] for r in syn_sorted], True)
    b_s_fl = best_indices([r["cat_fail_lt_m010_vs_best"] for r in syn_sorted], False)
    b_s_rk = best_indices([syn_ranks.get(r["method"]) for r in syn_sorted], False)

    mms = st["synthetic"]["min_ms_audit"]
    d2_ari, d2_bf1, d2_lk = mms["all_d_ge_2__ari_all"], mms["all_d_ge_2__background_f1"], mms["all_d_ge_2__background_leak"]
    d8_ari, d8_bf1, d8_lk = mms["d_ge_8__ari_all"], mms["d_ge_8__background_f1"], mms["d_ge_8__background_leak"]

    # --- Panel B: UEA_HOLDOUT3 +30% BG Pooled (6 datasets x 3 bg types = 18 pairs) ---
    uea_cd_all = st["uea"]["bg30_pooled"]["cd_seed901_ari_all"]["all_penalize"]
    uea_cd_int = st["uea"]["bg30_pooled"]["cd_seed901_ari_all"]["intersection_drop"]
    uea_p3 = st["uea"]["bg30_pooled"]["paired_3seed_median_n18_ari_all"]
    uea_p1 = st["uea"]["bg30_pooled"]["paired_seed901_n18_ari_all"]
    uea_by_type = ht["uea_bg30_by_type_summary"]

    def _by_label(rows_list: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {r["label"]: r for r in rows_list}

    u_ood = _by_label(uea_by_type["ood"])
    u_iaa = _by_label(uea_by_type["iaaft"])
    u_sng = _by_label(uea_by_type["singletons"])
    uea_labels = sorted(uea_cd_all["avg_ranks"].keys(), key=lambda lbl: uea_cd_all["avg_ranks"][lbl])

    # --- Panel C: UCR_HOLDOUT3 (D=1) + Combined 12 Unseen Real (36 pairs) ---
    ucr_cd_all = st["ucr"]["bg30_pooled"]["cd_seed901_ari_all"]["all_penalize"]
    ucr_cd_int = st["ucr"]["bg30_pooled"]["cd_seed901_ari_all"]["intersection_drop"]
    ucr_p3 = st["ucr"]["bg30_pooled"]["paired_3seed_median_n18_ari_all"]
    ucr_p1 = st["ucr"]["bg30_pooled"]["paired_seed901_n18_ari_all"]
    cb_cd_all = st["combined_real"]["bg30_pooled_seed901_36_instances"]["cd_ari_all"]["all_penalize"]
    cb_cd_int = st["combined_real"]["bg30_pooled_seed901_36_instances"]["cd_ari_all"]["intersection_drop"]
    cb_p3 = st["combined_real"]["bg30_pooled_3seed_median_36_instances"]["paired_vs_frozen_ari_all"]
    cb_p1 = st["combined_real"]["bg30_pooled_seed901_36_instances"]["paired_vs_frozen_ari_all"]
    real_labels = sorted(cb_cd_all["avg_ranks"].keys(), key=lambda lbl: cb_cd_all["avg_ranks"][lbl])

    # Scale stress highlights
    sc_idx = {r["method_id"]: r for r in ht["uea_scale_stress"]["summary"]}
    sc_df = sc_idx["distlagfuse_plscan_dist_assign"]
    sc_ka = sc_idx["kasba"]

    def _fmt_wtl_p(pd_entry: dict[str, Any] | None) -> str:
        if not pd_entry:
            return "Frozen ref."
        w, t, l = pd_entry["wins"], pd_entry["ties"], pd_entry["losses"]
        return f"{w}/{t}/{l} ({fmt_pval(pd_entry['wilcoxon_p'])})"

    def _tex_lbl(lbl: str) -> str:
        mapped = PLAIN_METHOD_DISPLAY.get(lbl, lbl)
        s = mapped.replace("k-means", "$k$-means").replace("k-Shape", "$k$-Shape")
        if "$" not in s:
            return tex_escape(s)
        return s.replace("_", r"\_")

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{Single-shot locked \\texttt{{holdout3}} verification "
            f"(\\texttt{{v0.4.1-paper-freeze}} / \\texttt{{{git_short}}}, "
            f"{comp['n_completed']:,}/{comp['n_total']:,} ok, {comp['n_timeout']} \\textsc{{KASBA}} timeouts at 7{{,}}200\\,s cap, 0 re-tuning). "
            f"\\emph{{Background regimes:}} Synthetic BG = unstructured random synthetic background; "
            f"\\textsc{{OOD}} = coherent external-donor archive series (z-matched); "
            f"\\textsc{{IAAFT}} = unstructured phase-randomized surrogates; "
            f"\\emph{{Singl.}} = unique single-instance donor classes ($\\le 1$/class). "
            f"\\emph{{Metrics:}} Primary ARI ($\\uparrow$) is singletonized $\\text{{ARI}}_{{\\text{{all}}}}$ on BG panels and $\\text{{ARI}}_{{\\text{{strict}}}}$ on clean panels; "
            f"BG $\\text{{F}}_1$ ($\\uparrow$) scores explicit \\texttt{{-1}} claims only; Leak ($\\downarrow$) is true BG leaked into signal clusters; "
            f"Cat.\\ Fail ($\\downarrow$) is drop $>0.10$ below best; Avg Rank ($\\downarrow$ lower = better). "
            f"Entries tagged \\texttt{{[S1: ...]}} keep the entire DistLagFuse pipeline identical and replace only the Stage-1 scale selector on the same fused matrix $\\bar{{U}}$ (cf.\\ \\cref{{tab:variants}}). "
            f"All numbers are reported verbatim, including the univariate ($D{{=}}1$) \\texttt{{UCR\\_HOLDOUT3}} boundary where \\texttt{{DistLagFuse [S1: DISCO+LR]}} leads.}}"
        ),
        r"\label{tab:holdout3}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        (
            f"\\multicolumn{{8}}{{l}}{{\\textbf{{(a) Synthetic \\texttt{{holdout3}} ($N=165$: 85 BG + 80 Clean, 5 locked seeds, 7 methods; "
            f"100\\% ok; Friedman $p={fmt_pval(syn_fp).strip('$')}$)}}}} \\\\"
        ),
        r"\midrule",
        r"\textbf{Method} & \textbf{Primary ARI (Med $\pm$ IQR)} & \textbf{BG ARI$_{\text{all}}$} & \textbf{BG F$_1$} & \textbf{Clean ARI$_{\text{strict}}$} & \textbf{Cat.\ Fail $\downarrow$} & \textbf{Avg Rank $\downarrow$} & \textbf{Frozen W/T/L ($p$)} \\",
        r"\midrule",
    ]

    for i, r in enumerate(syn_sorted):
        m = r["method"]
        cells = [
            _tex_lbl(m),
            fmt_med_iqr(r["primary_ari_median"], r["primary_ari_iqr"], bold=(i in b_s_ari)),
            fmt_num(r["bg_ari_all_median"], bold=(i in b_s_bg)),
            fmt_num(r["bg_f1_median"], bold=(i in b_s_bf1)),
            fmt_num(r["nobg_ari_strict_median"], bold=(i in b_s_cl)),
            fmt_pct(r["cat_fail_lt_m010_vs_best"], bold=(i in b_s_fl)),
            fmt_num(syn_ranks.get(m), decimals=2, bold=(i in b_s_rk)),
            _fmt_wtl_p(syn_paired.get(m)),
        ]
        lines.append(" & ".join(cells) + r" \\")

    # Paired min_ms audit mini-block inside Panel (a)
    lines.extend(
        [
            r"\midrule",
            (
                f"\\multicolumn{{8}}{{l}}{{\\textit{{Paired \\texttt{{min\\_ms}} audit (frozen scaling vs.\\ fixed $\\text{{min\\_ms}}=3$):}} "
                f"$D\\ge 2$ ($n={d2_bf1['n_paired']}$): BG F$_1$ \\textbf{{{d2_bf1['median_a']:.3f}}} vs.\\ {d2_bf1['median_b']:.3f} "
                f"({d2_bf1['wins']}/{d2_bf1['ties']}/{d2_bf1['losses']}, $p={fmt_pval(d2_bf1['wilcoxon_p']).strip('$')}$), "
                f"ARI$_{{\\text{{all}}}}$ {d2_ari['median_a']:.3f} vs.\\ {d2_ari['median_b']:.3f} ($p={fmt_pval(d2_ari['wilcoxon_p']).strip('$')}$), "
                f"Leak {d2_lk['median_a']:.3f} vs.\\ {d2_lk['median_b']:.3f}; "
                f"$D\\ge 8$ ($n={d8_bf1['n_paired']}$): BG F$_1$ \\textbf{{{d8_bf1['median_a']:.3f}}} vs.\\ {d8_bf1['median_b']:.3f} "
                f"({d8_bf1['wins']}/{d8_bf1['ties']}/{d8_bf1['losses']}, $p={fmt_pval(d8_bf1['wilcoxon_p']).strip('$')}$).}} \\\\"
            ),
            r"\midrule",
            (
                f"\\multicolumn{{8}}{{l}}{{\\textbf{{(b) \\texttt{{UEA\\_HOLDOUT3}} +30\\% BG Pooled (6 datasets $\\times$ 3 BG types = 18 pairs; "
                f"All $p={fmt_pval(uea_cd_all['friedman_p']).strip('$')}$, Inter.\\ $N={uea_cd_int['n_datasets_used']}$)}}}} \\\\"
            ),
            r"\midrule",
            r"\textbf{Method} & \textbf{Comp.} & \textbf{OOD ARI} & \textbf{IAAFT ARI} & \textbf{Singl.\ ARI} & \textbf{Pooled Med.} & \textbf{Rank (All/Int.)} & \textbf{Frozen W/T/L ($p$)} \\",
            r"\midrule",
        ]
    )

    u_ood_v = [u_ood[l]["ari_all_median"] for l in uea_labels]
    u_iaa_v = [u_iaa[l]["ari_all_median"] for l in uea_labels]
    u_sng_v = [u_sng[l]["ari_all_median"] for l in uea_labels]
    u_rk_a = [uea_cd_all["avg_ranks"][l] for l in uea_labels]
    u_rk_i = [uea_cd_int["avg_ranks"][l] for l in uea_labels]
    b_uo = best_indices(u_ood_v, True)
    b_ui = best_indices(u_iaa_v, True)
    b_us = best_indices(u_sng_v, True)
    b_ura = best_indices(u_rk_a, False)

    for i, lbl in enumerate(uea_labels):
        ro, ri_r, rs = u_ood[lbl], u_iaa[lbl], u_sng[lbl]
        n_c = int(ro["n_completed"] + ri_r["n_completed"] + rs["n_completed"])
        n_t = int(ro["n_total"] + ri_r["n_total"] + rs["n_total"])
        p_ent = uea_p3.get(lbl) or uea_p1.get(lbl)
        if lbl == "DistLagFuse (PLSCAN dist+LR)":
            p_med = next(iter(uea_p3.values()))["median_a"]
            wtl_str = "Frozen ref."
        else:
            p_med = p_ent["median_b"] if p_ent else None
            suffix = "$^*$" if lbl not in uea_p3 else ""
            wtl_str = _fmt_wtl_p(p_ent) + suffix
        rk_pair = f"{u_rk_a[i]:.2f} / {u_rk_i[i]:.2f}"
        if i in b_ura:
            rk_pair = f"\\textbf{{{rk_pair}}}"
        cells = [
            _tex_lbl(lbl),
            f"{n_c}/{n_t}",
            fmt_num(u_ood_v[i], bold=(i in b_uo)),
            fmt_num(u_iaa_v[i], bold=(i in b_ui)),
            fmt_num(u_sng_v[i], bold=(i in b_us)),
            fmt_num(p_med),
            rk_pair,
            wtl_str,
        ]
        lines.append(" & ".join(cells) + r" \\")

    # Panel (c): UCR_HOLDOUT3 (D=1) + Combined 12 Unseen Real (36 pairs)
    lines.extend(
        [
            r"\midrule",
            (
                f"\\multicolumn{{8}}{{l}}{{\\textbf{{(c) \\texttt{{UCR\\_HOLDOUT3}} ($D=1$, 18 pairs; $p={fmt_pval(ucr_cd_all['friedman_p']).strip('$')}$) "
                f"\\& Combined 12 Unseen Real (36 pairs; All $p={fmt_pval(cb_cd_all['friedman_p']).strip('$')}$, Inter.\\ $N={cb_cd_int['n_datasets_used']}$)}}}} \\\\"
            ),
            r"\midrule",
            r"\textbf{Method} & \textbf{UCR Med.} & \textbf{UCR Rank (All/Int.)} & \textbf{UCR W/T/L ($p$)} & \textbf{Comb.\ Med.} & \textbf{Comb.\ Rank (All)} & \textbf{Comb.\ Rank (Int.)} & \textbf{Comb.\ W/T/L ($p$)} \\",
            r"\midrule",
        ]
    )

    ucr_ra = [ucr_cd_all["avg_ranks"][l] for l in real_labels]
    cb_ra = [cb_cd_all["avg_ranks"][l] for l in real_labels]
    cb_ri = [cb_cd_int["avg_ranks"][l] for l in real_labels]
    b_ucr_r = best_indices(ucr_ra, False)
    b_cb_ra = best_indices(cb_ra, False)
    b_cb_ri = best_indices(cb_ri, False)

    for i, lbl in enumerate(real_labels):
        up = ucr_p3.get(lbl) or ucr_p1.get(lbl)
        cp = cb_p3.get(lbl) or cb_p1.get(lbl)
        if lbl == "DistLagFuse (PLSCAN dist+LR)":
            u_med = next(iter(ucr_p3.values()))["median_a"]
            c_med = next(iter(cb_p3.values()))["median_a"]
            u_wtl = "Frozen ref."
            c_wtl = "Frozen ref."
        else:
            u_med = up["median_b"] if up else None
            c_med = cp["median_b"] if cp else None
            u_wtl = _fmt_wtl_p(up) + ("$^*$" if lbl not in ucr_p3 else "")
            c_wtl = _fmt_wtl_p(cp) + ("$^*$" if lbl not in cb_p3 else "")
        ur_str = f"{ucr_cd_all['avg_ranks'][lbl]:.2f} / {ucr_cd_int['avg_ranks'][lbl]:.2f}"
        if i in b_ucr_r:
            ur_str = f"\\textbf{{{ur_str}}}"
        cells = [
            _tex_lbl(lbl),
            fmt_num(u_med),
            ur_str,
            u_wtl,
            fmt_num(c_med),
            fmt_num(cb_ra[i], decimals=2, bold=(i in b_cb_ra)),
            fmt_num(cb_ri[i], decimals=2, bold=(i in b_cb_ri)),
            c_wtl,
        ]
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"\begin{minipage}{\linewidth}\footnotesize",
            (
                f"W/T/L = wins/ties/losses of frozen \\texttt{{DistLagFuse (default+LR)}} vs.\\ comparator (two-sided Wilcoxon $p$). "
                f"Rows tagged \\texttt{{[S1: ...]}} are controlled Stage-1 scale-selector ablations on the same fused matrix $\\bar{{U}}$. "
                f"$^*$Single-seed (901) paired test for slow baselines (\\textsc{{k-Shape}}, \\textsc{{KASBA}}; \\textsc{{KASBA}} timed out on \\texttt{{Heartbeat}} \\& \\texttt{{Haptics}}). "
                f"\\texttt{{UEA\\_HOLDOUT3}} scale stress: frozen \\texttt{{DistLagFuse}} $\\Delta_{{\\text{{med}}}}={sc_df['delta_median']:.3f}$, "
                f"$\\max|\\Delta|={sc_df['max_abs_delta']:.4f}$ vs.\\ \\textsc{{KASBA}} $\\max|\\Delta|={sc_ka['max_abs_delta']:.4f}$."
            ),
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    write_tex(out_path, "\n".join(lines))
    return out_path


# ---------------------------------------------------------------------------
# FIGURE 1: DistFuse Pipeline Schematic (Vector PDF)
# ---------------------------------------------------------------------------


def build_fig1_pipeline(out_dir: Path) -> Path:
    """Three-row pipeline schematic:
    Row 1: Stage 0 (Scale-free views + ECDF rank alignment & fusion)
    Row 2: Stage 1 (PLSCAN) -> Stage 2 (2a Lag Alignment -> 2b Stage-2 HDBSCAN -> 2c k-NN Core Voting)
    Row 3: LR Background Rule (Rule R on S1 + Rule L on Stage-2 clusters/S3) -> 3-Valued Output."""
    fig, ax = plt.subplots(figsize=(15.0, 8.75))
    ax.set_xlim(0.0, 154.0)
    ax.set_ylim(0.0, 90.0)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        title_color: str = PALETTE["darkgray"],
        lw: float = 1.35,
        title_size: float = 10.6,
        body_size: float = 9.0,
        title_y_frac: float = 0.78,
        body_y_frac: float = 0.28,
        badge: str | None = None,
        badge_fc: str = "#E0E7FF",
        badge_ec: str = "#4338CA",
        badge_color: str = "#312E81",
        badge_y_frac: float = 0.56,
        badge_size: float = 8.2,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.30,rounding_size=1.0",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=3,
        )
        ax.add_patch(patch)
        if body:
            ax.text(
                x + w / 2,
                y + h * title_y_frac,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
                linespacing=1.12,
                zorder=4,
            )
            if badge:
                ax.text(
                    x + w / 2,
                    y + h * badge_y_frac,
                    badge,
                    ha="center",
                    va="center",
                    fontsize=badge_size,
                    fontweight="bold",
                    style="italic",
                    color=badge_color,
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "fc": badge_fc,
                        "ec": badge_ec,
                        "lw": 0.80,
                    },
                    zorder=4,
                )
            ax.text(
                x + w / 2,
                y + h * body_y_frac,
                body,
                ha="center",
                va="center",
                fontsize=body_size,
                color="#374151",
                linespacing=1.24,
                zorder=4,
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=title_color,
                zorder=4,
            )

    def draw_arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#4B5563",
        rad: float = 0.0,
        lw: float = 1.45,
    ) -> None:
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=5.8,head_width=3.2",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=lw,
            mutation_scale=1.0,
            zorder=5,
        )
        ax.add_patch(arr)

    # ------------------------------------------------------------------
    # ROW 1 (TOP): Stage 0 — Scale-Free Multi-View Representation & ECDF Alignment
    # ------------------------------------------------------------------
    top_band = FancyBboxPatch(
        (0.8, 66.8),
        152.4,
        22.2,
        boxstyle="round,pad=0.2,rounding_size=1.2",
        facecolor="#F8FBFE",
        edgecolor="#CBDCEB",
        linewidth=1.0,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(top_band)
    ax.text(
        2.4,
        87.2,
        "Stage 0: Scale-Free Multi-View Representation & ECDF Rank Alignment (Before Stage 1)",
        ha="left",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color=PALETTE["blue"],
        zorder=2,
    )

    # 0a. Input Panel
    draw_box(
        2.0, 68.2, 22.0, 17.0,
        "Input Panel",
        "$X \\in \\mathbb{R}^{N \\times T \\times D}$\nunknown $K$,\nscale/lag shifts,\nbackground",
        PALETTE["bg_tint"], "#6B7280",
        title_size=10.8, body_size=9.3,
        title_y_frac=0.81, body_y_frac=0.35,
    )

    # 0b. Three Scale-Free Views
    view_specs = [
        (80.2, "Spearman ($w{=}1$):", "signed-log + $(1 - \\rho_{\\mathrm{rank}})/2$  (positional sync)"),
        (74.2, "Scattering ($w{=}2$):", "signed-log + wavelet cosine  (multi-scale shape)"),
        (68.2, "Ordinal ($w{=}1$):", "Bhatt. / $\\sqrt{p}$-cos  (local motifs)"),
    ]
    for vy, vtitle, vdesc in view_specs:
        patch = FancyBboxPatch(
            (29.0, vy),
            66.5,
            5.0,
            boxstyle="round,pad=0.25,rounding_size=0.8",
            facecolor=PALETTE["blue_tint"],
            edgecolor=PALETTE["blue"],
            linewidth=1.2,
            zorder=3,
        )
        ax.add_patch(patch)
        ax.text(
            30.6, vy + 2.5, vtitle,
            ha="left", va="center", fontsize=9.5, fontweight="bold", color=PALETTE["blue"], zorder=4,
        )
        ax.text(
            49.4, vy + 2.5, vdesc,
            ha="left", va="center", fontsize=8.9, color="#374151", zorder=4,
        )
        draw_arrow(24.4, 76.7, 28.6, vy + 2.5, color="#6B7280")
        draw_arrow(95.9, vy + 2.5, 100.1, 76.7, color=PALETTE["blue"])

    # 0c. ECDF Rank Alignment & Fusion
    draw_box(
        100.5, 68.2, 51.5, 17.0,
        "ECDF Rank Alignment & Fusion",
        "Per-view ranks $U^{(d,v)} \\in (0,1)$, default $1{:}2{:}1$ $\\to$ $\\bar{U}^{(d)}$\nChannel mean $\\to$ aligned fused matrix $\\bar{U}$",
        PALETTE["blue_tint"], PALETTE["blue"], PALETTE["blue"],
        lw=1.55,
        title_size=10.8, body_size=9.1,
        title_y_frac=0.83, body_y_frac=0.24,
        badge="Aligns all 3 views onto [0, 1] before Stage 1",
        badge_fc="#DBEAFE", badge_ec=PALETTE["blue"], badge_color="#1E3A8A",
        badge_y_frac=0.56, badge_size=8.4,
    )

    # ------------------------------------------------------------------
    # BUS 1 (Row 1 -> Row 2): Aligned & fused matrix \bar{U} -> Stage 1 PLSCAN
    # ------------------------------------------------------------------
    bus1_y = 63.3
    ax.plot([126.25, 126.25], [67.8, bus1_y], color=PALETTE["blue"], lw=1.55, zorder=5)
    ax.plot([15.3, 126.25], [bus1_y, bus1_y], color=PALETTE["blue"], lw=1.55, zorder=5)
    draw_arrow(15.3, bus1_y, 15.3, 59.5, color=PALETTE["blue"], lw=1.55)
    ax.text(
        74.0,
        bus1_y,
        "  Aligned & fused distance matrix $\\bar{U}$  (per-channel $\\bar{U}^{(d)}$ kept for LR background rule)  ",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["blue"],
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": PALETTE["blue"], "lw": 0.85},
        zorder=6,
    )

    # ------------------------------------------------------------------
    # ROW 2 (MIDDLE): Stage 1 (PLSCAN) -> Stage 2 (2a Lag Alignment -> 2b HDBSCAN -> 2c k-NN Voting)
    # ------------------------------------------------------------------
    # Stage 1 Block: PLSCAN (Coarse)
    draw_box(
        1.6, 37.6, 27.4, 21.4,
        "Stage 1: PLSCAN\n(Coarse)",
        "Auto $(m_{\\mathrm{cs}}^{\\ast}, m_s)$ via max\ndistance persistence\n$\\to$ coarse groups $G_r$\n+ tentative S1 noise",
        PALETTE["green_tint"], PALETTE["green"], "#006B4F",
        lw=1.55,
        title_size=10.5, body_size=8.7,
        title_y_frac=0.82, body_y_frac=0.26,
        badge="Multiscale density on $\\bar{U}$",
        badge_fc="#D1FAE5", badge_ec=PALETTE["green"], badge_color="#065F46",
        badge_y_frac=0.58, badge_size=7.7,
    )

    # Stage 2 container spanning the rest of Row 2
    stage2_band = FancyBboxPatch(
        (38.2, 36.6),
        114.6,
        23.2,
        boxstyle="round,pad=0.2,rounding_size=1.1",
        facecolor="#F8FCFF",
        edgecolor="#93C5FD",
        linewidth=1.05,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(stage2_band)
    ax.text(
        39.8,
        58.1,
        "Stage 2: Lag-Aware Fine Refinement (independently inside each coarse group $G_r$, $n_r \\geq 12$)",
        ha="left",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color="#0369A1",
        zorder=2,
    )

    # Arrow Stage 1 -> 2a (generous 9.8-unit gap)
    draw_arrow(29.4, 46.8, 39.0, 46.8, color=PALETTE["green"], lw=1.5)
    ax.text(
        34.1, 50.3,
        "coarse\ngroups $G_r$",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#006B4F", linespacing=1.08,
    )

    # Box 2a: Lag Alignment
    draw_box(
        39.4, 37.8, 29.0, 18.0,
        "2a. Lag Alignment",
        "Median filter ($w{=}7$)\n+ shifted Spearman ($\\pm L$)\naveraged across channels",
        "#E0F2FE", "#0284C7", "#0369A1",
        lw=1.50,
        title_size=10.1, body_size=8.5,
        title_y_frac=0.83, body_y_frac=0.26,
        badge="Before Stage-2 HDBSCAN",
        badge_fc="#BAE6FD", badge_ec="#0284C7", badge_color="#0C4A6E",
        badge_y_frac=0.59, badge_size=7.7,
    )

    # Arrow 2a -> 2b (generous 8.8-unit gap)
    draw_arrow(68.8, 46.8, 77.2, 46.8, color="#0284C7", lw=1.45)
    ax.text(
        73.0, 50.3,
        "aligned\nmatrix",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0369A1", linespacing=1.08,
    )

    # Box 2b: Stage-2 HDBSCAN (Fine Split)
    draw_box(
        77.6, 37.8, 33.4, 18.0,
        "2b. Stage-2 HDBSCAN\n(Fine Split)",
        "Leaf grid plateau ($\\mathrm{ARI} \\geq 0.8$);\naccept split iff $K_r \\geq 2$ &\n$f_{\\mathrm{core}} > f_{\\mathrm{null}}$ (perm-null)",
        "#E6F4F1", "#0F766E", "#115E59",
        lw=1.45,
        title_size=9.9, body_size=8.5,
        title_y_frac=0.80, body_y_frac=0.24,
        badge="Finds core subclusters",
        badge_fc="#CCFBF1", badge_ec="#0F766E", badge_color="#115E59",
        badge_y_frac=0.54, badge_size=7.8,
    )

    # Arrow 2b -> 2c (generous 9.4-unit gap)
    draw_arrow(111.4, 46.8, 120.4, 46.8, color="#0F766E", lw=1.45)
    ax.text(
        115.9, 50.3,
        "cores +\nnon-cores",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#115E59", linespacing=1.08,
    )

    # Box 2c: k-NN Core Voting
    draw_box(
        120.8, 37.8, 30.8, 18.0,
        "2c. $k$-NN Core Voting",
        "Non-cores vote via $k$ cores;\nvote share $\\geq \\tau_{\\mathrm{conf}}$ $\\to$ cluster,\nelse borderline abstain (S3)",
        "#EEF2FF", "#4F46E5", "#3730A3",
        lw=1.45,
        title_size=10.0, body_size=8.5,
        title_y_frac=0.83, body_y_frac=0.25,
        badge="Holdout $k$, $\\tau_{\\mathrm{conf}}{=}0.8$",
        badge_fc="#E0E7FF", badge_ec="#4F46E5", badge_color="#312E81",
        badge_y_frac=0.59, badge_size=7.8,
    )

    # ------------------------------------------------------------------
    # BUS 2 (Row 2 -> Row 3): S1 noise (left) + Stage-2 tentative labels (right) -> LR Gate
    # ------------------------------------------------------------------
    # Left straight arrow: Stage 1 -> top edge of LR Background Rule (above Rule R)
    draw_arrow(15.3, 37.2, 15.3, 28.0, color="#B45309", lw=1.55)
    ax.text(
        16.8, 32.7,
        "S1 noise\n(tentative $-1$)",
        ha="left", va="center", fontsize=8.3, fontweight="bold", color="#9A5B00", linespacing=1.10,
    )

    # Right clean elbow bus: 2c k-NN Core Voting -> top edge of LR Background Rule (above Rule L)
    bus2_y = 32.7
    ax.plot([136.2, 136.2], [37.4, bus2_y], color="#4F46E5", lw=1.55, zorder=5)
    ax.plot([70.0, 136.2], [bus2_y, bus2_y], color="#4F46E5", lw=1.55, zorder=5)
    draw_arrow(70.0, bus2_y, 70.0, 28.0, color="#4F46E5", lw=1.55)
    ax.text(
        103.5,
        bus2_y,
        "  Stage-2 tentative clusters ($k \\geq 0$) & borderline S3  ",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#3730A3",
        bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#4F46E5", "lw": 0.85},
        zorder=6,
    )

    # ------------------------------------------------------------------
    # ROW 3 (BOTTOM): LR Background Rule (Per-Channel Unanimity Gate) -> 3-Valued Output
    # ------------------------------------------------------------------
    lr_band = FancyBboxPatch(
        (1.6, 4.2),
        90.8,
        23.4,
        boxstyle="round,pad=0.25,rounding_size=1.1",
        facecolor=PALETTE["orange_tint"],
        edgecolor=PALETTE["orange"],
        linewidth=1.55,
        zorder=2,
    )
    ax.add_patch(lr_band)
    ax.text(
        3.2,
        25.8,
        "LR Background Rule (Per-Channel Unanimity Gate)",
        ha="left",
        va="center",
        fontsize=10.3,
        fontweight="bold",
        color="#9A5B00",
        zorder=4,
    )
    ax.text(
        47.0,
        22.0,
        "Per-channel PLSCAN on each $\\bar{U}^{(d)}$ ($m_s \\geq \\mathrm{min\\_ms}$)  $\\to$  unanimous noise $u_i = \\mathbb{I}[\\forall d:\\, \\hat{c}^{(1)}_{i,d} = -1]$",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        style="italic",
        color="#78350F",
        bbox={"boxstyle": "round,pad=0.24", "fc": "#FEF3C7", "ec": "#D97706", "lw": 0.85},
        zorder=4,
    )

    # Sub-box Rule R (left, aligned under S1 noise arrow from Stage 1)
    draw_box(
        3.4, 5.6, 42.4, 13.6,
        "Rule R  (filters Stage-1 S1 noise)",
        "If $u_i = 0$ (signal in $\\geq 1$ channel):\nreclassify S1 $\\to$ Abstain $-2$ (N2)\nElse ($u_i = 1$): confirm Background $-1$ (S1)",
        "#FFFDF7", "#D97706", "#9A5B00",
        lw=1.25,
        title_size=9.4, body_size=8.4,
        title_y_frac=0.80, body_y_frac=0.33,
    )

    # Sub-box Rule L (right, aligned under Stage-2 clusters & S3 arrow from 2c)
    draw_box(
        48.2, 5.6, 42.4, 13.6,
        "Rule L  (filters Stage-2 clusters & S3)",
        "If $u_i = 1$ (noise in all $D$ channels):\noverride cluster/S3 $\\to$ Background $-1$ (N1)\nElse ($u_i = 0$): keep cluster $k \\geq 0$ or S3 ($-2$)",
        "#FFFDF7", "#D97706", "#9A5B00",
        lw=1.25,
        title_size=9.4, body_size=8.4,
        title_y_frac=0.80, body_y_frac=0.33,
    )

    # Final 3-Valued Output Column (Row 3 right, aligned with LR box)
    ax.text(
        131.2, 27.6, "Final 3-Valued Output",
        ha="center", va="center", fontsize=10.6, fontweight="bold", color=PALETTE["vermilion"],
    )
    draw_box(
        110.2, 19.6, 42.0, 6.4,
        "$y_i = k \\geq 0$ : Signal",
        "Confirmed cluster (conf $\\geq \\tau_{\\mathrm{conf}}$, $u_i{=}0$)",
        PALETTE["green_tint"], PALETTE["green"], "#006B4F",
        title_size=9.7, body_size=8.3,
        title_y_frac=0.72, body_y_frac=0.27,
    )
    draw_box(
        110.2, 11.9, 42.0, 6.4,
        "$y_i = -2$ : Abstain",
        "Borderline S3 ($u_i{=}0$) or unconfirmed S1 (N2)",
        PALETTE["purple_tint"], PALETTE["purple"], "#8A3365",
        title_size=9.7, body_size=8.3,
        title_y_frac=0.72, body_y_frac=0.27,
    )
    draw_box(
        110.2, 4.2, 42.0, 6.4,
        "$y_i = -1$ : Background",
        "Unanimous per-channel noise (S1 or L: N1)",
        PALETTE["red_tint"], PALETTE["vermilion"], PALETTE["vermilion"],
        title_size=9.7, body_size=8.3,
        title_y_frac=0.72, body_y_frac=0.27,
    )

    # Clean horizontal arrows from LR Background Rule -> 3-Valued Output (17.2-unit gap)
    draw_arrow(92.8, 22.8, 109.8, 22.8, color=PALETTE["green"], lw=1.5)
    ax.text(101.3, 24.7, "$u_i{=}0$, cluster", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#006B4F")

    draw_arrow(92.8, 15.1, 109.8, 15.1, color=PALETTE["purple"], lw=1.5)
    ax.text(101.3, 17.0, "S3 / R: N2", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#8A3365")

    draw_arrow(92.8, 7.4, 109.8, 7.4, color=PALETTE["vermilion"], lw=1.5)
    ax.text(101.3, 9.3, "S1 / L: N1", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["vermilion"])

    # Bottom caption strip
    ax.text(
        77.0,
        1.4,
        "Frozen v0.4.1 default: ECDF weights $(1,2,1)$, Stage-1 PLSCAN persistence='distance', "
        "$\\mathrm{min\\_ms} = \\max(3, \\min(10, \\mathrm{round}(\\log_2 \\max(8, N))))$ for $D \\geq 2$, Stage-2 lag='auto'.",
        ha="center",
        va="center",
        fontsize=9.0,
        color="#4B5563",
        style="italic",
    )

    out_path = out_dir / "fig1_pipeline.pdf"
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# FIGURE 2: High-D Background Collapse & Rescue (Study 3.4)
# ---------------------------------------------------------------------------


def build_fig2_high_d_collapse(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["high_d_background_collapse_real"]
    ht = study["headline_tables"]
    syn = sorted(ht["synth_mechanism_by_D"], key=lambda r: r["D"])
    col_ds = ht["collapse_by_dataset_and_method"]
    col_part = ht["collapse_by_part_and_method"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.05))
    fig.subplots_adjust(wspace=0.34, bottom=0.28)

    # --- Panel (a): Mechanism — 1/sqrt(D) variance compression & p^D decay + min_ms rescue ---
    ax = axes[0]
    ds = [int(r["D"]) for r in syn]
    x_pos = np.arange(len(ds))
    std_emp = [r["std_ratio_vs_d1_median"] for r in syn]
    std_th = [r["theoretical_1_over_sqrt_d_median"] for r in syn]
    rec_un = [r["actual_unanimous_recall_unscaled_median"] for r in syn]
    rec_th = [r["prod_p_c_unscaled_median"] for r in syn]
    rec_sc = [r["actual_unanimous_recall_scaled_median"] for r in syn]

    ax.plot(x_pos, std_emp, "-o", color=PALETTE["blue"], lw=1.7, ms=4.8, label=r"Empirical $\sigma(D_{\,\mathrm{fused}}\,)/\sigma_1$")
    ax.plot(x_pos, std_th, "--", color=PALETTE["skyblue"], lw=1.3, label=r"Theory $1/\sqrt{D}$")
    ax.plot(x_pos, rec_un, "-s", color=PALETTE["vermilion"], lw=1.7, ms=4.5, label=r"Unanimous BG recall (unscaled)")
    ax.plot(x_pos, rec_th, ":", color=PALETTE["orange"], lw=1.5, label=r"Theory $\prod_c p_c$ ($p^D$ decay)")
    ax.plot(x_pos, rec_sc, "-^", color=PALETTE["green"], lw=1.8, ms=5.0, label="Rescued recall (min_ms)")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_xlabel("Number of channels $D$")
    ax.set_ylabel("Ratio / Recall")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_title("(a) Mechanism: $1/\\sqrt{D}$ & $p^D$ Decay")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=6.4, borderpad=0.35, columnspacing=0.8)

    # --- Panel (b): Synthetic D=1..32 BG F1 rescue ---
    ax = axes[1]
    syn_rows = [r for r in col_ds if r["part"] == "synth_scaling"]
    methods_b = [
        ("distlagfuse_plscan_dist_lr", "DistLagFuse (LR + min_ms)", PALETTE["blue"], "-o"),
        ("distlagfuse_plscan_dist_lr_unscaled_ms", "DistLagFuse (unscaled)", PALETTE["vermilion"], "--s"),
        ("distlagfuse_plscan_dist_nobg", "DistLagFuse (no-BG)", PALETTE["gray"], ":d"),
        ("distlabellagfuse_plscan_dist", "DistLabelLagFuse", PALETTE["purple"], "-.^"),
    ]
    for mid, lbl, col, fmt in methods_b:
        mrows = sorted([r for r in syn_rows if r["method_id"] == mid], key=lambda r: r["n_channels"])
        xs = [ds.index(int(r["n_channels"])) for r in mrows]
        ys = [r["background_f1_median"] for r in mrows]
        ax.plot(xs, ys, fmt, color=col, lw=1.7, ms=4.8, label=lbl)

    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(d) for d in ds])
    ax.set_xlabel("Number of channels $D$")
    ax.set_ylabel("Background $\\mathrm{F}_1$ (higher is better)")
    ax.set_ylim(-0.04, 1.05)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_title("(b) Synthetic BG $\\mathrm{F}_1$ vs. $D$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.20), ncol=2, fontsize=6.5, borderpad=0.35, columnspacing=0.8)

    # --- Panel (c): Real Multivariate Panels (UEA D=2..64 + BDG2), split by IAAFT vs OOD ---
    ax = axes[2]
    real_ds_rows = [r for r in col_ds if r["part"] == "real_multivariate"]
    m_order_c = [
        ("snf_cluster", "SNF + PLSCAN"),
        ("scattering_plscan", "Scattering\n+ PLSCAN"),
        ("distlagfuse_plscan_dist_lr", "DistLagFuse\n(LR)"),
        ("distlabellagfuse_plscan_dist", "DistLabel-\nLagFuse"),
        ("catch22_plscan", "catch22\n+ PLSCAN"),
    ]
    y_pos = np.arange(len(m_order_c))
    h = 0.35

    iaaft_means: list[float] = []
    ood_means: list[float] = []
    for mid, _ in m_order_c:
        iaaft_vals = [
            float(r["bg_in_pure_bg_clusters_median"])
            for r in real_ds_rows
            if r["method_id"] == mid and r["bg_type"] == "iaaft"
        ]
        ood_vals = [
            float(r["bg_in_pure_bg_clusters_median"])
            for r in real_ds_rows
            if r["method_id"] == mid and r["bg_type"] == "ood"
        ]
        iaaft_means.append(float(np.mean(iaaft_vals)))
        ood_means.append(float(np.mean(ood_vals)))

    ax.barh(
        y_pos - h / 2,
        iaaft_means,
        height=h * 0.90,
        color=PALETTE["blue"],
        alpha=0.92,
        label="IAAFT (unstructured)",
        zorder=3,
    )
    ax.barh(
        y_pos + h / 2,
        ood_means,
        height=h * 0.90,
        color=PALETTE["vermilion"],
        alpha=0.88,
        label="OOD (coherent donor)",
        zorder=3,
    )

    for yi, (iv, ov) in enumerate(zip(iaaft_means, ood_means)):
        ax.text(
            iv + 0.018,
            yi - h / 2,
            f"{iv:.2f}",
            va="center",
            ha="left",
            fontsize=6.8,
            fontweight="bold" if m_order_c[yi][0] == "distlagfuse_plscan_dist_lr" else "semibold",
            color=PALETTE["blue"],
            zorder=4,
        )
        ax.text(
            ov + 0.018,
            yi + h / 2,
            f"{ov:.2f}",
            va="center",
            ha="left",
            fontsize=6.8,
            fontweight="semibold",
            color="#A93B00",
            zorder=4,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in m_order_c], fontsize=7.4)
    for tick_lbl, (mid, _) in zip(ax.get_yticklabels(), m_order_c):
        if mid == "distlagfuse_plscan_dist_lr":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(PALETTE["blue"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("Mean Pure-BG Collapse Rate ($\\downarrow$ lower = better)", fontsize=8.0)
    ax.grid(True, axis="x", alpha=0.7, zorder=0)
    ax.set_title("(c) Real Panels ($D \\in [2,64]$): IAAFT vs. OOD", fontsize=9.1)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.20),
        ncol=1,
        fontsize=6.6,
        borderpad=0.35,
    )

    out_path = out_dir / "fig2_high_d_collapse.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# FIGURE 3: Multi-Panel Critical Difference Diagrams (Studies 3.1, 3.2, 3.3)
# ---------------------------------------------------------------------------


def _draw_cd_panel(
    ax: plt.Axes,
    cd_data: dict[str, Any],
    title: str,
    highlight_prefixes: tuple[str, ...] = ("DistLagFuse",),
    spacious: bool = False,
    full_width: bool = False,
) -> None:
    """Render a clean Demsar / Wilcoxon-Holm Critical Difference diagram on `ax`.

    When `spacious=True`, maps the rank axis into normalized coordinates inside `ax`
    so left/right method labels have generous, uniform margins, larger typography,
    and zero cross-subplot overlap regardless of `k`.
    When `full_width=True` (standalone full-width figure), uses larger publication
    font sizes and slightly wider rank axis span.
    """
    avg_ranks_raw = cd_data["avg_ranks"]
    cliques_raw = cd_data.get("cliques_wilcoxon_holm") or cd_data.get("cliques_nemenyi") or []
    n_used = int(cd_data.get("n_datasets_used", 0))
    fp = cd_data.get("friedman_p")

    items = [
        (PLAIN_METHOD_DISPLAY.get(m, m), float(rk), m)
        for m, rk in avg_ranks_raw.items()
    ]
    items.sort(key=lambda t: (t[1], t[0]))
    k = len(items)
    name_to_rank = {raw_m: rk for _, rk, raw_m in items}

    # Compute clique bars and non-overlapping horizontal lanes
    bars: list[tuple[float, float]] = []
    for cl in cliques_raw:
        rks = [name_to_rank[m] for m in cl if m in name_to_rank]
        if len(rks) >= 2:
            lo, hi = min(rks), max(rks)
            if not any(abs(lo - a) < 1e-6 and abs(hi - b) < 1e-6 for a, b in bars):
                bars.append((lo, hi))
    bars.sort(key=lambda t: (t[0], -(t[1] - t[0])))

    lanes: list[list[tuple[float, float]]] = []
    bar_lanes: list[tuple[float, float, int]] = []
    for lo, hi in bars:
        placed = False
        for li, lane in enumerate(lanes):
            if all(hi + 0.15 < a or lo - 0.15 > b for a, b in lane):
                lane.append((lo, hi))
                bar_lanes.append((lo, hi, li))
                placed = True
                break
        if not placed:
            lanes.append([(lo, hi)])
            bar_lanes.append((lo, hi, len(lanes) - 1))

    half = (k + 1) // 2
    left_items = items[:half]
    right_items = list(reversed(items[half:]))
    n_lanes = max(1, len(lanes))
    n_rows = max(len(left_items), len(right_items))

    if spacious or full_width:
        # Normalized [0, 1] x-coordinates so labels sit cleanly inside each subplot
        ax_lo, ax_hi = (0.355, 0.645) if full_width else (0.34, 0.66)
        title_fs = 11.4 if full_width else 10.2
        sub_fs = 9.3 if full_width else 8.2
        tick_fs = 9.4 if full_width else 8.4
        label_fs = 9.0 if full_width else 8.6
        bar_lw = 3.2 if full_width else 2.8
        hi_ms = 5.0 if full_width else 4.2
        lo_ms = 3.8 if full_width else 3.1

        def rx(r: float) -> float:
            return ax_lo + (r - 1.0) / max(1.0, float(k - 1)) * (ax_hi - ax_lo)

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.08)
        ax.axis("off")

        axis_y = 0.775
        ax.plot([ax_lo, ax_hi], [axis_y, axis_y], color=PALETTE["darkgray"], lw=1.35 if full_width else 1.25)
        for r in range(1, k + 1):
            xr = rx(float(r))
            ax.plot([xr, xr], [axis_y, axis_y + 0.034], color=PALETTE["darkgray"], lw=1.05)
            ax.text(xr, axis_y + 0.052, str(r), ha="center", va="bottom", fontsize=tick_fs, color=PALETTE["darkgray"])

        # Title + stats subtitle
        ax.text(
            0.50,
            1.055,
            title,
            ha="center",
            va="top",
            fontsize=title_fs,
            fontweight="bold",
            color=PALETTE["darkgray"],
        )
        ax.text(
            0.50,
            0.945,
            f"strict intersection N={n_used}, Friedman {fmt_pval_plain(fp)}",
            ha="center",
            va="top",
            fontsize=sub_fs,
            color="#4B5563",
        )

        # Clique bars with crisp spacing
        bar_top = axis_y - 0.068
        bar_step = min(0.058, 0.19 / max(1, n_lanes))
        for lo, hi, li in bar_lanes:
            by = bar_top - li * bar_step
            ax.plot([rx(lo), rx(hi)], [by, by], color=PALETTE["darkgray"], lw=bar_lw, solid_capstyle="round", zorder=4)

        # Method elbows and labels with generous vertical spacing
        top_label_y = bar_top - n_lanes * bar_step - 0.062
        row_step = min(0.145, (top_label_y - 0.05) / max(1, n_rows - 1)) if n_rows > 1 else 0.14

        left_elbow_x = ax_lo - 0.025
        left_text_x = ax_lo - 0.036
        right_elbow_x = ax_hi + 0.025
        right_text_x = ax_hi + 0.036

        for idx, (disp, rk, _) in enumerate(left_items):
            ly = top_label_y - idx * row_step
            is_hi = any(disp.startswith(p) for p in highlight_prefixes)
            col = PALETTE["blue"] if is_hi else "#374151"
            lw = 1.65 if (is_hi and full_width) else (1.45 if is_hi else 0.95)
            xrk = rx(rk)
            ax.plot([xrk, xrk, left_elbow_x], [axis_y, ly, ly], color=col, lw=lw, zorder=2)
            ax.plot(xrk, axis_y, "o", color=col, ms=hi_ms if is_hi else lo_ms, zorder=5)
            ax.text(
                left_text_x,
                ly,
                f"{disp} ({rk:.2f})",
                ha="right",
                va="center",
                fontsize=label_fs,
                fontweight="bold" if is_hi else "normal",
                color=col,
            )

        for idx, (disp, rk, _) in enumerate(right_items):
            ly = top_label_y - idx * row_step
            is_hi = any(disp.startswith(p) for p in highlight_prefixes)
            col = PALETTE["blue"] if is_hi else "#374151"
            lw = 1.65 if (is_hi and full_width) else (1.45 if is_hi else 0.95)
            xrk = rx(rk)
            ax.plot([xrk, xrk, right_elbow_x], [axis_y, ly, ly], color=col, lw=lw, zorder=2)
            ax.plot(xrk, axis_y, "o", color=col, ms=hi_ms if is_hi else lo_ms, zorder=5)
            ax.text(
                right_text_x,
                ly,
                f"({rk:.2f}) {disp}",
                ha="left",
                va="center",
                fontsize=label_fs,
                fontweight="bold" if is_hi else "normal",
                color=col,
            )
        return

    # Compact layout (used by fig6_holdout3 with 8-10 methods)
    ax.set_xlim(0.45, k + 0.55)
    ax.set_ylim(0.0, 1.08)
    ax.axis("off")

    axis_y = 0.78
    ax.plot([1, k], [axis_y, axis_y], color=PALETTE["darkgray"], lw=1.1)
    for r in range(1, k + 1):
        ax.plot([r, r], [axis_y, axis_y + 0.035], color=PALETTE["darkgray"], lw=0.9)
        ax.text(r, axis_y + 0.055, str(r), ha="center", va="bottom", fontsize=7.2, color=PALETTE["darkgray"])

    # Title + stats subtitle
    ax.text(
        (1 + k) / 2.0,
        1.05,
        title,
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["darkgray"],
    )
    ax.text(
        (1 + k) / 2.0,
        0.955,
        f"strict intersection N={n_used}, Friedman {fmt_pval_plain(fp)}",
        ha="center",
        va="top",
        fontsize=6.9,
        color="#4B5563",
    )

    bar_top = axis_y - 0.065
    bar_step = min(0.055, 0.18 / max(1, n_lanes))
    for lo, hi, li in bar_lanes:
        by = bar_top - li * bar_step
        ax.plot([lo, hi], [by, by], color=PALETTE["darkgray"], lw=2.3, solid_capstyle="round", zorder=4)

    # Method elbows below the clique bars
    top_label_y = bar_top - n_lanes * bar_step - 0.055
    row_step = min(0.118, (top_label_y - 0.04) / max(1, n_rows - 0.4))

    for idx, (disp, rk, _) in enumerate(left_items):
        ly = top_label_y - idx * row_step
        is_hi = any(disp.startswith(p) for p in highlight_prefixes)
        col = PALETTE["blue"] if is_hi else "#374151"
        lw = 1.2 if is_hi else 0.75
        ax.plot([rk, rk, 0.85], [axis_y, ly, ly], color=col, lw=lw, zorder=2)
        ax.plot(rk, axis_y, "o", color=col, ms=3.4 if is_hi else 2.6, zorder=5)
        ax.text(
            0.79,
            ly,
            f"{disp} ({rk:.2f})",
            ha="right",
            va="center",
            fontsize=7.0,
            fontweight="bold" if is_hi else "normal",
            color=col,
            clip_on=False,
        )

    for idx, (disp, rk, _) in enumerate(right_items):
        ly = top_label_y - idx * row_step
        is_hi = any(disp.startswith(p) for p in highlight_prefixes)
        col = PALETTE["blue"] if is_hi else "#374151"
        lw = 1.2 if is_hi else 0.75
        ax.plot([rk, rk, k + 0.15], [axis_y, ly, ly], color=col, lw=lw, zorder=2)
        ax.plot(rk, axis_y, "o", color=col, ms=3.4 if is_hi else 2.6, zorder=5)
        ax.text(
            k + 0.21,
            ly,
            f"({rk:.2f}) {disp}",
            ha="left",
            va="center",
            fontsize=7.0,
            fontweight="bold" if is_hi else "normal",
            color=col,
            clip_on=False,
        )


def _save_standalone_cd_figure(
    cd_obj: dict[str, Any],
    title: str,
    footer: str,
    out_path: Path,
    highlight_prefixes: tuple[str, ...] = ("DistLagFuse",),
    fig_height: float = 3.65,
) -> Path:
    """Save a spacious, full-width standalone Critical Difference PDF matching fig6a style."""
    fig, ax = plt.subplots(figsize=(11.2, fig_height))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.14)
    _draw_cd_panel(
        ax,
        cd_obj,
        title,
        highlight_prefixes=highlight_prefixes,
        spacious=True,
        full_width=True,
    )
    fig.text(
        0.5,
        0.02,
        footer,
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#4B5563",
        style="italic",
    )
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def build_fig3_cd_diagrams_split(master: dict[str, Any], out_dir: Path) -> list[Path]:
    uea_cl = master["studies"]["uea_clean"]["statistical_tests"]
    uea_bg = master["studies"]["uea_with_background"]["statistical_tests"]
    ucr = master["studies"]["ucr_representative"]["statistical_tests"]

    # Remove stale combined fig3_cd_diagrams.pdf if present
    stale_fig3 = out_dir / "fig3_cd_diagrams.pdf"
    if stale_fig3.exists():
        stale_fig3.unlink()

    specs = [
        (
            uea_cl["cd_unknown_k_ari_intersection_7m"],
            r"UEA Clean Critical Difference Diagram (7 unknown-$k$ methods, $\mathrm{ARI}_{\mathrm{strict}}$)",
            r"Clean background-free UEA multivariate panels (0% background). Lower average rank (left) is better; thick bars join Holm-tied methods ($\alpha=0.05$).",
            out_dir / "fig3a_cd_uea_clean.pdf",
            3.65,
        ),
        (
            uea_bg["cd_bg30"]["iaaft"]["ari_all_7methods_3seed_median"],
            r"UEA +30% IAAFT Surrogates Critical Difference Diagram (7 unknown-$k$ methods, $\mathrm{ARI}_{\mathrm{all}}$)",
            r"3-seed medians across Core-14 UEA panels with +30% unstructured phase-randomized IAAFT surrogates. Lower rank (left) is better; thick bars join Holm-tied methods ($\alpha=0.05$).",
            out_dir / "fig3b_cd_uea_iaaft.pdf",
            3.85,
        ),
        (
            uea_bg["cd_bg30"]["singletons"]["ari_all_7methods_3seed_median"],
            r"UEA +30% Singletons Critical Difference Diagram (7 unknown-$k$ methods, $\mathrm{ARI}_{\mathrm{all}}$)",
            r"3-seed medians across Core-14 UEA panels with +30% unique-class ($\leq$1/class) donor singletons. Lower rank (left) is better; thick bars join Holm-tied methods ($\alpha=0.05$).",
            out_dir / "fig3c_cd_uea_singletons.pdf",
            3.65,
        ),
        (
            ucr["cd_tests_intersection"]["iaaft_30_unknown_k"],
            r"UCR +30% IAAFT Surrogates Critical Difference Diagram (6 unknown-$k$ methods, $\mathrm{ARI}_{\mathrm{all}}$)",
            r"Univariate ($D=1$) UCR panels with +30% unstructured phase-randomized IAAFT surrogates. Lower rank (left) is better; thick bars join Holm-tied methods ($\alpha=0.05$).",
            out_dir / "fig3d_cd_ucr_iaaft.pdf",
            3.65,
        ),
    ]

    return [
        _save_standalone_cd_figure(cd_obj, ttl, footer, out_path, fig_height=fh)
        for cd_obj, ttl, footer, out_path, fh in specs
    ]


def build_fig7_ucr_cd_extra_split(master: dict[str, Any], out_dir: Path) -> list[Path]:
    ucr = master["studies"]["ucr_representative"]["statistical_tests"]

    # Remove stale combined fig7_ucr_cd_extra.pdf if present
    stale_fig7 = out_dir / "fig7_ucr_cd_extra.pdf"
    if stale_fig7.exists():
        stale_fig7.unlink()

    specs = [
        (
            ucr["cd_tests_intersection"]["clean_unknown_k"],
            r"UCR Clean Critical Difference Diagram (6 unknown-$k$ methods, $\mathrm{ARI}_{\mathrm{strict}}$)",
            r"Univariate ($D=1$) clean UCR panels (0% background, no ground-truth $k$). Lower rank (left) is better; thick bars join Holm-tied methods ($\alpha=0.05$).",
            out_dir / "fig7a_cd_ucr_clean.pdf",
            3.65,
        ),
        (
            ucr["cd_tests_intersection"]["ood_30_unknown_k"],
            r"UCR +30% OOD External Donors Critical Difference Diagram (6 unknown-$k$ methods, $\mathrm{ARI}_{\mathrm{all}}$)",
            r"Univariate ($D=1$) UCR panels with +30% coherent external-donor OOD series (z-matched). Lower rank (left) is better; thick bars join Holm-tied methods ($\alpha=0.05$).",
            out_dir / "fig7b_cd_ucr_ood.pdf",
            3.65,
        ),
    ]

    return [
        _save_standalone_cd_figure(cd_obj, ttl, footer, out_path, fig_height=fh)
        for cd_obj, ttl, footer, out_path, fh in specs
    ]


# ---------------------------------------------------------------------------
# FIGURE 4: Risk–Coverage Curves & Three-Valued Source Breakdown (Study 2.5)
# ---------------------------------------------------------------------------


def build_fig4_risk_coverage(master: dict[str, Any], out_dir: Path) -> Path:
    study = master["studies"]["risk_coverage_abstention"]
    curves = study["plot_series"]["risk_coverage_curves"]
    aurc_list = study["headline_tables"]["suite_aurc_summary"]
    src_list = study["headline_tables"]["source_decomposition_summary"]

    aurc_idx = {(r["suite"], r["method_id"]): r["aurc_ari_norm_median"] for r in aurc_list}

    method_styles = [
        ("distlagfuse", "DistLagFuse (conf)", PALETTE["blue"], "-o"),
        ("distlabellagfuse", "DistLabelLagFuse (reject)", PALETTE["vermilion"], "--s"),
        ("kmeans_znorm", "k-means (quantile)", PALETTE["gray"], ":^"),
        ("catch22_hdbscan", "catch22 + HDBSCAN (prob)", PALETTE["purple"], "-.D"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.85))
    fig.subplots_adjust(wspace=0.33, bottom=0.20)

    for pi, (suite, title) in enumerate([("synthetic", "(a) Synthetic + Random BG"), ("uea_bg", "(b) UEA + 30% OOD (External Donor)")]):
        ax = axes[pi]
        for mid, base_lbl, col, fmt in method_styles:
            pts = [
                (r["coverage_median"], r["ari_signal_assigned_median"])
                for r in curves
                if r["suite"] == suite
                and r["method_id"] == mid
                and is_valid_num(r.get("coverage_median"))
                and is_valid_num(r.get("ari_signal_assigned_median"))
            ]
            pts.sort(key=lambda t: t[0])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            aurc_val = aurc_idx.get((suite, mid))
            lbl = f"{base_lbl} (AURC={aurc_val:.3f})" if is_valid_num(aurc_val) else base_lbl
            ms = 5.4 if mid == "distlagfuse" else 4.5
            zord = 6 if mid == "distlagfuse" else 4
            ax.plot(xs, ys, fmt, color=col, lw=1.8, ms=ms, label=lbl, zorder=zord)

        ax.set_xlabel("Signal Coverage")
        ax.set_ylabel("Assigned Signal ARI (higher = lower risk)")
        ax.set_xlim(0.05, 1.05)
        ax.set_ylim(-0.04, 1.08)
        ax.grid(True, alpha=0.7)
        ax.set_title(title)
        ax.legend(loc="lower left" if pi == 0 else "upper left", fontsize=6.5, borderpad=0.35)

        # Clean, non-overlapping programmatic annotations explaining tight DistLagFuse cluster & reject=2.0 drop
        dlf_pts = [
            (r["coverage_median"], r["ari_signal_assigned_median"])
            for r in curves
            if r["suite"] == suite
            and r["method_id"] == "distlagfuse"
            and is_valid_num(r.get("coverage_median"))
            and is_valid_num(r.get("ari_signal_assigned_median"))
        ]
        if dlf_pts:
            n_conf = len(dlf_pts)
            cov_lo = min(p[0] for p in dlf_pts)
            cov_hi = max(p[0] for p in dlf_pts)
            ari_lo = min(p[1] for p in dlf_pts)
            ari_hi = max(p[1] for p in dlf_pts)
            cx = float(np.mean([p[0] for p in dlf_pts]))
            cy = float(np.mean([p[1] for p in dlf_pts]))
            if suite == "synthetic":
                ax.annotate(
                    f"All {n_conf} conf settings\n(cov {cov_lo:.3f}–{cov_hi:.2f}, ARI {ari_hi:.2f})",
                    xy=(cx - 0.015, cy - 0.004),
                    xytext=(0.48, 0.93),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    fontweight="semibold",
                    color=PALETTE["blue"],
                    bbox={"boxstyle": "round,pad=0.25", "fc": PALETTE["blue_tint"], "ec": PALETTE["blue"], "lw": 0.70},
                    arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.05, "connectionstyle": "arc3,rad=-0.06"},
                    zorder=7,
                )
            else:
                ax.annotate(
                    f"All {n_conf} conf settings\n(cov {cov_lo:.2f}–{cov_hi:.2f}, ARI {ari_lo:.2f}–{ari_hi:.2f})",
                    xy=(cx, cy - 0.022),
                    xytext=(0.73, 0.58),
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    fontweight="semibold",
                    color=PALETTE["blue"],
                    bbox={"boxstyle": "round,pad=0.25", "fc": PALETTE["blue_tint"], "ec": PALETTE["blue"], "lw": 0.70},
                    arrowprops={"arrowstyle": "->", "color": PALETTE["blue"], "lw": 1.05},
                    zorder=7,
                )

        if suite == "uea_bg":
            rej2 = [
                r
                for r in curves
                if r["suite"] == "uea_bg"
                and r["method_id"] == "distlabellagfuse"
                and is_valid_num(r.get("param_value"))
                and abs(float(r["param_value"]) - 2.0) < 1e-9
            ]
            if rej2:
                rx_pt = float(rej2[0]["coverage_median"])
                ry_pt = float(rej2[0]["ari_signal_assigned_median"])
                ax.annotate(
                    "reject = 2.0\n(2× cluster radius)",
                    xy=(rx_pt - 0.018, ry_pt + 0.008),
                    xytext=(0.48, 0.09),
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    fontweight="semibold",
                    color=PALETTE["vermilion"],
                    bbox={"boxstyle": "round,pad=0.25", "fc": PALETTE["red_tint"], "ec": PALETTE["vermilion"], "lw": 0.70},
                    arrowprops={"arrowstyle": "->", "color": PALETTE["vermilion"], "lw": 1.05, "connectionstyle": "arc3,rad=0.10"},
                    zorder=7,
                )

    # --- Panel (c): 3-valued (-1 vs -2) Source Decomposition (True BG Precision) ---
    ax = axes[2]
    src_idx = {(r["suite"], r["method_id"], r["source_code"]): r for r in src_list}
    codes = [
        ("distlagfuse", "N1", "N1 ($-1$)"),
        ("distlagfuse", "S1", "S1 ($-1$)"),
        ("distlagfuse", "N2", "N2 ($-2$)"),
        ("distlagfuse", "S3", "S3 ($-2$)"),
        ("distlabellagfuse", "C1", "C1 ($-1$)"),
        ("distlabellagfuse", "CX", "CX ($-2$)"),
    ]
    x = np.arange(len(codes))
    w = 0.36
    syn_prec = [src_idx[("synthetic", m, c)]["bg_precision"] for m, c, _ in codes]
    uea_prec = [src_idx[("uea_bg", m, c)]["bg_precision"] for m, c, _ in codes]

    bars1 = ax.bar(x - w / 2, syn_prec, width=w, color=PALETTE["blue"], alpha=0.90, label="Synthetic + Random BG")
    bars2 = ax.bar(x + w / 2, uea_prec, width=w, color=PALETTE["orange"], alpha=0.90, label="UEA + 30% OOD")

    for b in bars1:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 - 0.02, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.1, color=PALETTE["blue"])
    for b in bars2:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2 + 0.03, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.1, color="#9A5B00")

    ax.axvline(3.5, color=PALETTE["lightgray"], ls="--", lw=1.0)
    ax.text(1.5, 1.18, "DistLagFuse", ha="center", va="top", fontsize=7.0, color="#4B5563", fontweight="bold")
    ax.text(4.5, 1.18, "DistLabel", ha="center", va="top", fontsize=7.0, color="#4B5563", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in codes], fontsize=7.2, rotation=18, ha="right")
    ax.set_ylabel("True-Background Precision")
    ax.set_ylim(0, 1.24)
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_title("(c) Source Precision: $-1$ (BG) vs. $-2$ (Abstain)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=6.4, borderpad=0.3, columnspacing=0.8, handletextpad=0.4)

    out_path = out_dir / "fig4_risk_coverage.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# FIGURE 5: Stress Tests & Runtime Scaling + Approx ECDF Parity (Studies 2.2 & 2.6)
# ---------------------------------------------------------------------------


def build_fig5_stress_and_scaling(master: dict[str, Any], out_dir: Path) -> Path:
    stress = master["studies"]["stress_imbalance_and_shifts"]["headline_tables"]
    scal = master["studies"]["runtime_memory_and_approx_ecdf"]["headline_tables"]

    fig = plt.figure(figsize=(11.4, 7.0))
    gs = fig.add_gridspec(2, 6, hspace=0.52, wspace=0.74)
    ax_imb = fig.add_subplot(gs[0, 0:2])
    ax_sh = fig.add_subplot(gs[0, 2:4])
    ax_dis = fig.add_subplot(gs[0, 4:6])
    ax_rt = fig.add_subplot(gs[1, 0:3])
    ax_ec = fig.add_subplot(gs[1, 3:6])

    # --- (a) 20:1 Imbalance Recovery ---
    imb = stress["imbalance_recovery_summary"]
    imb_order = [
        ("distlagfuse_plscan_dist", "unknown_k", "DistLagFuse\n(dist)"),
        ("distlabellagfuse_plscan_dist", "unknown_k", "DistLabel\nLagFuse"),
        ("distlagfuse_plscan_size", "unknown_k", "DistLagFuse\n(size)"),
        ("kmeans_znorm", "oracle_k", "k-means\n(oracle)"),
        ("catch22_plscan", "unknown_k", "catch22\n+ PLSCAN"),
        ("kmeans_znorm", "unknown_k", "k-means\n(unk-k)"),
    ]
    imb_idx = {(r["method_id"], r["mode"]): r for r in imb}
    y = np.arange(len(imb_order))
    h = 0.36
    sm_vals = [imb_idx[(m, mo)]["small_f1_mean_median"] for m, mo, _ in imb_order]
    lg_vals = [imb_idx[(m, mo)]["large_f1_mean_median"] for m, mo, _ in imb_order]
    ax_imb.barh(y - h / 2, sm_vals, height=h, color=PALETTE["blue"], label="Minority F$_1$ (20:1)")
    ax_imb.barh(y + h / 2, lg_vals, height=h, color=PALETTE["skyblue"], alpha=0.85, label="Majority F$_1$")
    for yi, sv in enumerate(sm_vals):
        ax_imb.text(sv + 0.015, yi - h / 2, f"{sv:.2f}", va="center", ha="left", fontsize=6.4, color=PALETTE["blue"])
    ax_imb.set_yticks(y)
    ax_imb.set_yticklabels([lbl for _, _, lbl in imb_order], fontsize=6.8)
    ax_imb.invert_yaxis()
    ax_imb.set_xlim(0, 1.15)
    ax_imb.set_xlabel("Cluster $\\mathrm{F}_1$")
    ax_imb.grid(True, axis="x", alpha=0.7)
    ax_imb.set_title("(a) 20:1 Imbalance Recovery")
    ax_imb.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=6.4, borderpad=0.3, columnspacing=0.7)

    # --- (b) Non-Cyclic Shift J=0..20 (with BG, strictly unknown_k) ---
    sh_rows = [
        r
        for r in stress["noncyclic_shifts_summary"]
        if r["has_bg"] and r.get("mode", "unknown_k") == "unknown_k"
    ]
    sh_styles = [
        ("distlagfuse_stage2_auto", "DistLagFuse (auto)", PALETTE["blue"], "-o"),
        ("distlagfuseshift1_autotune", "DistLagFuseShift1", PALETTE["green"], "--^"),
        ("distlagfuse_stage2_nolag", "DistLagFuse (no-lag)", PALETTE["orange"], ":s"),
        ("kshape", "k-Shape", PALETTE["purple"], "-.D"),
        ("kmeans_znorm", "k-means (z-norm)", PALETTE["gray"], "-x"),
    ]
    for mid, lbl, col, fmt in sh_styles:
        pts = sorted([r for r in sh_rows if r["method_id"] == mid], key=lambda r: r["jitter"])
        ax_sh.plot([p["jitter"] for p in pts], [p["ari_all_median"] for p in pts], fmt, color=col, lw=1.65, ms=4.2, label=lbl)
    ax_sh.set_xlabel("Non-cyclic shift jitter $J$ (steps)")
    ax_sh.set_ylabel("$\\mathrm{ARI}_{\\mathrm{all}}$ (with BG)")
    ax_sh.set_ylim(-0.04, 1.06)
    ax_sh.grid(True, alpha=0.7)
    ax_sh.set_title("(b) Non-Cyclic Shift Robustness")
    ax_sh.legend(loc="lower left", fontsize=6.3, borderpad=0.3, labelspacing=0.22)

    # --- (c) Distractor Channel Degradation (D=16) ---
    dis_rows = [r for r in stress["distractor_curve_summary"] if int(r["D"]) == 16]
    dis_styles = [
        ("distlagfuse_plscan_dist", "DistLagFuse (dist)", PALETTE["blue"], "-o"),
        ("distlabellagfuse_plscan_dist", "DistLabelLagFuse", PALETTE["vermilion"], "--s"),
        ("snf_cluster", "SNF + PLSCAN", PALETTE["brown"], ":^"),
        ("catch22_plscan", "catch22 + PLSCAN", PALETTE["orange"], "-.D"),
    ]
    for mid, lbl, col, fmt in dis_styles:
        pts = sorted([r for r in dis_rows if r["method_id"] == mid], key=lambda r: r["useful_fraction"])
        ax_dis.plot([100 * p["useful_fraction"] for p in pts], [p["ari_all_median"] for p in pts], fmt, color=col, lw=1.65, ms=4.4, label=lbl)
    ax_dis.set_xlabel("Informative channels (% of $D=16$)")
    ax_dis.set_ylabel("$\\mathrm{ARI}_{\\mathrm{all}}$")
    ax_dis.set_xlim(5, 105)
    ax_dis.set_ylim(-0.04, 1.06)
    ax_dis.invert_xaxis()
    ax_dis.grid(True, alpha=0.7)
    ax_dis.set_title("(c) Distractor Degradation ($D=16$)")
    ax_dis.legend(loc="lower left", fontsize=6.4, borderpad=0.3, labelspacing=0.22)

    # --- (d) Runtime Scaling N=200..20,000 (log-log) ---
    n_grid = scal["n_grid"]
    base_cmp = scal["baseline_comparison"]
    kasba_ext = scal["kasba_extended_timeout"]
    exp_n = scal["exponents"]["n_time_exponent"]

    # DistFuse full N-grid (200..20,000)
    ax_rt.loglog(
        [r["n"] for r in n_grid],
        [r["wall_time_sec"] for r in n_grid],
        "-o",
        color=PALETTE["blue"],
        lw=2.0,
        ms=5.2,
        label=f"DistFuse ($\\propto N^{{{exp_n:.2f}}}$)",
        zorder=5,
    )
    # Baselines
    for mkey, lbl, col, fmt in [
        ("kshape", "k-Shape", PALETTE["purple"], "--D"),
        ("catch22_plscan", "catch22 + PLSCAN", PALETTE["orange"], "-.^"),
        ("kmeans_znorm", "k-means (z-norm)", PALETTE["gray"], ":v"),
    ]:
        pts = sorted([r for r in base_cmp if r["method"] == mkey and r["status"] == "ok"], key=lambda r: r["n"])
        ax_rt.loglog([p["n"] for p in pts], [p["wall_time_sec"] for p in pts], fmt, color=col, lw=1.5, ms=4.5, label=lbl)

    # KASBA: combine ok from baseline_comparison + extended timeout points
    kasba_ok = sorted([r for r in base_cmp if r["method"] == "kasba" and r["status"] == "ok"], key=lambda r: r["n"])
    kasba_all = kasba_ok + sorted(kasba_ext, key=lambda r: r["n"])
    ax_rt.loglog(
        [p["n"] for p in kasba_all],
        [p["wall_time_sec"] for p in kasba_all],
        "-s",
        color=PALETTE["indigo"],
        lw=1.6,
        ms=4.6,
        label="KASBA (ext. budget at $N\\geq 2$k)",
    )
    # Mark approx ECDF transition from exact_max_n in n_grid (N > 10,000)
    exact_max_n = int(n_grid[0]["exact_max_n"])
    ax_rt.axvline(exact_max_n, color=PALETTE["lightgray"], ls="--", lw=1.0)
    ax_rt.text(
        exact_max_n * 1.08,
        0.03,
        f"approx ECDF\n($N > {exact_max_n // 1000}$k)",
        fontsize=6.5,
        color="#6B7280",
        va="bottom",
    )

    ax_rt.set_xlabel("Panel size $N$ ($T=500, D=2$, 1 CPU thread)")
    ax_rt.set_ylabel("Wall time (s)")
    ax_rt.set_ylim(0.015, 1.2e5)
    ax_rt.grid(True, which="major", alpha=0.7)
    ax_rt.set_title("(d) Runtime Scaling vs. Baselines ($N = 200 \\dots 20\\mathrm{k}$)")
    ax_rt.legend(loc="upper left", fontsize=6.7, borderpad=0.35, ncol=2)

    # --- (e) Approximate vs Exact ECDF Fidelity & RAM Savings ---
    approx = sorted(scal["approx_ecdf_by_n"], key=lambda r: r["n"])
    ns = [int(r["n"]) for r in approx]
    x_e = np.arange(len(ns))
    w_e = 0.28
    ari_ex = [r["ari_all_exact_median"] for r in approx]
    ari_ap = [r["ari_all_approx_median"] for r in approx]
    ari_agree = [r["ari_exact_vs_approx_median"] for r in approx]
    ram_save = [r["ram_saving_mb_median"] for r in approx]
    max_diff = [r["matrix_abs_diff_max_median"] for r in approx]

    ax_ec.bar(x_e - w_e, ari_ex, width=w_e, color=PALETTE["blue"], label=r"Exact ECDF $\mathrm{ARI}_{\mathrm{all}}$")
    ax_ec.bar(x_e, ari_ap, width=w_e, color=PALETTE["skyblue"], label=r"Approx ECDF $\mathrm{ARI}_{\mathrm{all}}$")
    ax_ec.bar(x_e + w_e, ari_agree, width=w_e, color=PALETTE["green"], label=r"ARI(Exact, Approx)")

    for xi, (ag, md, rs) in enumerate(zip(ari_agree, max_diff, ram_save)):
        ax_ec.text(
            xi,
            1.02,
            f"$\\max|\\Delta D|={md:.4f}$\nRAM: {rs:+.0f} MB",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=PALETTE["darkgray"],
            bbox={"boxstyle": "round,pad=0.2", "fc": PALETTE["bg_tint"], "ec": PALETTE["lightgray"], "lw": 0.6},
        )

    ax_ec.set_xticks(x_e)
    ax_ec.set_xticklabels([f"$N={n:,}$" for n in ns], fontsize=8.0)
    ax_ec.set_ylabel("ARI / Agreement")
    ax_ec.set_ylim(0.88, 1.15)
    ax_ec.grid(True, axis="y", alpha=0.7)
    ax_ec.set_title("(e) Exact vs. Approximate ECDF Parity")
    ax_ec.legend(loc="upper center", bbox_to_anchor=(0.50, -0.18), ncol=3, fontsize=6.5, borderpad=0.3, columnspacing=0.8)

    out_path = out_dir / "fig5_stress_and_scaling.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# FIGURES 6a–6d: Holdout3 Verification (Study 4.1 — 4 separate full-width PDFs)
# ---------------------------------------------------------------------------


def build_fig6_holdout3_split(master: dict[str, Any], out_dir: Path, allow_missing: bool) -> list[Path]:
    study = master["studies"].get("holdout3_verification", {})
    if study.get("status") != "present":
        if not allow_missing:
            raise RuntimeError("holdout3_verification is missing from master_results.json.")
        return []

    st = study["statistical_tests"]
    out_paths: list[Path] = []

    # Remove stale combined fig6_holdout3.pdf if present
    stale_fig6 = out_dir / "fig6_holdout3.pdf"
    if stale_fig6.exists():
        stale_fig6.unlink()

    # --- Figure 6a: Synthetic holdout3 CD Diagram (N=165, 7 methods without 30/10, zero timeouts) ---
    fig, ax = plt.subplots(figsize=(11.2, 3.65))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.14)
    syn_cd = st["synthetic"]["cd_all_7methods_no3010"]
    _draw_cd_panel(
        ax,
        syn_cd,
        r"Synthetic holdout3 Critical Difference Diagram (7 methods, Primary ARI)",
        highlight_prefixes=("DistLagFuse (default: PLSCAN-dist)",),
        spacious=True,
        full_width=True,
    )
    fig.text(
        0.5,
        0.02,
        "Lower average rank (left) is better; thick bars join statistically tied methods (21-pair Wilcoxon–Holm, $\\alpha=0.05$).  "
        "[S1: ...] = controlled Stage-1 scale-selector ablations on the same fused matrix $\\bar{U}$.",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#4B5563",
        style="italic",
    )
    p6a = out_dir / "fig6a_holdout3_synth_cd.pdf"
    fig.savefig(p6a, format="pdf")
    plt.close(fig)
    out_paths.append(p6a)

    # --- Figure 6b: Paired min_ms Scaling Rescue on Locked holdout3 ---
    mms = st["synthetic"]["min_ms_audit"]
    metrics_b = [
        ("all_d_ge_2__background_f1", "Background F$_1$\n($\\uparrow$ higher = better)"),
        ("all_d_ge_2__ari_all", "Overall ARI$_{\\mathrm{all}}$\n($\\uparrow$ higher = better)"),
        ("all_d_ge_2__background_leak", "Background Leak\n($\\downarrow$ lower = better)"),
        ("d_ge_8__background_f1", "Background F$_1$\n($\\uparrow$ higher = better)"),
        ("d_ge_8__ari_all", "Overall ARI$_{\\mathrm{all}}$\n($\\uparrow$ higher = better)"),
        ("d_ge_8__background_leak", "Background Leak\n($\\downarrow$ lower = better)"),
    ]
    fig, ax_mms = plt.subplots(figsize=(11.0, 5.35))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.22)

    # Subtle shaded left/right half panels to visually separate D>=2 vs D>=8
    ax_mms.axvspan(-0.58, 2.50, facecolor="#F8FAFC", edgecolor="none", zorder=0)
    ax_mms.axvspan(2.50, 5.58, facecolor="#FFFBEB", edgecolor="none", zorder=0)
    ax_mms.axvline(2.50, color="#9CA3AF", ls="--", lw=1.35, zorder=2)

    xb = np.arange(len(metrics_b))
    wb = 0.35
    vals_frozen = [mms[k]["median_a"] for k, _ in metrics_b]
    vals_fixed = [mms[k]["median_b"] for k, _ in metrics_b]
    b1 = ax_mms.bar(
        xb - wb / 2,
        vals_frozen,
        width=wb,
        color=PALETTE["blue"],
        alpha=0.93,
        zorder=3,
        label=r"Default adaptive floor: $\mathrm{min\_ms} = \mathrm{round}(\log_2 \max(8, N))$",
    )
    b2 = ax_mms.bar(
        xb + wb / 2,
        vals_fixed,
        width=wb,
        color=PALETTE["vermilion"],
        alpha=0.86,
        zorder=3,
        label=r"Ablation fixed floor: $\mathrm{min\_ms} = 3$ (no high-$D$ protection)",
    )

    for bar1, bar2 in zip(b1, b2):
        v1, v2 = bar1.get_height(), bar2.get_height()
        ax_mms.text(
            bar1.get_x() + bar1.get_width() / 2,
            v1 + 0.018,
            f"{v1:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.9,
            color=PALETTE["blue"],
            fontweight="bold",
            zorder=4,
        )
        ax_mms.text(
            bar2.get_x() + bar2.get_width() / 2,
            v2 + 0.018,
            f"{v2:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.9,
            color=PALETTE["vermilion"],
            fontweight="semibold",
            zorder=4,
        )

    d2_bf = mms["all_d_ge_2__background_f1"]
    d8_bf = mms["d_ge_8__background_f1"]
    d8_lk = mms["d_ge_8__background_leak"]

    # Framed half headers (top of each zone)
    ax_mms.text(
        0.96,
        1.275,
        f"All Multi-Channel Panels ($D \\geq 2$, $n = {d2_bf['n_paired']}$)\n"
        f"{d2_bf['wins']}/{d2_bf['ties']}/{d2_bf['losses']} BG F$_1$ wins ({fmt_pval_plain(d2_bf['wilcoxon_p'])})",
        ha="center",
        va="top",
        fontsize=9.3,
        color=PALETTE["darkgray"],
        fontweight="bold",
        linespacing=1.22,
        bbox={"boxstyle": "round,pad=0.30", "fc": "white", "ec": "#CBD5E1", "lw": 0.9},
        zorder=5,
    )
    ax_mms.text(
        4.04,
        1.275,
        f"High-Dimensional Panels ($D \\geq 8$, $n = {d8_bf['n_paired']}$)\n"
        f"{d8_bf['wins']}/{d8_bf['ties']}/{d8_bf['losses']} wins on all metrics ({fmt_pval_plain(d8_bf['wilcoxon_p'])})",
        ha="center",
        va="top",
        fontsize=9.3,
        color="#92400E",
        fontweight="bold",
        linespacing=1.22,
        bbox={"boxstyle": "round,pad=0.30", "fc": "white", "ec": "#F59E0B", "lw": 0.95},
        zorder=5,
    )

    # Clean non-overlapping delta callout badges for the dramatic high-D rescue (computed programmatically)
    ratio_f1 = d8_bf["median_a"] / d8_bf["median_b"]
    delta_f1 = round(d8_bf["median_a"], 3) - round(d8_bf["median_b"], 3)
    delta_lk = round(d8_lk["median_a"], 3) - round(d8_lk["median_b"], 3)

    ax_mms.annotate(
        f"{ratio_f1:.1f}× higher BG F$_1$\n({delta_f1:+.3f})",
        xy=(3.0 - wb / 2, d8_bf["median_a"] + 0.068),
        xytext=(3.05, 0.96),
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.28", "fc": PALETTE["green_tint"], "ec": PALETTE["green"], "lw": 0.95},
        arrowprops={"arrowstyle": "->", "color": PALETTE["green"], "lw": 1.25},
        zorder=6,
    )
    ax_mms.annotate(
        f"BG Leak nearly halved\n({delta_lk:+.3f})",
        xy=(5.0 - wb / 2, d8_lk["median_a"] + 0.068),
        xytext=(4.95, 0.98),
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#065F46",
        bbox={"boxstyle": "round,pad=0.28", "fc": PALETTE["green_tint"], "ec": PALETTE["green"], "lw": 0.95},
        arrowprops={"arrowstyle": "->", "color": PALETTE["green"], "lw": 1.25, "connectionstyle": "arc3,rad=-0.16"},
        zorder=6,
    )

    ax_mms.set_xlim(-0.58, 5.58)
    ax_mms.set_xticks(xb)
    ax_mms.set_xticklabels([lbl for _, lbl in metrics_b], fontsize=8.8)
    ax_mms.tick_params(axis="y", labelsize=9.2)
    ax_mms.set_ylabel("Median score / rate", fontsize=9.8)
    ax_mms.set_ylim(0.0, 1.32)
    ax_mms.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_mms.grid(True, axis="y", alpha=0.65, zorder=1)

    fig.suptitle(
        "Preventing High-D Background Collapse on Unseen holdout3",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["darkgray"],
        x=0.53,
        y=0.965,
    )
    fig.text(
        0.53,
        0.895,
        "Effect of Adaptive Per-Channel Neighborhood Floor (min_ms) in the LR Background Rule",
        ha="center",
        va="center",
        fontsize=9.9,
        color="#4B5563",
    )
    ax_mms.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.17),
        ncol=2,
        fontsize=9.1,
        borderpad=0.5,
        columnspacing=1.4,
    )
    p6b = out_dir / "fig6b_holdout3_minms.pdf"
    fig.savefig(p6b, format="pdf")
    plt.close(fig)
    out_paths.append(p6b)

    # --- Figure 6c: UEA_HOLDOUT3 +30% BG Pooled CD Diagram (10 fast methods, 3-seed med, N=18) ---
    fig, ax = plt.subplots(figsize=(11.2, 4.15))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.13)
    uea_cd3 = st["uea"]["bg30_pooled"]["cd_3seed_median_ari_all"]["all_penalize"]
    _draw_cd_panel(
        ax,
        uea_cd3,
        r"UEA_HOLDOUT3 +30% Background Critical Difference Diagram (10 methods, $\mathrm{ARI}_{\mathrm{all}}$)",
        highlight_prefixes=("DistLagFuse (default+LR)",),
        spacious=True,
        full_width=True,
    )
    fig.text(
        0.5,
        0.02,
        "3-seed medians across 6 unseen multivariate datasets $\\times$ 3 background regimes (OOD, IAAFT, Singletons; N=18). Lower rank (left) is better; "
        "[S1: ...] = Stage-1 scale-selector ablations on $\\bar{U}$.",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#4B5563",
        style="italic",
    )
    p6c = out_dir / "fig6c_holdout3_uea_cd.pdf"
    fig.savefig(p6c, format="pdf")
    plt.close(fig)
    out_paths.append(p6c)

    # --- Figure 6d: Real holdout3: UEA (D>=2) vs Combined 12 Real vs UCR (D=1, honest boundary) ---
    ucr_r = st["ucr"]["bg30_pooled"]["cd_seed901_ari_all"]["all_penalize"]["avg_ranks"]
    cb_r = st["combined_real"]["bg30_pooled_seed901_36_instances"]["cd_ari_all"]["all_penalize"]["avg_ranks"]
    shared_9 = list(cb_r.keys())
    uea_per_ds = study["plot_series"]["uea_bg30_per_dataset"]
    uea_rank_rows: list[list[float]] = []
    for bgt in ("ood", "iaaft", "singletons"):
        dmap = uea_per_ds[bgt]["per_dataset_seed901_ari_all"]
        for _, mvals in sorted(dmap.items()):
            vals_row = [float("-inf") if mvals.get(m) is None else float(mvals[m]) for m in shared_9]
            order = np.argsort([-v for v in vals_row])
            rks = np.empty(len(shared_9), dtype=np.float64)
            i_cur = 0
            while i_cur < len(shared_9):
                j_cur = i_cur
                while j_cur + 1 < len(shared_9) and vals_row[order[j_cur + 1]] == vals_row[order[i_cur]]:
                    j_cur += 1
                avg_rk = 0.5 * (i_cur + j_cur) + 1.0
                for k_idx in range(i_cur, j_cur + 1):
                    rks[order[k_idx]] = avg_rk
                i_cur = j_cur + 1
            uea_rank_rows.append(rks.tolist())
    uea_r_9 = {m: float(np.mean([row[idx] for row in uea_rank_rows])) for idx, m in enumerate(shared_9)}

    real_m = sorted(shared_9, key=lambda m: cb_r[m])
    fig, ax_real = plt.subplots(figsize=(10.8, 5.85))
    fig.subplots_adjust(left=0.27, right=0.96, top=0.84, bottom=0.19)
    yd = np.arange(len(real_m), dtype=float)

    # Subtle row shading with soft blue accent on the top-ranked frozen default
    for yi_idx, m in enumerate(real_m):
        if m == "DistLagFuse (PLSCAN dist+LR)":
            ax_real.axhspan(yi_idx - 0.46, yi_idx + 0.46, facecolor=PALETTE["blue_tint"], edgecolor="none", alpha=0.72, zorder=0)
        elif yi_idx % 2 == 1:
            ax_real.axhspan(yi_idx - 0.46, yi_idx + 0.46, facecolor="#F8FAFC", edgecolor="none", zorder=0)

    # Draw horizontal dumbbell segments + markers + guaranteed non-overlapping labels
    for yi_idx, m in enumerate(real_m):
        u_val = float(uea_r_9[m])
        c_val = float(cb_r[m])
        r_val = float(ucr_r[m])
        is_default = (m == "DistLagFuse (PLSCAN dist+LR)")

        lo_val = min(u_val, r_val)
        hi_val = max(u_val, r_val)
        seg_col = "#475569" if is_default else "#94A3B8"
        seg_lw = 3.0 if is_default else 2.3
        ax_real.plot([lo_val, hi_val], [yi_idx, yi_idx], color=seg_col, lw=seg_lw, alpha=0.82, solid_capstyle="round", zorder=3)

        # Markers: UEA = blue circle, Combined = green diamond, UCR = amber square
        ax_real.scatter(
            [u_val],
            [yi_idx],
            s=84 if is_default else 68,
            marker="o",
            color=PALETTE["blue"],
            edgecolors="white",
            linewidths=1.0,
            zorder=5,
        )
        ax_real.scatter(
            [r_val],
            [yi_idx],
            s=76 if is_default else 62,
            marker="s",
            color=PALETTE["orange"],
            edgecolors="white",
            linewidths=1.0,
            zorder=5,
        )
        ax_real.scatter(
            [c_val],
            [yi_idx],
            s=74 if is_default else 60,
            marker="D",
            color=PALETTE["green"],
            edgecolors="white",
            linewidths=1.0,
            zorder=6,
        )

        # Leftmost endpoint label to the left; rightmost endpoint label to the right;
        # Combined (exact midpoint) centered above the green diamond -> zero collisions!
        if u_val <= r_val:
            ax_real.text(u_val - 0.14, yi_idx, f"{u_val:.2f}", va="center", ha="right", fontsize=8.4, color=PALETTE["blue"], fontweight="bold" if is_default else "semibold", zorder=7)
            ax_real.text(r_val + 0.14, yi_idx, f"{r_val:.2f}", va="center", ha="left", fontsize=8.4, color="#9A5B00", fontweight="semibold", zorder=7)
        else:
            ax_real.text(r_val - 0.14, yi_idx, f"{r_val:.2f}", va="center", ha="right", fontsize=8.4, color="#9A5B00", fontweight="semibold", zorder=7)
            ax_real.text(u_val + 0.14, yi_idx, f"{u_val:.2f}", va="center", ha="left", fontsize=8.4, color=PALETTE["blue"], fontweight="semibold", zorder=7)

        ax_real.text(
            c_val,
            yi_idx - 0.22,
            f"{c_val:.2f}",
            va="bottom",
            ha="center",
            fontsize=8.2,
            color="#006B4F",
            fontweight="bold",
            zorder=7,
        )

    ax_real.set_yticks(yd)
    disp_m = [PLAIN_METHOD_DISPLAY.get(m, m) for m in real_m]
    ax_real.set_yticklabels(disp_m, fontsize=9.4)
    for tick_lbl in ax_real.get_yticklabels():
        if tick_lbl.get_text() == "DistLagFuse (default+LR)":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(PALETTE["blue"])
    ax_real.set_ylim(-0.72, len(real_m) - 0.42)
    ax_real.invert_yaxis()
    ax_real.set_xlim(1.0, 8.15)
    ax_real.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    ax_real.tick_params(axis="x", labelsize=9.3)
    ax_real.set_xlabel("Average Friedman Rank across 9 Shared Methods (1..9 scale; further left = better)", fontsize=9.6)
    ax_real.grid(True, axis="x", alpha=0.65, zorder=1)

    # Unmistakable directional header matching CD diagram convention
    ax_real.text(
        1.05,
        -0.86,
        r"$\leftarrow$ Better average rank (1 = best)",
        ha="left",
        va="bottom",
        fontsize=9.1,
        fontweight="bold",
        color=PALETTE["blue"],
        clip_on=False,
    )
    ax_real.text(
        8.10,
        -0.86,
        r"Worse average rank $\rightarrow$",
        ha="right",
        va="bottom",
        fontsize=8.8,
        color="#64748B",
        clip_on=False,
    )

    fig.suptitle(
        "Unseen Real holdout3 Ranks: UEA ($D\\geq 2$) vs. Combined 12 Real vs. UCR ($D=1$)",
        fontsize=11.4,
        fontweight="bold",
        color=PALETTE["darkgray"],
        x=0.615,
        y=0.965,
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["blue"], markeredgecolor="white", markersize=8.5, label="UEA_HOLDOUT3 ($D\\geq 2$, 18 pairs)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["green"], markeredgecolor="white", markersize=7.8, label="Combined 12 Real (36 pairs)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PALETTE["orange"], markeredgecolor="white", markersize=8.0, label="UCR_HOLDOUT3 ($D=1$, 18 pairs; boundary)"),
    ]
    ax_real.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        ncol=3,
        fontsize=8.6,
        borderpad=0.5,
        columnspacing=1.1,
        handletextpad=0.4,
    )
    fig.text(
        0.60,
        0.012,
        "Horizontal dumbbell spans each method's UEA ($D\\geq 2$) $\\leftrightarrow$ UCR ($D=1$) rank shift.  "
        "[S1: ...] = controlled Stage-1 scale-selector ablations on $\\bar{U}$.",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#4B5563",
        style="italic",
    )
    p6d = out_dir / "fig6d_holdout3_real_ranks.pdf"
    fig.savefig(p6d, format="pdf")
    plt.close(fig)
    out_paths.append(p6d)

    return out_paths


# ---------------------------------------------------------------------------
# Integrity checks on generated LaTeX tables and PDFs
# ---------------------------------------------------------------------------


def verify_generated_outputs(tables: list[Path], figures: list[Path]) -> list[str]:
    errors: list[str] = []
    bad_tokens = re.compile(r"\b(nan|NaN|None|inf|-inf|Infinity)\b")
    for p in tables:
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty table: {p}")
            continue
        txt = p.read_text(encoding="utf-8")
        # Ignore comment lines and intentional \texttt{...} parameter names (e.g. max_lag=None)
        non_comment = "\n".join(line for line in txt.splitlines() if not line.lstrip().startswith("%"))
        non_tt = re.sub(r"\\texttt\{[^}]*\}", "", non_comment)
        m = bad_tokens.search(non_tt)
        if m:
            errors.append(f"Invalid token {m.group(0)!r} in {p.name}")
        if non_comment.strip():
            for env in ("table", "tabular"):
                nb = non_comment.count(f"\\begin{{{env}}}")
                ne = non_comment.count(f"\\end{{{env}}}")
                if nb != ne or nb == 0:
                    errors.append(f"Unbalanced {env} environment in {p.name}: begin={nb}, end={ne}")
            # Check unescaped underscores outside math mode ($...$) and \label{...} / \texttt{...}
            stripped = re.sub(r"\$[^$]*\$", "", non_comment)
            stripped = re.sub(r"\\(label|texttt|ref|cite)\{[^}]*\}", "", stripped)
            if re.search(r"(?<!\\)_", stripped):
                errors.append(f"Unescaped underscore outside math mode in {p.name}")

    for p in figures:
        if not p.exists() or p.stat().st_size < 1024:
            errors.append(f"Missing or suspiciously small PDF: {p}")
        else:
            head = p.read_bytes()[:5]
            if head != b"%PDF-":
                errors.append(f"Not a valid PDF header in {p.name}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build all LaTeX tables and vector PDF figures from paper/data/master_results.json."
    )
    parser.add_argument("--master", type=Path, default=DEFAULT_MASTER)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument(
        "--allow-missing-holdout3",
        action="store_true",
        help="Allow holdout3_verification to be pending (11/12 preliminary mode).",
    )
    args = parser.parse_args()

    master = json.loads(args.master.read_text(encoding="utf-8"))
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    setup_matplotlib()

    tables: list[Path] = [
        build_tab_synthetic_v04(master, args.tables_dir),
        build_tab_autocal_selectors(master, args.tables_dir),
        build_tab_ablations(master, args.tables_dir),
        build_tab_uea_clean(master, args.tables_dir),
        build_tab_uea_bg(master, args.tables_dir),
        build_tab_ucr(master, args.tables_dir),
        build_tab_real_panels(master, args.tables_dir),
        build_tab_scalability(master, args.tables_dir),
    ]
    h3_tab = build_tab_holdout3(master, args.tables_dir, allow_missing=args.allow_missing_holdout3)
    if h3_tab is not None:
        tables.append(h3_tab)

    figures: list[Path] = [
        build_fig1_pipeline(args.figures_dir),
        build_fig2_high_d_collapse(master, args.figures_dir),
    ]
    figures.extend(build_fig3_cd_diagrams_split(master, args.figures_dir))
    figures.extend(
        [
            build_fig4_risk_coverage(master, args.figures_dir),
            build_fig5_stress_and_scaling(master, args.figures_dir),
        ]
    )
    h3_figs = build_fig6_holdout3_split(master, args.figures_dir, allow_missing=args.allow_missing_holdout3)
    figures.extend(h3_figs)
    figures.extend(build_fig7_ucr_cd_extra_split(master, args.figures_dir))

    errors = verify_generated_outputs(tables, figures)
    print(f"Master mode : {master['audit_summary']['mode']}")
    print(f"Tables built: {len(tables)} -> {[p.name for p in tables]}")
    print(f"Figures built: {len(figures)} -> {[p.name for p in figures]}")
    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("OK: All tables and vector PDF figures generated and verified with 0 errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
