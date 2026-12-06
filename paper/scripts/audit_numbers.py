#!/usr/bin/env python3
"""Reproducibility audit and canonical master_results.json builder for DistFuse arXiv v1.

Read-only auditor across all 12 benchmark & experiment studies (5 in benchmarks/,
7 in experiments/). Validates:
  1. Experiment layout compliance via `.agents/skills/experiment-layout/scripts/validate_experiments.py`
  2. Notebook execution integrity (`demo.ipynb`): all non-empty code cells executed,
     0 tracebacks/errors, single-threaded BLAS/OMP/MKL/Numba env pinning, and
     0 hardcoded absolute user-home paths in code/markdown/stdout cells
  3. Strict `holdout3` anti-leakage across all 11 Phase 2 & Phase 3 studies (and
     strict `holdout3` provenance on study 12 `holdout3_verification`)
  4. Schema integrity, zero unexpected NaNs, symmetric timeout policy (`<= 7200.0s`
     for Phase 3 benchmarks & Phase 4), and exact JSON/CSV consistency
  5. Builds canonical `paper/data/master_results.json` directly from source
     `results/*.json|csv` with SHA-256 provenance hashes, headline tables,
     statistical tests, and plot series for downstream figure/table generation.

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \\
        .venv/bin/python paper/scripts/audit_numbers.py [--allow-missing-holdout3]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Pin thread counts before importing numpy/scipy/pandas
for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.common.stats import friedman_wilcoxon_holm  # noqa: E402

# Frozen holdout3 sets from benchmarks/PROTOCOL.md (v1.0-freeze)
HOLDOUT3_UEA = {
    "Epilepsy",
    "ERing",
    "LSST",
    "HandMovementDirection",
    "FingerMovements",
    "Heartbeat",
}
HOLDOUT3_UCR = {
    "MedicalImages",
    "ChlorineConcentration",
    "Ham",
    "Fish",
    "Earthquakes",
    "Haptics",
}
HOLDOUT3_DONORS_UEA = {
    "Blink",
    "MotionSenseHAR",
    "MindReading",
    "CounterMovementJump",
    "EyesOpenShut",
}
HOLDOUT3_DONORS_UCR = {
    "BeetleFly",
    "BirdChicken",
    "Car",
    "Coffee",
    "DiatomSizeReduction",
    "ECG200",
    "ECGFiveDays",
    "Herring",
    "Meat",
    "ShapeletSim",
    "ToeSegmentation1",
    "TwoLeadECG",
    "UMD",
    "SmoothSubspace",
    "Computers",
    "HouseTwenty",
    "Wine",
    "ToeSegmentation2",
    "Chinatown",
    "ItalyPowerDemand",
}
HOLDOUT3_ALL_DATASETS = (
    HOLDOUT3_UEA | HOLDOUT3_UCR | HOLDOUT3_DONORS_UEA | HOLDOUT3_DONORS_UCR
)
HOLDOUT3_SEEDS = {
    202699001,
    202699002,
    202699003,
    202699004,
    202699005,
    901,
    902,
    903,
    904,
}

HOME_PATH_RE = re.compile(
    r"(/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|C:\\\\Users\\\\|C:\\Users\\)"
)
REQUIRED_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)

PROTOCOL_CSV_COLUMNS = [
    "benchmark_id",
    "split",
    "dataset_id",
    "n_sig",
    "n_bg_actual",
    "n_total",
    "length",
    "n_channels",
    "n_classes_true",
    "bg_type",
    "bg_fraction_target",
    "bg_fraction_actual",
    "scale_stress",
    "seed",
    "method_id",
    "mode",
    "noise_mode",
    "status",
    "ari_all",
    "ari_strict",
    "ari_signal",
    "pair_f1",
    "coverage",
    "background_f1",
    "background_leak",
    "abstain_share",
    "n_clusters",
    "outlier_f_star",
    "runtime_sec",
    "peak_ram_mb",
]


@dataclass(frozen=True)
class StudySpec:
    study_id: str
    rel_path: str
    phase: str
    expected_split: str  # "dev", "public", "mixed", "holdout3"
    schema_type: str  # "protocol" or "custom"
    enforce_7200_cap: bool = False
    allow_null_peak_ram: bool = False


STUDY_SPECS: tuple[StudySpec, ...] = (
    # 5 benchmarks
    StudySpec("synthetic_v04_core", "benchmarks/synthetic_v04_core", "2.1", "dev", "protocol"),
    StudySpec("uea_clean", "benchmarks/uea_clean", "3.1", "public", "protocol", enforce_7200_cap=True),
    StudySpec("uea_with_background", "benchmarks/uea_with_background", "3.2", "public", "protocol", enforce_7200_cap=True),
    StudySpec("ucr_representative", "benchmarks/ucr_representative", "3.3", "public", "protocol", enforce_7200_cap=True),
    StudySpec("real_panels", "benchmarks/real_panels", "3.5", "public", "protocol", enforce_7200_cap=True),
    # 7 experiments
    StudySpec(
        "plscan_vs_dbcv_disco",
        "experiments/autocalibration/plscan_vs_dbcv_disco",
        "2.3",
        "dev",
        "protocol",
        allow_null_peak_ram=True,
    ),
    StudySpec(
        "component_and_fusion_ablation",
        "experiments/ablations/component_and_fusion_ablation",
        "2.4",
        "mixed",
        "protocol",
    ),
    StudySpec(
        "risk_coverage_abstention",
        "experiments/ablations/risk_coverage_abstention",
        "2.5",
        "mixed",
        "custom",
    ),
    StudySpec(
        "stress_imbalance_and_shifts",
        "experiments/mechanisms/stress_imbalance_and_shifts",
        "2.2",
        "dev",
        "protocol",
    ),
    StudySpec(
        "high_d_background_collapse_real",
        "experiments/mechanisms/high_d_background_collapse_real",
        "3.4",
        "mixed",
        "protocol",
    ),
    StudySpec(
        "runtime_memory_and_approx_ecdf",
        "experiments/scalability/runtime_memory_and_approx_ecdf",
        "2.6",
        "dev",
        "custom",
    ),
    StudySpec(
        "holdout3_verification",
        "experiments/autocalibration/holdout3_verification",
        "4.1",
        "holdout3",
        "protocol",
        enforce_7200_cap=True,
    ),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with None for strict JSON."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Series):
        return sanitize_json(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return sanitize_json(obj.to_dict(orient="records"))
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    raise TypeError(f"Unsupported type for strict JSON serialization: {type(obj).__name__}")


def med_iqr(series: pd.Series) -> tuple[float | None, float | None]:
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return None, None
    q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
    return float(q50), float(q75 - q25)


def run_git(args: list[str]) -> str | None:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


def get_repo_provenance() -> dict[str, Any]:
    import distfuse
    import sklearn

    return {
        "git_commit_full": run_git(["rev-parse", "HEAD"]),
        "git_commit_short": run_git(["rev-parse", "--short", "HEAD"]),
        "git_tags_at_head": [
            t for t in (run_git(["tag", "--points-at", "HEAD"]) or "").splitlines() if t
        ],
        "git_describe": run_git(["describe", "--tags", "--always"]),
        "distfuse_version": getattr(distfuse, "__version__", "unknown"),
        "protocol_version": "1.0-freeze",
        "python_version": platform.python_version(),
        "scikit_learn_version": getattr(sklearn, "__version__", "unknown"),
        "hardware_policy": {
            "workstation_cpu": "AMD Ryzen 7 7700 (8 physical cores / 16 SMT threads)",
            "workstation_ram": "30 GiB RAM (+ 59 GiB swap)",
            "gpu_used_in_phases_1_to_4": False,
            "inner_blas_omp_mkl_numba_threads": 1,
            "pass1_timeout_sec": 600.0,
            "pass2_symmetric_timeout_cap_sec": 7200.0,
        },
    }


def run_layout_validators(allow_missing_holdout3: bool) -> tuple[dict[str, str], list[str]]:
    validator = (
        REPO_ROOT
        / ".agents"
        / "skills"
        / "experiment-layout"
        / "scripts"
        / "validate_experiments.py"
    )
    targets: list[tuple[str, list[str]]] = [
        ("benchmarks", ["benchmarks"]),
        ("experiments/ablations", ["experiments/ablations"]),
        ("experiments/mechanisms", ["experiments/mechanisms"]),
        ("experiments/scalability", ["experiments/scalability"]),
    ]
    if allow_missing_holdout3:
        # Validate only plscan_vs_dbcv_disco so we never read or touch holdout3_verification mid-run.
        targets.append(
            (
                "experiments/autocalibration/plscan_vs_dbcv_disco",
                ["experiments/autocalibration/plscan_vs_dbcv_disco", "--single"],
            )
        )
    else:
        targets.append(("experiments/autocalibration", ["experiments/autocalibration"]))

    results: dict[str, str] = {}
    errors: list[str] = []
    for label, cli_args in targets:
        proc = subprocess.run(
            [sys.executable, str(validator), *cli_args],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode == 0:
            results[label] = "OK"
        else:
            results[label] = f"FAIL (exit={proc.returncode})"
            errors.append(f"[layout:{label}] {out}")
    return results, errors


def audit_notebook(
    study_id: str,
    nb_path: Path,
    strict_stderr_paths: bool = False,
) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    warnings: list[dict[str, Any]] = []
    if not nb_path.exists():
        errors.append(f"[{study_id}] Missing demo.ipynb at {nb_path.relative_to(REPO_ROOT)}")
        return {"exists": False}, errors, warnings

    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"[{study_id}] Invalid JSON in demo.ipynb: {exc}")
        return {"exists": True, "valid_json": False}, errors, warnings

    cells = nb.get("cells", [])
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    non_empty_code = [c for c in code_cells if "".join(c.get("source", [])).strip()]
    unexecuted = [
        idx
        for idx, c in enumerate(code_cells)
        if "".join(c.get("source", [])).strip() and c.get("execution_count") is None
    ]
    total_outputs = sum(len(c.get("outputs", [])) for c in code_cells)

    nb_errors: list[dict[str, Any]] = []
    source_home_paths: list[dict[str, Any]] = []
    stdout_home_paths: list[dict[str, Any]] = []
    stderr_warning_paths: list[dict[str, Any]] = []

    all_code_src = "\n".join("".join(c.get("source", [])) for c in code_cells)
    first_code_src = "".join(non_empty_code[0].get("source", [])) if non_empty_code else ""
    missing_env_any = [v for v in REQUIRED_ENV_VARS if v not in all_code_src]
    missing_env_first = [v for v in REQUIRED_ENV_VARS if v not in first_code_src]

    for ci, cell in enumerate(cells):
        src = "".join(cell.get("source", []))
        if HOME_PATH_RE.search(src):
            source_home_paths.append(
                {
                    "cell_index": ci,
                    "cell_type": cell.get("cell_type"),
                    "matches": sorted(set(HOME_PATH_RE.findall(src))),
                }
            )
        for oi, out in enumerate(cell.get("outputs", [])):
            otype = out.get("output_type")
            if otype == "error":
                nb_errors.append(
                    {
                        "cell_index": ci,
                        "output_index": oi,
                        "ename": out.get("ename"),
                        "evalue": str(out.get("evalue", ""))[:200],
                    }
                )
            txt = ""
            if "text" in out:
                txt = "".join(out["text"])
            elif "data" in out and isinstance(out["data"], dict):
                for dv in out["data"].values():
                    if isinstance(dv, list):
                        txt += "".join(str(x) for x in dv)
                    elif isinstance(dv, str):
                        txt += dv
            if "Traceback (most recent call last)" in txt:
                nb_errors.append(
                    {
                        "cell_index": ci,
                        "output_index": oi,
                        "ename": "TracebackInStream",
                        "evalue": txt[:200],
                    }
                )
            if HOME_PATH_RE.search(txt):
                is_stderr_warn = (
                    otype == "stream"
                    and out.get("name") == "stderr"
                    and ("Warning:" in txt or "UserWarning" in txt or "FutureWarning" in txt)
                )
                entry = {
                    "cell_index": ci,
                    "output_index": oi,
                    "stream": out.get("name", otype),
                    "matches": sorted(set(HOME_PATH_RE.findall(txt))),
                    "snippet": txt.strip()[:180],
                }
                if is_stderr_warn:
                    stderr_warning_paths.append(entry)
                else:
                    stdout_home_paths.append(entry)

    if len(non_empty_code) == 0:
        errors.append(f"[{study_id}] demo.ipynb has 0 non-empty code cells")
    if unexecuted:
        errors.append(f"[{study_id}] demo.ipynb has unexecuted code cells: {unexecuted}")
    if total_outputs == 0:
        errors.append(f"[{study_id}] demo.ipynb has 0 saved cell outputs")
    if nb_errors:
        errors.append(f"[{study_id}] demo.ipynb has {len(nb_errors)} error/traceback outputs: {nb_errors}")
    if missing_env_any:
        errors.append(f"[{study_id}] demo.ipynb missing single-thread env vars: {missing_env_any}")
    elif missing_env_first:
        warnings.append(
            {
                "study_id": study_id,
                "kind": "env_pin_not_in_first_code_cell",
                "file": str(nb_path.relative_to(REPO_ROOT)),
                "missing_in_first_cell": missing_env_first,
            }
        )
    if source_home_paths:
        errors.append(
            f"[{study_id}] demo.ipynb contains hardcoded user-home paths in source cells: {source_home_paths}"
        )
    if stdout_home_paths:
        errors.append(
            f"[{study_id}] demo.ipynb contains user-home paths in non-warning outputs: {stdout_home_paths}"
        )
    if stderr_warning_paths:
        if strict_stderr_paths:
            errors.append(
                f"[{study_id}] demo.ipynb stderr warning contains user-home path: {stderr_warning_paths}"
            )
        else:
            warnings.append(
                {
                    "study_id": study_id,
                    "kind": "stderr_library_warning_venv_path",
                    "file": str(nb_path.relative_to(REPO_ROOT)),
                    "details": stderr_warning_paths,
                    "note": "No hardcoded paths in code/markdown cells; path emitted by Python warning formatter from .venv site-packages.",
                }
            )

    summary = {
        "exists": True,
        "valid_json": True,
        "code_cells": len(non_empty_code),
        "executed_code_cells": len(non_empty_code) - len(unexecuted),
        "total_outputs": total_outputs,
        "n_errors": len(nb_errors),
        "single_thread_pinned": len(missing_env_any) == 0,
        "single_thread_in_first_code_cell": len(missing_env_first) == 0,
        "source_home_paths": len(source_home_paths),
        "stdout_home_paths": len(stdout_home_paths),
        "stderr_warning_paths": len(stderr_warning_paths),
    }
    return summary, errors, warnings


def check_holdout3_leakage_df(
    study_id: str,
    file_label: str,
    df: pd.DataFrame,
    is_holdout3_study: bool,
) -> list[str]:
    errors: list[str] = []
    if is_holdout3_study:
        if "split" in df.columns:
            bad_splits = sorted(set(df["split"].dropna().astype(str)) - {"holdout3"})
            if bad_splits:
                errors.append(f"[{study_id}:{file_label}] non-holdout3 splits in holdout3 study: {bad_splits}")
        if "dataset_id" in df.columns:
            ds_vals = set(df["dataset_id"].dropna().astype(str))
            allowed_real = HOLDOUT3_UEA | HOLDOUT3_UCR
            bad_real = sorted(d for d in ds_vals if not d.startswith("synth/") and d not in allowed_real)
            if bad_real:
                errors.append(f"[{study_id}:{file_label}] unexpected non-holdout3 real datasets: {bad_real}")
        if "dataset_id" in df.columns and "seed" in df.columns:
            synth_rows = df[df["dataset_id"].astype(str).str.startswith("synth/")]
            real_rows = df[~df["dataset_id"].astype(str).str.startswith("synth/")]
            synth_seeds = set(int(x) for x in pd.to_numeric(synth_rows["seed"], errors="coerce").dropna())
            real_seeds = set(int(x) for x in pd.to_numeric(real_rows["seed"], errors="coerce").dropna())
            bad_synth_seeds = sorted(synth_seeds - {202699001, 202699002, 202699003, 202699004, 202699005})
            bad_real_seeds = sorted(real_seeds - {0, 901, 902, 903, 904})
            if bad_synth_seeds:
                errors.append(f"[{study_id}:{file_label}] unexpected non-holdout3 synth seeds: {bad_synth_seeds}")
            if bad_real_seeds:
                errors.append(f"[{study_id}:{file_label}] unexpected non-holdout3 real seeds: {bad_real_seeds}")
        return errors

    if "split" in df.columns and (df["split"] == "holdout3").any():
        errors.append(f"[{study_id}:{file_label}] HOLDOUT3 LEAK: split=='holdout3' present")
    if "dataset_id" in df.columns:
        ds_vals = set(df["dataset_id"].dropna().astype(str))
        exact_leaks = sorted(ds_vals & HOLDOUT3_ALL_DATASETS)
        if exact_leaks:
            errors.append(f"[{study_id}:{file_label}] HOLDOUT3 LEAK: datasets {exact_leaks}")
        for dname in sorted(ds_vals):
            for hds in HOLDOUT3_ALL_DATASETS:
                if re.search(rf"(^|[^A-Za-z0-9]){re.escape(hds)}($|[^A-Za-z0-9])", dname):
                    errors.append(f"[{study_id}:{file_label}] HOLDOUT3 LEAK: dataset '{dname}' matches '{hds}'")
    if "seed" in df.columns:
        seeds = set(int(x) for x in pd.to_numeric(df["seed"], errors="coerce").dropna())
        leaked_seeds = sorted(seeds & HOLDOUT3_SEEDS)
        if leaked_seeds:
            errors.append(f"[{study_id}:{file_label}] HOLDOUT3 LEAK: seeds {leaked_seeds}")
    return errors


def audit_protocol_study_data(
    spec: StudySpec,
    study_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any], list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    warnings: list[dict[str, Any]] = []
    res_dir = study_dir / "results"
    mj_path = res_dir / "metrics.json"
    csv_path = res_dir / "summary.csv"

    mj = json.loads(mj_path.read_text(encoding="utf-8"))
    df = pd.read_csv(csv_path)

    is_h3 = spec.study_id == "holdout3_verification"
    if not is_h3 and mj.get("split") == "holdout3":
        errors.append(f"[{spec.study_id}] HOLDOUT3 LEAK: metrics.json split=='holdout3'")
    if is_h3 and mj.get("split") != "holdout3":
        errors.append(f"[{spec.study_id}] Expected metrics.json split=='holdout3', got {mj.get('split')!r}")

    errors.extend(check_holdout3_leakage_df(spec.study_id, "summary.csv", df, is_h3))
    for extra_csv in sorted(res_dir.glob("*.csv")):
        if extra_csv.name == "summary.csv":
            continue
        edf = pd.read_csv(extra_csv)
        errors.extend(check_holdout3_leakage_df(spec.study_id, extra_csv.name, edf, is_h3))

    if list(df.columns) != PROTOCOL_CSV_COLUMNS:
        errors.append(
            f"[{spec.study_id}] summary.csv columns differ from PROTOCOL.md schema: {list(df.columns)}"
        )

    recs = mj.get("records", [])
    if len(recs) != len(df):
        errors.append(
            f"[{spec.study_id}] Count mismatch: metrics.json records={len(recs)} vs summary.csv rows={len(df)}"
        )
    else:
        mismatches = 0
        for idx, rec in enumerate(recs):
            row = df.iloc[idx]
            if (
                str(rec.get("dataset_id")) != str(row["dataset_id"])
                or str(rec.get("method_id")) != str(row["method_id"])
                or str(rec.get("status")) != str(row["status"])
                or int(rec.get("seed")) != int(row["seed"])
            ):
                mismatches += 1
                continue
            rm = rec.get("metrics", {}) or {}
            for col in (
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
            ):
                v1 = rm.get(col)
                v2 = row[col]
                v1_na = v1 is None or (isinstance(v1, float) and math.isnan(v1))
                v2_na = pd.isna(v2)
                if v1_na != v2_na:
                    mismatches += 1
                elif not v1_na and abs(float(v1) - float(v2)) > 1e-6:
                    mismatches += 1
        if mismatches > 0:
            errors.append(f"[{spec.study_id}] Found {mismatches} metrics.json vs summary.csv mismatches")

    # Aggregates consistency
    aggs = mj.get("aggregates", [])
    if aggs:
        sum_runs = sum(int(a.get("n_total_runs", 0)) for a in aggs)
        if sum_runs != len(recs):
            errors.append(
                f"[{spec.study_id}] sum(aggregates.n_total_runs)={sum_runs} != len(records)={len(recs)}"
            )
        for a in aggs:
            nt = int(a.get("n_total_runs", 0))
            nc = int(a.get("n_completed", 0))
            nto = int(a.get("n_timeout", 0))
            ne = int(a.get("n_error", 0))
            if nc + nto + ne != nt:
                errors.append(
                    f"[{spec.study_id}] Aggregate count mismatch for {a.get('group_by')}: {nc}+{nto}+{ne}!={nt}"
                )

    # NaN & status checks
    ok_df = df[df["status"] == "ok"]
    non_ok_df = df[df["status"] != "ok"]

    for col in (
        "ari_all",
        "ari_strict",
        "pair_f1",
        "coverage",
        "abstain_share",
        "n_clusters",
        "outlier_f_star",
        "runtime_sec",
    ):
        n_na = int(ok_df[col].isna().sum())
        if n_na > 0:
            errors.append(f"[{spec.study_id}] Unexpected {n_na} NaNs in '{col}' on status=='ok' rows")

    n_ram_na = int(ok_df["peak_ram_mb"].isna().sum())
    if n_ram_na > 0:
        if spec.allow_null_peak_ram:
            warnings.append(
                {
                    "study_id": spec.study_id,
                    "kind": "null_peak_ram_shared_matrix_sweep",
                    "n_rows": n_ram_na,
                    "note": "peak_ram_mb is null because selectors run in-process over shared precomputed distance matrices.",
                }
            )
        else:
            errors.append(f"[{spec.study_id}] Unexpected {n_ram_na} NaNs in 'peak_ram_mb' on status=='ok' rows")

    has_bg = ok_df[ok_df["n_bg_actual"] > 0]
    no_bg = ok_df[ok_df["n_bg_actual"] == 0]
    for col in ("ari_signal", "background_f1", "background_leak"):
        n_na_bg = int(has_bg[col].isna().sum())
        n_non_na_nobg = int(no_bg[col].notna().sum())
        if n_na_bg > 0:
            errors.append(f"[{spec.study_id}] {n_na_bg} NaNs in '{col}' on rows with n_bg_actual > 0")
        if n_non_na_nobg > 0:
            errors.append(f"[{spec.study_id}] {n_non_na_nobg} non-NaNs in '{col}' on rows with n_bg_actual == 0")

    if len(non_ok_df) > 0:
        bad_st = {
            st: int(cnt)
            for st, cnt in non_ok_df["status"].value_counts().items()
            if st not in ("timeout", "unavailable")
        }
        if bad_st:
            errors.append(f"[{spec.study_id}] Unexpected non-ok statuses: {bad_st}")
        for col in (
            "ari_all",
            "ari_strict",
            "ari_signal",
            "pair_f1",
            "coverage",
            "background_f1",
            "background_leak",
            "outlier_f_star",
        ):
            n_non_na = int(non_ok_df[col].notna().sum())
            if n_non_na > 0:
                errors.append(f"[{spec.study_id}] {n_non_na} non-NaN '{col}' values on non-ok rows")

    max_rt_all = float(df["runtime_sec"].max()) if len(df) else 0.0
    max_rt_ok = float(ok_df["runtime_sec"].max()) if len(ok_df) else 0.0
    if spec.enforce_7200_cap and max_rt_all > 7200.0 + 1e-6:
        errors.append(
            f"[{spec.study_id}] Timeout cap violated: max runtime_sec={max_rt_all:.4f} > 7200.0"
        )

    counts = {
        "n_total": int(len(df)),
        "n_ok": int((df["status"] == "ok").sum()),
        "n_timeout": int((df["status"] == "timeout").sum()),
        "n_error": int((~df["status"].isin(["ok", "timeout", "unavailable"])).sum()),
        "n_unavailable": int((df["status"] == "unavailable").sum()),
        "n_gt_600s": int((df["runtime_sec"] > 600.0).sum()),
        "n_ok_gt_600s": int((ok_df["runtime_sec"] > 600.0).sum()),
        "n_gt_7200s": int((df["runtime_sec"] > 7200.0 + 1e-6).sum()),
        "max_runtime_sec_ok": max_rt_ok,
        "max_runtime_sec_all": max_rt_all,
    }
    return mj, df, counts, errors, warnings


def collect_file_hashes(study_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in ("README.md", "demo.ipynb", "run.py"):
        p = study_dir / rel
        if p.exists():
            hashes[rel] = sha256_file(p)
    res_dir = study_dir / "results"
    if res_dir.exists():
        for p in sorted(res_dir.glob("*")):
            if p.is_file() and p.suffix in (".json", ".csv"):
                hashes[f"results/{p.name}"] = sha256_file(p)
    return hashes


def _summarize_group_df(
    df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, grp in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        entry: dict[str, Any] = {col: val for col, val in zip(group_cols, key)}
        if "status" in grp.columns:
            ok = grp[grp["status"] == "ok"]
            entry["n_total"] = int(len(grp))
            entry["n_ok"] = int(len(ok))
            entry["n_timeout"] = int((grp["status"] == "timeout").sum())
            entry["n_error"] = int((~grp["status"].isin(["ok", "timeout", "unavailable"])).sum())
            if "runtime_sec" in grp.columns:
                entry["n_gt_600s"] = int((grp["runtime_sec"] > 600.0).sum())
        else:
            ok = grp
            entry["n_total"] = int(len(grp))
            entry["n_ok"] = int(len(grp))
        for mc in metric_cols:
            if mc in ok.columns:
                med, iqr = med_iqr(ok[mc])
                entry[f"{mc}_median"] = med
                entry[f"{mc}_iqr"] = iqr
        rows.append(entry)
    return rows


# ---------------------------------------------------------------------------
# Per-study structured builders (read strictly from results/*.json|csv)
# ---------------------------------------------------------------------------


def build_synthetic_v04_core(mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    metric_cols = [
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
    ]
    by_ds = _summarize_group_df(df, ["dataset_id", "bg_type", "method_id"], metric_cols)
    return {
        "headline_tables": {
            "by_dataset_bg_method": by_ds,
            "aggregates": mj.get("aggregates", []),
        },
        "statistical_tests": {},
        "plot_series": {},
    }


def _compute_cd_from_df(
    df: pd.DataFrame,
    methods: list[str],
    metric_col: str,
    nan_policy: str = "drop",
) -> dict[str, Any]:
    sub = df[df["method_id"].isin(methods)].copy()
    piv = sub.pivot_table(index="dataset_id", columns="method_id", values=metric_col, aggfunc="median")
    piv = piv.reindex(columns=methods)
    cd = friedman_wilcoxon_holm(piv, nan_policy=nan_policy)
    used_mask = piv.notna().all(axis=1) if nan_policy == "drop" else pd.Series(True, index=piv.index)
    used_piv = piv[used_mask]
    medians = {m: (float(used_piv[m].median()) if len(used_piv) else None) for m in methods}
    cd["datasets_used"] = sorted(used_piv.index.tolist())
    cd["medians_on_used"] = medians
    return cd


def build_uea_clean(study_dir: Path, mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    stats_path = study_dir / "results" / "stats_summary.json"
    stats_json = json.loads(stats_path.read_text(encoding="utf-8"))

    # Compute strict common intersections (documented in README.md §3.3 & PROTOCOL.md §7.3)
    base_df = df[(df["scale_stress"] == False) & (~df["method_id"].str.endswith(("_noshift", "_autotune")))]  # noqa: E712
    unk_df = base_df[base_df["mode"] == "unknown_k"]
    orc_df = base_df[base_df["mode"] == "oracle_k"]

    unk_10 = [
        "distlagfuse_plscan_dist_assign",
        "distlagfuse_plscan_size_assign",
        "distlabellagfuse_plscan_dist_assign",
        "kmeans_znorm",
        "kshape",
        "kasba",
        "catch22_plscan",
        "scattering_plscan",
        "snf_cluster",
        "knn_leiden",
    ]
    unk_7_core = [
        "knn_leiden",
        "distlagfuse_plscan_size_assign",
        "distlagfuse_plscan_dist_assign",
        "scattering_plscan",
        "kmeans_znorm",
        "catch22_plscan",
        "distlabellagfuse_plscan_dist_assign",
    ]
    orc_5 = ["kmedoids_dtw", "kmedoids_msm", "kasba", "kshape", "kmeans_znorm"]

    inter_10 = _compute_cd_from_df(unk_df, unk_10, "ari_strict", nan_policy="drop")
    inter_7 = _compute_cd_from_df(unk_df, unk_7_core, "ari_strict", nan_policy="drop")
    inter_orc = _compute_cd_from_df(orc_df, orc_5, "ari_strict", nan_policy="drop")

    # Per-dataset table for appendix
    per_ds = (
        base_df[
            [
                "dataset_id",
                "n_total",
                "length",
                "n_channels",
                "n_classes_true",
                "method_id",
                "mode",
                "status",
                "ari_strict",
                "pair_f1",
                "runtime_sec",
                "peak_ram_mb",
            ]
        ]
        .sort_values(["mode", "dataset_id", "method_id"])
        .to_dict(orient="records")
    )

    return {
        "headline_tables": {
            "method_summaries": stats_json.get("method_summaries", {}),
            "stage2_lag_ablation": stats_json.get("stage2_lag_ablation", {}),
            "scale_stress": stats_json.get("scale_stress", []),
            "per_dataset": per_ds,
        },
        "statistical_tests": {
            "cd_unknown_k_ari_all18": stats_json.get("cd_unknown_k_ari_all18"),
            "cd_unknown_k_ari_core14": stats_json.get("cd_unknown_k_ari_core14"),
            "cd_unknown_k_pairf1_all18": stats_json.get("cd_unknown_k_pairf1_all18"),
            "cd_oracle_k_ari_all18": stats_json.get("cd_oracle_k_ari_all18"),
            "cd_oracle_k_ari_core14": stats_json.get("cd_oracle_k_ari_core14"),
            "cd_unknown_k_ari_intersection_10m": inter_10,
            "cd_unknown_k_ari_intersection_7m": inter_7,
            "cd_oracle_k_ari_intersection_5m": inter_orc,
        },
        "plot_series": {},
    }


def build_uea_with_background(study_dir: Path, mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    stats_json = json.loads((study_dir / "results" / "stats_summary.json").read_text(encoding="utf-8"))
    # Per-dataset 30% median across seeds for appendix & diagnostic plots
    bg30 = df[(df["bg_fraction_target"] == 0.3) & (df["status"] == "ok")]
    per_ds_bg30 = _summarize_group_df(
        bg30,
        ["bg_type", "dataset_id", "method_id"],
        ["ari_all", "ari_strict", "ari_signal", "background_f1", "background_leak", "coverage", "outlier_f_star", "runtime_sec"],
    )
    return {
        "headline_tables": {
            "runtime_summary": stats_json.get("runtime_summary", {}),
            "grid_summary": stats_json.get("grid_summary", []),
            "singletons_per_dataset_30pct": stats_json.get("singletons_analysis", {}).get("per_dataset_30pct", []),
            "per_dataset_bg30": per_ds_bg30,
        },
        "statistical_tests": {
            "cd_bg30": stats_json.get("cd_bg30", {}),
            "cd_bg30_intersection": stats_json.get("cd_bg30_intersection", {}),
            "cd_bg50_7methods": stats_json.get("cd_bg50_7methods", {}),
            "singletons_analysis": {
                k: v
                for k, v in stats_json.get("singletons_analysis", {}).items()
                if k != "per_dataset_30pct"
            },
        },
        "plot_series": {
            "degradation_grid": stats_json.get("grid_summary", []),
        },
    }


def build_ucr_representative(study_dir: Path, mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    analysis = mj.get("analysis", {})
    tsml_df = pd.read_csv(study_dir / "results" / "tsml_crosscheck.csv")

    tsml_summary: dict[str, Any] = {}
    for name, our_col, ref_col in (
        ("kasba", "our_kasba_oracle_k", "tsml_kasba"),
        ("kshape", "our_kshape_oracle_k", "tsml_kshape"),
        ("kmeans", "our_kmeans_oracle_k", "tsml_kmeans"),
    ):
        pair = tsml_df[[our_col, ref_col]].dropna()
        r_val, p_val = scipy_stats.pearsonr(pair[our_col], pair[ref_col])
        diffs = pair[our_col] - pair[ref_col]
        tsml_summary[name] = {
            "n_paired": int(len(pair)),
            "pearson_r": float(r_val),
            "pearson_p": float(p_val),
            "mae": float(diffs.abs().mean()),
            "mean_bias": float(diffs.mean()),
            "median_our": float(pair[our_col].median()),
            "median_tsml": float(pair[ref_col].median()),
        }

    metric_cols = [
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
    ]
    method_by_regime = _summarize_group_df(
        df,
        ["bg_type", "bg_fraction_target", "mode", "method_id"],
        metric_cols,
    )

    # Dataset-level 3-seed mean aggregation (matches ucr_representative/README.md §3.2):
    # averages completed seeds per dataset first so 3-seed methods and 1-seed kshape/kasba
    # weight all 34 datasets equally.
    method_by_regime_dataset_agg: list[dict[str, Any]] = []
    for (bgt, frac, mode, mid), grp in df.groupby(
        ["bg_type", "bg_fraction_target", "mode", "method_id"], dropna=False, sort=True
    ):
        ok_grp = grp[grp["status"] == "ok"]
        entry: dict[str, Any] = {
            "bg_type": bgt,
            "bg_fraction_target": float(frac),
            "mode": mode,
            "method_id": mid,
            "n_runs_total": int(len(grp)),
            "n_runs_ok": int(len(ok_grp)),
            "n_timeout": int((grp["status"] == "timeout").sum()),
            "n_error": int((~grp["status"].isin(["ok", "timeout", "unavailable"])).sum()),
            "n_gt_600s": int((grp["runtime_sec"] > 600.0).sum()),
            "n_datasets_total": int(grp["dataset_id"].nunique()),
            "n_datasets_ok": int(ok_grp["dataset_id"].nunique()),
        }
        if len(ok_grp) > 0:
            ds_means = ok_grp.groupby("dataset_id", as_index=False)[metric_cols].mean(numeric_only=True)
            for mc in metric_cols:
                med, iqr = med_iqr(ds_means[mc])
                entry[f"{mc}_median"] = med
                entry[f"{mc}_iqr"] = iqr
        else:
            for mc in metric_cols:
                entry[f"{mc}_median"] = None
                entry[f"{mc}_iqr"] = None
        method_by_regime_dataset_agg.append(entry)

    per_ds = (
        df[
            [
                "dataset_id",
                "n_sig",
                "length",
                "n_classes_true",
                "bg_type",
                "bg_fraction_target",
                "mode",
                "method_id",
                "status",
                "ari_all",
                "ari_strict",
                "ari_signal",
                "background_f1",
                "background_leak",
                "outlier_f_star",
                "runtime_sec",
            ]
        ]
        .sort_values(["bg_type", "mode", "dataset_id", "method_id"])
        .to_dict(orient="records")
    )

    return {
        "headline_tables": {
            "method_by_regime": method_by_regime,
            "method_by_regime_dataset_agg": method_by_regime_dataset_agg,
            "aggregates": mj.get("aggregates", []),
            "regimes_ntk": analysis.get("regimes", {}),
            "timeout_policy": analysis.get("timeout_policy", {}),
            "tsml_crosscheck_summary": tsml_summary,
            "tsml_crosscheck_per_dataset": tsml_df.to_dict(orient="records"),
            "per_dataset": per_ds,
        },
        "statistical_tests": {
            "cd_tests": analysis.get("cd_tests", {}),
            "cd_tests_intersection": analysis.get("cd_tests_intersection", {}),
            "spearman_ntk": analysis.get("spearman_ntk", {}),
        },
        "plot_series": {},
    }


def build_real_panels(study_dir: Path, mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    mixing_df = pd.read_csv(study_dir / "results" / "stocks_in_buildings_mixing.csv")
    records_table = (
        df[
            [
                "dataset_id",
                "n_sig",
                "n_bg_actual",
                "n_total",
                "length",
                "n_channels",
                "n_classes_true",
                "bg_type",
                "method_id",
                "mode",
                "noise_mode",
                "status",
                "ari_all",
                "ari_strict",
                "ari_signal",
                "pair_f1",
                "coverage",
                "background_f1",
                "background_leak",
                "abstain_share",
                "n_clusters",
                "outlier_f_star",
                "runtime_sec",
                "peak_ram_mb",
            ]
        ]
        .sort_values(["dataset_id", "mode", "method_id"])
        .to_dict(orient="records")
    )
    return {
        "headline_tables": {
            "records_table": records_table,
            "stocks_in_buildings_mixing": mixing_df.to_dict(orient="records"),
            "optional_panels": mj.get("optional_panels", []),
        },
        "statistical_tests": {},
        "plot_series": {},
    }


def build_plscan_vs_dbcv_disco(study_dir: Path, mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    analysis = json.loads((study_dir / "results" / "analysis.json").read_text(encoding="utf-8"))
    return {
        "headline_tables": {
            "counts": {
                "n_datasets_tier1": analysis.get("n_datasets_tier1"),
                "n_datasets_total": analysis.get("n_datasets_total"),
                "n_datasets_min_ms_audit": analysis.get("n_datasets_min_ms_audit"),
            },
            "tier1_summary": analysis.get("tier1_summary", []),
            "tier2_summary": analysis.get("tier2_summary", []),
            "native_tier1_summary": analysis.get("native_tier1_summary", []),
            "scenario_summary": analysis.get("scenario_summary", []),
            "min_ms_audit_summary": analysis.get("min_ms_audit_summary", []),
            "meta_rules_eval": analysis.get("meta_rules_eval", []),
            "native_meta_rules_eval": analysis.get("native_meta_rules_eval", []),
            "frozen_default_decision": {
                "min_cluster_size": "auto",
                "min_samples": "auto",
                "persistence_measure": "distance",
                "min_ms_scaling_rule": "max(3, min(10, round(log2(N)))) for D >= 2",
                "selected_strictly_on_split": "dev",
            },
        },
        "statistical_tests": {
            "cd_all_tier1": analysis.get("cd_all_tier1"),
            "cd_bg_tier1": analysis.get("cd_bg_tier1"),
            "cd_nobg_tier1": analysis.get("cd_nobg_tier1"),
            "cd_native_tier1": analysis.get("cd_native_tier1"),
            "all_210_dist_vs_size": analysis.get("all_210_dist_vs_size"),
            "native_bg_D_ge_2_dist_vs_size": analysis.get("native_bg_D_ge_2_dist_vs_size"),
            "pairwise_tests": analysis.get("pairwise_tests", []),
            "native_pairwise_tests": analysis.get("native_pairwise_tests", []),
            "min_ms_audit_tests": analysis.get("min_ms_audit_tests", []),
        },
        "plot_series": {},
    }


def build_component_and_fusion_ablation(mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    df2 = df.copy()
    df2["suite"] = np.where(
        df2["split"] == "dev",
        np.where(df2["n_bg_actual"] > 0, "synth_bg", "synth_nobg"),
        np.where(df2["n_bg_actual"] > 0, "uea_bg", "uea_nobg"),
    )
    metric_cols = [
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
    ]
    by_suite = _summarize_group_df(df2, ["suite", "method_id"], metric_cols)
    by_ds = _summarize_group_df(df2, ["suite", "dataset_id", "bg_type", "method_id"], metric_cols)
    return {
        "headline_tables": {
            "by_suite_and_method": by_suite,
            "by_dataset_bg_method": by_ds,
            "aggregates": mj.get("aggregates", []),
        },
        "statistical_tests": {},
        "plot_series": {},
    }


def audit_and_build_risk_coverage(
    spec: StudySpec, study_dir: Path
) -> tuple[dict[str, Any], dict[str, Any], list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    warnings: list[dict[str, Any]] = []
    res_dir = study_dir / "results"
    mj = json.loads((res_dir / "metrics.json").read_text(encoding="utf-8"))
    df = pd.read_csv(res_dir / "summary.csv")
    aurc_df = pd.read_csv(res_dir / "aurc_summary.csv")
    src_df = pd.read_csv(res_dir / "source_decomposition.csv")
    tv2_df = pd.read_csv(res_dir / "three_vs_two.csv")

    for name, frame in (
        ("summary.csv", df),
        ("aurc_summary.csv", aurc_df),
        ("source_decomposition.csv", src_df),
        ("three_vs_two.csv", tv2_df),
    ):
        errors.extend(check_holdout3_leakage_df(spec.study_id, name, frame, False))

    if int(mj.get("n_sweep_rows", -1)) != len(df):
        errors.append(
            f"[{spec.study_id}] metrics.json n_sweep_rows={mj.get('n_sweep_rows')} != summary.csv rows={len(df)}"
        )
    if len(mj.get("aurc_by_dataset", [])) != len(aurc_df):
        errors.append(
            f"[{spec.study_id}] metrics.json aurc_by_dataset={len(mj.get('aurc_by_dataset', []))} != aurc_summary.csv rows={len(aurc_df)}"
        )

    # Check NaNs in summary.csv and three_vs_two.csv: only ari_signal_assigned when n_assigned_sig < 2
    n_sig_lookup = (
        df[["suite", "dataset_id", "seed", "n_sig"]]
        .drop_duplicates()
        .set_index(["suite", "dataset_id", "seed"])["n_sig"]
    )
    for fname, frame in (("summary.csv", df), ("three_vs_two.csv", tv2_df)):
        n_sig_series = (
            frame["n_sig"]
            if "n_sig" in frame.columns
            else frame.set_index(["suite", "dataset_id", "seed"]).index.map(n_sig_lookup).to_series(index=frame.index)
        )
        for col in frame.columns:
            n_na = int(frame[col].isna().sum())
            if n_na == 0:
                continue
            if col == "ari_signal_assigned":
                bad = frame[frame[col].isna() & ((n_sig_series * frame["coverage"]) >= 2.0 - 1e-6)]
                if len(bad) > 0:
                    errors.append(
                        f"[{spec.study_id}:{fname}] {len(bad)} unexpected NaNs in ari_signal_assigned with >=2 assigned signal points"
                    )
            else:
                errors.append(f"[{spec.study_id}:{fname}] Unexpected {n_na} NaNs in column '{col}'")

    for fname, frame in (("aurc_summary.csv", aurc_df), ("source_decomposition.csv", src_df)):
        for col in frame.columns:
            n_na = int(frame[col].isna().sum())
            if n_na > 0:
                errors.append(f"[{spec.study_id}:{fname}] Unexpected {n_na} NaNs in column '{col}'")

    # Build sweep curves & source decomposition summaries
    sweep_curves = _summarize_group_df(
        df,
        ["suite", "method_id", "param_name", "param_value"],
        [
            "coverage",
            "ari_signal_assigned",
            "pair_f1_assigned",
            "ari_all",
            "ari_strict",
            "ari_signal",
            "pair_f1",
            "background_f1",
            "background_leak",
            "abstain_share",
            "background_share",
        ],
    )
    src_agg = (
        src_df.groupby(["suite", "method_id", "source_code"], as_index=False)[
            ["total", "true_signal", "true_background", "n_label_bg", "n_label_abstain"]
        ]
        .sum()
    )
    src_agg["bg_precision"] = np.where(
        src_agg["total"] > 0, src_agg["true_background"] / src_agg["total"], np.nan
    )
    src_agg["signal_share"] = np.where(
        src_agg["total"] > 0, src_agg["true_signal"] / src_agg["total"], np.nan
    )

    tv2_by_ds = _summarize_group_df(
        tv2_df,
        ["suite", "dataset_id", "method_id", "variant"],
        ["ari_signal_assigned", "ari_all", "background_f1", "background_leak", "coverage", "abstain_share"],
    )

    counts = {
        "n_total": int(len(df)),
        "n_ok": int(len(df)),
        "n_timeout": 0,
        "n_error": 0,
        "n_dataset_seed_pairs": int(mj.get("n_dataset_seed_pairs", 0)),
        "n_three_vs_two_rows": int(len(tv2_df)),
        "max_runtime_sec_ok": float(df["runtime_sec"].max()),
    }
    payload = {
        "provenance_meta": {
            "git_commit": mj.get("git_commit"),
            "distfuse_version": mj.get("distfuse_version"),
            "protocol_version": "1.0-freeze",
            "created_at_utc": mj.get("created_at_utc"),
            "env": mj.get("env", {}),
        },
        "headline_tables": {
            "suite_aurc_summary": mj.get("suite_aurc_summary", []),
            "suite_three_vs_two_summary": mj.get("suite_three_vs_two_summary", []),
            "aurc_by_dataset": mj.get("aurc_by_dataset", []),
            "source_decomposition_summary": src_agg.to_dict(orient="records"),
        },
        "statistical_tests": {},
        "plot_series": {
            "risk_coverage_curves": sweep_curves,
            "three_vs_two_by_dataset": tv2_by_ds,
        },
    }
    return payload, counts, errors, warnings


def build_stress_imbalance_and_shifts(study_dir: Path, mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    imb_df = pd.read_csv(study_dir / "results" / "imbalance_recovery.csv")
    imb_summary = _summarize_group_df(
        imb_df,
        ["method_id", "mode", "method_label"],
        [
            "ari_all",
            "ari_signal",
            "background_f1",
            "small_recall_mean",
            "small_purity_mean",
            "small_f1_mean",
            "large_recall_mean",
            "large_purity_mean",
            "large_f1_mean",
        ],
    )

    shift_df = df[df["dataset_id"].str.startswith("stress_noncyclic_shift_")].copy()
    shift_df["jitter"] = shift_df["dataset_id"].str.extract(r"_J(\d+)_").astype(int)
    shift_df["has_bg"] = shift_df["n_bg_actual"] > 0
    shift_summary = _summarize_group_df(
        shift_df,
        ["has_bg", "jitter", "method_id", "mode"],
        ["ari_all", "ari_strict", "ari_signal", "background_f1", "background_leak", "coverage", "runtime_sec"],
    )

    dist_df = df[df["dataset_id"].str.startswith("stress_distractor_")].copy()
    dist_df["D"] = dist_df["n_channels"].astype(int)
    dist_df["useful_frac_code"] = dist_df["dataset_id"].str.extract(r"_frac(\d+)")
    frac_map = {"100": 1.0, "075": 0.75, "050": 0.5, "025": 0.25, "012": 0.125}
    dist_df["useful_fraction"] = dist_df["useful_frac_code"].map(frac_map)
    dist_summary = _summarize_group_df(
        dist_df,
        ["D", "useful_fraction", "method_id", "mode"],
        ["ari_all", "ari_strict", "ari_signal", "background_f1", "background_leak", "coverage", "runtime_sec"],
    )

    return {
        "headline_tables": {
            "imbalance_recovery_summary": imb_summary,
            "noncyclic_shifts_summary": shift_summary,
            "distractor_curve_summary": dist_summary,
        },
        "statistical_tests": {},
        "plot_series": {
            "imbalance_per_seed": imb_df.to_dict(orient="records"),
            "noncyclic_shifts_curve": shift_summary,
            "distractor_degradation_curve": dist_summary,
        },
    }


def build_high_d_background_collapse(study_dir: Path, mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    col_df = pd.read_csv(study_dir / "results" / "collapse_diagnostics.csv")
    syn_df = pd.read_csv(study_dir / "results" / "synth_mechanism.csv")

    syn_by_d = _summarize_group_df(
        syn_df,
        ["D"],
        [
            "std_fused",
            "std_ch_mean",
            "std_ratio_vs_d1",
            "theoretical_1_over_sqrt_d",
            "bg_bg_mean",
            "sig_within_mean",
            "bg_sig_mean",
            "gap_bg_sig_minus_bg_bg_mean",
            "gap_bg_bg_minus_sig_within_mean",
            "stage1_bg_in_cluster",
            "mean_p_c_scaled",
            "prod_p_c_scaled",
            "actual_unanimous_recall_scaled",
            "mean_p_c_unscaled",
            "prod_p_c_unscaled",
            "actual_unanimous_recall_unscaled",
        ],
    )
    diag_metrics = [
        "ari_all",
        "ari_strict",
        "ari_signal",
        "pair_f1",
        "coverage",
        "background_f1",
        "background_leak",
        "abstain_share",
        "background_share",
        "n_clusters",
        "outlier_f_star",
        "bg_in_pure_bg_clusters",
        "bg_in_signal_clusters",
        "n_pure_bg_clusters",
        "n_total_clusters",
        "bg_flagged_neg1",
        "bg_abstained_neg2",
        "runtime_sec",
    ]
    by_part_method = _summarize_group_df(col_df, ["part", "method_id"], diag_metrics)
    by_part_ds_method = _summarize_group_df(
        col_df, ["part", "dataset_id", "n_channels", "bg_type", "method_id"], diag_metrics
    )
    return {
        "headline_tables": {
            "synth_mechanism_by_D": syn_by_d,
            "collapse_by_part_and_method": by_part_method,
            "collapse_by_dataset_and_method": by_part_ds_method,
        },
        "statistical_tests": {},
        "plot_series": {
            "synth_mechanism_rows": syn_df.to_dict(orient="records"),
            "collapse_by_dataset_and_method": by_part_ds_method,
        },
    }


def audit_and_build_scalability(
    spec: StudySpec, study_dir: Path
) -> tuple[dict[str, Any], dict[str, Any], list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    warnings: list[dict[str, Any]] = []
    res_dir = study_dir / "results"
    mj = json.loads((res_dir / "metrics.json").read_text(encoding="utf-8"))
    df = pd.read_csv(res_dir / "summary.csv")
    approx_df = pd.read_csv(res_dir / "approx_ecdf.csv")

    errors.extend(check_holdout3_leakage_df(spec.study_id, "summary.csv", df, False))
    errors.extend(check_holdout3_leakage_df(spec.study_id, "approx_ecdf.csv", approx_df, False))

    expected_rows = (
        len(mj.get("n_grid", []))
        + len(mj.get("t_grid", []))
        + len(mj.get("d_grid", []))
        + len(mj.get("baseline_comparison", []))
        + len(mj.get("kasba_extended_timeout", []))
    )
    if expected_rows != len(df):
        errors.append(
            f"[{spec.study_id}] metrics.json total grid rows={expected_rows} != summary.csv rows={len(df)}"
        )
    if len(mj.get("approx_ecdf", [])) != len(approx_df):
        errors.append(
            f"[{spec.study_id}] metrics.json approx_ecdf={len(mj.get('approx_ecdf', []))} != approx_ecdf.csv rows={len(approx_df)}"
        )

    ok_df = df[df["status"] == "ok"]
    for col in ("wall_time_sec", "peak_ram_mb", "peak_disk_mb", "n_clusters", "ari_all", "ari_strict", "background_f1"):
        n_na = int(ok_df[col].isna().sum())
        if n_na > 0:
            errors.append(f"[{spec.study_id}] Unexpected {n_na} NaNs in '{col}' on status=='ok' rows")

    distfuse_ok = ok_df[ok_df["method"] == "distfuse"]
    for col in (
        "t_matrices",
        "t_autocal",
        "t_views",
        "t_stage12",
        "sub_scattering",
        "sub_spearman",
        "sub_ordinal",
        "sub_ecdf",
        "sub_plscan",
        "sub_stage2",
        "sub_bg_rule",
    ):
        n_na = int(distfuse_ok[col].isna().sum())
        if n_na > 0:
            errors.append(f"[{spec.study_id}] Unexpected {n_na} NaNs in DistFuse sub-timing '{col}'")

    for col in approx_df.columns:
        n_na = int(approx_df[col].isna().sum())
        if n_na > 0:
            errors.append(f"[{spec.study_id}:approx_ecdf.csv] Unexpected {n_na} NaNs in '{col}'")

    approx_by_n = _summarize_group_df(
        approx_df,
        ["n"],
        [
            "exact_wall_sec",
            "approx_wall_sec",
            "time_speedup",
            "exact_peak_ram_mb",
            "approx_peak_ram_mb",
            "ram_saving_mb",
            "ari_all_exact",
            "ari_all_approx",
            "delta_ari_all",
            "ari_exact_vs_approx",
            "matrix_abs_diff_max",
            "matrix_abs_diff_mean",
            "matrix_abs_diff_p99",
        ],
    )

    counts = {
        "n_total": int(len(df) + len(approx_df)),
        "n_ok": int((df["status"] == "ok").sum() + len(approx_df)),
        "n_timeout": int((df["status"] == "timeout").sum()),
        "n_error": int((~df["status"].isin(["ok", "timeout"])).sum()),
        "n_summary_rows": int(len(df)),
        "n_approx_ecdf_rows": int(len(approx_df)),
        "max_runtime_sec_ok": float(ok_df["wall_time_sec"].max()),
    }
    payload = {
        "provenance_meta": {
            "git_commit": None,
            "distfuse_version": "0.4.1",
            "protocol_version": "1.0-freeze",
            "created_at_utc": None,
            "env": mj.get("protocol", {}),
        },
        "headline_tables": {
            "exponents": mj.get("exponents", {}),
            "n_grid": mj.get("n_grid", []),
            "t_grid": mj.get("t_grid", []),
            "d_grid": mj.get("d_grid", []),
            "baseline_comparison": mj.get("baseline_comparison", []),
            "kasba_extended_timeout": mj.get("kasba_extended_timeout", []),
            "approx_ecdf_by_n": approx_by_n,
            "approx_ecdf_rows": approx_df.to_dict(orient="records"),
        },
        "statistical_tests": {},
        "plot_series": {
            "summary_rows": df.to_dict(orient="records"),
            "approx_ecdf_rows": approx_df.to_dict(orient="records"),
        },
    }
    return payload, counts, errors, warnings


def build_holdout3_verification(study_dir: Path, mj: dict[str, Any], df: pd.DataFrame) -> dict[str, Any]:
    res_dir = study_dir / "results"
    stats_json: dict[str, Any] = {}
    stats_path = res_dir / "stats_summary.json"
    if stats_path.exists():
        stats_json = json.loads(stats_path.read_text(encoding="utf-8"))

    metric_cols = [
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
    ]
    by_regime = _summarize_group_df(
        df,
        ["bg_type", "bg_fraction_target", "mode", "method_id"],
        metric_cols,
    )
    per_ds = _summarize_group_df(
        df,
        ["dataset_id", "bg_type", "bg_fraction_target", "scale_stress", "mode", "method_id"],
        metric_cols,
    )
    extra_tables: dict[str, Any] = {}
    for extra_csv in sorted(res_dir.glob("*.csv")):
        if extra_csv.name == "summary.csv":
            continue
        extra_tables[extra_csv.stem] = pd.read_csv(extra_csv).to_dict(orient="records")

    synth_sec = stats_json.get("synthetic", {})
    uea_sec = stats_json.get("uea", {})
    ucr_sec = stats_json.get("ucr", {})
    comb_sec = stats_json.get("combined_real", {})
    fail_sec = stats_json.get("failure_analysis", {})

    # Read-only 7-method Synthetic holdout3 Friedman + 21-pair Wilcoxon-Holm (excluding 30/10)
    synth_family_map_7 = {
        "distlagfuse_plscan_dist_lr": "DistLagFuse (PLSCAN dist)",
        "distlagfuse_plscan_dist_assign": "DistLagFuse (PLSCAN dist)",
        "distlagfuse_plscan_size_lr": "DistLagFuse (PLSCAN size)",
        "distlagfuse_plscan_size_assign": "DistLagFuse (PLSCAN size)",
        "distlagfuse_dbcv_lr": "DistLagFuse (DBCV)",
        "distlagfuse_dbcv_assign": "DistLagFuse (DBCV)",
        "distlagfuse_disco_lr": "DistLagFuse (DISCO)",
        "distlagfuse_disco_assign": "DistLagFuse (DISCO)",
        "distlagfuse_a5m_lr": "DistLagFuse (A5m)",
        "distlagfuse_a5m_assign": "DistLagFuse (A5m)",
        "catch22_plscan": "catch22 + PLSCAN",
        "kmeans_znorm": "k-means (z-norm)",
    }
    synth_cols_7 = [
        "DistLagFuse (PLSCAN dist)",
        "DistLagFuse (PLSCAN size)",
        "DistLagFuse (DBCV)",
        "DistLagFuse (DISCO)",
        "DistLagFuse (A5m)",
        "catch22 + PLSCAN",
        "k-means (z-norm)",
    ]
    synth_dups = {"synth/D-sweep/distractor/D=1", "synth/N-sweep/npc=40"}
    sdf = df[df["dataset_id"].astype(str).str.startswith("synth/")].copy()
    sdf["bg_mode"] = np.where(sdf["bg_type"] == "none", "nobg", "bg")
    sdf["primary_ari"] = np.where(sdf["bg_mode"] == "bg", sdf["ari_all"], sdf["ari_strict"])
    sdf["method_family"] = sdf["method_id"].map(synth_family_map_7)
    s_core_7 = sdf[(~sdf["dataset_id"].isin(synth_dups)) & sdf["method_family"].notna()].copy()
    piv7 = s_core_7.pivot_table(
        index=["dataset_id", "bg_mode", "seed"],
        columns="method_family",
        values="primary_ari",
        aggfunc="first",
    ).reindex(columns=synth_cols_7)
    res7 = friedman_wilcoxon_holm(piv7, higher_is_better=True, nan_policy="penalize")
    pw7 = res7.get("pairwise")
    cd_all_7methods_no3010 = {
        "friedman_stat": float(res7["friedman_stat"]),
        "friedman_p": float(res7["friedman_p"]),
        "nemenyi_cd": float(res7["nemenyi_cd"]),
        "n_datasets_used": int(res7["n_datasets_used"]),
        "n_datasets_total": int(res7["n_datasets_total"]),
        "n_methods": int(res7["n_methods"]),
        "nan_policy": str(res7["nan_policy"]),
        "avg_ranks": {str(k): float(v) for k, v in res7["avg_ranks"].items()},
        "cliques_wilcoxon_holm": res7["cliques_wilcoxon_holm"],
        "cliques_nemenyi": res7["cliques_nemenyi"],
        "pairwise": pw7.to_dict(orient="records") if isinstance(pw7, pd.DataFrame) else [],
        "medians": {str(c): float(piv7[c].median()) for c in res7["avg_ranks"].keys()},
    }
    paired_vs_frozen_no3010 = {
        k: v
        for k, v in synth_sec.get("paired_vs_frozen", {}).get("all", {}).items()
        if k != "DistLagFuse (30/10)"
    }

    uea_bg30_by_type = {
        bgt: blk.get("method_summary", [])
        for bgt, blk in uea_sec.get("bg30_by_type", {}).items()
    }
    ucr_bg30_by_type = {
        bgt: blk.get("method_summary", [])
        for bgt, blk in ucr_sec.get("bg30_by_type", {}).items()
    }

    return {
        "headline_tables": {
            "completion": stats_json.get("completion", {}),
            "dataset_inventory": stats_json.get("provenance", {}),
            "synthetic_method_summary": synth_sec.get("method_summary", []),
            "synthetic_per_scenario": synth_sec.get("per_scenario", []),
            "uea_clean_summary": uea_sec.get("clean", {}).get("method_summary", []),
            "uea_scale_stress": uea_sec.get("scale_stress", {}),
            "uea_bg30_by_type_summary": uea_bg30_by_type,
            "ucr_clean_summary": ucr_sec.get("clean", {}).get("method_summary", []),
            "ucr_bg30_by_type_summary": ucr_bg30_by_type,
            "failure_analysis": fail_sec,
            "by_regime_method": by_regime,
            "per_dataset_method": per_ds,
            "aggregates": mj.get("aggregates", []),
            "extra_csv_tables": extra_tables,
        },
        "statistical_tests": {
            "synthetic": {
                "n_unique_dataset_seed_instances": synth_sec.get("n_unique_dataset_seed_instances"),
                "n_bg_instances": synth_sec.get("n_bg_instances"),
                "n_nobg_instances": synth_sec.get("n_nobg_instances"),
                "paired_vs_frozen": synth_sec.get("paired_vs_frozen", {}),
                "paired_vs_frozen_no3010": paired_vs_frozen_no3010,
                "cd": synth_sec.get("cd", {}),
                "cd_all_7methods_no3010": cd_all_7methods_no3010,
                "min_ms_audit": synth_sec.get("min_ms_audit", {}),
            },
            "uea": {
                "clean": {
                    "paired_vs_frozen_ari_strict": uea_sec.get("clean", {}).get("paired_vs_frozen_ari_strict", {}),
                    "cd_ari_strict": uea_sec.get("clean", {}).get("cd_ari_strict", {}),
                },
                "bg30_by_type": {
                    bgt: {
                        "paired_seed901_n6": blk.get("paired_seed901_n6", {}),
                        "paired_3seed_runs_n18": blk.get("paired_3seed_runs_n18", {}),
                    }
                    for bgt, blk in uea_sec.get("bg30_by_type", {}).items()
                },
                "bg30_pooled": uea_sec.get("bg30_pooled", {}),
            },
            "ucr": {
                "clean": {
                    "paired_vs_frozen_ari_strict": ucr_sec.get("clean", {}).get("paired_vs_frozen_ari_strict", {}),
                    "cd_ari_strict": ucr_sec.get("clean", {}).get("cd_ari_strict", {}),
                },
                "bg30_by_type": {
                    bgt: {
                        "paired_seed901_n6": blk.get("paired_seed901_n6", {}),
                        "paired_3seed_runs_n18": blk.get("paired_3seed_runs_n18", {}),
                    }
                    for bgt, blk in ucr_sec.get("bg30_by_type", {}).items()
                },
                "bg30_pooled": ucr_sec.get("bg30_pooled", {}),
            },
            "combined_real": comb_sec,
        },
        "plot_series": {
            "synthetic_per_scenario": synth_sec.get("per_scenario", []),
            "uea_clean_per_dataset_ari_strict": uea_sec.get("clean", {}).get("per_dataset_ari_strict", {}),
            "uea_bg30_per_dataset": {
                bgt: {
                    "per_dataset_3seed_median_ari_all": blk.get("per_dataset_3seed_median_ari_all", {}),
                    "per_dataset_seed901_ari_all": blk.get("per_dataset_seed901_ari_all", {}),
                }
                for bgt, blk in uea_sec.get("bg30_by_type", {}).items()
            },
            "ucr_clean_per_dataset_ari_strict": ucr_sec.get("clean", {}).get("per_dataset_ari_strict", {}),
            "ucr_bg30_per_dataset": {
                bgt: {
                    "per_dataset_3seed_median_ari_all": blk.get("per_dataset_3seed_median_ari_all", {}),
                    "per_dataset_seed901_ari_all": blk.get("per_dataset_seed901_ari_all", {}),
                }
                for bgt, blk in ucr_sec.get("bg30_by_type", {}).items()
            },
            "real_frozen_losses_or_low_ari": fail_sec.get("real_frozen_losses_or_low_ari", []),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit all 12 DistFuse studies and build paper/data/master_results.json."
    )
    parser.add_argument(
        "--allow-missing-holdout3",
        action="store_true",
        help="Allow experiments/autocalibration/holdout3_verification to be absent (preliminary 11/12 mode).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "paper" / "data" / "master_results.json",
        help="Output path for canonical master_results.json.",
    )
    parser.add_argument(
        "--skip-layout-validator",
        action="store_true",
        help="Skip invoking validate_experiments.py subprocess checks.",
    )
    parser.add_argument(
        "--strict-stderr-paths",
        action="store_true",
        help="Treat user-home paths inside Python stderr library warnings as hard errors.",
    )
    args = parser.parse_args()

    all_errors: list[str] = []
    all_warnings: list[dict[str, Any]] = []

    # 1. Layout validation
    if args.skip_layout_validator:
        layout_results: dict[str, str] = {"skipped": "true"}
    else:
        layout_results, layout_errors = run_layout_validators(args.allow_missing_holdout3)
        all_errors.extend(layout_errors)

    # 2. Audit & ingest each study
    studies_out: dict[str, Any] = {}
    present_ids: list[str] = []
    missing_ids: list[str] = []
    totals = {"n_total": 0, "n_ok": 0, "n_timeout": 0, "n_error": 0}

    for spec in STUDY_SPECS:
        study_dir = REPO_ROOT / spec.rel_path

        # Never read or touch holdout3_verification when --allow-missing-holdout3 is active
        if spec.study_id == "holdout3_verification" and args.allow_missing_holdout3:
            missing_ids.append(spec.study_id)
            studies_out[spec.study_id] = {
                "study_id": spec.study_id,
                "path": spec.rel_path,
                "phase": spec.phase,
                "split": spec.expected_split,
                "status": "pending_holdout3_4_1",
                "schema_type": spec.schema_type,
            }
            continue

        if not study_dir.exists() or not (study_dir / "results" / "metrics.json").exists():
            missing_ids.append(spec.study_id)
            all_errors.append(
                f"[{spec.study_id}] Study directory or results/metrics.json missing at {spec.rel_path}"
            )
            studies_out[spec.study_id] = {
                "study_id": spec.study_id,
                "path": spec.rel_path,
                "phase": spec.phase,
                "split": spec.expected_split,
                "status": "missing",
                "schema_type": spec.schema_type,
            }
            continue

        present_ids.append(spec.study_id)
        nb_audit, nb_errs, nb_warns = audit_notebook(
            spec.study_id,
            study_dir / "demo.ipynb",
            strict_stderr_paths=args.strict_stderr_paths,
        )
        all_errors.extend(nb_errs)
        all_warnings.extend(nb_warns)

        file_hashes = collect_file_hashes(study_dir)

        if spec.schema_type == "protocol":
            mj, df, counts, data_errs, data_warns = audit_protocol_study_data(spec, study_dir)
            all_errors.extend(data_errs)
            all_warnings.extend(data_warns)

            if spec.study_id == "synthetic_v04_core":
                built = build_synthetic_v04_core(mj, df)
            elif spec.study_id == "uea_clean":
                built = build_uea_clean(study_dir, mj, df)
            elif spec.study_id == "uea_with_background":
                built = build_uea_with_background(study_dir, mj, df)
            elif spec.study_id == "ucr_representative":
                built = build_ucr_representative(study_dir, mj, df)
            elif spec.study_id == "real_panels":
                built = build_real_panels(study_dir, mj, df)
            elif spec.study_id == "plscan_vs_dbcv_disco":
                built = build_plscan_vs_dbcv_disco(study_dir, mj, df)
            elif spec.study_id == "component_and_fusion_ablation":
                built = build_component_and_fusion_ablation(mj, df)
            elif spec.study_id == "stress_imbalance_and_shifts":
                built = build_stress_imbalance_and_shifts(study_dir, mj, df)
            elif spec.study_id == "high_d_background_collapse_real":
                built = build_high_d_background_collapse(study_dir, mj, df)
            elif spec.study_id == "holdout3_verification":
                built = build_holdout3_verification(study_dir, mj, df)
            else:
                raise ValueError(f"Unhandled protocol study: {spec.study_id}")

            provenance = {
                "git_commit": mj.get("git_commit"),
                "distfuse_version": mj.get("distfuse_version"),
                "protocol_version": mj.get("protocol_version"),
                "created_at_utc": mj.get("created_at_utc"),
                "env": mj.get("env", {}),
                "counts": counts,
                "file_sha256": file_hashes,
            }
            split_value = mj.get("split", spec.expected_split)
        else:
            if spec.study_id == "risk_coverage_abstention":
                built, counts, data_errs, data_warns = audit_and_build_risk_coverage(spec, study_dir)
            elif spec.study_id == "runtime_memory_and_approx_ecdf":
                built, counts, data_errs, data_warns = audit_and_build_scalability(spec, study_dir)
            else:
                raise ValueError(f"Unhandled custom study: {spec.study_id}")
            all_errors.extend(data_errs)
            all_warnings.extend(data_warns)
            pmeta = built.pop("provenance_meta")
            provenance = {
                **pmeta,
                "counts": counts,
                "file_sha256": file_hashes,
            }
            split_value = spec.expected_split

        totals["n_total"] += counts["n_total"]
        totals["n_ok"] += counts["n_ok"]
        totals["n_timeout"] += counts["n_timeout"]
        totals["n_error"] += counts["n_error"]

        studies_out[spec.study_id] = {
            "study_id": spec.study_id,
            "path": spec.rel_path,
            "phase": spec.phase,
            "split": split_value,
            "status": "present",
            "schema_type": spec.schema_type,
            "provenance": provenance,
            "notebook_audit": nb_audit,
            **built,
        }

    holdout3_leak_detected = any("HOLDOUT3 LEAK" in e for e in all_errors)
    mode_label = (
        "complete_12_of_12"
        if len(present_ids) == len(STUDY_SPECS) and not missing_ids
        else f"preliminary_{len(present_ids)}_of_{len(STUDY_SPECS)}"
    )

    master = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repo_provenance": get_repo_provenance(),
        "audit_summary": {
            "mode": mode_label,
            "studies_expected": len(STUDY_SPECS),
            "studies_present": present_ids,
            "studies_missing": missing_ids,
            "n_errors": len(all_errors),
            "n_warnings": len(all_warnings),
            "errors": all_errors,
            "warnings": all_warnings,
            "holdout3_leakage_detected": holdout3_leak_detected,
            "total_runs_audited": totals,
            "layout_validator": layout_results,
        },
        "studies": studies_out,
    }

    clean_master = sanitize_json(master)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(clean_master, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"Audit mode      : {mode_label}")
    print(f"Studies present : {len(present_ids)}/{len(STUDY_SPECS)}")
    print(f"Total runs      : {totals['n_ok']}/{totals['n_total']} ok, {totals['n_timeout']} timeout, {totals['n_error']} error")
    print(f"Holdout3 leaks  : {'YES' if holdout3_leak_detected else '0 (CLEAN)'}")
    print(f"Errors          : {len(all_errors)}")
    print(f"Warnings        : {len(all_warnings)}")
    print(f"Master JSON     : {args.output.relative_to(REPO_ROOT)} ({args.output.stat().st_size:,} bytes)")

    if all_warnings:
        print("\nWarnings:")
        for w in all_warnings:
            print(f"  - [{w['study_id']}] {w['kind']}: {w.get('note', w)}")

    if all_errors:
        print("\nErrors:")
        for err in all_errors:
            print(f"  - {err}")
        return 1

    print("\nOK: All audit checks passed with 0 errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
