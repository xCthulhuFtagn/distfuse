"""Resumable, single-threaded, isolated subprocess benchmark runner.

Implements ``benchmarks/PROTOCOL.md`` §7.1, §7.3, and §7.4:
- Single-threaded BLAS/OpenMP/Numba enforcement (``OPENBLAS_NUM_THREADS=1``,
  ``OMP_NUM_THREADS=1``, ``MKL_NUM_THREADS=1``, ``NUMBA_NUM_THREADS=1``,
  ``threadpoolctl.threadpool_limits(1)``).
- Isolated subprocess execution per run with hard ``timeout_sec`` enforcement
  (default ``600.0``), wall-clock ``runtime_sec``, and peak RSS ``peak_ram_mb``
  measured inside the child process.
- Atomic, resume-safe disk caching keyed by
  ``(dataset_id, bg_type, bg_fraction_target, scale_stress, seed, method_id,
  mode, noise_mode)``.
- Unified ``evaluate_run`` combining ``distfuse.metrics.evaluate`` and
  ``outlier_f_star`` (``arXiv:2602.14855``).
- Exact ``results/metrics.json`` and ``results/summary.csv`` artifact writers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import platform
import resource
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import psutil
import sklearn
from threadpoolctl import threadpool_limits

import distfuse
from distfuse.metrics import evaluate as distfuse_evaluate

from .stats import outlier_f_star

SINGLE_THREAD_ENV: dict[str, str] = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}

VALID_SPLITS = frozenset({"dev", "public", "holdout3"})
VALID_BG_TYPES = frozenset({"none", "ood", "iaaft", "singletons"})
VALID_MODES = frozenset({"unknown_k", "oracle_k"})
VALID_NOISE_MODES = frozenset({"background", "assign", "none"})
VALID_STATUSES = frozenset({"ok", "timeout", "oom", "error", "unavailable"})

METRIC_KEYS: tuple[str, ...] = (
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
    "runtime_sec",
    "peak_ram_mb",
)

SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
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
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def enforce_single_thread_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an environment mapping with BLAS/OMP/Numba pinned to 1 thread."""
    out = dict(os.environ if env is None else env)
    out.update(SINGLE_THREAD_ENV)
    return out


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def _clean_int(val: Any) -> int | None:
    if val is None:
        return None
    return int(val)


def evaluate_run(
    y_true: np.ndarray | list[int] | None,
    labels: np.ndarray | list[int] | None,
    runtime_sec: float | None,
    peak_ram_mb: float | None,
    *,
    status: str = "ok",
) -> dict[str, float | int | None]:
    """Compute all ``PROTOCOL.md`` §7.1 metrics for a single run.

    Whenever ``status != "ok"`` (or ``labels is None``), all quality metrics
    and ``peak_ram_mb`` are set to ``None``; ``runtime_sec`` is preserved when
    provided (e.g., ``timeout_sec`` on timeouts).
    """
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status={status!r}; expected one of {sorted(VALID_STATUSES)}")

    if status != "ok" or labels is None or y_true is None:
        return {
            "ari_all": None,
            "ari_strict": None,
            "ari_signal": None,
            "pair_f1": None,
            "coverage": None,
            "background_f1": None,
            "background_leak": None,
            "abstain_share": None,
            "background_share": None,
            "n_clusters": None,
            "outlier_f_star": None,
            "runtime_sec": _clean_float(runtime_sec),
            "peak_ram_mb": None,
        }

    y_arr = np.asarray(y_true, dtype=np.int64).ravel()
    lbl_arr = np.asarray(labels, dtype=np.int64).ravel()
    if y_arr.shape[0] != lbl_arr.shape[0]:
        raise ValueError(
            f"y_true and labels length mismatch: {y_arr.shape[0]} vs {lbl_arr.shape[0]}"
        )

    ev = distfuse_evaluate(y_arr, lbl_arr)
    f_star = outlier_f_star(y_arr, lbl_arr)

    return {
        "ari_all": _clean_float(ev.get("ari_all")),
        "ari_strict": _clean_float(ev.get("ari_strict")),
        "ari_signal": _clean_float(ev.get("ari_signal")),
        "pair_f1": _clean_float(ev.get("pair_f1")),
        "coverage": _clean_float(ev.get("coverage")),
        "background_f1": _clean_float(ev.get("background_f1")),
        "background_leak": _clean_float(ev.get("background_leak")),
        "abstain_share": _clean_float(ev.get("abstain_share")),
        "background_share": _clean_float(ev.get("background_share")),
        "n_clusters": _clean_int(ev.get("n_clusters")),
        "outlier_f_star": _clean_float(f_star),
        "runtime_sec": _clean_float(runtime_sec),
        "peak_ram_mb": _clean_float(peak_ram_mb),
    }


def make_cache_key(
    dataset_id: str,
    bg_type: str,
    bg_fraction_target: float,
    scale_stress: bool,
    seed: int,
    method_id: str,
    mode: str,
    noise_mode: str,
) -> str:
    """Build deterministic SHA-256 cache key matching PROTOCOL.md run identity."""
    payload = {
        "dataset_id": str(dataset_id),
        "bg_type": str(bg_type),
        "bg_fraction_target": round(float(bg_fraction_target), 8),
        "scale_stress": bool(scale_stress),
        "seed": int(seed),
        "method_id": str(method_id),
        "mode": str(mode),
        "noise_mode": str(noise_mode),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cache_file(cache_dir: Path, cache_key: str) -> Path:
    return cache_dir / f"{cache_key}.json"


def _load_cached_record(cache_dir: Path, cache_key: str) -> dict[str, Any] | None:
    path = _cache_file(cache_dir, cache_key)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and "status" in data and "metrics" in data:
            return data
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _save_cached_record(cache_dir: Path, cache_key: str, record: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = _cache_file(cache_dir, cache_key)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_key}.", suffix=".tmp", dir=cache_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(record, fh, allow_nan=False, indent=2)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _measure_peak_ram_mb() -> float:
    """Measure process peak RSS (high-water mark) in MiB inside child process."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    ru_mb = float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0
    try:
        rss_mb = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        rss_mb = 0.0
    return max(ru_mb, rss_mb)


def _extract_labels(result: Any) -> np.ndarray:
    """Normalize method return value (labels or BaselineResult-like object)."""
    if isinstance(result, np.ndarray):
        return np.asarray(result, dtype=np.int64).ravel()
    if hasattr(result, "labels"):
        return np.asarray(result.labels, dtype=np.int64).ravel()
    if isinstance(result, tuple) and len(result) >= 1:
        return np.asarray(result[0], dtype=np.int64).ravel()
    return np.asarray(result, dtype=np.int64).ravel()


def _invoke_callable(
    method_fn: Callable[..., Any],
    X: np.ndarray,
    *,
    mode: str,
    noise_mode: str,
    n_classes_true: int,
    seed: int,
    method_kwargs: dict[str, Any],
) -> np.ndarray:
    """Invoke a method callable with flexible signature support."""
    import inspect

    sig = inspect.signature(method_fn)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    candidate_kwargs = {
        "mode": mode,
        "noise_mode": noise_mode,
        "n_classes_true": n_classes_true,
        "n_clusters": n_classes_true,
        "seed": seed,
        "random_state": seed,
        **method_kwargs,
    }
    if accepts_varkw:
        call_kwargs = candidate_kwargs
    else:
        call_kwargs = {k: v for k, v in candidate_kwargs.items() if k in params}

    res = method_fn(X, **call_kwargs)
    return _extract_labels(res)


def resolve_registered_method(method_id: str) -> Callable[..., Any]:
    """Resolve a built-in DistFuse or baseline ``method_id`` into a callable.

    Supports DistFuse variants (``distlagfuse*``, ``distlabellagfuse*``)
    and baseline wrappers from ``benchmarks.common.baselines_ts`` and
    ``benchmarks.common.baselines_density``.
    """
    if method_id.startswith("distlagfuse") or method_id.startswith("distlabellagfuse"):
        return _DistFuseAdapter(method_id)

    try:
        from benchmarks.common import baselines_ts

        if method_id in baselines_ts.TS_BASELINE_METHODS:
            return _TSBaselineAdapter(method_id)
    except ImportError:
        pass

    try:
        from benchmarks.common import baselines_density

        if method_id in baselines_density.DENSITY_METHODS:
            return _DensityBaselineAdapter(method_id)
    except ImportError:
        pass

    raise KeyError(f"Unknown method_id={method_id!r}; pass method_fn explicitly or register it")


def _resolve_distfuse_kwargs(
    method_id: str,
    *,
    noise_mode: str = "background",
    **kwargs: Any,
) -> tuple[type, dict[str, Any]]:
    """Parse a DistFuse ``method_id`` into ``(estimator_cls, init_kwargs)``."""
    import inspect

    low = method_id.lower()
    tokens = set(low.split("_"))
    use_label = low.startswith("distlabellagfuse")
    cls = distfuse.DistLabelLagFuse if use_label else distfuse.DistLagFuse

    noise = "assign" if noise_mode in ("assign", "none") else "background"
    init_kwargs: dict[str, Any] = {"noise": noise, "blas_threads": 1}

    # Stage 1 threshold selector mode
    if "plscan_35log" in low or "35log" in tokens:
        init_kwargs["min_cluster_size"] = "plscan_35log"
        init_kwargs["min_samples"] = "plscan_35log"
    elif "plscan" in tokens or "auto" in tokens:
        init_kwargs["min_cluster_size"] = "auto"
        init_kwargs["min_samples"] = "auto"
    elif "a5m" in tokens:
        init_kwargs["min_cluster_size"] = "a5m"
        init_kwargs["min_samples"] = "a5m"

    # PLSCAN persistence measure
    if "size" in tokens:
        init_kwargs["persistence_measure"] = "size"
    elif "dist" in tokens or "distance" in tokens:
        init_kwargs["persistence_measure"] = "distance"

    # Stage 2 auto-tuned lag/denoising
    if "autotune" in tokens or "auto_tune" in low:
        init_kwargs["stage2"] = distfuse.SpearmanDistance(
            lag="auto_tune", denoise_window=7, preprocess=None
        )

    # Stage 1 background rule (only for DistLagFuse; invalid when noise="assign")
    if not use_label:
        if noise == "assign" or "nobg" in tokens:
            init_kwargs["background_rule"] = None
        elif "lr" in tokens:
            init_kwargs["background_rule"] = "LR"
        elif "l" in tokens:
            init_kwargs["background_rule"] = "L"
        elif "r" in tokens:
            init_kwargs["background_rule"] = "R"

    valid_params = set(inspect.signature(cls.__init__).parameters) - {"self"}
    for k, v in kwargs.items():
        if k in valid_params:
            init_kwargs[k] = v

    return cls, init_kwargs


class _DistFuseAdapter:
    """Picklable wrapper around DistFuse estimators for isolated subprocesses."""

    def __init__(self, method_id: str) -> None:
        self.method_id = method_id

    def __call__(
        self,
        X: np.ndarray,
        *,
        noise_mode: str = "background",
        **kwargs: Any,
    ) -> np.ndarray:
        cls, init_kwargs = _resolve_distfuse_kwargs(
            self.method_id, noise_mode=noise_mode, **kwargs
        )
        est = cls(**init_kwargs)
        return np.asarray(est.fit_predict(X), dtype=np.int64)


class _TSBaselineAdapter:
    """Picklable wrapper dispatching to ``benchmarks.common.baselines_ts.run_method``."""

    def __init__(self, method_id: str) -> None:
        self.method_id = method_id

    def __call__(
        self,
        X: np.ndarray,
        *,
        mode: str = "unknown_k",
        noise_mode: str = "background",
        n_classes_true: int | None = None,
        seed: int = 0,
        **kwargs: Any,
    ) -> np.ndarray:
        import inspect

        from benchmarks.common.baselines_ts import run_method

        del noise_mode  # partition baselines do not emit -1 background labels
        k_arg = int(n_classes_true) if mode == "oracle_k" and n_classes_true is not None else None
        valid_params = set(inspect.signature(run_method).parameters)
        call_kw = {k: v for k, v in kwargs.items() if k in valid_params}
        res = run_method(self.method_id, X, k=k_arg, seed=int(seed), **call_kw)
        return _extract_labels(res)


class _DensityBaselineAdapter:
    """Picklable wrapper dispatching to ``benchmarks.common.baselines_density.run_method``."""

    def __init__(self, method_id: str) -> None:
        self.method_id = method_id

    def __call__(
        self,
        X: np.ndarray,
        *,
        mode: str = "unknown_k",
        noise_mode: str = "background",
        n_classes_true: int | None = None,
        seed: int = 0,
        **kwargs: Any,
    ) -> np.ndarray:
        from benchmarks.common.baselines_density import run_method

        del mode, n_classes_true  # density baselines operate strictly in unknown_k mode
        mapped_noise = "assign" if noise_mode in ("assign", "none") else "background"
        res = run_method(
            self.method_id,
            X,
            noise_mode=mapped_noise,
            seed=int(seed),
            **kwargs,
        )
        return _extract_labels(res)


def _worker_entrypoint(req_dir: Path) -> int:
    """Execute one benchmark run inside a fresh single-threaded subprocess."""
    for k, v in SINGLE_THREAD_ENV.items():
        os.environ[k] = v

    req_path = req_dir / "request.pkl"
    method_path = req_dir / "method.pkl"
    x_path = req_dir / "X.npy"
    out_path = req_dir / "output.pkl"

    try:
        with req_path.open("rb") as fh:
            req = pickle.load(fh)
        X = np.load(x_path, allow_pickle=False)
        method_fn = None
        if method_path.exists():
            try:
                with method_path.open("rb") as fh:
                    method_fn = pickle.load(fh)
            except (ModuleNotFoundError, AttributeError):
                method_loc = req.get("method_location")
                if method_loc is not None:
                    import importlib.util

                    m_file, m_name = method_loc
                    spec = importlib.util.spec_from_file_location("_df_method_mod", m_file)
                    if spec is not None and spec.loader is not None:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        obj: Any = mod
                        for attr in m_name.split("."):
                            obj = getattr(obj, attr)
                        method_fn = obj
                if method_fn is None:
                    raise
        if method_fn is None:
            method_fn = resolve_registered_method(req["method_id"])

        with threadpool_limits(limits=1):
            t0 = time.perf_counter()
            labels = _invoke_callable(
                method_fn,
                X,
                mode=req["mode"],
                noise_mode=req["noise_mode"],
                n_classes_true=req["n_classes_true"],
                seed=req["seed"],
                method_kwargs=req.get("method_kwargs") or {},
            )
            runtime_sec = time.perf_counter() - t0
            peak_ram_mb = _measure_peak_ram_mb()

        payload = {
            "status": "ok",
            "labels": np.asarray(labels, dtype=np.int64).ravel(),
            "runtime_sec": float(runtime_sec),
            "peak_ram_mb": float(peak_ram_mb),
            "error_message": None,
        }
    except MemoryError as exc:
        payload = {
            "status": "oom",
            "labels": None,
            "runtime_sec": None,
            "peak_ram_mb": None,
            "error_message": f"MemoryError: {exc}",
        }
    except Exception as exc:
        payload = {
            "status": "error",
            "labels": None,
            "runtime_sec": None,
            "peak_ram_mb": None,
            "error_message": f"{type(exc).__name__}: {exc}",
        }

    with out_path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return 0


def _validate_run_enums(
    split: str, bg_type: str, mode: str, noise_mode: str
) -> None:
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split={split!r}; expected one of {sorted(VALID_SPLITS)}")
    if bg_type not in VALID_BG_TYPES:
        raise ValueError(f"Invalid bg_type={bg_type!r}; expected one of {sorted(VALID_BG_TYPES)}")
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode={mode!r}; expected one of {sorted(VALID_MODES)}")
    if noise_mode not in VALID_NOISE_MODES:
        raise ValueError(
            f"Invalid noise_mode={noise_mode!r}; expected one of {sorted(VALID_NOISE_MODES)}"
        )


def run_single_isolated(
    *,
    X: np.ndarray,
    y_true: np.ndarray,
    dataset_id: str,
    split: str,
    method_id: str,
    method_fn: Callable[..., Any] | None = None,
    method_kwargs: dict[str, Any] | None = None,
    bg_type: str = "none",
    bg_fraction_target: float = 0.0,
    n_bg_target: int | None = None,
    scale_stress: bool = False,
    seed: int = 0,
    mode: str = "unknown_k",
    noise_mode: str = "background",
    timeout_sec: float = 600.0,
    cache_dir: str | Path | None = None,
    save_labels_dir: str | Path | None = None,
    rerun_errors: bool = False,
    status_override: str | None = None,
    error_override: str | None = None,
) -> dict[str, Any]:
    """Run one method on one dataset configuration in an isolated subprocess.

    Provides resume-safe disk caching, single-threaded BLAS/OMP/Numba
    isolation, hard ``timeout_sec`` enforcement, peak RAM measurement, and
    ``PROTOCOL.md`` §7.4 record formatting.
    """
    _validate_run_enums(split, bg_type, mode, noise_mode)

    X_arr = np.asarray(X)
    y_arr = np.asarray(y_true, dtype=np.int64).ravel()
    if X_arr.ndim == 2:
        X_arr = X_arr[:, :, np.newaxis]
    if X_arr.ndim != 3:
        raise ValueError(f"Expected X with shape (N, T, D) or (N, T), got {X_arr.shape}")

    n_total, length, n_channels = map(int, X_arr.shape)
    if y_arr.shape[0] != n_total:
        raise ValueError(f"X rows ({n_total}) != len(y_true) ({y_arr.shape[0]})")

    n_sig = int(np.sum(y_arr >= 0))
    n_bg_actual = int(np.sum(y_arr < 0))
    n_bg_t = (
        int(n_bg_target)
        if n_bg_target is not None
        else int(round(n_sig * bg_fraction_target / (1.0 - bg_fraction_target)))
        if 0.0 < bg_fraction_target < 1.0
        else n_bg_actual
    )
    bg_frac_actual = float(n_bg_actual / n_total) if n_total > 0 else 0.0
    n_classes_true = int(np.unique(y_arr[y_arr >= 0]).size)

    cache_path = Path(cache_dir) if cache_dir is not None else None
    cache_key = make_cache_key(
        dataset_id=dataset_id,
        bg_type=bg_type,
        bg_fraction_target=bg_fraction_target,
        scale_stress=scale_stress,
        seed=seed,
        method_id=method_id,
        mode=mode,
        noise_mode=noise_mode,
    )

    if cache_path is not None:
        cached = _load_cached_record(cache_path, cache_key)
        if cached is not None:
            if not rerun_errors or cached.get("status") == "ok":
                return cached

    if status_override is not None:
        if status_override not in VALID_STATUSES:
            raise ValueError(f"Invalid status_override={status_override!r}")
        status = status_override
        error_message = error_override
        labels = None
        runtime_sec = float(timeout_sec) if status == "timeout" else None
        peak_ram_mb = None
    else:
        labels = None
        runtime_sec = None
        peak_ram_mb = None
        error_message = None

        with tempfile.TemporaryDirectory(prefix="df_run_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            np.save(tmp_dir / "X.npy", X_arr, allow_pickle=False)
            method_location: tuple[str, str] | None = None
            if method_fn is not None:
                mod_name = getattr(method_fn, "__module__", None)
                qualname = getattr(method_fn, "__qualname__", None)
                mod_obj = sys.modules.get(mod_name) if mod_name else None
                mod_file = getattr(mod_obj, "__file__", None) if mod_obj else None
                if mod_file and qualname and "<locals>" not in qualname:
                    method_location = (os.path.abspath(mod_file), str(qualname))
                with (tmp_dir / "method.pkl").open("wb") as fh:
                    pickle.dump(method_fn, fh, protocol=pickle.HIGHEST_PROTOCOL)

            req = {
                "method_id": method_id,
                "method_location": method_location,
                "method_kwargs": dict(method_kwargs or {}),
                "mode": mode,
                "noise_mode": noise_mode,
                "n_classes_true": n_classes_true,
                "seed": int(seed),
            }
            with (tmp_dir / "request.pkl").open("wb") as fh:
                pickle.dump(req, fh, protocol=pickle.HIGHEST_PROTOCOL)

            child_env = enforce_single_thread_env()
            py_path = child_env.get("PYTHONPATH", "")
            repo_str = str(_REPO_ROOT)
            if repo_str not in py_path.split(os.pathsep):
                child_env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{py_path}" if py_path else repo_str

            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "benchmarks.common.runner",
                        "--worker",
                        str(tmp_dir),
                    ],
                    env=child_env,
                    cwd=str(_REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=float(timeout_sec),
                    check=False,
                )
                out_file = tmp_dir / "output.pkl"
                if out_file.exists():
                    with out_file.open("rb") as fh:
                        out = pickle.load(fh)
                    status = out["status"]
                    labels = out["labels"]
                    runtime_sec = out["runtime_sec"]
                    peak_ram_mb = out["peak_ram_mb"]
                    error_message = out["error_message"]
                else:
                    stderr_tail = (proc.stderr or "").strip()[-500:]
                    if proc.returncode in (-9, 137) or "MemoryError" in stderr_tail:
                        status = "oom"
                    else:
                        status = "error"
                    error_message = (
                        f"Child exited with code {proc.returncode}: {stderr_tail}"
                    )
            except subprocess.TimeoutExpired:
                status = "timeout"
                runtime_sec = float(timeout_sec)
                peak_ram_mb = None
                error_message = f"Timeout > {timeout_sec:g}s"

    metrics = evaluate_run(
        y_arr,
        labels,
        runtime_sec,
        peak_ram_mb,
        status=status,
    )

    if save_labels_dir is not None and status == "ok" and labels is not None:
        lbl_dir = Path(save_labels_dir)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        np.save(lbl_dir / f"{cache_key}.npy", labels, allow_pickle=False)

    record: dict[str, Any] = {
        "dataset_id": str(dataset_id),
        "split": str(split),
        "n_sig": n_sig,
        "n_bg_target": n_bg_t,
        "n_bg_actual": n_bg_actual,
        "n_total": n_total,
        "length": length,
        "n_channels": n_channels,
        "n_classes_true": n_classes_true,
        "bg_type": str(bg_type),
        "bg_fraction_target": float(bg_fraction_target),
        "bg_fraction_actual": round(bg_frac_actual, 6),
        "scale_stress": bool(scale_stress),
        "seed": int(seed),
        "method_id": str(method_id),
        "mode": str(mode),
        "noise_mode": str(noise_mode),
        "status": status,
        "error_message": error_message,
        "metrics": metrics,
    }

    if cache_path is not None:
        _save_cached_record(cache_path, cache_key, record)

    return record


def compute_aggregates(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute per-(method_id, mode, bg_type, bg_fraction_target) summaries."""
    groups: dict[tuple[str, str, str, float], list[dict[str, Any]]] = {}
    for rec in records:
        key = (
            str(rec["method_id"]),
            str(rec["mode"]),
            str(rec["bg_type"]),
            float(rec["bg_fraction_target"]),
        )
        groups.setdefault(key, []).append(rec)

    aggregates: list[dict[str, Any]] = []
    for (method_id, mode, bg_type, bg_fraction_target), items in sorted(groups.items()):
        n_total_runs = len(items)
        n_completed = sum(1 for r in items if r.get("status") == "ok")
        n_timeout = sum(1 for r in items if r.get("status") == "timeout")
        n_error = sum(
            1 for r in items if r.get("status") in ("error", "oom", "unavailable")
        )

        ari_vals = [
            float(r["metrics"]["ari_all"])
            for r in items
            if r.get("status") == "ok" and r["metrics"].get("ari_all") is not None
        ]
        if ari_vals:
            arr = np.asarray(ari_vals, dtype=np.float64)
            ari_median: float | None = float(np.median(arr))
            q75, q25 = np.percentile(arr, [75.0, 25.0])
            ari_iqr: float | None = float(q75 - q25)
        else:
            ari_median = None
            ari_iqr = None

        aggregates.append(
            {
                "group_by": {
                    "method_id": method_id,
                    "mode": mode,
                    "bg_type": bg_type,
                    "bg_fraction_target": bg_fraction_target,
                },
                "n_total_runs": n_total_runs,
                "n_completed": n_completed,
                "n_timeout": n_timeout,
                "n_error": n_error,
                "ari_all_median": ari_median,
                "ari_all_iqr": ari_iqr,
            }
        )
    return aggregates


def apply_timeout_cap(
    records: Iterable[dict[str, Any]],
    max_runtime_sec: float,
) -> list[dict[str, Any]]:
    """Return a normalized copy of records capped at ``max_runtime_sec``.

    Does not mutate input record dicts or cached files on disk.
    """
    cap = float(max_runtime_sec)
    cap_msg = f"Timeout > {cap:g}s"
    normalized: list[dict[str, Any]] = []
    for rec in records:
        new_rec = dict(rec)
        raw_metrics = rec.get("metrics") or {}
        rt = raw_metrics.get("runtime_sec")
        status = rec.get("status")
        if status == "ok" and rt is not None and float(rt) > cap:
            new_rec["status"] = "timeout"
            new_rec["error_message"] = cap_msg
            new_rec["metrics"] = {
                k: (cap if k == "runtime_sec" else None) for k in raw_metrics
            }
        elif status == "timeout" and rt is not None and float(rt) > cap:
            new_rec["error_message"] = cap_msg
            new_metrics = dict(raw_metrics)
            new_metrics["runtime_sec"] = cap
            new_rec["metrics"] = new_metrics
        elif rec.get("metrics") is not None:
            new_rec["metrics"] = dict(raw_metrics)
        normalized.append(new_rec)
    return normalized


def _git_short_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(_REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _sanitize_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Enforce PROTOCOL.md §7.4 null invariants on a record copy."""
    out = dict(rec)
    status = out.get("status", "error")
    m = dict(out.get("metrics") or {})
    if status != "ok":
        rt = _clean_float(m.get("runtime_sec"))
        sanitized_m = {k: None for k in METRIC_KEYS}
        sanitized_m["runtime_sec"] = rt
    else:
        sanitized_m = {
            k: (_clean_int(m.get(k)) if k == "n_clusters" else _clean_float(m.get(k)))
            for k in METRIC_KEYS
        }
    out["metrics"] = sanitized_m
    return out


def write_metrics_json(
    path: str | Path,
    records: list[dict[str, Any]],
    *,
    benchmark_id: str,
    split: str,
    outer_workers: int = 1,
    timeout_sec: float = 600.0,
    aggregates: list[dict[str, Any]] | None = None,
) -> Path:
    """Write ``results/metrics.json`` conforming strictly to ``PROTOCOL.md`` §7.4."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split={split!r}; expected one of {sorted(VALID_SPLITS)}")

    clean_records = [_sanitize_record(r) for r in records]
    agg = compute_aggregates(clean_records) if aggregates is None else aggregates

    payload = {
        "schema_version": "1.0",
        "protocol_version": "1.0-freeze",
        "benchmark_id": str(benchmark_id),
        "split": str(split),
        "distfuse_version": str(getattr(distfuse, "__version__", "unknown")),
        "git_commit": _git_short_commit(),
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "env": {
            "python": platform.python_version(),
            "scikit_learn": str(sklearn.__version__),
            "blas_threads": 1,
            "outer_workers": int(outer_workers),
            "timeout_sec": float(timeout_sec),
        },
        "records": clean_records,
        "aggregates": agg,
    }

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    return target


def write_summary_csv(
    path: str | Path,
    records: list[dict[str, Any]],
    *,
    benchmark_id: str | None = None,
) -> Path:
    """Write ``results/summary.csv`` with the exact ``PROTOCOL.md`` §7.4 column order."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SUMMARY_CSV_COLUMNS))
        writer.writeheader()
        for raw_rec in records:
            rec = _sanitize_record(raw_rec)
            m = rec["metrics"]
            row: dict[str, Any] = {
                "benchmark_id": str(benchmark_id if benchmark_id is not None else rec.get("benchmark_id", "")),
                "split": rec["split"],
                "dataset_id": rec["dataset_id"],
                "n_sig": rec["n_sig"],
                "n_bg_actual": rec["n_bg_actual"],
                "n_total": rec["n_total"],
                "length": rec["length"],
                "n_channels": rec["n_channels"],
                "n_classes_true": rec["n_classes_true"],
                "bg_type": rec["bg_type"],
                "bg_fraction_target": rec["bg_fraction_target"],
                "bg_fraction_actual": rec["bg_fraction_actual"],
                "scale_stress": rec["scale_stress"],
                "seed": rec["seed"],
                "method_id": rec["method_id"],
                "mode": rec["mode"],
                "noise_mode": rec["noise_mode"],
                "status": rec["status"],
            }
            for col in SUMMARY_CSV_COLUMNS[18:]:
                val = m.get(col)
                row[col] = "" if val is None else val
            writer.writerow(row)
    return target


def _run_task_dict(task: dict[str, Any]) -> dict[str, Any]:
    return run_single_isolated(**task)


class BenchmarkRunner:
    """High-level coordinator for cached, resumable benchmark execution."""

    def __init__(
        self,
        *,
        benchmark_id: str,
        split: str,
        cache_dir: str | Path | None = None,
        timeout_sec: float = 600.0,
        outer_workers: int = 1,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split={split!r}")
        self.benchmark_id = str(benchmark_id)
        self.split = str(split)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.timeout_sec = float(timeout_sec)
        self.outer_workers = max(1, int(outer_workers))

    def run_one(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("split", self.split)
        kwargs.setdefault("cache_dir", self.cache_dir)
        kwargs.setdefault("timeout_sec", self.timeout_sec)
        return run_single_isolated(**kwargs)

    def run_many(self, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Execute a list of ``run_single_isolated`` task dicts."""
        prepared: list[dict[str, Any]] = []
        for t in tasks:
            item = dict(t)
            item.setdefault("split", self.split)
            item.setdefault("cache_dir", self.cache_dir)
            item.setdefault("timeout_sec", self.timeout_sec)
            prepared.append(item)

        if self.outer_workers <= 1 or len(prepared) <= 1:
            return [_run_task_dict(t) for t in prepared]

        results: list[dict[str, Any] | None] = [None] * len(prepared)
        with ProcessPoolExecutor(max_workers=self.outer_workers) as pool:
            futs = {pool.submit(_run_task_dict, t): idx for idx, t in enumerate(prepared)}
            for fut in as_completed(futs):
                results[futs[fut]] = fut.result()
        return [r for r in results if r is not None]

    def save_artifacts(
        self,
        out_dir: str | Path,
        records: list[dict[str, Any]],
    ) -> tuple[Path, Path]:
        out_path = Path(out_dir)
        json_path = write_metrics_json(
            out_path / "metrics.json",
            records,
            benchmark_id=self.benchmark_id,
            split=self.split,
            outer_workers=self.outer_workers,
            timeout_sec=self.timeout_sec,
        )
        csv_path = write_summary_csv(
            out_path / "summary.csv",
            records,
            benchmark_id=self.benchmark_id,
        )
        return json_path, csv_path


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DistFuse isolated benchmark worker")
    parser.add_argument("--worker", type=Path, required=True, help="Request directory")
    args = parser.parse_args(argv)
    return _worker_entrypoint(args.worker)


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "BenchmarkRunner",
    "METRIC_KEYS",
    "SINGLE_THREAD_ENV",
    "SUMMARY_CSV_COLUMNS",
    "VALID_BG_TYPES",
    "VALID_MODES",
    "VALID_NOISE_MODES",
    "VALID_SPLITS",
    "VALID_STATUSES",
    "apply_timeout_cap",
    "compute_aggregates",
    "enforce_single_thread_env",
    "evaluate_run",
    "make_cache_key",
    "resolve_registered_method",
    "run_single_isolated",
    "write_metrics_json",
    "write_summary_csv",
]
