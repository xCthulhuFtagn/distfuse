"""Deterministic dataset loaders and frozen protocol constants for DistFuse benchmarks.

Implements ``benchmarks/PROTOCOL.md`` §1–§5:
- Exact frozen dataset splits, donor pools, and synthetic/injection seeds.
- Strict ``holdout3`` anti-leakage guard raising ``PermissionError`` by default.
- Unified UEA/UCR loading via ``aeon.datasets.load_classification`` with
  ``[TRAIN; TEST]`` concatenation, ``(N, T, D) float32`` canonical layout,
  finite-value linear interpolation (all-NaN -> 0.0), variable-length handling,
  and ``.npz`` caching under ``benchmarks/data/cache/``.
- Real-world panel loaders for S&P 500 and BDG2, plus an availability helper
  for optional business/energy panels (Berka, Rossmann, Low Carbon London).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "benchmarks" / "data"
DEFAULT_CACHE_DIR = DEFAULT_DATA_DIR / "cache"
DEFAULT_AEON_DIR = DEFAULT_DATA_DIR / "aeon"
LEGACY_BENCH_DATA_DIR = REPO_ROOT / "experiments" / "benchmarks" / "data"

# ---------------------------------------------------------------------------
# Frozen protocol constants (benchmarks/PROTOCOL.md verbatim)
# ---------------------------------------------------------------------------

MIN_LENGTH: int = 34
MIN_SAMPLES_PUBLIC: int = 40
MIN_SAMPLES_HOLDOUT3: int = 60

UEA_EXCLUDED: tuple[str, ...] = (
    "AtrialFibrillation",
    "StandWalkJump",
    "PenDigits",
    "RacketSports",
    "JapaneseVowels",
    "InsectWingbeat",
)

UEA_PUBLIC_CORE: tuple[str, ...] = (
    "BasicMotions",
    "Libras",
    "Handwriting",
    "UWaveGestureLibrary",
    "EthanolConcentration",
    "Cricket",
    "SelfRegulationSCP1",
    "SelfRegulationSCP2",
    "ArticularyWordRecognition",
    "PhonemeSpectra",
    "NATOPS",
    "MotorImagery",
    "CharacterTrajectories",
    "SpokenArabicDigits",
)

UEA_PUBLIC_EXTREME: tuple[str, ...] = (
    "FaceDetection",
    "PEMS-SF",
    "DuckDuckGeese",
    "EigenWorms",
)

UEA_PUBLIC: tuple[str, ...] = UEA_PUBLIC_CORE + UEA_PUBLIC_EXTREME

UEA_HOLDOUT3: tuple[str, ...] = (
    "Epilepsy",
    "ERing",
    "LSST",
    "HandMovementDirection",
    "FingerMovements",
    "Heartbeat",
)

UEA_PUBLIC_OOD_DONOR: dict[str, str] = {
    "BasicMotions": "SelfRegulationSCP1",
    "Libras": "EthanolConcentration",
    "Handwriting": "EthanolConcentration",
    "UWaveGestureLibrary": "SelfRegulationSCP1",
    "EthanolConcentration": "Handwriting",
    "Cricket": "SelfRegulationSCP1",
    "SelfRegulationSCP1": "Cricket",
    "SelfRegulationSCP2": "ArticularyWordRecognition",
    "ArticularyWordRecognition": "PhonemeSpectra",
    "PhonemeSpectra": "NATOPS",
    "NATOPS": "MotorImagery",
    "MotorImagery": "FaceDetection",
    "CharacterTrajectories": "SelfRegulationSCP1",
    "SpokenArabicDigits": "NATOPS",
    "FaceDetection": "PEMS-SF",
    "PEMS-SF": "DuckDuckGeese",
    "DuckDuckGeese": "PEMS-SF",
    "EigenWorms": "SelfRegulationSCP1",
}

UEA_HOLDOUT3_OOD_DONOR: dict[str, str] = {
    "Epilepsy": "Blink",
    "ERing": "Blink",
    "LSST": "MotionSenseHAR",
    "HandMovementDirection": "MotionSenseHAR",
    "FingerMovements": "MindReading",
    "Heartbeat": "MindReading",
}

UEA_EQUAL_LENGTH_VARIANTS: tuple[str, ...] = (
    "CharacterTrajectories",
    "SpokenArabicDigits",
)

UCR_PUBLIC: tuple[str, ...] = (
    "ACSF1",
    "OSULeaf",
    "ArrowHead",
    "GunPoint",
    "SyntheticControl",
    "ElectricDevices",
    "PowerCons",
    "LargeKitchenAppliances",
    "SmallKitchenAppliances",
    "RefrigerationDevices",
    "ScreenType",
    "TwoPatterns",
    "CBF",
    "ECG5000",
    "ShapesAll",
    "FiftyWords",
    "NonInvasiveFetalECGThorax1",
    "Phoneme",
    "Adiac",
    "SwedishLeaf",
    "FaceAll",
    "CricketX",
    "EOGHorizontalSignal",
    "InsectWingbeatSound",
    "Mallat",
    "UWaveGestureLibraryX",
    "Plane",
    "SemgHandMovementCh2",
    "Beef",
    "Trace",
    "BME",
    "StarLightCurves",
    "Strawberry",
    "Wafer",
)

UCR_HOLDOUT3: tuple[str, ...] = (
    "MedicalImages",
    "ChlorineConcentration",
    "Ham",
    "Fish",
    "Earthquakes",
    "Haptics",
)

DONORS_UCR_PUBLIC: tuple[str, ...] = (
    "CinCECGTorso",
    "FordA",
    "FordB",
    "HandOutlines",
    "InlineSkate",
    "Lightning2",
    "Lightning7",
    "MoteStrain",
    "OliveOil",
    "Rock",
    "Symbols",
    "Yoga",
)

SINGLETON_EXTRA_PUBLIC: tuple[str, ...] = (
    "PigAirwayPressure",
    "Crop",
    "ProximalPhalanxTW",
    "DistalPhalanxTW",
    "MiddlePhalanxTW",
    "MixedShapesSmallTrain",
    "Worms",
    "FaceFour",
    "InsectEPGRegularTrain",
    "FreezerRegularTrain",
    "PhalangesOutlinesCorrect",
    "SonyAIBORobotSurface1",
)

DONORS_UCR_HOLDOUT3: tuple[str, ...] = (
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
)

SINGLETON_EXTRA_HOLDOUT3: tuple[str, ...] = (
    "UMD",
    "SmoothSubspace",
    "Computers",
    "HouseTwenty",
    "Wine",
    "ToeSegmentation2",
    "Chinatown",
    "ItalyPowerDemand",
)

DONORS_UEA_HOLDOUT3: tuple[str, ...] = (
    "Blink",
    "MotionSenseHAR",
    "MindReading",
    "CounterMovementJump",
    "EyesOpenShut",
)

SYNTH_DEV_SEEDS: tuple[int, ...] = (202611001, 202611002, 202611003, 202611004, 202611005)
SYNTH_HOLDOUT3_SEEDS: tuple[int, ...] = (202699001, 202699002, 202699003, 202699004, 202699005)

INJECTION_SEEDS_PUBLIC: tuple[int, ...] = (101, 202, 303)
INJECTION_SEEDS_HOLDOUT3: tuple[int, ...] = (901, 902, 903)

SCALE_SEED_PUBLIC: int = 404
SCALE_SEED_HOLDOUT3: int = 904

HOLDOUT3_DATASETS: frozenset[str] = (
    frozenset(UEA_HOLDOUT3)
    | frozenset(UCR_HOLDOUT3)
    | frozenset(DONORS_UCR_HOLDOUT3)
    | frozenset(SINGLETON_EXTRA_HOLDOUT3)
    | frozenset(DONORS_UEA_HOLDOUT3)
)
_HOLDOUT3_CASEFOLD: frozenset[str] = frozenset(name.casefold() for name in HOLDOUT3_DATASETS)

PUBLIC_DATASETS: frozenset[str] = (
    frozenset(UEA_PUBLIC)
    | frozenset(UCR_PUBLIC)
    | frozenset(DONORS_UCR_PUBLIC)
    | frozenset(SINGLETON_EXTRA_PUBLIC)
)

_SP500_PRICES_URL = "https://raw.githubusercontent.com/CNuge/kaggle-code/master/stock_data/individual_stocks_5yr.zip"
_SP500_CONSTITUENTS_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
_BDG2_BASE_URL = "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data"

_OPTIONAL_PANELS: dict[str, dict[str, str]] = {
    "berka": {
        "name": "Berka",
        "url": "https://relational.fel.cvut.cz/dataset/Financial",
        "reason": "Requires external relational DB / Kaggle mirror access; not hosted on GitHub open raw.",
    },
    "rossmann": {
        "name": "Rossmann",
        "url": "https://github.com/juniorcl/rossman-store-sales",
        "reason": "No verified local copy; optional GitHub/Kaggle mirror not pre-cached.",
    },
    "low carbon london": {
        "name": "Low Carbon London",
        "url": "https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households",
        "reason": "London Datastore archive requires external download; not pre-cached.",
    },
}


@dataclass
class DatasetBundle:
    """Canonical benchmark dataset container.

    Attributes
    ----------
    name : str
        Dataset identifier.
    X : np.ndarray
        Time-series panel of shape ``(N, T, D)`` and dtype ``np.float32``.
    y : np.ndarray
        Integer class labels of shape ``(N,)`` and dtype ``np.int64``.
        Unlabeled entries (if any in real panels) are encoded as ``-1``.
    split : str
        Protocol split: ``"public"``, ``"holdout3"``, ``"excluded"``, or ``"custom"``.
    meta : dict[str, Any]
        Metadata dictionary (dimensions, class names, NaN counts, source, etc.).
    """

    name: str
    X: np.ndarray
    y: np.ndarray
    split: str
    meta: dict[str, Any] = field(default_factory=dict)


def assert_not_holdout3(name: str, *, allow_holdout3: bool = False) -> None:
    """Enforce the strict anti-leakage guard for ``holdout3`` datasets and donors.

    Raises
    ------
    PermissionError
        If ``name`` belongs to any ``holdout3`` dataset or donor split while
        ``allow_holdout3`` is ``False``.
    """
    if allow_holdout3:
        return
    if name in HOLDOUT3_DATASETS or name.casefold() in _HOLDOUT3_CASEFOLD:
        raise PermissionError(
            f"Access to holdout3 dataset/donor '{name}' is blocked while allow_holdout3=False "
            "(PROTOCOL.md §1.2)."
        )


def _infer_split(name: str) -> str:
    if name in HOLDOUT3_DATASETS or name.casefold() in _HOLDOUT3_CASEFOLD:
        return "holdout3"
    if name in UEA_EXCLUDED:
        return "excluded"
    if name in PUBLIC_DATASETS or name in ("S&P 500", "BDG2"):
        return "public"
    return "custom"


def clean_nonfinite(X: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Interpolate non-finite entries per ``(i, d)`` channel with edge hold.

    Per ``PROTOCOL.md`` §2.5:
    - If every sample in a channel ``(i, d)`` is non-finite, fill with ``0.0``.
    - Otherwise linearly interpolate across finite indices with edge hold.

    Returns
    -------
    X_clean : np.ndarray
        Finite ``np.float32`` array of shape ``(N, T, D)``.
    n_all_nan_channels : int
        Count of ``(i, d)`` channels that had no finite samples.
    n_interpolated_channels : int
        Count of ``(i, d)`` channels repaired via linear interpolation.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (N, T, D), got shape {arr.shape}")

    if np.isfinite(arr).all():
        return arr.astype(np.float32, copy=False), 0, 0

    out = arr.copy()
    n_samples, length, n_channels = out.shape
    idx = np.arange(length, dtype=np.float64)
    n_all_nan = 0
    n_interp = 0

    for i in range(n_samples):
        for d in range(n_channels):
            col = out[i, :, d]
            finite_mask = np.isfinite(col)
            if finite_mask.all():
                continue
            if not finite_mask.any():
                out[i, :, d] = 0.0
                n_all_nan += 1
            else:
                out[i, :, d] = np.interp(idx, idx[finite_mask], col[finite_mask])
                n_interp += 1

    out_f32 = out.astype(np.float32)
    if not np.isfinite(out_f32).all():
        raise RuntimeError("Non-finite values remain after clean_nonfinite()")
    return out_f32, n_all_nan, n_interp


def resample_series_length(X: np.ndarray, target_length: int) -> np.ndarray:
    """Linearly resample a ``(N, T_src, D)`` array to ``(N, target_length, D)``."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array (N, T, D), got shape {arr.shape}")
    if target_length < 1:
        raise ValueError(f"target_length must be >= 1, got {target_length}")

    n_samples, t_src, n_channels = arr.shape
    if t_src == target_length:
        return arr.astype(np.float32, copy=False)

    src_grid = np.arange(t_src, dtype=np.float64)
    dst_grid = np.linspace(0.0, float(max(t_src - 1, 0)), target_length, dtype=np.float64)
    out = np.empty((n_samples, target_length, n_channels), dtype=np.float32)
    for i in range(n_samples):
        for d in range(n_channels):
            out[i, :, d] = np.interp(dst_grid, src_grid, arr[i, :, d]).astype(np.float32)
    return out


def _read_ts_file(path: Path) -> tuple[list[np.ndarray] | np.ndarray, np.ndarray]:
    """Read a TSML ``.ts`` file into ``(X_n_d_t, y_str)``."""
    rows: list[list[list[float]]] = []
    labels: list[str] = []
    in_data = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("@data"):
            in_data = True
            continue
        if not in_data or line.startswith("@"):
            continue
        *dims, label = line.split(":")
        series_dims = [
            [float(v) if v not in ("?", "NaN", "nan") else np.nan for v in dim_str.split(",")]
            for dim_str in dims
        ]
        rows.append(series_dims)
        labels.append(label)

    lengths = {len(ch) for row in rows for ch in row}
    if len(lengths) == 1:
        return np.asarray(rows, dtype=np.float64), np.asarray(labels)
    ragged = [np.asarray(row, dtype=np.float64) for row in rows]
    return ragged, np.asarray(labels)


def _clean_and_normalize_raw_collection(
    X_raw: Any,
    y_raw: Sequence[Any] | np.ndarray,
    *,
    name: str,
    equal_length_used: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Convert raw ``aeon`` output ``(N, D, T)`` or ragged list into ``(N, T, D) float32``."""
    resampled_variable = False
    n_all_nan_total = 0
    n_interp_total = 0

    if isinstance(X_raw, np.ndarray) and X_raw.ndim == 3 and X_raw.dtype != object:
        # aeon returns (N, D, T) -> transpose to canonical (N, T, D)
        X_ntd = np.transpose(X_raw, (0, 2, 1))
        X_clean, n_all_nan_total, n_interp_total = clean_nonfinite(X_ntd)
    else:
        # Variable-length list of (D, T_i) arrays -> clean each, then resample to T_target
        series_list = [np.asarray(item, dtype=np.float64) for item in X_raw]
        if not series_list:
            raise ValueError(f"Dataset '{name}' returned 0 series.")
        norm_list = []
        lengths = []
        for s in series_list:
            if s.ndim == 1:
                s = s[None, :]
            # (D, T_i) -> (1, T_i, D)
            s_clean, a_nan, i_nan = clean_nonfinite(np.transpose(s, (1, 0))[None, :, :])
            n_all_nan_total += a_nan
            n_interp_total += i_nan
            norm_list.append(s_clean)
            lengths.append(s_clean.shape[1])

        max_len = max(lengths)
        med_len = int(np.median(lengths))
        t_target = int(np.clip(med_len, MIN_LENGTH, max_len))
        resampled_variable = True
        X_clean = np.concatenate([resample_series_length(s_arr, t_target) for s_arr in norm_list], axis=0)

    y_codes_raw, class_uniques = pd.factorize(np.asarray(y_raw), sort=True)
    y = np.asarray(y_codes_raw, dtype=np.int64)
    class_names = [str(c) for c in class_uniques]

    meta_extra: dict[str, Any] = {
        "n_samples": int(X_clean.shape[0]),
        "length": int(X_clean.shape[1]),
        "n_channels": int(X_clean.shape[2]),
        "n_classes": int(len(class_names)),
        "class_names": class_names,
        "n_all_nan_channels": int(n_all_nan_total),
        "n_interpolated_channels": int(n_interp_total),
        "load_equal_length": bool(equal_length_used),
        "resampled_variable_length": bool(resampled_variable),
    }
    return X_clean, y, class_names, meta_extra


def _load_from_aeon_or_fallback(
    name: str,
    *,
    aeon_dir: Path,
    load_equal_length: bool,
) -> tuple[Any, np.ndarray, dict[str, Any], bool, str]:
    """Load raw dataset from ``aeon`` (with local ``.ts`` fallback if offline)."""
    from aeon.datasets import load_classification

    aeon_dir.mkdir(parents=True, exist_ok=True)
    try:
        X_raw, y_raw, aeon_meta = load_classification(
            name,
            split=None,
            extract_path=str(aeon_dir),
            return_metadata=True,
            load_equal_length=load_equal_length,
        )
        # If variable length and equal-length wasn't tried yet, try load_equal_length=True per §2.6
        if not load_equal_length and (
            not isinstance(X_raw, np.ndarray) or X_raw.ndim != 3 or X_raw.dtype == object
        ):
            try:
                X_eq, y_eq, meta_eq = load_classification(
                    name,
                    split=None,
                    extract_path=str(aeon_dir),
                    return_metadata=True,
                    load_equal_length=True,
                )
                if isinstance(X_eq, np.ndarray) and X_eq.ndim == 3 and X_eq.shape[2] >= MIN_LENGTH:
                    return X_eq, y_eq, dict(meta_eq), True, "aeon"
            except Exception:
                pass
        return X_raw, y_raw, dict(aeon_meta), load_equal_length, "aeon"
    except Exception as exc:
        # Check legacy local .ts fallback (experiments/benchmarks/data/ucr/)
        for candidate_dir in (LEGACY_BENCH_DATA_DIR / "ucr", aeon_dir / name):
            train_ts = candidate_dir / f"{name}_TRAIN.ts"
            test_ts = candidate_dir / f"{name}_TEST.ts"
            if train_ts.exists() and test_ts.exists():
                X_tr, y_tr = _read_ts_file(train_ts)
                X_te, y_te = _read_ts_file(test_ts)
                if isinstance(X_tr, np.ndarray) and isinstance(X_te, np.ndarray):
                    X_comb = np.concatenate([X_tr, X_te], axis=0)
                else:
                    X_comb = list(X_tr) + list(X_te)
                y_comb = np.concatenate([y_tr, y_te], axis=0)
                return X_comb, y_comb, {"problemname": name.lower()}, False, "local_ts"
        raise RuntimeError(f"Failed to load dataset '{name}' via aeon or local fallback: {exc}") from exc


def _cache_file_path(cache_dir: Path, prefix: str, name: str) -> Path:
    safe_name = name.replace("/", "_").replace(" ", "_")
    return cache_dir / f"{prefix}_{safe_name}.npz"


def _load_cached_bundle(cache_path: Path, name: str) -> DatasetBundle | None:
    if not cache_path.exists():
        return None
    with np.load(cache_path, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        split = str(data["split"].item())
        meta = json.loads(str(data["meta_json"].item()))
    meta["source"] = "cache"
    return DatasetBundle(name=name, X=X, y=y, split=split, meta=meta)


def _save_cached_bundle(cache_path: Path, bundle: DatasetBundle) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(bundle.meta, ensure_ascii=False)
    np.savez(
        cache_path,
        X=np.asarray(bundle.X, dtype=np.float32),
        y=np.asarray(bundle.y, dtype=np.int64),
        split=np.asarray(bundle.split),
        meta_json=np.asarray(meta_json),
    )


def _load_tsml_dataset(
    name: str,
    *,
    archive: str,
    allow_holdout3: bool = False,
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
) -> DatasetBundle:
    assert_not_holdout3(name, allow_holdout3=allow_holdout3)
    cache_root = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    aeon_root = cache_root.parent / "aeon" if cache_dir is not None else DEFAULT_AEON_DIR
    cache_path = _cache_file_path(cache_root, archive, name)

    if use_cache:
        cached = _load_cached_bundle(cache_path, name)
        if cached is not None:
            return cached

    prefer_eq = name in UEA_EQUAL_LENGTH_VARIANTS
    X_raw, y_raw, aeon_meta, eq_used, source = _load_from_aeon_or_fallback(
        name, aeon_dir=aeon_root, load_equal_length=prefer_eq
    )
    X_clean, y, _, meta_extra = _clean_and_normalize_raw_collection(
        X_raw, y_raw, name=name, equal_length_used=eq_used
    )
    split = _infer_split(name)
    meta: dict[str, Any] = {
        "archive": archive,
        "source": source,
        **meta_extra,
        "aeon_problemname": str(aeon_meta.get("problemname", name.lower())),
    }
    bundle = DatasetBundle(name=name, X=X_clean, y=y, split=split, meta=meta)
    if use_cache:
        _save_cached_bundle(cache_path, bundle)
    return bundle


def load_uea(
    name: str,
    *,
    allow_holdout3: bool = False,
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
) -> DatasetBundle:
    """Load a UEA multivariate time-series dataset into canonical ``(N, T, D) float32``."""
    return _load_tsml_dataset(
        name,
        archive="uea",
        allow_holdout3=allow_holdout3,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )


def load_ucr(
    name: str,
    *,
    allow_holdout3: bool = False,
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
) -> DatasetBundle:
    """Load a UCR univariate time-series dataset into canonical ``(N, T, 1) float32``."""
    return _load_tsml_dataset(
        name,
        archive="ucr",
        allow_holdout3=allow_holdout3,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )


def _download_if_missing(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def _resolve_panel_files(
    filenames: Sequence[str],
    subdir: str,
    urls: dict[str, str],
    data_dir: Path | str | None,
) -> dict[str, Path]:
    """Reuse ``experiments/benchmarks/data/<subdir>`` if present, else ``benchmarks/data/<subdir>``."""
    legacy_dir = LEGACY_BENCH_DATA_DIR / subdir
    target_dir = Path(data_dir) if data_dir is not None else (DEFAULT_DATA_DIR / subdir)
    resolved: dict[str, Path] = {}
    for fname in filenames:
        if data_dir is None and (legacy_dir / fname).exists():
            resolved[fname] = legacy_dir / fname
        elif (target_dir / fname).exists():
            resolved[fname] = target_dir / fname
        elif (legacy_dir / fname).exists():
            resolved[fname] = legacy_dir / fname
        else:
            resolved[fname] = _download_if_missing(urls[fname], target_dir / fname)
    return resolved


def load_sp500(
    freq: str = "B",
    values: Sequence[str] = ("close",),
    *,
    use_returns: bool = False,
    label_col: str = "GICS Sector",
    data_dir: Path | str | None = None,
) -> DatasetBundle:
    """Load the S&P 500 stock panel replicating ``experiments/benchmarks/sp500.ipynb``."""
    from distfuse import PanelPreprocessor

    files = _resolve_panel_files(
        ("individual_stocks_5yr.zip", "constituents.csv"),
        "sp500",
        {
            "individual_stocks_5yr.zip": _SP500_PRICES_URL,
            "constituents.csv": _SP500_CONSTITUENTS_URL,
        },
        data_dir,
    )

    with zipfile.ZipFile(files["individual_stocks_5yr.zip"]) as zf:
        frames = [
            pd.read_csv(zf.open(member))
            for member in zf.namelist()
            if member.endswith(".csv")
            and "__MACOSX" not in member
            and not member.rsplit("/", 1)[-1].startswith("._")
        ]
    prices = pd.concat(frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"])
    gics = pd.read_csv(files["constituents.csv"]).set_index("Symbol")

    days = prices.groupby("Name")["date"].nunique()
    full_tickers = days.index[days == days.max()]
    tickers = sorted(set(full_tickers) & set(gics.index))
    events = prices[prices["Name"].isin(tickers)]

    pre = PanelPreprocessor(
        entity="Name",
        time="date",
        values=list(values),
        freq=freq,
        agg={"close": "last", "volume": "sum"},
        fill_value={"close": "ffill", "volume": 0.0},
        drop_constant="any",
    )
    X = pre.fit_transform(events)
    entities = np.asarray(pre.entities_)

    if use_returns:
        X = np.diff(np.log(np.asarray(X[:, :, :1], dtype=np.float64)), axis=1).astype(np.float32)

    X_clean, n_all_nan, n_interp = clean_nonfinite(X)

    raw_labels = gics.loc[entities, label_col]
    mask = raw_labels.notna().to_numpy()
    y = np.full(len(entities), -1, dtype=np.int64)
    codes, uniques = pd.factorize(raw_labels[mask], sort=True)
    y[mask] = codes.astype(np.int64)

    sector_codes, sector_uniques = pd.factorize(gics.loc[entities, "GICS Sector"].dropna(), sort=True)
    sub_codes, sub_uniques = pd.factorize(gics.loc[entities, "GICS Sub-Industry"].dropna(), sort=True)

    meta: dict[str, Any] = {
        "source": "panel_sp500",
        "freq": freq,
        "values": list(values),
        "use_returns": bool(use_returns),
        "label_col": label_col,
        "entities": [str(e) for e in entities],
        "class_names": [str(c) for c in uniques],
        "n_classes": int(len(uniques)),
        "n_samples": int(X_clean.shape[0]),
        "length": int(X_clean.shape[1]),
        "n_channels": int(X_clean.shape[2]),
        "n_all_nan_channels": int(n_all_nan),
        "n_interpolated_channels": int(n_interp),
        "sector_names": [str(c) for c in sector_uniques],
        "sub_industry_names": [str(c) for c in sub_uniques],
        "n_sectors": int(len(sector_uniques)),
        "n_sub_industries": int(len(sub_uniques)),
        "sector_y": sector_codes.astype(np.int64).tolist(),
        "sub_industry_y": sub_codes.astype(np.int64).tolist(),
    }
    return DatasetBundle(name="S&P 500", X=X_clean, y=y, split="public", meta=meta)


def load_bdg2(
    freq: str = "D",
    meters: Sequence[str] = ("electricity",),
    *,
    start: str | None = None,
    end: str | None = None,
    max_missing: float = 0.10,
    min_active: float = 0.9,
    label_col: str = "primaryspaceusage",
    data_dir: Path | str | None = None,
) -> DatasetBundle:
    """Load the Building Data Genome 2 panel replicating ``experiments/benchmarks/bdg2.ipynb``."""
    from distfuse import PanelPreprocessor

    meter_file_map = {
        "electricity": "electricity_cleaned.csv",
        "chilledwater": "chilledwater_cleaned.csv",
    }
    meters_list = list(meters)
    for m in meters_list:
        if m not in meter_file_map:
            raise ValueError(f"Unsupported BDG2 meter '{m}'. Expected one of {tuple(meter_file_map)}")

    needed_files = ["metadata.csv"] + [meter_file_map[m] for m in meters_list]
    urls = {
        "metadata.csv": f"{_BDG2_BASE_URL}/metadata/metadata.csv",
        "electricity_cleaned.csv": f"{_BDG2_BASE_URL}/meters/cleaned/electricity_cleaned.csv",
        "chilledwater_cleaned.csv": f"{_BDG2_BASE_URL}/meters/cleaned/chilledwater_cleaned.csv",
    }
    files = _resolve_panel_files(needed_files, "bdg2", urls, data_dir)

    meta_df = pd.read_csv(files["metadata.csv"]).set_index("building_id")
    frames = {
        m: pd.read_csv(files[meter_file_map[m]], index_col=0, parse_dates=True)
        for m in meters_list
    }

    good_sets = [set(df.columns[df.isna().mean() <= max_missing]) for df in frames.values()]
    buildings = sorted(set.intersection(*good_sets))

    parts = [
        frame[buildings]
        .rename_axis("time")
        .reset_index()
        .melt(id_vars="time", var_name="building", value_name=name)
        .set_index(["building", "time"])
        for name, frame in frames.items()
    ]
    long_df = pd.concat(parts, axis=1).reset_index()

    pre = PanelPreprocessor(
        entity="building",
        time="time",
        values=meters_list,
        freq=freq,
        start=start,
        end=end,
        min_active=min_active,
    )
    X = pre.fit_transform(long_df)
    X_clean, n_all_nan, n_interp = clean_nonfinite(X)
    entities = np.asarray(pre.entities_)

    raw_labels = meta_df.loc[entities, label_col]
    mask = raw_labels.notna().to_numpy()
    y = np.full(len(entities), -1, dtype=np.int64)
    codes, uniques = pd.factorize(raw_labels[mask], sort=True)
    y[mask] = codes.astype(np.int64)

    site_series = meta_df.loc[entities, "site_id"]
    site_mask = site_series.notna().to_numpy()
    site_y = np.full(len(entities), -1, dtype=np.int64)
    s_codes, s_uniques = pd.factorize(site_series[site_mask], sort=True)
    site_y[site_mask] = s_codes.astype(np.int64)

    meta: dict[str, Any] = {
        "source": "panel_bdg2",
        "freq": freq,
        "meters": meters_list,
        "start": start,
        "end": end,
        "max_missing": float(max_missing),
        "min_active": float(min_active),
        "label_col": label_col,
        "entities": [str(e) for e in entities],
        "class_names": [str(c) for c in uniques],
        "n_classes": int(len(uniques)),
        "n_samples": int(X_clean.shape[0]),
        "length": int(X_clean.shape[1]),
        "n_channels": int(X_clean.shape[2]),
        "n_all_nan_channels": int(n_all_nan),
        "n_interpolated_channels": int(n_interp),
        "site_names": [str(c) for c in s_uniques],
        "site_y": site_y.tolist(),
    }
    return DatasetBundle(name="BDG2", X=X_clean, y=y, split="public", meta=meta)


def check_optional_panel(
    name: str,
    *,
    data_dir: Path | str | None = None,
    probe_remote: bool = False,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Check availability of optional real panels (Berka, Rossmann, Low Carbon London).

    Never bypasses access controls, logins, or anti-bot gates; reports
    ``status="unavailable"`` cleanly when not locally cached or openly reachable.
    """
    key = name.strip().casefold()
    info = _OPTIONAL_PANELS.get(
        key,
        {
            "name": name,
            "url": "",
            "reason": f"Unknown optional panel '{name}'.",
        },
    )
    slug = key.replace(" ", "_")
    search_dirs = [
        Path(data_dir) if data_dir is not None else (DEFAULT_DATA_DIR / slug),
        LEGACY_BENCH_DATA_DIR / slug,
    ]
    for folder in search_dirs:
        if folder.exists() and any(folder.iterdir()):
            return {
                "name": info["name"],
                "status": "available_local",
                "local_path": str(folder),
                "url": info["url"],
                "reason": None,
            }

    if probe_remote and info["url"]:
        req = urllib.request.Request(info["url"], method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if 200 <= getattr(resp, "status", 0) < 400:
                    return {
                        "name": info["name"],
                        "status": "available_remote",
                        "local_path": None,
                        "url": info["url"],
                        "reason": None,
                    }
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {
                "name": info["name"],
                "status": "unavailable",
                "local_path": None,
                "url": info["url"],
                "reason": f"{info['reason']} ({exc})",
            }

    return {
        "name": info["name"],
        "status": "unavailable",
        "local_path": None,
        "url": info["url"],
        "reason": info["reason"],
    }
