"""Background injection and scale-stress generators per ``benchmarks/PROTOCOL.md`` §6.

Implements:
- ``make_ood_background``: Out-of-Distribution donor resampling, no-duplicate
  channel assembly, and per-channel z-norm matching to signal references.
- ``make_iaaft_surrogates``: Schreiber & Schmitz (1996) IAAFT surrogates
  preserving exact marginal amplitudes and matching power spectrum.
- ``make_singleton_outliers``: Singleton donor outliers enforcing ``<= 1``
  object per ``(dataset, class)`` with Level 1 (multivariate) + Level 2 (1D tuple)
  support for UEA.
- ``inject_background``: Unified mixer with ``y_bg = -1``, shuffled via
  ``np.random.default_rng(seed)``, and exact target/actual fraction metadata.
- ``apply_scale_stress``: Per-series multiplicative ``10^u`` scaling with
  ``u ~ U[-2, 2]`` in float64 -> float32.
- ``load_ood_donor`` and ``build_public_donor_pool`` respecting ``allow_holdout3=False``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .datasets import (
    DONORS_UCR_HOLDOUT3,
    DONORS_UCR_PUBLIC,
    SINGLETON_EXTRA_HOLDOUT3,
    SINGLETON_EXTRA_PUBLIC,
    UCR_HOLDOUT3,
    UCR_PUBLIC,
    UEA_HOLDOUT3,
    UEA_HOLDOUT3_OOD_DONOR,
    UEA_PUBLIC,
    UEA_PUBLIC_OOD_DONOR,
    assert_not_holdout3,
    clean_nonfinite,
    load_ucr,
    load_uea,
    resample_series_length,
)

_STD_EPS = 1e-8
_FFT_EPS = 1e-12


def _as_3d_float64(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D panel, got shape {arr.shape}")
    return arr


def _match_znorm(
    raw: np.ndarray,
    X_sig_f64: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Match each background series channel-wise to a randomly chosen signal series."""
    n_bg = raw.shape[0]
    if n_bg == 0:
        return raw.astype(np.float32)

    n_sig = X_sig_f64.shape[0]
    sig_means = X_sig_f64.mean(axis=1)  # (N_sig, D)
    sig_stds = X_sig_f64.std(axis=1)  # (N_sig, D)
    med_stds = np.median(sig_stds, axis=0)  # (D,)

    ref_idx = rng.integers(0, n_sig, size=n_bg)
    target_mean = sig_means[ref_idx]  # (n_bg, D)
    ref_std = sig_stds[ref_idx]  # (n_bg, D)
    target_std = np.where(ref_std < _STD_EPS, med_stds[None, :], ref_std)

    raw_mean = raw.mean(axis=1, keepdims=True)
    raw_std = np.maximum(raw.std(axis=1, keepdims=True), _STD_EPS)
    matched = (raw - raw_mean) / raw_std * target_std[:, None, :] + target_mean[:, None, :]
    return matched.astype(np.float32)


def _resample_single_series(series: np.ndarray, target_length: int) -> np.ndarray:
    """Linearly resample a single ``(T_src, D)`` series to ``(target_length, D)``."""
    t_src, n_channels = series.shape
    if t_src == target_length:
        return series.astype(np.float64, copy=False)
    src_grid = np.arange(t_src, dtype=np.float64)
    dst_grid = np.linspace(0.0, float(max(t_src - 1, 0)), target_length, dtype=np.float64)
    out = np.empty((target_length, n_channels), dtype=np.float64)
    for d in range(n_channels):
        out[:, d] = np.interp(dst_grid, src_grid, series[:, d])
    return out


def _normalize_donor_pool_arrays(donor_X: np.ndarray | Sequence[np.ndarray]) -> list[np.ndarray]:
    if isinstance(donor_X, np.ndarray):
        arr = _as_3d_float64(donor_X)
        return [arr]
    arrays = [_as_3d_float64(part) for part in donor_X]
    if not arrays:
        raise ValueError("donor_X sequence must not be empty.")
    return arrays


def make_ood_background(
    X_sig: np.ndarray,
    donor_X: np.ndarray | Sequence[np.ndarray],
    n_bg: int,
    seed: int,
) -> np.ndarray:
    """Generate ``n_bg`` Out-of-Distribution background series matching ``X_sig``.

    Follows ``PROTOCOL.md`` §6.3.1:
    1. Draw ``n_bg`` donor objects (without replacement if ``n_bg <= N_donor``).
    2. Linearly interpolate ``T_donor -> T``.
    3. Assemble ``D`` channels: if ``D_donor >= D``, sample ``D`` distinct channels
       without replacement; if ``D_donor < D``, draw each channel independently from
       distinct ``(object, channel)`` pairs in the donor pool (never duplicating a
       single vector across channels of an object).
    4. Match per-channel mean and std to a randomly selected signal series ``j_i``,
       falling back to channel median std if ``std < 1e-8``.
    """
    sig = _as_3d_float64(X_sig)
    _, length, n_channels = sig.shape
    if n_bg < 0:
        raise ValueError(f"n_bg must be >= 0, got {n_bg}")
    if n_bg == 0:
        return np.empty((0, length, n_channels), dtype=np.float32)

    donor_parts = _normalize_donor_pool_arrays(donor_X)
    rng = np.random.default_rng(seed)

    # Flatten donor index space across parts (all parts may have different T_donor / D_donor)
    part_offsets: list[tuple[int, int, np.ndarray]] = []
    total_donors = 0
    total_obj_ch = 0
    flat_obj_ch: list[tuple[int, int, int]] = []  # (part_idx, obj_idx, ch_idx)
    for p_idx, part in enumerate(donor_parts):
        n_p, _, d_p = part.shape
        part_offsets.append((total_donors, total_donors + n_p, part))
        total_donors += n_p
        total_obj_ch += n_p * d_p
        for o_idx in range(n_p):
            for c_idx in range(d_p):
                flat_obj_ch.append((p_idx, o_idx, c_idx))

    if total_donors == 0:
        raise ValueError("donor_X contains zero donor series.")

    def _locate_obj(global_idx: int) -> tuple[int, int, np.ndarray]:
        for start, end, part in part_offsets:
            if start <= global_idx < end:
                return global_idx - start, part.shape[2], part
        raise IndexError(global_idx)

    donor_indices = rng.choice(total_donors, size=n_bg, replace=(n_bg > total_donors))
    raw = np.empty((n_bg, length, n_channels), dtype=np.float64)

    for i, g_idx in enumerate(donor_indices):
        local_idx, d_donor, part = _locate_obj(int(g_idx))
        if d_donor >= n_channels:
            ch_sel = rng.choice(d_donor, size=n_channels, replace=False)
            series = part[local_idx][:, ch_sel]
            raw[i] = _resample_single_series(series, length)
        else:
            # D_donor < D: sample independent (object, channel) pairs without duplicating a vector
            replace_pairs = total_obj_ch < n_channels
            pair_indices = rng.choice(total_obj_ch, size=n_channels, replace=replace_pairs)
            for d_out, pair_id in enumerate(pair_indices):
                p_idx, o_idx, c_idx = flat_obj_ch[int(pair_id)]
                vec = donor_parts[p_idx][o_idx, :, c_idx : c_idx + 1]
                raw[i, :, d_out] = _resample_single_series(vec, length)[:, 0]

    return _match_znorm(raw, sig, rng)


def _iaaft_1d(
    s: np.ndarray,
    rng: np.random.Generator,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """Single-channel Schreiber & Schmitz (1996) IAAFT surrogate."""
    s_f64 = np.asarray(s, dtype=np.float64)
    length = s_f64.shape[0]
    if np.ptp(s_f64) == 0.0:
        return s_f64.copy()

    s_sorted = np.sort(s_f64)
    S_fft = np.fft.rfft(s_f64)
    A = np.abs(S_fft)
    even_length = (length % 2) == 0

    x_prev = rng.permutation(s_f64)
    for _ in range(max_iter):
        Y = np.fft.rfft(x_prev)
        mag = np.maximum(np.abs(Y), _FFT_EPS)
        spec = A * (Y / mag)
        # Preserve real signs at DC and Nyquist explicitly
        dc_sign_src = Y[0].real if Y[0].real != 0.0 else S_fft[0].real
        spec[0] = np.copysign(A[0], dc_sign_src) if A[0] > 0.0 else 0.0
        if even_length:
            nyq_sign_src = Y[-1].real if Y[-1].real != 0.0 else S_fft[-1].real
            spec[-1] = np.copysign(A[-1], nyq_sign_src) if A[-1] > 0.0 else 0.0

        y_spec = np.fft.irfft(spec, n=length)
        order = np.argsort(y_spec, kind="mergesort")
        x_next = np.empty_like(s_sorted)
        x_next[order] = s_sorted

        rel_diff = np.linalg.norm(x_next - x_prev) / (np.linalg.norm(x_prev) + _FFT_EPS)
        x_prev = x_next
        if rel_diff < tol:
            break

    return x_prev


def make_iaaft_surrogates(
    X_sig: np.ndarray,
    n_bg: int,
    seed: int,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """Generate ``n_bg`` IAAFT surrogates matching marginal values & power spectrum."""
    sig = _as_3d_float64(X_sig)
    n_sig, length, n_channels = sig.shape
    if n_bg < 0:
        raise ValueError(f"n_bg must be >= 0, got {n_bg}")
    if n_bg == 0:
        return np.empty((0, length, n_channels), dtype=np.float32)

    rng = np.random.default_rng(seed)
    ref_indices = rng.integers(0, n_sig, size=n_bg)
    out = np.empty((n_bg, length, n_channels), dtype=np.float32)

    for i, ref_idx in enumerate(ref_indices):
        for d in range(n_channels):
            out[i, :, d] = _iaaft_1d(sig[int(ref_idx), :, d], rng, max_iter=max_iter, tol=tol).astype(
                np.float32
            )
    return out


def _make_singleton_outliers_internal(
    X_sig: np.ndarray,
    donor_pool_by_class: Mapping[Any, np.ndarray],
    n_bg_target: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    sig = _as_3d_float64(X_sig)
    _, length, n_channels = sig.shape
    if n_bg_target < 0:
        raise ValueError(f"n_bg_target must be >= 0, got {n_bg_target}")

    # Normalize entries to (N_c, T_c, D_c) float64
    normalized_pool: dict[Any, np.ndarray] = {}
    for key, arr in donor_pool_by_class.items():
        arr_3d = _as_3d_float64(arr)
        if arr_3d.shape[0] > 0:
            normalized_pool[key] = arr_3d

    if n_channels == 1:
        tier1_keys = list(normalized_pool.keys())
        tier2_keys: list[Any] = []
    else:
        tier1_keys = [k for k, v in normalized_pool.items() if v.shape[2] >= 2]
        tier2_keys = [k for k, v in normalized_pool.items() if v.shape[2] == 1]

    k_pool_eff = len(tier1_keys) + len(tier2_keys)
    n_bg_actual = min(n_bg_target, k_pool_eff)
    if n_bg_actual == 0:
        return np.empty((0, length, n_channels), dtype=np.float32), {
            "k_pool_eff": int(k_pool_eff),
            "n_tier1": 0,
            "n_tier2": 0,
        }

    rng = np.random.default_rng(seed)
    perm1 = rng.permutation(len(tier1_keys)) if tier1_keys else np.empty(0, dtype=np.int64)
    perm2 = rng.permutation(len(tier2_keys)) if tier2_keys else np.empty(0, dtype=np.int64)

    n_tier1 = min(n_bg_actual, len(tier1_keys))
    n_tier2 = n_bg_actual - n_tier1

    selected_tier1 = [tier1_keys[int(idx)] for idx in perm1[:n_tier1]]
    selected_tier2 = [tier2_keys[int(idx)] for idx in perm2[:n_tier2]]

    # Pre-build auxiliary channel lookup for rare D_c < D cases in Level 1
    all_keys = list(normalized_pool.keys())
    raw = np.empty((n_bg_actual, length, n_channels), dtype=np.float64)
    out_idx = 0

    for key in selected_tier1:
        arr = normalized_pool[key]
        obj_idx = int(rng.integers(0, arr.shape[0]))
        d_donor = arr.shape[2]
        if d_donor >= n_channels:
            ch_sel = rng.choice(d_donor, size=n_channels, replace=False)
            raw[out_idx] = _resample_single_series(arr[obj_idx][:, ch_sel], length)
        else:
            # First d_donor channels from this unique singleton; remaining from other pool objects
            raw[out_idx, :, :d_donor] = _resample_single_series(arr[obj_idx], length)
            other_keys = [k for k in all_keys if k != key] or all_keys
            for d_out in range(d_donor, n_channels):
                aux_key = other_keys[int(rng.integers(0, len(other_keys)))]
                aux_arr = normalized_pool[aux_key]
                aux_obj = int(rng.integers(0, aux_arr.shape[0]))
                aux_ch = int(rng.integers(0, aux_arr.shape[2]))
                vec = aux_arr[aux_obj, :, aux_ch : aux_ch + 1]
                raw[out_idx, :, d_out] = _resample_single_series(vec, length)[:, 0]
        out_idx += 1

    # Level 2: D-channel tuples from 1D pool with unique (dataset, class) on channel 0
    for key0 in selected_tier2:
        arr0 = normalized_pool[key0]
        obj0 = int(rng.integers(0, arr0.shape[0]))
        raw[out_idx, :, 0] = _resample_single_series(arr0[obj0, :, :1], length)[:, 0]
        other_1d = [k for k in tier2_keys if k != key0]
        if len(other_1d) >= n_channels - 1:
            fill_keys = [other_1d[int(i)] for i in rng.choice(len(other_1d), size=n_channels - 1, replace=False)]
        elif other_1d:
            fill_keys = [other_1d[int(i)] for i in rng.integers(0, len(other_1d), size=n_channels - 1)]
        else:
            fill_keys = [key0] * (n_channels - 1)
        for d_out, fk in enumerate(fill_keys, start=1):
            f_arr = normalized_pool[fk]
            f_obj = int(rng.integers(0, f_arr.shape[0]))
            raw[out_idx, :, d_out] = _resample_single_series(f_arr[f_obj, :, :1], length)[:, 0]
        out_idx += 1

    X_bg = _match_znorm(raw, sig, rng)
    return X_bg, {
        "k_pool_eff": int(k_pool_eff),
        "n_tier1": int(n_tier1),
        "n_tier2": int(n_tier2),
    }


def make_singleton_outliers(
    X_sig: np.ndarray,
    donor_pool_by_class: Mapping[Any, np.ndarray],
    n_bg_target: int,
    seed: int,
) -> np.ndarray:
    """Sample singleton outliers with strict ``<= 1`` object per ``(dataset, class)``."""
    X_bg, _ = _make_singleton_outliers_internal(X_sig, donor_pool_by_class, n_bg_target, seed)
    return X_bg


def inject_background(
    X_sig: np.ndarray,
    y_sig: np.ndarray,
    *,
    bg_type: str,
    bg_fraction: float,
    seed: int,
    donor_X: np.ndarray | Sequence[np.ndarray] | None = None,
    donor_pool_by_class: Mapping[Any, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Mix background series into ``(X_sig, y_sig)`` per ``PROTOCOL.md`` §6.1.

    Returns ``(X_mix, y_mix, meta)`` with ``y_bg = -1``, shuffled with
    ``np.random.default_rng(seed)``, and exact ``n_bg_target`` / ``n_bg_actual`` /
    ``bg_fraction_target`` / ``bg_fraction_actual`` metadata.
    """
    sig_clean, _, _ = clean_nonfinite(_as_3d_float64(X_sig))
    y_arr = np.asarray(y_sig, dtype=np.int64)
    n_sig = sig_clean.shape[0]
    if y_arr.shape != (n_sig,):
        raise ValueError(f"Expected y_sig of shape ({n_sig},), got {y_arr.shape}")

    if not (0.0 <= bg_fraction < 1.0):
        raise ValueError(f"bg_fraction must lie in [0.0, 1.0), got {bg_fraction}")
    if bg_type not in ("none", "ood", "iaaft", "singletons"):
        raise ValueError(f"Unknown bg_type '{bg_type}'")

    if bg_type == "none" or bg_fraction == 0.0:
        n_bg_target = 0
        n_bg_actual = 0
        meta: dict[str, Any] = {
            "n_sig": int(n_sig),
            "n_bg_target": 0,
            "n_bg_actual": 0,
            "n_total": int(n_sig),
            "bg_type": bg_type,
            "bg_fraction_target": float(bg_fraction),
            "bg_fraction_actual": 0.0,
            "seed": int(seed),
        }
        return sig_clean.copy(), y_arr.copy(), meta

    n_bg_target = int(round(n_sig * bg_fraction / (1.0 - bg_fraction)))
    extra_meta: dict[str, Any] = {}

    if bg_type == "ood":
        if donor_X is None:
            raise ValueError("donor_X must be provided when bg_type='ood'")
        X_bg = make_ood_background(sig_clean, donor_X, n_bg_target, seed)
    elif bg_type == "iaaft":
        X_bg = make_iaaft_surrogates(sig_clean, n_bg_target, seed)
    else:  # singletons
        if donor_pool_by_class is None:
            raise ValueError("donor_pool_by_class must be provided when bg_type='singletons'")
        X_bg, extra_meta = _make_singleton_outliers_internal(sig_clean, donor_pool_by_class, n_bg_target, seed)

    n_bg_actual = int(X_bg.shape[0])
    n_total = n_sig + n_bg_actual
    X_cat = np.concatenate([sig_clean, X_bg], axis=0).astype(np.float32)
    y_cat = np.concatenate([y_arr, np.full(n_bg_actual, -1, dtype=np.int64)], axis=0)

    perm = np.random.default_rng(seed).permutation(n_total)
    X_mix = X_cat[perm]
    y_mix = y_cat[perm]

    meta = {
        "n_sig": int(n_sig),
        "n_bg_target": int(n_bg_target),
        "n_bg_actual": int(n_bg_actual),
        "n_total": int(n_total),
        "bg_type": bg_type,
        "bg_fraction_target": float(bg_fraction),
        "bg_fraction_actual": float(n_bg_actual / n_total) if n_total > 0 else 0.0,
        "seed": int(seed),
        **extra_meta,
    }
    return X_mix, y_mix, meta


def apply_scale_stress(X: np.ndarray, seed: int) -> np.ndarray:
    """Multiply each series independently by ``10^u_i`` with ``u_i ~ U[-2, 2]``."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected >= 2D array, got shape {arr.shape}")
    rng = np.random.default_rng(seed)
    u = rng.uniform(-2.0, 2.0, size=arr.shape[0])
    factors = (10.0 ** u).reshape((-1,) + (1,) * (arr.ndim - 1))
    return (arr * factors).astype(np.float32)


def load_ood_donor(
    dataset_name: str,
    *,
    target_length: int | None = None,
    allow_holdout3: bool = False,
    cache_dir: Path | str | None = None,
) -> np.ndarray:
    """Load the protocol-assigned OOD donor array for a UEA or UCR dataset.

    Enforces ``allow_holdout3=False`` anti-leakage guard on both the target
    dataset and its donor(s).
    """
    assert_not_holdout3(dataset_name, allow_holdout3=allow_holdout3)

    if dataset_name in UEA_PUBLIC_OOD_DONOR:
        donor_name = UEA_PUBLIC_OOD_DONOR[dataset_name]
        assert_not_holdout3(donor_name, allow_holdout3=allow_holdout3)
        X_donor = load_uea(donor_name, allow_holdout3=allow_holdout3, cache_dir=cache_dir).X
        return resample_series_length(X_donor, target_length) if target_length is not None else X_donor

    if dataset_name in UEA_HOLDOUT3_OOD_DONOR:
        donor_name = UEA_HOLDOUT3_OOD_DONOR[dataset_name]
        assert_not_holdout3(donor_name, allow_holdout3=allow_holdout3)
        X_donor = load_uea(donor_name, allow_holdout3=allow_holdout3, cache_dir=cache_dir).X
        return resample_series_length(X_donor, target_length) if target_length is not None else X_donor

    if dataset_name in UCR_PUBLIC or dataset_name in UCR_HOLDOUT3:
        donor_names = DONORS_UCR_HOLDOUT3 if dataset_name in UCR_HOLDOUT3 else DONORS_UCR_PUBLIC
        if target_length is None:
            target_length = load_ucr(
                dataset_name, allow_holdout3=allow_holdout3, cache_dir=cache_dir
            ).X.shape[1]
        parts = []
        for d_name in donor_names:
            assert_not_holdout3(d_name, allow_holdout3=allow_holdout3)
            d_bundle = load_ucr(d_name, allow_holdout3=allow_holdout3, cache_dir=cache_dir)
            parts.append(resample_series_length(d_bundle.X, target_length))
        return np.concatenate(parts, axis=0).astype(np.float32)

    raise KeyError(f"No protocol OOD donor mapping found for dataset '{dataset_name}'")


def build_public_donor_pool(
    *,
    include_ucr: bool = True,
    include_uea: bool = True,
    ucr_datasets: Sequence[str] | None = None,
    uea_datasets: Sequence[str] | None = None,
    exclude_datasets: Sequence[str] = (),
    cache_dir: Path | str | None = None,
) -> dict[tuple[str, int], np.ndarray]:
    """Build a ``{(dataset, class_id): X_class}`` singleton donor pool from public data.

    Always enforces ``allow_holdout3=False``.
    """
    excluded = set(exclude_datasets)
    pool: dict[tuple[str, int], np.ndarray] = {}

    if include_uea:
        uea_list = UEA_PUBLIC if uea_datasets is None else uea_datasets
        for ds_name in uea_list:
            assert_not_holdout3(ds_name, allow_holdout3=False)
            if ds_name in excluded:
                continue
            bundle = load_uea(ds_name, allow_holdout3=False, cache_dir=cache_dir)
            for cls_id in np.unique(bundle.y):
                if cls_id >= 0:
                    pool[(ds_name, int(cls_id))] = bundle.X[bundle.y == cls_id]

    if include_ucr:
        default_ucr = DONORS_UCR_PUBLIC + SINGLETON_EXTRA_PUBLIC
        ucr_list = default_ucr if ucr_datasets is None else ucr_datasets
        for ds_name in ucr_list:
            assert_not_holdout3(ds_name, allow_holdout3=False)
            if ds_name in excluded:
                continue
            bundle = load_ucr(ds_name, allow_holdout3=False, cache_dir=cache_dir)
            for cls_id in np.unique(bundle.y):
                if cls_id >= 0:
                    pool[(ds_name, int(cls_id))] = bundle.X[bundle.y == cls_id]

    return pool
