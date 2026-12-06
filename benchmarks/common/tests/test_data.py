"""Deterministic unit and smoke tests for ``benchmarks/common/datasets.py`` and ``background.py``."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest

from benchmarks.common.background import (
    apply_scale_stress,
    build_public_donor_pool,
    inject_background,
    load_ood_donor,
    make_iaaft_surrogates,
    make_ood_background,
    make_singleton_outliers,
)
from benchmarks.common.datasets import (
    DONORS_UCR_HOLDOUT3,
    DONORS_UCR_PUBLIC,
    DONORS_UEA_HOLDOUT3,
    INJECTION_SEEDS_HOLDOUT3,
    INJECTION_SEEDS_PUBLIC,
    LEGACY_BENCH_DATA_DIR,
    SCALE_SEED_HOLDOUT3,
    SCALE_SEED_PUBLIC,
    SINGLETON_EXTRA_HOLDOUT3,
    SINGLETON_EXTRA_PUBLIC,
    SYNTH_DEV_SEEDS,
    SYNTH_HOLDOUT3_SEEDS,
    UCR_HOLDOUT3,
    UCR_PUBLIC,
    UEA_EXCLUDED,
    UEA_HOLDOUT3,
    UEA_HOLDOUT3_OOD_DONOR,
    UEA_PUBLIC,
    UEA_PUBLIC_OOD_DONOR,
    DatasetBundle,
    _clean_and_normalize_raw_collection,
    check_optional_panel,
    clean_nonfinite,
    load_bdg2,
    load_sp500,
    load_ucr,
    load_uea,
)


def test_frozen_protocol_constants_exact_and_disjoint() -> None:
    assert len(UEA_EXCLUDED) == 6
    assert len(UEA_PUBLIC) == 18
    assert len(UEA_HOLDOUT3) == 6
    assert len(set(UEA_EXCLUDED) | set(UEA_PUBLIC) | set(UEA_HOLDOUT3)) == 30

    assert set(UEA_PUBLIC_OOD_DONOR) == set(UEA_PUBLIC)
    assert set(UEA_PUBLIC_OOD_DONOR.values()).issubset(set(UEA_PUBLIC))
    assert set(UEA_HOLDOUT3_OOD_DONOR) == set(UEA_HOLDOUT3)
    assert set(UEA_HOLDOUT3_OOD_DONOR.values()).issubset(set(DONORS_UEA_HOLDOUT3))

    assert len(UCR_PUBLIC) == 34
    assert len(UCR_HOLDOUT3) == 6
    assert len(DONORS_UCR_PUBLIC) == 12
    assert len(SINGLETON_EXTRA_PUBLIC) == 12
    assert len(DONORS_UCR_HOLDOUT3) == 12
    assert len(SINGLETON_EXTRA_HOLDOUT3) == 8
    assert len(DONORS_UEA_HOLDOUT3) == 5

    ucr_groups = [
        set(UCR_PUBLIC),
        set(UCR_HOLDOUT3),
        set(DONORS_UCR_PUBLIC),
        set(SINGLETON_EXTRA_PUBLIC),
        set(DONORS_UCR_HOLDOUT3),
        set(SINGLETON_EXTRA_HOLDOUT3),
    ]
    assert sum(len(g) for g in ucr_groups) == len(set().union(*ucr_groups))

    assert SYNTH_DEV_SEEDS == (202611001, 202611002, 202611003, 202611004, 202611005)
    assert SYNTH_HOLDOUT3_SEEDS == (202699001, 202699002, 202699003, 202699004, 202699005)
    assert INJECTION_SEEDS_PUBLIC == (101, 202, 303)
    assert INJECTION_SEEDS_HOLDOUT3 == (901, 902, 903)
    assert SCALE_SEED_PUBLIC == 404
    assert SCALE_SEED_HOLDOUT3 == 904


@pytest.mark.parametrize(
    "blocked_name",
    [
        UEA_HOLDOUT3[0],
        UEA_HOLDOUT3[-1],
        UCR_HOLDOUT3[0],
        DONORS_UCR_HOLDOUT3[0],
        SINGLETON_EXTRA_HOLDOUT3[0],
        DONORS_UEA_HOLDOUT3[0],
        UEA_HOLDOUT3[0].lower(),
    ],
)
def test_holdout3_anti_leakage_guard(blocked_name: str, tmp_path) -> None:
    with pytest.raises(PermissionError):
        load_uea(blocked_name, cache_dir=tmp_path / "cache")
    with pytest.raises(PermissionError):
        load_ucr(blocked_name, cache_dir=tmp_path / "cache")

    if blocked_name in UEA_HOLDOUT3 or blocked_name in UCR_HOLDOUT3:
        with pytest.raises(PermissionError):
            load_ood_donor(blocked_name, cache_dir=tmp_path / "cache")

    with pytest.raises(PermissionError):
        build_public_donor_pool(
            include_ucr=True,
            include_uea=False,
            ucr_datasets=[blocked_name],
            cache_dir=tmp_path / "cache",
        )


def test_clean_nonfinite_interpolation_and_all_nan_edge_case() -> None:
    X = np.array(
        [
            [
                [np.nan, 10.0],
                [2.0, np.nan],
                [np.nan, np.inf],
                [6.0, 20.0],
                [np.nan, -np.inf],
            ],
            [
                [np.nan, 1.0],
                [np.nan, 2.0],
                [np.nan, 3.0],
                [np.nan, 4.0],
                [np.nan, 5.0],
            ],
        ],
        dtype=np.float64,
    )
    X_clean, n_all_nan, n_interp = clean_nonfinite(X)
    assert X_clean.dtype == np.float32
    assert np.isfinite(X_clean).all()
    assert n_all_nan == 1
    assert n_interp == 2

    # Edge hold at start/end and linear interpolation in middle
    np.testing.assert_allclose(X_clean[0, :, 0], [2.0, 2.0, 4.0, 6.0, 6.0], rtol=1e-6)
    np.testing.assert_allclose(X_clean[0, :, 1], [10.0, 40.0 / 3.0, 50.0 / 3.0, 20.0, 20.0], rtol=1e-5)
    # All-NaN channel filled with 0.0
    np.testing.assert_array_equal(X_clean[1, :, 0], np.zeros(5, dtype=np.float32))


def test_variable_length_collection_resampling() -> None:
    raw = [
        np.vstack([np.linspace(0.0, 1.0, 40), np.linspace(1.0, 0.0, 40)]),
        np.vstack([np.linspace(0.0, 2.0, 60), np.linspace(2.0, 0.0, 60)]),
        np.vstack([np.linspace(0.0, 3.0, 80), np.linspace(3.0, 0.0, 80)]),
    ]
    X, y, class_names, meta = _clean_and_normalize_raw_collection(
        raw, ["b", "a", "b"], name="var_test", equal_length_used=False
    )
    assert X.shape == (3, 60, 2)
    assert X.dtype == np.float32
    assert y.dtype == np.int64
    assert y.tolist() == [1, 0, 1]
    assert class_names == ["a", "b"]
    assert meta["resampled_variable_length"] is True


def test_iaaft_sorted_amplitude_and_power_spectrum() -> None:
    rng = np.random.default_rng(7)
    t = np.linspace(0, 4 * np.pi, 128)
    s1 = np.sin(3 * t) + 0.5 * np.cos(7 * t) + 0.1 * rng.normal(size=t.size)
    s2 = np.cos(2 * t) - 0.3 * np.sin(5 * t) + 0.1 * rng.normal(size=t.size)
    X_sig = np.stack([np.column_stack([s1, s2]) for _ in range(10)], axis=0).astype(np.float32)

    X_bg = make_iaaft_surrogates(X_sig, n_bg=6, seed=101, max_iter=100, tol=1e-6)
    assert X_bg.shape == (6, 128, 2)
    assert X_bg.dtype == np.float32

    # Determinism check
    X_bg2 = make_iaaft_surrogates(X_sig, n_bg=6, seed=101, max_iter=100, tol=1e-6)
    np.testing.assert_array_equal(X_bg, X_bg2)

    # Check exact sorted marginal distribution & > 0.99 power spectrum correlation
    ref_rng = np.random.default_rng(101)
    ref_indices = ref_rng.integers(0, len(X_sig), size=6)
    for i, ref_idx in enumerate(ref_indices):
        for d in range(2):
            orig = X_sig[ref_idx, :, d].astype(np.float64)
            surr = X_bg[i, :, d].astype(np.float64)
            np.testing.assert_allclose(np.sort(surr), np.sort(orig), atol=1e-5, rtol=1e-5)
            amp_orig = np.abs(np.fft.rfft(orig))[1:]
            amp_surr = np.abs(np.fft.rfft(surr))[1:]
            corr = np.corrcoef(amp_orig, amp_surr)[0, 1]
            assert corr > 0.99


def test_ood_background_shape_znorm_and_no_channel_duplication() -> None:
    rng = np.random.default_rng(123)
    # Signal has D=5 channels, including a near-constant channel on index 0 for one object
    X_sig = rng.normal(loc=5.0, scale=2.5, size=(12, 80, 5)).astype(np.float32)
    X_sig[:, :, 1] = X_sig[:, :, 1] * 10.0 - 30.0
    X_sig[0, :, 0] = 3.0  # std == 0 -> must fall back to channel 0 median std

    # Donor has smaller T_donor=50 and D_donor=2 < D=5
    donor_X = rng.normal(size=(20, 50, 2)).astype(np.float32)
    X_bg = make_ood_background(X_sig, donor_X, n_bg=15, seed=101)

    assert X_bg.shape == (15, 80, 5)
    assert X_bg.dtype == np.float32
    assert np.isfinite(X_bg).all()

    # Verify determinism
    X_bg2 = make_ood_background(X_sig, donor_X, n_bg=15, seed=101)
    np.testing.assert_array_equal(X_bg, X_bg2)

    # Verify no single vector was duplicated across channels of any background object
    for i in range(X_bg.shape[0]):
        # Z-normalize each channel to compare shapes regardless of matched scale/mean
        ch_norm = []
        for d in range(5):
            v = X_bg[i, :, d].astype(np.float64)
            ch_norm.append((v - v.mean()) / max(v.std(), 1e-8))
        for a in range(5):
            for b in range(a + 1, 5):
                assert not np.allclose(ch_norm[a], ch_norm[b], atol=1e-3)

    # Verify per-channel z-norm matches one of X_sig's channels (or median std fallback)
    sig_means = X_sig.astype(np.float64).mean(axis=1)
    sig_stds = X_sig.astype(np.float64).std(axis=1)
    med_stds = np.median(sig_stds, axis=0)
    allowed_stds = np.where(sig_stds < 1e-8, med_stds[None, :], sig_stds)
    for i in range(X_bg.shape[0]):
        for d in range(5):
            m_bg = float(X_bg[i, :, d].mean())
            s_bg = float(X_bg[i, :, d].std())
            # Must match at least one reference signal j in X_sig
            diffs = np.abs(sig_means[:, d] - m_bg) + np.abs(allowed_stds[:, d] - s_bg)
            assert diffs.min() < 1e-3


def test_singletons_strict_cap_and_metadata() -> None:
    rng = np.random.default_rng(456)
    X_sig = rng.normal(size=(20, 64, 3)).astype(np.float32)
    y_sig = np.repeat(np.arange(4, dtype=np.int64), 5)

    # 3 multivariate classes + 2 univariate classes => K_pool_eff = 5
    # Encode class ID directly in values before z-norm won't survive z-norm, so use distinct frequencies!
    t = np.linspace(0, 1, 64)
    pool: dict[tuple[str, int], np.ndarray] = {}
    for idx in range(3):
        freq = idx + 2
        series = np.stack([np.sin(2 * np.pi * freq * t + k * 0.1) for k in range(3)], axis=-1)
        pool[("ds_uea", idx)] = np.repeat(series[None, :, :], 4, axis=0).astype(np.float32)
    for idx in range(2):
        freq = idx + 10
        series_1d = np.sin(2 * np.pi * freq * t)[:, None]
        pool[("ds_ucr", idx)] = np.repeat(series_1d[None, :, :], 4, axis=0).astype(np.float32)

    X_bg = make_singleton_outliers(X_sig, pool, n_bg_target=12, seed=202)
    assert X_bg.shape == (5, 64, 3)

    X_mix, y_mix, meta = inject_background(
        X_sig,
        y_sig,
        bg_type="singletons",
        bg_fraction=0.50,
        seed=202,
        donor_pool_by_class=pool,
    )
    assert meta["n_sig"] == 20
    assert meta["n_bg_target"] == 20
    assert meta["n_bg_actual"] == 5
    assert meta["k_pool_eff"] == 5
    assert meta["bg_fraction_target"] == pytest.approx(0.50)
    assert meta["bg_fraction_actual"] == pytest.approx(5 / 25)
    assert X_mix.shape == (25, 64, 3)
    assert int((y_mix == -1).sum()) == 5
    assert int((y_mix >= 0).sum()) == 20


def test_inject_background_modes_and_scale_stress() -> None:
    rng = np.random.default_rng(11)
    X_sig = rng.normal(size=(30, 50, 2)).astype(np.float32)
    y_sig = np.repeat(np.arange(3, dtype=np.int64), 10)
    donor_X = rng.normal(size=(40, 40, 2)).astype(np.float32)

    X_none, y_none, m_none = inject_background(X_sig, y_sig, bg_type="none", bg_fraction=0.0, seed=101)
    assert X_none.shape == (30, 50, 2)
    assert m_none["n_bg_actual"] == 0
    np.testing.assert_array_equal(y_none, y_sig)

    X_ood, y_ood, m_ood = inject_background(
        X_sig, y_sig, bg_type="ood", bg_fraction=0.30, seed=101, donor_X=donor_X
    )
    assert m_ood["n_bg_target"] == 13
    assert m_ood["n_bg_actual"] == 13
    assert X_ood.shape == (43, 50, 2)
    assert int((y_ood == -1).sum()) == 13
    assert m_ood["bg_fraction_actual"] == pytest.approx(13 / 43)

    # Scale stress range and determinism
    X_scaled_1 = apply_scale_stress(X_sig, SCALE_SEED_PUBLIC)
    X_scaled_2 = apply_scale_stress(X_sig, SCALE_SEED_PUBLIC)
    np.testing.assert_array_equal(X_scaled_1, X_scaled_2)
    assert X_scaled_1.dtype == np.float32
    ratios = np.linalg.norm(X_scaled_1, axis=(1, 2)) / np.linalg.norm(X_sig, axis=(1, 2))
    assert np.all(ratios >= 1e-2 - 1e-5)
    assert np.all(ratios <= 1e2 + 1e-3)
    assert ratios.max() / ratios.min() > 10.0


def test_real_uea_ucr_load_and_cache_smoke(tmp_path) -> None:
    cache_dir = tmp_path / "cache"

    # 1. Public UEA: BasicMotions
    bm = load_uea("BasicMotions", cache_dir=cache_dir)
    assert isinstance(bm, DatasetBundle)
    assert bm.X.shape == (80, 100, 6)
    assert bm.X.dtype == np.float32
    assert bm.y.shape == (80,)
    assert bm.y.dtype == np.int64
    assert bm.split == "public"
    assert bm.meta["n_classes"] == 4
    assert np.isfinite(bm.X).all()
    assert (cache_dir / "uea_BasicMotions.npz").exists()

    bm_cached = load_uea("BasicMotions", cache_dir=cache_dir)
    assert bm_cached.meta["source"] == "cache"
    np.testing.assert_array_equal(bm.X, bm_cached.X)
    np.testing.assert_array_equal(bm.y, bm_cached.y)

    # 2. Public UCR: GunPoint
    gp = load_ucr("GunPoint", cache_dir=cache_dir)
    assert gp.X.shape == (200, 150, 1)
    assert gp.X.dtype == np.float32
    assert gp.y.shape == (200,)
    assert gp.split == "public"
    assert gp.meta["n_classes"] == 2
    assert np.isfinite(gp.X).all()
    assert (cache_dir / "ucr_GunPoint.npz").exists()

    gp_cached = load_ucr("GunPoint", cache_dir=cache_dir)
    assert gp_cached.meta["source"] == "cache"
    np.testing.assert_array_equal(gp.X, gp_cached.X)
    np.testing.assert_array_equal(gp.y, gp_cached.y)

    # 3. Public donor pool builder on already-cached public sets (allow_holdout3=False)
    pool = build_public_donor_pool(
        include_ucr=True,
        include_uea=True,
        ucr_datasets=("GunPoint",),
        uea_datasets=("BasicMotions",),
        cache_dir=cache_dir,
    )
    assert len(pool) == 6  # 2 classes in GunPoint + 4 classes in BasicMotions
    assert all(k[0] in ("GunPoint", "BasicMotions") for k in pool)


def test_real_panels_and_optional_panel_helper() -> None:
    if (LEGACY_BENCH_DATA_DIR / "sp500" / "individual_stocks_5yr.zip").exists():
        sp = load_sp500(freq="W")
        assert sp.X.ndim == 3 and sp.X.shape[0] > 300 and sp.X.shape[2] == 1
        assert sp.X.dtype == np.float32
        assert sp.y.shape == (sp.X.shape[0],)
        assert sp.split == "public"
        assert np.isfinite(sp.X).all()

    if (LEGACY_BENCH_DATA_DIR / "bdg2" / "electricity_cleaned.csv").exists():
        bdg = load_bdg2(freq="W", meters=("electricity",))
        assert bdg.X.ndim == 3 and bdg.X.shape[0] > 500 and bdg.X.shape[2] == 1
        assert bdg.X.dtype == np.float32
        assert bdg.y.shape == (bdg.X.shape[0],)
        assert bdg.split == "public"
        assert np.isfinite(bdg.X).all()

    for opt_name in ("Berka", "Rossmann", "Low Carbon London"):
        res = check_optional_panel(opt_name, probe_remote=False)
        assert res["status"] == "unavailable"
