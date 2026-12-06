"""Тесты изменений 0.4.1: настраиваемый candidate_lags у SpearmanDistance (включая giant_group_stage2)
и масштабирование нижней границы min_ms при D >= 2 в правиле фона PLSCAN."""
import numpy as np
import pytest
from sklearn.base import clone

from distfuse import DistLabelLagFuse, DistLagFuse, evaluate
from distfuse.cluster._stage1_auto import select_plscan
from distfuse.cluster._stage2 import CoreDistances, Stage2, stage2_group
from distfuse.datasets import synthetic as S
from distfuse.distances import ChannelDistance, DistanceMatrices, FusedDistance, SpearmanDistance, default_components
from distfuse.distances._storage import Scratch


@pytest.fixture(scope="module")
def small():
    return S.make_scaling(2, "shared", 202609701, n_per_class=5)


def test_spearman_candidate_lags_validation_and_clone():
    assert SpearmanDistance().candidate_lags == (0, 3, 10, 25)
    custom_list = [0, 3, 6, 10, 18, 30]
    est = SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None, candidate_lags=custom_list)
    assert est.candidate_lags is custom_list
    twin = clone(est)
    assert twin.candidate_lags == custom_list and twin.candidate_lags is not custom_list
    assert twin.get_params() == est.get_params()

    fused = FusedDistance(default_components()).set_params(sp__candidate_lags=(0, 6, 12))
    assert clone(fused).get_params()["sp__candidate_lags"] == (0, 6, 12)

    arr_est = SpearmanDistance(lag="auto_tune", candidate_lags=np.array([0, 4, 12]))
    assert np.array_equal(clone(arr_est).candidate_lags, np.array([0, 4, 12]))

    x_small = np.random.default_rng(0).normal(size=(10, 40))
    for bad in [(), [], None, 5, "03", b"03", {0, 3}, {0: 1}, (-1, 3), (True, 3), (False,), (0, 1.5), np.array([[0, 3]])]:
        with pytest.raises(ValueError, match="candidate_lags"):
            SpearmanDistance(lag="auto_tune", candidate_lags=bad)._check()
        with pytest.raises(ValueError, match="candidate_lags"):
            SpearmanDistance(lag="auto_tune", candidate_lags=bad).cumulative_pairwise(x_small)
        if bad is not None:
            with pytest.raises(ValueError, match="candidate_lags"):
                est.cumulative_pairwise(x_small, candidate_lags=bad)


def test_cumulative_pairwise_uses_instance_and_matches_individual():
    rng = np.random.default_rng(42)
    x_500 = rng.normal(size=(24, 500))
    x_500[0] = 2.0  # постоянный ряд
    custom = (0, 3, 6, 10, 18, 30)
    s2 = SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None, candidate_lags=custom)
    cum = s2.cumulative_pairwise(x_500)
    assert list(cum) == list(custom)
    for L in custom:
        ref_zero_as_lag = SpearmanDistance(lag=L, denoise_window=7, preprocess=None).pairwise(x_500)
        ref_zero_as_none = SpearmanDistance(lag=L if L > 0 else None, denoise_window=7, preprocess=None).pairwise(x_500)
        assert np.allclose(cum[L], ref_zero_as_lag, atol=1e-12)
        assert np.allclose(cum[L], ref_zero_as_none, atol=1e-12)

    # Масштабирование относительно T = 500 и ненулевой старт сетки
    x_250 = rng.normal(size=(20, 250))
    s2_nonzero = SpearmanDistance(lag="auto_tune", denoise_window=1, preprocess="log", candidate_lags=(3, 10, 30))
    cum_250 = s2_nonzero.cumulative_pairwise(x_250)
    expected_250 = [max(1, int(round(l * 250 / 500))) for l in (3, 10, 30)]  # [2, 5, 15]
    assert list(cum_250) == expected_250
    for L in expected_250:
        ref = SpearmanDistance(lag=L, denoise_window=1, preprocess="log").pairwise(x_250)
        assert np.allclose(cum_250[L], ref, atol=1e-12)


def test_stage2_matrices_by_lag_multichannel_and_consistency(small):
    x, _ = small
    rows = np.arange(20)
    custom = (0, 3, 6, 10, 18, 30)
    st2 = Stage2.from_distance(
        SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None, candidate_lags=custom),
        x.shape[2],
    )
    by_lag = st2.matrices_by_lag(x, rows)
    assert list(by_lag) == list(custom)
    for L, mat in by_lag.items():
        ref = Stage2.from_distance(
            SpearmanDistance(lag=L, denoise_window=7, preprocess=None), x.shape[2]
        ).matrix(x, rows)
        assert np.allclose(mat, ref, atol=1e-12)

    # Смешанный multi-channel: один канал auto_tune, другой с фиксированным lag="auto"
    mixed = Stage2.from_distance(
        ChannelDistance([
            ("c0", SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None, candidate_lags=(0, 4, 12)), [0]),
            ("c1", SpearmanDistance(lag="auto", denoise_window=7, preprocess=None), [1]),
        ]),
        2,
    )
    mixed_by_lag = mixed.matrices_by_lag(x, rows)
    assert list(mixed_by_lag) == [0, 4, 12]
    m1 = SpearmanDistance(lag="auto", denoise_window=7, preprocess=None).pairwise(x[rows, :, 1])
    c0_cum = SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None).cumulative_pairwise(
        x[rows, :, 0], candidate_lags=(0, 4, 12)
    )
    for L in (0, 4, 12):
        assert np.allclose(mixed_by_lag[L], (c0_cum[L] + m1) / 2.0, atol=1e-12)

    # Несовпадающие candidate_lags у разных каналов auto_tune должны явно отвергаться
    mismatched = Stage2.from_distance(
        ChannelDistance([
            ("c0", SpearmanDistance(lag="auto_tune", candidate_lags=(0, 3, 10)), [0]),
            ("c1", SpearmanDistance(lag="auto_tune", candidate_lags=(0, 5, 25)), [1]),
        ]),
        2,
    )
    with pytest.raises(ValueError, match="одинаковые ключи сдвигов"):
        mismatched.matrices_by_lag(x, rows)
    # При явном candidate_lags оба канала используют общую сетку
    assert list(mismatched.matrices_by_lag(x, rows, candidate_lags=(0, 4))) == [0, 4]


def test_end_to_end_auto_tune_custom_candidate_lags(small):
    x, y = small
    s2 = SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None, candidate_lags=(0, 3, 6, 10, 18, 30))
    lf = DistLagFuse(min_cluster_size="auto", min_samples="auto", stage2=s2).fit(x)
    dlf = DistLabelLagFuse(min_cluster_size="auto", min_samples="auto", stage2=s2).fit(x)
    assert evaluate(y, lf.labels_)["ari_all"] > 0.65
    assert evaluate(y, dlf.labels_)["ari_all"] > 0.50
    assert np.array_equal(lf.labels_, clone(lf).fit(x).labels_)
    assert np.array_equal(dlf.labels_, clone(dlf).fit(x).labels_)


def test_giant_group_stage2_auto_tune():
    """При len(group) > stage2_max_group и lag='auto_tune' giant_group_stage2 выбирает best_L на подвыборке
    через _select_group_lag и передаёт этот best_L в stage2.rect вместо отката к lag_of(T)."""
    rng = np.random.default_rng(2026)
    n_per, length = 45, 500
    t = np.linspace(0, 4 * np.pi, length)
    base_a = np.sin(t) + 0.5 * np.sin(3 * t)
    base_b = np.sin(t) - 0.5 * np.sin(3 * t)
    rows = []
    for base in (base_a, base_b):
        for _ in range(n_per):
            shift = int(rng.integers(-22, 23))
            s0 = np.roll(base, shift) + 0.05 * rng.normal(size=length)
            s1 = np.roll(base, shift) + 0.05 * rng.normal(size=length)
            rows.append(np.column_stack([s0, s1]))
    x = np.asarray(rows, dtype=np.float32)
    group = np.arange(len(x))

    # Сетка специально НЕ содержит lag_of(500)=10, чтобы проверить отсутствие тихого отката к lag_of(T)
    s2 = SpearmanDistance(lag="auto_tune", denoise_window=7, preprocess=None, candidate_lags=(0, 3, 25))
    stage2 = Stage2.from_distance(s2, 2)
    p = stage2_group(x, group, 0, stage2, max_group=40)

    assert bool(p["reliable"]) is True
    assert p["lag"] in (0, 3, 25) and p["lag"] != 10
    assert "giant" in p["note"] and f"lag={p['lag']}" in p["note"]
    assert isinstance(p["D"], CoreDistances)

    core = p["D"].core
    ref_rect = Stage2.from_distance(
        SpearmanDistance(lag=p["lag"], denoise_window=7, preprocess=None), 2
    ).rect(x, group, group[core])
    assert np.allclose(p["D"].rect, ref_rect, atol=1e-6)

    # Полный цикл кластеризации через giant-путь stage 2
    est_lf = DistLagFuse(
        distance=SpearmanDistance(),
        min_cluster_size=15,
        min_samples=3,
        background_rule=None,
        stage2=s2,
        stage2_max_group=40,
    ).fit(x)
    assert est_lf.max_group_ > 40 and est_lf.n_clusters_ >= 2

    est_dlf = DistLabelLagFuse(
        distance=SpearmanDistance(),
        min_cluster_size=15,
        min_samples=3,
        stage2=s2,
        stage2_max_group=40,
    ).fit(x)
    assert est_dlf.n_clusters_ >= 2


@pytest.mark.parametrize("mode", ["auto", "size", "plscan_35log"])
def test_background_rule_plscan_per_channel_min_ms_scaling(mode):
    """Проверка ветки models.py:193: при D == 1 min_ms=None, при D >= 2 min_ms = max(3, min(10, round(log2 N)))."""
    # 1. D == 1 (N = 120): min_ms=None -> min_samples может быть < 7 (например, 3 при mode='auto')
    x1, _ = S.make_scaling(1, "shared", 202609701, n_per_class=5)
    est1 = DistLagFuse(min_cluster_size=mode, min_samples=mode).fit(x1)
    assert len(est1.background_auto_) == 1
    if mode in ("auto", "size"):
        expected_ms1 = 3 if mode == "auto" else 5
        assert est1.background_auto_[0]["min_samples"] == expected_ms1

    with DistanceMatrices(views=True).fit_transform(x1) as dist1:
        pre1 = DistLagFuse(distance="precomputed", min_cluster_size=mode, min_samples=mode).fit(dist1)
        assert np.array_equal(est1.labels_, pre1.labels_)
        pm = est1.persistence_measure if mode in ("auto", "plscan") else None
        with Scratch(None, len(x1), copies=2) as scratch:
            info1, lab1 = select_plscan(dist1.views["0"], scratch, mode=mode, method=est1.stage1_method,
                                        min_ms=None, persistence_measure=pm)
            assert np.array_equal(est1.view_stage1_labels_[:, 0], lab1)
            assert {k: v for k, v in est1.background_auto_[0].items() if k != "seconds"} == \
                   {k: v for k, v in info1.items() if k != "seconds"}

    # 2. D == 2 (N = 120): round(log2(120)) == 7 -> min_ms == 7
    x2, _ = S.make_scaling(2, "shared", 202609701, n_per_class=5)
    min_ms_2 = max(3, min(10, int(round(np.log2(max(8, len(x2)))))))
    assert min_ms_2 == 7
    est2 = DistLagFuse(min_cluster_size=mode, min_samples=mode).fit(x2)
    assert len(est2.background_auto_) == 2
    for info in est2.background_auto_:
        assert info["min_samples"] >= min_ms_2
        assert min(info["curves"]) >= min_ms_2

    with DistanceMatrices(views=True).fit_transform(x2) as dist2:
        pre2 = DistLagFuse(distance="precomputed", min_cluster_size=mode, min_samples=mode).fit(dist2)
        assert np.array_equal(est2.labels_, pre2.labels_)
        assert (est2.background_min_cluster_size_, est2.background_min_samples_) == \
               (pre2.background_min_cluster_size_, pre2.background_min_samples_)
        pm = est2.persistence_measure if mode in ("auto", "plscan") else None
        with Scratch(None, len(x2), copies=2) as scratch:
            for idx, name in enumerate(est2.view_names_):
                info_v, lab_v = select_plscan(dist2.views[name], scratch, mode=mode, method=est2.stage1_method,
                                              min_ms=min_ms_2, persistence_measure=pm)
                assert np.array_equal(est2.view_stage1_labels_[:, idx], lab_v)
                assert {k: v for k, v in est2.background_auto_[idx].items() if k != "seconds"} == \
                       {k: v for k, v in info_v.items() if k != "seconds"}
                assert {k: v for k, v in pre2.background_auto_[idx].items() if k != "seconds"} == \
                       {k: v for k, v in info_v.items() if k != "seconds"}


def test_background_rule_plscan_min_ms_cap_at_10():
    """При D >= 2 и большом N (round(log2 N) > 10) порог min_ms ограничивается сверху значением 10."""
    rng = np.random.default_rng(11)
    n, length = 1500, 36  # round(log2(1500)) = 11 -> min(10, 11) = 10
    t = np.linspace(0, 2 * np.pi, length)
    x = np.vstack([
        np.stack([np.sin(t + k) + 0.1 * rng.normal(size=(300, length)) for _ in range(2)], axis=2)
        for k in range(5)
    ]).astype(np.float32)
    assert len(x) == 1500
    est = DistLagFuse(distance=SpearmanDistance(), stage2=SpearmanDistance(lag=0, preprocess=None),
                      min_cluster_size="auto", min_samples="auto").fit(x)
    assert len(est.background_auto_) == 2
    for info in est.background_auto_:
        assert info["min_samples"] == 10
        assert list(info["curves"]) == [10]
    with DistanceMatrices(SpearmanDistance(), views=True).fit_transform(x) as dist:
        pre = DistLagFuse(distance="precomputed", stage2=SpearmanDistance(lag=0, preprocess=None),
                          min_cluster_size="auto", min_samples="auto").fit(dist)
    assert np.array_equal(est.labels_, pre.labels_)
