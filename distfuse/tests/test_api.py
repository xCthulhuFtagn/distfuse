"""Интерфейс кластеризаторов в стиле scikit-learn, параметры и крайние случаи."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from distfuse import DistLabelLagFuse, DistLagFuse, SeriesTransformer, check_panel, encode_labels, evaluate, to_wide
from distfuse.datasets import synthetic as S
from distfuse.distances import (DistanceMatrices, FusedDistance, OrdinalDistance, ScatteringDistance,
                                SpearmanDistance, default_components)
from distfuse.metrics import ari_all, ari_strict, background_f1, pair_f1

ESTIMATORS = [DistLagFuse, DistLabelLagFuse]


@pytest.fixture(scope="module")
def small():
    """Маленький набор: 20 классов по 20 объектов + 80 фоновых, 2 канала, T = 500."""
    return S.make_scaling(2, "shared", 7, n_per_class=20)


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_params_and_clone(cls):
    est = cls(distance=FusedDistance(default_components()), min_cluster_size=20)
    params = est.get_params()
    assert params["min_cluster_size"] == 20 and params["distance__sp__lag"] is None
    est.set_params(distance__sp__lag=5, distance__ord="drop", conf=0.7)
    assert est.distance.components[0][1].lag == 5 and est.distance.components[2][1] == "drop" and est.conf == 0.7
    twin = clone(est)
    assert twin.get_params()["distance__sp__lag"] == 5 and twin.distance is not est.distance
    assert not hasattr(est, "labels_")


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_fit_predict(cls, small):
    x, y = small
    est = cls(min_cluster_size=15, min_samples=5)
    labels = est.fit_predict(x)
    assert labels is est.labels_
    assert labels.shape == (len(x),) and labels.dtype == np.int64
    assert set(np.unique(labels[labels < 0])) <= {-1, -2}
    assert est.n_clusters_ == len(np.unique(labels[labels >= 0]))
    assert est.n_background_ == int((labels == -1).sum()) and est.n_abstain_ == int((labels == -2).sum())
    assert est.n_channels_ == 2 and est.n_timestamps_ == 500 and est.channel_names_ is None
    assert est.view_names_ == ["0", "1"]
    assert np.array_equal(est.partition_ >= 0, labels >= 0)
    assert ari_all(y, labels) > 0.5


def test_single_channel_2d_input(small):
    x, _ = small
    a = DistLagFuse(min_cluster_size=15, min_samples=5).fit(x[:, :, 0])
    b = DistLagFuse(min_cluster_size=15, min_samples=5).fit(x[:, :, :1])
    assert np.array_equal(a.labels_, b.labels_)


def test_wide_dataframe_input(small):
    """Широкая таблица «канал__период» даёт те же метки, что панель, и имена каналов."""
    x, _ = small
    wide = to_wide(x, ["ch_a", "ch_b"], pd.period_range("2015-01-05", periods=500, freq="W").astype(str))
    a = DistLagFuse(min_cluster_size=15, min_samples=5).fit(wide)
    b = DistLagFuse(min_cluster_size=15, min_samples=5).fit(x)
    assert np.array_equal(a.labels_, b.labels_)
    assert a.channel_names_ == ["ch_a", "ch_b"] and a.view_names_ == ["ch_a", "ch_b"]


def test_background_rule_none_and_r(small):
    x, _ = small
    none = DistLagFuse(background_rule=None, min_cluster_size=15, min_samples=5).fit(x)
    r = DistLagFuse(background_rule="R", min_cluster_size=15, min_samples=5).fit(x)
    assert none.view_stage1_labels_ is None
    assert np.array_equal(none.partition_, r.partition_)          # R меняет только «фон / воздержание»


def test_invalid_input_and_params():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        check_panel(np.zeros((3, 50, 2, 1)))
    with pytest.raises(ValueError):
        check_panel(np.full((5, 50), np.nan))
    with pytest.raises(ValueError, match="короче минимума"):
        DistLagFuse().fit(rng.random((20, 20)))                       # короче минимума для ordinal
    with pytest.raises(ValueError):
        DistLagFuse(background_rule="X").fit(rng.random((20, 60)))
    with pytest.raises(ValueError):
        DistLagFuse(stage2=SpearmanDistance(lag=-1)).fit(rng.random((20, 60)))
    for params in [dict(stage1_method="tree"), dict(noise="drop"), dict(conf=1.5)]:
        with pytest.raises(ValueError):
            DistLagFuse(**params).fit(rng.random((20, 60)))
    for old in [dict(lag=5), dict(weights=(1, 2, 1)), dict(preprocess="log"), dict(denoise_window=7)]:
        with pytest.raises(TypeError):                               # старые параметры заменены расстояниями
            DistLagFuse(**old)


def test_length_check_uses_distance():
    """Минимальная длина ряда — от расстояний этого fit: без ordinal 20 отсчётов хватает."""
    rng = np.random.default_rng(0)
    est = DistLagFuse(background_rule=None, min_cluster_size=5, min_samples=2)
    with pytest.raises(ValueError, match="короче минимума"):
        est.fit(rng.random((30, 20)))
    est.set_params(distance=FusedDistance(weights={"ord": 0}))
    est.fit(rng.random((30, 20)))


def test_precomputed_requirements(small):
    x, _ = small
    with DistanceMatrices().transform(x) as dist:
        with pytest.raises(ValueError, match="precomputed"):
            DistLagFuse(background_rule=None).fit(dist)                  # свои расстояния к готовым матрицам не применяются
        with pytest.raises(ValueError, match="background_distance"):
            DistLagFuse(distance="precomputed", background_distance=FusedDistance()).fit(dist)
    with pytest.raises(ValueError, match="PanelDistances"):
        DistLagFuse(distance="precomputed").fit(x)
    with pytest.raises(ValueError, match="background_rule"):
        DistLagFuse(background_rule=None, background_distance=FusedDistance()).fit(x)


def test_synthetic_does_not_touch_global_rng():
    np.random.seed(123)
    expected = np.random.rand()
    np.random.seed(123)
    S.make_scaling(1, "shared", 5, n_per_class=2)
    assert np.random.rand() == expected


def test_metrics_basic():
    y = np.array([0, 0, 1, 1, -1, -1])
    perfect = np.array([5, 5, 7, 7, -1, -1])
    assert ari_all(y, perfect) == pytest.approx(1.0)
    assert pair_f1(y, perfect) == pytest.approx(1.0)
    assert background_f1(y, perfect) == pytest.approx(1.0)
    abstain = np.array([5, 5, 7, 7, -2, -2])
    assert background_f1(y, abstain) == 0.0
    assert ari_strict(y, perfect) == pytest.approx(1.0)
    out = evaluate(np.array([0, 0, 1, 1]), np.array([3, 3, 4, -2]))
    assert out["background_f1"] is None and out["abstain_share"] == 0.25
    codes, mask = encode_labels(["x", None, "y", "x"])
    assert mask.tolist() == [True, False, True, True] and codes[0] == codes[3] != codes[2]


def test_preprocess_keeps_order_of_signed_series():
    from scipy.stats import rankdata
    from distfuse.distances._kernels import preprocess
    rng = np.random.default_rng(0)
    signed = rng.normal(-1.0, 0.3, (3, 200))
    signed[:, 0] = 1.0                                  # max > 0, а 80-й процентиль < 0
    assert (np.quantile(signed, 0.8, 1) < 0).all()
    raw = rankdata(signed, axis=1)
    assert np.array_equal(rankdata(preprocess(signed, "log"), axis=1), raw)
    assert np.array_equal(rankdata(preprocess(signed, "legacy"), axis=1), signed.shape[1] + 1 - raw)   # перевёрнут
    sparse = np.zeros((2, 100))
    sparse[:, [5, 50]] = 3.0                            # 80-й процентиль 0: делитель 1e-8 в обоих вариантах
    assert np.array_equal(preprocess(sparse, "log"), preprocess(sparse, "legacy"))
    counts = rng.poisson(4, (4, 100)).astype(float)
    assert np.array_equal(preprocess(counts, "log"), preprocess(counts, "legacy"))
    with pytest.raises(ValueError):
        preprocess(counts, "exp")


def test_preprocess_parameter(small):
    x, _ = small
    nonneg = np.abs(x)                                  # на неотрицательных рядах "log" и "legacy" совпадают
    legacy = FusedDistance([("sp", SpearmanDistance(preprocess="legacy")),
                            ("sc", ScatteringDistance(preprocess="legacy")), ("ord", OrdinalDistance())])
    a = DistLagFuse(min_cluster_size=15, min_samples=5).fit(nonneg)
    b = DistLagFuse(distance=legacy, min_cluster_size=15, min_samples=5).fit(nonneg)
    assert np.array_equal(a.labels_, b.labels_)
    with pytest.raises(ValueError):
        DistLagFuse(distance=FusedDistance([("sc", ScatteringDistance(preprocess="exp"))])).fit(nonneg)


def test_weights_parameter(small):
    x, _ = small
    assert DistLagFuse().variant_name_ == "DistLagFuse+O · фон LR"
    plain = DistLagFuse(distance=FusedDistance(weights={"ord": 0}), background_rule=None)
    assert plain.variant_name_ == "DistLagFuse · веса sp:1 sc:2 ord:0"
    spearman = DistLagFuse(distance=FusedDistance(weights={"sc": 0, "ord": 0}), background_rule=None,
                           min_cluster_size=15, min_samples=5).fit(x)
    assert spearman.n_clusters_ > 0
    only = DistLagFuse(distance=SpearmanDistance(), background_rule=None, min_cluster_size=15, min_samples=5).fit(x)
    assert np.array_equal(only.labels_, spearman.labels_)       # одно расстояние = смесь из него одного
    for bad in [dict(weights={"sp": -1}), dict(weights={"spp": 1}), dict(weights={"sp": 0, "sc": 0, "ord": 0})]:
        with pytest.raises(ValueError):
            DistLagFuse(distance=FusedDistance(**bad)).fit(x)


def test_stage_parameters(small):
    x, _ = small
    leaf = DistLagFuse(stage1_method="leaf", stage2=SpearmanDistance(lag="auto", denoise_window=1, preprocess=None),
                       min_cluster_size=15, min_samples=5).fit(x)
    assert leaf.n_clusters_ > 0
    with pytest.raises(ValueError):
        DistLagFuse(stage2=SpearmanDistance(denoise_window=0)).fit(x)
    with pytest.raises(ValueError):
        DistLagFuse(stage2="precomputed").fit(x)


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_noise_assign_covers_everything(cls, small):
    x, y = small
    params = dict(min_cluster_size=15, min_samples=5, noise="assign")
    if cls is not DistLabelLagFuse:
        params["background_rule"] = None
    est = cls(**params).fit(x)
    assert (est.labels_ >= 0).all() and est.n_background_ == 0 and est.n_abstain_ == 0
    keep = cls(**{**params, "noise": "background"}).fit(x)
    if cls is not DistLabelLagFuse:                    # у назначенных до дораздачи метки не меняются
        assigned = keep.labels_ >= 0
        assert np.array_equal(est.labels_[assigned], keep.labels_[assigned])
    with pytest.raises(ValueError):
        DistLagFuse(noise="assign").fit(x)             # правило фона по умолчанию с assign несовместимо


def test_pipeline_with_series_transformer(small):
    from sklearn.pipeline import make_pipeline
    x, _ = small
    pipe = make_pipeline(SeriesTransformer("diff"), DistLagFuse(min_cluster_size=15, min_samples=5))
    labels = pipe.fit_predict(x)
    direct = DistLagFuse(min_cluster_size=15, min_samples=5).fit(np.diff(x.astype(np.float64), axis=1))
    assert np.array_equal(labels, direct.labels_)


def test_constant_and_sparse_rows(small):
    """Постоянные ряды и ряды, которые медианный фильтр превращает в нули: stage 2 без сдвига не падает (в 0.2.0
    падал), пользователь получает предупреждение. В матрице stage 1 у постоянного ряда, как в 0.2.0, точная ветка
    даёт ρ = NaN («дальше всех» после ECDF), блочная — ρ = 0."""
    from distfuse.distances._kernels import spearman_map
    from distfuse.distances._storage import Scratch
    x, _ = small
    x = x.copy()
    x[:5] = 3.0                                          # постоянные во всех каналах
    x[5:10] = 0.0
    x[5:10, ::97] = 1.0                                  # редкие одиночные всплески: после фильтра окна 7 — нули
    with pytest.warns(UserWarning, match="постоянн"):
        est = DistLagFuse(stage2=SpearmanDistance(denoise_window=7, preprocess=None),
                          min_cluster_size=15, min_samples=5).fit(x)
    assert est.labels_.shape == (len(x),)
    with Scratch(n=len(x)) as scratch:
        exact = np.array(spearman_map(x[:, :, 0], scratch, "a", exact_max_n=10_000))
        blocked = np.array(spearman_map(x[:, :, 0], scratch, "b", exact_max_n=10))
    assert np.isnan(exact[0, 10:]).all() and np.isfinite(exact[10:, 10:]).all()
    assert np.allclose(blocked[0, 10:], 0.5)


def test_fallback_hdbscan_keeps_matrix(monkeypatch):
    """Запасной путь stage 1 (sklearn не 1.8.0) не портит матрицу на диске: её потом читают другие шаги."""
    import distfuse.cluster._stage1 as stage1
    from distfuse.distances._storage import Scratch
    monkeypatch.setattr(stage1, "_DENSE_OK", False)
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(60, 2))
    with Scratch(n=60) as scratch:
        d = scratch.newmap("d", 60, np.float64)
        d[:] = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
        before = np.array(d)
        with pytest.warns(RuntimeWarning):
            stage1.dense_hdbscan(d, 5, 3, scratch)
        assert np.array_equal(np.array(d), before)


def test_ordinal_flat_windows():
    """По умолчанию плоское окно — паттерн «рост», как в 0.2.0 (6 корзин на шаг, профиль прежний побитово);
    flat_bin=True — отдельная корзина, и разреженный ряд не похож на монотонно растущий."""
    from distfuse.distances import OrdinalDistance
    from distfuse.distances._kernels import ORD_LAGS, ordinal_profile
    from distfuse.features import OrdinalFeatures
    z = np.zeros((3, 100))
    z[1, ::30] = 5.0
    z[2] = np.arange(100.0)

    def cos_dist(p):
        return 1 - p[1] @ p[2] / np.linalg.norm(p[1]) / np.linalg.norm(p[2])

    p = ordinal_profile(z)
    assert p.shape[1] == 6 * len(ORD_LAGS) and cos_dist(p) < 0.1
    sep = ordinal_profile(z, flat_bin=True)
    assert sep.shape[1] == 7 * len(ORD_LAGS) and cos_dist(sep) > 0.5
    assert np.allclose(OrdinalDistance().pairwise(z)[1, 2], cos_dist(p))
    assert np.allclose(OrdinalDistance(flat_bin=True).pairwise(z)[1, 2], cos_dist(sep))
    smooth = np.random.default_rng(0).random((4, 100))
    assert np.array_equal(ordinal_profile(smooth, flat_bin=True)[:, :6], ordinal_profile(smooth)[:, :6])
    names = OrdinalFeatures(lags=(1,), flat_bin=True).fit(z).get_feature_names_out()
    assert list(names[-1:]) == ["ord_l1_flat"] and len(OrdinalFeatures(lags=(1,)).fit(z).get_feature_names_out()) == 6
    with pytest.raises(ValueError):
        OrdinalDistance(flat_bin="auto").pairwise(z)

