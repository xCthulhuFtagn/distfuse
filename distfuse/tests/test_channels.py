"""ChannelDistance: своё расстояние на своих каналах, веса каналов, записи как «взгляды», своё расстояние пользователя."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

from distfuse import DistLabelLagFuse, DistLagFuse, to_wide
from distfuse.datasets import synthetic as S
from distfuse.distances import (BaseDistance, ChannelDistance, DistanceMatrices, FusedDistance, OrdinalDistance,
                                SpearmanDistance, channel_selector, default_components)

PARAMS = dict(min_cluster_size=10, min_samples=3)


class EuclidDistance(BaseDistance):
    """Своё расстояние в десять строк: евклидово между z-нормированными рядами."""

    def __init__(self, scale=1.0):
        self.scale = scale

    def pairwise(self, X, Y=None):
        z = lambda v: (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-12)
        x = z(np.asarray(X, dtype=np.float64))
        y = x if Y is None else z(np.asarray(Y, dtype=np.float64))
        return self.scale * np.sqrt(np.maximum((x * x).sum(1)[:, None] + (y * y).sum(1)[None] - 2 * x @ y.T, 0))


@pytest.fixture(scope="module")
def panel():
    """3 канала, 20 классов по 8 объектов + 32 фоновых, T = 500."""
    return S.make_scaling(3, "shared", 5, n_per_class=8)


@pytest.fixture(scope="module")
def wide(panel):
    x, _ = panel
    return to_wide(x, ["ch_a", "ch_b", "level"], pd.period_range("2015-01-05", periods=500, freq="W").astype(str))


def fused(x, distance):
    with DistanceMatrices(distance).transform(x) as dist:
        return np.array(dist.fused)


def test_default_is_fused_distance_on_every_channel(panel):
    x, _ = panel
    a = DistLagFuse(**PARAMS).fit(x)
    b = DistLagFuse(distance=ChannelDistance(), **PARAMS).fit(x)
    c = DistLagFuse(distance=FusedDistance(), **PARAMS).fit(x)
    assert np.array_equal(a.labels_, b.labels_) and np.array_equal(a.labels_, c.labels_)


def test_grouping_channels_changes_nothing(panel):
    """Объединение каналов в одну запись — удобство: общая матрица та же, побитово."""
    x, _ = panel
    separate = ChannelDistance([("a", FusedDistance(), [0]), ("b", FusedDistance(), [1]), ("c", FusedDistance(), [2])])
    grouped = ChannelDistance([("ab", FusedDistance(), [0, 1]), ("c", FusedDistance(), [2])])
    assert np.array_equal(fused(x, separate), fused(x, grouped))
    equal = ChannelDistance(weights={0: 2, 1: 2, 2: 2})        # равные веса — то же, что веса 1
    assert np.array_equal(fused(x, equal), fused(x, ChannelDistance()))


def test_channel_weights(panel):
    x, _ = panel
    with DistanceMatrices(views=True).transform(x) as dist:
        views = {k: np.array(v) for k, v in dist.views.items()}
    weighted = fused(x, ChannelDistance(weights={0: 2, 2: 0}))
    assert np.allclose(weighted, (2 * views["0"] + views["1"]) / 3)
    one = fused(x, ChannelDistance(weights={1: 0, 2: 0}))
    assert np.allclose(one, views["0"])


def test_names_from_wide_table(wide):
    cd = ChannelDistance([("signals", FusedDistance(), ["ch_a", "ch_b"]),
                          ("level", SpearmanDistance(lag=5), channel_selector("^lev"))])
    est = DistLagFuse(distance=cd, **PARAMS).fit(wide)
    assert est.channel_names_ == ["ch_a", "ch_b", "level"] and est.view_names_ == ["signals", "level"]
    assert est.variant_name_ == "DistLagFuse+O+сдвиг1 · фон LR · по каналам"     # у остатка сдвиг в stage 1
    dlf = DistLabelLagFuse(distance=cd, **PARAMS).fit(wide)
    assert dlf.view_names_ == ["signals", "level"] and dlf.view_labels_.shape == (len(wide), 2)


def test_resolution_errors(panel, wide):
    x, _ = panel
    with pytest.raises(ValueError, match="двух записях"):
        ChannelDistance([("a", FusedDistance(), [0, 1]), ("b", SpearmanDistance(), [1, 2])]).resolve(3)
    with pytest.raises(ValueError, match="не попали"):
        ChannelDistance([("a", FusedDistance(), [0])]).resolve(3)          # remainder="error" по умолчанию
    assert [e.channels for e in ChannelDistance([("a", FusedDistance(), [0])], remainder="drop").resolve(3).entries] \
        == [[0]]
    rest = ChannelDistance([("a", FusedDistance(), [0])], remainder=SpearmanDistance()).resolve(3, ["s", "r", "b"])
    assert [e.name for e in rest.entries] == ["a", "r", "b"]
    with pytest.raises(ValueError, match="ни одного канала"):
        ChannelDistance([("a", FusedDistance(), [])]).resolve(3)
    with pytest.raises(ValueError, match="нет канала"):
        ChannelDistance([("a", FusedDistance(), ["ch_x"])], remainder="drop").resolve(3, ["ch_a", "ch_b", "b"])
    with pytest.raises(ValueError, match="именем"):
        DistLagFuse(distance=ChannelDistance([("a", FusedDistance(), ["ch_a"])], remainder="drop")).fit(x)
    with pytest.raises(ValueError, match="погод|нет канала|ключ"):
        ChannelDistance(weights={"weather": 1}).resolve(3, ["ch_a", "ch_b", "b"])
    with pytest.raises(ValueError, match="совпадают с параметрами"):
        ChannelDistance([("weights", FusedDistance(), [0])], remainder="drop").resolve(3)
    dropped = ChannelDistance([("a", "drop", [0]), ("b", FusedDistance(), [1, 2])]).resolve(3)
    assert [e.name for e in dropped.entries] == ["b"]                   # канал выключенной записи не в remainder


def test_nested_params_through_pipeline_and_grid(panel):
    x, y = panel
    cd = ChannelDistance([("signals", FusedDistance(default_components()), [0, 1]),
                          ("level", SpearmanDistance(lag=5), [2])])
    pipe = make_pipeline(DistLagFuse(distance=cd, background_rule=None, **PARAMS))
    keys = pipe.get_params()
    assert "distlagfuse__distance__signals__sp__lag" in keys and "distlagfuse__distance__level__lag" in keys
    pipe.set_params(distlagfuse__distance__signals__ord="drop", distlagfuse__distance__level__lag=3)
    assert cd.channels[0][1].components[2][1] == "drop" and cd.channels[1][1].lag == 3
    assert cd.channels[1][2] == [2]                                    # каналы записи сохранились
    twin = clone(pipe)
    assert twin.get_params()["distlagfuse__distance__level__lag"] == 3
    idx = np.arange(len(x))
    search = GridSearchCV(pipe, {"distlagfuse__distance__level__lag": [0, 3]}, cv=[(idx, idx)],
                          scoring=lambda est, X, yy: adjusted_rand_score(yy, est[-1].labels_)).fit(x, y)
    assert search.best_params_["distlagfuse__distance__level__lag"] in (0, 3)


def test_stage2_on_some_channels(wide):
    stage2 = ChannelDistance([("ch_a", SpearmanDistance(lag="auto", denoise_window=7, preprocess=None), ["ch_a"])],
                             remainder="drop", normalize=None)
    est = DistLagFuse(stage2=stage2, **PARAMS).fit(wide)
    assert est.n_clusters_ > 0
    with pytest.raises(ValueError, match="stage2 не задаёт"):
        DistLabelLagFuse(stage2=stage2, **PARAMS).fit(wide)            # у записи «ch_b» нет расстояния stage 2


def test_custom_distance_on_every_level(panel):
    """Своё расстояние (только pairwise) работает на всех уровнях: одно на всех каналах, в смеси, по каналам,
    в stage 2 и в признаках."""
    x, y = panel
    own = EuclidDistance()
    levels = [own, FusedDistance([("sp", SpearmanDistance()), ("eu", EuclidDistance())]),
              ChannelDistance([("a", own, [0, 1]), ("b", FusedDistance(), [2])])]
    for distance in levels:
        est = DistLagFuse(distance=distance, background_rule=None, **PARAMS).fit(x)
        assert est.labels_.shape == (len(x),)
    est = DistLagFuse(stage2=EuclidDistance(), background_rule=None, **PARAMS).fit(x)
    assert est.n_clusters_ > 0
    big = fused(x[:, :, :1], EuclidDistance(scale=1024.0))           # шкала не важна: в общей матрице — ранги
    assert np.array_equal(big, fused(x[:, :, :1], EuclidDistance()))
    with pytest.raises(TypeError):
        DistLagFuse(distance=FusedDistance([("x", "not a distance")])).fit(x)


def test_inductive_pairwise(panel):
    """ChannelDistance на новых объектах: ранги — по обучающим объектам, размер (n_new, n_ref)."""
    x, _ = panel
    cd = ChannelDistance([("a", FusedDistance(), [0, 1]), ("b", OrdinalDistance(), [2])]).fit(x[:150])
    d = cd.pairwise(x[150:], x[:10])
    assert d.shape == (len(x) - 150, 10) and np.isfinite(d).all() and (d >= 0).all() and (d <= 1).all()
    self_d = cd.pairwise(x[:20])
    assert np.allclose(np.diag(self_d), 0)


class LearnedDistance(BaseDistance):
    """Своё расстояние с состоянием из fit: масштаб — медиана рядов обучающего набора."""

    def fit(self, X, y=None):
        self.scale_ = float(np.median(np.abs(X))) + 1e-12
        return self

    def pairwise(self, X, Y=None):
        Y = X if Y is None else Y
        return np.abs(np.asarray(X)[:, None, :] / self.scale_ - np.asarray(Y)[None, :, :] / self.scale_).mean(-1)


class FuncDistance(BaseDistance):
    def __init__(self, metric=None):
        self.metric = metric

    def pairwise(self, X, Y=None):
        Y = X if Y is None else Y
        return np.array([[self.metric(a, b) for b in Y] for a in X])


def test_custom_distance_state_and_keys(panel):
    """fit своего расстояния вызывается и в stage 1; функции в параметрах и одноимённые локальные классы не ломают
    объединение одинаковых компонент."""
    x, _ = panel
    x = x[:60, :120]
    est = DistLagFuse(distance=LearnedDistance(), background_rule=None, min_cluster_size=5, min_samples=2).fit(x)
    assert est.labels_.shape == (60,)
    with DistanceMatrices(LearnedDistance()).transform(x) as dist:
        assert np.isfinite(np.array(dist.fused)).all()
    func = FuncDistance(metric=lambda a, b: float(np.abs(a - b).sum()))
    DistLagFuse(distance=func, background_rule=None, min_cluster_size=5, min_samples=2).fit(x)

    def make(p):
        class Local(BaseDistance):
            def pairwise(self, X, Y=None):
                Y = X if Y is None else Y
                return (np.abs(np.asarray(X)[:, None, :] - np.asarray(Y)[None, :, :]) ** p).mean(-1)
        return Local()

    both = fused(x[:, :, :1], FusedDistance([("a", make(1)), ("b", make(3))]))
    first = fused(x[:, :, :1], FusedDistance([("a", make(1))]))
    assert not np.array_equal(both, first)                         # две разные компоненты, а не одна дважды


def test_stage2_channel_distance_is_not_ranked(panel):
    from distfuse.cluster._stage2 import Stage2
    x, _ = panel
    spearman = SpearmanDistance(lag="auto", denoise_window=7, preprocess=None)
    parts = Stage2.from_distance(ChannelDistance([("all", spearman, slice(None))]), 3).parts
    assert all(isinstance(d, SpearmanDistance) for _, d, _ in parts)
    a = DistLagFuse(stage2=ChannelDistance([("all", spearman, slice(None))]), **PARAMS).fit(x)
    b = DistLagFuse(**PARAMS).fit(x)
    assert np.array_equal(a.labels_, b.labels_)


def test_composition_edge_cases():
    fd = FusedDistance(tuple(default_components()))
    fd.set_params(sp="drop")
    assert dict(fd.components)["sp"] == "drop" and not hasattr(fd, "sp")
    cd = ChannelDistance([("a", FusedDistance(), [0])], remainder="drop")
    cd.set_params(channels=[("b", SpearmanDistance(), [0])], b__lag=4)
    assert cd.channels[0][1].lag == 4
    assert DistLagFuse(distance=ChannelDistance()).variant_name_ == "DistLagFuse+O · фон LR · по каналам"
    with pytest.raises(ValueError, match="нет канала"):
        ChannelDistance([("a", FusedDistance(), slice("ch_a", "nope"))]).resolve(2, ["ch_a", "ch_b"])
    ChannelDistance(channels=[("a", FusedDistance())]).get_params(deep=True)   # неверный формат: ошибку даст resolve
