"""Признаки для ColumnTransformer: fit на обучающих строках, transform на новых, имена колонок."""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer, make_column_selector as cols
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from distfuse import DistLagFuse, PanelPreprocessor, SeriesTransformer, to_wide
from distfuse.datasets import synthetic as S
from distfuse.distances import ChannelDistance, FusedDistance, SpearmanDistance
from distfuse.features import DistanceFeatures, OrdinalFeatures, ScatteringFeatures


@pytest.fixture(scope="module")
def table():
    """Широкая таблица: 20 классов по 8 объектов + 32 фоновых, каналы ch_a и ch_b, плюс статичная колонка."""
    x, y = S.make_scaling(2, "shared", 7, n_per_class=8)
    wide = to_wide(x, ["ch_a", "ch_b"], pd.period_range("2015-01-05", periods=500, freq="W").astype(str))
    wide["industry"] = (y % 3).astype(float)
    return wide, y


def features():
    return ColumnTransformer([
        ("ch_a_sc", ScatteringFeatures(), cols(pattern=r"^ch_a__")),
        ("ch_a_ord", OrdinalFeatures(), cols(pattern=r"^ch_a__")),
        ("signals", DistanceFeatures(references=6), cols(pattern=r"^(?:ch_a|ch_b)__")),
        ("static", "passthrough", ["industry"]),
    ]).set_output(transform="pandas")


def test_column_transformer_on_new_rows(table):
    wide, _ = table
    train, test = wide.iloc[:150], wide.iloc[150:]
    ct = features().fit(train)
    out = ct.transform(test)
    assert len(out) == len(test) and list(out.index) == list(test.index)
    names = list(out.columns)
    assert names[0].startswith("ch_a_sc__ch_a_sc") and any(n.startswith("ch_a_ord__ch_a_ord_l1_") for n in names)
    assert [n for n in names if n.startswith("signals__")] == [f"signals__ref{i}" for i in range(6)]
    assert names[-1] == "static__industry"
    assert np.isfinite(out.to_numpy()).all()
    again = features().fit_transform(train)
    assert np.allclose(again.to_numpy(), ct.transform(train).to_numpy())


def test_pipeline_with_model(table):
    wide, y = table
    target = (y >= 0).astype(int)                           # сигнал или фон
    model = make_pipeline(features(), LogisticRegression(max_iter=2000))
    scores = cross_val_score(model, wide, target, cv=3)
    assert scores.mean() > 0.7


def test_reference_kinds(table):
    wide, _ = table
    signal = wide.filter(regex=r"^(?:ch_a|ch_b)__")
    by_class = DistanceFeatures(references=DistLagFuse(min_cluster_size=6, min_samples=2, background_rule=None))
    out = by_class.fit(signal).transform(signal.iloc[:10])
    assert out.shape == (10, by_class.clusterer_.n_clusters_)
    assert list(by_class.get_feature_names_out())[:2] == ["class0", "class1"]
    assert by_class.reference_index_.tolist() == [120, 136, 52, 12, 13, 71, 114, 165, 160, 17, 26, 8, 20, 153, 85,
                                                  140, 84]                  # как до явных опорных рядов
    assert np.isclose(out.sum(), 80.3892820135253, rtol=0, atol=1e-6)
    own = DistanceFeatures(ChannelDistance([("ch_a", SpearmanDistance(lag=3), ["ch_a"]),
                                            ("ch_b", FusedDistance(), ["ch_b"])]), references=4)
    assert own.fit_transform(signal).shape == (len(signal), 4)
    with pytest.raises(TypeError):
        DistanceFeatures(references="all").fit(signal)


def test_short_series_and_shape_checks():
    rng = np.random.default_rng(0)
    short = rng.random((30, 20))
    with pytest.warns(UserWarning, match="пропущены"):
        ordinal = OrdinalFeatures().fit(short)                  # шаг 16 не помещается в 20 отсчётов
    assert ordinal.transform(short).shape[1] == len(ordinal.get_feature_names_out())
    with pytest.raises(ValueError):
        ordinal.transform(rng.random((5, 25)))


def test_preprocessor_wide_output_feeds_everything():
    """PanelPreprocessor(output="wide") → SeriesTransformer по именам каналов → кластеризатор и признаки."""
    rng = np.random.default_rng(1)
    days = pd.date_range("2024-01-01", periods=140, freq="D")
    rows = []
    for e in range(60):
        base = np.sin(np.arange(len(days)) * 2 * np.pi / (7 if e % 2 else 30))
        for i, day in enumerate(days):
            rows.append(dict(entity=f"c{e}", time=day, ch_a=abs(base[i]) * 100 + rng.random(),
                             level=1000 + 10 * base[i] + rng.random()))
    events = pd.DataFrame(rows)
    pre = PanelPreprocessor(values=["ch_a", "level"], agg={"ch_a": "sum", "level": "last"}, freq="D",
                            output="wide")
    wide = pre.fit_transform(events)
    assert list(wide.columns[:2]) == ["ch_a__2024-01-01", "ch_a__2024-01-02"] and list(wide.index[:2]) == ["c0", "c1"]
    assert list(pre.get_feature_names_out()) == list(wide.columns)
    changed = SeriesTransformer({"ch_a": "log1p", "level": "diff"}).fit_transform(wide)
    assert isinstance(changed, pd.DataFrame) and changed.columns[0] == "ch_a__2024-01-02"
    labels = DistLagFuse(min_cluster_size=5, min_samples=2, background_rule=None, noise="assign").fit_predict(changed)
    assert len(labels) == 60
    out = OrdinalFeatures(lags=(1, 7)).fit_transform(changed)
    assert out.shape[0] == 60


def test_column_order_and_length_checks(table):
    wide, _ = table
    signal = wide.filter(regex=r"^(?:ch_a|ch_b)__")
    swapped = signal[list(signal.columns[500:]) + list(signal.columns[:500])]
    for est in (OrdinalFeatures(), DistanceFeatures(references=3)):
        est.fit(signal)
        with pytest.raises(ValueError, match="порядке"):
            est.transform(swapped)
    with pytest.raises(ValueError, match="короче минимума"):
        DistanceFeatures().fit(np.random.default_rng(0).random((20, 10)))


def test_set_output_through_preprocessing_pipeline():
    from distfuse import PanelToWide
    from distfuse.distances import DistanceMatrices
    rng = np.random.default_rng(2)
    x = rng.random((30, 60, 2))
    pipe = make_pipeline(SeriesTransformer({0: "log1p"}), DistanceMatrices()).set_output(transform="pandas")
    with pipe.fit(x).transform(x) as dist:                     # fit, потом transform: DistanceMatrices «обучен»
        assert dist.fused.shape == (30, 30)
    wide = PanelToWide(channels=["a", "b"]).fit_transform(x)
    assert isinstance(wide, pd.DataFrame) and wide.columns[0] == "a__0"
    flat = SeriesTransformer("diff").fit_transform(x[:, :, 0])
    assert flat.shape == (30, 59, 1)                          # двумерный вход — один канал, как в 0.2.0
    mixed = wide.assign(industry=1.0)
    with pytest.raises(ValueError, match="посторонние"):
        SeriesTransformer("log1p").fit(mixed)


# --- опорные ряды, заданные явно -------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def clients(table):
    """Та же таблица, в индексе — идентификаторы клиентов c0…c191."""
    wide, y = table
    return wide.set_axis([f"c{i}" for i in range(len(wide))]), y


def test_client_rows_as_references(clients):
    """Строки клиентов как опорные ряды: те же числа, что у медоидов с теми же строками, в любой форме задания;
    клиент ближе всех к самому себе."""
    wide, _ = clients
    signal = wide.filter(regex=r"^(?:ch_a|ch_b)__")
    medoids = DistanceFeatures(references=3).fit(signal)
    expected = medoids.transform(signal)
    ids = list(signal.index[medoids.reference_index_])
    given = DistanceFeatures(references=wide.loc[ids]).set_output(transform="pandas").fit(signal)   # с industry
    out = given.transform(signal)
    assert list(out.columns) == ids and list(out.index) == list(signal.index)
    assert given.reference_index_ is None and given.references_.shape == (3, 500, 2)
    assert given.references_.dtype == np.float32
    assert np.array_equal(out.to_numpy(), expected)
    for client in ids:
        assert out[client].rank(method="min")[client] == 1
    third = np.stack([signal.loc[ids[2], signal.columns.str.startswith(c)].to_numpy() for c in ("ch_a", "ch_b")],
                     axis=1)                                                     # (T, D)
    forms = DistanceFeatures(references={ids[0]: wide.loc[[ids[0]]], ids[1]: wide.loc[ids[1]], ids[2]: third})
    assert np.array_equal(forms.fit(signal).transform(signal), expected)
    assert list(forms.get_feature_names_out()) == ids
    panel = signal.to_numpy().reshape(len(signal), 2, 500).transpose(0, 2, 1)   # (n, T, D) без имён
    arrays = DistanceFeatures(references=panel[medoids.reference_index_]).fit(panel)
    assert np.array_equal(arrays.transform(panel), expected)
    assert list(arrays.get_feature_names_out()) == ["ref0", "ref1", "ref2"]


def shapes_table():
    """Один канал: 20 зашумлённых рядов роста, 20 сезонных и 20 со всплесками, масштаб от 1 до 1000."""
    rng = np.random.default_rng(0)
    t = np.arange(156)
    ramp, season = 1 + t / 156, 2 + np.sin(2 * np.pi * t / 52)
    spikes = np.where(t % 13 == 0, 6.0, 1.0)
    rows = [10 ** rng.uniform(0, 3) * np.clip(shape * (1 + 0.15 * rng.standard_normal(len(t))), 0.01, None)
            for shape in (ramp, season, spikes) for _ in range(20)]
    wide = to_wide(np.array(rows), ["ch_a"], index=[f"c{i}" for i in range(len(rows))])
    return wide, np.repeat([0, 1, 2], 20), {"рост": ramp, "сезон": season, "всплески": spikes}


def test_synthetic_shapes_as_references():
    """Эталонные формы словарём: колонки — ключи, и каждый ряд ближе всего к своей форме."""
    wide, kind, shapes = shapes_table()
    est = DistanceFeatures(references=shapes).set_output(transform="pandas").fit(wide)
    out = est.transform(wide)
    assert list(out.columns) == ["рост", "сезон", "всплески"] and list(out.index) == list(wide.index)
    assert ((out >= 0) & (out <= 1)).all().all()
    assert (out.to_numpy().argmin(axis=1) == kind).all()
    stacked = DistanceFeatures(references=np.stack(list(shapes.values()))).fit(wide)      # (m, T), колонки ref0…
    assert list(stacked.get_feature_names_out()) == ["ref0", "ref1", "ref2"]
    assert np.array_equal(stacked.transform(wide), out.to_numpy())


def test_references_by_name_in_column_transformer(clients):
    """Полные строки таблицы как опорные ряды в ColumnTransformer: каждый шаг берёт свои колонки по именам."""
    wide, _ = clients
    train, test = wide.iloc[:150], wide.iloc[150:]
    picked = wide.loc[["c3", "c9"]]                                    # ch_a, ch_b и industry
    ct = ColumnTransformer([
        ("ch_a", DistanceFeatures(references=picked), cols(pattern=r"^ch_a__")),
        ("signals", DistanceFeatures(references={"c3": wide.loc["c3"]}), cols(pattern=r"^(?:ch_a|ch_b)__")),
        ("static", "passthrough", ["industry"]),
    ]).set_output(transform="pandas")
    out = ct.fit(train).transform(test)
    assert list(out.columns) == ["ch_a__c3", "ch_a__c9", "signals__c3", "static__industry"]
    assert list(out.index) == list(test.index)
    ch_a = wide.filter(regex=r"^ch_a__")
    alone = DistanceFeatures(references=ch_a.loc[["c3", "c9"]]).fit(ch_a.iloc[:150])
    assert np.array_equal(out[["ch_a__c3", "ch_a__c9"]].to_numpy(), alone.transform(ch_a.iloc[150:]))
    signal = wide.filter(regex=r"^(?:ch_a|ch_b)__")
    pair = DistanceFeatures(references=signal.loc[["c3", "c9"]]).fit(signal.iloc[:150])
    assert np.allclose(out["signals__c3"].to_numpy(), pair.transform(signal.iloc[150:])[:, 0])   # один опорный ряд
    with pytest.raises(ValueError, match="нет 500 из 1000 колонок"):
        DistanceFeatures(references=ch_a.loc[["c3"]]).fit(signal)


def test_given_references_checks():
    rng = np.random.default_rng(0)
    one = rng.random((30, 40))
    two = to_wide(rng.random((30, 40, 2)), ["ch_a", "ch_b"])
    bad = [
        (one, {"a": np.ones(39)}, "форма"),                            # не та длина
        (one, np.ones((2, 39)), "fit был на"),
        (two, {"a": np.ones(40)}, "форма"),                            # один канал вместо двух
        (two, np.ones((1, 40, 1)), "fit был на"),
        (one, {"a": np.r_[np.nan, np.ones(39)]}, "NaN"),
        (two, two.iloc[:2].assign(**{"ch_a__0": [np.nan, 1.0]}), "NaN"),
        (two, nullable_with_na(two.iloc[:1]), "NaN"),                  # Float64 с pd.NA
        (two, two.iloc[:1].assign(**{"ch_a__0": "x"}), "числа"),
        (one, {}, "нет"),
        (one, {1: np.ones(40), "1": np.ones(40)}, "повторяются"),
        (one, {"a": pd.DataFrame(np.ones((2, 40)))}, "одна"),
        (two, {"a": pd.Series(np.ones(80))}, "по именам"),
        (two, two.filter(like="ch_a__").iloc[:2], "нет 40 из 80"),
        (one, np.ones(40), "форма"),
        (one, np.array([[1, "a"] * 20], dtype=object), "числа"),       # нечисловые значения
        (one, {"a": [[1, 2], [3]]}, "числа"),
        (one, {"a": {"x": 1}}, "числа"),
        (one, {"a": np.full(40, 1e39)}, "float32"),                     # конечное, но вне float32
        (one, one[:2].astype(complex), "комплексные"),
        (two, two.iloc[:1].astype(complex), "комплексные"),
        (one, np.ma.masked_array(one[:2], mask=one[:2] > 0.9), "замаскированные"),
    ]
    for X, references, message in bad:
        with pytest.raises(ValueError, match=message):
            DistanceFeatures(references=references).fit(X)
    for references in ([np.ones(40)], pd.Series(np.ones(40)), "all", None, True):
        with pytest.raises(TypeError, match="словарь"):
            DistanceFeatures(references=references).fit(one)
    with pytest.raises(TypeError, match=r"wide\.loc\[\[\"c42\"\]\]"):                      # одна строка таблицы
        DistanceFeatures(references=two.iloc[0]).fit(two)


def nullable_with_na(frame):
    frame = frame.astype("Float64")
    frame.iloc[0, 0] = pd.NA
    return frame


def test_given_references_not_changed():
    """fit не меняет параметр и не делит с ним память: clone и get_params безопасны."""
    rng = np.random.default_rng(1)
    x = rng.random((30, 40)).astype(np.float32)
    frame = pd.DataFrame(x[:2], index=["a", "b"])
    shapes = {"рост": np.linspace(1, 2, 40)}
    for references in (x[:3], frame, shapes):
        before = clone_value(references)
        est = DistanceFeatures(references=references)
        twin = clone(est)
        est.fit(x)
        assert est.get_params()["references"] is references
        assert equal_value(references, before)
        assert not np.shares_memory(est.references_, x)
        est.references_[:] = 0
        assert equal_value(references, before)
        assert np.allclose(twin.fit(x).transform(x), DistanceFeatures(references=before).fit(x).transform(x))
    assert "references=" in repr(DistanceFeatures(references=frame))


def clone_value(value):
    return {k: v.copy() for k, v in value.items()} if isinstance(value, dict) else value.copy()


def equal_value(a, b):
    if isinstance(a, dict):
        return list(a) == list(b) and all(np.array_equal(a[k], b[k]) for k in a)
    if isinstance(a, pd.DataFrame):
        return a.equals(b)
    return np.array_equal(a, b)


def test_selected_references_unchanged(table):
    """Медоиды выбираются как до явных опорных рядов: номера и числа — из версии без них."""
    wide, _ = table
    signal = wide.filter(regex=r"^(?:ch_a|ch_b)__")
    medoids = DistanceFeatures(references=6).fit(signal.iloc[:150])
    assert medoids.reference_index_.tolist() == [9, 26, 2, 111, 105, 27]
    out = medoids.transform(signal)
    assert np.isclose(out.sum(), 564.9111352684922, rtol=0, atol=1e-6)
    assert np.allclose(out[:2], [[0.638087, 0.474508, 0.549004, 0.537662, 0.569329, 0.632573],
                                 [0.319262, 0.586868, 0.110224, 0.477852, 0.740313, 0.391309]], atol=1e-6)
    single = DistanceFeatures(references=1).fit(signal.iloc[:150])          # первый медоид жадного выбора
    assert single.reference_index_.tolist() == [9]
    assert np.allclose(single.transform(signal), out[:, :1])                # один опорный ряд: transform работает


def test_given_references_by_position_and_duplicate_columns():
    """Series в словаре — как таблица из одной строки и при fit на массиве; строки самой обучающей таблицы
    подходят, даже если имена её колонок повторяются; маска без пропусков не мешает."""
    rng = np.random.default_rng(3)
    x = rng.random((30, 60, 2)) + 0.1
    wide = to_wide(x, ["ch_a", "ch_b"], index=[f"c{i}" for i in range(30)])
    expected = DistanceFeatures(references={"a": wide.loc[["c3"]], "b": x[9]}).fit(x).transform(x)
    assert np.array_equal(DistanceFeatures(references={"a": wide.loc["c3"], "b": x[9]}).fit(x).transform(x), expected)
    one = pd.DataFrame(np.hstack([x[:, :30, 0], x[:, :30, 0]]), columns=[f"w{i}" for i in range(30)] * 2)
    rows = DistanceFeatures(references=one.iloc[[1, 2]]).fit(one)
    by_position = DistanceFeatures(references=one.to_numpy()[[1, 2]]).fit(one)
    assert np.array_equal(rows.transform(one), by_position.transform(one))
    masked = np.ma.masked_array(x[:2, :, 0])                                   # маска есть, но ничего не скрыто
    assert np.array_equal(DistanceFeatures(references=masked).fit(x[:, :, 0]).transform(x[:, :, 0]),
                          DistanceFeatures(references=x[:2, :, 0]).fit(x[:, :, 0]).transform(x[:, :, 0]))


def test_references_follow_pipeline_steps(clients):
    """Опорные ряды задаются в виде входа своего шага: после SeriesTransformer — преобразованные строки."""
    wide, _ = clients
    ch_a = wide.filter(regex=r"^ch_a__").iloc[:60]
    normed = SeriesTransformer("znorm").fit_transform(ch_a)
    pipe = make_pipeline(SeriesTransformer("znorm"), DistanceFeatures(references=normed.loc[["c3", "c9"]]))
    expected = DistanceFeatures(references=normed.loc[["c3", "c9"]]).fit(normed).transform(normed)
    assert np.array_equal(pipe.fit(ch_a).transform(ch_a), expected)
    raw = make_pipeline(SeriesTransformer("znorm"), DistanceFeatures(references=ch_a.loc[["c3", "c9"]]))
    assert not np.allclose(raw.fit(ch_a).transform(ch_a), expected)            # сырые строки: другие числа


class FixedLabels(BaseEstimator):
    """Кластеризатор-заглушка: метки заданы заранее."""

    def __init__(self, labels=None):
        self.labels = labels

    def fit(self, X, y=None):
        self.labels_ = np.asarray(self.labels)
        return self


def test_class_of_one_and_failed_refit(clients):
    """Класс из одного объекта даёт опорный ряд — сам объект; упавший fit не оставляет состояния прошлого fit."""
    wide, _ = clients
    signal = wide.filter(regex=r"^(?:ch_a|ch_b)__").iloc[:40]
    labels = np.r_[np.zeros(15), np.ones(15), [2], -np.ones(9)].astype(int)
    est = DistanceFeatures(references=FixedLabels(labels)).fit(signal)
    assert list(est.get_feature_names_out()) == ["class0", "class1", "class2"]
    assert est.reference_index_[2] == 30
    pair = DistanceFeatures(references=signal.iloc[est.reference_index_]).fit(signal)
    assert np.array_equal(est.transform(signal), pair.transform(signal))
    with pytest.raises(ValueError, match="форма"):
        est.set_params(references={"a": np.ones(5)}).fit(signal.filter(like="ch_a__"))
    assert not [name for name in vars(est) if name.endswith("_")]
    with pytest.raises(NotFittedError):
        est.transform(signal.filter(like="ch_a__"))
