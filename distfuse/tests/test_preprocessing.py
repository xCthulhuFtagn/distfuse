"""PanelPreprocessor и SeriesTransformer: параметры, выходные, last/first, ffill, пропуски и бесконечности.

Здесь 0.3.0 намеренно отличается от 0.2.0 на входах, которых нет ни в исследовании, ни в опубликованных числах:
выходные при freq="B" — на понедельник (0.2.0 их терял), last/first — по времени (0.2.0 — по порядку строк), ffill
учитывает значение до начала сетки, бесконечности — ошибка (0.2.0 молча ставил 0), znorm почти постоянного ряда —
нули (0.2.0 растягивал шум округления до ±1). На входах вида dataset-testing всё побитово как в 0.2.0 (test_v020)."""
import pickle
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from distfuse import PanelPreprocessor, SeriesTransformer, aggregate_panel


@contextmanager
def silent():
    """Любое предупреждение внутри — ошибка."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def events_of(rows, columns=("entity", "time", "value")):
    frame = pd.DataFrame(rows, columns=list(columns))
    frame["time"] = pd.to_datetime(frame["time"])
    return frame


def daily(entities, start, end, value=lambda i, k: float(i + 1 + k % 3)):
    """Ежедневные события; у i-го объекта в k-й день — value(i, k)."""
    days = pd.date_range(start, end, freq="D")
    return pd.DataFrame([dict(entity=e, time=d, value=value(i, k))
                         for i, e in enumerate(entities) for k, d in enumerate(days)])


# 1. min_active

@pytest.mark.parametrize("bad, error", [(True, TypeError), (np.bool_(False), TypeError), ("26", TypeError),
                                        (26.0, ValueError), (0.0, ValueError), (1.5, ValueError),
                                        (float("nan"), ValueError), (-1, ValueError)])
def test_min_active_validation(bad, error):
    with pytest.raises(error):
        PanelPreprocessor(min_active=bad, drop_constant=None).fit(daily(["a", "b"], "2024-01-01", "2024-01-10"))


def test_min_active_whole_float_hint():
    with pytest.raises(ValueError, match=r"min_active=26.0: целое ≥ 0 — число периодов, дробь из \(0, 1\] — доля сетки"):
        PanelPreprocessor(min_active=26.0).fit(daily(["a", "b"], "2024-01-01", "2024-01-10"))


@pytest.mark.parametrize("min_active, kept", [(0, ["a", "b", "c"]), (5, ["a", "b"]), (np.int64(5), ["a", "b"]),
                                              (6, ["a"]), (0.5, ["a", "b"]), (np.float64(0.5), ["a", "b"]),
                                              (1.0, ["a"]), (0.2, ["a", "b", "c"])])
def test_min_active_periods_and_share(min_active, kept):
    active = {0: 10, 1: 5, 2: 2}                      # a активен 10 дней из 10, b — 5, c — 2
    events = daily(["a", "b", "c"], "2024-01-01", "2024-01-10", value=lambda i, k: float(k + 1) * (k < active[i]))
    pre = PanelPreprocessor(min_active=min_active, drop_constant=None).fit(events)
    assert list(pre.entities_) == kept
    assert pre.dropped_["мало активных периодов"] == 3 - len(kept)


# 2. drop_constant

def two_channel_events():
    days = pd.date_range("2024-01-01", "2024-01-10", freq="D")
    rows = []
    for k, day in enumerate(days):
        rows += [dict(entity="flat_ch_a", time=day, ch_a=2.0, ch_b=float(k)),
                 dict(entity="flat_ch_b", time=day, ch_a=float(k), ch_b=3.0),
                 dict(entity="flat_both", time=day, ch_a=1.0, ch_b=1.0),
                 dict(entity="live", time=day, ch_a=float(k % 4), ch_b=float(k % 3))]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("bad", [True, False, "Any", "none", "ch_a", [], ["ch_a"], ("ch_a", "ch_b")])
def test_drop_constant_validation(bad):
    with pytest.raises(ValueError):
        PanelPreprocessor(values=["ch_a", "ch_b"], drop_constant=bad).fit(two_channel_events())


@pytest.mark.parametrize("mode, kept, counts", [
    ("any", ["live"], {"постоянный ряд": 3}),
    ("all", ["flat_ch_a", "flat_ch_b", "live"], {"постоянный ряд": 1}),
    (None, ["flat_ch_a", "flat_ch_b", "flat_both", "live"], {}),
])
def test_drop_constant_modes(mode, kept, counts):
    pre = PanelPreprocessor(values=["ch_a", "ch_b"], drop_constant=mode).fit(two_channel_events())
    assert list(pre.entities_) == kept
    assert pre.dropped_ == counts


def test_drop_constant_is_std_zero():
    # Постоянный — std ровно 0, как в боевом скрипте и в 0.2.0: ряд 0.1 × 52 (std 4e-17 из-за округления) остаётся
    events = daily(["tenth", "five", "live"], "2024-01-01", "2024-02-21",
                   value=lambda i, k: (0.1, 5.0, float(k % 5))[i])
    assert np.full(52, 0.1).std() > 0
    pre = PanelPreprocessor().fit(events)
    assert list(pre.entities_) == ["tenth", "live"]


# 3, 4, 8. Способы сведения и пропуски

def test_last_and_first_follow_time_not_row_order():
    events = events_of([("a", "2024-01-01 18:00", 3.0), ("a", "2024-01-01 09:00", 1.0), ("a", "2024-01-01 12:00", 2.0),
                        ("a", "2024-01-01 20:00", np.nan),                     # NaN пропускается
                        ("a", "2024-01-02 10:00", 5.0), ("a", "2024-01-02 08:00", 4.0),
                        ("b", "2024-01-01 10:00", 7.0), ("b", "2024-01-01 10:00", 8.0),   # равное время — порядок строк
                        ("b", "2024-01-02 10:00", 9.0)])
    last = PanelPreprocessor(agg="last", drop_constant=None).fit_transform(events)
    first = PanelPreprocessor(agg="first", drop_constant=None).fit_transform(events)
    assert last[:, :, 0].tolist() == [[3.0, 5.0], [8.0, 9.0]]
    assert first[:, :, 0].tolist() == [[1.0, 4.0], [7.0, 9.0]]


def test_count_includes_nan_rows_and_nan_semantics():
    events = events_of([("a", "2024-01-01", 1.0), ("a", "2024-01-01", np.nan), ("a", "2024-01-03", np.nan),
                        ("b", "2024-01-01", 2.0), ("b", "2024-01-03", 4.0)])

    def channel(**params):
        return PanelPreprocessor(drop_constant=None, **params).fit_transform(events)[0, :, 0].tolist()

    assert channel(agg="count") == [2.0, 0.0, 1.0]                    # число строк, с NaN включительно
    assert channel(agg="sum", fill_value=-1.0) == [1.0, -1.0, 0.0]   # сумма одних NaN — 0, а не пустой период
    assert channel(agg="mean", fill_value=-1.0) == [1.0, -1.0, -1.0]  # среднее одних NaN — пустой период
    assert channel(agg="last", fill_value=-1.0) == [1.0, -1.0, -1.0]


def test_count_of_non_numeric_column():
    events = events_of([("a", "2024-01-01", "x"), ("a", "2024-01-01", "y"), ("b", "2024-01-02", "z")])
    panel = PanelPreprocessor(agg="count", drop_constant=None).fit_transform(events)
    assert panel[:, :, 0].tolist() == [[2.0, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_infinite_values_rejected(bad):
    events = two_channel_events()
    events.loc[3, "ch_b"] = bad
    with pytest.raises(ValueError, match="'ch_b'"):
        PanelPreprocessor(values=["ch_a", "ch_b"]).fit(events)
    pre = PanelPreprocessor(values=["ch_a", "ch_b"]).fit(two_channel_events())
    with pytest.raises(ValueError, match="'ch_b'"):
        pre.transform(events)


def test_empty_data_rejected():
    with pytest.raises(ValueError, match="нет событий"):
        PanelPreprocessor().fit(events_of([]))


# 5. ffill

def test_ffill_carries_value_known_before_grid_start():
    events = events_of([("a", "2023-12-01", 7.0), ("a", "2023-12-20", 100.0), ("a", "2023-12-25", np.nan),
                        ("a", "2024-01-05", 50.0), ("b", "2024-01-02", 5.0), ("b", "2024-01-03", 6.0)])
    pre = PanelPreprocessor(agg="last", fill_value="ffill", start="2024-01-01", drop_constant=None)
    panel = pre.fit_transform(events)
    assert [str(p) for p in pre.periods_[[0, -1]]] == ["2024-01-01", "2024-01-05"]
    assert panel[0, :, 0].tolist() == [100.0, 100.0, 100.0, 100.0, 50.0]   # остаток до начала, а не позже
    assert panel[1, :, 0].tolist() == [5.0, 5.0, 6.0, 6.0, 6.0]            # раньше ничего — первым значением
    assert np.array_equal(pre.fit(events).transform(events), panel)


def test_ffill_per_channel_and_max_length():
    rows = [("a", "2024-01-01", 1.0, 1.0), ("a", "2024-01-05", 2.0, 1.0), ("a", "2024-01-10", 3.0, 1.0),
            ("b", "2024-01-02", 9.0, 4.0), ("b", "2024-01-09", 8.0, 2.0)]
    events = events_of(rows, columns=("entity", "time", "level", "flow"))
    pre = PanelPreprocessor(values=["level", "flow"], agg={"level": "last", "flow": "sum"},
                            fill_value={"level": "ffill", "flow": 0.0}, max_length=3, drop_constant=None)
    panel = pre.fit_transform(events)
    assert [str(p) for p in pre.periods_] == ["2024-01-08", "2024-01-09", "2024-01-10"]
    assert panel[:, :, 0].tolist() == [[2.0, 2.0, 3.0], [9.0, 8.0, 8.0]]
    assert panel[:, :, 1].tolist() == [[0.0, 0.0, 1.0], [0.0, 2.0, 0.0]]   # потоки до окна в него не попадают


# 7. Рабочие дни и выходные

@pytest.fixture
def two_weeks():
    days = pd.date_range("2024-01-01", "2024-01-14", freq="D")          # с понедельника по воскресенье
    events = pd.DataFrame(dict(entity="a", time=days, value=np.arange(len(days), dtype=float)))
    return pd.concat([events, events.assign(entity="b", value=events["value"] * 2)], ignore_index=True)


def test_business_days_weekend_goes_to_monday(two_weeks):
    # Как to_period("B") в pandas: события субботы и воскресенья — в следующий понедельник, граница сетки — тоже
    with silent():
        pre = PanelPreprocessor(freq="B", drop_constant=None).fit(two_weeks)
        panel = pre.transform(two_weeks)
    values = [0, 1, 2, 3, 4, 5 + 6 + 7, 8, 9, 10, 11, 12 + 13]
    assert (pre.periods_.dayofweek < 5).all()
    assert str(pre.periods_[0]) == "2024-01-01" and str(pre.periods_[-1]) == "2024-01-15"
    assert panel[0, :, 0].tolist() == values and panel[1, :, 0].tolist() == [2 * v for v in values]


def test_business_days_weekend_only_data():
    events = events_of([("a", "2024-01-06", 1.0), ("a", "2024-01-07", 2.0), ("b", "2024-01-06", 3.0)])
    pre = PanelPreprocessor(freq="B", drop_constant=None)
    assert pre.fit_transform(events).tolist() == [[[3.0]], [[3.0]]]
    assert [str(p) for p in pre.periods_] == ["2024-01-08"]


# 9. fit не хранит панель; fit_transform совпадает с fit + transform

def test_fit_does_not_keep_panel():
    events = daily([f"e{i}" for i in range(40)], "2024-01-01", "2024-12-31", value=lambda i, k: float((i * k) % 7))
    pre = PanelPreprocessor(drop_constant=None).fit(events)
    assert not any(isinstance(v, np.ndarray) for v in vars(pre).values())
    panel = pre.transform(events)
    assert len(pickle.dumps(pre)) < panel.nbytes / 4


@pytest.mark.parametrize("params", [
    dict(),
    dict(agg="last", fill_value="ffill", start="2024-01-10"),
    dict(agg={"ch_a": "last", "ch_b": "count"}, fill_value={"ch_a": "ffill", "ch_b": 0.0}, max_length=40),
    dict(freq="W", min_active=0.5),
    dict(freq="B", agg="mean", fill_value=-1.0),
    dict(freq="M", drop_constant="all", min_active=2),
])
def test_fit_transform_matches_fit_then_transform(params):
    rng = np.random.default_rng(0)
    n = 3000
    events = pd.DataFrame(dict(entity=rng.integers(0, 30, n),
                               time=pd.Timestamp("2024-01-03") + pd.to_timedelta(rng.integers(0, 120 * 24, n), "h"),
                               ch_a=rng.exponential(5.0, n).round(1), ch_b=rng.poisson(2, n).astype(float)))
    events.loc[rng.random(n) < 0.05, "ch_a"] = np.nan
    a = PanelPreprocessor(values=["ch_a", "ch_b"], **params).fit_transform(events)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = PanelPreprocessor(values=["ch_a", "ch_b"], **params).fit(events).transform(events)
    assert a.dtype == np.float32 and a.shape[0] > 0
    assert np.array_equal(a, b)


# 10. transform без fit

def test_transform_requires_fit():
    with pytest.raises(NotFittedError):
        PanelPreprocessor().transform(daily(["a", "b"], "2024-01-01", "2024-01-10"))


# 11. SeriesTransformer

def test_series_log1pdiff():
    rng = np.random.default_rng(2)
    flows = rng.poisson(1.0, (4, 30)).astype(float)                     # потоки с нулями
    x = np.stack([flows, rng.normal(size=(4, 30))], axis=2)
    out = SeriesTransformer(["log1pdiff", None]).fit_transform(x)
    assert out.shape == (4, 29, 2) and out.dtype == np.float32
    assert np.allclose(out[:, :, 0], np.diff(np.log1p(flows), axis=1), atol=1e-6)
    assert np.allclose(out[:, :, 1], x[:, 1:, 1], atol=1e-6)
    with pytest.raises(ValueError, match="log1pdiff"):
        SeriesTransformer("log1pdiff").fit_transform(x[:, :, :1] - 2.0)


def test_series_logdiff_suggests_log1pdiff():
    flows = np.random.default_rng(3).poisson(1.0, (4, 30)).astype(float)
    assert (flows == 0).any()
    with pytest.raises(ValueError, match='"log1pdiff"'):
        SeriesTransformer("logdiff").fit_transform(flows)


def test_series_channel_count_checked():
    x = np.random.default_rng(4).random((5, 20, 2))
    st = SeriesTransformer("diff").fit(x)
    with pytest.raises(ValueError, match="2 каналах, получено 3"):
        st.transform(np.random.default_rng(5).random((5, 20, 3)))
    with pytest.raises(NotFittedError):
        SeriesTransformer().transform(x)


def test_series_znorm_constant_rows_are_zero():
    x = np.stack([np.full(52, 0.1), np.full(52, 1e6 + 0.1), np.full(52, 7.7), np.arange(52.0)])
    assert (x[:3].std(axis=1) > 0).any()                                # округление: std постоянного ряда не 0
    out = SeriesTransformer("znorm").fit_transform(x)                   # (n, T) → (n, T, 1), как в 0.2.0
    assert out.shape == (4, 52, 1) and (out[:3] == 0).all()
    assert np.isclose(out[3].mean(), 0, atol=1e-6) and np.isclose(out[3].std(), 1, atol=1e-5)


@pytest.mark.parametrize("method", ["cumsum", ["diff", "cumsum"], "Log1p"])
def test_series_methods_validated_in_fit(method):
    with pytest.raises(ValueError):
        SeriesTransformer(method).fit(np.random.default_rng(6).random((4, 20, 2)))


# --- перенесено из test_api.py ----------------------------------------------------------------------------
def test_panel_preprocessor_grid_and_filters():
    days = pd.date_range("2024-01-01", "2024-03-31", freq="D")
    rows = []
    for i, ent in enumerate(["a", "b", "c", "d"]):
        for day in days:
            if ent == "c" and day.day > 3:                 # «c» почти неактивен
                continue
            rows.append(dict(entity=ent, time=day, ch_a=1.0 + i + (day.dayofweek == 0), ch_b=2.0 * (day.day % 7)))
    rows.append(dict(entity="d", time=days[0], ch_a=np.nan, ch_b=1.0))
    events = pd.DataFrame(rows)
    pre = PanelPreprocessor(values=["ch_a", "ch_b"], freq="W", min_active=0.5)
    panel = pre.fit_transform(events)
    assert panel.dtype == np.float32 and panel.shape == (len(pre.entities_), len(pre.periods_), 2)
    assert "c" not in set(pre.entities_)
    assert np.isfinite(panel).all()
    again = pre.transform(events)
    assert np.allclose(again, panel)
    daily = PanelPreprocessor(values=["ch_a", "ch_b"], freq="D", drop_constant=None).fit_transform(events)
    assert daily.shape[1] == len(days)
    weekly_sum = aggregate_panel(daily, 7)
    assert weekly_sum.shape == (daily.shape[0], len(days) // 7, 2)


def test_panel_preprocessor_per_channel_agg_and_ffill():
    events = pd.DataFrame(dict(entity=["a", "a", "a", "b", "b"],
                               time=pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-03", "2024-01-02", "2024-01-03"]),
                               price=[10.0, 11.0, 12.0, 5.0, 6.0], volume=[1.0, 2.0, 3.0, 4.0, 5.0]))
    pre = PanelPreprocessor(values=["price", "volume"], freq="D", agg={"price": "last", "volume": "sum"},
                            fill_value={"price": "ffill", "volume": 0.0}, drop_constant=None)
    panel = pre.fit_transform(events)
    a = list(pre.entities_).index("a")
    b = list(pre.entities_).index("b")
    assert panel[a, :, 0].tolist() == [11.0, 11.0, 12.0]      # последняя цена дня, перенос через пустой день
    assert panel[a, :, 1].tolist() == [3.0, 0.0, 3.0]         # объём суммируется, пустой день — 0
    assert panel[b, :, 0].tolist() == [5.0, 5.0, 6.0]         # до первого события — первое значение


def test_panel_preprocessor_business_days():
    days = pd.date_range("2024-01-01", "2024-01-14", freq="D")          # 10 рабочих дней, 4 выходных
    events = pd.DataFrame(dict(entity="a", time=days, value=np.arange(len(days), dtype=float)))
    events = pd.concat([events, events.assign(entity="b", value=events["value"] * 2)])
    pre = PanelPreprocessor(freq="B", drop_constant=None)                   # выходные → понедельник
    panel = pre.fit_transform(events[events["time"].dt.dayofweek < 5])
    assert panel.shape == (2, 10, 1)
    assert (pre.periods_.dayofweek < 5).all()
    assert panel[0, :, 0].tolist() == [v for v, d in zip(range(len(days)), days) if d.dayofweek < 5]


def test_series_transformer():
    rng = np.random.default_rng(1)
    x = np.stack([np.exp(rng.normal(0, 0.1, (5, 40)).cumsum(1)), rng.poisson(3, (5, 40)).astype(float)], axis=2)
    out = SeriesTransformer(["logdiff", "log1p"]).fit_transform(x)
    assert out.shape == (5, 39, 2) and out.dtype == np.float32
    assert np.allclose(out[:, :, 0], np.diff(np.log(x[:, :, 0]), axis=1), atol=1e-6)
    assert np.allclose(out[:, :, 1], np.log1p(x[:, 1:, 1]), atol=1e-6)        # без разностей — тоже без 1-го отсчёта
    z = SeriesTransformer("znorm").fit_transform(x)
    assert z.shape == x.shape and np.allclose(z.mean(axis=1), 0, atol=1e-5)
    assert np.array_equal(SeriesTransformer().fit_transform(x), x.astype(np.float32))
    with pytest.raises(ValueError):
        SeriesTransformer("logdiff").fit_transform(-x)
    with pytest.raises(ValueError):
        SeriesTransformer(["diff"]).fit_transform(x)                         # один способ на два канала
    with pytest.raises(ValueError):
        SeriesTransformer("cumsum").fit(x)
