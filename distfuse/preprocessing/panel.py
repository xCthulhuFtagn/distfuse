"""Предобработка: из таблицы событий — панель рядов (n_objects, n_timestamps, n_channels).

Масштаб рядов и их сдвиг по уровню кластеризаторы убирают сами (деление на 80-й процентиль, log, ранги), поэтому
обязательной нормировки нет. Задача предобработчика — свести сырые данные к ровной сетке выбранной гранулярности:
    * ``PanelPreprocessor`` — длинная таблица (объект, время, значения) → суммы по периодам ``freq`` («D», «W»,
      «M», «h» …), пропущенные периоды — нули, фильтры постоянных и малоактивных объектов;
    * ``aggregate_panel`` — уже готовую панель свести к более крупной сетке суммами по блокам;
    * ``check_panel`` — проверка и приведение массива к форме, которую ждут кластеризаторы.
``PanelPreprocessor(output="wide")`` отдаёт широкую таблицу «канал__период» (``distfuse.preprocessing.wide``): по ней
каналы выбираются по именам — в ``ChannelDistance``, ``SeriesTransformer`` и ``ColumnTransformer``.
"""
import numbers

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .wide import SEP, to_wide


def check_panel(X, min_length=1, dtype=np.float32):
    """Привести X к массиву (n_objects, n_timestamps, n_channels) нужного типа. Двумерный X — один канал.
    Пропуски и бесконечности не допускаются: их нужно заполнить до кластеризации (``PanelPreprocessor``)."""
    if isinstance(X, pd.DataFrame):
        X = X.to_numpy()
    elif isinstance(X, (list, tuple)):
        X = np.stack([np.asarray(item) for item in X])
    x = np.asarray(X)
    if x.ndim == 2:
        x = x[:, :, None]
    if x.ndim != 3:
        raise ValueError(f"Ожидался массив (n_objects, n_timestamps[, n_channels]), получено {x.ndim} измерений")
    x = np.ascontiguousarray(x, dtype=dtype)
    n, length, dimension = x.shape
    if n < 2 or dimension < 1:
        raise ValueError(f"Нужно хотя бы 2 объекта и 1 канал, получено форма {x.shape}")
    if length < min_length:
        raise ValueError(f"Ряды длины {length} короче минимума {min_length} для этого кластеризатора")
    if not np.isfinite(x).all():
        raise ValueError("В рядах есть NaN или бесконечности: заполните их до кластеризации")
    return x


def aggregate_panel(x, factor, how="sum"):
    """Свести панель к более крупной сетке: каждые ``factor`` соседних отсчётов → один (сумма или среднее).
    Хвост, не кратный ``factor``, отбрасывается с начала ряда (остаются последние периоды)."""
    x = np.asarray(x)
    if x.ndim == 2:
        x = x[:, :, None]
    n, length, dimension = x.shape
    usable = (length // factor) * factor
    blocks = x[:, length - usable:].reshape(n, usable // factor, factor, dimension)
    out = blocks.sum(axis=2, dtype=np.float64) if how == "sum" else blocks.mean(axis=2, dtype=np.float64)
    return out.astype(np.float32)


class PanelPreprocessor(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    """Длинная таблица событий → панель рядов на ровной сетке.

    Параметры
    ---------
    entity, time : str
        Колонки с идентификатором объекта и временем события.
    values : str или список str
        Колонки-каналы; каждая станет одним каналом панели.
    freq : str, default "D"
        Гранулярность сетки в обозначениях ``pandas.Period``: "h", "D", "W", "M", "Q"; "B" — рабочие дни (события
        субботы и воскресенья относятся к следующему понедельнику, как ``to_period("B")`` в pandas).
    agg : {"sum", "mean", "last", "first", "max", "min", "count"} или dict, default "sum"
        Как сводить события внутри периода. "last" / "first" — последнее / первое по времени значение (для остатков
        на счёте и цен), при равном времени — по порядку строк. "count" — число событий (строк). NaN в значениях
        пропускаются, как в pandas. Словарь {колонка: способ} задаёт способ для каждого канала отдельно.
    start, end : str или Timestamp, optional
        Границы сетки; по умолчанию — от первого до последнего события в данных ``fit``.
    max_length : int, optional
        Оставить последние ``max_length`` периодов.
    fill_value : float, "ffill" или dict, default 0.0
        Чем заполнить периоды без событий. "ffill" — последним известным значением, в том числе известным до начала
        сетки (для уровней: остаток, цена); начало ряда, до которого значений нет, — первым значением на сетке.
        Словарь {колонка: значение} — для каждого канала.
    drop_constant : {"any", "all", None}, default "any"
        Убрать объект, если постоянен (std ровно 0, как в боевом скрипте) хотя бы один канал ("any"), все каналы
        ("all") или не убирать (None).
    min_active : int или float, optional
        Оставить объект, если хотя бы в одном канале ненулевых периодов не меньше ``min_active``: целое — число
        периодов, дробь из (0, 1] — доля длины сетки. В боевом скрипте — 26 недель из 52.
    output : {"panel", "wide"}, default "panel"
        "panel" — массив (n_objects, n_periods, n_channels); "wide" — ``DataFrame`` с индексом ``entities_`` и
        колонками «канал__период».

    Бесконечности в колонках значений — ошибка: замените их до предобработки.

    Атрибуты
    --------
    periods_ : PeriodIndex — сетка; entities_ : Index — оставленные объекты (порядок строк панели);
    dropped_ : dict — сколько объектов убрал каждый фильтр.
    """

    def __init__(self, entity="entity", time="time", values="value", freq="D", agg="sum", start=None, end=None,
                 max_length=None, fill_value=0.0, drop_constant="any", min_active=None, output="panel"):
        self.entity = entity
        self.time = time
        self.values = values
        self.freq = freq
        self.agg = agg
        self.start = start
        self.end = end
        self.max_length = max_length
        self.fill_value = fill_value
        self.drop_constant = drop_constant
        self.min_active = min_active
        self.output = output

    def _value_columns(self):
        return [self.values] if isinstance(self.values, str) else list(self.values)

    def _check_params(self):
        if self.output not in ("panel", "wide"):
            raise ValueError(f"output должен быть 'panel' или 'wide', получено {self.output!r}")
        dc = self.drop_constant
        if not (dc is None or (isinstance(dc, str) and dc in ("any", "all"))):
            raise ValueError(f'drop_constant должен быть "any", "all" или None, получено {dc!r}')
        m = self.min_active
        if m is None:
            return
        if isinstance(m, (bool, np.bool_)) or not isinstance(m, numbers.Real):
            raise TypeError(f"min_active: ожидалось число периодов или доля сетки, получено {m!r}")
        if isinstance(m, numbers.Integral) and m < 0 or not isinstance(m, numbers.Integral) and not 0 < m <= 1:
            raise ValueError(f"min_active={m!r}: целое ≥ 0 — число периодов, дробь из (0, 1] — доля сетки")

    def _periods(self, t):
        """Время → период сетки; для "B" суббота и воскресенье — следующий понедельник."""
        if self.freq != "B":
            return t.dt.to_period(self.freq)
        day = t.dt.normalize()
        shift = np.select([day.dt.dayofweek == 5, day.dt.dayofweek == 6], [2, 1], 0)
        return (day + pd.to_timedelta(shift, unit="D")).dt.to_period("D")

    def _prepare(self, X):
        """Время и период каждой строки X; заодно проверка значений на бесконечности."""
        for column in self._value_columns():
            col = X[column]
            if pd.api.types.is_numeric_dtype(col) and np.isinf(col.to_numpy(dtype=np.float64, na_value=np.nan)).any():
                raise ValueError(f"В колонке {column!r} есть бесконечности: замените их (например, на NaN) до "
                                 f"предобработки")
        t = pd.to_datetime(X[self.time])
        return t, self._periods(t)

    def _grid(self, t):
        start = pd.Timestamp(self.start) if self.start is not None else t.min()
        end = pd.Timestamp(self.end) if self.end is not None else t.max()
        if pd.isna(start) or pd.isna(end):
            raise ValueError("В данных нет событий со временем: не из чего строить сетку периодов")
        first, last = (self._periods(pd.Series([ts]))[0] for ts in (start, end))
        grid = pd.period_range(first, last, freq="D" if self.freq == "B" else self.freq)
        if self.freq == "B":
            grid = grid[grid.dayofweek < 5]
        if self.max_length is not None and len(grid) > self.max_length:
            grid = grid[-self.max_length:]
        if len(grid) == 0:
            raise ValueError(f"Сетка периодов пуста: start={start}, end={end}, freq={self.freq!r}")
        return grid

    def _panel(self, X, entities, t, periods):
        """Каналы (len(entities), len(periods_), n_channels) в float64; ``t``, ``periods`` — по строкам X."""
        columns = self._value_columns()
        aggs = self.agg if isinstance(self.agg, dict) else {c: self.agg for c in columns}
        fills = self.fill_value if isinstance(self.fill_value, dict) else {c: self.fill_value for c in columns}
        first = self.periods_[0]
        frame = X[[self.entity] + columns].copy()
        frame["_period"] = periods.array
        on_grid = frame["_period"].isin(self.periods_).to_numpy()
        before = (frame["_period"] < first).to_numpy()
        channels = []
        for column in columns:
            how, fill = aggs[column], fills[column]
            ffill = isinstance(fill, str) and fill == "ffill"
            rows = on_grid | before if ffill else on_grid    # для ffill — и значение, известное до начала сетки
            part = frame.loc[rows, [self.entity, "_period", column]]
            if how in ("first", "last"):                    # по времени, при равном времени — по порядку строк
                part = part.iloc[np.argsort(t[rows].to_numpy(dtype="datetime64[ns]"), kind="stable")]
            grouped = part.groupby([self.entity, "_period"], observed=True)[column]
            wide = (grouped.size() if how == "count" else grouped.agg(how)).unstack("_period").reindex(index=entities)
            if ffill:
                prior = wide.columns[wide.columns < first]
                wide = wide.reindex(columns=prior.append(self.periods_)).ffill(axis=1).iloc[:, len(prior):]
                wide = wide.bfill(axis=1).fillna(0.0)
            else:
                wide = wide.reindex(columns=self.periods_).fillna(fill)
            values = wide.to_numpy(dtype=np.float64)
            channels.append(np.where(np.isfinite(values), values, 0.0))
        return np.stack(channels, axis=2)

    def _fit(self, X):
        """Выучить сетку и объекты; вернуть панель всех объектов данных и маску прошедших фильтры."""
        self._check_params()
        t, periods = self._prepare(X)
        self.periods_ = self._grid(t)
        entities = pd.Index(pd.unique(X[self.entity]))
        panel = self._panel(X, entities, t, periods)
        keep = np.ones(len(entities), dtype=bool)
        self.dropped_ = {}
        if self.drop_constant is not None:
            constant = panel.std(axis=1) == 0
            bad = constant.all(axis=1) if self.drop_constant == "all" else constant.any(axis=1)
            self.dropped_["постоянный ряд"] = int(bad.sum())
            keep &= ~bad
        if self.min_active is not None:
            m = self.min_active
            threshold = m if isinstance(m, numbers.Integral) else m * len(self.periods_)
            active = (panel != 0).sum(axis=1).max(axis=1) >= threshold
            self.dropped_["мало активных периодов"] = int((keep & ~active).sum())
            keep &= active
        self.entities_ = entities[keep]
        return panel, keep

    def fit(self, X, y=None):
        """Выучить сетку периодов и список объектов, прошедших фильтры."""
        self._fit(X)
        return self

    def transform(self, X):
        """Панель (n_objects, n_periods, n_channels) для объектов ``entities_`` на сетке ``periods_``."""
        check_is_fitted(self, "periods_")
        t, periods = self._prepare(X)
        return self._output(self._panel(X, self.entities_, t, periods).astype(np.float32))

    def fit_transform(self, X, y=None, **fit_params):
        """То же, что ``fit(X).transform(X)``, но панель считается один раз."""
        panel, keep = self._fit(X)
        return self._output(panel[keep].astype(np.float32))

    def _output(self, panel):
        if self.output == "panel":
            return panel
        return to_wide(panel, self._value_columns(), [str(p) for p in self.periods_], index=self.entities_)

    def set_output(self, *, transform=None):
        """Вид выхода задаёт параметр ``output`` (панель или широкая таблица); метод нужен, чтобы работал
        ``Pipeline.set_output``."""
        return self

    def get_feature_names_out(self, input_features=None):
        """Имена колонок широкой таблицы «канал__период»."""
        check_is_fitted(self, "periods_")
        return np.asarray([f"{c}{SEP}{p}" for c in self._value_columns() for p in self.periods_], dtype=object)
