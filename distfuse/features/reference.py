"""Расстояния до опорных рядов как признаки."""
import reprlib
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.validation import check_is_fitted

from ..distances.channels import as_channel_distance
from ..preprocessing.wide import SEP, as_panel, from_wide


def remember_input(est, X, x, names):
    """Запомнить форму обучающего входа (и имена колонок таблицы), стерев оставшееся от прошлого fit."""
    est.channel_names_ = names
    est.n_timestamps_, est.n_channels_ = x.shape[1], x.shape[2]
    est.n_features_in_ = x.shape[1] * x.shape[2]
    if hasattr(X, "columns"):
        est.feature_names_in_ = np.asarray([str(c) for c in X.columns], dtype=object)
    elif hasattr(est, "feature_names_in_"):
        del est.feature_names_in_


def check_input(est, X, x):
    """Новые строки — той же формы, а у таблицы — те же колонки в том же порядке, что при fit: каналы и периоды
    берутся по позиции, и переставленные колонки иначе молча дали бы другие признаки."""
    if x.shape[1:] != (est.n_timestamps_, est.n_channels_):
        raise ValueError(f"Панель {x.shape[1:]}, а fit был на (T, D) = {(est.n_timestamps_, est.n_channels_)}")
    if hasattr(est, "feature_names_in_") and hasattr(X, "columns"):
        columns = np.asarray([str(c) for c in X.columns], dtype=object)
        if not np.array_equal(columns, est.feature_names_in_):
            raise ValueError("Колонки таблицы не те или не в том порядке, что при fit")


def greedy_medoids(distances, m):
    """Жадный выбор m медоидов (шаг BUILD алгоритма PAM): первый — объект с наименьшей суммой расстояний, каждый
    следующий — тот, кто сильнее всего уменьшает сумму расстояний объектов до ближайшего медоида."""
    distances = np.asarray(distances, dtype=np.float64)
    chosen = [int(np.argmin(distances.sum(axis=1)))]
    nearest = distances[chosen[0]].copy()
    while len(chosen) < m:
        gain = np.maximum(nearest[None, :] - distances, 0).sum(axis=1)
        gain[chosen] = -np.inf
        best = int(np.argmax(gain))
        chosen.append(best)
        nearest = np.minimum(nearest, distances[best])
    return np.asarray(chosen)


def _rows_panel(est, frame, what):
    """Строки таблицы → панель (m, T, D) в раскладке обучающего входа. Если ``fit`` был на таблице, колонки
    берутся по её именам (лишние не мешают; те же колонки, что при fit, — как есть, даже с повторами имён); иначе
    таблица разбирается как в ``as_panel``: каналы — в порядке первого появления в её колонках."""
    columns = [str(c) for c in frame.columns]
    if hasattr(est, "feature_names_in_") and columns != list(est.feature_names_in_):
        need = list(est.feature_names_in_)
        position = {}
        for i, c in enumerate(columns):
            position.setdefault(c, []).append(i)
        missing = [c for c in need if c not in position]
        if missing:
            raise ValueError(f"{what}: нет {len(missing)} из {len(need)} колонок обучающего входа, например "
                             f"{missing[:3]}. Таблица и Series берутся по именам колонок; ряд без имён передайте "
                             "массивом")
        twice = [c for c in need if len(position[c]) > 1]
        if twice:
            raise ValueError(f"{what}: колонки {twice[:3]} повторяются")
        frame, columns = frame.iloc[:, [position[c][0] for c in need]], need
    if any(pd.api.types.is_complex_dtype(t) for t in frame.dtypes):
        raise ValueError(f"{what}: комплексные значения, нужны вещественные")
    try:
        values = frame.to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{what}: не все значения — числа ({error})") from None
    if columns and all(SEP in c for c in columns):
        return from_wide(pd.DataFrame(values, columns=columns))[0]
    return values[:, :, None]


def _as_float(value, what):
    """Ряд или массив рядов → float64; нечисловые и комплексные значения, замаскированные элементы — ошибка."""
    if isinstance(value, np.ma.MaskedArray):
        if np.ma.getmaskarray(value).any():
            raise ValueError(f"{what}: есть замаскированные значения, их нужно заполнить")
        value = np.ma.getdata(value)
    try:
        values = np.asarray(value)
        if not np.iscomplexobj(values):
            return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{what}: не все значения — числа ({error})") from None
    raise ValueError(f"{what}: комплексные значения, нужны вещественные")


def _one_series(est, name, value):
    """Один ряд из словаря → (T, D)."""
    what = f"Опорный ряд {name!r}"
    shape = None
    if isinstance(value, pd.DataFrame):
        if len(value) != 1:
            raise ValueError(f"{what}: таблица из {len(value)} строк, нужна одна")
        series = _rows_panel(est, value, what)[0]
    elif isinstance(value, pd.Series):                   # строка таблицы: как таблица из одной строки
        series = _rows_panel(est, value.to_frame().T, what)[0]
    else:
        series = _as_float(value, what)
        shape = series.shape
        if series.ndim == 1 and est.n_channels_ == 1:
            series = series[:, None]
    expected = (est.n_timestamps_, est.n_channels_)
    if series.shape != expected:
        raise ValueError(f"{what}: форма {shape or series.shape}, а нужна (T, D) = {expected}, как у входа fit")
    return series


def _given_references(est, references):
    """Опорные ряды, заданные явно (таблица, словарь или массив) → (панель (m, T, D) float32, имена колонок).
    Форма — как у обучающего входа ``est`` (``remember_input``); параметр не меняется, панель — копия."""
    if isinstance(references, pd.DataFrame):
        names = list(references.index)
        panel = _rows_panel(est, references, "Опорные ряды")
    elif isinstance(references, dict):
        names = list(references)
        series = [_one_series(est, name, value) for name, value in references.items()]
        panel = np.stack(series) if series else np.empty((0, est.n_timestamps_, est.n_channels_))
    else:
        panel = _as_float(references, "Опорные ряды-массив")
        if panel.ndim == 2:
            panel = panel[:, :, None]
        if panel.ndim != 3:
            raise ValueError(f"Опорные ряды-массив: нужна форма (m, T) или (m, T, D), получено {panel.shape}")
        names = [f"ref{i}" for i in range(len(panel))]
    if not len(panel):
        raise ValueError("Опорных рядов нет: пустая таблица, словарь или массив")
    expected = (est.n_timestamps_, est.n_channels_)
    if panel.shape[1:] != expected:
        raise ValueError(f"Опорные ряды формы (T, D) = {panel.shape[1:]}, а fit был на {expected}")
    if not np.isfinite(panel).all():
        raise ValueError("В опорных рядах есть NaN или бесконечности")
    if np.abs(panel).max() > np.finfo(np.float32).max:
        raise ValueError("В опорных рядах есть значения вне float32: по модулю больше 3.4e38")
    panel = np.array(panel, dtype=np.float32)
    names = [str(n) for n in names]
    if not all(names):
        raise ValueError("Пустое имя опорного ряда")
    twice = sorted(n for n, k in Counter(names).items() if k > 1)
    if twice:
        raise ValueError(f"Имена опорных рядов повторяются: {twice[:5]}")
    return panel, np.asarray(names, dtype=object)


_FITTED = ("channel_names_", "n_timestamps_", "n_channels_", "n_features_in_", "feature_names_in_", "distance_",
           "references_", "reference_index_", "feature_names_out_", "clusterer_")


class DistanceFeatures(TransformerMixin, BaseEstimator):
    """Расстояния от каждого объекта до m опорных рядов: признаки «насколько объект похож на опорный ряд k».

    Расстояние и ранги (ECDF) его компонент выучиваются в ``fit`` на обучающих строках, поэтому ``transform``
    работает на любых новых строках и всегда даёт одно и то же число колонок. Опорные ряды либо выбираются в
    ``fit`` (медоиды, представители классов), либо задаются явно: клиенты из данных или эталонные формы.

    Параметры
    ---------
    distance : расстояние или None
        Как у кластеризаторов: ``ChannelDistance``, ``FusedDistance`` или любое ``BaseDistance`` на каждом канале;
        None — ``FusedDistance()`` (Spearman, scattering и ordinal 1 : 2 : 1) на каждом канале.
    references : int, кластеризатор, DataFrame, dict или ndarray, default 32
        * int — число опорных рядов: медоиды обучающих строк (жадный BUILD по выборке до ``sample_size`` строк);
          колонки ``ref0…``.
        * Кластеризатор (например ``DistLagFuse(...)``) обучается на обучающих строках, опорный ряд — медоид
          каждого найденного класса; колонки ``class0…``, их число решает кластеризатор.
        * ``DataFrame`` — свои опорные ряды, строка на ряд, в формате входа ``fit``: широкая таблица
          «канал__период» или ряды по строкам при одном канале. Если ``fit`` был на таблице, колонки берутся по её
          именам и лишние не мешают: ``wide.loc[["c42", "c7"]]`` работает и в ``ColumnTransformer``, который
          подаёт в ``fit`` только ``ch_a__``. Колонки признаков — индекс строк: ``"c42"``, ``"c7"``.
        * ``dict`` {имя: ряд} — например эталонные формы: рост, сезонность, всплески. Ряд — массив (T,) при одном
          канале или (T, D); строка таблицы (``Series`` или ``DataFrame`` из одной строки) — как таблица выше.
          Колонки признаков — ключи.
        * ``ndarray`` (m, T) или (m, T, D) — ряды по позиции; колонки ``ref0…``.

        Явные ряды берутся как есть: длина и каналы — как у входа ``fit``, значения конечные, имена колонок —
        ``str`` от индекса или ключа, без повторов; лучше простые строки без скобок, запятых и двоеточий: такие
        имена признаков не принимают LightGBM и XGBoost.

        Массив (m, T, D) и ряд-массив (T, D) читаются по позиции: каналы — в порядке ``channel_names_``, то есть
        первого появления в колонках входа ``fit``. Если ``fit`` был на массиве, таблица разбирается сама по себе
        (каналы — в порядке первого появления в её колонках), и этот порядок должен совпадать с порядком каналов
        массива. Переставленные каналы дают другие числа без ошибки.

        Ряды задаются в виде входа этого шага: если перед ``DistanceFeatures`` в ``Pipeline`` стоит шаг, меняющий
        ряды (``SeriesTransformer``), передайте ряды после него: ``st.fit(wide).transform(wide).loc[["c42"]]``.
        Иначе имена колонок совпадут, а числа будут другими.

        Множитель эталона расстоянию по умолчанию не важен: ``1000 · ряд`` даёт те же числа с точностью до
        округления. Уровень важен: scattering видит размах ряда относительно его уровня, поэтому ``2 + sin`` и
        ``10 + sin`` — разные эталоны (у второго сезонность слабее). Задавайте размах относительно уровня, как у
        типичного ряда данных.
    sample_size : int, default 2000
        Сколько обучающих строк брать для рангов расстояний и для выбора медоидов; лучше хотя бы несколько
        десятков: шкала рангов строится по парам этих строк.
    random_state : int, default 0

    Атрибуты
    --------
    distance_ : ChannelDistance
        Расстояние, обученное на выборке обучающих строк.
    references_ : ndarray (m, T, D) float32
        Опорные ряды.
    reference_index_ : ndarray (m,) или None
        Номера опорных рядов среди строк входа ``fit``; None, если ряды заданы явно.
    clusterer_ : кластеризатор
        Обученный кластеризатор (только при ``references=<кластеризатор>``).
    feature_names_out_ : ndarray (m,) str
        Имена колонок выхода, как у ``get_feature_names_out()``.
    n_timestamps_, n_channels_ : int
        Длина ряда T и число каналов D входа ``fit``.
    channel_names_ : list или None
        Имена каналов входа ``fit`` в порядке первого появления в колонках; None у массива.

    Если ``fit`` упал, от прошлого ``fit`` ничего не остаётся: ``transform`` до нового ``fit`` — ``NotFittedError``.
    """

    def __init__(self, distance=None, *, references=32, sample_size=2000, random_state=0):
        self.distance = distance
        self.references = references
        self.sample_size = sample_size
        self.random_state = random_state

    def fit(self, X, y=None):
        self._forget()
        try:
            return self._fit(X)
        except Exception:
            self._forget()                          # упавший fit не оставляет полуобученного состояния
            raise

    def _forget(self):
        for attr in _FITTED:
            self.__dict__.pop(attr, None)

    def _fit(self, X):
        if not (isinstance(self.sample_size, (int, np.integer)) and self.sample_size >= 2):
            raise ValueError(f"sample_size должен быть целым ≥ 2, получено {self.sample_size!r}")
        x, names = as_panel(X)
        remember_input(self, X, x, names)
        given = None
        if isinstance(self.references, (int, np.integer)) and not isinstance(self.references, bool):
            pass
        elif isinstance(self.references, (pd.DataFrame, dict, np.ndarray)):
            given, given_names = _given_references(self, self.references)
        elif isinstance(self.references, pd.Series):
            raise TypeError("references — Series, то есть один ряд: передайте таблицу из одной строки "
                            "wide.loc[[\"c42\"]] или словарь {\"c42\": wide.loc[\"c42\"]}")
        elif not hasattr(self.references, "fit"):
            raise TypeError("references — число опорных рядов, кластеризатор, таблица опорных рядов (DataFrame), "
                            "словарь {имя: ряд} или массив (m, T[, D]); получено "
                            f"{type(self.references).__name__} {reprlib.repr(self.references)}. Несколько рядов "
                            "соберите в словарь или np.stack")
        distance = as_channel_distance(self.distance)
        need = distance.min_length(x.shape[2], names)
        if x.shape[1] < need:
            raise ValueError(f"Ряды длины {x.shape[1]} короче минимума {need} для этих расстояний")
        rng = np.random.default_rng(self.random_state)
        pool = np.arange(len(x)) if len(x) <= self.sample_size else \
            np.sort(rng.choice(len(x), self.sample_size, replace=False))
        self.distance_ = clone(distance).fit(x[pool], names=names)
        if given is not None:
            chosen = None
            self.feature_names_out_ = given_names
        elif isinstance(self.references, (int, np.integer)) and not isinstance(self.references, bool):
            if self.references < 1:
                raise ValueError(f"references должно быть ≥ 1, получено {self.references}")
            if self.references > len(pool):
                warnings.warn(f"references={self.references}, а обучающих строк для выбора {len(pool)}: опорных "
                              f"рядов будет {len(pool)}", UserWarning, stacklevel=3)
            chosen = pool[greedy_medoids(self.distance_.pairwise(x[pool]), min(self.references, len(pool)))]
            self.feature_names_out_ = np.asarray([f"ref{i}" for i in range(len(chosen))], dtype=object)
        else:
            clusterer = clone(self.references).fit(X)
            labels = clusterer.labels_
            classes = np.unique(labels[labels >= 0])
            if not len(classes):
                raise ValueError("Кластеризатор не нашёл ни одного класса: опорных рядов нет")
            chosen = []
            for k in classes:
                members = np.flatnonzero(labels == k)
                if len(members) == 1:                   # класс из одного объекта: он и есть медоид
                    chosen.append(members[0])
                    continue
                if len(members) > 500:
                    members = np.sort(rng.choice(members, 500, replace=False))
                chosen.append(members[int(np.argmin(self.distance_.pairwise(x[members]).sum(axis=1)))])
            chosen = np.asarray(chosen)
            self.clusterer_ = clusterer
            self.feature_names_out_ = np.asarray([f"class{int(k)}" for k in classes], dtype=object)
        self.reference_index_ = chosen
        self.references_ = x[chosen].copy() if given is None else given
        return self

    def transform(self, X):
        check_is_fitted(self, "references_")
        x, _ = as_panel(X)
        check_input(self, X, x)
        if len(self.references_) == 1:              # расстояния считаются между панелями хотя бы из двух рядов
            return self.distance_.pairwise(x, np.concatenate([self.references_] * 2))[:, :1].copy()
        return self.distance_.pairwise(x, self.references_)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_out_")
        return self.feature_names_out_
