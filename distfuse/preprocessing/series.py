"""Преобразование самих рядов: приращения, доходности, log, z-норма — по каждому каналу своё."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .panel import check_panel
from .wide import SEP, from_wide, to_wide

SERIES_METHODS = (None, "log1p", "znorm", "diff", "logdiff", "log1pdiff")
_DIFF_METHODS = ("diff", "logdiff", "log1pdiff")


class SeriesTransformer(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    """Преобразование рядов панели перед кластеризацией; шаг пайплайна между ``PanelPreprocessor`` и
    кластеризатором.

    Параметры
    ---------
    method : способ, список способов или dict {канал: способ}, default None
        Способы: None — ряд как есть; "log1p" — log(1 + x), для неотрицательных сумм; "znorm" — z-норма ряда
        (постоянный ряд → нули); "diff" — разности соседних отсчётов (приращения); "logdiff" — разности логарифмов
        (доходности), только для положительных рядов; "log1pdiff" — разности log(1 + x), для неотрицательных
        потоков с нулями. Один способ — для всех каналов; список — по номерам каналов; словарь — по именам
        (широкая таблица «канал__период») или номерам, остальные каналы без изменений:
        ``SeriesTransformer({"ch_a": "log1p", "level": "diff"})``.

    Вход — панель (n, T[, D]) или широкая таблица. Выход: панель (n, T', D), как в 0.2.0 (двумерный вход — один
    канал, выход (n, T', 1)); широкая таблица → широкая таблица с теми же именами (T' = T − 1 при разностях).

    Если хотя бы один канал берётся в разностях, у всех каналов отбрасывается первый отсчёт: длина панели
    становится T − 1, и каналы остаются выровненными по времени.

    Кластеризаторы сравнивают ряды по рангам (Spearman, ordinal patterns), поэтому монотонные преобразования
    ("log1p") меняют только scattering; разности и "znorm" по каналам меняют задачу заметнее.
    """

    def __init__(self, method=None):
        self.method = method

    def _methods(self, dimension, names=None):
        method = self.method
        if isinstance(method, dict):
            labels = list(names) if names is not None else list(range(dimension))
            methods = [None] * dimension
            for key, value in method.items():
                if isinstance(key, str) and names is None:
                    raise ValueError(f"method: канал {key!r} задан именем, а у данных нет имён каналов — подайте "
                                     "широкую таблицу «канал__период» или задайте каналы номерами")
                if isinstance(key, (int, np.integer)) and not isinstance(key, bool) and 0 <= key < dimension:
                    methods[int(key)] = value
                    continue
                if key not in labels:
                    raise ValueError(f"method: нет канала {key!r}; каналы: {labels}")
                methods[labels.index(key)] = value
        elif isinstance(method, (list, tuple)):
            methods = list(method)
        else:
            methods = [method] * dimension
        for m in methods:
            if m not in SERIES_METHODS:
                raise ValueError(f"method должен быть одним из {SERIES_METHODS}, получено {m!r}")
        if len(methods) != dimension:
            raise ValueError(f"method: {len(methods)} способов на {dimension} каналов")
        return methods

    @staticmethod
    def _input(X):
        """(панель float64, имена каналов или None, периоды или None, индекс таблицы или None)."""
        if isinstance(X, pd.DataFrame) and len(X.columns):
            wide = [SEP in str(c) for c in X.columns]
            if all(wide):
                x, names, periods = from_wide(X)
                return check_panel(x, dtype=np.float64), names, periods, X.index
            if any(wide):
                raise ValueError(f"Часть колонок «канал{SEP}период», часть — нет: "
                                 f"{[str(c) for c, w in zip(X.columns, wide) if not w][:5]}. Уберите посторонние колонки")
        return check_panel(X, dtype=np.float64), None, None, None

    def set_output(self, *, transform=None):
        """Вид выхода задаёт сам вход (панель → панель, широкая таблица → широкая таблица); метод нужен, чтобы
        работал ``Pipeline.set_output``."""
        return self

    def fit(self, X, y=None):
        x, names, _, _ = self._input(X)
        self._methods(x.shape[2], names)
        self.n_channels_in_ = x.shape[2]
        self.channel_names_ = names
        return self

    def transform(self, X):
        check_is_fitted(self, "n_channels_in_")
        x, names, periods, index = self._input(X)
        if x.shape[2] != self.n_channels_in_:
            raise ValueError(f"SeriesTransformer обучен на {self.n_channels_in_} каналах, получено {x.shape[2]}")
        methods = self._methods(x.shape[2], names)
        labels = names if names is not None else list(range(x.shape[2]))
        trim = any(m in _DIFF_METHODS for m in methods)
        if trim and x.shape[1] < 3:
            raise ValueError("Для разностей нужно хотя бы 3 отсчёта")
        channels = []
        for j, method in enumerate(methods):
            v = x[:, :, j]
            if method == "log1p":
                if (v <= -1).any():
                    raise ValueError(f"log1p: в канале {labels[j]!r} есть значения ≤ −1")
                v = np.log1p(v)
            elif method == "znorm":
                mean = v.mean(axis=1, keepdims=True)
                sd = v.std(axis=1, keepdims=True)
                # у постоянного ряда sd из-за округления float64 бывает ~1e-17, и без порога он стал бы ±1
                flat = sd <= 1e-12 * np.maximum(1.0, np.abs(mean))
                v = np.where(flat, 0.0, (v - mean) / np.where(flat, 1.0, sd))
            elif method == "diff":
                v = np.diff(v, axis=1)
            elif method == "logdiff":
                if (v <= 0).any():
                    raise ValueError(f'logdiff: в канале {labels[j]!r} есть значения ≤ 0; для неотрицательных потоков с нулями '
                                     f'подойдёт "log1pdiff"')
                v = np.diff(np.log(v), axis=1)
            elif method == "log1pdiff":
                if (v <= -1).any():
                    raise ValueError(f"log1pdiff: в канале {labels[j]!r} есть значения ≤ −1")
                v = np.diff(np.log1p(v), axis=1)
            if trim and method not in _DIFF_METHODS:
                v = v[:, 1:]
            channels.append(v)
        out = np.stack(channels, axis=2).astype(np.float32)
        if names is None:
            return out
        return to_wide(out, names, periods[1:] if trim else periods, index=index)
