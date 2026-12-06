"""Широкая таблица «канал__период» ↔ панель (n_objects, n_timestamps, n_channels).

В numpy у колонок нет имён, поэтому основной формат пакета — трёхмерный массив. Для таблиц (``ColumnTransformer``,
pandas) каждый канал — блок колонок с именами «канал__период»: так sklearn сам называет колонки, и канал выбирается
``make_column_selector(pattern="^ch_a__")``. ``MultiIndex`` колонок sklearn не поддерживает.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SEP = "__"


def from_wide(frame, sep=SEP):
    """Широкая таблица → (панель (n, T, D) float64, имена каналов, периоды). Каналы — в порядке первого появления;
    периоды — в порядке колонок первого канала; у всех каналов должен быть одинаковый набор периодов."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("from_wide ждёт pandas.DataFrame")
    columns = [str(c) for c in frame.columns]
    bad = [c for c in columns if sep not in c]
    if bad:
        raise ValueError(f"Колонки {bad[:5]} — не «канал{sep}период». Уберите посторонние колонки до кластеризации")
    channels, periods = [], {}
    for i, column in enumerate(columns):
        channel, _, period = column.rpartition(sep)
        if channel not in periods:
            channels.append(channel)
            periods[channel] = {}
        if period in periods[channel]:
            raise ValueError(f"Колонка {column!r} повторяется")
        periods[channel][period] = i
    order = list(periods[channels[0]])
    for channel in channels[1:]:
        if set(periods[channel]) != set(order):
            missing = sorted(set(order) - set(periods[channel]))[:5]
            extra = sorted(set(periods[channel]) - set(order))[:5]
            raise ValueError(f"У канала {channel!r} другие периоды, чем у {channels[0]!r}: нет {missing}, лишние {extra}")
    values = frame.to_numpy()
    x = np.stack([values[:, [periods[channel][p] for p in order]] for channel in channels], axis=2)
    return np.asarray(x, dtype=np.float64), channels, order


def to_wide(x, channels=None, periods=None, index=None, sep=SEP):
    """Панель (n, T, D) → широкая таблица с колонками «канал__период»."""
    x = np.asarray(x)
    if x.ndim == 2:
        x = x[:, :, None]
    n, length, dimension = x.shape
    channels = [f"c{j}" for j in range(dimension)] if channels is None else [str(c) for c in channels]
    periods = [str(t) for t in range(length)] if periods is None else [str(p) for p in periods]
    if len(channels) != dimension or len(periods) != length:
        raise ValueError(f"Имён каналов {len(channels)} и периодов {len(periods)}, а панель {x.shape}")
    columns = [f"{c}{sep}{p}" for c in channels for p in periods]
    return pd.DataFrame(x.transpose(0, 2, 1).reshape(n, dimension * length), index=index, columns=columns)


def as_panel(X, sep=SEP):
    """Вход кластеризатора → (панель (n, T, D) float32, имена каналов или None). Широкая таблица разбирается по
    колонкам «канал__период»; таблица без «__» в именах — один канал (строки — объекты, колонки — время)."""
    from .panel import check_panel
    if isinstance(X, pd.DataFrame):
        columns = [str(c) for c in X.columns]
        wide = [sep in c for c in columns]
        if all(wide):
            x, channels, _ = from_wide(X, sep)
            return check_panel(x), channels
        if any(wide):
            raise ValueError(f"Часть колонок «канал{sep}период», часть — нет: {[c for c, w in zip(columns, wide) if not w][:5]}. "
                             "Уберите посторонние колонки")
    return check_panel(X), None


class PanelToWide(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):
    """Шаг пайплайна: панель (n, T, D) → широкая таблица «канал__период» (``DataFrame``)."""

    def __init__(self, channels=None, periods=None, sep=SEP):
        self.channels = channels
        self.periods = periods
        self.sep = sep

    def fit(self, X, y=None):
        x = np.asarray(X)
        x = x[:, :, None] if x.ndim == 2 else x
        self.n_timestamps_, self.n_channels_ = x.shape[1], x.shape[2]
        self.feature_names_out_ = np.asarray(to_wide(x[:1], self.channels, self.periods, sep=self.sep).columns,
                                             dtype=object)
        return self

    def transform(self, X):
        x = np.asarray(X)
        x = x[:, :, None] if x.ndim == 2 else x
        if x.shape[1:] != (self.n_timestamps_, self.n_channels_):
            raise ValueError(f"Панель {x.shape[1:]}, а fit был на (T, D) = {(self.n_timestamps_, self.n_channels_)}")
        return to_wide(x, self.channels, self.periods, sep=self.sep)

    def set_output(self, *, transform=None):
        """Выход всегда ``DataFrame``; метод нужен, чтобы работал ``Pipeline.set_output``."""
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_
