"""Признаки-вложения: scattering и порядковые паттерны каждого канала."""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from ..distances._kernels import N_PATTERNS, ORD_ORDER
from ..distances.ordinal import OrdinalDistance
from ..distances.scattering import ScatteringDistance
from ..preprocessing.wide import as_panel
from .reference import check_input, remember_input


class _ChannelEmbedding(TransformerMixin, BaseEstimator):
    """Общая часть: вход — ряды (n, T), панель (n, T, D) или широкая таблица; на каждом канале своё вложение."""

    def _prefix(self, j):
        names = self.channel_names_
        return f"{names[j]}_" if names is not None else (f"c{j}_" if self.n_channels_ > 1 else "")

    def _input(self, X, reset):
        x, names = as_panel(X)
        if reset:
            remember_input(self, X, x, names)
        else:
            check_input(self, X, x)
        return x

    def fit(self, X, y=None):
        x = self._input(X, reset=True)
        self.embeddings_ = [self._fit_channel(x[:, :, j]) for j in range(x.shape[2])]
        return self

    def transform(self, X):
        check_is_fitted(self, "embeddings_")
        x = self._input(X, reset=False)
        return np.concatenate([e.embed(x[:, :, j]) for j, e in enumerate(self.embeddings_)], axis=1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "embeddings_")
        return np.asarray([self._prefix(j) + name for j in range(self.n_channels_)
                           for name in self._channel_names(j)], dtype=object)


class ScatteringFeatures(_ChannelEmbedding):
    """Коэффициенты scattering первого порядка каждого канала: log и z-норма по обучающим строкам.

    Параметры — как у ``ScatteringDistance``: ``preprocess``, ``J``, ``Q``."""

    def __init__(self, *, preprocess="log", J=None, Q=4):
        self.preprocess = preprocess
        self.J = J
        self.Q = Q

    def _fit_channel(self, values):
        return ScatteringDistance(preprocess=self.preprocess, J=self.J, Q=self.Q).fit(values)

    def _channel_names(self, j):
        orders = self.embeddings_[j].orders_
        counts = {}
        out = []
        for o in orders:
            counts[o] = counts.get(o, -1) + 1
            out.append(f"sc{int(o)}_{counts[o]}")
        return out


class OrdinalFeatures(_ChannelEmbedding):
    """Частоты порядковых паттернов длины 3 на шагах ``lags`` каждого канала, под корнем (как в
    ``OrdinalDistance``). Шаги, для которых ряды слишком короткие, пропускаются с предупреждением.

    Параметры
    ---------
    lags : tuple of int, default (1, 4, 16)
    flat_bin : bool, default False
        Плоские окна — в отдельную корзину (колонки ``…_flat``), как ``OrdinalDistance(flat_bin=True)``.
    """

    def __init__(self, lags=(1, 4, 16), *, flat_bin=False):
        self.lags = lags
        self.flat_bin = flat_bin

    def _fit_channel(self, values):
        length = values.shape[1]
        lags = tuple(lag for lag in self.lags if (ORD_ORDER - 1) * lag + 1 <= length)
        if len(lags) < len(tuple(self.lags)):
            warnings.warn(f"Ряды длины {length}: шаги {sorted(set(self.lags) - set(lags))} не помещаются и "
                          "пропущены", UserWarning, stacklevel=3)
        if not lags:
            raise ValueError(f"Ряды длины {length} короче любого шага из {self.lags}")
        return OrdinalDistance(lags=lags, flat_bin=self.flat_bin).fit(values)

    def _channel_names(self, j):
        embedding = self.embeddings_[j]
        patterns = [f"p{i}" for i in range(N_PATTERNS)] + (["flat"] if embedding.flat_bin else [])
        return [f"ord_l{lag}_{p}" for lag in embedding.lags for p in patterns]
