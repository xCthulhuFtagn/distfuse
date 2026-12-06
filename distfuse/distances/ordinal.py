"""Ordinal patterns: как часто ряд растёт, падает и разворачивается на нескольких шагах."""
import numpy as np
from sklearn.preprocessing import normalize

from ._kernels import ORD_LAGS, ORD_ORDER, cosine_map, ordinal_profile
from .base import BaseDistance


class OrdinalDistance(BaseDistance):
    """Косинусное расстояние между частотами порядковых паттернов (Bandt–Pompe) длины 3 на шагах ``lags``:
    окно шага τ — значения x[t], x[t+τ], x[t+2τ]. По смыслу это 1 − среднее по шагам коэффициентов Бхаттачарьи.

    Параметры
    ---------
    lags : tuple of int, default (1, 4, 16)
        Шаги. Для платёжных рядов имеет смысл добавить шаги периодов платежей (7 и 30 для дней, 4 и 13 для недель):
        на шагах 1, 4, 16 у одиночных платежей видна только их частота.
    flat_bin : bool, default False
        Полностью плоские окна (три равных значения) — в отдельную корзину. По умолчанию они, как в ноутбуках и в
        distfuse 0.2.0, считаются паттерном «рост», и разреженный ряд (серии нулей) похож на монотонно растущий.
        ``True`` убирает это только для полностью плоских окон (частичные ничьи [a, a, b] по-прежнему «рост») и
        меняет результат везде, где плоские окна есть, даже редкие (см. README, «Плоские окна»).
    """

    def __init__(self, lags=ORD_LAGS, *, flat_bin=False):
        self.lags = lags
        self.flat_bin = flat_bin

    def _lags(self):
        lags = tuple(self.lags)
        if not lags or any(not isinstance(lag, (int, np.integer)) or lag < 1 for lag in lags):
            raise ValueError(f"lags — непустой набор целых ≥ 1, получено {self.lags!r}")
        return lags

    def _check(self):
        self._lags()
        if not isinstance(self.flat_bin, (bool, np.bool_)):
            raise ValueError(f"flat_bin — True или False, получено {self.flat_bin!r}")

    def min_length(self):
        return (ORD_ORDER - 1) * max(self._lags()) + 2

    def embed(self, X):
        """Частоты паттернов под корнем, единичная норма."""
        self._check()
        X = np.asarray(X)
        if X.shape[1] < self.min_length():
            raise ValueError(f"Ряды длины {X.shape[1]} короче минимума {self.min_length()} для шагов {self._lags()}")
        return ordinal_profile(X, self._lags(), flat_bin=bool(self.flat_bin))

    def pairwise(self, X, Y=None):
        zx = normalize(self.embed(X))
        zy = zx if Y is None else normalize(self.embed(Y))
        out = 1 - zx @ zy.T
        np.clip(out, 0, 2, out=out)
        if Y is None:
            np.fill_diagonal(out, 0)
        return out

    def _matrix(self, values, scratch, name, exact_max_n):
        dtype = np.float32 if len(values) > exact_max_n else np.float64
        return cosine_map(ordinal_profile(values, self._lags(), flat_bin=bool(self.flat_bin)), scratch, name, dtype)
