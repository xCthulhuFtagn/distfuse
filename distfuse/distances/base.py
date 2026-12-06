"""Базовый класс расстояния между рядами одного канала.

Своё расстояние пишется так:

    class DTWDistance(BaseDistance):
        def __init__(self, window=10):
            self.window = window

        def pairwise(self, X, Y=None):          # X: (n, T), Y: (m, T); None — X сам с собой
            Y = X if Y is None else Y
            return np.array([[dtw(a, b, self.window) for b in Y] for a in X])

Больше ничего не нужно: ранги (ECDF), матрицы N×N на диске, обработку блоками и сведение каналов делают
``FusedDistance``, ``ChannelDistance`` и кластеризаторы. ``fit`` нужен, только если расстояние чему-то учится на
обучающих рядах (как z-норма у scattering).
"""
import joblib
import numpy as np
from sklearn.base import BaseEstimator, clone

BLOCK = 256                     # строк за раз, когда матрица N×N пишется на диск


class BaseDistance(BaseEstimator):
    """Расстояние между рядами одного канала: ``pairwise(X, Y=None)`` → матрица (n, m), чем меньше, тем ближе."""

    def fit(self, X, y=None):
        """Выучить состояние по рядам X (n, T), если оно есть. По умолчанию ничего не делает."""
        return self

    def pairwise(self, X, Y=None):
        """Расстояния между рядами X (n, T) и Y (m, T); при Y=None — между рядами X."""
        raise NotImplementedError(f"{type(self).__name__} должен реализовать pairwise(X, Y=None)")

    def min_length(self):
        """Минимальная длина ряда, на которой расстояние имеет смысл."""
        return 2

    def _check(self):
        """Проверить параметры (вызывается до любых вычислений). По умолчанию ничего не делает."""

    # --- внутреннее: матрица N×N на диске для stage 1 --------------------------------------------------------
    def _matrix(self, values, scratch, name, exact_max_n):
        """Матрица расстояний между рядами ``values`` (n, T) в memmap. Своё расстояние считается блоками строк
        через ``pairwise``; наши компоненты переопределяют это своей быстрой версией."""
        n = len(values)
        dtype = np.float32 if n > exact_max_n else np.float64
        fitted = clone(self).fit(values)              # своё состояние — по рядам этого канала, параметр не меняется
        out = scratch.newmap(name, n, dtype)
        for start in range(0, n, BLOCK):
            out[start:start + BLOCK] = fitted.pairwise(values[start:start + BLOCK], values)
        np.fill_diagonal(out, 0)
        out.flush()
        return out

    def _key(self):
        """Ключ одинаковых расстояний: одна и та же компонента на одном канале считается один раз. Класс
        сравнивается как объект, параметры — по содержимому (``joblib.hash``). Если среди параметров есть функции
        или их нельзя сохранить, расстояние ни с чем не объединяется."""
        params = self.get_params(deep=False)
        if any(callable(v) and not isinstance(v, (type, BaseEstimator)) for v in params.values()):
            return type(self), id(self)
        try:
            return type(self), joblib.hash(params)
        except Exception:                             # параметр, который нельзя сохранить: без объединения
            return type(self), id(self)
